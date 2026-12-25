"""
pyfnohydro3d.smooth_iss -- the hadrons iSS would sample from a freeze-out surface, without the
sampling noise: the expectation of its samples, viscous corrections and strong decays included.

    from pyfnohydro3d.smooth_iss import SmoothHadrons
    smooth = SmoothHadrons.from_job("hadronize.xml", music_input_text)
    counts = smooth(cells)            # hadrons per event in (group, pT, y, phi) bins

For a small difference of two surfaces (a jet event's wake: with and without the jet's source),
where thousands of iSS samples would be needed.  ``smooth.flow_vectors`` is the other smooth
integral here: ideal, direct pi, K, p only, for ratios.

What iSS does, and this repeats (:func:`primaries`; FSSW with the settings of X-SCAPE's wrapper):

* per cell and species the yield N = clip(N_eq + dN_bulk, 0, 2 N_eq) (``RegVisYield`` 1); no
  hadrons from cells with u.dsigma < 0; quantum statistics below 0.7 GeV;
* each cell at the hadron gas's temperature for its energy density (``regulateEOS``);
* the momenta with weight f0 (p.dsigma)_+ clip((1 + delta f)/2, 0, 1), delta f the 22-moment one
  (``deltaf_type`` 20), shear and bulk, coefficients from iSS's table at n_B = 0;
* the decays of the SMASH hadron list (:mod:`pyfnohydro3d.smooth_decays`: a response table, made
  once by Monte Carlo and cached).

Settings this does not cover are refused (:meth:`SmoothHadrons.from_job`).  Checked against iSS
in ``tests/test_smooth_iss.py``.  The sum over cells runs on an NVIDIA GPU: ``smooth_iss.cu`` is
compiled with nvcc at first use into the cache directory (:func:`cache_dir`).
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import smooth_decays

__all__ = ["SmoothHadrons", "primaries", "primaries_numpy", "available", "cache_dir",
           "check_settings", "GROUPS"]

HBARC = 0.19733
#: the hadron groups of the result, both charges added
GROUPS = smooth_decays.GROUPS
#: iSS: quantum statistics in the yield below this mass [GeV]
QUANTUM_MASS = 0.7
HRG_TABLE = Path("EOS_tables") / "HRGEOS_PST-SMASH.dat"
DELTAF_TABLE = Path("deltaf_tables") / "smash" / "NEoSBQS_22mom_deltafCoeff.dat"
#: |y - eta_s| beyond which a cell gives nothing
ETA_WINDOW = 3.5
_C = {k: i for i, k in enumerate(
    ("tau", "x", "y", "eta", "ds0", "ds1", "ds2", "ds3", "u0", "u1", "u2", "u3", "e", "T", "P",
     "nB", "nQ", "nS", "muB", "muQ", "muS", "pi00", "pi01", "pi02", "pi03", "pi11", "pi12",
     "pi13", "pi22", "pi23", "pi33", "Pi"))}


# -- the compiled kernel -------------------------------------------------------------------------

def cache_dir() -> Path:
    """Where the compiled kernel and the decay tables are kept: $PYFNOHYDRO3D_CACHE, else
    $XDG_CACHE_HOME/pyfnohydro3d, else ~/.cache/pyfnohydro3d."""
    own = os.environ.get("PYFNOHYDRO3D_CACHE")
    if own:
        return Path(own)
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "pyfnohydro3d"


def _nvcc():
    """nvcc: $PYFNOHYDRO3D_NVCC, the PATH's, /usr/local/cuda's, or None."""
    for c in (os.environ.get("PYFNOHYDRO3D_NVCC"), shutil.which("nvcc"),
              "/usr/local/cuda/bin/nvcc"):
        if c and os.access(c, os.X_OK):
            return c
    return None


_lib = None


def _library():
    """The kernel, compiled at first use (a few seconds) and kept by its source's hash."""
    global _lib
    if _lib is not None:
        return _lib
    source = Path(__file__).with_name("smooth_iss.cu")
    key = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    out = cache_dir() / f"smooth_iss_{os.uname().machine}_{key}.so"
    if not out.exists():
        nvcc = _nvcc()
        if nvcc is None:
            raise RuntimeError("pyfnohydro3d.smooth_iss needs nvcc to compile its kernel "
                               "(on the PATH or in $PYFNOHYDRO3D_NVCC)")
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            built = Path(tmp) / out.name
            r = subprocess.run([nvcc, "-O3", "-std=c++17", "-shared", "-Xcompiler", "-fPIC",
                                "-use_fast_math", "-o", str(built), str(source)],
                               capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f"nvcc failed on {source}:\n{r.stderr}")
            os.replace(built, out)                    # atomic: parallel jobs may both build
    _lib = ctypes.CDLL(str(out))
    return _lib


def available() -> bool:
    """Whether :func:`primaries` can run here: an NVIDIA GPU, and the kernel or nvcc."""
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        _library()
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0
    except (RuntimeError, OSError):
        return False


# -- the primaries -------------------------------------------------------------------------------

def _statistics(masses):
    """f0's sign per mass: -1 (Bose) for the mesons below 0.7 GeV, +1 for the nucleons, 0
    (Boltzmann) for the rest, where it does not matter."""
    m = np.asarray(masses, dtype=float)
    return np.where(m < QUANTUM_MASS, -1.0, np.where(np.abs(m - 0.938) < 1e-3, 1.0, 0.0))


def _moments(T, m, sg, npt=400, pmax=6.0):
    """int d^3p/(2 pi hbarc)^3 of f0, f0 (1 - sg f0) and f0 (1 - sg f0) E^2 at each T [fm^-3 and
    GeV^2 fm^-3]."""
    x, w = np.polynomial.legendre.leggauss(npt)
    p, w = pmax * (x + 1) / 2, w * pmax / 2
    E = np.sqrt(p * p + m * m)
    f = 1 / (np.exp(E / T[:, None]) + sg)
    g = f * (1 - sg * f)
    c = 4 * np.pi / (2 * np.pi * HBARC) ** 3
    return c * (f * p * p) @ w, c * (g * p * p) @ w, c * (g * p * p * E * E) @ w


@functools.lru_cache(maxsize=8)
def _table(path):
    """A text table of iSS, read once."""
    t = np.loadtxt(path)
    t.flags.writeable = False
    return t


def _coefficients(tables):
    """iSS's 22-moment table at n_B = 0: e, shear, bulk (u u) and bulk (trace) coefficients."""
    t = _table(Path(tables) / DELTAF_TABLE)
    t = t[t[:, 1] == 0]
    return t[:, 0], t[:, 2], t[:, 3], t[:, 4]


def _hadron_gas_T(e, T, tables):
    """iSS replaces each cell's temperature by its hadron gas's at the cell's e (regulateEOS)."""
    t = _table(Path(tables) / HRG_TABLE)
    return np.where((e >= t[0, 0]) & (e <= t[-1, 0]), np.interp(e, t[:, 0], t[:, 3]), T)


def _prepare(cells, masses, tables, shear, bulk):
    """The kernel's inputs: cells sorted in eta_s, (n, 24) as in smooth_iss.cu's Cell, and the
    yield per cell and mass for one spin state."""
    cells = np.asarray(cells)
    if cells.ndim != 2 or cells.shape[1] != len(_C):
        raise ValueError(f"cells: need (N, {len(_C)}), SURFACE_CELL_COLUMNS; got {cells.shape}")
    if np.any(cells[:, [_C[k] for k in ("nB", "nQ", "nS", "muB", "muQ", "muS")]]):
        raise ValueError("this surface carries conserved charges; smooth_iss covers mu = 0 only")
    c = cells[cells[:, _C["T"]] > 0.05].astype(np.float64)
    c = c[np.argsort(c[:, _C["eta"]], kind="stable")]
    col = {k: c[:, i] for k, i in _C.items()}
    e, shear_c, uu, tr = _coefficients(tables)
    shear_c, uu, tr = (np.interp(col["e"], e, v) for v in (shear_c, uu, tr))
    tau, T = col["tau"], _hadron_gas_T(col["e"], col["T"], tables)
    S = np.column_stack([
        col["eta"], T, col["u0"], col["u1"], col["u2"], col["u3"],
        col["ds0"] * tau, col["ds1"] * tau, col["ds2"] * tau, col["ds3"],
        float(shear) * c[:, _C["pi00"]:_C["pi33"] + 1], float(bulk) * col["Pi"],
        shear_c, tr, uu - tr])
    Pi = S[:, 20]
    dsigma_u = np.maximum((S[:, 6:10] * S[:, 2:6]).sum(1), 0.0)       # iSS skips u.dsigma < 0
    m, sg = np.asarray(masses, dtype=float), _statistics(masses)
    N = np.zeros((len(c), len(m)))
    if len(c):
        grid = np.linspace(T.min() - 1e-6, T.max() + 1e-6, 200)
        x = (T - grid[0]) / (grid[1] - grid[0])                       # its place in the grid
        at = np.minimum(x.astype(np.intp), len(grid) - 2)
        x -= at
        for k in range(len(m)):
            n0, n1, n3 = (v[at] + x * np.diff(v)[at] for v in _moments(grid, m[k], sg[k]))
            bulk_n = Pi * (n1 * m[k] ** 2 * tr + n3 * (uu - tr))
            N[:, k] = dsigma_u * np.clip(n0 + bulk_n, 0.0, 2.0 * n0)  # RegVisYield 1
    return S, N, m, sg


#: the normalization's quadrature: |p|, cos(theta), phi points in the cell's rest frame
NORM_POINTS = (24, 16, 12)


def _norm_grid(m, T_max):
    """Quadrature of the normalization in the rest frame: |p| per mass, directions."""
    n_p, n_cos, n_phi = NORM_POINTS
    gx, gw = np.polynomial.legendre.leggauss(n_p)
    pmax = np.sqrt((m + 14 * T_max) ** 2 - m ** 2)[:, None]
    ct, wt = np.polynomial.legendre.leggauss(n_cos)
    phi = (np.arange(n_phi) + 0.5) * 2 * np.pi / n_phi
    st = np.sqrt(1 - ct ** 2)
    D = np.array([[s * np.cos(f), s * np.sin(f), z] for z, s in zip(ct, st) for f in phi])
    return pmax * (gx + 1) / 2, gw * pmax / 2, D, np.repeat(wt, n_phi) * 2 * np.pi / n_phi


def primaries(cells, masses, pt, y, phi, *, tables, shear=True, bulk=True):
    """dN/(dy pT dpT dphi) [GeV^-2] per spin state of iSS's primaries with the given masses, on
    the points (mass, pT, y, phi).  ``cells``: (N, 32), SURFACE_CELL_COLUMNS; ``tables``: iSS's
    iSS_tables; ``shear``, ``bulk``: delta f's terms (include_deltaf_shear, _bulk)."""
    S, N, m, sg = _prepare(cells, masses, tables, shear, bulk)
    y, pt, phi = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (y, pt, phi))
    out = np.zeros((len(m), len(pt), len(y), len(phi)))
    if not len(S):
        return out
    lib = _library()
    if len(m) * len(pt) > lib.smooth_iss_max_threads() or len(m) > lib.smooth_iss_max_masses():
        raise ValueError(f"{len(m)} masses x {len(pt)} pT: at most {lib.smooth_iss_max_threads()} "
                         f"together, and {lib.smooth_iss_max_masses()} masses")
    P, WP, D, WD = _norm_grid(m, S[:, 1].max())
    lo = np.searchsorted(S[:, 0], y - ETA_WINDOW)
    hi = np.searchsorted(S[:, 0], y + ETA_WINDOW)

    def f32(a):
        return np.ascontiguousarray(a, dtype=np.float32)

    def ptr(a):
        return a.ctypes.data_as(ctypes.c_void_p)

    a = [f32(v) for v in (S, N, m, sg, P, WP, D, WD, y, pt, np.cos(phi), np.sin(phi))]
    lo, hi = (np.ascontiguousarray(v, dtype=np.int32) for v in (lo, hi))
    err = lib.smooth_iss(ptr(a[0]), len(S), ptr(a[1]), ptr(a[2]), ptr(a[3]), len(m), ptr(a[4]),
                         ptr(a[5]), P.shape[1], ptr(a[6]), ptr(a[7]), len(D), ptr(a[8]), ptr(lo),
                         ptr(hi), len(y), ptr(a[9]), len(pt), ptr(a[10]), ptr(a[11]), len(phi),
                         ptr(out))
    if err:
        raise RuntimeError(f"smooth_iss: CUDA error {err}")
    return out


def _weight(S, E, px, py, pz, m, sg):
    """smooth_iss.cu's weight() in float64."""
    pds = E * S[:, 6] + px * S[:, 7] + py * S[:, 8] + pz * S[:, 9]
    Eu = E * S[:, 2] - px * S[:, 3] - py * S[:, 4] - pz * S[:, 5]
    f0 = 1 / (np.exp(Eu / S[:, 1]) + sg)
    q = (E, -px, -py, -pz)                                  # p_mu: contracts pi^{mu nu}
    pairs = [(a, b) for a in range(4) for b in range(a, 4)]
    W = sum((1 if a == b else 2) * q[a] * q[b] * S[:, 10 + k] for k, (a, b) in enumerate(pairs))
    df = (1 - sg * f0) * (W * S[:, 21] + S[:, 20] * (S[:, 22] * m * m + S[:, 23] * Eu ** 2))
    return np.where(pds > 0, f0 * pds, 0.0) * np.clip((1 + df) / 2, 0, 1)


def primaries_numpy(cells, masses, pt, y, phi, *, tables, shear=True, bulk=True):
    """:func:`primaries` in float64 on the CPU: the reference for its test.  Slow, for a few
    cells and points."""
    S, N, m, sg = _prepare(cells, masses, tables, shear, bulk)
    y, pt, phi = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (y, pt, phi))
    out = np.zeros((len(m), len(pt), len(y), len(phi)))
    if not len(S):
        return out
    P, WP, D, WD = _norm_grid(m, S[:, 1].max())
    u0, u = S[:, 2], S[:, 3:6]
    for k in range(len(m)):
        Z = np.zeros(len(S))
        for p, w in zip(P[k], WP[k]):
            E = np.sqrt(p * p + m[k] ** 2)
            for d, wd in zip(D, WD):
                up = u @ (p * d)
                q = up / (1 + u0) + E
                Z += w * wd * p * p / E * _weight(S, u0 * E + up, *(p * d[a] + q * u[:, a]
                                                                    for a in range(3)),
                                                  m[k], sg[k])
        A = np.divide(N[:, k], Z, out=np.zeros_like(Z), where=Z > 0)
        for iq, q in enumerate(pt):
            mT = np.sqrt(q * q + m[k] ** 2)
            for iy, yy in enumerate(y):
                near = np.abs(yy - S[:, 0]) <= ETA_WINDOW
                dy = yy - S[:, 0]
                for jf, f in enumerate(phi):
                    w = _weight(S, mT * np.cosh(dy), q * np.cos(f), q * np.sin(f),
                                mT * np.sinh(dy), m[k], sg[k])
                    out[k, iq, iy, jf] = (A * w)[near].sum()
    return out


# -- the job's settings --------------------------------------------------------------------------

def _music_input_value(text, key):
    for line in text.splitlines():
        words = line.split("#")[0].split()
        if len(words) >= 2 and words[0] == key:
            return words[1]
    return None


def check_settings(hadronize_xml, music_input) -> dict:
    """The settings of a job's iSS that matter here -> {"shear", "bulk"}; ValueError with the
    reason if the job uses something this module does not repeat.  ``hadronize_xml``: a parsed
    root, a path or the XML's text (a hadron file's ``hadronize_xml``); ``music_input``: its
    text (the file attribute of the same name).  Whether the job carries conserved charges is
    not read here: the job's XML overrides music_input's Include_Rhob, and :func:`primaries`
    refuses a surface with charges."""
    from pyglacier.hadronizer import HADRON_LIST

    if isinstance(hadronize_xml, bytes):
        hadronize_xml = hadronize_xml.decode()
    if isinstance(music_input, bytes):
        music_input = music_input.decode()
    if isinstance(hadronize_xml, ET.Element):
        root = hadronize_xml
    elif isinstance(hadronize_xml, str) and hadronize_xml.lstrip().startswith("<"):
        root = ET.fromstring(hadronize_xml)
    else:
        root = ET.parse(hadronize_xml).getroot()
    iss = root.find("SoftParticlization/iSS")
    if iss is None:
        raise ValueError("no <SoftParticlization><iSS> in the hadronize XML")

    def number(tag, default):
        return int(float((iss.findtext(tag) or str(default)).strip()))

    eos = _music_input_value(music_input, "EOS_to_use")
    if eos is None:
        raise ValueError("no EOS_to_use in the music_input")
    problems = []
    if HADRON_LIST.get(eos) != "SMASH":
        problems.append(f"EOS_to_use {eos}: only the EoS with the SMASH hadron list")
    for tag, want, default in (("hydro_mode", 2, 2), ("deltaf_type", 20, 1),
                               ("Perform_resonance_decays", 1, 0), ("decay_smash_list", 1, 0)):
        if number(tag, default) != want:
            problems.append(f"<{tag}> {number(tag, default)}: only {want}")
    if problems:
        raise ValueError("pyfnohydro3d.smooth_iss does not cover this job: " + "; ".join(problems))
    return {"shear": bool(number("include_deltaf_shear", 0)),
            "bulk": bool(number("include_deltaf_bulk", 0))}


class SmoothHadrons:
    """Mean hadron counts of iSS on a surface, in bins of (group, pT, y, phi), |y| < ``y_max``.

    ``tables``: iSS's iSS_tables (default: the X-SCAPE tree pyglacier finds); ``shear``,
    ``bulk``: delta f's terms.  The bins: ``pt_edges`` [GeV], ``dy``, ``nphi`` (from phi = 0).
    ``decay_samples``: decays per primary species and momentum point behind the decay table
    (made at first use, about 10 s on 12 cores, then cached; its noise is the only one left).
    Primaries within ``y_margin`` beyond ``y_max`` still feed the bins.  ``y_points``: the
    primaries' rapidities per bin (Gauss points); with one, at the
    centre, the heavy resonances of a small surface, and the difference of two large ones, are
    off by a few percent.

    Attributes: ``groups``, ``pt_edges``, ``y`` and ``phi`` (bin centres)."""

    def __init__(self, tables=None, *, shear=True, bulk=True, pt_edges=smooth_decays.PT_EDGES,
                 y_max=4.0, dy=0.5, nphi=32, y_margin=1.0, y_points=3, decay_samples=4000,
                 workers=None):
        if tables is None:
            from pyglacier import paths
            tables = paths.xscape_root() / "external_packages" / "iSS" / "iSS_tables"
        self.tables, self.shear, self.bulk = Path(tables), bool(shear), bool(bulk)
        self.groups, self.pt_edges = GROUPS, np.asarray(pt_edges, dtype=float)
        self.dy, self.nphi = float(dy), int(nphi)
        self._margin = int(round(y_margin / dy))
        half = int(round(y_max / dy))
        if abs(half * dy - y_max) > 1e-9:
            raise ValueError(f"y_max {y_max} is not a multiple of dy {dy}")
        self.y = (np.arange(-half, half) + 0.5) * dy
        self.phi = (np.arange(self.nphi) + 0.5) * 2 * np.pi / self.nphi
        table = smooth_decays.load_table(self.tables, cache_dir(), pt_edges=self.pt_edges,
                                         dy=self.dy, nphi=self.nphi, y_points=y_points,
                                         samples=decay_samples, workers=workers)
        self._pt_source = table["pt_nodes"]
        centres = (np.arange(-half - self._margin, half + self._margin) + 0.5) * dy
        self._y_source = centres[:, None] + table["y_nodes"]
        # (rapidity shift, phi harmonic, group and pT, primary node)
        R = np.fft.rfft(table["response"].astype(np.float64), axis=-1)
        self._response = np.ascontiguousarray(R.transpose(5, 6, 3, 4, 0, 1, 2).reshape(
            R.shape[5], R.shape[6], R.shape[3] * R.shape[4], -1))

    @classmethod
    def from_job(cls, hadronize_xml, music_input, tables=None, **kw):
        """With the delta f terms of a job's settings; refuses a job whose iSS does something
        else than repeated here (:func:`check_settings`)."""
        return cls(tables, **check_settings(hadronize_xml, music_input), **kw)

    def __call__(self, cells):
        """(group, pT, y, phi): the mean number of hadrons per event in each bin."""
        ny, bins = len(self.y), len(self._y_source)
        d = primaries(cells, smooth_decays.MASS_NODES, self._pt_source, self._y_source.ravel(),
                      self.phi, tables=self.tables, shear=self.shear, bulk=self.bulk)
        d = np.fft.rfft(d * 2 * np.pi / self.nphi, axis=-1)
        nm, nq, _, nf = d.shape
        d = d.reshape(nm, nq, bins, -1, nf).transpose(4, 0, 1, 3, 2).reshape(nf, -1, bins)
        # phi: a product per harmonic; y: the primaries of bin iy - shift feed bin iy
        out = np.zeros((nf, len(self.groups) * (len(self.pt_edges) - 1), ny), dtype=complex)
        reach = self._response.shape[0] // 2
        for shift in range(-reach, reach + 1):
            source = np.arange(ny) + self._margin - shift
            ok = (source >= 0) & (source < bins)
            if ok.any():
                out[:, :, ok] += self._response[shift + reach] @ d[:, :, source[ok]]
        out = out.reshape(nf, len(self.groups), -1, ny).transpose(1, 2, 3, 0)
        return np.fft.irfft(out, self.nphi, axis=-1)
