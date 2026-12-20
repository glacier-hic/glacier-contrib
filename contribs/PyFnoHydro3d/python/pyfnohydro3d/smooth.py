"""
pyfnohydro3d.smooth -- the smooth Cooper-Frye integral of a freeze-out surface, resolved in phi:
per species the spectrum dN/(dy pT dpT) and the complex flow vectors V_n(pT), without sampling
noise.

    out = flow_vectors(surface, orders=(2, 3))
    out["spectra"][s, k]          dN/(dy pT dpT) [GeV^-2] of species s at pT pt[k], |y| < y_half
    out["V"][n][s, k]             int dphi e^{i n phi} dN/(dy pT dpT dphi)   (complex)
    v_n(pT) = |V_n| / V_0,  Psi_n = arg(V_n) / n     (V_0 = the spectrum)

The integrand is pyglacier.cooper_frye's (iSS's emission function on the surface as iSS gets
it): Boltzmann f0, the ideal part only, direct (thermal) pi+, K+, p, mu = 0.  With
p.u = mT T c - pT u_perp cos(phi - phi_u), a = pT u_perp / T, the phi integrals are Bessel
functions per cell:

    int dphi e^{i n phi} e^{a cos(phi - phi_u)} = 2 pi I_n(a) e^{i n phi_u}

and the flux term pT (d1 cos phi + d2 sin phi) gives I_{n+1} and I_{n-1} the same way, so
V_n is a sum over cells; V_0 is exactly ``pyglacier.cooper_frye.spectra``.  Absolute values
differ from iSS (no resonance decays, Boltzmann, no delta f): use the ratios between two
evolutions (MUSIC and an FNO prediction of the same event), where these simplifications
cancel.
"""

from __future__ import annotations

import numpy as np

__all__ = ["flow_vectors", "integrated_vn", "PT_GRID", "SPECIES"]

HBARC = 0.19733
#: (name, mass [GeV], degeneracy): pyglacier.cooper_frye's species
SPECIES = (("pi+", 0.13957, 1.0), ("K+", 0.49368, 1.0), ("p", 0.93827, 2.0))
PT_GRID = np.linspace(0.1, 3.0, 30)
COLS = ("tau", "x", "y", "eta", "ds0", "ds1", "ds2", "ds3", "u0", "u1", "u2", "u3", "e", "T")


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def flow_vectors(surface, *, orders=(2, 3), yc=0.0, y_half=0.5, ny=5, eta_cut=3.0,
                 pt_grid=None, chunk=None, backend="auto"):
    """Spectra and complex flow vectors of one surface ((N, 32), SURFACE_CELL_COLUMNS),
    averaged over |y - yc| < y_half (``ny`` Gauss-Legendre points), from the cells within
    |eta - yc| < eta_cut.  Returns a dict: ``pt``, ``species`` (names), ``spectra``
    (species, pT) [GeV^-2], ``V`` {n: complex (species, pT)} for each n in ``orders``,
    ``backend`` (the one that ran).

    ``backend``: "torch" (float64 on the GPU; "auto" when CUDA is there) or "numpy"; the two
    agree to about 1e-12 relative.  ``chunk``: cells per step (default 100k numpy, 200k torch)."""
    if backend == "auto":
        backend = "torch" if _cuda() else "numpy"
    if backend not in ("numpy", "torch"):
        raise ValueError(f"backend {backend!r}: 'auto', 'numpy' or 'torch'")
    pt = PT_GRID if pt_grid is None else np.asarray(pt_grid, dtype=np.float64)
    if backend == "torch":
        return _flow_vectors_torch(surface, orders=orders, yc=yc, y_half=y_half, ny=ny,
                                   eta_cut=eta_cut, pt=pt, chunk=chunk or 200_000)
    from scipy.special import ive
    chunk = chunk or 100_000

    orders = tuple(int(n) for n in orders)
    c = {k: surface[:, i].astype(np.float64) for i, k in enumerate(COLS)}
    keep = (np.abs(c["eta"] - yc) < eta_cut) & (c["T"] > 0)
    c = {k: v[keep] for k, v in c.items()}
    xg, wg = np.polynomial.legendre.leggauss(int(ny))
    ys, wy = yc + y_half * xg, wg / 2.0
    mTs = [np.sqrt(pt ** 2 + m * m) for _, m, _ in SPECIES]
    need = sorted({abs(k) for n in (0,) + orders for k in (n - 1, n, n + 1)})
    acc = {n: np.zeros((len(SPECIES), len(pt)), dtype=np.complex128) for n in (0,) + orders}
    ncell = len(c["tau"])
    for s0 in range(0, ncell, int(chunk)):
        sl = slice(s0, s0 + int(chunk))
        tau, eta, T = c["tau"][sl], c["eta"][sl], c["T"][sl]
        da0, da1, da2, da3 = (c[f"ds{k}"][sl] for k in range(4))
        u0, u1, u2, u3 = (c[f"u{k}"][sl] for k in range(4))
        uperp = np.hypot(u1, u2)
        phiu = np.arctan2(u2, u1)
        a = pt[:, None] * (uperp / T)[None, :]                 # (pT, cells)
        Ie = {k: ive(k, a) for k in need}                       # I_k(a) e^{-a}
        rot = {k: np.exp(1j * k * phiu) for k in {m for n in (0,) + orders
                                                   for m in (n - 1, n, n + 1)}}
        dm, dp = (da1 - 1j * da2) * tau, (da1 + 1j * da2) * tau  # flux, with tau
        for y, w in zip(ys, wy):
            ch, sh = np.cosh(y - eta), np.sinh(y - eta)
            cA = (ch * u0 - sh * u3) / T
            g0 = (ch * da0 + sh * da3 / tau) * tau
            for js, mT in enumerate(mTs):
                E = np.exp(a - mT[:, None] * cA[None, :])       # e^{-p.u/T} e^{-a cos}/I scale
                for n in (0,) + orders:
                    term = (2.0 * mT) * ((E * Ie[abs(n)]) @ (g0 * rot[n]))
                    term += pt * (((E * Ie[abs(n + 1)]) @ (dm * rot[n + 1]))
                                  + ((E * Ie[abs(n - 1)]) @ (dp * rot[n - 1])))
                    acc[n][js] += w * term
    # acc = (1/pi) int dphi e^{i n phi} (...): 2 pi I_n for the mT term, pi I_{n+-1} for the
    # two halves of the flux term; V_n = g/(2 pi)^3 int dphi e^{i n phi} (...) / hbarc^3
    pref = np.array([g for _, _, g in SPECIES])[:, None] * np.pi / (2 * np.pi) ** 3 / HBARC ** 3
    V = {n: acc[n] * pref for n in (0,) + orders}
    return {"pt": pt, "species": [s for s, _, _ in SPECIES], "spectra": V[0].real,
            "V": {n: V[n] for n in orders}, "backend": "numpy"}


#: below this argument the scaled Bessel functions come from their power series, above it
#: from the upward recurrence (stable there: the orders needed are far below the argument)
_SERIES_MAX_A = 12.0
_SERIES_TERMS = 48


def _ive_torch(nmax, a):
    """[I_k(a) e^{-a} for k = 0..nmax] of a float64 tensor a >= 0 (torch).  I_0, I_1 from
    torch.special; higher orders: the power series for a <= 12, else the upward recurrence
    I_{k+1} = I_{k-1} - (2k/a) I_k (stable for k < a; nmax is a few)."""
    import torch
    from torch.special import i0e, i1e
    out = [i0e(a), i1e(a)]
    if nmax < 2:
        return out[:nmax + 1]
    big = torch.where(a > _SERIES_MAX_A, a, torch.full_like(a, _SERIES_MAX_A + 1.0))
    up = list(out)
    for k in range(1, nmax):
        up.append(up[k - 1] - (2.0 * k / big) * up[k])
    small = torch.where(a <= _SERIES_MAX_A, a, torch.zeros_like(a))
    h2, damp = (small / 2.0) ** 2, torch.exp(-small)
    lead = torch.ones_like(small)                       # (a/2)^k / k!, k = 0, 1, ...
    for k in range(nmax + 1):
        if k >= 2:
            term = lead.clone()
            acc = lead.clone()
            for j in range(_SERIES_TERMS):
                term = term * h2 / ((j + 1) * (j + 1 + k))
                acc = acc + term
            out.append(torch.where(a <= _SERIES_MAX_A, acc * damp, up[k]))
        lead = lead * (small / 2.0) / (k + 1)
    return out


def _flow_vectors_torch(surface, *, orders, yc, y_half, ny, eta_cut, pt, chunk):
    """flow_vectors on the GPU: the same sums as the numpy path, float64, the complex
    products split into their real and imaginary parts."""
    import torch
    dev = torch.device("cuda")
    orders = tuple(int(n) for n in orders)
    surface = np.asarray(surface)
    keep = (np.abs(surface[:, COLS.index("eta")] - yc) < eta_cut) & (surface[:, COLS.index("T")] > 0)
    sub = torch.as_tensor(surface[keep][:, :len(COLS)], dtype=torch.float64, device=dev)
    c = {k: sub[:, i] for i, k in enumerate(COLS)}
    ptt = torch.as_tensor(pt, dtype=torch.float64, device=dev)
    xg, wg = np.polynomial.legendre.leggauss(int(ny))
    ys, wy = yc + y_half * xg, wg / 2.0
    mTs = [torch.sqrt(ptt ** 2 + m * m) for _, m, _ in SPECIES]
    ns = (0,) + orders
    nmax = max(abs(k) for n in ns for k in (n - 1, n, n + 1))
    rots = sorted({m for n in ns for m in (n - 1, n, n + 1)})
    acc_re = {n: torch.zeros((len(SPECIES), len(pt)), dtype=torch.float64, device=dev) for n in ns}
    acc_im = {n: torch.zeros_like(acc_re[n]) for n in ns}
    ncell = sub.shape[0]
    for s0 in range(0, ncell, int(chunk)):
        sl = slice(s0, s0 + int(chunk))
        tau, eta, T = c["tau"][sl], c["eta"][sl], c["T"][sl]
        da0, da1, da2, da3 = (c[f"ds{k}"][sl] for k in range(4))
        u0, u1, u2, u3 = (c[f"u{k}"][sl] for k in range(4))
        uperp = torch.hypot(u1, u2)
        phiu = torch.atan2(u2, u1)
        a = ptt[:, None] * (uperp / T)[None, :]                       # (pT, cells)
        Ie = _ive_torch(nmax, a)
        cos = {k: torch.cos(k * phiu) for k in rots}
        sin = {k: torch.sin(k * phiu) for k in rots}
        # dm = (da1 - i da2) tau, dp = (da1 + i da2) tau
        d1, d2 = da1 * tau, da2 * tau
        for y, w in zip(ys, wy):
            ch, sh = torch.cosh(y - eta), torch.sinh(y - eta)
            cA = (ch * u0 - sh * u3) / T
            g0 = (ch * da0 + sh * da3 / tau) * tau
            for js, mT in enumerate(mTs):
                E = torch.exp(a - mT[:, None] * cA[None, :])
                for n in ns:
                    M0, Mp, Mm = E * Ie[abs(n)], E * Ie[abs(n + 1)], E * Ie[abs(n - 1)]
                    # (2 mT) M0 @ (g0 e^{i n phi}) + pT [Mp @ (dm e^{i(n+1)phi}) + Mm @ (dp e^{i(n-1)phi})]
                    re = (2.0 * mT) * (M0 @ (g0 * cos[n]))
                    im = (2.0 * mT) * (M0 @ (g0 * sin[n]))
                    cp, sp, cm, sm = cos[n + 1], sin[n + 1], cos[n - 1], sin[n - 1]
                    re = re + ptt * (Mp @ (d1 * cp + d2 * sp) + Mm @ (d1 * cm - d2 * sm))
                    im = im + ptt * (Mp @ (d1 * sp - d2 * cp) + Mm @ (d1 * sm + d2 * cm))
                    acc_re[n][js] += w * re
                    acc_im[n][js] += w * im
    pref = np.array([g for _, _, g in SPECIES])[:, None] * np.pi / (2 * np.pi) ** 3 / HBARC ** 3
    V = {n: (acc_re[n].cpu().numpy() + 1j * acc_im[n].cpu().numpy()) * pref for n in ns}
    return {"pt": pt, "species": [s for s, _, _ in SPECIES], "spectra": V[0].real,
            "V": {n: V[n] for n in orders}, "backend": "torch"}


def integrated_vn(fv, n, *, species=None, pt_min=0.2, pt_max=3.0):
    """pT-integrated v_n and Psi_n of ``flow_vectors``' output, over ``species`` (default
    all; names) and pt_min < pT < pt_max (trapezoid in pT dpT).  Returns (v_n, Psi_n)."""
    pt = fv["pt"]
    sel = [i for i, s in enumerate(fv["species"]) if species is None or s in species]
    m = (pt >= pt_min) & (pt <= pt_max)
    w = pt[m]
    num = sum(np.trapezoid(fv["V"][n][i][m] * w, pt[m]) for i in sel)
    den = sum(np.trapezoid(fv["spectra"][i][m] * w, pt[m]) for i in sel)
    return float(np.abs(num) / den), float(np.angle(num) / n)
