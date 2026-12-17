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


def flow_vectors(surface, *, orders=(2, 3), yc=0.0, y_half=0.5, ny=5, eta_cut=3.0,
                 pt_grid=None, chunk=100_000):
    """Spectra and complex flow vectors of one surface ((N, 32), SURFACE_CELL_COLUMNS),
    averaged over |y - yc| < y_half (``ny`` Gauss-Legendre points), from the cells within
    |eta - yc| < eta_cut.  Returns a dict: ``pt``, ``species`` (names), ``spectra``
    (species, pT) [GeV^-2], ``V`` {n: complex (species, pT)} for each n in ``orders``."""
    from scipy.special import ive

    pt = PT_GRID if pt_grid is None else np.asarray(pt_grid, dtype=np.float64)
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
            "V": {n: V[n] for n in orders}}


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
