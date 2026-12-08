"""
jetscape.cooper_frye -- hadron spectra without sampling noise: a smooth Cooper-Frye integral over a
freeze-out surface (until GLACIER step 4(c) example/liquefier_frame_test/smooth_cf.py, which keeps
its command line for the frame study and imports this module; the 2+1D wake's
prod_AuAu_0_10_jet/wake_2d_smooth.py uses it too).

spectra(cells, yc): per species (direct pi+, K+, p), dN/(dy pT dpT) on PT_GRID within
|y - y_c| < y_half (default Y_HALF) of one surface's cells within |eta - y_c| < eta_cut (default
ETA_CUT).

The integrand is iSS's (emissionfunction.cpp, the surface fields as iSS receives them from
X-SCAPE: particlize_h5.SURFACE_COLUMNS):

    dN/dy d^2pT = g / (2 pi)^3 sum_cells tau f0(p.u / T) (pt da0 + px da1 + py da2 + pz da3 / tau)

with pt = mT cosh(y - eta), pz = mT sinh(y - eta), p.u = pt u0 - px u1 - py u2 - pz u3.
Simplifications, the same in every frame (so they cancel in frame comparisons): Boltzmann f0
(the phi integral then analytic: I0 and I1), the ideal part only (no shear or bulk delta f),
direct (thermal) hadrons only (no resonance decays), mu = 0.  Units: dN/(dy pT dpT) per event
[GeV^-2], the surface's da [fm^3] converted with hbar c.
"""
from __future__ import annotations

import numpy as np

HBARC = 0.19733
SPECIES = (("pi+", 0.13957, 1.0), ("K+", 0.49368, 1.0), ("p", 0.93827, 2.0))
PT_GRID = np.linspace(0.1, 4.0, 30)
Y_HALF = 1.0
NY = 7                                     # Gauss-Legendre points in |y - y_c| < Y_HALF
ETA_CUT = 3.0                              # cells farther than this from y_c in eta: negligible
COLS = ("tau", "x", "y", "eta", "ds0", "ds1", "ds2", "ds3", "u0", "u1", "u2", "u3", "e", "T")


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def spectra(cells, yc, chunk=None, backend="auto", y_half=None, eta_cut=None, ny=None,
            pt_grid=None):
    """(species, pT) dN/(dy pT dpT) averaged over |y - yc| < y_half (default Y_HALF), one surface
    (N, 32), its cells within |eta - yc| < eta_cut (default ETA_CUT); ny Gauss-Legendre points
    in y (default NY), pt_grid the pT values (default PT_GRID).

    With pt = mT cosh(y - eta), pz = mT sinh(y - eta) the integrand per cell is
        tau exp(a - mT c) [mT g0 I0e(a) + pT g1 I1e(a)],   a = pT u_perp / T,
        c = (cosh u0 - sinh u3) / T,  g0 = cosh da0 + sinh da3 / tau,  g1 = da_perp
    (I0e, I1e the scaled Bessels): the Bessels depend on neither the species nor y, so they
    are computed once per cell and pT, and the sum over cells is a matrix-vector product.
    backend "torch" (float64 on the GPU; "auto" when CUDA is there) or "numpy"; the two
    agree with each other and with the loop before (Bessels per species and y) to ~1e-12 in
    the wake (jet - background).  A 1e6-cell surface: ~0.5-1 s with torch on a GB10, ~4.5 s
    with numpy, ~30 s before."""
    y_half = Y_HALF if y_half is None else y_half
    eta_cut = ETA_CUT if eta_cut is None else eta_cut
    ny = NY if ny is None else ny
    pt_grid = PT_GRID if pt_grid is None else pt_grid
    c = {k: cells[:, i].astype(np.float64) for i, k in enumerate(COLS)}
    keep = (np.abs(c["eta"] - yc) < eta_cut) & (c["T"] > 0)
    c = {k: v[keep] for k, v in c.items()}
    if backend == "auto":
        backend = "torch" if _cuda() else "numpy"
    xg, wg = np.polynomial.legendre.leggauss(ny)
    ys = yc + y_half * xg
    wy = wg / 2.0                                       # average over the window
    if backend == "torch":
        import torch
        xp = torch
        dev = torch.device("cuda")

        def arr(v):
            return torch.as_tensor(v, dtype=torch.float64, device=dev)
        from torch.special import i0e, i1e
        chunk = chunk or 1_000_000
    else:
        xp = np
        from scipy.special import i0e, i1e

        def arr(v):
            return np.asarray(v, dtype=np.float64)
        chunk = chunk or 200_000
    pT = arr(pt_grid)
    mTs = [arr(np.sqrt(pt_grid ** 2 + m * m)) for _, m, _ in SPECIES]
    out = np.zeros((len(SPECIES), len(pt_grid)))
    n = len(c["tau"])
    for s0 in range(0, n, chunk):
        sl = slice(s0, s0 + chunk)
        tau, eta, T = (arr(c[k][sl]) for k in ("tau", "eta", "T"))
        da0, da1, da2, da3 = (arr(c[k][sl]) for k in ("ds0", "ds1", "ds2", "ds3"))
        u0, u1, u2, u3 = (arr(c[k][sl]) for k in ("u0", "u1", "u2", "u3"))
        uperp = xp.hypot(u1, u2)
        phiu = xp.arctan2(u2, u1)
        dperp = da1 * xp.cos(phiu) + da2 * xp.sin(phiu)    # the in-flow part of (da1, da2)
        a = pT[:, None] * (uperp / T)[None, :]             # (pT, cells): the Bessel argument
        Q0, Q1 = i0e(a), i1e(a)
        g1 = dperp * tau
        acc = [0.0] * len(SPECIES)
        for y, w in zip(ys, wy):
            ch, sh = xp.cosh(y - eta), xp.sinh(y - eta)
            cA = (ch * u0 - sh * u3) / T                   # p.u = mT T cA - pT u_perp cos
            g0 = (ch * da0 + sh * da3 / tau) * tau
            for js, mT in enumerate(mTs):
                E = xp.exp(a - mT[:, None] * cA[None, :])   # e^{-(p.u)/T} / e^{a}
                acc[js] = acc[js] + w * (mT * ((E * Q0) @ g0) + pT * ((E * Q1) @ g1))
        for js, (_, _, g) in enumerate(SPECIES):
            v = acc[js].cpu().numpy() if backend == "torch" else acc[js]
            out[js] += g / (2 * np.pi) ** 2 * v / HBARC ** 3   # 2 pi from phi, (2 pi)^3
    return out
