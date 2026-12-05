"""
smooth_phi.py -- smooth Cooper-Frye resolved in the hadrons' azimuth: dN/(dy pT dpT dphi) of a
freeze-out surface without sampling noise, the azimuth-resolved form of
liquefier_frame_test/smooth_cf.py (the same simplifications: Boltzmann, the ideal part, direct
hadrons, mu = 0; the same species and pT grid).

    from smooth_phi import spectra_phi, SPECIES, PT_GRID
    s = spectra_phi(cells, y_c, phis)            # (species, pT, phi) at rapidity y_c

Per cell, with pt = mT cosh(y - eta), pz = mT sinh(y - eta):
    dN/(dy pT dpT dphi) = g / (2 pi)^3 sum tau exp(-(p.u) / T) (p.d sigma)
    p.u = mT (cosh(y - eta) u0 - sinh(y - eta) u3) - pT u_perp cos(phi - phi_u)
    p.d sigma = mT (cosh(y - eta) ds0 + sinh(y - eta) ds3 / tau) + pT (ds1 cos phi + ds2 sin phi)
(the surface's tau-eta components as particlize_h5.SURFACE_COLUMNS hold them).  The phi integral
of it is smooth_cf.spectra (checked in __main__).
"""
from __future__ import annotations

import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "_smooth_cf", os.path.join(os.path.dirname(HERE), "liquefier_frame_test", "smooth_cf.py"))
scf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scf)
SPECIES, PT_GRID, HBARC = scf.SPECIES, scf.PT_GRID, scf.HBARC


def spectra_phi(cells, yc, phis, eta_cut=None, backend="auto", chunk=None):
    """(species, pT, phi) dN/(dy pT dpT dphi) at rapidity yc and azimuths phis of one surface
    (N, 32); cells farther than eta_cut from yc in eta are skipped (None: all)."""
    c = {k: np.asarray(cells[:, i], np.float64) for i, k in enumerate(scf.COLS)}
    keep = c["T"] > 0
    if eta_cut is not None:
        keep &= np.abs(c["eta"] - yc) < eta_cut
    c = {k: v[keep] for k, v in c.items()}
    if backend == "auto":
        backend = "torch" if scf._cuda() else "numpy"
    if backend == "torch":
        import torch
        xp, dev = torch, torch.device("cuda")

        def arr(v):
            return torch.as_tensor(np.asarray(v), dtype=torch.float64, device=dev)
        chunk = chunk or 200_000
    else:
        xp = np

        def arr(v):
            return np.asarray(v, dtype=np.float64)
        chunk = chunk or 20_000
    pT = arr(PT_GRID)
    ph = arr(phis)
    cph, sph = xp.cos(ph), xp.sin(ph)
    mTs = [arr(np.sqrt(PT_GRID ** 2 + m * m)) for _, m, _ in SPECIES]
    out = np.zeros((len(SPECIES), len(PT_GRID), len(phis)))
    n = len(c["tau"])
    for s0 in range(0, n, chunk):
        sl = slice(s0, s0 + chunk)
        tau, eta, T = (arr(c[k][sl]) for k in ("tau", "eta", "T"))
        d0, d1, d2, d3 = (arr(c[k][sl]) for k in ("ds0", "ds1", "ds2", "ds3"))
        u0, u1, u2, u3 = (arr(c[k][sl]) for k in ("u0", "u1", "u2", "u3"))
        ch, sh = xp.cosh(yc - eta), xp.sinh(yc - eta)
        cA = (ch * u0 - sh * u3) / T                      # (cells)
        g0 = (ch * d0 + sh * d3 / tau) * tau              # the mT part of p.d sigma, x tau
        # pT u_perp cos(phi - phi_u) / T = pT (u1 cos phi + u2 sin phi) / T
        b = (u1[:, None] * cph[None, :] + u2[:, None] * sph[None, :]) / T[:, None]   # (c, phi)
        q = (d1[:, None] * cph[None, :] + d2[:, None] * sph[None, :]) * tau[:, None]  # (c, phi)
        for js, (_, _, g) in enumerate(SPECIES):
            mT = mTs[js]
            # exponent (pT, cells, phi): pT b - mT cA
            ex = pT[:, None, None] * b[None] - mT[:, None, None] * cA[None, :, None]
            E = xp.exp(ex)
            val = (E * (mT[:, None, None] * g0[None, :, None]
                        + pT[:, None, None] * q[None])).sum(axis=1)                  # (pT, phi)
            v = val.cpu().numpy() if backend == "torch" else val
            out[js] += g / (2 * np.pi) ** 3 * v / HBARC ** 3
    return out


if __name__ == "__main__":                                     # a check against smooth_cf
    rng = np.random.default_rng(1)
    n = 500
    cells = np.zeros((n, 32))
    cells[:, 0] = rng.uniform(5, 9, n)
    cells[:, 1:3] = rng.normal(0, 4, (n, 2))
    cells[:, 3] = rng.normal(0, 0.5, n)
    cells[:, 4] = rng.uniform(0.1, 1, n)
    cells[:, 5:7] = rng.normal(0, 0.3, (n, 2))
    cells[:, 7] = rng.normal(0, 0.05, n)
    ux, uy = rng.normal(0, 0.6, (2, n))
    cells[:, 9], cells[:, 10] = ux, uy
    cells[:, 8] = np.sqrt(1 + ux ** 2 + uy ** 2)
    cells[:, 13] = 0.136
    phis = np.linspace(0, 2 * np.pi, 361)[:-1]
    s = spectra_phi(cells, 0.0, phis, backend="numpy")
    scf.Y_HALF, scf.NY = 1e-5, 1
    ref = scf.spectra(cells, 0.0, backend="numpy")
    print("phi integral / smooth_cf - 1:", np.max(np.abs(s.sum(-1) * (2 * np.pi / 360) / ref - 1)))
