"""
smooth_phi.py -- smooth Cooper-Frye resolved in the hadrons' azimuth: dN/(dy pT dpT dphi) of a
freeze-out surface without sampling noise, the azimuth-resolved form of
liquefier_frame_test/smooth_cf.py (the same simplifications: Boltzmann, the ideal part, direct
hadrons, mu = 0; the same species, a coarser pT grid).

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
SPECIES, HBARC = scf.SPECIES, scf.HBARC
#: pT at the centres of 0.25 GeV cells up to 5 GeV, whose edges include the comparison's bin
#: edges 0.5, 1, 2, 4 GeV (coarser than smooth_cf's 30 points: the azimuth costs 24 times more)
PT_GRID = np.arange(0.125, 5.0, 0.25)


def spectra_phi(cells, yc, phis, eta_cut=None, backend="auto", chunk=None, precision=None):
    """(species, pT, phi) dN/(dy pT dpT dphi) at rapidity yc and azimuths phis of one surface
    (N, 32); cells farther than eta_cut from yc in eta are skipped (None: all).  precision
    'single' (the torch default: float32 terms, each chunk's sum added in float64; the GPU's
    float64 is slow) or 'double'."""
    c = {k: np.asarray(cells[:, i], np.float64) for i, k in enumerate(scf.COLS)}
    keep = c["T"] > 0
    if eta_cut is not None:
        keep &= np.abs(c["eta"] - yc) < eta_cut
    c = {k: v[keep] for k, v in c.items()}
    if backend == "auto":
        backend = "torch" if scf._cuda() else "numpy"
    if precision is None:
        precision = "single" if backend == "torch" else "double"
    if backend == "torch":
        import torch
        xp, dev = torch, torch.device("cuda")
        dt = torch.float32 if precision == "single" else torch.float64

        def arr(v):
            return torch.as_tensor(np.asarray(v), dtype=dt, device=dev)
        chunk = chunk or (50_000 if precision == "single" else 200_000)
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
            v = val.double().cpu().numpy() if backend == "torch" else val
            out[js] += g / (2 * np.pi) ** 3 * v / HBARC ** 3
    return out


class GPUSurface:
    """A surface on the GPU for many spectra_phi calls at one set of azimuths: the columns
    and the y-independent azimuth terms are uploaded / computed once (torch, float32 terms,
    float64 sums per chunk).  spectra(yc) equals spectra_phi(cells, yc, phis, eta_cut)."""

    def __init__(self, cells, phis, chunk=50_000):
        import torch
        self.torch, self.dev, self.chunk = torch, torch.device("cuda"), chunk
        c = np.asarray(cells, np.float64)
        c = c[c[:, 13] > 0]
        t = lambda v: torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float32,
                                      device=self.dev)
        self.tau, self.eta, self.T = t(c[:, 0]), t(c[:, 3]), t(c[:, 13])
        self.d0, self.d3 = t(c[:, 4]), t(c[:, 7])
        self.u0, self.u3 = t(c[:, 8]), t(c[:, 11])
        ph = t(phis)
        cph, sph = torch.cos(ph), torch.sin(ph)
        self.b = (t(c[:, 9])[:, None] * cph + t(c[:, 10])[:, None] * sph) / self.T[:, None]
        self.q = (t(c[:, 5])[:, None] * cph + t(c[:, 6])[:, None] * sph) * self.tau[:, None]
        self.pT = t(PT_GRID)
        self.mTs = [t(np.sqrt(PT_GRID ** 2 + m * m)) for _, m, _ in SPECIES]
        self.nphi = len(phis)

    def spectra(self, yc, eta_cut=None):
        torch = self.torch
        sel = (torch.abs(self.eta - yc) < eta_cut) if eta_cut is not None else None
        idx = torch.nonzero(sel).flatten() if sel is not None else None
        n = len(self.tau) if idx is None else len(idx)
        out = np.zeros((len(SPECIES), len(PT_GRID), self.nphi))
        pT = self.pT
        for s0 in range(0, n, self.chunk):
            k = (slice(s0, s0 + self.chunk) if idx is None else idx[s0:s0 + self.chunk])
            tau, eta, T = self.tau[k], self.eta[k], self.T[k]
            ch, sh = torch.cosh(yc - eta), torch.sinh(yc - eta)
            cA = (ch * self.u0[k] - sh * self.u3[k]) / T
            g0 = (ch * self.d0[k] + sh * self.d3[k] / tau) * tau
            pb = pT[:, None, None] * self.b[k][None]                       # (pT, c, phi)
            pq = pT[:, None, None] * self.q[k][None]
            for js, (_, _, g) in enumerate(SPECIES):
                mT = self.mTs[js]
                E = torch.exp(pb - mT[:, None, None] * cA[None, :, None])
                val = (E * (mT[:, None, None] * g0[None, :, None] + pq)).sum(dim=1)
                out[js] += g / (2 * np.pi) ** 3 * val.double().cpu().numpy() / HBARC ** 3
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
    scf.Y_HALF, scf.NY, scf.PT_GRID = 1e-5, 1, PT_GRID
    ref = scf.spectra(cells, 0.0, backend="numpy")
    print("phi integral / smooth_cf - 1:", np.max(np.abs(s.sum(-1) * (2 * np.pi / 360) / ref - 1)))
