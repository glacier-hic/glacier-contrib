"""jetscape.surface_summary -- volume and flow summaries of a freeze-out surface (the cells of
particlize_h5.SURFACE_COLUMNS): the volume, its distributions in tau, eta and the radial flow, the
mean radial flow and viscous fields at mid-rapidity.  Until GLACIER step 4(c) in
example/hydro_hist_vs_surface/analyze.py, which production's prod_AuAu_0_10_jet/
music_cpu_gpu_hadrons.py loaded by its path."""

from __future__ import annotations

import numpy as np

TAU_EDGES = np.linspace(0, 16, 33)       # 0.5 fm/c: whole multiples of both surfaces' 0.1 fm/c steps
ETAS_EDGES = np.linspace(-6, 6, 25)
UR_EDGES = np.linspace(0, 1.5, 31)


def surface_observables(c, deta):
    """Volume and flow summaries of one surface (N, 32) (SURFACE_COLUMNS)."""
    tau, eta = c[:, 0].astype(np.float64), c[:, 3].astype(np.float64)
    ds, u = c[:, 4:8].astype(np.float64), c[:, 8:12].astype(np.float64)
    dV = tau * (ds[:, 0] * u[:, 0] + ds[:, 1] * u[:, 1] + ds[:, 2] * u[:, 2]) + ds[:, 3] * u[:, 3]
    out = {"n_cells": len(c), "V": dV.sum(), "V_neg": dV[dV < 0].sum()}
    out["dVdtau"] = np.histogram(tau, TAU_EDGES, weights=dV)[0] / np.diff(TAU_EDGES)
    K = 8                                     # spread each cell over its eta width
    sub = (np.arange(K) + 0.5) / K - 0.5
    out["dVdeta"] = (np.histogram((eta[:, None] + deta * sub[None, :]).ravel(), ETAS_EDGES,
                                  weights=np.repeat(dV / K, K))[0] / np.diff(ETAS_EDGES))
    mid = np.abs(eta) < 1
    ur = np.hypot(u[:, 1], u[:, 2])
    out["dVdur"] = np.histogram(ur[mid], UR_EDGES, weights=dV[mid])[0]
    w = dV[mid]
    out["mean_ur"] = float((ur[mid] * w).sum() / w.sum())
    # viscous fields, raw [GeV/fm^3]: the pressure column of MUSIC's in-memory surface is
    # not usable (PLAN_particlize_h5.md), so the notebook divides by e + P at T_sw from the EoS
    pi = c[mid, 21:31].astype(np.float64)
    p00, p01, p02, p03, p11, p12, p13, p22, p23, p33 = pi.T
    pipi = (p00 ** 2 + p11 ** 2 + p22 ** 2 + p33 ** 2
            - 2 * (p01 ** 2 + p02 ** 2 + p03 ** 2) + 2 * (p12 ** 2 + p13 ** 2 + p23 ** 2))
    out["Pi_mean"] = float((c[mid, 31] * w).sum() / w.sum())
    out["pipi_mean"] = float((np.sqrt(np.clip(pipi, 0, None)) * w).sum() / w.sum())
    return out
