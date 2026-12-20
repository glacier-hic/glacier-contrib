"""
pyfnohydro3d.surface -- checks of a freeze-out surface against its evolution.

``surface_summary`` gives, per surface: the cell count, T and tau ranges, the lab energy that
flows out through it (ideal T^{mu nu} from the cells' e, P, u), the energy of the hot region
(T > T_sw) at tau_0, and the hot cells on the grid's edges (where the surface stays open: the
fluid leaves the grid there) and in its last frame.  Energy through the surface and at tau_0
agree to a few per cent for a closed surface (MUSIC AuAu_0_10_v1: 2.7 %); both use the ideal
T^{mu nu} (the stored fields hold no viscous stress), so they need not agree exactly.  The
energy is also split by |eta_s| window: near the grid's eta edges (|eta_s| > 4) the surface is
open and a prediction's few extreme cells sit, while mid-rapidity hadrons come from
|eta_s| < 4.  Comparing the numbers of a MUSIC event and of its FNO prediction is the point.
"""

from __future__ import annotations

import numpy as np

__all__ = ["columns", "energy_flux", "initial_energy", "edge_report", "surface_summary",
           "ETA_WINDOWS"]


def columns(surface):
    """The surface's columns by name (float64), ``SURFACE_CELL_COLUMNS``."""
    from pyglacier.pyjetscape_core import SURFACE_CELL_COLUMNS
    s = np.asarray(surface, dtype=np.float64)
    return {n: s[:, i] for i, n in enumerate(SURFACE_CELL_COLUMNS)}


#: |eta_s| windows of the energy split: the eta edges hold the open part of the surface
ETA_WINDOWS = ((0.0, 1.0), (1.0, 3.0), (3.0, 4.0), (4.0, np.inf))


def energy_flux(surface, by_eta=False):
    """Lab energy through the surface [GeV]: sum of tau J^mu dsigma_mu with
    J^mu = T^{mu nu} xi_nu, xi the lab time direction (cosh eta, 0, 0, tau sinh eta) in
    Milne coordinates; ideal T^{mu nu} = (e + P) u^mu u^nu - P g^{mu nu}.  The surface's
    ``u3`` is tau u^eta and ``ds0..ds3`` the covariant normal (iSS's convention).  Returns
    (total, outward, inward), or with ``by_eta`` a dict of the total per |eta_s| window
    (:data:`ETA_WINDOWS`)."""
    c = columns(surface)
    tau, eta = c["tau"], c["eta"]
    ch, sh = np.cosh(eta), np.sinh(eta)
    ut = c["u0"] * ch + c["u3"] * sh                 # lab u^t
    w = c["e"] + c["P"]
    J = (w * c["u0"] * ut - c["P"] * ch,
         w * c["u1"] * ut,
         w * c["u2"] * ut,
         w * (c["u3"] / tau) * ut + c["P"] * sh / tau)
    flux = tau * sum(j * c[f"ds{k}"] for k, j in enumerate(J))
    if by_eta:
        a = np.abs(eta)
        return {f"energy_eta_{lo:g}_{hi:g}": float(flux[(a >= lo) & (a < hi)].sum())
                for lo, hi in ETA_WINDOWS}
    return float(flux.sum()), float(flux[flux > 0].sum()), float(flux[flux < 0].sum())


def _eta(grid, n):
    return grid["eta_min"] + grid["deta"] * np.arange(n)


def initial_energy(ev, grid, eos, T_sw=0.15):
    """Lab energy at tau_0 [GeV] (ideal T^{mu nu} of frame 0): all cells, and the hot
    region (T > T_sw), whose energy leaves through the surface."""
    e, vx, vy, vz = (np.asarray(ev[i, ..., 0], dtype=np.float64) for i in range(4))
    P, T = eos.P(e), eos.T(e)
    eta = _eta(grid, e.shape[-1])
    ch, sh = np.cosh(eta), np.sinh(eta)
    g = 1.0 / np.sqrt(np.clip(1.0 - vx ** 2 - vy ** 2 - vz ** 2, 1e-12, None))
    J0 = (e + P) * g * (ch - vz * sh) * g - P * ch      # T^{tau nu} xi_nu
    dV = grid["tau_min"] * grid["dx"] * grid["dy"] * grid["deta"]
    return float(J0.sum() * dV), float(J0[T > T_sw].sum() * dV)


def edge_report(ev, eos, T_sw=0.15):
    """Hot cells (T > T_sw), counted over all frames, on the eta edges and the x/y edges,
    and in the last frame: where the surface cannot close inside the grid."""
    e = ev[0]                       # T only where it is counted: the same cells, the same T

    def hot(part):
        return int((eos.T(np.asarray(part, dtype=np.float64)) > T_sw).sum())
    return {"hot_eta_edges": hot(e[:, :, [0, -1], :]),
            "hot_xy_edges": hot(e[[0, -1]]) + hot(e[:, [0, -1]]),
            "hot_last_frame": hot(e[..., -1])}


def surface_summary(surface, ev, grid, eos, T_sw=0.15):
    """One dict per surface: cells, T/tau/eta ranges, energy through the surface and at
    tau_0 (and their ratio), the open edges, and the largest |u.u - 1|."""
    c = columns(surface)
    tot, out, inw = energy_flux(surface)
    e_all, e_hot = initial_energy(ev, grid, eos, T_sw)
    uu = c["u0"] ** 2 - c["u1"] ** 2 - c["u2"] ** 2 - c["u3"] ** 2
    d = {"cells": int(len(c["tau"])),
         "T_min": float(c["T"].min()), "T_max": float(c["T"].max()),
         "tau_max": float(c["tau"].max()), "eta_abs_max": float(np.abs(c["eta"]).max()),
         "energy_through_surface": tot, "energy_outward": out, "energy_inward": inw,
         "energy_tau0_all": e_all, "energy_tau0_hot": e_hot,
         "energy_ratio": tot / e_hot if e_hot else float("nan"),
         "uu_dev_max": float(np.abs(uu - 1.0).max())}
    d.update(energy_flux(surface, by_eta=True))
    d.update(edge_report(ev, eos, T_sw))
    return d
