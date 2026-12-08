"""Kinematics of particle arrays for the analyses: transverse momentum, pseudorapidity and
azimuth of rows (E, px, py, pz), azimuthal differences and per-event histograms."""

from __future__ import annotations

import numpy as np


def pt_eta_phi(p):
    """pT, eta and phi of momenta ``p`` = (N, 4) [E, px, py, pz].  eta clips |p| -+ pz at
    1e-12 (|eta| up to ~15 along the beam); :func:`jetscape.hadrons_h5.pseudorapidity`, the
    writer's cut, clips at 1e-300: the two differ only for particles along the beam."""
    E, px, py, pz = p.T
    pt = np.hypot(px, py)
    pa = np.sqrt(px * px + py * py + pz * pz)
    eta = 0.5 * np.log(np.clip(pa + pz, 1e-12, None) / np.clip(pa - pz, 1e-12, None))
    return pt, eta, np.arctan2(py, px)


def delta_phi(a, b):
    """|phi_a - phi_b| folded into [0, pi]."""
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def wrap_dphi(dphi, lo=-np.pi / 2):
    """Angles into [lo, lo + 2 pi)."""
    return np.mod(np.asarray(dphi) - lo, 2 * np.pi) + lo


def hist_per_event(ev, x, edges, n, w=None):
    """Histograms of ``x`` in ``edges``, one row per event: (n, len(edges) - 1), entries of
    event ``ev`` with weight ``w`` (default 1); values outside the edges are dropped."""
    out = np.zeros((n, len(edges) - 1))
    b = np.digitize(x, edges) - 1
    ok = (b >= 0) & (b < len(edges) - 1)
    np.add.at(out, (ev[ok], b[ok]), 1.0 if w is None else w[ok])
    return out
