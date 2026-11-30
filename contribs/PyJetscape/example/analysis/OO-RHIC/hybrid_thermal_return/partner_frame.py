#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/partner_frame.py

Are Hybrid's thermal partons boosted with the fluid? For the partners of the positive pass (<stem>_hybrid_medium.h5,
thermal) of R2 jobs: the partner's position eta_s, its momentum rapidity y, and its momentum in the rest frame of the
nearest surface cell of the stored surface (<stem>_particlize.h5, bg leg; MUSIC's Milne u^mu, lab
u^t = cosh(eta) u^tau + sinh(eta) u^eta, u^z = sinh(eta) u^tau + cosh(eta) u^eta). A parton sampled thermally in the
cell's rest frame has |p*| ~ 3T ~ 0.5 GeV and y - eta_s ~ 0 (rms ~ 0.6); without the longitudinal boost y stays near
0 and |p*| grows like cosh(eta_s). Also <cos theta*> along the leading parton jet (the rest-frame bias), per |eta_s|.

    python partner_frame.py R2_DIR [--seeds 967001-967004] [--units 280]
Model diagnostic, not vetted.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ETA_BINS = [0, 0.5, 1, 1.5, 2, 3, 4, 6]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("r2dir")
    ap.add_argument("--seeds", default="967001-967004")
    ap.add_argument("--units", type=int, default=0, help="first N units per seed (0: all)")
    a = ap.parse_args(argv)
    import h5py
    import hdf5plugin  # noqa: F401
    from scipy.spatial import cKDTree
    from jetscape.particlize_h5 import ParticlizeFile
    sys.path.insert(0, str(HERE.parent / "hadronization"))
    from string_cone_diag import jets_of
    lo, hi = (int(x) for x in a.seeds.split("-"))
    rows = []   # eta_s, y, |p*|, cos theta* along jet, kind, pT
    for seed in range(lo, hi + 1):
        stem = os.path.join(a.r2dir, f"OO_isr_seed{seed}")
        if not (os.path.exists(stem + "_hybrid_medium.h5") and os.path.exists(stem + "_particlize.h5")):
            continue
        pf = ParticlizeFile(stem + "_particlize.h5")
        ev_bg = np.asarray(pf.events("bg_unit"))
        with h5py.File(stem + "_hybrid_medium.h5") as f:
            th = f["thermal"][:]
        with h5py.File(stem + "_hadrons_jet_frag.h5") as f:
            n = int(f.attrs["nunits_written"])
            po = f["partons/offsets"][: n + 1]
            par = f["partons/data"][: po[-1]]
        cur, tree, cells = -1, None, None
        for u in range(n if not a.units else min(n, a.units)):
            if ev_bg[u] != cur:
                cur = int(ev_bg[u])
                cells = np.array(pf.surface_unit("bg", cur), np.float64)
                scl = np.array([2.0, 1.0, 1.0, 2.0])
                tree = cKDTree(cells[:, :4] * scl)
            tp = th[th[:, 0] == u]
            if not len(tp):
                continue
            jets = jets_of(par[po[u]:po[u + 1]])
            axis = None
            if len(jets):
                pt, eta, phi = jets[np.argmax(jets[:, 0])]
                axis = np.array([np.cos(phi), np.sin(phi), np.sinh(eta)])
                axis /= np.linalg.norm(axis)
            t, x, y, z = tp[:, 8], tp[:, 9], tp[:, 10], tp[:, 11]
            tau = np.sqrt(np.clip(t * t - z * z, 1e-12, None))
            es = 0.5 * np.log(np.clip(t + z, 1e-12, None) / np.clip(t - z, 1e-12, None))
            _, idx = tree.query(np.stack([tau, x, y, es], 1) * scl)
            c = cells[idx]
            ce = c[:, 3]
            ut = np.cosh(ce) * c[:, 8] + np.sinh(ce) * c[:, 11]
            uz = np.sinh(ce) * c[:, 8] + np.cosh(ce) * c[:, 11]
            U = np.stack([ut, c[:, 9], c[:, 10], uz], 1)
            U /= np.sqrt(np.clip(U[:, 0] ** 2 - (U[:, 1:] ** 2).sum(1), 1e-12, None))[:, None]
            P = tp[:, 4:8]
            g = U[:, 0]
            b = U[:, 1:] / g[:, None]
            bp = (b * P[:, 1:]).sum(1)
            b2 = (b * b).sum(1)
            k = np.where(b2 > 0, (g - 1) / np.maximum(b2, 1e-30), 0.0)
            ps = P[:, 1:] + (k * bp - g * P[:, 0])[:, None] * b
            pabs = np.linalg.norm(ps, axis=1)
            cos = (ps @ axis) / np.maximum(pabs, 1e-12) if axis is not None else np.full(len(tp), np.nan)
            yy = 0.5 * np.log((P[:, 0] + P[:, 3]) / np.maximum(P[:, 0] - P[:, 3], 1e-12))
            rows.append(np.column_stack([es, yy, pabs, cos, tp[:, 2], np.hypot(P[:, 1], P[:, 2])]))
    if not rows:
        sys.exit("partner_frame.py: no seed")
    R = np.concatenate(rows)
    print(f"partners: {len(R)} (seeds {lo}-{hi})")
    print(f"{'|eta_s|':>9s} {'share':>6s} {'<y sgn>':>8s} {'rms(y-eta_s)':>12s} {'<|p*|>':>7s} {'<cos*> str':>11s} "
          f"{'<cos*> reco':>11s}")
    for i in range(len(ETA_BINS) - 1):
        m = (np.abs(R[:, 0]) >= ETA_BINS[i]) & (np.abs(R[:, 0]) < ETA_BINS[i + 1])
        if not m.any():
            continue
        sg = np.sign(R[m, 0])
        cs = [np.nanmean(R[m & (R[:, 4] == kk), 3]) for kk in (1, 2)]
        print(f"{ETA_BINS[i]:4.1f}-{ETA_BINS[i + 1]:<4.1f} {m.mean():6.3f} {np.mean(R[m, 1] * sg):8.2f} "
              f"{np.std(R[m, 1] - R[m, 0]):12.2f} {R[m, 2].mean():7.2f} {cs[0]:+11.3f} {cs[1]:+11.3f}")
    m = np.abs(R[:, 0]) < 1
    for kk, name in ((1, "string"), (2, "reco")):
        mm = m & (R[:, 4] == kk)
        c = R[mm, 3]
        c = c[np.isfinite(c)]
        print(f"|eta_s| < 1, {name}: <cos theta*> {c.mean():+.4f} +- {c.std() / np.sqrt(len(c)):.4f} (n {len(c)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
