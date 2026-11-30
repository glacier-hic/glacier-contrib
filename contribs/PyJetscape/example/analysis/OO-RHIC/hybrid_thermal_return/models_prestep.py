#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/models_prestep.py

Shared pre-step of the hadronization-model comparison: a copy of a jet_frag file whose partons/ are edited so that
ColorlessHadronization and iColoredHadronization (prod_OO_isr/rehadronize_colorless.py, rehadronize_icolored.py) get
the same parton lists as Hybrid's variants on the same events.

  --mode deposit_colorless   (D) the partons minus T3's deposited (soft) partons and minus the holes (the holes go to
                             the return, -842, as in T3)
  --mode deposit_icolored    (F) the partons minus T3's deposited partons; the holes lose their colour tags (deposited:
                             no medium partners), the lines the removed partons leave open go to iColored's closure
  --mode null_colorless      (C null) LBT's holes and a positive copy of each (pstat 0, no colour), as Hybrid's
                             <null_test_holes>; Colorless hadronizes the copies and, separately, the holes (pstat -1)
  --mode null_icolored       (E null) the positive copies only, with their hole's colour tags (no holes: they are
                             subtracted by the return, -842)
  --mode null_deposit_colorless / null_deposit_icolored   the null lists above minus the T3 null run's deposited copies
                             (and, for Colorless, minus the holes)

The deposited list is T3's own (<stem>_hybrid_medium.h5 soft/, sample 0; the selection is the same in every sample,
checked): every row is matched to one stored parton by pid, four-momentum and start point; a row that does not match
exactly one parton stops the run. The removed rows are written to <out>.removed.npz (unit, pid, E, px, py, pz) so the
lists of B, D and F can be compared (models_compare.py --check-deposits).

    python models_prestep.py R2F/OO_isr_seed967001_hadrons_jet_frag.h5 --mode deposit_colorless \
        --t3 T3M1_e1/OO_isr_seed967001_hybrid_medium.h5 --out MOD/D_in_seed967001.h5
Model results, not vetted.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

import numpy as np

COLS = ("shower", "pid", "pstat", "E", "px", "py", "pz", "t", "x", "y", "z", "mass", "col", "acol")
PID, PST, E, T, COL, ACOL = 1, 2, 3, 7, 12, 13
MODES = ("deposit_colorless", "deposit_icolored", "null_colorless", "null_icolored", "null_deposit_colorless",
         "null_deposit_icolored")


def null_rows(p, tags):
    """LBT's holes and a positive copy of each (pstat 0); copies without colour (Hybrid's null test) or with their
    hole's tags (tags=True)."""
    h = p[p[:, PST] == -1]
    c = h.copy()
    c[:, PST] = 0
    if not tags:
        c[:, COL] = 0
        c[:, ACOL] = 0
    return h, c


def match(p, soft, cand):
    """Index into p of each soft row (pid, E, px, py, pz, t0, x0, y0, z0 against pid, E, px, py, pz, t, x, y, z),
    among the rows cand; -1 if none, -2 if more than one."""
    key_p = np.column_stack([p[:, PID], p[:, 3:11]])
    key_s = np.column_stack([soft[:, 2], soft[:, 3:7], soft[:, 7:11]])
    idx = np.full(len(soft), -1)
    ci = np.flatnonzero(cand)
    for k, s in enumerate(key_s):
        d = np.abs(key_p[ci] - s).max(axis=1)
        hit = ci[d <= 1e-6 * np.maximum(1.0, np.abs(s).max())]
        idx[k] = hit[0] if len(hit) == 1 else (-1 if len(hit) == 0 else -2)
    return idx


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jet_frag")
    ap.add_argument("--mode", required=True, choices=MODES)
    ap.add_argument("--t3", default=None, help="T3 run's <stem>_hybrid_medium.h5 (deposit modes)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import h5py
    import hdf5plugin  # noqa: F401
    dep = "deposit" in a.mode
    if dep and not a.t3:
        sys.exit("models_prestep.py: --t3 needed for " + a.mode)
    with h5py.File(a.jet_frag) as f:
        n = int(f.attrs["nunits_written"])
        po = f["partons/offsets"][: n + 1]
        par = f["partons/data"][: po[-1]].astype(np.float64)
        dt = f["partons/data"].dtype
    soft = None
    if dep:
        with h5py.File(a.t3) as f:
            soft = f["soft"][:]
    new, offs, removed = [], [0], []
    stats = np.zeros((n, 4))                       # unit: removed n, removed E, partons in, partons out
    for u in range(n):
        p = par[po[u]: po[u + 1]]
        if a.mode.startswith("null"):
            h, c = null_rows(p, tags="icolored" in a.mode)
            q = np.vstack([h, c]) if "colorless" in a.mode else c
        else:
            q = p.copy()
        keep = np.ones(len(q), bool)
        if dep:
            su = soft[soft[:, 0] == u]
            s0, s1 = su[su[:, 1] == 0], su[su[:, 1] == 1]
            if len(s1) and not np.array_equal(s0[:, 2:], s1[:, 2:]):
                sys.exit(f"models_prestep.py: unit {u}: the deposited lists of samples 0 and 1 differ")
            idx = match(q, s0, q[:, PST] >= 0)
            if (idx < 0).any() or len(np.unique(idx)) != len(idx):
                sys.exit(f"models_prestep.py: unit {u}: {int((idx == -1).sum())} deposited rows without a parton, "
                         f"{int((idx == -2).sum())} ambiguous, {len(idx) - len(np.unique(idx))} matched twice")
            keep[idx] = False
            r = q[idx]
            removed.append(np.column_stack([np.full(len(r), u), r[:, PID], r[:, 3:7]]))
            stats[u, :2] = len(r), r[:, E].sum()
            if "colorless" in a.mode:
                keep &= q[:, PST] != -1           # the holes go to the return (-842)
            else:
                q[q[:, PST] == -1, COL] = 0       # deposited holes: no medium partners
                q[q[:, PST] == -1, ACOL] = 0
        q = q[keep]
        stats[u, 2:] = len(p), len(q)
        new.append(q)
        offs.append(offs[-1] + len(q))
    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    shutil.copyfile(a.jet_frag, out)
    with h5py.File(out, "a") as f:
        attrs_d, attrs_o = dict(f["partons/data"].attrs), dict(f["partons/offsets"].attrs)
        odt = f["partons/offsets"].dtype
        del f["partons/data"], f["partons/offsets"]
        allp = np.vstack(new) if offs[-1] else np.zeros((0, len(COLS)))
        d = f.create_dataset("partons/data", data=allp.astype(dt), maxshape=(None, allp.shape[1]),
                             chunks=True)
        o = f.create_dataset("partons/offsets", data=np.asarray(offs, dtype=odt), maxshape=(None,), chunks=True)
        for k, v in attrs_d.items():
            d.attrs[k] = v
        for k, v in attrs_o.items():
            o.attrs[k] = v
        f.attrs["models_prestep"] = f"{a.mode} of {os.path.abspath(a.jet_frag)}" + (f", deposited from {a.t3}" if dep else "")
    rem = np.vstack(removed) if removed else np.zeros((0, 6))
    np.savez(out + ".removed.npz", removed=rem, stats=stats, mode=a.mode, source=os.path.abspath(a.jet_frag),
             t3=a.t3 or "")
    print(f"models_prestep.py: {a.mode}: {n} units, partons {int(stats[:, 2].sum())} -> {int(stats[:, 3].sum())}"
          + (f", deposited {int(stats[:, 0].sum())} ({stats[:, 1].sum():.1f} GeV)" if dep else "") + f" -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
