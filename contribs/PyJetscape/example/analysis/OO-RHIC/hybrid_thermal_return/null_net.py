#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/null_net.py

Null-test numbers (<null_test_holes>1 deposition runs and the offline --surface-null / null_deposit_* rehadronizations):
the event is only LBT's holes and a positive copy of each, so every observable should vanish. Per set, per event:
net charged |eta| < 1 (all pT, pT < 0.5, > 1, > 3 GeV), split into the module hadrons (jet_frag file) and the fast
returns of partners (-1), holes (-1) and soft partons (+1, divided by n_return); module hadrons per event (all, and
charged |eta| < 1). Weights: sigma_w / N_w per pTHat window (normalised: a cross-section-weighted mean per event)
and, separately, the highest window alone. Errors: jackknife over seeds.

    python null_net.py --set NAME=FRAG_GLOB:RETURN_PATTERN [...] --out OUT.json
RETURN_PATTERN takes {stem} (frag path without _hadrons_jet_frag.h5) and {s} (seed).
Model code, not vetted.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import star_ppi as SP  # noqa: E402

BANDS = {"all": (0.0, 1e9), "lt0.5": (0.0, 0.5), "gt1": (1.0, 1e9), "gt3": (3.0, 1e9)}
PARTS = ("module", "partner", "hole", "soft")
SIGN = {"partner": -1.0, "hole": -1.0, "soft": 1.0}


def seed_of(path):
    m = re.search(r"seed(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else -1


def per_file(args):
    frag, ret, wmap, top = args
    import h5py
    import hdf5plugin  # noqa: F401
    with h5py.File(frag) as f:
        n = int(f.attrs["nunits_written"])
        uo, so = f["hadrons/unit_offsets"][: n + 1], f["hadrons/sample_offsets"][:]
        m = int(so[uo[-1]])
        pid, p = f["hadrons/pid"][:m], f["hadrons/p"][:m].astype(np.float64)
        pb = f["units/pthat_bin"][:n].astype(int) if "units/pthat_bin" in f else None
    if pb is None:
        stem = frag.replace("_hadrons_jet_frag.h5", "")
        raise SystemExit(f"null_net.py: {stem}: no units/pthat_bin")
    ok = np.isfinite(p).all(1)
    pt, eta, _ = SP.kin(np.where(ok[:, None], p, 0.0))
    ch = np.isin(np.abs(pid), SP.CHARGED) & ok & (np.abs(eta) < 1)
    ns_u = np.maximum(np.diff(uo), 1).astype(float)
    # unit of each hadron row
    row_unit = np.searchsorted(so[uo], np.arange(m), side="right") - 1
    ew = np.array([wmap[b] for b in pb])
    acc = {"w": float(ew.sum()), "wtop": float((pb == top).sum())}
    for part in PARTS:
        for k in BANDS:
            acc[f"{part}_{k}"] = 0.0
            acc[f"{part}_{k}_top"] = 0.0
    acc["mod_all"] = float((ew[row_unit] / ns_u[row_unit]).sum())
    acc["mod_all_top"] = float(((pb[row_unit] == top) / ns_u[row_unit]).sum())

    def add(part, upt, sel, unit, wt):
        for k, (lo, hi) in BANDS.items():
            s = sel & (upt >= lo) & (upt < hi)
            acc[f"{part}_{k}"] += float((wt[s] * ew[unit[s]] / ns_u[unit[s]]).sum())
            acc[f"{part}_{k}_top"] += float((wt[s] * (pb[unit[s]] == top) / ns_u[unit[s]]).sum())

    add("module", pt, ch, row_unit, np.ones(m))
    r = np.load(ret.format(stem=frag.replace("_hadrons_jet_frag.h5", ""), s=seed_of(frag)))
    nret = int(r["n_return"])
    for src in ("partner", "hole", "soft"):
        h = r[src]
        if not len(h):
            continue
        u = h[:, 0].astype(int)
        keep = u < n
        h, u = h[keep], u[keep]
        rpt, reta, _ = SP.kin(h[:, 4:8])
        sel = np.isin(np.abs(h[:, 3]).astype(int), SP.CHARGED) & (np.abs(reta) < 1)
        add(src, rpt, sel, u, np.full(len(h), SIGN[src] / nret))
    return acc


def jk(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    n = len(num)
    t = num.sum() / den.sum()
    j = np.array([(num.sum() - num[i]) / (den.sum() - den[i]) for i in range(n)])
    return float(t), float(np.sqrt((n - 1) / n * ((j - j.mean()) ** 2).sum()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", required=True)
    ap.add_argument("-j", type=int, default=6)
    ap.add_argument("--window", type=int, default=None, help="index of the window for the *_top numbers (default: the highest)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = {"bands": BANDS, "sets": {}}
    for spec in a.set:
        name, rest = spec.split("=", 1)
        fg, ret = rest.split(":", 1)
        frags = sorted(glob.glob(fg))
        frags = [f for f in frags if os.path.exists(ret.format(stem=f.replace("_hadrons_jet_frag.h5", ""), s=seed_of(f)))]
        if not frags:
            print(f"null_net.py {name}: no files with returns")
            continue
        wm = SP.window_weights(frags)
        top = max(wm) if a.window is None else a.window
        with Pool(a.j) as pool:
            Q = pool.map(per_file, [(f, ret, wm, top) for f in frags])
        o = {"files": len(frags), "top_window": top}
        for sfx, dk in (("", "w"), ("_top", "wtop")):
            den = [q[dk] for q in Q]
            for k in BANDS:
                for part in PARTS:
                    o[f"{part}_{k}{sfx}"] = jk([q[f"{part}_{k}{sfx}"] for q in Q], den)
                o[f"net_{k}{sfx}"] = jk([sum(q[f"{part}_{k}{sfx}"] for part in PARTS) for q in Q], den)
            o[f"module_hadrons_all{sfx}"] = jk([q[f"mod_all{sfx}"] for q in Q], den)
        res["sets"][name] = o
        print(f"null_net.py {name}: {len(frags)} files; net |eta|<1 " +
              " ".join(f"{k} {o['net_' + k][0]:+.3f}+-{o['net_' + k][1]:.3f}" for k in BANDS) +
              f"; module hadrons/event {o['module_hadrons_all'][0]:.3f}, charged |eta|<1 {o['module_all'][0]:.3f}; "
              + " ".join(f"{p} {o[p + '_all'][0]:+.2f}" for p in PARTS[1:]))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
