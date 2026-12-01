#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/heavy_metrics.py

Heavy-far-end variants (A2, AM2) against closure B (IB) and the other modules: per variant over the given seeds
  - cost: partner energy exported per event-sample (medium file, kind 1), requested (req_partner) and removed
    (removed_partner_E) by the return, returned/requested, kernel cap hits (clipped) per event-sample;
  - net charged |eta| < 1 per event (module hadrons + returned partners -1, holes -1, soft +1): total, pT < 1.5 GeV,
    1.5-3 GeV, > 3 GeV; and the > 3 GeV yield over the p+p reference's (--pp); every quantity sigma_window / N_window
    weighted (one window: a plain mean), errors by jackknife over seeds;
  - z_lead of the leading charged hadron for leading partons > 10 GeV (models_z.run_multi; partons from --partons).

    python heavy_metrics.py --base DIR --seeds FILE --variant NAME=FRAG_PATTERN:RETURN_PATTERN [...] \
        --partons PATTERN --pp 'PPDIR/...seed*_hadrons_jet_frag.h5' --out OUT.json
  Patterns relative to --base with {s}; RETURN_PATTERN may be empty (no medium part).
Model code, not vetted.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import star_ppi as SP  # noqa: E402

BANDS = {"all": (0.0, 1e9), "lt1.5": (0.0, 1.5), "1.5-3": (1.5, 3.0), "gt3": (3.0, 1e9)}


def per_file(args):
    frag, ret, wmap = args
    import h5py
    import hdf5plugin  # noqa: F401
    with h5py.File(frag) as f:
        n = int(f.attrs["nunits_written"])
        uo, so = f["hadrons/unit_offsets"][: n + 1], f["hadrons/sample_offsets"][:]
        m = int(so[uo[-1]])
        pid, p = f["hadrons/pid"][:m], f["hadrons/p"][:m].astype(np.float64)
        sig, pb = f["units/sigma_gen"][:n], f["units/pthat_bin"][:n].astype(int)
    ok = np.isfinite(p).all(1)
    pt, eta, _ = SP.kin(np.where(ok[:, None], p, 0.0))
    ch = np.isin(np.abs(pid), SP.CHARGED) & (np.abs(eta) < 1) & ok
    rows = SP.load_returns(ret, n) if ret else {}
    out = {k: 0.0 for k in BANDS}
    wsum = 0.0
    for u in range(n):
        ew = wmap[pb[u]]
        k0, k1 = uo[u], uo[u + 1]
        ns = max(int(k1 - k0), 1)
        a0, a1 = so[k0], so[k1]
        c = ch[a0:a1]
        x = pt[a0:a1][c]
        for k, (lo, hi) in BANDS.items():
            out[k] += ew * ((x >= lo) & (x < hi)).sum() / ns
        if u in rows:
            rr = rows[u]
            rpt, reta, _ = SP.kin(rr[:, 3:7])
            rc = np.isin(np.abs(rr[:, 2]).astype(int), SP.CHARGED) & (np.abs(reta) < 1)
            for k, (lo, hi) in BANDS.items():
                m2 = rc & (rpt >= lo) & (rpt < hi)
                out[k] += ew * rr[m2, 7].sum() / ns
        wsum += ew
    cost = None
    if ret:
        r = np.load(ret)
        cols = list(r["stats_cols"])
        st = r["stats"]
        g = lambda k: st[:, cols.index(k)]  # noqa: E731
        med = frag.replace("_hadrons_jet_frag.h5", "_hybrid_medium.h5")
        with h5py.File(med) as h:
            th = h["thermal"][:]
        cost = {"exported": float(th[:, 4].sum()), "n_es": 2 * n, "req": float(g("req_partner").sum()),
                "removed": float(g("removed_partner_E").sum()), "clipped": float(g("clipped").sum()), "rows": len(st)}
    return {"yield": out, "wsum": wsum, "cost": cost}


def wmap_of(files):
    return SP.window_weights(files)            # per-window sigma_w / N_w


def jk(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    n = len(num)
    t = num.sum() / den.sum()
    j = np.array([(num.sum() - num[i]) / (den.sum() - den[i]) for i in range(n)])
    return float(t), float(np.sqrt((n - 1) / n * ((j - j.mean()) ** 2).sum()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--variant", action="append", required=True)
    ap.add_argument("--partons", required=True)
    ap.add_argument("--pp", required=True)
    ap.add_argument("--models-z-dir", default=None, help="directory of a models_z.py with run_multi (js-contrib 53a7a60+)")
    ap.add_argument("-j", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    seeds = [int(x) for x in open(a.seeds).read().split()]
    ppf = sorted(glob.glob(a.pp))
    with Pool(a.j) as pool:
        P = pool.map(per_file, [(f, None, wmap_of(ppf)) for f in ppf])
    pp_gt3 = sum(q["yield"]["gt3"] for q in P) / sum(q["wsum"] for q in P)
    res = {"seeds": seeds, "pp": a.pp, "pp_gt3_per_event": pp_gt3, "variants": {}}
    if a.models_z_dir:
        sys.path.insert(0, a.models_z_dir)
        sys.modules.pop("models_z", None)
    import models_z as mz
    zmodels = []
    for spec in a.variant:
        name, pats = spec.split("=", 1)
        fpat, rpat = (pats.split(":", 1) + [""])[:2]
        files = [os.path.join(a.base, fpat.format(s=s)) for s in seeds]
        rets = [os.path.join(a.base, rpat.format(s=s)) if rpat else None for s in seeds]
        with Pool(a.j) as pool:
            Q = pool.map(per_file, [(f, r, wmap_of(files)) for f, r in zip(files, rets)])
        W = np.array([q["wsum"] for q in Q])
        o = {}
        for k in BANDS:
            o[f"net_ch_{k}"] = jk([q["yield"][k] for q in Q], W)
        v, e = o["net_ch_gt3"]
        o["gt3_over_pp"] = (v / pp_gt3, e / pp_gt3)
        if Q[0]["cost"] is not None:
            C = [q["cost"] for q in Q]
            o["exported_per_es"] = jk([c["exported"] for c in C], [c["n_es"] for c in C])
            o["req_partner_per_es"] = jk([c["req"] for c in C], [c["rows"] for c in C])
            o["removed_partner_per_es"] = jk([c["removed"] for c in C], [c["rows"] for c in C])
            o["returned_over_requested"] = jk([c["removed"] for c in C], [c["req"] for c in C])
            o["clipped_per_es"] = jk([c["clipped"] for c in C], [c["rows"] for c in C])
        res["variants"][name] = o
        zmodels.append((name, fpat, False))
    z = mz.run_multi(a.base, {"seeds": seeds, "partons": a.partons, "models": zmodels})
    for name in res["variants"]:
        d = z[name]["pt10"]
        res["variants"][name]["zlead_pt10"] = {"n": d["n_partons"], "mean": d["zlead_mean"], "gt06": d["zlead_gt06"]}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))
    for name, o in res["variants"].items():
        zz = o["zlead_pt10"]
        zm = zz["mean"] if not isinstance(zz["mean"], (list, tuple)) else zz["mean"][0]
        line = f"{name:6s} net ch |eta|<1 {o['net_ch_all'][0]:.2f}+-{o['net_ch_all'][1]:.2f}; <1.5 {o['net_ch_lt1.5'][0]:.2f}; " \
               f">3 {o['net_ch_gt3'][0]:.3f} (/pp {o['gt3_over_pp'][0]:.3f}+-{o['gt3_over_pp'][1]:.3f}); z_lead {zm}"
        if "exported_per_es" in o:
            line += f"; exported {o['exported_per_es'][0]:.2f}, req {o['req_partner_per_es'][0]:.2f}, removed " \
                    f"{o['removed_partner_per_es'][0]:.2f} GeV/es (ret/req {o['returned_over_requested'][0]:.3f}), cap hits {o['clipped_per_es'][0]:.3f}"
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
