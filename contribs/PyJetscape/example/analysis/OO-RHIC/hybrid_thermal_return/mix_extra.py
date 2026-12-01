#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/mix_extra.py

Extra numbers of the mixed closure (and any module with a return file), per set:
  - net charged per event (module hadrons + returned partners -1, holes -1, soft +1) against eta (|eta| < 5, 0.5 bins),
    for all pT and pT < 1.5, 1.5-3, > 3 GeV;
  - per pTHat window: net charged |eta| < 1 above 3 GeV per event, and its ratio to the p+p reference's (--pp, same window);
  - samples without hadrons and with a single hadron (module output), per event-sample;
  - strings (JS_STRING_DIAG files <stem>_strings.txt, positive pass, last try of each sample): mass median, fraction below
    3 GeV, the hardest string (largest leading shower-parton pT) per event-sample: median and 10 / 90 % quantiles;
  - line fates from the rehadronization logs (<stem>.log, the per-event summary line of rehadronize_icolored.py).
Weights sigma_w / N_w per window (one window: plain means); --exclude drops events whole. Errors: jackknife over seeds.

    python mix_extra.py --set NAME=FRAG_GLOB:RETURN_PATTERN [...] --pp 'PP_GLOB' [--seeds F] [--exclude F] --out OUT.json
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

EB = np.arange(-5.0, 5.01, 0.5)
BANDS = {"all": (0.0, 1e9), "lt1.5": (0.0, 1.5), "1.5-3": (1.5, 3.0), "gt3": (3.0, 1e9)}


def seed_of(path):
    m = re.search(r"seed(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else -1


def per_file(args):
    frag, ret, wmap, nwin, skip = args
    import h5py
    import hdf5plugin  # noqa: F401
    with h5py.File(frag) as f:
        n = int(f.attrs["nunits_written"])
        uo, so = f["hadrons/unit_offsets"][: n + 1], f["hadrons/sample_offsets"][:]
        m = int(so[uo[-1]])
        pid, p = f["hadrons/pid"][:m], f["hadrons/p"][:m].astype(np.float64)
        pb = f["units/pthat_bin"][:n].astype(int)
    ok = np.isfinite(p).all(1)
    pt, eta, _ = SP.kin(np.where(ok[:, None], p, 0.0))
    ch = np.isin(np.abs(pid), SP.CHARGED) & ok
    rows = {}
    if ret:
        stem = frag.replace("_hadrons_jet_frag.h5", "")
        rows = SP.load_returns(ret.format(stem=stem, s=seed_of(frag)), n)
    deta = {k: np.zeros(len(EB) - 1) for k in BANDS}
    win_gt3 = np.zeros(nwin)
    win_w = np.zeros(nwin)
    wsum = 0.0
    nh = np.diff(so[: uo[n] + 1])
    n_es = n_empty = n_single = 0
    for u in range(n):
        if u in skip:
            continue
        ew = wmap[pb[u]]
        k0, k1 = uo[u], uo[u + 1]
        ns = max(int(k1 - k0), 1)
        n_es += k1 - k0
        n_empty += int((nh[k0:k1] == 0).sum())
        n_single += int((nh[k0:k1] == 1).sum())
        a0, a1 = so[k0], so[k1]
        c = ch[a0:a1]
        x, e_, w = pt[a0:a1][c], eta[a0:a1][c], np.ones(c.sum())
        if u in rows:
            rr = rows[u]
            rpt, reta, _ = SP.kin(rr[:, 3:7])
            rc = np.isin(np.abs(rr[:, 2]).astype(int), SP.CHARGED)
            x, e_, w = np.concatenate([x, rpt[rc]]), np.concatenate([e_, reta[rc]]), np.concatenate([w, rr[rc, 7]])
        for k, (lo, hi) in BANDS.items():
            s = (x >= lo) & (x < hi)
            deta[k] += ew * np.histogram(e_[s], EB, weights=w[s])[0] / ns
        g3 = (x >= 3.0) & (np.abs(e_) < 1)
        win_gt3[pb[u]] += w[g3].sum() / ns
        win_w[pb[u]] += 1.0
        wsum += ew
    return {"deta": deta, "wsum": wsum, "win_gt3": win_gt3, "win_n": win_w, "n_es": n_es, "n_empty": n_empty,
            "n_single": n_single}


def jk_ratio(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    n = len(num)
    t = num.sum(0) / den.sum(0)
    j = np.array([(num.sum(0) - num[i]) / (den.sum(0) - den[i]) for i in range(n)])
    return t, np.sqrt((n - 1) / n * ((j - j.mean(0)) ** 2).sum(0))


def strings(files):
    allm, hard = [], []
    for f in files:
        best = {}
        for ln in open(f):
            t = ln.split()
            if len(t) < 22 or t[3] != "S" or t[4] != "1":
                continue
            key = (int(t[0]), int(t[1]))
            tr = int(t[2])
            best.setdefault(key, {}).setdefault(tr, []).append((float(t[6]), float(t[16])))
        for key, d in best.items():
            ss = d[max(d)]
            allm += [s[0] for s in ss]
            hard.append(max(ss, key=lambda s: s[1])[0])
    if not allm:
        return None
    allm, hard = np.array(allm), np.array(hard)
    return {"strings": len(allm), "median_all": float(np.median(allm)), "frac_lt3": float((allm < 3).mean()),
            "hardest_q": [float(q) for q in np.quantile(hard, [0.1, 0.5, 0.9])], "n_es": len(hard)}


FATE = re.compile(r"per event removed ([\d.]+) \(([\d.]+) GeV\), medium ends ([\d.]+), beam ends ([\d.]+), medium pairs "
                  r"joined ([\d.]+) \(across showers ([\d.]+)\), thermal partners ([\d.]+) \(([\d.]+) GeV\), medium ends to "
                  r"fallbacks ([\d.]+)")
FATE_KEYS = ("removed", "removed_GeV", "medium_ends", "beam_ends", "pairs_joined", "pairs_across_showers",
             "thermal_partners", "thermal_partner_GeV", "to_fallbacks")


def fates(logs):
    vals = []
    other = {}
    for lg in logs:
        txt = open(lg, errors="replace").read()
        m = FATE.search(txt)
        if m:
            vals.append([float(x) for x in m.groups()])
        for k, pat in (("open_ends", r"open ends ([\d.]+)"), ("reconnected", r"reconnected ([\d.]+)"),
                       ("partners", r", partners ([\d.]+) \("), ("fakes", r"fakes ([\d.]+)"),
                       ("spectator_ends", r"spectator ends? ([\d.]+)"), ("retagged", r"retagged ([\d.]+)"),
                       ("remnants", r"remnants ([\d.]+)"), ("lines_to_remnants", r"lines to remnants ([\d.]+)"),
                       ("failed_samples", r"failed \(no hadrons\) (\d+)")):
            mm = re.search(pat, txt)
            if mm:
                other.setdefault(k, []).append(float(mm.group(1)))
    out = {k: float(np.mean([v[i] for v in vals])) for i, k in enumerate(FATE_KEYS)} if vals else {}
    out.update({k: float(np.mean(v)) for k, v in other.items()})
    out["logs"] = len(logs)
    return out


def run_set(frags, ret, wmap, nwin, excl, j):
    with Pool(j) as pool:
        return pool.map(per_file, [(f, ret, wmap, nwin, excl.get(seed_of(f), set())) for f in frags])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", required=True)
    ap.add_argument("--pp", required=True)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--exclude", default=None)
    ap.add_argument("-j", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    keep = {int(x) for x in open(a.seeds).read().split()} if a.seeds else None
    excl = {}
    if a.exclude:
        for line in open(a.exclude):
            if line.strip() and not line.startswith("#"):
                sd, un = map(int, line.split()[:2])
                excl.setdefault(sd, set()).add(un)
    fpp = sorted(glob.glob(a.pp))
    wpp = SP.window_weights(fpp)
    nwin = max(wpp) + 1
    PP = run_set(fpp, None, wpp, nwin, {}, a.j)
    pp_num = np.array([q["win_gt3"] for q in PP])
    pp_den = np.array([q["win_n"] for q in PP])
    res = {"pp": a.pp, "exclude": a.exclude, "eta_edges": EB.tolist(), "sets": {}}
    for spec in a.set:
        name, rest = spec.split("=", 1)
        fg, ret = (rest.split(":", 1) + [""])[:2]
        frags = sorted(glob.glob(fg))
        if keep:
            frags = [f for f in frags if seed_of(f) in keep]
        wm = SP.window_weights(frags, excl)
        Q = run_set(frags, ret or None, wm, nwin, excl, a.j)
        o = {"files": len(frags)}
        ws = np.array([q["wsum"] for q in Q])
        for k in BANDS:
            v, e = jk_ratio(np.array([q["deta"][k] for q in Q]), ws[:, None] * np.ones(len(EB) - 1))
            o[f"deta_{k}"] = {"value": v.tolist(), "err": e.tolist()}
        num = np.array([q["win_gt3"] for q in Q])
        den = np.array([q["win_n"] for q in Q])
        aa, aae = jk_ratio(num, den)
        pp, ppe = jk_ratio(pp_num, pp_den)
        o["window_gt3_per_event"] = {"aa": aa.tolist(), "aa_err": aae.tolist(), "pp": pp.tolist(), "pp_err": ppe.tolist(),
                                     "ratio": (aa / pp).tolist(),
                                     "ratio_err": (aa / pp * np.hypot(aae / aa, ppe / pp)).tolist()}
        o["samples"] = {k: int(sum(q[k] for q in Q)) for k in ("n_es", "n_empty", "n_single")}
        sd = [f.replace("_hadrons_jet_frag.h5", "_strings.txt") for f in frags]
        o["strings"] = strings([f for f in sd if os.path.exists(f)])
        logs = [f.replace("_hadrons_jet_frag.h5", ".log") for f in frags]
        o["fates"] = fates([f for f in logs if os.path.exists(f)])
        res["sets"][name] = o
        print(f"mix_extra.py {name}: {len(frags)} files; >3 GeV ratio to p+p per window "
              + " ".join(f"{r:.3f}+-{e:.3f}" for r, e in zip(o["window_gt3_per_event"]["ratio"], o["window_gt3_per_event"]["ratio_err"]))
              + f"; samples {o['samples']}; strings {o['strings'] and o['strings']['median_all']}")
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
