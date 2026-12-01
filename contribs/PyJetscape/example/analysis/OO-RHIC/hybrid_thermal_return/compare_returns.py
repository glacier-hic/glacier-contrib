#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/compare_returns.py

Two return files of the same events (e.g. the standard return against --cell-thin-eref 0.02): per source (partner,
hole, soft) the charged returned hadrons at |eta| < 1 per (event, sample) in pT bins with standard errors over events,
the energy returned against requested, and the leftover-energy rms. Statistical comparison (independent iSS draws).

    python compare_returns.py REF.npz [REF2.npz ...] --test TEST.npz [TEST2.npz ...]
Model code, not vetted.
"""

from __future__ import annotations

import argparse

import numpy as np

CHARGED = np.array([211, 321, 2212, 3222, 3112, 3312, 3334, 11, 13])
PT = np.array([0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 1e9])


def summarize(files):
    out = {"files": files, "method": []}
    per_ev = {src: [] for src in ("partner", "hole", "soft")}
    req = {s: 0.0 for s in per_ev}
    got = {s: 0.0 for s in per_ev}
    left = []
    for fi, f in enumerate(files):
        r = np.load(f)
        out["method"].append(float(r["cell_thin_eref"]) if "cell_thin_eref" in r.files else 0.0)
        st = r["stats"]
        ns = {}
        for u in np.unique(st[:, 0]):
            ns[u] = int((st[:, 0] == u).sum())
        nret = int(r["n_return"])
        units = sorted(ns)
        for src in per_ev:
            h = r[src]
            p = h[:, 4:8]
            pt = np.hypot(p[:, 1], p[:, 2])
            eta = np.arcsinh(p[:, 3] / np.maximum(pt, 1e-12))
            sel = np.isin(np.abs(h[:, 3]).astype(int), CHARGED) & (np.abs(eta) < 1)
            for u in units:
                m = sel & (h[:, 0] == u)
                per_ev[src].append(np.histogram(pt[m], PT)[0] / (ns[u] * nret))
        req["partner"] += st[:, 2].sum()
        got["partner"] += st[:, 8].sum()
        req["hole"] += st[:, 4].sum()
        got["hole"] += st[:, 9].sum()
        if "soft_stats" in r.files and len(r["soft_stats"]):
            ss = r["soft_stats"]
            req["soft"] += ss[:, 2].sum()
            got["soft"] += ss[:, 4].sum()
        left.extend(st[:, 10].tolist())
    net = np.array(per_ev["soft"]).sum(1) - np.array(per_ev["hole"]).sum(1) - np.array(per_ev["partner"]).sum(1)
    out["net"] = (net.mean(), net.std() / np.sqrt(len(net)), net.std())
    for src, rows in per_ev.items():
        a = np.array(rows)
        out[src] = (a.mean(0), a.std(0) / np.sqrt(len(a)), a.sum(1).mean(), a.sum(1).std() / np.sqrt(len(a)))
        out[src + "_closure"] = got[src] / req[src] if req[src] > 0 else float("nan")
    out["left_rms"] = float(np.std(left))
    out["n_events"] = len(per_ev["hole"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref", nargs="+")
    ap.add_argument("--test", nargs="+", required=True)
    a = ap.parse_args(argv)
    R, T = summarize(a.ref), summarize(a.test)
    print(f"events {R['n_events']} / {T['n_events']}; methods (cell_thin_eref) ref {R['method']} test {T['method']}")
    print("charged |eta|<1 per (event, sample), pT bins 0-.25-.5-.75-1-1.5-2-3->3; total; pull of the total")
    for src in ("partner", "hole", "soft"):
        (rm, re, rt, rte), (tm, te, tt, tte) = R[src], T[src]
        pull = (tt - rt) / np.hypot(rte, tte)
        bins_pull = (tm - rm) / np.hypot(re, te).clip(1e-12)
        print(f"  {src:7s} ref  " + " ".join(f"{x:6.3f}" for x in rm) + f" | {rt:7.3f}+-{rte:.3f}")
        print(f"  {'':7s} test " + " ".join(f"{x:6.3f}" for x in tm) + f" | {tt:7.3f}+-{tte:.3f}  pull {pull:+.2f}; "
              f"bin pulls rms {np.sqrt(np.mean(bins_pull ** 2)):.2f}, max |{np.abs(bins_pull).max():.2f}|")
        print(f"  {'':7s} energy returned / requested: ref {R[src + '_closure']:.3f}, test {T[src + '_closure']:.3f}")
    print(f"  leftover E rms per (event, sample): ref {R['left_rms']:.1f} GeV, test {T['left_rms']:.1f} GeV")
    (rn, rne, rns), (tn, tne, tns) = R["net"], T["net"]
    print(f"  net medium (soft - holes - partners), charged |eta|<1 per unit: ref {rn:.3f}+-{rne:.3f} (per-unit sd {rns:.3f}), "
          f"test {tn:.3f}+-{tne:.3f} (sd {tns:.3f}); pull {(tn - rn) / np.hypot(rne, tne):+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
