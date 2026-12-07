#!/usr/bin/env python3
"""
analysis/PbPb-LHC/pair_cut_window.py -- Colorless's close-pair shift (CPS) at one p-hat window, energy-loss arm against
energy-loss arm: the same stored partons hadronized with (shift1) and without (shift0) the shift, so every comparison
is paired event by event; no p+p reference and no window stitching.  Model results, not vetted.

    python pair_cut_window.py --window 18 23 -j 16 \\
        --arm "A MATTER+LBT:$L/rehad_ecm2510/aa/shift1/*.h5:$L/rehad_ecm2510/aa/shift0/*.h5" \\
        --arm "B MATTER only:$R/armB/rehad/shift1/*.h5:$R/armB/rehad/shift0/*.h5" \\
        --arm "vacuum (p+p):$L/rehad_ecm2510/pp/shift1/*.h5:$L/rehad_ecm2510/pp/shift0/*.h5" --max-files-vacuum 12
        -> results/pair_cut_window_<lo>_<hi>.json

Per event in the window (fragmentations averaged; hard partons |y| < 1 as the Pb+Pb jobs; events unweighted inside a
window), for shift1 and shift0, holes subtracted at hadron level (2204.01163 eq. 28):
  nh      charged hadrons above 0.44 * lo GeV (8 GeV at 18-23), |eta| < 1, positive minus hole hadrons
  nchj    charged jets R = 0.4, |eta_jet| < 0.5, pT above 0.83 * lo GeV (15 GeV at 18-23)
  nfj     full jets R = 0.4 (visible hadrons), |eta_jet| < 1.0, the same threshold
  sumE    the positive hadrons' summed energy at |eta| < 1.5 (the shift moves energy to larger rapidity, so it
          falls there), and the holes' (sumE_neg)
From the stored partons (the same for both): parton jets R = 0.4, |eta_jet| < 1.0, hole partons in the cone
subtracted (npj), the parton and hole counts, partons below 2 GeV, and the close pairs |dp| < 4 Lambda_QCD = 0.8 GeV
among the positive partons and among the holes (pairs_pos, pairs_neg; the first --pair-events events per file).
Matched jets: every parton jet above the threshold, the full hadron jet within dR < 0.2 of it (else 0): the mean
pT(hadron jet) / pT(parton jet), shift1 and shift0.
Ratios shift1 / shift0 = sum over events / sum over events, error by the delta method on the paired per-event values
(events of one reused hydro event are treated as independent).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _pbpb_paths as P  # noqa: E402
import oo_analysis_rhic as A  # noqa: E402
import oo_bias as B  # noqa: E402

R_JET = 0.4
YMAX = 1.0
DP_PAIR = 0.8                                   # 4 Lambda_QCD, ColorlessHadronization's close-pair bound


def close_pairs(p3):
    """Pairs with |p_i - p_j| < DP_PAIR among the rows (px, py, pz)."""
    n = len(p3)
    if n < 2:
        return 0
    d = np.sqrt(((p3[:, None, :] - p3[None, :, :]) ** 2).sum(-1))
    return int((np.count_nonzero(d < DP_PAIR) - n) // 2)


def hadron_side(path, sel, lo):
    """Per selected event (fragmentations averaged): nh, nchj, nfj, sumE, sumE_neg; and per fragmentation the full
    hadron jets (sample, pt, eta, phi) for the matching, with the sample -> event map."""
    import h5py
    import hdf5plugin  # noqa: F401
    with h5py.File(path) as h:
        n = int(h.attrs["nunits_written"])
        r = B.read_hadrons(h, n)
    pa, pid, pst, so, uo = r["p"], r["pid"], r["pstat"], r["sample_offsets"], r["unit_offsets"]
    ns = int(uo[n]); unit_of = np.repeat(np.arange(n), np.diff(uo).astype(int))
    ca = np.diff(so[: ns + 1]).astype(int); ev = np.repeat(np.arange(ns), ca)
    pt, eta, phi = A._kin(pa)
    ch = np.isin(np.abs(pid), B.charged_ids()); neg = pst < 0; pos = ~neg
    sgn = np.where(neg, -1.0, 1.0)
    out = {}
    m = ch & (np.abs(eta) < 1.0) & (pt > 0.44 * lo)
    out["nh"] = np.bincount(ev[m], sgn[m], ns)
    out["sumE"] = np.bincount(ev[pos & (np.abs(eta) < 1.5)], pa[pos & (np.abs(eta) < 1.5), 0], ns)
    out["sumE_neg"] = np.bincount(ev[neg & (np.abs(eta) < 1.5)], pa[neg & (np.abs(eta) < 1.5), 0], ns)
    jmin = 0.83 * lo
    negrows = lambda s: np.column_stack([ev[s], pa[s]]) if s.any() else np.zeros((0, 5))
    mc = ch & (pt > A.CONST_PTMIN) & (np.abs(eta) < 1.5)
    je, jpt, jeta, jphi, jx, jy = A._jets(pa[mc & pos], ev[mc & pos], ns, R_JET, None, ptmin=0.5 * jmin, full=True)
    k = np.abs(jeta) < 0.5
    js = A.subtract_negatives(je[k], jeta[k], jphi[k], jx[k], jy[k], negrows(mc & neg), R_JET)
    out["nchj"] = np.bincount(je[k][js > jmin], minlength=ns).astype(float)
    vis = ~np.isin(np.abs(pid), A.INVISIBLE) & (pt > A.CONST_PTMIN) & (np.abs(eta) < 1.5)
    je, jpt, jeta, jphi, jx, jy = A._jets(pa[vis & pos], ev[vis & pos], ns, R_JET, None, ptmin=0.3 * jmin, full=True)
    k = np.abs(jeta) < 1.0
    je, jeta, jphi = je[k], jeta[k], jphi[k]
    jf = A.subtract_negatives(je, jeta, jphi, jx[k], jy[k], negrows(vis & neg), R_JET)
    out["nfj"] = np.bincount(je[jf > jmin], minlength=ns).astype(float)
    per_event = {key: A.samples_to_units(v[:, None], unit_of, ca, n)[:, 0] for key, v in out.items()}
    per_event = {key: v[sel] for key, v in per_event.items()}
    fj = {"sample": je, "pt": jf, "eta": jeta, "phi": jphi, "unit_of": unit_of}
    return per_event, fj


def parton_side(h, n, sel, lo, pair_events):
    off = h["partons/offsets"][: n + 1]
    d = h["partons/data"][: off[-1]].astype(np.float64)
    ev = np.repeat(np.arange(n), np.diff(off))
    pst = d[:, 2]; p4 = d[:, 3:7]; pos = pst >= 0; neg = ~pos
    pt, eta, phi = A._kin(p4)
    jmin = 0.83 * lo
    je, jpt, jeta, jphi, jx, jy = A._jets(p4[pos], ev[pos], n, R_JET, None, ptmin=0.3 * jmin, full=True)
    k = np.abs(jeta) < 1.0
    je, jeta, jphi = je[k], jeta[k], jphi[k]
    negrows = np.column_stack([ev[neg], p4[neg]]) if neg.any() else np.zeros((0, 5))
    js = A.subtract_negatives(je, jeta, jphi, jx[k], jy[k], negrows, R_JET)
    res = {"npj": np.bincount(je[js > jmin], minlength=n).astype(float),
           "n_pos": np.bincount(ev[pos], minlength=n).astype(float),
           "n_neg": np.bincount(ev[neg], minlength=n).astype(float),
           "n_soft": np.bincount(ev[pos & (np.sqrt((p4[:, 1:] ** 2).sum(1)) < 2.0)], minlength=n).astype(float)}
    res = {key: v[sel] for key, v in res.items()}
    pp, pn = [], []
    for e in np.flatnonzero(sel)[:pair_events]:
        s = ev == e
        pp.append(close_pairs(p4[s & pos, 1:])); pn.append(close_pairs(p4[s & neg, 1:]))
    pjets = {"event": je[js > jmin], "pt": js[js > jmin], "eta": jeta[js > jmin], "phi": jphi[js > jmin]}
    return res, np.array(pp, float), np.array(pn, float), pjets


def match(pjets, fj, sel_events):
    """Mean over the parton jets of pT(hadron jet) / pT(parton jet), the hadron jets of every fragmentation of the
    event within dR < 0.2 (0 if none): the sum of ratios and the number of (parton jet, fragmentation) pairs."""
    ssum, cnt = 0.0, 0
    samples_of = {}
    for s, u in enumerate(fj["unit_of"]):
        samples_of.setdefault(int(u), []).append(s)
    for e, pt, eta, phi in zip(pjets["event"], pjets["pt"], pjets["eta"], pjets["phi"]):
        if e not in sel_events:
            continue
        for s in samples_of.get(int(e), []):
            m = fj["sample"] == s
            d = np.hypot(fj["eta"][m] - eta, A._dphi(fj["phi"][m], phi))
            best = fj["pt"][m][np.argmin(d)] if m.any() and d.min() < 0.2 else 0.0
            ssum += best / pt; cnt += 1
    return ssum, cnt


def one_pair(args):
    f1, f0, lo, hi, pair_events = args
    import h5py
    import hdf5plugin  # noqa: F401
    with h5py.File(f1) as h:
        n = int(h.attrs["nunits_written"])
        pth = h["units/pthat"][:n]
        yl, ys = h["units/parton_y_lead"][:n], h["units/parton_y_sub"][:n]
        keep = np.ones(n, bool) if "parton_ymax" in h.attrs else (np.abs(yl) < YMAX) | (np.abs(ys) < YMAX)
        sel = (pth >= lo) & (pth < hi) & keep
        if not sel.any():
            return None
        par, pp, pn, pjets = parton_side(h, n, sel, lo, pair_events)
    ev1, fj1 = hadron_side(f1, sel, lo)
    ev0, fj0 = hadron_side(f0, sel, lo)
    sel_events = set(np.flatnonzero(sel).tolist())
    m1, m0 = match(pjets, fj1, sel_events), match(pjets, fj0, sel_events)
    return {"par": par, "pairs_pos": pp, "pairs_neg": pn, "s1": ev1, "s0": ev0, "m1": m1, "m0": m0}


def ratio(a, b):
    sa, sb = a.sum(), b.sum()
    if sb <= 0:
        return np.nan, np.nan
    r = sa / sb
    return float(r), float(np.sqrt(((a - r * b) ** 2).sum()) / sb)


def arm_result(name, g1, g0, lo, hi, j, max_files, pair_events):
    f1 = sorted(glob.glob(g1))
    f0 = {Path(f).name: f for f in glob.glob(g0)}
    pairs = [(f, f0[Path(f).name], lo, hi, pair_events) for f in f1 if Path(f).name in f0][: max_files or None]
    with ProcessPoolExecutor(max_workers=j) as ex:
        res = [r for r in ex.map(one_pair, pairs) if r is not None]
    cat = lambda side, key: np.concatenate([r[side][key] for r in res])
    nev = sum(len(r["par"]["npj"]) for r in res)
    out = {"files": len(pairs), "events": nev, "per_event": {}, "ratio_shift1_over_shift0": {}}
    for key in ("nh", "nchj", "nfj", "sumE", "sumE_neg"):
        a, b = cat("s1", key), cat("s0", key)
        out["per_event"][key] = {"shift1": float(a.mean()), "shift0": float(b.mean())}
        out["ratio_shift1_over_shift0"][key] = ratio(a, b)
    for key in ("npj", "n_pos", "n_neg", "n_soft"):
        out["per_event"][key] = float(cat("par", key).mean())
    pp = np.concatenate([r["pairs_pos"] for r in res]); pn = np.concatenate([r["pairs_neg"] for r in res])
    out["per_event"]["close_pairs_pos"] = float(pp.mean()); out["per_event"]["close_pairs_neg"] = float(pn.mean())
    out["pair_events"] = int(len(pp))
    npj = cat("par", "npj")
    for t in ("1", "0"):
        out["per_event"][f"nfj_over_npj_shift{t}"] = float(cat(f"s{t}", "nfj").sum() / max(npj.sum(), 1))
        s_, c_ = sum(r[f"m{t}"][0] for r in res), sum(r[f"m{t}"][1] for r in res)
        out["per_event"][f"matched_pt_ratio_shift{t}"] = float(s_ / max(c_, 1))
    out["matched_pairs"] = int(sum(r["m1"][1] for r in res))
    return name, out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window", nargs=2, type=float, required=True, metavar=("LO", "HI"))
    ap.add_argument("--arm", action="append", required=True, help="'NAME:GLOB_SHIFT1:GLOB_SHIFT0'")
    ap.add_argument("--max-files-vacuum", type=int, default=12, help="files of an arm named 'vacuum...' (p+p files are large)")
    ap.add_argument("--pair-events", type=int, default=20, help="events per file whose close pairs are counted")
    ap.add_argument("-j", type=int, default=12)
    B.add_decay_to_option(ap)
    a = ap.parse_args(argv)
    B.set_decay_to(a)
    lo, hi = a.window
    out = {"window": [lo, hi], "thresholds": {"hadron": 0.44 * lo, "jet": 0.83 * lo}, "arms": {}}
    for spec in a.arm:
        name, g1, g0 = spec.split(":")
        mf = a.max_files_vacuum if name.lower().startswith("vacuum") else 0
        name, res = arm_result(name, g1, g0, lo, hi, a.j, mf, a.pair_events)
        out["arms"][name] = res
        r = res["ratio_shift1_over_shift0"]; pe = res["per_event"]
        print(f"{name}: {res['events']} events ({res['files']} files)")
        print("  shift1/shift0: " + "  ".join(f"{k} {v[0]:.3f}±{v[1]:.3f}" for k, v in r.items()))
        print("  per event: " + "  ".join(f"{k} {v if isinstance(v, float) else v}" if not isinstance(v, dict)
                                          else f"{k} {v['shift1']:.3g}/{v['shift0']:.3g}" for k, v in pe.items()))
    P.RESULTS.mkdir(exist_ok=True)
    fn = P.RESULTS / f"pair_cut_window_{lo:g}_{hi:g}.json"
    fn.write_text(json.dumps(out, indent=1))
    print("->", fn)


if __name__ == "__main__":
    sys.exit(main())
