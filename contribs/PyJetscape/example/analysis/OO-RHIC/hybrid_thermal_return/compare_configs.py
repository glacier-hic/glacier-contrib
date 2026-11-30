#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/compare_configs.py

The thermal-return comparison on the same events (positive hadrons identical throughout):
  R1  Hybrid's original negative pass, everything            (R1/ jet_frag, pstat < 0)
  R2  Hybrid's local negative pass, everything               (R2/)
  T1  partners returned from the surface (-841) + LBT's holes through the local pass   (T1/ negatives + R2 return)
  T1o partners returned (-841) + LBT's holes through the original pass                  (T1o/ + R2 return)
  T2  partners (-841) and LBT's holes (-842) both returned from the surface             (R2 return only)
Per event (mean over events, fragmentation samples averaged): positive and negative hadrons, positive - negative
(all, charged, charged |eta| < 1), negative hadrons above 4 GeV, the energy account
(sum E positive - sum E negative) - (sum E partons - sum E holes), the species of the negative hadrons, the leftover
four-momentum of the return; and pT spectra of positive - negative charged hadrons at |eta| < 1. Also checks that the
positive hadrons are identical in every configuration.

    python compare_configs.py BASE_DIR [--seeds 967001-967024] [--json out.json]
Model results, not vetted.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter

import numpy as np

CHARGED = {211, 321, 2212, 3222, 3112, 3312, 3334, 11, 13}
PT_EDGES = np.array([0.5, 1, 1.5, 2, 3, 4, 6, 8, 12])
SPECIES = {211: "pi+-", 111: "pi0", 321: "K+-", 310: "K0S", 130: "K0L", 2212: "p", 2112: "n", 3122: "Lambda",
           22: "gamma", 11: "e"}


def read_frag(path):
    import h5py
    import hdf5plugin  # noqa: F401
    with h5py.File(path) as f:
        n = int(f.attrs["nunits_written"])
        so, uo = f["hadrons/sample_offsets"][:], f["hadrons/unit_offsets"][: n + 1]
        m = int(so[uo[-1]])
        d = {"n": n, "so": so, "uo": uo, "pid": f["hadrons/pid"][:m], "pst": f["hadrons/pstat"][:m],
             "p": f["hadrons/p"][:m].astype(np.float64)}
        po = f["partons/offsets"][: n + 1]
        d["po"], d["par"] = po, f["partons/data"][: po[-1]]
    return d


def unit_samples(d, u):
    a = d["uo"][u]
    out = []
    for s in range(d["uo"][u + 1] - a):
        s0, s1 = d["so"][a + s], d["so"][a + s + 1]
        out.append((d["pid"][s0:s1], d["pst"][s0:s1], d["p"][s0:s1]))
    return out


def log_numbers(path):
    t = re.sub(r"\x1b\[[0-9;]*m", "", open(path, errors="replace").read())
    out = {}
    m = re.search(r"fake partons \d+ \(([\d.]+) per event", t)
    out["fakes"] = float(m.group(1)) if m else np.nan
    m = re.search(r"energy factor \(applied, all samples\): (\d+) negative passes, mean ([\d.]+)", t)
    out["efac"] = float(m.group(2)) if m else np.nan
    return out


def kin(p):
    pt = np.hypot(p[:, 1], p[:, 2])
    eta = np.arcsinh(p[:, 3] / np.maximum(pt, 1e-12))
    return pt, eta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("--seeds", default="967001-967024")
    ap.add_argument("--json", default=None)
    ap.add_argument("--return-tag", default="", dest="tag", help="R2/<stem>_return<TAG>.npz (e.g. _n10)")
    ap.add_argument("--suffix", default="", help="directory suffix (F: the fixed thermal partons, R1F R2F T1F)")
    ap.add_argument("--cfgs", default="R1,R2,T1,T1o", help="Pythia-pass configurations present (R2 required)")
    a = ap.parse_args(argv)
    lo, hi = (int(x) for x in a.seeds.split("-"))
    py = a.cfgs.split(",")
    tcf = [c for c in ("T1", "T1o") if c in py]
    cfgs = tuple(py) + ("T2",)
    acc = {c: {"n_ev": 0, "pos": 0.0, "neg": 0.0, "posE": 0.0, "negE": 0.0, "net_ch": 0.0, "net_ch_mid": 0.0,
               "neg4": 0.0, "acct": 0.0, "acct2": 0.0, "species": Counter(), "spec": np.zeros(len(PT_EDGES) - 1),
               "fakes": [], "efac": []} for c in cfgs}
    pos_spec = np.zeros(len(PT_EDGES) - 1)
    identical = {"checked": 0, "differ": 0}
    left = []
    ret_stats = []
    bias = []
    seeds_used = []
    for seed in range(lo, hi + 1):
        files = {c: os.path.join(a.base, c + a.suffix, f"OO_isr_seed{seed}_hadrons_jet_frag.h5") for c in py}
        rpath = os.path.join(a.base, "R2" + a.suffix, f"OO_isr_seed{seed}_return{a.tag}.npz")
        if not all(os.path.exists(f) for f in files.values()) or not os.path.exists(rpath):
            continue
        seeds_used.append(seed)
        D = {c: read_frag(f) for c, f in files.items()}
        for c in py:
            ln = log_numbers(os.path.join(a.base, c + a.suffix, f"run_seed{seed}.log"))
            acc[c]["fakes"].append(ln["fakes"])
            acc[c]["efac"].append(ln["efac"])
        R = np.load(rpath)
        nret = int(R["n_return"])
        ret = {"partner": R["partner"], "hole": R["hole"]}
        ret_stats.append(R["stats"])
        bias.append(R["bias"])
        n = D["R2"]["n"]
        for u in range(n):
            S = {c: unit_samples(D[c], u) for c in D}
            ns = len(S["R2"])
            par = D["R2"]["par"][D["R2"]["po"][u]:D["R2"]["po"][u + 1]]
            e_par = par[par[:, 2] >= 0, 3].sum() - par[par[:, 2] == -1, 3].sum()
            for smp in range(ns):
                pid0, pst0, p0 = S["R2"][smp]
                posm = pst0 > 0
                for c in [c for c in py if c != "R2"]:
                    pid, pst, p = S[c][smp]
                    m = pst > 0
                    identical["checked"] += 1
                    if not (np.array_equal(pid[m], pid0[posm]) and np.allclose(p[m], p0[posm])):
                        identical["differ"] += 1
                ppos, pidpos = p0[posm], pid0[posm]
                pt, eta = kin(ppos)
                chp = np.isin(np.abs(pidpos), list(CHARGED))
                pos_spec += np.histogram(pt[chp & (np.abs(eta) < 1)], PT_EDGES)[0] / ns
                negs = {}
                for c in py:
                    pid, pst, p = S[c][smp]
                    m = pst < 0
                    negs[c] = [(pid[m], p[m], 1.0)]
                for c in tcf + ["T2"]:
                    rp = ret["partner"]
                    sel = (rp[:, 0] == u) & (rp[:, 1] == smp)
                    negs.setdefault(c, []).append((rp[sel, 3].astype(int), rp[sel, 4:8], 1.0 / nret))
                rh = ret["hole"]
                sel = (rh[:, 0] == u) & (rh[:, 1] == smp)
                negs["T2"].append((rh[sel, 3].astype(int), rh[sel, 4:8], 1.0 / nret))
                for c in cfgs:
                    A = acc[c]
                    A["pos"] += posm.sum() / ns
                    A["posE"] += ppos[:, 0].sum() / ns
                    nneg = negE = 0.0
                    netch = netch_mid = neg4 = 0.0
                    spec = np.zeros(len(PT_EDGES) - 1)
                    for pid, p, w in negs[c]:
                        if not len(pid):
                            continue
                        npt, neta = kin(p)
                        ch = np.isin(np.abs(pid), list(CHARGED))
                        nneg += w * len(pid)
                        negE += w * p[:, 0].sum()
                        netch -= w * ch.sum()
                        netch_mid -= w * (ch & (np.abs(neta) < 1)).sum()
                        neg4 += w * ((npt > 4) & (np.abs(neta) < 1)).sum()
                        spec -= w * np.histogram(npt[ch & (np.abs(neta) < 1)], PT_EDGES)[0]
                        q, cnt = np.unique(np.abs(pid), return_counts=True)
                        for qq, cc in zip(q.tolist(), cnt.tolist()):
                            A["species"][SPECIES.get(int(qq), "other")] += w * cc / ns
                    A["neg"] += nneg / ns
                    A["negE"] += negE / ns
                    A["net_ch"] += (chp.sum() + netch) / ns
                    A["net_ch_mid"] += ((chp & (np.abs(eta) < 1)).sum() + netch_mid) / ns
                    A["neg4"] += neg4 / ns
                    a_ = ppos[:, 0].sum() - negE - e_par
                    A["acct"] += a_ / ns
                    A["acct2"] += a_ * a_ / ns
                    A["spec"] += spec / ns
            for c in cfgs:
                acc[c]["n_ev"] += 1
    if not seeds_used:
        sys.exit("compare_configs.py: no complete seed")
    out = {"seeds": seeds_used, "identical_positive_samples": identical}
    print(f"seeds {seeds_used[0]}-{seeds_used[-1]} ({len(seeds_used)}), {acc['R2']['n_ev']} events; positive hadrons "
          f"identical in {identical['checked'] - identical['differ']}/{identical['checked']} (config, sample) pairs")
    print(f"{'per event':10s} {'pos':>7s} {'neg':>7s} {'pos-neg':>8s} {'E pos':>7s} {'E neg':>7s} {'net ch':>7s} "
          f"{'net ch|eta|<1':>13s} {'neg>4GeV':>9s} {'E acct':>7s} {'(rms)':>6s} {'fakes':>6s} {'E fac':>6s}")
    for c in cfgs:
        A = acc[c]
        n = A["n_ev"]
        rms = np.sqrt(max(A["acct2"] / n - (A["acct"] / n) ** 2, 0))
        fk = np.nanmean(A["fakes"]) if A["fakes"] else np.nan
        ef = np.nanmean(A["efac"]) if A["efac"] else np.nan
        print(f"{c:10s} {A['pos'] / n:7.1f} {A['neg'] / n:7.1f} {(A['pos'] - A['neg']) / n:8.1f} {A['posE'] / n:7.1f} "
              f"{A['negE'] / n:7.1f} {A['net_ch'] / n:7.1f} {A['net_ch_mid'] / n:13.2f} {A['neg4'] / n:9.4f} "
              f"{A['acct'] / n:7.2f} {rms:6.2f} {fk:6.1f} {ef:6.3f}")
        out[c] = {k: (v / n if isinstance(v, float) else v) for k, v in A.items() if k not in ("species", "spec", "fakes", "efac")}
        out[c].update(species={k: v / n for k, v in A["species"].items()}, fakes=fk, efac=ef,
                      net_spectrum=((pos_spec + A["spec"]) / n).tolist())
    print("\nspecies of the negative hadrons per event:")
    keys = ["pi+-", "pi0", "K+-", "K0S", "K0L", "p", "n", "Lambda", "gamma", "e", "other"]
    print(f"{'':6s} " + " ".join(f"{k:>7s}" for k in keys))
    for c in cfgs:
        print(f"{c:6s} " + " ".join(f"{out[c]['species'].get(k, 0):7.2f}" for k in keys))
    print(f"\npositive - negative charged hadrons per event, |eta| < 1, pT bins {PT_EDGES.tolist()}:")
    print(f"{'pos':6s} " + " ".join(f"{v / acc['R2']['n_ev']:8.3f}" for v in pos_spec))
    for c in cfgs:
        print(f"{c:6s} " + " ".join(f"{v:8.3f}" for v in out[c]["net_spectrum"]))
    st = np.concatenate(ret_stats)
    # stats cols: unit sample req_partner plan_partner req_hole plan_hole clipped widened removed_partner_E removed_hole_E
    #             left_E left_px left_py left_pz left_along_jet
    ns_tot = len(st)
    print(f"\nreturn per (event, sample) [GeV]: partners requested {st[:, 2].mean():.2f}, planned {st[:, 3].mean():.2f}, "
          f"removed {st[:, 8].mean():.2f}; holes requested {st[:, 4].mean():.2f}, planned {st[:, 5].mean():.2f}, removed "
          f"{st[:, 9].mean():.2f}; clipped {st[:, 6].mean():.3f}; partons widened {st[:, 7].mean():.2f}; leftover E "
          f"{st[:, 10].mean():.2f} (rms {st[:, 10].std():.2f}), |p| {np.linalg.norm(st[:, 11:14], axis=1).mean():.2f}, "
          f"along the jet {np.nanmean(st[:, 14]):.2f} +- {np.nanstd(st[:, 14]) / np.sqrt(ns_tot):.2f}")
    out["return"] = {"n": ns_tot, **{c: float(np.nanmean(st[:, i])) for i, c in enumerate(
        ["unit", "sample", "req_partner", "plan_partner", "req_hole", "plan_hole", "clipped", "widened",
         "removed_partner_E", "removed_hole_E", "left_E", "left_px", "left_py", "left_pz", "left_along_jet"])}}
    bi = np.concatenate(bias)
    out["rest_frame_bias"] = {}
    print("\npartners in their cell's rest frame, along the leading parton jet (rest-frame bias):")
    for k, name in ((1, "string"), (2, "recombination"), (3, "reco extra")):
        m = bi[:, 1] == k
        if not m.any():
            continue
        c = bi[m, 2] / np.maximum(bi[m, 3], 1e-12)
        r = {"n": int(m.sum()), "mean_cos": float(c.mean()), "err": float(c.std() / np.sqrt(m.sum())),
             "mean_p_along": float(bi[m, 2].mean()), "mean_p": float(bi[m, 3].mean())}
        out["rest_frame_bias"][name] = r
        print(f"  {name:14s} n {r['n']:8d}  <cos theta*> {r['mean_cos']:+.4f} +- {r['err']:.4f}  <p*.jet> "
              f"{r['mean_p_along']:+.4f} GeV, <|p*|> {r['mean_p']:.3f} GeV")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
