#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/null_compare.py

The negative-side rules on one set of events, with per-event errors, for the null test (<null_test_holes>1: only LBT's
holes and a positive copy of each are hadronized; the physical answer is zero net everywhere) and for the real events
next to it. Directories <BASE>/{R1,R2,T1}<SUFFIX> (SUFFIX FN: null test with the fixed thermal partons; F: the real
events) and the R2 job's return (<stem>_return<TAG>.npz, calibrated). Rules:
  R1  Hybrid's original negative pass        R2  its local negative pass
  T1  LBT holes through the local pass, partners returned from the surface (-841)
  T2  partners (-841) and holes (-842) returned from the surface
Per rule, per event (fragmentation samples and return samples averaged): positive, negative and net hadrons, all and
charged, overall and at |eta| < 1; net energy and net transverse energy; the net charged pT spectrum at |eta| < 1
(bins 0-0.25-0.5-0.75-1-1.5-2-3-inf GeV), in total and by class (positive 811 812 821 822; negative -811 -812 -821
-822 of the Pythia pass, -841 -842 of the return); the partners used (export) and their energy; and (--dphi) the net
charged yield at |eta| < 1 against |delta-phi| to the leading parton jet (anti-kT 0.4 of the stored partons), in pT
bins up to 2 GeV. Errors: standard error over events.

    python null_compare.py BASE --suffix FN [--seeds 967001-967004] [--tag ""] [--dphi] [--json out.json]
Model results, not vetted.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CHARGED = np.array([211, 321, 2212, 3222, 3112, 3312, 3334, 11, 13])
PT = np.array([0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 1e9])
PT_DPHI = np.array([0, 0.25, 0.5, 0.75, 1, 1.5, 2])
DPHI = np.linspace(0, np.pi, 9)
POS_CLS = (811, 812, 821, 822)
NEG_CLS = (-811, -812, -821, -822, -841, -842)
RULES = ("R1", "R2", "T1", "T2")


def read_frag(path):
    import h5py
    import hdf5plugin  # noqa: F401
    with h5py.File(path) as f:
        n = int(f.attrs["nunits_written"])
        so, uo = f["hadrons/sample_offsets"][:], f["hadrons/unit_offsets"][: n + 1]
        m = int(so[uo[-1]])
        po = f["partons/offsets"][: n + 1]
        return {"n": n, "so": so, "uo": uo, "pid": f["hadrons/pid"][:m], "pst": f["hadrons/pstat"][:m],
                "p": f["hadrons/p"][:m].astype(np.float64), "po": po, "par": f["partons/data"][: po[-1]]}


def kin(p):
    pt = np.hypot(p[:, 1], p[:, 2])
    return pt, np.arcsinh(p[:, 3] / np.maximum(pt, 1e-12)), np.arctan2(p[:, 2], p[:, 1])


class Acc:
    """Per-event sums of named arrays; mean and standard error over events."""

    def __init__(self):
        self.s, self.s2, self.n = {}, {}, 0

    def add(self, ev):
        self.n += 1
        for k, v in ev.items():
            v = np.asarray(v, float)
            self.s[k] = self.s.get(k, 0) + v
            self.s2[k] = self.s2.get(k, 0) + v * v

    def get(self, k):
        m = self.s[k] / self.n
        e = np.sqrt(np.maximum(self.s2[k] / self.n - m * m, 0) / max(self.n - 1, 1))
        return m, e


def event_stats(pid, pst, p, w, axis_phi):
    """One event's quantities from hadrons (pid, pstat, p, weight; negative pstat counted negatively)."""
    pt, eta, phi = kin(p)
    sgn = np.where(pst > 0, 1.0, -1.0)
    ch = np.isin(np.abs(pid), CHARGED)
    mid = np.abs(eta) < 1
    ws = w * sgn
    ev = {"pos": (w * (pst > 0)).sum(), "neg": (w * (pst < 0)).sum(), "net": ws.sum(), "net_ch": (ws * ch).sum(),
          "pos_mid": (w * (pst > 0) * mid).sum(), "neg_mid": (w * (pst < 0) * mid).sum(), "net_mid": (ws * mid).sum(),
          "net_ch_mid": (ws * ch * mid).sum(), "netE": (ws * p[:, 0]).sum(),
          "netET": (ws * p[:, 0] * pt / np.maximum(np.linalg.norm(p[:, 1:], axis=1), 1e-12)).sum()}
    sel = ch & mid
    ev["spec"] = np.histogram(pt[sel], PT, weights=ws[sel])[0]
    for c in POS_CLS + NEG_CLS:
        m = sel & (pst == c)
        ev[f"spec{c}"] = np.histogram(pt[m], PT, weights=ws[m])[0]
    if axis_phi is not None:
        dphi = np.abs((phi - axis_phi + np.pi) % (2 * np.pi) - np.pi)
        ev["dphi"] = np.histogram2d(pt[sel], dphi[sel], [PT_DPHI, DPHI], weights=ws[sel])[0]
    else:
        ev["dphi"] = np.zeros((len(PT_DPHI) - 1, len(DPHI) - 1))
    return ev


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("--suffix", default="FN")
    ap.add_argument("--seeds", default="967001-967004")
    ap.add_argument("--tag", default="", help="return file tag (R2<SUFFIX>/<stem>_return<TAG>.npz)")
    ap.add_argument("--dphi", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    import h5py
    import hdf5plugin  # noqa: F401
    sys.path.insert(0, str(HERE.parent / "hadronization"))
    from string_cone_diag import jets_of
    lo, hi = (int(x) for x in a.seeds.split("-"))
    acc = {r: Acc() for r in RULES}
    part = Acc()
    seeds = []
    for seed in range(lo, hi + 1):
        d = {c: os.path.join(a.base, c + a.suffix, f"OO_isr_seed{seed}_hadrons_jet_frag.h5") for c in ("R1", "R2", "T1")}
        rp = os.path.join(a.base, "R2" + a.suffix, f"OO_isr_seed{seed}_return{a.tag}.npz")
        if not os.path.exists(d["R2"]) or not os.path.exists(rp):
            continue
        have = {c: os.path.exists(f) for c, f in d.items()}
        D = {c: read_frag(f) for c, f in d.items() if have[c]}
        R = np.load(rp)
        nret = int(R["n_return"])
        ret = {"partner": R["partner"], "hole": R["hole"]}
        with h5py.File(os.path.join(a.base, "R2" + a.suffix, f"OO_isr_seed{seed}_hybrid_medium.h5")) as f:
            th = f["thermal"][:]
        seeds.append(seed)
        X = D["R2"]
        for u in range(X["n"]):
            par = X["par"][X["po"][u]:X["po"][u + 1]]
            jets = jets_of(par)
            axis_phi = float(jets[np.argmax(jets[:, 0])][2]) if len(jets) else None
            ns = X["uo"][u + 1] - X["uo"][u]
            tu = th[th[:, 0] == u]
            part.add({"str_n": (tu[:, 2] == 1).sum() / ns, "str_E": tu[tu[:, 2] == 1, 4].sum() / ns,
                      "reco_n": (tu[:, 2] >= 2).sum() / ns, "reco_E": tu[tu[:, 2] >= 2, 4].sum() / ns})
            evs = {r: [] for r in RULES}
            for smp in range(ns):
                k = X["uo"][u] + smp
                s0, s1 = X["so"][k], X["so"][k + 1]
                pid0, pst0, p0 = X["pid"][s0:s1], X["pst"][s0:s1], X["p"][s0:s1]
                P = pst0 > 0
                pos = (pid0[P], pst0[P], p0[P], np.ones(P.sum()))
                rows = {}
                for src in ("partner", "hole"):
                    r = ret[src]
                    m = (r[:, 0] == u) & (r[:, 1] == smp)
                    st = -841 if src == "partner" else -842
                    rows[src] = (r[m, 3].astype(np.int64), np.full(m.sum(), st), r[m, 4:8], np.full(m.sum(), 1.0 / nret))
                lists = {}
                for c in ("R1", "R2", "T1"):
                    if c in D:
                        Y = D[c]
                        kk = Y["uo"][u] + smp
                        a0, a1 = Y["so"][kk], Y["so"][kk + 1]
                        N = Y["pst"][a0:a1] < 0
                        lists[c] = [pos, (Y["pid"][a0:a1][N], Y["pst"][a0:a1][N], Y["p"][a0:a1][N], np.ones(N.sum()))]
                if "T1" in lists:
                    lists["T1"].append(rows["partner"])
                lists["T2"] = [pos, rows["partner"], rows["hole"]]
                for r, L in lists.items():
                    cat = [np.concatenate([x[i] for x in L]) for i in range(4)]
                    evs[r].append(event_stats(cat[0], cat[1], cat[2], cat[3], axis_phi))
            for r, lst in evs.items():
                if lst:
                    acc[r].add({k: np.mean([e[k] for e in lst], axis=0) for k in lst[0]})
    if not seeds:
        sys.exit("null_compare.py: no seed with R2 and its return")
    rules = [r for r in RULES if acc[r].n]
    print(f"suffix {a.suffix}, seeds {seeds}, events {acc['R2'].n}; per event (+- standard error over events)")
    rows = [("positive", "pos"), ("negative", "neg"), ("net", "net"), ("net charged", "net_ch"),
            ("positive |eta|<1", "pos_mid"), ("negative |eta|<1", "neg_mid"), ("net |eta|<1", "net_mid"),
            ("net charged |eta|<1", "net_ch_mid"), ("net E [GeV]", "netE"), ("net E_T [GeV]", "netET")]
    print(f"{'':22s}" + "".join(f"{r:>18s}" for r in rules))
    for lab, k in rows:
        print(f"{lab:22s}" + "".join("{:>11.2f} +-{:<5.2f}".format(*acc[r].get(k)) for r in rules))
    pm = {k: part.get(k) for k in ("str_n", "str_E", "reco_n", "reco_E")}
    print("partners per sample: string {:.1f} ({:.1f} GeV), recombination {:.1f} ({:.1f} GeV)".format(
        pm["str_n"][0], pm["str_E"][0], pm["reco_n"][0], pm["reco_E"][0]))
    lab = [f"{PT[i]:g}-{PT[i + 1]:g}" if PT[i + 1] < 1e8 else f">{PT[i]:g}" for i in range(len(PT) - 1)]
    print("\nnet charged at |eta| < 1 per event, pT bins [GeV]: " + " ".join(f"{x:>14s}" for x in lab))
    for r in rules:
        m, e = acc[r].get("spec")
        print(f"  {r:4s} total     " + " ".join(f"{v:7.2f}+-{s:<5.2f}" for v, s in zip(m, e)))
        for c in POS_CLS + NEG_CLS:
            m, e = acc[r].get(f"spec{c}")
            if np.any(np.abs(m) > 0.005):
                print(f"       {c:+5d}     " + " ".join(f"{v:7.2f}+-{s:<5.2f}" for v, s in zip(m, e)))
    out = {"suffix": a.suffix, "seeds": seeds, "events": acc["R2"].n,
           "partners": {k: [float(x) for x in v] for k, v in pm.items()}}
    for r in rules:
        out[r] = {k: [np.asarray(acc[r].get(k)[0]).tolist(), np.asarray(acc[r].get(k)[1]).tolist()] for k in acc[r].s}
    if a.dphi:
        print(f"\nnet charged at |eta| < 1 per event against |delta-phi| to the leading parton jet, bins {np.round(DPHI, 2).tolist()}")
        for r in rules:
            m, e = acc[r].get("dphi")
            for i in range(len(PT_DPHI) - 1):
                print(f"  {r:4s} pT {PT_DPHI[i]:g}-{PT_DPHI[i + 1]:g}: " +
                      " ".join(f"{v:6.2f}+-{s:<4.2f}" for v, s in zip(m[i], e[i])))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
