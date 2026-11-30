#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/models_z.py

Leading-hadron momentum fraction of Hybrid against Colorless on the same parton lists (test A of the "why is Hybrid
harder" question): per event and fragmentation sample the leading parton (highest-pT positive parton of the list the
module was given: after deposition or the liquefier), the jet part of the hadrons only (Hybrid's +811 +812 +821 +822,
Colorless's own positive hadrons; no negative hadrons, no return, no medium response), charged:
  z_lead = pT of the leading charged jet-part hadron within delta-R < 0.4 of the parton / the parton's pT (to 1.4),
  D(z)   = (1/N_parton) dN/dz of all charged jet-part hadrons within delta-R < 0.4,
  f_cone = sum of their pT / the parton's pT,
for leading partons with pT > 10 GeV and 5-10 GeV. Samples are averaged per event; errors are standard errors over
events. For Hybrid also z_lead by the class of the leading hadron.

Pairs (same partons): pp (GH = PPH, GC = MOD/PPC; partons PPH), cut2 (B2 = T3M1_e2, D2 = MOD/D2; the list after B2's
deposition = MOD/D2's stored partons), p5 (P5H = P5_e2.0, P5C = MOD/P5C; P5's partons with pstat >= 0).
Version: junction fix off (the files predate 1c61608e). Model results, not vetted.

    python models_z.py BASE --out results/models_z
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

CHARGED = np.array([211, 321, 2212, 3222, 3112, 3312, 3334, 11, 13])
ZE = np.linspace(0, 1.4, 29)
PT_PARTON = {"pt5_10": (5.0, 10.0), "pt10": (10.0, 1e9)}
HYB_CLASSES = (811, 812, 821, 822)
S = "{d}/OO_isr_seed{s}_hadrons_jet_frag.h5"
MOD = "MOD/{v}_seed{s}_hadrons_jet_frag.h5"
PAIRS = {
    "pp": {"seeds": range(967001, 967005), "partons": S.format(d="PPH", s="{s}"),
           "H": ("GH", S.format(d="PPH", s="{s}")), "C": ("GC", MOD.format(v="PPC", s="{s}"))},
    "pp200": {"seeds": range(967001, 967005), "partons": S.format(d="PPH", s="{s}"),
              "H": ("GH200", S.format(d="PPH200", s="{s}")), "C": ("GC200", MOD.format(v="PPC200", s="{s}"))},
    "pp200R": {"seeds": range(967001, 967005), "partons": S.format(d="PPH", s="{s}"),
               "H": ("GH200R", S.format(d="PPH200R", s="{s}")), "C": ("GC200", MOD.format(v="PPC200", s="{s}"))},
    "cut2_200": {"seeds": range(967001, 967005), "partons": MOD.format(v="D2", s="{s}"),
                 "H": ("B2", S.format(d="T3M1_e2", s="{s}")), "C": ("D2_200", MOD.format(v="D2_200", s="{s}"))},
    "p5_200": {"seeds": range(967001, 967009), "partons": S.format(d="P5_e2.0", s="{s}"),
               "H": ("P5H", S.format(d="P5_e2.0", s="{s}")), "C": ("P5C_200", MOD.format(v="P5C_200", s="{s}"))},
    "cut2_s1": {"seeds": range(967001, 967002), "partons": MOD.format(v="D2", s="{s}"),
                "H": ("B2_s1", S.format(d="T3F_dbg_e2", s="{s}")), "C": ("D2_s1", MOD.format(v="D2", s="{s}"))},
    "cut2_200H_s1": {"seeds": range(967001, 967002), "partons": MOD.format(v="D2", s="{s}"),
                     "H": ("B2_200", S.format(d="T3F_dbg_e2_ecm200", s="{s}")), "C": ("D2_200_s1", MOD.format(v="D2_200", s="{s}"))},
    "cut2": {"seeds": range(967001, 967005), "partons": MOD.format(v="D2", s="{s}"),
             "H": ("B2", S.format(d="T3M1_e2", s="{s}")), "C": ("D2", MOD.format(v="D2", s="{s}"))},
    "p5": {"seeds": range(967001, 967009), "partons": S.format(d="P5_e2.0", s="{s}"),
           "H": ("P5H", S.format(d="P5_e2.0", s="{s}")), "C": ("P5C", MOD.format(v="P5C", s="{s}"))},
}


#: stage D (GB10, BASE ~/prod/stageD): several models on the same partons; leading parton from the list after
#: deposition (MOD/D's stored partons; p+p: PH's); (name, file, hybrid classes?)
PPV = "{d}/pp_isr_vacuum_seed{s}_hadrons_jet_frag.h5"
MULTI = {
    "stageD": {"seeds": range(967001, 967005), "partons": MOD.format(v="D", s="{s}"),
               "models": [("H", S.format(d="H", s="{s}"), True), ("HR", S.format(d="HR", s="{s}"), True),
                          ("D", MOD.format(v="D", s="{s}"), False), ("F", MOD.format(v="F", s="{s}"), False),
                          ("IB", MOD.format(v="IB", s="{s}"), False), ("IA", MOD.format(v="IA", s="{s}"), False),
                          ("IC", MOD.format(v="IC", s="{s}"), False)]},
    "stageD_pp": {"seeds": range(967001, 967005), "partons": PPV.format(d="PH", s="{s}"),
                  "models": [("PH", PPV.format(d="PH", s="{s}"), True), ("PHR", PPV.format(d="PHR", s="{s}"), True),
                             ("PPC", MOD.format(v="PPC", s="{s}"), False), ("PPE", MOD.format(v="PPE", s="{s}"), False)]},
}


def run_multi(base, cfg):
    """One config of MULTI: per model and leading-parton pT bin the z_lead statistics."""
    acc = {(m[0], pb): Acc() for m in cfg["models"] for pb in PT_PARTON}
    for s in cfg["seeds"]:
        P = read(os.path.join(base, cfg["partons"].format(s=s)), partons=True)
        F = {m[0]: read(os.path.join(base, m[1].format(s=s))) for m in cfg["models"]}
        n = min([P["n"]] + [x["n"] for x in F.values()])
        for u in range(n):
            par = P["par"][P["po"][u]: P["po"][u + 1]]
            par = par[par[:, 2] >= 0]
            if not len(par):
                continue
            ptp = np.hypot(par[:, 4], par[:, 5])
            i = int(np.argmax(ptp))
            lead = (ptp[i], np.arcsinh(par[i, 6] / max(ptp[i], 1e-12)), np.arctan2(par[i, 5], par[i, 4]))
            pb = next((k for k, (lo, hi) in PT_PARTON.items() if lo <= lead[0] < hi), None)
            if pb is None:
                continue
            for name, _, hyb in cfg["models"]:
                acc[(name, pb)].add(event_z(F[name], u, lead, hybrid=hyb))
    return {name: {pb: {"n_partons": acc[(name, pb)].n, **{k: acc[(name, pb)].get(k) for k in acc[(name, pb)].s}}
                   for pb in PT_PARTON} for name, _, _ in cfg["models"]}


def read(path, partons=False):
    import h5py
    import hdf5plugin  # noqa: F401
    with h5py.File(path) as f:
        n = int(f.attrs["nunits_written"])
        so, uo = f["hadrons/sample_offsets"][:], f["hadrons/unit_offsets"][: n + 1]
        m = int(so[uo[-1]])
        d = {"n": n, "so": so, "uo": uo, "pid": f["hadrons/pid"][:m], "pst": f["hadrons/pstat"][:m],
             "p": f["hadrons/p"][:m].astype(np.float64)}
        if partons:
            po = f["partons/offsets"][: n + 1]
            d["po"], d["par"] = po, f["partons/data"][: po[-1]].astype(np.float64)
    return d


def dphi(a, b):
    return (a - b + np.pi) % (2 * np.pi) - np.pi


class Acc:
    def __init__(self):
        self.s, self.s2, self.n = {}, {}, 0

    def add(self, ev):
        self.n += 1
        for k, v in ev.items():
            v = np.asarray(v, float)
            self.s[k] = self.s.get(k, 0) + v
            self.s2[k] = self.s2.get(k, 0) + v * v

    def get(self, k):
        m = self.s[k] / max(self.n, 1)
        e = np.sqrt(np.maximum(self.s2[k] / max(self.n, 1) - m * m, 0) / max(self.n - 1, 1))
        return m.tolist(), e.tolist()


def event_z(F, u, lead, hybrid):
    """Average over the samples of unit u: z_lead histogram (one entry per sample), D(z), f_cone, class histograms."""
    pt_p, eta_p, phi_p = lead
    k0, k1 = F["uo"][u], F["uo"][u + 1]
    ns = max(int(k1 - k0), 1)
    out = {"zlead": np.zeros(len(ZE) - 1), "dz": np.zeros(len(ZE) - 1), "fcone": 0.0, "zlead_mean": 0.0,
           "zlead_gt06": 0.0}
    if hybrid:
        for c in HYB_CLASSES:
            out[f"zlead_{c}"] = np.zeros(len(ZE) - 1)
    for k in range(k0, k1):
        a, b = F["so"][k], F["so"][k + 1]
        pid, pst, p = F["pid"][a:b], F["pst"][a:b], F["p"][a:b]
        jet = np.isin(pst, HYB_CLASSES) if hybrid else pst >= 0
        ch = np.isin(np.abs(pid), CHARGED)
        sel = jet & ch
        p, pst = p[sel], pst[sel]
        pt = np.hypot(p[:, 1], p[:, 2])
        eta = np.arcsinh(p[:, 3] / np.maximum(pt, 1e-12))
        dr = np.hypot(eta - eta_p, dphi(np.arctan2(p[:, 2], p[:, 1]), phi_p))
        inc = dr < 0.4
        z = pt[inc] / pt_p
        out["dz"] += np.histogram(np.minimum(z, ZE[-1] - 1e-9), ZE)[0] / np.diff(ZE) / ns
        out["fcone"] += z.sum() / ns
        if inc.any():
            i = np.argmax(pt[inc])
            zl = min(z[i], ZE[-1] - 1e-9)
            out["zlead"] += np.histogram([zl], ZE)[0] / np.diff(ZE) / ns
            out["zlead_mean"] += z[i] / ns
            out["zlead_gt06"] += float(z[i] > 0.6) / ns
            if hybrid and int(pst[inc][i]) in HYB_CLASSES:
                out[f"zlead_{int(pst[inc][i])}"] += np.histogram([zl], ZE)[0] / np.diff(ZE) / ns
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--multi", default=None, choices=sorted(MULTI), help="a MULTI config instead of the H/C pairs")
    a = ap.parse_args(argv)
    if a.multi:
        r = run_multi(a.base, MULTI[a.multi])
        with open(a.out + ".json", "w") as f:
            json.dump({"config": a.multi, "z_edges": ZE.tolist(), "parton_pt_bins": PT_PARTON, "models": r}, f, indent=1)
        for pb in PT_PARTON:
            for name, d in r.items():
                x = d[pb]
                if x["n_partons"]:
                    print(f"{a.multi} {pb:7s} {name:4s} n {x['n_partons']:5d}: <z_lead> {x['zlead_mean'][0]:.3f}+-"
                          f"{x['zlead_mean'][1]:.3f}  P(z_lead>0.6) {x['zlead_gt06'][0]:.3f}+-{x['zlead_gt06'][1]:.3f}"
                          f"  f_cone {x['fcone'][0]:.3f}+-{x['fcone'][1]:.3f}")
        return 0
    res = {"version": "junction fix off (files made before X-SCAPE 1c61608e); model results, not vetted",
           "z_edges": ZE.tolist(), "parton_pt_bins": PT_PARTON, "cone_dR": 0.4,
           "definition": "leading parton = highest-pT positive parton of the list the module was given; jet-part "
                         "charged hadrons only (Hybrid +811/812/821/822, Colorless positive); per event averaged over "
                         "fragmentation samples; errors = standard error over events", "pairs": {}}
    for pair, cfg in PAIRS.items():
        acc = {(side, pb): Acc() for side in ("H", "C") for pb in PT_PARTON}
        for s in cfg["seeds"]:
            P = read(os.path.join(a.base, cfg["partons"].format(s=s)), partons=True)
            FH = read(os.path.join(a.base, cfg["H"][1].format(s=s)))
            FC = read(os.path.join(a.base, cfg["C"][1].format(s=s)))
            n = min(P["n"], FH["n"], FC["n"])
            for u in range(n):
                par = P["par"][P["po"][u]: P["po"][u + 1]]
                par = par[par[:, 2] >= 0]
                if not len(par):
                    continue
                ptp = np.hypot(par[:, 4], par[:, 5])
                i = int(np.argmax(ptp))
                lead = (ptp[i], np.arcsinh(par[i, 6] / max(ptp[i], 1e-12)), np.arctan2(par[i, 5], par[i, 4]))
                pb = next((k for k, (lo, hi) in PT_PARTON.items() if lo <= lead[0] < hi), None)
                if pb is None:
                    continue
                acc[("H", pb)].add(event_z(FH, u, lead, hybrid=True))
                acc[("C", pb)].add(event_z(FC, u, lead, hybrid=False))
        out = {}
        for side in ("H", "C"):
            name = cfg[side][0]
            out[name] = {}
            for pb in PT_PARTON:
                A = acc[(side, pb)]
                out[name][pb] = {"n_partons": A.n, **{k: A.get(k) for k in A.s}}
        res["pairs"][pair] = {"hybrid": cfg["H"][0], "colorless": cfg["C"][0], **out}
    with open(a.out + ".json", "w") as f:
        json.dump(res, f, indent=1)
    lines = [res["version"]]
    for pair, r in res["pairs"].items():
        for pb in PT_PARTON:
            h, c = r[r["hybrid"]][pb], r[r["colorless"]][pb]
            lines.append(f"{pair:5s} {pb:7s} n {h['n_partons']:5d}: <z_lead> {r['hybrid']} {h['zlead_mean'][0]:.3f}+-{h['zlead_mean'][1]:.3f} "
                         f"{r['colorless']} {c['zlead_mean'][0]:.3f}+-{c['zlead_mean'][1]:.3f}; P(z_lead>0.6) "
                         f"{h['zlead_gt06'][0]:.3f}+-{h['zlead_gt06'][1]:.3f} / {c['zlead_gt06'][0]:.3f}+-{c['zlead_gt06'][1]:.3f}; "
                         f"f_cone {h['fcone'][0]:.3f}+-{h['fcone'][1]:.3f} / {c['fcone'][0]:.3f}+-{c['fcone'][1]:.3f}")
            dz = np.diff(ZE)
            cls = {cc: np.sum(np.array(h[f"zlead_{cc}"][0]) * dz) for cc in HYB_CLASSES}
            hi = ZE[:-1] >= 0.6
            cls_hi = {cc: np.sum((np.array(h[f"zlead_{cc}"][0]) * dz)[hi]) for cc in HYB_CLASSES}
            lines.append("      Hybrid leading-hadron class share (all z / z>0.6): " + ", ".join(
                f"{cc} {cls[cc] / max(sum(cls.values()), 1e-12):.2f}/{cls_hi[cc] / max(sum(cls_hi.values()), 1e-12):.2f}"
                for cc in HYB_CLASSES))
    open(a.out + ".txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
