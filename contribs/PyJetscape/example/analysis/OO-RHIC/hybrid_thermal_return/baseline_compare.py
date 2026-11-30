#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/baseline_compare.py

Hybrid's baseline as is against the thermal-parton fix (<thermal_lab_flow>1, <thermal_surface_tau>1) on the same
seeds: for each configuration directory (e.g. R2 and R2F) from the job logs, json files, medium exports and jet_frag
hadron files:
  thermal partons per surface sampling; the partners used per (event, sample) by kind (string, recombination) with
  their energy, and per unit eta_s; fake partons (positive pass, all), Pythia retries, the negative hadrons' energy
  factor; shower-thermal hadrons; the share of the hadron classes (811 812 821 822, positive and negative); wall time
  per event and peak memory; positive, negative and positive - negative hadrons at |eta| < 1 (all, charged), and the
  charged pT spectra.

    python baseline_compare.py BASE CFG [CFG ...] [--seeds 967001-967024] [--json out.json]
Model results, not vetted.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

CHARGED = {211, 321, 2212, 3222, 3112, 3312, 3334, 11, 13}
PT_EDGES = np.array([0.5, 1, 1.5, 2, 3, 4, 6, 8, 12])
ETA_S = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
CLASSES = (811, 812, 821, 822, -811, -812, -821, -822)


def log_summary(path):
    t = re.sub(r"\x1b\[[0-9;]*m", "", open(path, errors="replace").read())
    g = lambda rx, k=1, f=float: (f(m.group(k)) if (m := re.search(rx, t)) else np.nan)  # noqa: E731
    mem = [int(x) for x in re.findall(r"\[Info\]\s+(\d+)MB", t)]
    return {"retries": g(r"retries (\d+)"), "fakes": g(r"fake partons \d+ \(([\d.]+) per event"),
            "fakes_pos": g(r"positive pass (\d+)"), "thermal_per_sampling": g(r"\(([\d.]+) thermal partons each"),
            "shower_thermal": g(r"shower-thermal (\d+)"), "hadrons_logged": g(r"hadrons (\d+) \("),
            "efac": g(r"energy factor \(applied, all samples\): \d+ negative passes, mean ([\d.]+)"),
            "efac_min": g(r"energy factor .*? min ([\d.]+)"), "efac_max": g(r"energy factor .*? max ([\d.]+)"),
            "neg_partons": g(r"local negative pass: (\d+) negative partons"),
            "neg_strings": g(r"negative partons, (\d+) strings"), "mem_max_mb": max(mem) if mem else np.nan}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("cfgs", nargs="+")
    ap.add_argument("--seeds", default="967001-967024")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    import h5py
    import hdf5plugin  # noqa: F401
    lo, hi = (int(x) for x in a.seeds.split("-"))
    seeds = [s for s in range(lo, hi + 1) if all(
        os.path.exists(os.path.join(a.base, c, f"OO_isr_seed{s}.json")) for c in a.cfgs)]
    if not seeds:
        sys.exit("baseline_compare.py: no seed complete in every configuration")
    out = {"seeds": seeds}
    for c in a.cfgs:
        R = {"n_ev": 0, "n_samp": 0, "logs": [], "wall": [], "pos": 0.0, "neg": 0.0, "pos_mid": 0.0, "neg_mid": 0.0,
             "posch_mid": 0.0, "negch_mid": 0.0, "spec_pos": np.zeros(len(PT_EDGES) - 1),
             "spec_neg": np.zeros(len(PT_EDGES) - 1), "cls": dict.fromkeys(CLASSES, 0.0),
             "partners": {1: [0.0, 0.0], 2: [0.0, 0.0], 3: [0.0, 0.0]}, "partner_eta": np.zeros(len(ETA_S) - 1)}
        for s in seeds:
            d = os.path.join(a.base, c)
            R["logs"].append(log_summary(os.path.join(d, f"run_seed{s}.log")))
            js = json.load(open(os.path.join(d, f"OO_isr_seed{s}.json")))
            R["wall"].append(js.get("wall_s", np.nan) / max(js.get("events_written", 1), 1))
            with h5py.File(os.path.join(d, f"OO_isr_seed{s}_hadrons_jet_frag.h5")) as f:
                n = int(f.attrs["nunits_written"])
                so, uo = f["hadrons/sample_offsets"][:], f["hadrons/unit_offsets"][: n + 1]
                m = int(so[uo[-1]])
                pid, pst, p = f["hadrons/pid"][:m], f["hadrons/pstat"][:m], f["hadrons/p"][:m].astype(float)
            ns = np.diff(uo)                       # samples per unit
            w = np.repeat(1.0 / np.repeat(ns, ns), np.diff(so[: uo[-1] + 1]))   # 1/n_samples per hadron
            pt = np.hypot(p[:, 1], p[:, 2])
            eta = np.arcsinh(p[:, 3] / np.maximum(pt, 1e-12))
            mid = np.abs(eta) < 1
            ch = np.isin(np.abs(pid), list(CHARGED))
            P, N = pst > 0, pst < 0
            R["n_ev"] += n
            R["n_samp"] += int(ns.sum())
            R["pos"] += w[P].sum()
            R["neg"] += w[N].sum()
            R["pos_mid"] += w[P & mid].sum()
            R["neg_mid"] += w[N & mid].sum()
            R["posch_mid"] += w[P & mid & ch].sum()
            R["negch_mid"] += w[N & mid & ch].sum()
            R["spec_pos"] += np.histogram(pt[P & mid & ch], PT_EDGES, weights=w[P & mid & ch])[0]
            R["spec_neg"] += np.histogram(pt[N & mid & ch], PT_EDGES, weights=w[N & mid & ch])[0]
            for k in CLASSES:
                R["cls"][k] += w[pst == k].sum()
            ex = os.path.join(d, f"OO_isr_seed{s}_hybrid_medium.h5")
            if os.path.exists(ex):
                with h5py.File(ex) as f:
                    th = f["thermal"][:]
                for k in (1, 2, 3):
                    mk = th[:, 2] == k
                    R["partners"][k][0] += mk.sum()
                    R["partners"][k][1] += th[mk, 4].sum()
                es = 0.5 * np.log(np.clip(th[:, 8] + th[:, 11], 1e-12, None) / np.clip(th[:, 8] - th[:, 11], 1e-12, None))
                R["partner_eta"] += np.histogram(np.abs(es), ETA_S)[0]
        ne, nsm = R["n_ev"], R["n_samp"]
        L = {k: float(np.nanmean([x[k] for x in R["logs"]])) for k in R["logs"][0]}
        o = {"events": ne, "samples": nsm, **L, "wall_s_per_event": float(np.nanmean(R["wall"])),
             "pos": R["pos"] / ne, "neg": R["neg"] / ne, "pos_mid": R["pos_mid"] / ne, "neg_mid": R["neg_mid"] / ne,
             "posch_mid": R["posch_mid"] / ne, "negch_mid": R["negch_mid"] / ne,
             "spec_net": ((R["spec_pos"] - R["spec_neg"]) / ne).tolist(), "spec_pos": (R["spec_pos"] / ne).tolist(),
             "spec_neg": (R["spec_neg"] / ne).tolist(), "class_per_event": {k: v / ne for k, v in R["cls"].items()},
             "partners_per_sample": {k: v[0] / nsm for k, v in R["partners"].items()},
             "partner_E_per_sample": {k: v[1] / nsm for k, v in R["partners"].items()},
             "partner_eta_s_share": (R["partner_eta"] / max(R["partner_eta"].sum(), 1)).tolist()}
        out[c] = o
    cf = a.cfgs
    print(f"seeds {seeds[0]}-{seeds[-1]} ({len(seeds)}), events {out[cf[0]]['events']}")
    rows = [("thermal partons / sampling", "thermal_per_sampling", "{:.0f}"), ("fake partons / event", "fakes", "{:.2f}"),
            ("  of them positive pass / job", "fakes_pos", "{:.1f}"), ("Pythia retries / job", "retries", "{:.1f}"),
            ("energy factor (mean)", "efac", "{:.3f}"), ("energy factor min", "efac_min", "{:.3f}"),
            ("energy factor max", "efac_max", "{:.3f}"), ("shower-thermal hadrons / job", "shower_thermal", "{:.0f}"),
            ("neg. pass partons / job", "neg_partons", "{:.0f}"), ("neg. pass strings / job", "neg_strings", "{:.0f}"),
            ("wall s / event", "wall_s_per_event", "{:.2f}"), ("peak memory MB", "mem_max_mb", "{:.0f}"),
            ("positive / event", "pos", "{:.1f}"), ("negative / event", "neg", "{:.1f}"),
            ("positive |eta|<1", "pos_mid", "{:.1f}"), ("negative |eta|<1", "neg_mid", "{:.1f}"),
            ("pos-neg charged |eta|<1", None, "{:.2f}")]
    print(f"{'':32s}" + "".join(f"{c:>11s}" for c in cf))
    for lab, k, fm in rows:
        vals = [(out[c]["posch_mid"] - out[c]["negch_mid"]) if k is None else out[c][k] for c in cf]
        print(f"{lab:32s}" + "".join(f"{fm.format(v):>11s}" for v in vals))
    print("partners per sample (n / E GeV):")
    for k, nm in ((1, "string"), (2, "recombination"), (3, "reco extra")):
        print(f"  {nm:30s}" + "".join(f"{out[c]['partners_per_sample'][k]:6.1f}/{out[c]['partner_E_per_sample'][k]:5.1f}"
                                      for c in cf))
    print(f"partners' |eta_s| share, bins {ETA_S}:")
    for c in cf:
        print(f"  {c:8s} " + " ".join(f"{v:.3f}" for v in out[c]["partner_eta_s_share"]))
    print("hadron classes per event (all eta):")
    print(f"  {'':8s}" + "".join(f"{k:>9d}" for k in CLASSES))
    for c in cf:
        print(f"  {c:8s}" + "".join(f"{out[c]['class_per_event'][k]:9.1f}" for k in CLASSES))
    print(f"charged pos - neg per event, |eta| < 1, pT bins {PT_EDGES.tolist()}:")
    for c in cf:
        print(f"  {c:8s} " + " ".join(f"{v:8.3f}" for v in out[c]["spec_net"]))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
