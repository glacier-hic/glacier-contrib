#!/usr/bin/env python3
"""
example/rivet_ana/raa_from_yoda.py -- R_AA from the XSCAPE_AUAU_RAA outputs of Au+Au and of the
p+p reference (each merged over its pTHat windows with merge_pthat_windows.py).  Runs in the
Rivet environment (yoda, numpy).  Model results, not vetted.

    python raa_from_yoda.py auau.yoda pp.yoda --out raa.json
    python raa_from_yoda.py auau.yoda pp.yoda --compare ../analysis/AuAu-RHIC/results/auau_raa_run1.json

R_AA = (Au+Au cross section per bin) / (p+p cross section per bin): one hard scattering per Au+Au
event, as in auau_raa.py.  The keys are auau_raa.py's (chjet_R0.2, ..., fjet_R0.4, with _raw for
the jets without the hole subtraction).  chjet_R*_star is STAR's R_AA^Pythia: the leading-track
cut on the Au+Au jets only (Au+Au _lead5 / p+p without the cut).  The errors are Rivet's (each
particle an independent entry), not auau_raa.py's per-event errors.

--compare: the spectra and R_AA of a result file of auau_raa.py, bin by bin (its cross sections
in mb, Rivet's in pb); prints the largest relative difference per observable.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

ANA = "XSCAPE_AUAU_RAA"
SPECTRA = ["pion", "had", "pion_star", "had_star"]
JETS = [f"chjet_R{r}{s}" for r in ("0.2", "0.3", "0.4") for s in ("", "_raw", "_lead5", "_lead5_raw")]
JETS += ["fjet_R0.4", "fjet_R0.4_raw"]


def rivet_name(key):
    """auau_raa.py's key -> the histogram's name (chjet_R0.2 -> chjet_R02)."""
    return key.replace("R0.", "R0")


def per_bin(aos, key):
    """(edges, cross section per bin [pb], its error) of one histogram: Rivet writes densities
    (per GeV), so x the bin width."""
    est = aos[f"/{ANA}/{rivet_name(key)}"]
    bins = est.bins()
    edges = np.array([b.xMin() for b in bins] + [bins[-1].xMax()])
    width = np.diff(edges)
    val = np.array([b.val() for b in bins]) * width
    err = np.array([b.totalErrAvg() for b in bins]) * width
    return edges, val, err


def ratio(a, ea, p, ep):
    r = np.divide(a, p, out=np.full_like(a, np.nan), where=p > 0)
    rel = np.sqrt(np.divide(ea, a, out=np.zeros_like(a), where=a != 0) ** 2
                  + np.divide(ep, p, out=np.zeros_like(p), where=p > 0) ** 2)
    return r, np.abs(r) * rel


def main(argv=None):
    import yoda

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("auau", help="the merged Au+Au YODA file")
    ap.add_argument("pp", help="the merged p+p YODA file")
    ap.add_argument("--out", default=None, help="write the R_AA as JSON (auau_raa.py's layout)")
    ap.add_argument("--compare", default=None, metavar="JSON",
                    help="a result of auau_raa.py to compare with, bin by bin")
    a = ap.parse_args(argv)
    A, P = yoda.read(a.auau), yoda.read(a.pp)
    pairs = [(k, k, k) for k in SPECTRA + JETS]
    pairs += [(f"chjet_R{r}_star{s}", f"chjet_R{r}_lead5{s}", f"chjet_R{r}{s}")
              for r in ("0.2", "0.3", "0.4") for s in ("", "_raw")]
    out = {"auau": a.auau, "pp": a.pp, "units": "cross section per bin [pb]", "raa": {}}
    for name, ka, kp in pairs:
        edges, va, ea = per_bin(A, ka)
        _, vp, ep = per_bin(P, kp)
        r, er = ratio(va, ea, vp, ep)
        out["raa"][name] = {"edges": edges.tolist(), "raa": r.tolist(), "err": er.tolist(),
                            "auau": va.tolist(), "pp": vp.tolist()}
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
        print(f"raa_from_yoda.py: -> {a.out}")
    for name, v in out["raa"].items():
        print(f"  {name:22s} " + " ".join(f"{x:.2f}" if np.isfinite(x) else "  - " for x in v["raa"]))
    if a.compare:
        ref = json.load(open(a.compare))["raa"]
        print(f"\nlargest relative difference to {a.compare} (Rivet / auau_raa.py - 1):")
        print(f"  {'observable':22s} {'Au+Au':>10s} {'p+p':>10s} {'R_AA':>10s}")
        for name, v in out["raa"].items():
            if name not in ref:
                continue
            d = []
            for key, scale in (("auau", 1e9), ("pp", 1e9), ("raa", 1.0)):
                x, y = np.asarray(v[key]), np.asarray(ref[name][key], float) * scale
                m = (y != 0) & np.isfinite(y)
                d.append(np.max(np.abs(x[m] / y[m] - 1)) if m.any() else float("nan"))
            print(f"  {name:22s} " + " ".join(f"{x:10.2e}" for x in d))
    return 0


if __name__ == "__main__":
    sys.exit(main())
