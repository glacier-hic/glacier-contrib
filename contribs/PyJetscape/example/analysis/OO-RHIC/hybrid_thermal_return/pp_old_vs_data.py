#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/pp_old_vs_data.py

The earlier p+p references (results/pp_ref_check.json of the hard tune: pp_ref = the full chain with iColored and the
real beam remnants, soft MPI, windows 5-80 GeV; pythia8_* = PYTHIA 8 alone) against the same data as pp_vs_data.py,
bin by bin where the bins agree: STAR (pi+ + pi-)/2 (pi_star, E d3sigma/dp3 / sigma_NSD 30 mb), STAR (h+ + h-)/2
(h_star, likewise) and PHENIX pi0 (pi_phenix, E d3sigma/dp3 in mb directly).

    python pp_old_vs_data.py --check pp_ref_check.json --out OUT.json [--samples pp_ref pythia8_detroit_ic ...]
Model code, not vetted.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pp_vs_data as PV  # noqa: E402
import stageB_raa as SR  # noqa: E402

CHECK = "/home/putschke/prod_test/js-contrib/contribs/PyJetscape/example/analysis/OO-RHIC/results/pp_ref_check.json"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", default=CHECK)
    ap.add_argument("--samples", nargs="+", default=["pp_ref", "pythia8_detroit_ic", "pythia8_default_ic"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    C = json.load(open(a.check))["samples"]
    ref = json.load(open(SR.REF))
    xb, ph = PV.phenix_edges()
    data = {"pi_star": [(p["lo"], p["hi"], p["value"], np.hypot(p.get("stat", 0), p.get("syst", 0))) for p in ref["pp_pion"]["points"]],
            "h_star": [(p["lo"], p["hi"], p["value"], p["stat_syst"]) for p in ref["pp_hadron"]["points"]],
            "pi_phenix": [(xb[i], xb[i + 1], ph["value"][i], np.hypot(ph["stat"][i], ph["sys"][i])) for i in range(len(xb) - 1)]}
    out = {"check": a.check, "samples": {}}
    for sname in a.samples:
        S = C[sname]["spectra"]
        o = {}
        for key in ("pi_star", "h_star", "pi_phenix"):
            e = S[key]["edges"]
            val, err = np.array(S[key]["value"]), np.array(S[key]["err"])
            norm = 1.0 if key == "pi_phenix" else 1.0 / PV.SIGMA_NSD
            rows = []
            for i in range(len(e) - 1):
                d = next((x for x in data[key] if abs(x[0] - e[i]) < 1e-6 and abs(x[1] - e[i + 1]) < 1e-6), None)
                if d is None:
                    continue
                m, me = val[i] * norm, err[i] * norm
                r = m / d[2]
                rows.append({"lo": e[i], "hi": e[i + 1], "model": m, "data": d[2], "ratio": r,
                             "ratio_err": r * float(np.hypot(me / m if m else 0, d[3] / d[2]))})
            o[key] = rows
        out["samples"][sname] = {"events": C[sname].get("events"), "windows": C[sname].get("windows"), "obs": o}
        for key in o:
            print(f"{sname:20s} {key:9s} " + " ".join(f"{(r['lo'] + r['hi']) / 2:.2f}:{r['ratio']:.2f}+-{r['ratio_err']:.2f}" for r in o[key]))
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
