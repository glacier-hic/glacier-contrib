#!/usr/bin/env python3
"""
analysis/AuAu-RHIC/bulk_2d_vs_3d/trento_kd_check.py -- what TRENTo's fluctuation k and minimum nucleon
distance d_min do to central Au+Au 200 GeV, from TRENTo alone (no hydro), and how much X-SCAPE's
centrality cut scatters.

    python trento_kd_check.py --trento BUILD/external_packages/trento/src/trento [--events 200000]
    -> adds "trento_kd_check" to results/bulk_2d_vs_3d.json

Two settings of config/AuAu_SIMS_2d_AA22*.xml (p 0.063, w 1.12 fm, sigma_NN 4.2 fm^2):
  v1  k 1.05, d 1.4 fm            (the paper's sigma_k and d_min^3 entered as k and d)
  v2  k 0.907029, d 1.437426 fm   (k = 1/sigma_k^2 = 1/1.05^2, d = 2.97^(1/3): arXiv:2011.01430's MAP)
For each, --events minimum-bias events of the standalone trento binary (the library X-SCAPE links,
2D, normalization 1): the 0-10 % cut on the total dE/deta at eta = 0, the mean over 0-10 %, and the
spread of the cut that a 10 000-event table gives (TrentoInitial.cc builds its centrality table from
10 000 events).  With --xscape-cut v1=X v2=Y (the "energy density cut" X-SCAPE logs, normalized),
also the fraction of events that cut selects and its <dE/deta> against the true 0-10 %.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SETS = {"v1": {"k": 1.05, "d": 1.4}, "v2": {"k": 0.907029, "d": 1.437426}}
NORM = 5.73          # <PhysicsInputs normalization>: X-SCAPE's cut is in these units


def run(trento, n, k, d, seed):
    out = subprocess.run([trento, "Au", "Au", str(n), "-x", "4.2", "-p", "0.063", "-k", str(k), "-w", "1.12",
                          "-d", str(d), "--beam-energy", "200", "--xy-max", "15", "--random-seed", str(seed)],
                         check=True, capture_output=True, text=True).stdout
    a = np.loadtxt(out.splitlines())
    return a[:, 3] * NORM, a[:, 2]            # total dE/deta (X-SCAPE's units), N_part


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trento", required=True, help="the standalone trento binary of an X-SCAPE build")
    ap.add_argument("--events", type=int, default=200000)
    ap.add_argument("--xscape-cut", nargs="*", default=[], metavar="SET=CUT",
                    help="X-SCAPE's logged 0-10 %% cut per set, e.g. v1=697.908 v2=712.388")
    ap.add_argument("--out", default=str(HERE / "results" / "bulk_2d_vs_3d.json"))
    a = ap.parse_args(argv)
    xs = {k: float(v) for k, v in (x.split("=") for x in a.xscape_cut)}
    res = {"events": a.events, "sets": SETS, "normalization": NORM}
    for i, (name, s) in enumerate(SETS.items()):
        m, npart = run(a.trento, a.events, s["k"], s["d"], 11 + i)
        cut = float(np.quantile(m, 0.9))
        sel = m >= cut
        rng = np.random.default_rng(1)
        boot = [np.quantile(x, 0.9) for x in (rng.choice(m, 10000, replace=False) for _ in range(400))]
        bm = []
        for _ in range(200):
            x = rng.choice(m, len(m))
            bm.append(x[x >= np.quantile(x, 0.9)].mean())
        r = {"cut": cut, "mean_0_10": float(m[sel].mean()), "mean_0_10_err": float(np.std(bm)),
             "mean_0_10_pow075": float((m[sel] ** 0.75).mean()), "npart_0_10": float(npart[sel].mean()),
             "cut_sd_10k_table": float(np.std(boot))}
        if name in xs:
            c = xs[name]
            r["xscape_cut"] = c
            r["xscape_selected_fraction"] = float(np.mean(m >= c))
            r["xscape_mean_over_true"] = float(m[m >= c].mean() / m[sel].mean())
        res[name] = r
        print(f"{name} (k {s['k']}, d {s['d']}): 0-10 % cut {cut:.1f}, <dE/deta> {r['mean_0_10']:.1f} +- "
              f"{r['mean_0_10_err']:.1f}, <N_part> {r['npart_0_10']:.1f}; a 10k-event table's cut scatters by "
              f"{r['cut_sd_10k_table']:.1f} ({100 * r['cut_sd_10k_table'] / cut:.2f} %)"
              + (f"; X-SCAPE's cut {xs[name]:.1f} selects {100 * r['xscape_selected_fraction']:.2f} %, "
                 f"<dE/deta> x {r['xscape_mean_over_true']:.4f}" if name in xs else ""))
    v1, v2 = res["v1"], res["v2"]
    res["ratio_v2_v1"] = v2["mean_0_10"] / v1["mean_0_10"]
    res["ratio_v2_v1_err"] = res["ratio_v2_v1"] * float(np.hypot(v1["mean_0_10_err"] / v1["mean_0_10"],
                                                                 v2["mean_0_10_err"] / v2["mean_0_10"]))
    res["ratio_v2_v1_pow075"] = v2["mean_0_10_pow075"] / v1["mean_0_10_pow075"]
    print(f"v2 / v1, <dE/deta> over the true 0-10 %: {res['ratio_v2_v1']:.4f} +- {res['ratio_v2_v1_err']:.4f}"
          f" (<(dE/deta)^0.75>: {res['ratio_v2_v1_pow075']:.4f})")
    R = json.loads(Path(a.out).read_text())
    R["trento_kd_check"] = res
    Path(a.out).write_text(json.dumps(R, indent=1))
    print("->", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
