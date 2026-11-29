#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hadronization/closure_deta.py

Where iColored's colour closure puts the jet's hadrons in delta-eta: hybrid_had/eta_flow.py's per-event rows
(file_rows: charged hadrons above 0.5 GeV around the leading parton jet, anti-kT R = 0.4, |eta_jet| < 0.6, near
side |delta-phi| < pi/2 and away side; dN_ch/deta and dE/d|eta| of all jet hadrons) for rehadronizations of one
production (rehadronize_icolored.py --colour-closure / --strip-tags) on the same events, next to the p+p
reference.  Positive hadrons only: the rehadronizations store no negative hadrons, and the holes are the same
partons for every setting (the closure's partner copies are not: thermal adds one per hole, on its momentum).

    python closure_deta.py -j 24 --sample prod '/data/.../run1p_c_gb10/*_hadrons_jet_frag.h5' \
        --sample fake '/data/.../run1p_c_tagsoff/none_fake/*_hadrons_jet_frag.h5' \
        --pp '/data/OO-RHIC_phys/pp_ref_w05_07/*_hadrons_jet_frag.h5' --png closure_deta.png
Model results, not vetted.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hybrid_had"))
import eta_flow as E  # noqa: E402

#: |delta-eta| ranges of the summary table
RANGES = ((0.0, 0.5), (0.5, 1.5), (1.5, 2.5), (2.5, 4.0))


def one(path):
    return path, E.file_rows((path, None))


def collect(fs, j):
    with ProcessPoolExecutor(j) as ex:
        res = dict(ex.map(one, fs))
    rows = [res[f] for f in fs]
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def per_jet(v, obs):
    """Mean per jet with an axis (positive hadrons) and its error from the spread of the medium groups."""
    sel = v["has_axis"] > 0
    return E.mean_err(v[f"{obs}_pos"], v["group"], sel)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", nargs=2, action="append", metavar=("NAME", "GLOB"), default=[])
    ap.add_argument("--pp", nargs="+", default=[])
    ap.add_argument("-j", type=int, default=8)
    ap.add_argument("--png", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--plot", nargs="*", default=None, help="samples to draw (default: all)")
    a = ap.parse_args(argv)
    samples = [(n, sorted(glob.glob(g))) for n, g in a.sample]
    if a.pp:
        samples.append(("pp", sorted(sum((glob.glob(g) for g in a.pp), []))))
    d = {n: collect(fs, a.j) for n, fs in samples}
    c = 0.5 * (E.DETA_EDGES[1:] + E.DETA_EDGES[:-1])
    w = np.diff(E.DETA_EDGES)
    ce = 0.5 * (E.ETA_EDGES[1:] + E.ETA_EDGES[:-1])
    out = {}
    print("near side, charged hadrons pT > 0.5 GeV per leading parton jet (positive hadrons): sum pT [GeV] in |delta-eta| "
          + "  ".join(f"{lo:g}-{hi:g}" for lo, hi in RANGES) + " | share at |deta| > 1.5 | away-side N at |deta| < 1 vs > 2"
          + " | dE/deta of all jet hadrons at |eta| > 2 / total")
    for n, v in d.items():
        mu, _ = per_jet(v, "dpt_near")
        mn, _ = per_jet(v, "dn_away")
        r = [float(mu[(np.abs(c) >= lo) & (np.abs(c) < hi)].sum()) for lo, hi in RANGES]
        tot = sum(r)
        ea = v["e_pos"].mean(0)
        fwd = float(ea[ce > 2].sum() / ea.sum())
        aw_in, aw_out = float(mn[np.abs(c) < 1].sum()), float(mn[np.abs(c) > 2].sum())
        out[n] = {"near_pt": r, "near_far_share": (r[2] + r[3]) / tot, "away_n_in1": aw_in, "away_n_out2": aw_out,
                  "e_fwd_share": fwd, "jets": int((v["has_axis"] > 0).sum())}
        print(f"{n:24s} " + " ".join(f"{x:6.2f}" for x in r) + f" | {out[n]['near_far_share']:.3f} | "
              f"{aw_in:5.2f} {aw_out:5.2f} | {fwd:.3f}   ({out[n]['jets']} jets)")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = a.plot or list(d)
        fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
        for k, n in enumerate(names):
            v = d[n]
            col = "k" if n == "pp" else f"C{k % 10}"
            ls = ":" if n == "pp" else ("-" if "none" in n or n == "prod" else "--")
            for j_, obs in enumerate(("dn_near", "dpt_near", "dn_away")):
                mu, er = per_jet(v, obs)
                ax[j_].errorbar(c, mu / w, er / w, fmt=ls, color=col, lw=1.3, capsize=0, label=n)
        labels = (r"near side: $dN_{ch}/d\Delta\eta$ per jet, $p_T$ > 0.5 GeV",
                  r"near side: $d\Sigma p_T/d\Delta\eta$ per jet [GeV]",
                  r"away side: $dN_{ch}/d\Delta\eta$ per jet, $p_T$ > 0.5 GeV")
        for j_, lab in enumerate(labels):
            ax[j_].set_xlim(-4, 4)
            ax[j_].set_xlabel(r"$\Delta\eta = \eta - \eta_{\rm jet}$ (leading parton jet, R = 0.4, $|\eta_{\rm jet}|$ < 0.6)")
            ax[j_].set_ylabel(lab)
            ax[j_].set_yscale("log" if j_ < 2 else "linear")
        ax[0].legend(fontsize=7)
        fig.suptitle("Au+Au 0-10 % run 1' (c), pTHat 5-9 GeV: iColored closures and LBT tags stripped, positive jet "
                     "hadrons; p+p = pp_ref (closure-independent). Model results, not vetted", fontsize=10)
        fig.tight_layout()
        fig.savefig(a.png, dpi=110)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
