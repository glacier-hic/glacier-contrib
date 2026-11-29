#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hadronization/tagsoff_cone.py

Hadron over parton pT in the cone of parton-level jets, for jet_frag files that share their partons: the
production run and its offline rehadronizations (rehadronize_icolored.py, e.g. --strip-tags recoils / medium,
the test of LBT's colour flow), next to a p+p reference.  Jets: anti-kT R = 0.4 on the positive partons
(string_cone_diag.jets_of: pT > 5 GeV, |eta| < 0.6).  Per jet, in the cone (Delta R < 0.4):
  pos = sum pT of the positive hadrons (pstat != -1) / sum pT of the positive partons;
  net = (positive hadrons - holes) / (positive partons - holes), with the holes' parton pT (a parton-level
        hole subtraction, identical for every variant on the same partons);
  own_net (files with negative hadrons, pstat -1) = (positive - negative hadrons) / (positive partons - holes).
Ratios of sums over the jets of a pT bin; errors from the spread over files (sd / sqrt(files)).

    python tagsoff_cone.py -j 24 --sample prod '/data/.../run1p_c_gb10/*_hadrons_jet_frag.h5' \
        --sample medium_reconnect '/data/.../run1p_c_tagsoff/medium_reconnect/*.h5' --pp '/data/.../pp_ref_w05_07/*.h5'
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
sys.path.insert(0, str(HERE))
import icolored_diag as I  # noqa: E402
from string_cone_diag import R, jets_of  # noqa: E402

BINS = ((5.0, 8.0), (8.0, 12.0), (5.0, 12.0))
KEYS = ("had_pos", "had_neg", "par_pos", "hole")


def one(path):
    """Per-jet sums of one file: (jet_pt, has_medium, had_pos, had_neg, par_pos, hole)."""
    d = I.read(path)
    rows = []
    for u in range(d["n"]):
        par = d["par"][d["po"][u]:d["po"][u + 1]]
        jets = jets_of(par)
        if not len(jets):
            continue
        hp, _, hst = I.hadrons_of(d, u)
        neg = np.zeros(len(hp), bool) if hst is None else (hst == -1)
        hpt, heta, hphi = I.kin(hp)
        ppt, peta, pphi = I.kin(par[:, 3:7])
        pos, hole = par[:, 2] >= 0, par[:, 2] == -1
        for jpt, jeta, jphi in jets:
            inc = I.dr(jeta, jphi, heta, hphi) < R
            pin = I.dr(jeta, jphi, peta, pphi) < R
            rows.append((jpt, int(d["has_medium"][u]), hpt[inc & ~neg].sum(), hpt[inc & neg].sum(),
                         ppt[pin & pos].sum(), ppt[pin & hole].sum()))
    rows = np.array(rows).reshape(-1, 6)
    if d["hst"] is None or not (d["hst"] == -1).any():   # no negative hadrons in this file: no own net
        rows[:, 3] = np.nan
    return path, rows


def ratios(per_file, lo, hi):
    """pos, net, own_net (ratio of sums) and their errors from the spread over files."""
    def r(a):
        hp, hn, pp, ho = a[:, 2].sum(), a[:, 3].sum(), a[:, 4].sum(), a[:, 5].sum()
        return np.array([hp / pp, (hp - ho) / (pp - ho), (hp - hn) / (pp - ho)]) if pp > ho > -1 else np.full(3, np.nan)
    sel = [a[(a[:, 0] >= lo) & (a[:, 0] < hi)] for a in per_file]
    allj = np.vstack(sel)
    v = r(allj)
    each = np.array([r(a) for a in sel if len(a)])
    err = np.nanstd(each, axis=0) / np.sqrt(max(len(each), 1)) if len(each) > 1 else np.full(3, np.nan)
    return v, err, len(allj)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", nargs=2, action="append", metavar=("NAME", "GLOB"), default=[],
                    help="a sample: name and glob of jet_frag files (repeat)")
    ap.add_argument("--pp", nargs="+", default=[], help="globs of the p+p reference jet_frag files")
    ap.add_argument("-j", type=int, default=8)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    samples = [(n, sorted(glob.glob(g))) for n, g in a.sample]
    if a.pp:
        samples.append(("pp", sorted(sum((glob.glob(g) for g in a.pp), []))))
    files = [f for _, fs in samples for f in fs]
    with ProcessPoolExecutor(a.j) as ex:
        got = dict(ex.map(one, files))
    out = {}
    print(f"hadron / parton pT in the cone of parton jets (R = {R}, |eta| < 0.6); errors: spread over files")
    print(f"{'sample':22s} {'jet pT':>8s} {'jets':>6s} {'pos':>14s} {'net (parton holes)':>20s} {'net (own neg.)':>16s}")
    for name, fs in samples:
        per = [got[f] for f in fs]
        if name != "pp":
            per = [p[p[:, 1] == 1] for p in per]          # Au+Au: events with a medium
        out[name] = {}
        for lo, hi in BINS:
            v, e, nj = ratios(per, lo, hi)
            out[name][f"{lo:g}-{hi:g}"] = {"pos": [v[0], e[0]], "net": [v[1], e[1]], "own_net": [v[2], e[2]], "jets": nj}
            print(f"{name:22s} {lo:3g}-{hi:<4g} {nj:6d} {v[0]:7.3f}±{e[0]:.3f} {v[1]:12.3f}±{e[1]:.3f} "
                  f"{v[2]:9.3f}±{e[2]:.3f}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
