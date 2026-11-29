#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hadronization/raa_closures.py

Charged-jet R_AA of offline rehadronizations of one Au+Au production (rehadronize_icolored.py with other
--colour-closure / --strip-tags, --store-input) against the production itself, paired event by event: the
same events and weights, so the ratio of Au+Au yields at fixed hadron-jet pT is the closure's factor on
R_AA, with no spectrum assumption.  Uses auau_calibration/auau_raa.py's analysis (collect: charged jets
anti-kT R = 0.2 and 0.4, constituents pT > 0.2 GeV, |eta_jet| < 1 - R, oo_bias stitching weights) with
finer jet bins (--edges) and three hole treatments:
  pos     the positive hadrons only (auau_raa's _raw key);
  net_h   minus 2/3 x the holes' parton pT in the cone (parton level; no negative hadrons are stored);
  net_hp  minus 2/3 x (holes + the closure's partner copies, from hadronization_input/; auau_raa's default).
Plain R_AA = Au+Au / p+p with --pp-glob (use the p+p windows that match the Au+Au production's pT-hat
windows: a single-window production against the full p+p reference is not an R_AA).  Ratio to the
reference sample: errors paired (per error group, the relative deviations of both yields).

    python raa_closures.py -j 24 --ref prod '/data/AuAu-RHIC_phys/run1p_c_gb10/*_hadrons_jet_frag.h5' \
        --sample medium_thermal '/data/AuAu-RHIC_phys/run1p_c_tagsoff/medium_thermal/*_hadrons_jet_frag.h5' \
        --pp-glob '/data/OO-RHIC_phys/pp_ref_w0[57]_0[79]/*_hadrons_jet_frag.h5' --json out.json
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
sys.path.insert(0, str(HERE.parent / "auau_calibration"))
import auau_raa as R  # noqa: E402

ORIG_NEG = R.A.negative_partons


def holes_only(h, n):
    """negative_partons without the partner copies: the holes (partons/, pstat -1) as (event, E, px, py, pz)."""
    if "partons/data" not in h:
        return np.zeros((0, 5))
    po = h["partons/offsets"][: n + 1]
    pdat = h["partons/data"][: po[-1]]
    hole = pdat[:, 2] == -1
    pev = np.repeat(np.arange(n), np.diff(po))
    return np.column_stack([pev[hole], pdat[hole][:, 3:7]]) if hole.any() else np.zeros((0, 5))


def run(fs, j, partners):
    R.A.negative_partons = ORIG_NEG if partners else holes_only     # forked workers inherit the choice
    raw = R.collect(fs, j)[0]
    R.A.negative_partons = ORIG_NEG
    return raw


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", nargs=2, metavar=("NAME", "GLOB"), required=True, help="the reference (production)")
    ap.add_argument("--sample", nargs=2, action="append", metavar=("NAME", "GLOB"), default=[])
    ap.add_argument("--pp-glob", required=True, dest="pp_glob")
    ap.add_argument("--edges", default="4,5,6,7,8,10,12,15", help="charged-jet pT bin edges [GeV]")
    ap.add_argument("-j", type=int, default=8)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    edges = np.array([float(x) for x in a.edges.split(",")])
    R.CHJ_EDGES = edges                           # one_file reads the module global (forked workers too)
    radii = (0.2, 0.4)
    modes = {"pos": ("_raw", True), "net_h": ("", False), "net_hp": ("", True)}
    samples = [tuple(a.ref)] + [tuple(s) for s in a.sample]
    fpp = R.files(None, None, a.pp_glob)
    if not fpp:
        sys.exit("raa_closures.py: no p+p files")
    pp = R.collect(fpp, a.j)[0]                   # p+p has no holes: every mode is the same
    rows = {}
    names = [n for n, _ in samples]
    for name, g in samples:
        fs = R.files(None, None, g)
        if not fs:
            sys.exit(f"raa_closures.py: no files for {name} ({g}; every jet_frag needs its .json)")
        rows[name] = {"files": [os.path.basename(f) for f in fs],
                      "raw_hp": run(fs, a.j, True), "raw_h": run(fs, a.j, False)}
    ref = names[0]
    for n in names[1:]:
        if rows[n]["files"] != rows[ref]["files"] or len(rows[n]["raw_hp"]["w"]) != len(rows[ref]["raw_hp"]["w"]):
            sys.exit(f"raa_closures.py: {n} does not have the same files/events as {ref}: not paired")
    out = {"edges": edges.tolist(), "pp_glob": a.pp_glob, "pp_files": len(fpp), "ref": ref, "samples": {}}
    lab = lambda e: f"{e[0]:g}-{e[1]:g}"          # noqa: E731
    bins = [lab(e) for e in zip(edges[:-1], edges[1:])]
    for rad in radii:
        p_, ep, _ = R.spectrum(pp, f"chjet_R{rad}")
        for mode, (sfx, partners) in modes.items():
            key = f"chjet_R{rad}{sfx}"
            rr = rows[ref]["raw_hp" if partners else "raw_h"]
            xr = rr["w"][:, None] * rr["rows"][key]
            Sr = xr.sum(0)
            print(f"\ncharged jets R = {rad}, {mode}: R_AA (Au+Au / p+p) and the ratio to {ref} (paired errors)")
            print(f"{'jet pT':18s} " + " ".join(f"{b:>15s}" for b in bins))
            for n in names:
                rw = rows[n]["raw_hp" if partners else "raw_h"]
                x = rw["w"][:, None] * rw["rows"][key]
                a_, ea, _ = R.spectrum(rw, key)
                raa = np.divide(a_, p_, out=np.full_like(a_, np.nan), where=p_ > 0)
                eraa = raa * np.sqrt(np.divide(ea, a_, out=np.zeros_like(a_), where=a_ > 0) ** 2
                                     + np.divide(ep, p_, out=np.zeros_like(p_), where=p_ > 0) ** 2)
                S = x.sum(0)
                ratio = np.divide(S, Sr, out=np.full_like(S, np.nan), where=Sr > 0)
                # paired error: per error group, the relative deviations of both yields
                d = (np.divide(x, S, out=np.zeros_like(x), where=S > 0)
                     - np.divide(xr, Sr, out=np.zeros_like(xr), where=Sr > 0))
                g = np.zeros((rw["ng"], d.shape[1])); np.add.at(g, rw["gidx"], d)
                er = np.abs(ratio) * np.sqrt((g ** 2).sum(0))
                out["samples"].setdefault(n, {})[f"R{rad}_{mode}"] = {
                    "raa": raa.tolist(), "raa_err": eraa.tolist(), "ratio": ratio.tolist(), "ratio_err": er.tolist()}
                print(f"{n:18s} " + " ".join(f"{v:6.3f}±{e:.3f}" if np.isfinite(v) else f"{'-':>15s}"
                                             for v, e in zip(raa, eraa)))
                if n != ref:
                    print(f"{'  / ' + ref:18s} " + " ".join(f"{v:6.3f}±{e:.3f}" if np.isfinite(v) else f"{'-':>15s}"
                                                         for v, e in zip(ratio, er)))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
