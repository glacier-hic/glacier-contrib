#!/usr/bin/env python3
"""
analysis/AuAu-RHIC/pthat_pilot.py -- stage 1 of the pTHat-window allocation (pthat_alloc.py): the per-event
rows of auau_raa.py for an Au+Au sample and its p+p reference, saved once so that the allocation can be
redone in seconds.  Model results, not vetted.

    python pthat_pilot.py -j 24                       # $AUAU_RUN1, $PP19_ROOT -> data/pthat_pilot_run1.npz
    python pthat_pilot.py --medium 2d -j 24           # $AUAU_RUN1_2D, $PP19_ROOT -> data/pthat_pilot_run1_2d.npz
    python pthat_pilot.py --auau-glob 'DIR/*/*_hadrons_jet_frag.h5' --pp-glob 'P/*/*_hadrons_jet_frag.h5' --tag t

The rows are exactly what auau_raa.py sums (auau_raa.collect, unchanged): per event and observable bin
the hole-subtracted entries, fragmentation samples averaged per event; with them the event's stitching
weight sigma_k / N_k, its pTHat window, the p+p |y| cut and its error group (the events sharing a reused
hydro event).  Summing w x over the events gives auau_raa.py's "auau" and "pp" spectra again.
NPZ keys: {aa,pp}_w, _keep, _gwin (window index), _gidx (error group), _wl (windows), _rows_<observable>.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import auau_raa as R  # noqa: E402  (collect, files, from_root, the environment roots)
import _auau_paths as P  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auau-glob", default=None, dest="auau_glob",
                    help="glob of the Au+Au jet_frag files (default: $AUAU_RUN1, with --medium 2d $AUAU_RUN1_2D)")
    ap.add_argument("--pp-glob", default=None, dest="pp_glob", help="glob of the p+p jet_frag files (default: $PP19_ROOT)")
    ap.add_argument("--medium", choices=("3d", "2d"), default="3d")
    ap.add_argument("--tag", default=None, help="output data/pthat_pilot_<tag>.npz (default run1 / run1_2d)")
    ap.add_argument("--out", default=None, help="output file (overrides --tag)")
    ap.add_argument("-j", type=int, default=8)
    a = ap.parse_args(argv)
    aa_env, aa_root = ("AUAU_RUN1_2D", R.AUAU_RUN1_2D) if a.medium == "2d" else ("AUAU_RUN1", R.AUAU_RUN1)
    tag = a.tag or ("run1_2d" if a.medium == "2d" else "run1")
    if not (a.auau_glob or aa_root) or not (a.pp_glob or R.PP19_ROOT):
        sys.exit(f"pthat_pilot.py: give --auau-glob and --pp-glob, or set {aa_env} and PP19_ROOT")
    out = Path(a.out) if a.out else P.DATA_DIR / f"pthat_pilot_{tag}.npz"
    res = {}
    for k, g, root in (("aa", a.auau_glob, aa_root), ("pp", a.pp_glob, R.PP19_ROOT)):
        fs = R.files(g) if g else R.from_root(root)[0]
        if not fs:
            sys.exit(f"pthat_pilot.py: no finished {k} files ({g or root})")
        raw, n, nk, wl, _ = R.collect(fs, a.j)
        print(f"{k}: {len(fs)} files, {n} events ({nk} in the cut), windows {wl}", flush=True)
        res.update({f"{k}_w": raw["w"], f"{k}_keep": raw["keep"], f"{k}_gwin": raw["gwin"],
                    f"{k}_gidx": raw["gidx"], f"{k}_wl": np.array(raw["wl"], float)})
        res.update({f"{k}_rows_{key}": v for key, v in raw["rows"].items() if key != "_hole_mode"})
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **res)
    print(f"-> {os.path.relpath(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
