#!/usr/bin/env python3
"""
example/rivet_ana/merge_pthat_windows.py -- combine Rivet outputs of pTHat windows, from one or
several campaigns, into one YODA file.  Runs in the Rivet environment (needs rivet-merge).

    python merge_pthat_windows.py OUT.yoda a/auau_pthat5-7.yoda a/auau_pthat7-9.yoda b/auau_pthat7-9.yoda ...

hadrons_to_hepmc3.py writes one HepMC3 file per pTHat window, named by it (<out>_pthat7-9...);
run Rivet on each and keep the window in the YODA name.  The files are grouped by that window:

1. runs of the same window (several campaigns or jobs): rivet-merge -e, equivalent runs; the
   merged cross section is their event-weighted mean, as the readers and auau_raa.py combine the
   jobs' estimates;
2. the windows: rivet-merge without -e, different processes, each with its own cross section.

The analyses must be marked Reentrant: true in their .info, otherwise rivet-merge drops them.
Set RIVET_ANALYSIS_PATH to where their plugins are, as for the rivet runs.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile

WINDOW = re.compile(r"pthat([0-9.]+)-([0-9.]+)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", help="the merged YODA file")
    p.add_argument("files", nargs="+", help="YODA files with pthatLO-HI in their names")
    p.add_argument("--assume-reentrant", action="store_true", dest="reentrant",
                   help="pass --assume-reentrant to rivet-merge: keeps analyses not marked "
                        "Reentrant in their .info; only for those whose finalize() scales with "
                        "crossSection() and sumW() alone (e.g. STAR_2014_I1253360)")
    a = p.parse_args(argv)
    flags = ["--assume-reentrant"] if a.reentrant else []
    groups = {}
    for f in a.files:
        m = WINDOW.search(os.path.basename(f))
        if not m:
            sys.exit(f"merge_pthat_windows.py: no pthatLO-HI in the name of {f}")
        groups.setdefault((float(m.group(1)), float(m.group(2))), []).append(f)
    with tempfile.TemporaryDirectory() as tmp:
        merged = []
        for (lo, hi), fs in sorted(groups.items()):
            if len(fs) == 1:
                merged.append(fs[0])
                continue
            out = os.path.join(tmp, f"pthat{lo:g}-{hi:g}.yoda")
            subprocess.run(["rivet-merge", "-q", "-e", *flags, *fs, "-o", out], check=True)
            merged.append(out)
            print(f"  pTHat {lo:g}-{hi:g}: {len(fs)} runs merged (equivalent)")
        subprocess.run(["rivet-merge", "-q", *flags, *merged, "-o", a.out], check=True)
    print(f"merge_pthat_windows.py: {len(groups)} windows -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
