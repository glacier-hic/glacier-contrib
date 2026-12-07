#!/usr/bin/env python3
"""
example/prod_AuAu_0_10_jet/hadrons_to_hepmc3.py

HepMC3 files from a production's hadron files, for Rivet (jetscape.hepmc3_out; the layout of
X-SCAPE's HepMC3 writers, decay-history plan step 4b):

    python hadrons_to_hepmc3.py out/AuAu_0_10_jet_seed0001 --out seed0001.hepmc
    python hadrons_to_hepmc3.py out/ --out campaign.hepmc               # a whole campaign
    python hadrons_to_hepmc3.py out/ --out campaign.hepmc.gz -j 8       # windows in parallel, gzipped
    python hadrons_to_hepmc3.py out/ --out c.hepmc.gz -j 8 --parts 4    # 4 files per window
    python hadrons_to_hepmc3.py out/ --out campaign.hepmc --decay-to pi0_stable --events 0:100
    python hadrons_to_hepmc3.py out/vacuum_jet_seed0003 --out pp.hepmc   # no bulk: jets only

One event per physical event: the jet leg's bulk (sample 0) and the jet hadrons (sample 0),
decayed to --decay-to (default standard: stable at c*tau > 10 mm) with mother links, as the
readers decay them.  Sample 0 of the bulk and of the fragments is the event's proper pair, one
experiment-like event; the other oversamples / fragmentations are not written (they are not
events: analyses that use them stay with the h5 files and jetscape.hadrons_h5).  Statuses: 1 final, 2 decayed, 4 beams, 120 / 121 hole hadrons, 3 hole
partons.  With several pTHat windows one file per window, named by it (<out>_pthat7-9.hepmc).  Needs pyhepmc.
"""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="a production stem, a directory or a glob of hadron files")
    p.add_argument("--out", required=True,
                   help="the HepMC3 file to write (.hepmc; .hepmc.gz writes it gzipped, which "
                        "Rivet reads as it is)")
    p.add_argument("--decay-to", default="standard", dest="decay_to",
                   help="decay level: standard (default), base (as stored), pi0_stable, "
                        "alice_primary, weak (also Lambda, Sigma+-, Xi, Omega, K0S decayed, with "
                        "their decay vertices; not validated), or a comma-separated list of pids "
                        "kept stable")
    p.add_argument("--events", default=None, help="global events a:b (default all)")
    p.add_argument("--no-bulk", action="store_true", dest="no_bulk",
                   help="the jet hadrons only (no bulk_jet hadrons)")
    p.add_argument("--beams", default=None, metavar="PROJ,TARG,SQRTS",
                   help="e.g. Au,Au,200 (default: from the files' system attribute)")
    p.add_argument("--centrality", type=float, default=None, metavar="PERCENT",
                   help="a centrality [%%] written into every event's heavy-ion record, the "
                        "campaign's class (e.g. 5 for 0-10 %%), for Rivet's cent=RAW; "
                        "impact parameter, N_coll and N_part are taken from the files")
    p.add_argument("--parton-ymax", type=float, default=None, dest="parton_ymax", metavar="Y",
                   help="write only events whose hardest partons pass |y| < Y (as the drivers' "
                        "--parton-ymax), each window's cross section scaled by the acceptance: for "
                        "files made without the cut, e.g. the p+p reference of the Au+Au validation")
    p.add_argument("--parton-y-mode", default="any", choices=("any", "leading", "both"),
                   dest="parton_y_mode", help="with --parton-ymax: which partons (default any)")
    p.add_argument("-j", "--jobs", type=int, default=1,
                   help="worker processes: the output files (one per pTHat window, or per part) "
                        "are written in parallel (default 1)")
    p.add_argument("--parts", type=int, default=1,
                   help="split every output file into N files of consecutive events "
                        "(<out>_pthat7-9_partK...), to spread a window, or a campaign with one "
                        "window, over -j workers; in Rivet they are equivalent runs of the "
                        "window (merge_pthat_windows.py merges them with -e)")
    p.add_argument("--one-file", action="store_true", dest="one_file",
                   help="all pTHat windows in one file (Rivet then sees one cross section)")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    from jetscape.hepmc3_out import convert

    decay_to = a.decay_to
    if decay_to and "," in decay_to or decay_to.lstrip("-").isdigit():
        decay_to = [int(q) for q in decay_to.split(",") if q.strip()]
    events = None
    if a.events:
        lo, _, hi = a.events.partition(":")
        events = slice(int(lo) if lo else None, int(hi) if hi else None)
    beams = None
    if a.beams:
        proj, targ, sqrts = a.beams.split(",")
        beams = (proj.strip(), targ.strip(), float(sqrts))
    paths = convert(a.source, a.out, decay_to=decay_to, events=events, bulk=not a.no_bulk,
                    beams=beams, per_pthat_bin=not a.one_file, centrality=a.centrality,
                    parton_ymax=a.parton_ymax, parton_y_mode=a.parton_y_mode,
                    jobs=a.jobs, parts=a.parts, progress=1000)
    for p in paths:
        print(f"hadrons_to_hepmc3.py: -> {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
