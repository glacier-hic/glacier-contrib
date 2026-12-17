#!/usr/bin/env python
"""
contribs/PyFnoHydro3d/example/hadronize_evolution.py -- hydro-evolution files (MUSIC's, or
glacier-ml-fno's FNO predictions) to hadrons: per event, the evolution -> X-SCAPE's
SurfaceFinder -> iSS (oversampled, resonance decays), one hadron file per input.

    python hadronize_evolution.py AuAu_0_10_v1_test_0001.h5 AuAu_0_10_v1_test_0001_MV_s2_best.h5 \\
        --events 0 --oversample 100 --out-dir hadrons/
    # -> hadrons/AuAu_0_10_v1_test_0001_hadrons.h5, hadrons/AuAu_0_10_v1_test_0001_MV_s2_best_hadrons.h5

A MUSIC event and its prediction get the same hadronization and the same iSS seed (see
pyfnohydro3d.hadronize).  Surfaces are not written unless --save-surface DIR.  An existing
output is refused.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))   # when not installed

from pyfnohydro3d import W_MAX  # noqa: E402
from pyfnohydro3d.hadronize import hadronize_file  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--events", default=None, help="'0', '0,2' or '0:5' (default all)")
    ap.add_argument("--oversample", type=int, default=100, help="iSS samples per event")
    ap.add_argument("--seed", type=int, default=1, help="base seed")
    ap.add_argument("--T-sw", type=float, default=0.15, help="switching temperature [GeV]")
    ap.add_argument("--w-max", type=float, default=W_MAX)
    ap.add_argument("--speed-frame", default="bjorken", choices=["bjorken", "lab"])
    ap.add_argument("--lattice", default="grid", choices=["grid", "default"])
    ap.add_argument("--eos-table", default=None)
    ap.add_argument("--hadronize-xml", default=None,
                    help="default: the production's config/hadronize.xml")
    ap.add_argument("--save-surface", default=None, metavar="DIR")
    ap.add_argument("--no-smooth-cf", action="store_true",
                    help="skip the smooth Cooper-Frye pass (<stem>_hadrons_smoothcf.npz)")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    events = None
    if a.events is not None:
        events = (list(range(*map(int, a.events.split(":")))) if ":" in a.events
                  else [int(x) for x in a.events.split(",")])
    out = Path(a.out_dir)
    outs = [out / f"{Path(f).stem}_hadrons.h5" for f in a.files]
    exist = [str(o) for o in outs if o.exists()]
    if exist:
        sys.exit(f"refusing to overwrite: {', '.join(exist)}")
    out.mkdir(parents=True, exist_ok=True)
    for f, o in zip(a.files, outs):
        hadronize_file(f, o, events=events, oversample=a.oversample, seed=a.seed,
                       T_sw=a.T_sw, w_max=a.w_max, speed_frame=a.speed_frame,
                       lattice=a.lattice, eos_table=a.eos_table,
                       hadronize_xml=a.hadronize_xml, save_surface=a.save_surface,
                       smooth_cf=not a.no_smooth_cf)


if __name__ == "__main__":
    main()
