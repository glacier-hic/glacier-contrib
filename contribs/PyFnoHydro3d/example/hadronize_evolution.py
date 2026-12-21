#!/usr/bin/env python
"""
contribs/PyFnoHydro3d/example/hadronize_evolution.py -- hydro-evolution files (MUSIC's, or
glacier-ml-fno's FNO predictions) to hadrons: per event, the evolution -> X-SCAPE's
SurfaceFinder -> iSS (oversampled, resonance decays), one hadron file per input.

    python hadronize_evolution.py AuAu_0_10_v1_test_0001.h5 AuAu_0_10_v1_test_0001_U800_s2_best.h5 \\
        --events 0 --oversample 100 --out-dir hadrons/
    # -> hadrons/AuAu_0_10_v1_test_0001_hadrons.h5, hadrons/AuAu_0_10_v1_test_0001_U800_s2_best_hadrons.h5

Live FNO (no prediction file): with --fno-run, each file is MUSIC's and its events are
predicted on the GPU from their initial frames (pyfnohydro3d.live; glacierfno importable):

    python hadronize_evolution.py AuAu_0_10_v1_test_0001.h5 --fno-run runs/larger_check/U800_s2 \\
        --events 0:5 --out-dir hadrons/
    # -> hadrons/AuAu_0_10_v1_test_0001_U800_s2_best_live_hadrons.h5

A MUSIC event and its prediction get the same hadronization and the same iSS seed (see
pyfnohydro3d.hadronize).  Surfaces are ideal (pi^{mu nu} = Pi = 0) unless --viscous rebuilds
them from each evolution (pyfnohydro3d.viscous; --viscous-gpu on the GPU), with MUSIC's
eta/s(T), zeta/s(T) from the file's prod_user_xml, or the AuAu_0_10_v1 string stage when it
records none, or --viscous-xml.  Surfaces are not written unless --save-surface DIR.  An
existing output is refused.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))   # when not installed

from pyfnohydro3d import W_MAX  # noqa: E402
from pyfnohydro3d.hadronize import UNCORRELATED_HELP, hadronize_file  # noqa: E402
from pyfnohydro3d.live import LiveFnoEvolution  # noqa: E402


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
    ap.add_argument("--no-isothermal", action="store_true", dest="no_isothermal",
                    help="keep the SurfaceFinder's interpolated e, P, T per cell instead of the isotherm's (the files before 2026-12-17; iSS then samples some cells hotter and takes 4x longer)")
    ap.add_argument("--uncorrelated-sampling", action="store_true",
                    dest="uncorrelated_sampling", help=UNCORRELATED_HELP)
    ap.add_argument("--viscous", action="store_true",
                    help="rebuild pi^{mu nu} and Pi on each surface from the evolution, so iSS "
                         "applies delta f (default: ideal)")
    ap.add_argument("--viscous-gpu", action="store_true", dest="viscous_gpu",
                    help="--viscous on the GPU (float; a GPU build)")
    ap.add_argument("--viscous-xml", default=None, metavar="XML",
                    help="a jetscape XML whose <MUSIC> block gives eta/s(T), zeta/s(T) "
                         "(default: the file's prod_user_xml, else the AuAu_0_10_v1 string "
                         "stage)")
    ap.add_argument("--eos-table", default=None)
    ap.add_argument("--hadronize-xml", default=None,
                    help="default: the production's config/hadronize.xml")
    ap.add_argument("--save-surface", default=None, metavar="DIR")
    ap.add_argument("--no-smooth-cf", action="store_true",
                    help="skip the smooth Cooper-Frye pass (<stem>_hadrons_smoothcf.npz)")
    ap.add_argument("--fno-run", default=None, metavar="RUN",
                    help="predict the files' events live with this glacier-ml-fno run")
    ap.add_argument("--checkpoint", default="best", choices=["best", "last"])
    ap.add_argument("--batch-size", type=int, default=2,
                    help="events per forward pass (2 = predict.py's default)")
    ap.add_argument("--device", default=None,
                    help="default: MLX on a Mac with mlx, else cuda:0 when available")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    events = None
    if a.events is not None:
        events = (list(range(*map(int, a.events.split(":")))) if ":" in a.events
                  else [int(x) for x in a.events.split(",")])
    out = Path(a.out_dir)
    tag = f"_{Path(a.fno_run).name}_{a.checkpoint}_live" if a.fno_run else ""
    outs = [out / f"{Path(f).stem}{tag}_hadrons.h5" for f in a.files]
    exist = [str(o) for o in outs if o.exists()]
    if exist:
        sys.exit(f"refusing to overwrite: {', '.join(exist)}")
    out.mkdir(parents=True, exist_ok=True)
    predictor = None
    if a.fno_run:
        from glacierfno.inference import FnoPredictor
        predictor = FnoPredictor.from_run(a.fno_run, checkpoint=a.checkpoint, device=a.device)
    for f, o in zip(a.files, outs):
        src = f if predictor is None else LiveFnoEvolution(f, predictor, batch_size=a.batch_size)
        hadronize_file(src, o, events=events, oversample=a.oversample, seed=a.seed,
                       T_sw=a.T_sw, w_max=a.w_max, speed_frame=a.speed_frame,
                       lattice=a.lattice, eos_table=a.eos_table,
                       hadronize_xml=a.hadronize_xml, save_surface=a.save_surface,
                       smooth_cf=not a.no_smooth_cf, isothermal=not a.no_isothermal,
                       uncorrelated=a.uncorrelated_sampling, viscous=a.viscous,
                       viscous_gpu=a.viscous_gpu, viscous_xml=a.viscous_xml)


if __name__ == "__main__":
    main()
