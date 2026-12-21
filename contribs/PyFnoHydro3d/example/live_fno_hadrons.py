#!/usr/bin/env python
"""
contribs/PyFnoHydro3d/example/live_fno_hadrons.py -- bulk hadrons from an FNO run live: per
event, the initial frame of a MUSIC event -> the FNO's evolution on the GPU (no prediction
file) -> X-SCAPE's SurfaceFinder -> iSS (10 samples per event, resonance decays) -> one
pyglacier hadron file (tag bulk_bg).

    python live_fno_hadrons.py                                   # the defaults below
    python live_fno_hadrons.py --events 0:2 --oversample 10 --out-dir hadrons_live/
    # -> hadrons_live/AuAu_0_10_v1_test_0001_U800_s2_best_live_hadrons.h5

Defaults: the default model, U800_s2 of the larger check (four-velocity target, 800 training
events, vacuum mask; its best checkpoint) and the first Au+Au 0-10 % test file, both local.  Read the
output with ``pyglacier.hadrons_h5`` or glacier-analysis; ``units/`` holds per event the
surface checks and the time of each stage (seconds_evolution, seconds_surface,
seconds_iss).  The surface is ideal (the FNO predicts no viscous stress): a comparison of
evolutions, not a physics result.

Needs: pyglacier with its compiled core and the X-SCAPE build (iSS tables), torch, and
glacier-ml-fno's glacierfno (from a checkout: --glacier-ml-fno, default ~/Glacier/glacier-ml-fno,
or installed) with its neuraloperator fork.

The model from the OSDF
-----------------------
The trained runs are in the public namespace osdf:///fno4hic (no login to read):

    osdf:///fno4hic/RHIC/models/AuAu_0_10_v1/larger_check/<run>/checkpoints/

FnoPredictor needs three files of a run's checkpoints/ for the best checkpoint:
config.yaml (the architecture), normalizer.npz (the normalization) and
best_model_state_dict.pt (the weights, 1.2 GB).  last_model.pt (3.6 GB: weights plus the
optimizer state, for resuming a training) is not needed.  Fetch them once, keeping the
checkpoints/ folder:

    RUN=U800_s2; SRC=osdf:///fno4hic/RHIC/models/AuAu_0_10_v1/larger_check/$RUN/checkpoints
    mkdir -p models/$RUN/checkpoints
    for f in config.yaml normalizer.npz best_model_state_dict.pt; do
        pelican object get $SRC/$f models/$RUN/checkpoints/
    done
    python live_fno_hadrons.py --run models/$RUN

(``pelican`` is the Pelican client; glacier's ``tools/remote_transfer/js_osdf.py download``
works too, but a pattern over checkpoints/ would also fetch last_model.pt.)  The input
events are on the OSDF too: osdf:///fno4hic/RHIC/hydro/AuAu_0_10_v1/test/.

Streaming the weights instead of downloading them is possible (``torch.load`` takes a file
object, e.g. pelicanfs's ``fsspec.open("osdf:///fno4hic/...")``), but it gains nothing: the
whole 1.2 GB is read into memory at every start either way, while a local copy is read once
over the network.  Streaming pays off for the large event files read in part, not for
weights.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))   # when not installed

HOME = Path.home()
BEST_RUN = HOME / "Glacier/glacier-ml-fno/workflow_torch/runs/larger_check/U800_s2"
TEST_FILE = HOME / "prod/hydro/AuAu_0_10_v1/test/AuAu_0_10_v1_test_0001.h5"


def _rows(spec):
    if spec is None:
        return None
    if ":" in spec:
        return list(range(*map(int, spec.split(":"))))
    return [int(x) for x in spec.split(",")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default=str(BEST_RUN),
                    help="the trained run (directory with checkpoints/); default U800_s2")
    ap.add_argument("--checkpoint", default="best", choices=["best", "last"])
    ap.add_argument("--input", default=str(TEST_FILE),
                    help="a MUSIC evolution file: its events' initial frames are the input")
    ap.add_argument("--events", default=None, help="'0', '0,2' or '0:5' (default all)")
    ap.add_argument("--oversample", type=int, default=10, help="iSS samples per event")
    ap.add_argument("--batch-size", type=int, default=2,
                    help="events per forward pass (2 = predict.py's, so the evolution equals "
                         "its prediction file bit for bit)")
    ap.add_argument("--device", default=None,
                    help="default: MLX on a Mac with mlx, else cuda:0 when available")
    ap.add_argument("--seed", type=int, default=1, help="base seed (per event with prod_seed)")
    ap.add_argument("--no-isothermal", action="store_true", dest="no_isothermal",
                    help="keep the SurfaceFinder's interpolated e, P, T per cell instead of the isotherm's (the files before 2026-12-17; iSS then samples some cells hotter and takes 4x longer)")
    ap.add_argument("--smooth-cf", action="store_true",
                    help="also the smooth Cooper-Frye flow vectors (<out>_smoothcf.npz)")
    ap.add_argument("--glacier-ml-fno", default=str(HOME / "Glacier/glacier-ml-fno"),
                    help="a glacier-ml-fno checkout, used when glacierfno is not installed")
    ap.add_argument("--out-dir", default="hadrons_live")
    a = ap.parse_args(argv)

    try:
        import glacierfno  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(Path(a.glacier_ml_fno) / "python"))
    from glacierfno.inference import FnoPredictor
    from pyfnohydro3d.hadronize import hadronize_file
    from pyfnohydro3d.live import LiveFnoEvolution

    out = Path(a.out_dir) / f"{Path(a.input).stem}_{Path(a.run).name}_{a.checkpoint}_live_hadrons.h5"
    if out.exists():
        sys.exit(f"refusing to overwrite {out}")
    out.parent.mkdir(parents=True, exist_ok=True)

    predictor = FnoPredictor.from_run(a.run, checkpoint=a.checkpoint, device=a.device)
    live = LiveFnoEvolution(a.input, predictor, batch_size=a.batch_size)
    hadronize_file(live, out, events=_rows(a.events), oversample=a.oversample, seed=a.seed,
                   smooth_cf=a.smooth_cf, isothermal=not a.no_isothermal)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
