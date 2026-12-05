#!/usr/bin/env bash
# make_data.sh -- the validation runs of the 2+1D moment legs against their 3D reference
# (README.md).  Per case: the 2D job (run_prod_wake_2d.py, both routes of M2, surfaces, fields,
# droplets), its 3D replay (ref3d.py), the noise-free 2D fold (smooth2d.py); then the figures
# (compare.py).  Everything goes to $OUT/<case>/.
#
#   conda activate js_fno
#   export JETSCAPE_BUILD=<X-SCAPE wake_in_2d build> XSCAPE=<its source tree>
#   OUT=/data/liquefier_in_2d NEV=20 ./make_data.sh            # every case
#   CASES="gluon_y0 gluon_y1p5" NEV=4 ./make_data.sh            # a pilot
#   STAGE=figs ./make_data.sh                                    # only the figures
#
# Settings (environment): OUT, NEV (events per case, default 20), SEED0 (first seed, 1),
# OVERSAMPLE (iSS samples per leg, 2D and 3D, 20), ETA_MAX / DETA (3D grid, 5 / 0.2),
# SIGMA_R (the calibrated route's sigma_r; default jetscape.wake2d's), STAGE (all | 2d | 3d |
# smooth | figs), JOBS (cases run in parallel in the 2D stage, 1).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PROD=$HERE/../prod_AuAu_0_10_jet
OUT=${OUT:-$HERE/out}
NEV=${NEV:-20}
SEED0=${SEED0:-1}
OVERSAMPLE=${OVERSAMPLE:-20}
ETA_MAX=${ETA_MAX:-5}
DETA=${DETA:-0.2}
STAGE=${STAGE:-all}
SIGMA=${SIGMA_R:+--sigma-r $SIGMA_R}
MAIN_XML=${MAIN_XML:-${XSCAPE:?set XSCAPE to the wake_in_2d source tree}/config/jetscape_main.xml}

# case name -> gun options (60 GeV partons, phi random per event; dijets: 100 GeV pairs)
declare -A GUN=(
  [gluon_y0]="--hard pgun --pgun-pt 60 --pgun-y 0 --pgun-id 21"
  [gluon_y1p5]="--hard pgun --pgun-pt 60 --pgun-y 1.5 --pgun-id 21"
  [quark_y0]="--hard pgun --pgun-pt 60 --pgun-y 0 --pgun-id 2"
  [dijet_dy1p25]="--hard pgun-dijet --pgun-pt 100 --pgun-y 0 --pgun-id 21 --pgun2-dy -1.25"
  [dijet_dy2p5]="--hard pgun-dijet --pgun-pt 100 --pgun-y 1.25 --pgun-id 21 --pgun2-dy -2.5"
)
CASES=${CASES:-"gluon_y0 gluon_y1p5 quark_y0 dijet_dy1p25 dijet_dy2p5"}

seed=$SEED0
stems=()
for c in $CASES; do
  d=$OUT/$c
  mkdir -p "$d"
  stem=$d/wake_2d_seed$(printf %04d "$seed")
  stems+=("$c=$stem")
  if [[ $STAGE == all || $STAGE == 2d ]]; then
    ( cd "$PROD" && python run_prod_wake_2d.py --events "$NEV" --seed "$seed" ${GUN[$c]} \
        --pgun-phi random --m2 both --write-surfaces --write-fields 2,3,4,6,8 \
        --correlated --oversample "$OVERSAMPLE" --y-window 3 --fs-gpu \
        --outdir "$d" --main-xml "$MAIN_XML" --seed-registry none > "$stem.log" 2>&1 )
    echo "2D   $c done: $(tail -1 "$stem.log" | cut -c1-120)"
  fi
  if [[ $STAGE == all || $STAGE == 3d ]]; then
    python "$HERE/ref3d.py" "$stem" --eta-max "$ETA_MAX" --deta "$DETA" \
        --oversample "$OVERSAMPLE" > "$stem.ref3d.log" 2>&1
    echo "3D   $c done: $(grep '^ref3d: ->' "$stem.ref3d.log")"
  fi
  if [[ $STAGE == all || $STAGE == smooth ]]; then
    python "$HERE/smooth2d.py" "$stem" $SIGMA > "$stem.smooth2d.log" 2>&1
    echo "fold $c done"
  fi
  seed=$((seed + 1))
done
if [[ $STAGE == all || $STAGE == figs ]]; then
  python "$HERE/compare.py" "${stems[@]}" -o "$OUT/figs" $SIGMA
fi
