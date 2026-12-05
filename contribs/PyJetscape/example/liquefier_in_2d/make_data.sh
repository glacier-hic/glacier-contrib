#!/usr/bin/env bash
# make_data.sh -- the validation runs of the 2+1D moment legs against their 3D reference
# (README.md).  Per case: the 2D job (run_prod_wake_2d.py, both routes of M2, surfaces, fields,
# droplets), its 3D replay (ref3d.py), the noise-free 2D fold (smooth2d.py); then the figures
# (compare.py).  Everything goes to $OUT/<case>/.
#
#   conda activate js_fno
#   export JETSCAPE_BUILD=<X-SCAPE wake_in_2d build> XSCAPE=<its source tree>
#   OUT=/data/liquefier_in_2d ./make_data.sh                    # every case (the EVENTS table)
#   CASES="gluon20_y0 gluon40_y1p5" NEV=2 ./make_data.sh        # a pilot
#   STAGE=figs ./make_data.sh                                    # only the figures
#
# Settings (environment): OUT, NEV (events per case; default the EVENTS table), SEED0 (first
# seed, 1), JOBS3D (3D replays at once, 4),
# OVERSAMPLE (iSS samples per leg, 2D and 3D, 20), ETA_MAX / DETA (3D grid, 5 / 0.2),
# SIGMA_R (the calibrated route's sigma_r; default jetscape.wake2d's), STAGE (all | 2d | 3d |
# smooth | figs).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PROD=$HERE/../prod_AuAu_0_10_jet
OUT=${OUT:-$HERE/out}
SEED0=${SEED0:-1}
OVERSAMPLE=${OVERSAMPLE:-20}
ETA_MAX=${ETA_MAX:-5}
DETA=${DETA:-0.2}
STAGE=${STAGE:-all}
SIGMA=${SIGMA_R:+--sigma-r $SIGMA_R}
MAIN_XML=${MAIN_XML:-${XSCAPE:?set XSCAPE to the wake_in_2d source tree}/config/jetscape_main.xml}

# case name -> gun options (phi random per event) and events (NEV overrides all)
declare -A GUN=(
  [gluon20_y0]="--hard pgun --pgun-pt 20 --pgun-y 0 --pgun-id 21"
  [gluon40_y0]="--hard pgun --pgun-pt 40 --pgun-y 0 --pgun-id 21"
  [quark20_y0]="--hard pgun --pgun-pt 20 --pgun-y 0 --pgun-id 2"
  [quark40_y0]="--hard pgun --pgun-pt 40 --pgun-y 0 --pgun-id 2"
  [gluon40_y1p5]="--hard pgun --pgun-pt 40 --pgun-y 1.5 --pgun-id 21"
  [dijet40_dy1p25]="--hard pgun-dijet --pgun-pt 40 --pgun-y 0 --pgun-id 21 --pgun2-dy -1.25"
  [dijet40_dy2p5]="--hard pgun-dijet --pgun-pt 40 --pgun-y 1.25 --pgun-id 21 --pgun2-dy -2.5"
  [dijet40_dy2p5_m3]="--hard pgun-dijet --pgun-pt 40 --pgun-y 1.25 --pgun-id 21 --pgun2-dy -2.5 --moments 3"
  [gluon60_y0]="--hard pgun --pgun-pt 60 --pgun-y 0 --pgun-id 21"
)
declare -A EVENTS=(
  [gluon20_y0]=20 [gluon40_y0]=20 [quark20_y0]=10 [quark40_y0]=10 [gluon40_y1p5]=10
  [dijet40_dy1p25]=10 [dijet40_dy2p5]=10 [dijet40_dy2p5_m3]=10 [gluon60_y0]=10
)
CASES=${CASES:-"gluon20_y0 gluon40_y0 quark20_y0 quark40_y0 gluon40_y1p5 dijet40_dy1p25 dijet40_dy2p5 dijet40_dy2p5_m3 gluon60_y0"}
JOBS3D=${JOBS3D:-4}       # 3D replays at once (GB10: 4 -> ~33 s per event, 1 -> ~40 s)

seed=$SEED0
stems=()
declare -A STEM
for c in $CASES; do
  d=$OUT/$c
  mkdir -p "$d"
  stem=$d/wake_2d_seed$(printf %04d "$seed")
  STEM[$c]=$stem
  stems+=("$c=$stem")
  nev=${NEV:-${EVENTS[$c]:-10}}
  if [[ $STAGE == all || $STAGE == 2d ]]; then
    ( cd "$PROD" && python run_prod_wake_2d.py --events "$nev" --seed "$seed" ${GUN[$c]} \
        --pgun-phi random --m2 both --write-surfaces --write-fields 2,3,4,6,8 \
        --correlated --oversample "$OVERSAMPLE" --y-window 3 --fs-gpu \
        --outdir "$d" --main-xml "$MAIN_XML" --seed-registry none > "$stem.log" 2>&1 )
    echo "2D   $c done: $(tail -1 "$stem.log" | cut -c1-120)"
  fi
  seed=$((seed + 1))
done
# the 3D replays, JOBS3D at once (each case one process; GPU-bound: 4 gives ~1.2x of 2)
if [[ $STAGE == all || $STAGE == 3d ]]; then
  export OMP_NUM_THREADS=$(( 20 / JOBS3D > 8 ? 8 : 20 / JOBS3D ))
  for c in $CASES; do
    stem=${STEM[$c]}
    while (( $(jobs -rp | wc -l) >= JOBS3D )); do wait -n; done
    ( python "$HERE/ref3d.py" "$stem" --eta-max "$ETA_MAX" --deta "$DETA" \
          --oversample "$OVERSAMPLE" > "$stem.ref3d.log" 2>&1
      echo "3D   $c done: $(grep '^ref3d: ->' "$stem.ref3d.log")" ) &
  done
  wait
fi
if [[ $STAGE == all || $STAGE == smooth ]]; then
  for c in $CASES; do
    python "$HERE/smooth2d.py" "${STEM[$c]}" $SIGMA > "${STEM[$c]}.smooth2d.log" 2>&1
    echo "fold $c done"
  done
fi
if [[ $STAGE == all || $STAGE == figs ]]; then
  python "$HERE/compare.py" "${stems[@]}" -o "$OUT/figs" $SIGMA
fi
