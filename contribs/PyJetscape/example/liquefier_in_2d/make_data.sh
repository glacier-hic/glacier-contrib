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
R="--pgun-phi random"
declare -A GUN=(
  [gluon20_y0]="--hard pgun --pgun-pt 20 --pgun-y 0 --pgun-id 21 $R"
  [gluon40_y0]="--hard pgun --pgun-pt 40 --pgun-y 0 --pgun-id 21 $R"
  [quark20_y0]="--hard pgun --pgun-pt 20 --pgun-y 0 --pgun-id 2 $R"
  [quark40_y0]="--hard pgun --pgun-pt 40 --pgun-y 0 --pgun-id 2 $R"
  [gluon40_y1p5]="--hard pgun --pgun-pt 40 --pgun-y 1.5 --pgun-id 21 $R"
  [dijet40_dy1p25]="--hard pgun-dijet --pgun-pt 40 --pgun-y 0 --pgun-id 21 --pgun2-dy -1.25 $R"
  [dijet40_dy2p5]="--hard pgun-dijet --pgun-pt 40 --pgun-y 1.25 --pgun-id 21 --pgun2-dy -2.5 $R"
  [dijet40_dy2p5_m3]="--hard pgun-dijet --pgun-pt 40 --pgun-y 1.25 --pgun-id 21 --pgun2-dy -2.5 --moments 3 $R"
  [gluon60_y0]="--hard pgun --pgun-pt 60 --pgun-y 0 --pgun-id 21 $R"
  # validation step 4: PythiaGun (Pythia's own ISR and MPI, no extra hard scatterings), the
  # hardest parton at |y| < 1; the analysis takes the leading jet (results.event_axes)
  [pythia20_30]="--hard pythia --pthat-min 20 --pthat-max 30 --parton-ymax 1.0"
  [pythia30_40]="--hard pythia --pthat-min 30 --pthat-max 40 --parton-ymax 1.0"
  # sigma_r in another centrality: 20-30 % (the XML's TRENTo cut changed, see CENT below)
  [gluon40_y0_c20_30]="--hard pgun --pgun-pt 40 --pgun-y 0 --pgun-id 21 $R"
)
# cases in another TRENTo centrality class: low-high [%]
declare -A CENT=([gluon40_y0_c20_30]="20 30")
declare -A EVENTS=(
  [gluon20_y0]=20 [gluon40_y0]=20 [quark20_y0]=10 [quark40_y0]=10 [gluon40_y1p5]=10
  [dijet40_dy1p25]=10 [dijet40_dy2p5]=10 [dijet40_dy2p5_m3]=10 [gluon60_y0]=10
  [pythia20_30]=30 [pythia30_40]=20 [gluon40_y0_c20_30]=10
)
ALL_CASES="gluon20_y0 gluon40_y0 quark20_y0 quark40_y0 gluon40_y1p5 dijet40_dy1p25 dijet40_dy2p5 dijet40_dy2p5_m3 gluon60_y0 pythia20_30 pythia30_40 gluon40_y0_c20_30"
CASES=${CASES:-$ALL_CASES}
# each case's seed: SEED0 + its position in ALL_CASES (stable whatever CASES selects)
declare -A SEED
i=0; for c in $ALL_CASES; do SEED[$c]=$((SEED0 + i)); i=$((i + 1)); done
JOBS3D=${JOBS3D:-4}       # 3D replays at once (GB10: 4 -> ~33 s per event, 1 -> ~40 s)

stems=()
declare -A STEM
for c in $CASES; do
  d=$OUT/$c
  mkdir -p "$d"
  seed=${SEED[$c]:?unknown case $c}
  stem=$d/wake_2d_seed$(printf %04d "$seed")
  STEM[$c]=$stem
  stems+=("$c=$stem")
  nev=${NEV:-${EVENTS[$c]:-10}}
  xml_opt=""
  if [[ -n ${CENT[$c]:-} ]]; then           # the user XML with another TRENTo centrality cut
    read -r clo chi <<< "${CENT[$c]}"
    xml_opt="--user-xml $d/user_c${clo}_${chi}.xml"
    python - "$PROD/../config/AuAu_SIMS_2d_AA22_v2.xml" "$d/user_c${clo}_${chi}.xml" "$clo" "$chi" <<'PY'
import sys, xml.etree.ElementTree as ET
t = ET.parse(sys.argv[1]); c = t.getroot().find("IS/Trento/CutInputs")
c.set("centrality-low", sys.argv[3]); c.set("centrality-high", sys.argv[4]); t.write(sys.argv[2])
PY
  fi
  if [[ $STAGE == all || $STAGE == 2d ]]; then
    ( cd "$PROD" && python run_prod_wake_2d.py --events "$nev" --seed "$seed" ${GUN[$c]} $xml_opt \
        --m2 both --write-surfaces --write-fields 2,3,4,6,8 \
        --correlated --oversample "$OVERSAMPLE" --y-window 3 --fs-gpu \
        --outdir "$d" --main-xml "$MAIN_XML" --seed-registry none > "$stem.log" 2>&1 )
    echo "2D   $c done: $(tail -1 "$stem.log" | cut -c1-120)"
  fi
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
