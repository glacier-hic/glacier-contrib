#!/usr/bin/env bash
# analysis/liquefier-scan/run_scan.sh -- the liquefier scan: one parton (PGun) per event, shot
# from the origin of a 0-10 % Au+Au 200 GeV medium, with every jet-deposition setting changed
# one at a time from a baseline, on the same backgrounds.  See README.md.
#
#   ./run_scan.sh list [SETTING...]          # the jobs (nothing runs)
#   ./run_scan.sh xml                        # the variant user XMLs -> $OUT/xml
#   ./run_scan.sh pilot                      # baseline, y = 0, 4 jobs: prod + hadronize
#   ./run_scan.sh prod [SETTING...]          # the production (default: every setting), GPUs
#   ./run_scan.sh hadronize [SETTING...]     # the hadron files of finished jobs, CPU
#   ./run_scan.sh all [SETTING...]           # prod, then hadronize
#   ./run_scan.sh check [SETTING...]         # the finished jobs' XMLs: tStart, grid, the setting
#
# SETTINGS (each one change from the baseline; the y groups they run in):
#   baseline         frame bjorken, tau_delay 1.0, e_threshold 2.0, d_diff 0.08, time_relax 0.1  y0 y1p5
#   frame_lab        --liquefier-frame lab                                                       y0 y1p5
#   frame_fluid      --liquefier-frame fluid                                                     y0 y1p5
#   tau_delay_0p5    <CausalLiquefier><tau_delay> 0.5                                            y0
#   tau_delay_2p0    <CausalLiquefier><tau_delay> 2.0                                            y0
#   d_diff_0p04      <CausalLiquefier><d_diff> 0.04 (diffusion speed c = 0.63 instead of 0.89)   y0
#   e_threshold_1p0  <Liquefier><e_threshold> 1.0                                                y0
#   e_threshold_3p0  <Liquefier><e_threshold> 3.0                                                y0
#
# A job: one background (seed), one parton species, one rapidity; the partons' pT in PTS
# (default 20,40 GeV), PER events per pT (default 10), so 20 events, one background reused for
# all of them.  PHI=random (default): every event's phi is random (PGun <phi>random</phi>, from
# the seed and the event number, so event i of a job has the same phi in every setting), and
# every job has its own background: per setting and y group 2 species (u quark 2, gluon 21) x
# NJOB seeds (quarks SEED0 .. SEED0+NJOB-1, gluons the next NJOB), the same in every setting.
# PHI=fixed: the first scan's layout, NBG backgrounds (SEED0, SEED0+1, ...) shared by 2 species x
# 2 directions (phi = 0 and pi/2 in the lab).  In-plane / out-of-plane is decided afterwards
# against each background's participant plane.  The PGun uses grid point i mod K and the
# showers' random numbers follow the events in order, so a job has one rapidity: every setting
# then has the baseline's events one to one (settings acting after the energy loss: the same
# showers and droplets; e_threshold: the same events and backgrounds).
#
# Output: $OUT/<setting>/<y>/<q|g>/gun_seed<seed>.* (PHI=fixed: <q|g>_phi<0|90>/), {h5,json,xml,_particlize.h5,
# _hadrons_*.h5}, logs next to them (<stem>.log, <stem>_hadronize.log).  A job whose .json and
# particlize file exist is skipped, so the same command resumes; hadronize.py --skip-complete
# likewise.
#
# Environment (defaults): OUT (/data/liquefier_scan), PHI (random), NJOB (8), SEED0 (81001), NBG (4,
# PHI=fixed), PTS (20,40), PER
# (10), JPG jobs per GPU (8), NGPU (2), OMP (3), STAGGER seconds between starts on a GPU (10),
# HJOBS hadronization jobs at once (12), HOMP their threads (2), OVERSAMPLE (100), NFRAG (20),
# SHARED_SEEDS (1: the hadronization seeds shared by all settings, hadronize.py --seed-uuid),
# XSCAPE_BUILD (the checkout's build_gpu; not BUILD, which conda sets), LBT_TABLE_CACHE (~/prod_test/lbt_cache/lbt_tables_v1.bin),
# CONDA_ENV (xscape-dev; empty: use the current Python).  Model results, not vetted.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
EX=$(cd "$HERE/../.." && pwd)                       # contribs/PyJetscape/example
PROD=$EX/prod_AuAu_0_10_jet
# the validated Au+Au tune of run 1 (analysis/AuAu-RHIC): MUSIC's grid +-13 fm; its <Liquefier> and
# MUSIC_2 blocks are the two-leg chain's.  <Eloss><tStart> is not in it: 0.6 fm/c from the main XML
# (<tStartFromHydro> 0), checked in every job XML by `check`.
BASE_XML=$EX/config/AuAu_JS_tune_AA22_3d.xml
EXPECT_TSTART=${EXPECT_TSTART:-0.6}
EXPECT_GRID=${EXPECT_GRID:-13}
MAKE_XML=$EX/analysis/zjet/wake_scan/make_xml.py

OUT=${OUT:-/data/liquefier_scan}
SEED0=${SEED0:-81001}
NBG=${NBG:-4}
PHI=${PHI:-random}
NJOB=${NJOB:-8}
case $PHI in random|fixed) ;; *) echo "PHI must be random or fixed, not $PHI" >&2; exit 2 ;; esac
PTS=${PTS:-20,40}
PER=${PER:-10}
JPG=${JPG:-8}
NGPU=${NGPU:-2}
OMP=${OMP:-3}
STAGGER=${STAGGER:-10}
HJOBS=${HJOBS:-12}
HOMP=${HOMP:-2}
OVERSAMPLE=${OVERSAMPLE:-100}
NFRAG=${NFRAG:-20}
SHARED_SEEDS=${SHARED_SEEDS:-1}
CONDA_ENV=${CONDA_ENV-xscape-dev}
export JETSCAPE_BUILD=${XSCAPE_BUILD:-${JETSCAPE_BUILD:-$(cd "$EX/../../../../.." && pwd)/build_gpu}}
export LBT_TABLE_CACHE=${LBT_TABLE_CACHE:-$HOME/prod_test/lbt_cache/lbt_tables_v1.bin}
export MUSIC_CUDA_SYNC=${MUSIC_CUDA_SYNC:-block} OMP_WAIT_POLICY=passive KMP_BLOCKTIME=0

ALL_SETTINGS="baseline frame_lab frame_fluid tau_delay_0p5 tau_delay_2p0 d_diff_0p04 e_threshold_1p0 e_threshold_3p0"
SPECIES="q:2 g:21"
DIRS="0:0 90:1.5707963267948966"

log() { echo "[$(date +%H:%M:%S)] $*"; }

if [ -n "$CONDA_ENV" ]; then
  # shellcheck disable=SC1091
  source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate "$CONDA_ENV"
fi

# setting -> "XML_SET FRAME YGROUPS" (XML_SET: PATH=VALUE for make_xml.py or -)
setting() {
  case $1 in
    baseline)        echo "- bjorken y0,y1p5" ;;
    frame_lab)       echo "- lab y0,y1p5" ;;
    frame_fluid)     echo "- fluid y0,y1p5" ;;
    tau_delay_0p5)   echo "Liquefier/CausalLiquefier/tau_delay=0.5 bjorken y0" ;;
    tau_delay_2p0)   echo "Liquefier/CausalLiquefier/tau_delay=2.0 bjorken y0" ;;
    d_diff_0p04)     echo "Liquefier/CausalLiquefier/d_diff=0.04 bjorken y0" ;;
    e_threshold_1p0) echo "Liquefier/e_threshold=1.0 bjorken y0" ;;
    e_threshold_3p0) echo "Liquefier/e_threshold=3.0 bjorken y0" ;;
    *) echo "unknown setting $1 (one of: $ALL_SETTINGS)" >&2; exit 2 ;;
  esac
}
yval() { case $1 in y0) echo 0 ;; y1p5) echo 1.5 ;; esac; }
xml_of() { local s=$1 set; read -r set _ _ <<< "$(setting "$s")"
  if [ "$set" = - ]; then echo "$BASE_XML"; else echo "$OUT/xml/$s.xml"; fi; }

make_xmls() {
  mkdir -p "$OUT/xml"
  for s in $ALL_SETTINGS; do
    local set; read -r set _ _ <<< "$(setting "$s")"
    [ "$set" = - ] && continue
    python "$MAKE_XML" "$BASE_XML" "$OUT/xml/$s.xml" --set "$set" > /dev/null
    log "xml $s: $set"
  done
}

# one line per job: "DIR SEED SETTING YGROUP PID PHI" (NBG_ONLY / YGROUP_ONLY narrow it; with
# PHI=random NBG_ONLY is the number of seeds per species)
jobs_of() {
  local s ys y sp d b i nbg=${NBG_ONLY:-$NBG} nj=${NBG_ONLY:-$NJOB}
  for s in "$@"; do
    read -r _ _ ys <<< "$(setting "$s")"
    for y in ${ys//,/ }; do
      [ -n "${YGROUP_ONLY:-}" ] && [ "$y" != "$YGROUP_ONLY" ] && continue
      if [ "$PHI" = random ]; then
        i=0
        for sp in $SPECIES; do
          for b in $(seq 0 $((nj - 1))); do
            echo "$OUT/$s/$y/${sp%%:*} $((SEED0 + i * NJOB + b)) $s $y ${sp##*:} random"
          done
          i=$((i + 1))
        done
        continue
      fi
      for sp in $SPECIES; do
        for d in $DIRS; do
          for b in $(seq 0 $((nbg - 1))); do
            echo "$OUT/$s/$y/${sp%%:*}_phi${d%%:*} $((SEED0 + b)) $s $y ${sp##*:} ${d##*:}"
          done
        done
      done
    done
  done
}

done_job() { [ -f "$1/gun_seed$2.json" ] && [ -f "$1/gun_seed$2_particlize.h5" ]; }

# the driver command of one job (quoted, for bash -c)
prod_cmd() {
  local dir=$1 seed=$2 s=$3 y=$4 pid=$5 phi=$6 frame
  read -r _ frame _ <<< "$(setting "$s")"
  local np; np=$(echo "$PTS" | tr ',' '\n' | grep -c .)
  printf 'cd %q && OMP_NUM_THREADS=%s python run_prod_jet.py --hard pgun --pgun-grid %q --pgun-per-point %s ' \
    "$PROD" "$OMP" "$PTS:$(yval "$y")" "$PER"
  printf -- '--pgun-id %s --pgun-phi %s --events %s --seed %s --seed-registry none ' \
    "$pid" "$phi" $((np * PER)) "$seed"
  printf -- '--user-xml %q --liquefier-frame %s --write-particlize both --outdir %q --out %q > %q 2>&1\n' \
    "$(xml_of "$s")" "$frame" "$dir" "gun_seed$seed.h5" "$dir/gun_seed$seed.log"
}

# the production: the jobs round-robin over the GPUs, JPG at a time on each, one CUDA MPS daemon
# per GPU (one per GPU works on these discrete GPUs: docs/BENCHMARK_2x3090.md)
prod() {
  local todo=$OUT/.todo.$$; : > "$todo"
  local line dir seed n=0 skip=0
  while read -r line; do
    read -r dir seed _ <<< "$line"
    if done_job "$dir" "$seed"; then skip=$((skip + 1)); continue; fi
    mkdir -p "$dir"; echo "$line" >> "$todo"; n=$((n + 1))
  done < <(jobs_of "$@")
  log "prod: $n jobs to run, $skip done already ($*)"
  [ "$n" -gt 0 ] || { rm -f "$todo"; return 0; }
  local g pids=() mps=()
  for g in $(seq 0 $((NGPU - 1))); do
    local m=${XDG_RUNTIME_DIR:-/tmp}/lqscan-mps.$$.$g; mkdir -p "$m/pipe" "$m/log"
    CUDA_VISIBLE_DEVICES=$g CUDA_MPS_PIPE_DIRECTORY=$m/pipe CUDA_MPS_LOG_DIRECTORY=$m/log \
      nvidia-cuda-mps-control -d
    mps+=("$m")
  done
  # shellcheck disable=SC2064
  trap "for m in ${mps[*]}; do echo quit | CUDA_MPS_PIPE_DIRECTORY=\$m/pipe nvidia-cuda-mps-control; done" EXIT
  for g in $(seq 0 $((NGPU - 1))); do
    awk -v g="$g" -v n="$NGPU" '(NR - 1) % n == g' "$todo" | {
      k=0
      while read -r line; do
        # shellcheck disable=SC2086
        cmd=$(prod_cmd $line)
        # at most JPG at once on this GPU; the first JPG starts STAGGER s apart
        while [ "$(jobs -rp | wc -l)" -ge "$JPG" ]; do wait -n || true; done
        [ $k -gt 0 ] && [ $k -lt "$JPG" ] && sleep "$STAGGER"
        # an MPS client sees the daemon's GPU only: no CUDA_VISIBLE_DEVICES of its own
        ( env -u CUDA_VISIBLE_DEVICES CUDA_MPS_PIPE_DIRECTORY="${mps[$g]}/pipe" \
            CUDA_MPS_LOG_DIRECTORY="${mps[$g]}/log" bash -c "$cmd" && echo "ok: $line" || echo "FAILED: $line" ) &
        k=$((k + 1))
      done
      wait
    } &
    pids+=($!)
  done
  wait "${pids[@]}"
  rm -f "$todo"
  log "prod: finished ($*)"
}

seed_uuid() { python -c 'import sys, uuid; print(uuid.uuid5(uuid.NAMESPACE_URL, "js-contrib/liquefier-scan/" + sys.argv[1]))' "$1"; }

hadronize() {
  local cmds=$OUT/.hadr.$$; : > "$cmds"
  local line dir seed y p su
  while read -r line; do
    read -r dir seed _ y _ <<< "$line"
    p=$dir/gun_seed${seed}_particlize.h5
    done_job "$dir" "$seed" || continue
    su=()
    # SHARED_SEEDS=1: the sampling and fragmentation seeds from a UUID fixed by (y group, species,
    # direction (PHI=fixed), seed), the same for every setting, instead of each job's random file UUID: the
    # settings then draw the same random numbers (and, with --correlated, the same hadrons where
    # their surfaces agree), so a setting minus the baseline keeps only what the setting changed
    [ "$SHARED_SEEDS" = 1 ] && su=(--seed-uuid "$(seed_uuid "$y/$(basename "$dir")/$seed")")
    printf 'cd %q && { OMP_NUM_THREADS=%s python hadronize.py %q --tags bulk_jet,bulk_bg --correlated --common-seeds --oversample %s %s --skip-complete && OMP_NUM_THREADS=%s python hadronize.py %q --tags jet_frag --n-frag %s %s --skip-complete; } > %q 2>&1 # %s\n' \
      "$PROD" "$HOMP" "$p" "$OVERSAMPLE" "${su[*]-}" "$HOMP" "$p" "$NFRAG" "${su[*]-}" "$dir/gun_seed${seed}_hadronize.log" "$dir/$seed" >> "$cmds"
  done < <(jobs_of "$@")
  log "hadronize: $(wc -l < "$cmds") jobs, $HJOBS at a time"
  tr '\n' '\0' < "$cmds" | xargs -0 -n 1 -P "$HJOBS" bash -c 'eval "$1" && echo "ok: ${1##*# }" || echo "FAILED: ${1##*# }"' _
  rm -f "$cmds"
  log "hadronize: finished"
}

# every finished job's own XML: <Eloss><tStart> EXPECT_TSTART with <tStartFromHydro> 0, <IS> grid
# +-EXPECT_GRID fm, the setting's frame and value; and the job JSON: no event hit the grid's edge
check() {
  jobs_of "$@" | while read -r dir seed s _; do
    done_job "$dir" "$seed" || continue
    local set frame; read -r set frame _ <<< "$(setting "$s")"
    python - "$dir/gun_seed$seed.xml" "$dir/gun_seed$seed.json" "$EXPECT_TSTART" "$EXPECT_GRID" "$frame" "$set" "$PHI" <<'PY' || true
import json, sys, xml.etree.ElementTree as ET
xml, js, tstart, grid, frame, setting, phi = sys.argv[1:]
r = ET.parse(xml).getroot()
def val(path):
    e = r.find(path)
    return None if e is None else (e.text or "").strip()
bad = []
def want(path, v):
    got = val(path)
    if got is None or abs(float(got) - float(v)) > 1e-9:
        bad.append(f"{path} = {got}, not {v}")
want("Eloss/tStart", tstart)
if val("Eloss/tStartFromHydro") not in (None, "0"):
    bad.append(f"Eloss/tStartFromHydro = {val('Eloss/tStartFromHydro')}")
want("IS/grid_max_x", grid); want("IS/grid_max_y", grid)
if val("Liquefier/CausalLiquefier/frame") != frame:
    bad.append(f"frame = {val('Liquefier/CausalLiquefier/frame')}, not {frame}")
if setting != "-":
    path, v = setting.split("=")
    want(path, v)
if phi == "random" and (val("Hard/PGun/phi") or "").lower() != "random":
    bad.append(f"Hard/PGun/phi = {val('Hard/PGun/phi')}, not random")
edge = json.load(open(js)).get("events_hit_edge", {})
if any(edge.values()):
    bad.append(f"events_hit_edge {edge}")
print(("BAD  " if bad else "ok   ") + xml + ("".join("\n     " + b for b in bad)))
sys.exit(1 if bad else 0)
PY
  done
}

cmd=${1:-}; shift || true
sets=("$@"); [ ${#sets[@]} -gt 0 ] || read -r -a sets <<< "$ALL_SETTINGS"
case $cmd in
  list) jobs_of "${sets[@]}" | while read -r l; do echo "$l $(done_job ${l%% *} $(echo "$l" | cut -d' ' -f2) && echo done || echo todo)"; done ;;
  xml) make_xmls ;;
  pilot) # baseline, y = 0: PHI=random 2 species x 2 seeds, PHI=fixed one background (2 x 2 directions)
    np_=1; [ "$PHI" = random ] && np_=2
    make_xmls; NBG_ONLY=$np_ YGROUP_ONLY=y0 prod baseline; NBG_ONLY=$np_ YGROUP_ONLY=y0 hadronize baseline ;;
  prod) make_xmls; prod "${sets[@]}" ;;
  hadronize) hadronize "${sets[@]}" ;;
  all) make_xmls; prod "${sets[@]}"; hadronize "${sets[@]}" ;;
  check) check "${sets[@]}" ;;
  *) sed -n '2,10p' "$0"; exit 2 ;;
esac
