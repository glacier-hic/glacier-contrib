#!/usr/bin/env bash
# analysis/AuAu-RHIC/run_bulk.sh -- bulk samples of run 1's medium, and nothing more: central Au+Au 200 GeV
# with run 1's string and hydro settings (config/AuAu_JS_tune_AA22_3d.xml: 3dMCGlauber with the RHIC bulk tune, b < 4.7 fm,
# MUSIC), MUSIC's freeze-out surface, iSS in the job -> the bulk hadrons, one unit per hydro event
# (<stem>_hadrons_bulk_bg.h5, jetscape.hadrons_h5).  No hard process, no energy loss, no analysis.
#
#   ./run_bulk.sh --out DIR quick              # one job of 2 hydro events (a test)
#   ./run_bulk.sh --out DIR 300                # 300 hydro events, in jobs of --per-job events
#   ./run_bulk.sh --out DIR --dry-run 300      # print the command
#
# OPTIONS
#   --out DIR         output root (or $OUT): DIR/bulk (DIR/quick/bulk for the test)
#   --build DIR       X-SCAPE build tree (or $XSCAPE_BUILD; default: the driver's, $JETSCAPE_BUILD or the
#                     checkout's build_gpu)
#   -j N              jobs at a time on the GPU, with CUDA MPS (default 6)
#   --per-job N       hydro events per job (default 10)
#   --oversample N    iSS samples per hydro event (default 1; --bulk-oversample is the same option)
#   --first-seed S    seed of the first job (default 950001; job k has seed S + k)
#   --eta-max X       keep only hadrons with |eta| < X in the file (default: all)
#   --dry-run         print the command
#   -- ARGS...        passed on to the driver (prod_AuAu_0_10_jet/run_prod_jet_single.py --bulk-only)
# Finished jobs are skipped: the same command resumes.  Model results, not vetted.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# CUDA MPS shares the one GPU between the jobs; macOS (Metal) has no such service: run_jobs.sh --mps stops there
MPS=--mps; [ "$(uname -s)" = Darwin ] && MPS=
EX="$(cd "$HERE/../.." && pwd)"
OUT=${OUT:-}; XB=${XSCAPE_BUILD:-}; J=6; PER=10; OVER=1; SEED0=950001; ETA=; DRY=0; SIZE=
usage() { sed -n '2,22p' "$0"; exit 2; }
extra=()
while [ $# -gt 0 ]; do
  case $1 in
    --) shift; extra=("$@"); break ;;
    --out) OUT=$2; shift 2 ;;
    --build) XB=$2; shift 2 ;;
    -j) J=$2; shift 2 ;;
    --per-job) PER=$2; shift 2 ;;
    --oversample|--bulk-oversample) OVER=$2; shift 2 ;;
    --first-seed) SEED0=$2; shift 2 ;;
    --eta-max) ETA=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage ;;
    -*) echo "unknown option $1" >&2; usage ;;
    *) [ -z "$SIZE" ] || usage; SIZE=$1; shift ;;
  esac
done
[ -n "$SIZE" ] && [ -n "$OUT" ] || usage
case $OUT in /*) ;; *) OUT="$PWD/$OUT" ;; esac
if [ "$SIZE" = quick ]; then
  NJOBS=1; PER=2; DIR=$OUT/quick/bulk
else
  case $SIZE in ''|*[!0-9]*) echo "size must be a number of hydro events or 'quick'" >&2; usage ;; esac
  NJOBS=$(( (SIZE + PER - 1) / PER )); DIR=$OUT/bulk
  [ $((NJOBS * PER)) -eq "$SIZE" ] || echo "note: $NJOBS jobs x $PER = $((NJOBS * PER)) hydro events"
fi
args=(--bulk-only --bulk-oversample "$OVER" --user-xml "$EX/config/AuAu_JS_tune_AA22_3d.xml" --seed-registry none)
[ -n "$XB" ] && args+=(--build "$XB")
[ -n "$ETA" ] && args+=(--bulk-eta-max "$ETA")
cmd=(../prod_AuAu_0_10/run_jobs.sh -j "$J" $MPS --stagger 10 "$NJOBS" "$PER" "$SEED0" "$DIR"
     "${args[@]}" ${extra[@]+"${extra[@]}"})
cd "$EX/prod_AuAu_0_10_jet"
export PROD_SCRIPT=$PWD/run_prod_jet_single.py TAG_PREFIX=bulk_seed OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
echo "+ ${cmd[*]}"
[ $DRY = 1 ] && exit 0
mkdir -p "$DIR"
"${cmd[@]}"
