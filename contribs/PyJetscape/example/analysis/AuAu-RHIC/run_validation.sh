#!/usr/bin/env bash
# analysis/AuAu-RHIC/run_validation.sh -- the samples of the one-stage Au+Au validation: run 1 (central Au+Au
# 200 GeV with JETSCAPE's chain and Type 3 energy loss), the PP19 p+p reference and the Pythia 8 references.
#
#   ./run_validation.sh [options] PART...
#   ./run_validation.sh --out /data/AuAu-RHIC_val quick         # one small job of every part (a test)
#   ./run_validation.sh --out /data/AuAu-RHIC_val all           # run 1 (a, b, c) and PP19 (pp19, pp19ext)
#   ./run_validation.sh --out /data/AuAu-RHIC_val pythia        # the Pythia 8 references (CPU only)
#   ./run_validation.sh --out DIR --njobs 1 a                   # only the first job of part a (seed 942001)
#
# PARTS (seeds, jobs x events, pTHat windows [GeV]; as the stored samples were made):
#   a        run 1 (a): 100 x 200, seeds 942001-, windows 5-80 (10), hydro reused 20 times
#   b        run 1 (b): 143 x 294, seeds 944001-, windows 7-40 (7), reused 21 times (PythiaGun: the reuse
#            must be a multiple of the number of windows)
#   c        run 1 (c): 80 x 200, seeds 946001-, windows 5-7, 7-9, reused 20 times (the low windows)
#   pp19     PP19: 8 x 20000, seeds 995000-, windows 5-80 (10)
#   pp19ext  PP19 extension: 16 x 8000, seeds 998001-, windows 5-7, 7-9
#   pythia   standalone Pythia 8 with iColored's decays: default (Monash) 8 x 20000, seeds 993000-, and
#            Detroit 8 x 20000, seeds 994000-, windows 5-80 (10)
#   all      a b c pp19 pp19ext;   quick: one small job of a, pp19, pythia into OUT/quick
#   With --medium 2d the Au+Au parts a, b, c (and quick's) run on the 2+1D medium instead, with the same
#   seeds, jobs, events, windows and reuse, into OUT/run1_2d/{a,b,c}: auau_run1_args_2d.txt (user XML
#   config/AuAu_SIMS_2d_AA22.xml: TRENTo with JETSCAPE's SIMS tune, free streaming on the GPU, 2+1D MUSIC;
#   the same Eloss block).  p+p and Pythia are the same references for both media.
# Au+Au: prod_AuAu_0_10_jet/run_prod_jet_single.py with auau_run1_args.txt (user XML
# config/AuAu_JS_tune_AA22_3d.xml: b < 4.7 fm, Type 3: Matter
# QhatParametrizationType 5, alpha_s 0.3, qhatA 10, qhatB 100, LBT alpha_s 0.3; Colorless with iColored's
# decays, close_pair_shift at its default 1) through prod_AuAu_0_10/run_jobs.sh (GPU, CUDA MPS).
# p+p: prod_AuAu_0_10_jet/run_prod_vacuum.py with config/pp19_200.xml and refs/hadronize_pp19_icdecays.xml
# (CPU).  Finished jobs are skipped: the same command resumes.
#
# OPTIONS
#   --out DIR       output root (or $OUT): DIR/run1/{a,b,c}, DIR/pp19/{main,ext}, DIR/pythia/pythia8_*_icdecays
#   --build DIR     X-SCAPE build tree (or $XSCAPE_BUILD; default: the drivers' own, $JETSCAPE_BUILD or the
#                   checkout's build_gpu)
#   -j N            jobs at a time: Au+Au (one GPU, MPS; default 6), p+p and Pythia (CPU; default 10)
#   --njobs N       only N jobs of each part;  --first-job K: starting with job K (0-based; seed = first + K)
#   --n-frag N      Colorless fragmentations per event in the job, Au+Au and p+p alike (default 1, as run 1
#                   and PP19 were made; the quick test stays at 1); auau_raa.py averages them per event
#   --bulk          Au+Au: also the bulk hadrons (run_prod_jet_single.py --bulk-hadrons: iSS on MUSIC's
#                   surface, one independent sample per jet event, <stem>_hadrons_bulk_bg.h5).  Off here
#                   (the driver's default is on): without --bulk the jobs get --no-bulk-hadrons, so they
#                   repeat the stored run-1 files and their cost
#   --bulk-eta-max X  with --bulk: keep only bulk hadrons with |eta| < X (default: the jet files' 1.5;
#                   0: full acceptance)
#   --bulk-oversample N  with --bulk: N independent bulk samples per jet event (default 1)
#   --medium M      Au+Au medium: 3d (default; run 1) or 2d (the 2+1D medium, OUT/run1_2d/<part>)
#   --dry-run       print the commands
#   -- ARGS...      passed on to the Au+Au and p+p drivers after the settings (e.g. -- --xml-set
#                   Eloss/Lbt/colour_tags=1); not to Pythia
# Model results, not vetted.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# CUDA MPS shares the one GPU between the jobs; macOS (Metal) has no such service: run_jobs.sh --mps stops there
MPS=--mps; [ "$(uname -s)" = Darwin ] && MPS=
EX="$(cd "$HERE/../.." && pwd)"
OUT=${OUT:-}; XB=${XSCAPE_BUILD:-}; J_AA=6; J_PP=10; NJOBS=; FIRST=0; DRY=0; bulk=(); BULK=0; NFRAG=1; MEDIUM=3d
usage() { sed -n '2,51p' "$0"; exit 2; }
parts=(); extra=()
while [ $# -gt 0 ]; do
  case $1 in
    --) shift; extra=("$@"); break ;;
    --out) OUT=$2; shift 2 ;;
    --build) XB=$2; shift 2 ;;
    -j) J_AA=$2; J_PP=$2; shift 2 ;;
    --njobs) NJOBS=$2; shift 2 ;;
    --first-job) FIRST=$2; shift 2 ;;
    --bulk) BULK=1; shift ;;
    --bulk-eta-max) bulk+=(--bulk-eta-max "$2"); shift 2 ;;
    --bulk-oversample) bulk+=(--bulk-oversample "$2"); shift 2 ;;
    --n-frag) NFRAG=$2; shift 2 ;;
    --medium) MEDIUM=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage ;;
    -*) echo "unknown option $1" >&2; usage ;;
    *) parts+=("$1"); shift ;;
  esac
done
[ ${#parts[@]} -gt 0 ] && [ -n "$OUT" ] || usage
if [ $BULK = 1 ]; then bulk=(--bulk-hadrons ${bulk[@]+"${bulk[@]}"})
elif [ ${#bulk[@]} -gt 0 ]; then echo "--bulk-eta-max / --bulk-oversample need --bulk" >&2; usage
else bulk=(--no-bulk-hadrons); fi
case $OUT in /*) ;; *) OUT="$PWD/$OUT" ;; esac
build=(); [ -n "$XB" ] && build=(--build "$XB")
W10=5-7,7-9,9-11,11-14,14-18,18-23,23-30,30-40,40-55,55-80
W7=7-9,9-11,11-14,14-18,18-23,23-30,30-40
case $MEDIUM in
  3d) ARGS=$(cat "$HERE/auau_run1_args.txt"); RUN1=run1 ;;
  2d) ARGS=$(cat "$HERE/auau_run1_args_2d.txt"); RUN1=run1_2d ;;
  *) echo "--medium: 3d or 2d, not $MEDIUM" >&2; usage ;;
esac
DECAYS=(--line "111:mayDecay = on" --line "221:mayDecay = on" --line "ParticleDecays:limitTau0 = on"
        --line "ParticleDecays:tau0Max = 10.0")
run() { echo "+ $*"; [ $DRY = 1 ] || "$@"; }
count() { local n=$1; [ -n "$NJOBS" ] && [ "$NJOBS" -lt $((n - FIRST)) ] && n=$((FIRST + NJOBS)); echo $((n - FIRST)); }
# run the command lines of FILE (one job each, already quoted), N at a time; each job writes its own log
parallel() { local file=$1 n=$2
  if [ $DRY = 1 ]; then cat "$file"; return 0; fi
  [ -s "$file" ] || { echo "nothing to run (all done)"; return 0; }
  # one line per job as $1 (no xargs -I: BSD xargs on macOS refuses lines above 255 bytes with it)
  tr '\n' '\0' < "$file" | OMP_NUM_THREADS=1 xargs -0 -n 1 -P "$n" bash -c 'eval "$1" && echo "ok: ${1##* }" || echo "FAILED: ${1##* }"' _
}

auau() {   # part njobs events first_seed reuse windows [outdir]
  local part=$1 n=$2 ev=$3 seed0=$4 reuse=$5 win=$6 dir=${7:-$OUT/$RUN1/$1}
  local nj; nj=$(count "$n"); [ "$nj" -gt 0 ] || return 0
  mkdir -p "$dir"
  local nfrag_aa=(); [ "$NFRAG" = 1 ] || nfrag_aa=(--n-frag "$NFRAG")   # default: the command as run 1's
  ( cd "$EX/prod_AuAu_0_10_jet"
    export PROD_SCRIPT=$PWD/run_prod_jet_single.py TAG_PREFIX=single_jet_seed OMP_NUM_THREADS=3
    run ../prod_AuAu_0_10/run_jobs.sh -j "$J_AA" $MPS --stagger 10 "$nj" "$ev" $((seed0 + FIRST)) "$dir" \
      --reuse "$reuse" --pthat-bins "$win" ${build[@]+"${build[@]}"} $ARGS ${nfrag_aa[@]+"${nfrag_aa[@]}"} ${bulk[@]+"${bulk[@]}"} ${extra[@]+"${extra[@]}"} )
}
pp19() {   # tag njobs events first_seed windows [outdir]
  local tag=$1 n=$2 ev=$3 seed0=$4 win=$5 dir=${6:-$OUT/pp19/$1}
  local nj; nj=$(count "$n"); [ "$nj" -gt 0 ] || return 0
  mkdir -p "$dir"
  local s
  for s in $(seq $((seed0 + FIRST)) $((seed0 + FIRST + nj - 1))); do
    [ -f "$dir/vacuum_jet_seed$s.json" ] && continue
    printf 'cd %q && ' "$EX/prod_AuAu_0_10_jet"
    printf '%q ' python run_prod_vacuum.py --events "$ev" --seed "$s" --user-xml "$EX/config/pp19_200.xml" \
      --pthat-bins "$win" --hadronize-xml "$HERE/refs/hadronize_pp19_icdecays.xml" --n-frag "$NFRAG" --eta-max 1.5 \
      --seed-registry none --outdir "$dir" --workdir "$dir/work/$s" ${build[@]+"${build[@]}"} \
      ${extra[@]+"${extra[@]}"}
    printf '> %q 2>&1 # %s\n' "$dir/vacuum_jet_seed$s.log" "$s"
  done > "$dir/commands.txt"
  parallel "$dir/commands.txt" "$J_PP"
}
pythia() {   # tune njobs events first_seed [outdir]
  local tune=$1 n=$2 ev=$3 seed0=$4 dir=${5:-$OUT/pythia/pythia8_$1_icdecays}
  local nj; nj=$(count "$n"); [ "$nj" -gt 0 ] || return 0
  mkdir -p "$dir"
  local s stem
  for s in $(seq $((seed0 + FIRST)) $((seed0 + FIRST + nj - 1))); do
    stem="$dir/pythia8_${tune}_icdecays_seed${s}_hadrons_jet_frag"
    [ -f "$stem.json" ] && continue
    printf '%q ' python "$HERE/refs/pythia_ref.py" --tune "$tune" --events "$ev" --seed "$s" --out "$stem.h5" \
      "${DECAYS[@]}"
    printf '> %q 2>&1 # %s\n' "$stem.log" "$s"
  done > "$dir/commands.txt"
  parallel "$dir/commands.txt" "$J_PP"
}

expanded=()
for p in "${parts[@]}"; do
  case $p in all) expanded+=(a b c pp19 pp19ext) ;; *) expanded+=("$p") ;; esac
done
for p in "${expanded[@]}"; do
  case $p in
    a) auau a 100 200 942001 20 "$W10" ;;
    b) auau b 143 294 944001 21 "$W7" ;;
    c) auau c 80 200 946001 20 5-7,7-9 ;;
    pp19) pp19 main 8 20000 995000 "$W10" ;;
    pp19ext) pp19 ext 16 8000 998001 5-7,7-9 ;;
    pythia) pythia default 8 20000 993000; pythia detroit 8 20000 994000 ;;
    quick)   # one small job each: Au+Au 20 events (one hydro), PP19 100 events, Pythia 1000 events
      NJOBS=1 FIRST=0 NFRAG=1
      auau a 1 20 942001 20 "$W10" "$OUT/quick/${RUN1}_a"
      pp19 main 1 100 995000 "$W10" "$OUT/quick/pp19"
      pythia default 1 1000 993000 "$OUT/quick/pythia8_default_icdecays" ;;
    *) echo "unknown part $p" >&2; usage ;;
  esac
done
