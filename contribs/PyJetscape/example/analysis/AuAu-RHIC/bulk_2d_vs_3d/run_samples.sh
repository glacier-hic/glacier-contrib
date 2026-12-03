#!/usr/bin/env bash
# analysis/AuAu-RHIC/bulk_2d_vs_3d/run_samples.sh -- the two bulk samples of dndeta.py: central Au+Au
# 200 GeV, bulk hadrons only (no hard process), each job in its own working directory.
#
#   ./run_samples.sh --out DIR [--build BUILD] [--n2d 1000] [--n3d 300] [--jobs2d 10] [--cpu-fs] [--2d-ymax 1]
#
#   DIR/b2d/       2D: TRENTo + free streaming + 2+1D MUSIC, config/AuAu_SIMS_2d_AA22.xml (TRENTo 0-10 %),
#                  run_prod_jet_single.py --bulk-only, --jobs2d jobs of n2d/jobs2d hydro events, all at
#                  once, free streaming on the GPU (--cpu-fs: on the CPU); seeds 960001-.  Each bulk sample
#                  is a complete boost-invariant event at |eta| < 1 (--2d-ymax Y: the driver's
#                  --bulk-2d-ymax; 0: one unit of eta_s, the files of the first version of this comparison)
#   DIR/b3d/bulk/  3D: 3dMCGlauber + 3+1D MUSIC, config/AuAu_JS_tune_AA22_3d.xml (b < 4.7 fm),
#                  ../run_bulk.sh (jobs of 10, 6 at a time, ~8 GB each); seeds 950001-
#
# The build must have free streaming (USE_FREESTREAM).  On an M3 Max:
# 2D 1000 events in ~2.5 min (10 jobs), 3D 300 events in ~15 min.  Then:
#   python dndeta.py --data DIR      # -> results/bulk_2d_vs_3d.json, read by bulk_2d_vs_3d.ipynb
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EX="$(cd "$HERE/../../.." && pwd)"
OUT=; BUILD=${XSCAPE_BUILD:-}; N2D=1000; N3D=300; J2D=10; FS=(--fs-gpu); YMAX=1
while [ $# -gt 0 ]; do
  case $1 in
    --out) OUT=$2; shift 2 ;;
    --build) BUILD=$2; shift 2 ;;
    --n2d) N2D=$2; shift 2 ;;
    --n3d) N3D=$2; shift 2 ;;
    --jobs2d) J2D=$2; shift 2 ;;
    --cpu-fs) FS=(); shift ;;
    --2d-ymax) YMAX=$2; shift 2 ;;
    -h|--help) sed -n '2,21p' "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
[ -n "$OUT" ] || { sed -n '2,21p' "$0"; exit 2; }
case $OUT in /*) ;; *) OUT="$PWD/$OUT" ;; esac
build=(); [ -n "$BUILD" ] && build=(--build "$BUILD")
[ $((N2D % J2D)) -eq 0 ] || { echo "--n2d must be a multiple of --jobs2d" >&2; exit 2; }
mkdir -p "$OUT/b2d"

echo "2D: $N2D hydro events in $J2D jobs -> $OUT/b2d"
cd "$EX/prod_AuAu_0_10_jet"
t0=$(date +%s)
for k in $(seq 0 $((J2D - 1))); do
  [ -f "$OUT/b2d/bulk_seed$((960001 + k)).json" ] && continue
  OMP_NUM_THREADS=3 OMP_WAIT_POLICY=passive python run_prod_jet_single.py --bulk-only \
      --events $((N2D / J2D)) --seed $((960001 + k)) --user-xml ../config/AuAu_SIMS_2d_AA22.xml \
      ${FS[@]+"${FS[@]}"} ${build[@]+"${build[@]}"} --bulk-2d-ymax "$YMAX" --seed-registry none --outdir "$OUT/b2d" \
      > "$OUT/b2d/bulk_seed$((960001 + k)).log" 2>&1 &
done
wait
echo "2D: $(ls "$OUT"/b2d/*_bulk_bg.h5 | wc -l | tr -d ' ') files, $(( $(date +%s) - t0 )) s"

echo "3D: $N3D hydro events -> $OUT/b3d/bulk"
cd "$HERE/.."
t0=$(date +%s)
./run_bulk.sh --out "$OUT/b3d" ${build[@]+"${build[@]}"} "$N3D"
echo "3D: $(ls "$OUT"/b3d/bulk/*_bulk_bg.h5 | wc -l | tr -d ' ') files, $(( $(date +%s) - t0 )) s"
