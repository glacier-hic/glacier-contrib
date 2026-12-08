#!/usr/bin/env bash
# example/prod_AuAu_0_10/run_jobs.sh
#
# Run N production jobs on one GPU, one seed (and one .h5 file) per job, P at a time.
#
#   ./run_jobs.sh [-j P] [--mps] [--stagger S] [--campaign NAME] NJOBS EVENTS_PER_JOB FIRST_SEED [OUTDIR] [run_prod.py args...]
#   ./run_jobs.sh 20 25 0                         # unique seeds -> ./out/AuAu_0_10_<start time>_00NN.h5
#   ./run_jobs.sh 20 25 0 --campaign mb_a         # the same, named ./out/AuAu_0_10_mb_a_00NN.h5
#   ./run_jobs.sh 20 25 1                         # seeds 1..20 -> ./out/AuAu_0_10_seed00NN.h5
#   ./run_jobs.sh -j 4 --mps 20 25 0              # four at a time, sharing the GPU via CUDA MPS
#   ./run_jobs.sh 20 25 0 out_eta2p5 --grid ../config/grid_x10_eta2p5.yaml
#
# FIRST_SEED 0 (a campaign): every job draws its own seed from OS entropy (run_prod.py
# --seed 0: 1..900000000, not in the seed registry OUTDIR/../seeds_used.tsv, recorded there,
# in the file and in its .json), and the files are numbered NNNN = 1..NJOBS under the campaign
# name: --campaign (before or after the numbers), else the start time YYYYMMDD-HHMMSS.  The name is kept in
# OUTDIR/run_jobs.campaign, so re-running the command resumes the same campaign (one campaign
# per OUTDIR).  FIRST_SEED > 0: seeds FIRST_SEED.. as given, files named by seed,
# <prefix><seed> or with --campaign <base>_<campaign>_seed<seed>: the same seeds give the
# same collisions, which is what paired
# comparisons of settings want and what campaigns meant as more statistics must avoid.
#
# -j P (default 1) keeps P jobs running at once, with bit-identical output per seed.  Each
# job runs in its own working directory (see run_prod.py), so they can start together.
#
# --mps runs the jobs as clients of a CUDA MPS (Multi-Process Service) daemon started for
# this campaign, so their kernels share the GPU instead of being time-sliced; stopped again
# at the end, also on Ctrl-C.  Output is bit-identical.  prod_AuAu_0_10_jet on the GB10
# (events/h): -j 3 155 -> 163, -j 4 159 -> 179 with --mps; no gain for -j 1.  See
# ../../../../docs/BENCHMARK_GB10.md.  The daemon's socket directory must have a short
# path (~100 characters for its UNIX sockets): $MPS_DIR, default
# ${XDG_RUNTIME_DIR:-/tmp}/xscape-mps.<pid>.
#
# macOS (Metal): --mps does not apply.  With -j > 1 split the cores between the jobs, or
# the OpenMP threads oversubscribe them and -j 3 gains nothing: prod_AuAu_0_10_jet on an
# M3 Max (16 cores), events/h: -j 1 132; -j 3 148 by default, 213 with
#   OMP_NUM_THREADS=5 OMP_WAIT_POLICY=passive KMP_BLOCKTIME=0 ./run_jobs.sh -j 3 ...
# (OMP_NUM_THREADS ~ cores / P).  See ../../../../docs/BENCHMARK_M3MAX.md.
#
# A failed job is logged and the others continue; re-run just that seed later.
# Jobs whose .json summary already says complete are skipped (with --write-particlize the
# particlize file must be complete too; events a driver skipped on purpose, its
# events_skipped, count as done), so an interrupted campaign can
# be restarted with the same command.  Give each grid YAML its own OUTDIR: the skip test
# looks at the seed and event count only.
#
# Other productions reuse this script through three environment variables (defaults: this
# folder's): PROD_SCRIPT (the per-job driver), TAG_PREFIX (file names <prefix><seed>.*, and
# <prefix without _seed>_<campaign>_<NNNN>.* for a campaign) and PROD_OUTDIR (the default
# OUTDIR); see ../prod_AuAu_0_10_jet/run_jobs.sh.  TAG_PREFIX can also be set by the caller
# (the wrappers keep it; launch_2gpu.sh and slurm_prod_array.sh pass it into the container),
# e.g. TAG_PREFIX=PbPb_0_30_seed for Pb+Pb jobs of prod_AuAu_0_10_jet: letters, digits, '.',
# '_', '-', ending in _seed.  Every job gets --out <its file name>.h5, so the driver writes
# all its files (.h5, .json, .xml, particlize and hadron files, work/<name>) under the name
# the skip test looks for.  One prefix per OUTDIR (kept in OUTDIR/run_jobs.prefix), as for
# the campaign.
#
# Since js-contrib v1.9 the runner is the jetscape package's jetscape.jobs (also the console
# script xscape-run-jobs, and run_commands() for other launchers); this script sets this
# production's defaults and runs it, with the same options, messages and files as before.
# It runs jobs.py as a file, so the runner itself does not load pyjetscape_core.  --dry-run
# prints each job's command and stops.  (Launchers check an image's run_jobs.sh for the
# options it has: --stagger) and the caller's TAG_PREFIX:- are supported.)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROD_SCRIPT="${PROD_SCRIPT:-$HERE/run_prod.py}"
export TAG_PREFIX="${TAG_PREFIX:-AuAu_0_10_seed}"
export PROD_OUTDIR="${PROD_OUTDIR:-$HERE/out}"
JOBS="$HERE/../../python/jetscape/jobs.py"           # js-contrib's; in a copy of example/ the installed one
[ -f "$JOBS" ] || JOBS="$(python -c 'import importlib.util as u; print(u.find_spec("jetscape").submodule_search_locations[0])')/jobs.py"
exec python "$JOBS" "$@"
