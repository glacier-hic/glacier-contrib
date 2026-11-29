#!/bin/bash
# Mac M3 (Metal) version of ../hybrid/run1p_b_hybrid.sh, function one (GB10's R2 recipe), on the X-SCAPE
# hybrid_cluster_hadro build. Usage: run1p_b_mac.sh SEED EVENTS OUTDIR [extra driver options, e.g.
# --xml-set=JetHadronization/drop_thermal_pairs=1]
seed=$1; ev=$2; d=$3; shift 3
H=$HOME/JetScape/X-SCAPE-hybrid-cluster; NEX=$H/external_packages/js-contrib/contribs/PyJetscape/example
PY=/opt/homebrew/Caskroom/miniconda/base/envs/fno_env_mlx/bin/python
W7="7-9,9-11,11-14,14-18,18-23,23-30,30-40"
mkdir -p $d
cd $NEX/prod_OO_isr && OMP_NUM_THREADS=${OMP:-4} $PY run_prod_oo_isr.py --build $H/build_cluster \
    --user-xml $NEX/config/OO_MCGlauber_MUSIC_isr_rhictune.xml --events $ev --reuse 20 --seed $seed --pthat-bins $W7 \
    --b-min 0 --no-particlize --no-hydro-file --eta-max 5.2 --outdir $d --max-skipped 30 --seed-registry none \
    --store-partons --xml-set=IS/MCGlauber/projectile=Au --xml-set=IS/MCGlauber/target=Au \
    --xml-set=IS/MCGlauber/nucleon_configuration_from_file=0 --xml-set=IS/grid_max_x=13 --xml-set=IS/grid_max_y=13 \
    --xml-set=Eloss/Matter/QhatParametrizationType=5 --xml-set=Eloss/Matter/alphas=0.3 --xml-set=Eloss/Matter/qhatA=10 \
    --xml-set=Eloss/Matter/qhatB=100 --xml-set=Eloss/Lbt/alphas=0.3 \
    --b-max 4.7 --parton-ymax 1.0 --parton-y-mode any \
    --jet-hadronization hybrid --n-frag 2 --hybrid-remnants 0 --lbt-colour-tags 0 \
    --xml-set=JetHadronization/eCMforHadronization=0 "$@" > $d/run_seed${seed}.log 2>&1
