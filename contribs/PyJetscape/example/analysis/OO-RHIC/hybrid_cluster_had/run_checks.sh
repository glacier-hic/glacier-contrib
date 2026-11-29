#!/usr/bin/env bash
# hybrid_cluster_had/run_checks.sh -- the identity, conservation and phase 0 runs of Hybrid + cluster
# (X-SCAPE branch hybrid_cluster_hadro), small and local: a brick (no hydro) and O+O 200 GeV with MUSIC.
#
#   ./run_checks.sh REF_BUILD NEW_BUILD OUTDIR
#
# REF_BUILD: an X-SCAPE build of hybrid_hadronization (the reference, e.g. X-SCAPE-hybrid/build_hybrid)
# NEW_BUILD: a build of hybrid_cluster_hadro (e.g. X-SCAPE-hybrid-cluster/build_cluster)
# Each build is run with its own tree's config/ (jetscape_main.xml, the brick XML) and its own
# js-contrib driver. PYTHON: the interpreter the builds' PyJetscape was made for (default python).
# Brick: 50 events per run, 500 for the phase 0 spectrum; O+O: 4 events per run, 100 for phase 0.
set -euo pipefail
REF=$(cd "$1" && pwd); NEW=$(cd "$2" && pwd); OUT=$3
PY=${PYTHON:-python}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
drv() { echo "$(dirname "$1")/external_packages/js-contrib/contribs/PyJetscape/example/prod_OO_isr"; }

# ---- brick (config/jetscape_user_brick_hybrid_hadronization.xml, seed 42) ----
brick_xml() {  # name nevents extra-JetHadronization-elements decays reco_in_pythia
  sed -e "s#<nEvents> 10 </nEvents>#<nEvents> $2 </nEvents>#" \
      -e "s#<outputFilename>test_out</outputFilename>#<outputFilename>$OUT/brick_$1</outputFilename>#" \
      -e "s#<pythia_decays>on</pythia_decays>#<pythia_decays>$4</pythia_decays>#" \
      -e "s#<reco_hadrons_in_pythia>1</reco_hadrons_in_pythia>#<reco_hadrons_in_pythia>$5</reco_hadrons_in_pythia>$3#" \
      "$NEW/../config/jetscape_user_brick_hybrid_hadronization.xml" > "$OUT/brick_$1.xml"
}
brick() {  # build name
  (cd "$1" && ./runJetscape "$OUT/brick_$2.xml" ../config/jetscape_main.xml > "$OUT/brick_$2.log" 2>&1)
}
brick_xml ref 50 "" on 1;            brick "$REF" ref
brick_xml off 50 "" on 1;            brick "$NEW" off
brick_xml diag 50 "<debug_cluster_mass>2</debug_cluster_mass>" on 1;  brick "$NEW" diag
brick_xml on 50 "<debug_cluster_mass>1</debug_cluster_mass><cluster_step>1</cluster_step>" on 1;  brick "$NEW" on
brick_xml on_nodecay 50 "<cluster_step>1</cluster_step>" off 1;       brick "$NEW" on_nodecay
brick_xml on_pairs 50 "<cluster_step>1</cluster_step>" off 0;         brick "$NEW" on_pairs
brick_xml diag500 500 "<debug_cluster_mass>2</debug_cluster_mass>" on 1;  brick "$NEW" diag500

# ---- O+O 200 GeV, ISR + 3dMCGlauber + MUSIC + Matter/LBT, Hybrid (prod_OO_isr, seed 4242) ----
oo() {  # build name events seed [driver options]
  local b=$1 n=$2 ev=$3 sd=$4; shift 4
  (cd "$(drv "$b")" && JETSCAPE_BUILD=$b "$PY" run_prod_oo_isr.py --events "$ev" --seed "$sd" \
     --jet-hadronization hybrid --no-hydro-file --no-particlize --outdir "$OUT/oo_$n" "$@" > "$OUT/oo_$n.log" 2>&1)
}
oo "$REF" ref 4 4242
oo "$NEW" off 4 4242
oo "$NEW" diag 4 4242 --xml-set JetHadronization/debug_cluster_mass=2
oo "$NEW" on 4 4242 --xml-set JetHadronization/debug_cluster_mass=1 --xml-set JetHadronization/cluster_step=1
oo "$NEW" diag100 100 5150 --xml-set JetHadronization/debug_cluster_mass=2

# ---- checks ----
set +e
for r in off diag; do "$PY" "$HERE/cluster_checks.py" identity "$OUT/brick_ref_final_state_hadrons.dat" "$OUT/brick_${r}_final_state_hadrons.dat"; done
for r in off diag; do "$PY" "$HERE/cluster_checks.py" identity "$OUT/oo_ref/OO_isr_seed4242_hadrons_jet_frag.h5" "$OUT/oo_$r/OO_isr_seed4242_hadrons_jet_frag.h5"; done
"$PY" "$HERE/cluster_checks.py" pairs "$OUT/brick_on_pairs_final_state_hadrons.dat"
grep -h "cluster step (all\|checks per cluster" "$OUT/brick_on.log" "$OUT/oo_on.log"
"$PY" "$HERE/cluster_mass_spectrum.py" "$OUT/brick_diag500.log" --label brick500
"$PY" "$HERE/cluster_mass_spectrum.py" "$OUT/oo_diag100.log" --label oo100
