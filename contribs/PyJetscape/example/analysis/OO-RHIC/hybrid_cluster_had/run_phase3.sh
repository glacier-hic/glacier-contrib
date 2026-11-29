#!/usr/bin/env bash
# hybrid_cluster_had/run_phase3.sh -- phase 3 runs of Hybrid + cluster: configurations of the negative
# pass at fixed seeds, brick and O+O, each a set of <JetHadronization> elements.
#
#   ./run_phase3.sh BUILD OUTDIR BRICK_EVENTS OO_EVENTS NAME=ELEM:VAL,ELEM:VAL ...
#
# e.g. ./run_phase3.sh ../../../../../../build_cluster out 1000 200 \
#        off_s1=scale_negative_hadrons:1 drop_s1=drop_thermal_pairs:1,scale_negative_hadrons:1
# Every run also sets debug_cluster_mass 1 (summary only; no hadron changes). Brick: the tree's
# config/jetscape_user_brick_hybrid_hadronization.xml, seed 42; O+O: prod_OO_isr/run_prod_oo_isr.py
# --jet-hadronization hybrid, seed 6000 (the seeds of run_partner_compare.sh). Then:
# python compare_phase3.py OUTDIR NAME ...
set -euo pipefail
B=$(cd "$1" && pwd); OUT=$2; NB=$3; NO=$4; shift 4
PY=${PYTHON:-python}
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
DRV="$(dirname "$B")/external_packages/js-contrib/contribs/PyJetscape/example/prod_OO_isr"

brick() {  # name elems
  local n=$1 xml="<debug_cluster_mass>1</debug_cluster_mass>" e
  for e in ${2//,/ }; do xml+="<${e%%:*}>${e#*:}</${e%%:*}>"; done
  sed -e "s#<nEvents> 10 </nEvents>#<nEvents> $NB </nEvents>#" \
      -e "s#<outputFilename>test_out</outputFilename>#<outputFilename>$OUT/brick_$n</outputFilename>#" \
      -e "s#<reco_hadrons_in_pythia>1</reco_hadrons_in_pythia>#<reco_hadrons_in_pythia>1</reco_hadrons_in_pythia>$xml#" \
      "$B/../config/jetscape_user_brick_hybrid_hadronization.xml" > "$OUT/brick_$n.xml"
  (cd "$B" && ./runJetscape "$OUT/brick_$n.xml" ../config/jetscape_main.xml > "$OUT/brick_$n.log" 2>&1)
}
oo() {  # name elems
  local n=$1 args=(--xml-set JetHadronization/debug_cluster_mass=1) e
  for e in ${2//,/ }; do args+=(--xml-set "JetHadronization/${e%%:*}=${e#*:}"); done
  (cd "$DRV" && JETSCAPE_BUILD=$B "$PY" run_prod_oo_isr.py --events "$NO" --seed 6000 \
     --jet-hadronization hybrid --no-hydro-file --no-particlize --outdir "$OUT/oo_$n" "${args[@]}" \
     > "$OUT/oo_$n.log" 2>&1)
}
for c in "$@"; do brick "${c%%=*}" "${c#*=}" & done; wait
for c in "$@"; do oo "${c%%=*}" "${c#*=}" & done; wait
echo "done: $OUT"
