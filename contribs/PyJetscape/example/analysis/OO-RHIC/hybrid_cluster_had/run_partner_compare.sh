#!/usr/bin/env bash
# hybrid_cluster_had/run_partner_compare.sh -- phase 2: the three partner choices of the string repair
# (<cluster_partner> nearest | min_mass | comoving) at fixed seeds, each with the diagnostic only
# (<debug_cluster_mass>2, cluster step off) and with the cluster step on (shower-thermal only).
#
#   ./run_partner_compare.sh BUILD OUTDIR [BRICK_EVENTS] [OO_EVENTS]
#
# BUILD: a build of X-SCAPE hybrid_cluster_hadro (134767a8 or later). Brick: the tree's
# config/jetscape_user_brick_hybrid_hadronization.xml, seed 42 (default 1000 events). O+O 200 GeV:
# prod_OO_isr/run_prod_oo_isr.py --jet-hadronization hybrid, seed 6000 (default 200 events).
# PYTHON: the interpreter of the build's PyJetscape. Then: python compare_partner.py OUTDIR
set -euo pipefail
B=$(cd "$1" && pwd); OUT=$2; NB=${3:-1000}; NO=${4:-200}
PY=${PYTHON:-python}
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
DRV="$(dirname "$B")/external_packages/js-contrib/contribs/PyJetscape/example/prod_OO_isr"
OPTS="nearest min_mass comoving"

brick() {  # option mode(diag|on)
  local o=$1 m=$2 extra="<cluster_partner>$o</cluster_partner>"
  if [ "$m" = diag ]; then extra+="<debug_cluster_mass>2</debug_cluster_mass>"
  else extra+="<debug_cluster_mass>1</debug_cluster_mass><cluster_step>1</cluster_step>"; fi
  sed -e "s#<nEvents> 10 </nEvents>#<nEvents> $NB </nEvents>#" \
      -e "s#<outputFilename>test_out</outputFilename>#<outputFilename>$OUT/brick_${o}_$m</outputFilename>#" \
      -e "s#<reco_hadrons_in_pythia>1</reco_hadrons_in_pythia>#<reco_hadrons_in_pythia>1</reco_hadrons_in_pythia>$extra#" \
      "$B/../config/jetscape_user_brick_hybrid_hadronization.xml" > "$OUT/brick_${o}_$m.xml"
  (cd "$B" && ./runJetscape "$OUT/brick_${o}_$m.xml" ../config/jetscape_main.xml > "$OUT/brick_${o}_$m.log" 2>&1)
}
oo() {  # option mode
  local o=$1 m=$2 X=JetHadronization
  local args=(--xml-set "$X/cluster_partner=$o")
  if [ "$m" = diag ]; then args+=(--xml-set "$X/debug_cluster_mass=2")
  else args+=(--xml-set "$X/debug_cluster_mass=1" --xml-set "$X/cluster_step=1"); fi
  (cd "$DRV" && JETSCAPE_BUILD=$B "$PY" run_prod_oo_isr.py --events "$NO" --seed 6000 \
     --jet-hadronization hybrid --no-hydro-file --no-particlize --outdir "$OUT/oo_${o}_$m" "${args[@]}" \
     > "$OUT/oo_${o}_$m.log" 2>&1)
}
for m in diag on; do
  for o in $OPTS; do brick "$o" "$m" & done; wait
done
for m in diag on; do
  for o in $OPTS; do oo "$o" "$m" & done; wait
done
echo "done: $OUT"
