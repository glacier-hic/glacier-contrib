#!/bin/bash
# round 4 runs (Mac M3); see phys_readme.md

# ---- run_T.sh
# round 4, part 3: LBT colour tags on (the launcher recipe with --lbt-colour-tags 1), seeds 967001..967008
M=$HOME/prod/AuAu-RHIC_runs/mac; X=--xml-set=JetHadronization
for seed in $(seq 967001 967008); do
  OMP=4 $M/run1p_b_mac.sh $seed 280 $M/run1p_b_tags_B1 --lbt-colour-tags 1 $X/debug_cluster_mass=1 &
  OMP=4 $M/run1p_b_mac.sh $seed 280 $M/run1p_b_tags_mmax20 --lbt-colour-tags 1 $X/debug_cluster_mass=1 $X/drop_thermal_pairs=1 $X/cluster_step=1 $X/cluster_mmax=2.0 &
  wait; echo "$(date +%T) seed $seed done"
done

# ---- run_T2.sh
# round 4, part 3 addendum: tags on with drop_thermal_pairs 1 only (separates the drop from the cluster step); 6 in parallel
M=$HOME/prod/AuAu-RHIC_runs/mac; X=--xml-set=JetHadronization
run() { OMP=2 $M/run1p_b_mac.sh $1 280 $M/run1p_b_tags_drop --lbt-colour-tags 1 $X/debug_cluster_mass=1 $X/drop_thermal_pairs=1; echo "$(date +%T) seed $1 done"; }
for s in 967001 967002 967003 967004 967005 967006; do run $s & done; wait
for s in 967007 967008; do run $s & done; wait

# ---- run_W.sh
# round 4, part 2: closure test with tuned channel weights (vector 0.3, heavy 0.1, strange 0.7), mmax 2.0
M=$HOME/prod/AuAu-RHIC_runs/mac; X=--xml-set=JetHadronization
for seed in $(seq 967001 967008); do
  OMP=4 $M/run1p_b_mac.sh $seed 280 $M/run1p_b_mmax20_tuned $X/debug_cluster_mass=1 $X/drop_thermal_pairs=1 $X/cluster_step=1 $X/cluster_mmax=2.0 $X/cluster_vector_weight=0.3 $X/cluster_heavy_weight=0.1 $X/cluster_strange_weight=0.7
  echo "$(date +%T) seed $seed done"
done

# ---- tune_grid.sh
# round 4: vector / strange weight grid on the pair diagnostic, seed 967009, 40 events
X=--xml-set=JetHadronization; G=$HOME/prod/AuAu-RHIC_runs/mac/tune
for ws in "$@"; do set -- $ws; (OMP=2 $HOME/prod/AuAu-RHIC_runs/mac/run1p_b_mac.sh 967009 40 $G/w${1}_s${2} $X/drop_thermal_pairs=1 $X/cluster_step=1 $X/cluster_mmax=2.0 $X/debug_cluster_pairs=2 $X/cluster_vector_weight=$1 $X/cluster_strange_weight=$2) & done; wait

# ---- tune_grid2.sh
# round 4: vector / heavy / strange weight grid on the pair diagnostic, seed 967009, 40 events
X=--xml-set=JetHadronization; G=$HOME/prod/AuAu-RHIC_runs/mac/tune
for ws in "$@"; do set -- $ws; (OMP=2 $HOME/prod/AuAu-RHIC_runs/mac/run1p_b_mac.sh 967009 40 $G/w${1}_h${2}_s${3} $X/drop_thermal_pairs=1 $X/cluster_step=1 $X/cluster_mmax=2.0 $X/debug_cluster_pairs=2 $X/cluster_vector_weight=$1 $X/cluster_heavy_weight=$2 $X/cluster_strange_weight=$3) & done; wait
