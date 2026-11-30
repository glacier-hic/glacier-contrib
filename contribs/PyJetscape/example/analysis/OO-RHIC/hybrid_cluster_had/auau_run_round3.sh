#!/bin/bash
# round 3: cluster_mmax scan (isotropic cluster step, drop 1), seeds 967001..967008
M=$HOME/prod/AuAu-RHIC_runs/mac; X=--xml-set=JetHadronization
B="$X/drop_thermal_pairs=1 $X/cluster_step=1"
for seed in $(seq 967001 967008); do
  OMP=3 $M/run1p_b_mac.sh $seed 280 $M/run1p_b_mmax15 $B $X/debug_cluster_mass=1 $X/cluster_mmax=1.5 &
  OMP=3 $M/run1p_b_mac.sh $seed 280 $M/run1p_b_mmax20 $B $X/debug_cluster_mass=2 $X/cluster_mmax=2.0 &
  OMP=3 $M/run1p_b_mac.sh $seed 280 $M/run1p_b_mmax25 $B $X/debug_cluster_mass=1 $X/cluster_mmax=2.5 &
  wait; echo "$(date +%T) seed $seed done"
done
# the pair diagnostic (seeds 967001-967002, run alongside):
#   OMP=3 $M/run1p_b_mac.sh SEED 280 $M/run1p_b_pairdiag $X/drop_thermal_pairs=1 $X/cluster_step=1 $X/debug_cluster_pairs=2
#   python pair_diag.py $M/run1p_b_pairdiag/run_seed*.log
