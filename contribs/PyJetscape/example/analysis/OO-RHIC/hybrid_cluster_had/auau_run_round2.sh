#!/bin/bash
# next round: direction memory and the one-hadron rule, seeds 967001..967008, drop_thermal_pairs 1 throughout
M=$HOME/prod/AuAu-RHIC_runs/mac; X=--xml-set=JetHadronization
B="$X/debug_cluster_mass=1 $X/drop_thermal_pairs=1 $X/cluster_step=1 $X/cluster_direction=1"
for seed in $(seq 967001 967008); do
  OMP=2 $M/run1p_b_mac.sh $seed 280 $M/run1p_b_a_dir078 $B &
  OMP=2 $M/run1p_b_mac.sh $seed 280 $M/run1p_b_a_dir030 $B $X/cluster_smear=0.3 &
  OMP=2 $M/run1p_b_mac.sh $seed 280 $M/run1p_b_b_light $B $X/cluster_light=1 &
  OMP=2 $M/run1p_b_mac.sh $seed 280 $M/run1p_b_c_light_cn $B $X/cluster_light=1 $X/cluster_negative=1 &
  OMP=2 $M/run1p_b_mac.sh $seed 280 $M/run1p_b_c_mmax10 $B $X/cluster_light=1 $X/cluster_negative=1 $X/cluster_one_hadron_mmax=1.0 &
  OMP=2 $M/run1p_b_mac.sh $seed 280 $M/run1p_b_c_mmax16 $B $X/cluster_light=1 $X/cluster_negative=1 $X/cluster_one_hadron_mmax=1.6 &
  wait; echo "$(date +%T) seed $seed done"
done
