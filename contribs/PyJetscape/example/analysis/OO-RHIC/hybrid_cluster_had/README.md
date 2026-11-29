# hybrid_cluster_had: Hybrid + cluster hadronization, phases 0 and 1

HybridHadronization with a cluster step: after Hybrid's recombination and string repair, a colour
singlet of one light quark and one light antiquark, at least one of them a thermal parton, with
invariant mass below a threshold decays to two mesons with exact four-momentum instead of going to
Pythia as a string; heavier singlets go to Pythia as before. POWLANG's mass rule
([2202.08732](https://arxiv.org/abs/2202.08732)) applied to the string ends Hybrid repairs with
thermal partons. X-SCAPE branch `hybrid_cluster_hadro` (from `hybrid_hadronization` 54069868),
js-contrib branch `hybrid_cluster_hadro` (from `hybrid_hadronization` 700ec71). Started 2026-11-29
(Mac M3 session; Metal build). Phases 2 (partner choice) and 3 (negative clusters) are not built.

**Model results, not vetted physics results.** The numbers of the mass spectrum are in the
git-ignored `phys_readme.md` next to this file, as for the other OO-RHIC folders.

## The switches (`<JetHadronization>`, all off by default)

| switch | default | what |
|---|---|---|
| `<debug_cluster_mass>` | 0 | phase 0, diagnostic, no hadron changes: 1 = the strings handed to Pythia after `stringprep()` (invariant mass, parton count, end types shower / thermal / fake, hardest parton's energy, pass) summarised in the run summary; 2 = also one `HybridClusterMass` line per string |
| `<cluster_step>` | 0 | phase 1: 1 = the cluster decay (positive pass only) |
| `<cluster_mmax>` | 3.8 | cluster mass threshold in GeV |
| `<cluster_strange_weight>` | -1 | weight of the popped s s̄ pair against u ū and d d̄ (1 each); < 0 = Pythia's `StringFlav:probStoUD` (0.217) |

The drivers pass them with `--xml-set`, e.g. `run_prod_oo_isr.py --jet-hadronization hybrid
--xml-set JetHadronization/cluster_step=1`; no driver change was needed. The cluster hadrons carry
**pstat ±832** (x = 3 cluster, y = 2 with a thermal parton) next to ±811/812/821/822; the HDF5
writers store the status as it comes. Analyses that list Hybrid's classes explicitly do not know
832 yet: `hybrid_had/had_compare.py` (`HYB_CLASSES`) and the `812`/`822` drop option of
`auau_calibration/auau_raa.py` (cluster hadrons are shower-thermal as well). They are left
unchanged here.

## What the cluster step does (X-SCAPE `src/hadronization/HybridHadronization.cc`)

- **Where.** In the pass loop of `DoHadronization`, after `stringprep()` (and the negative pass's
  zeroing of fake partons), before `invoke_py()`. `stringprep()` puts the junction systems first in
  `HH_pyremn` (their partons carry the mother/daughter indices `invoke_py` uses) and the plain
  strings last, without index links; it now records where the plain strings start. Only those are
  touched, so removing two partons needs no reindexing.
- **Which singlets.** A quark (col > 0, acol 0) and an antiquark whose anticolour is that tag, the
  tag used exactly twice in the whole list (junction legs included), both without mother/daughter
  links, no fake parton, at least one `is_thermal()`, both u, d or s, mass below `cluster_mmax`.
  Heavy flavour, gluon ends, longer chains and junctions stay with Pythia.
- **Decay.** Popped u, d or s pair; the meson pair (q f̄)(f q̄') chosen by weight
  (popped-flavour weight) × (2J₁+1)(2J₂+1) × flavour-mixing weights × two-body momentum p*
  (the Herwig rule). The mesons are those `set_meson_id` makes up to `<reco_Mlevelmax>` (its
  quantum-number scheme and its weights of the neutral π⁰/η/η′, ρ⁰/ω, φ states), with PDG masses
  from Pythia; Goldstone bosons are allowed (recombination's `reco_goldstone` does not apply).
  With the default level 1: L = 0 and L = 1 mesons. Isotropic in the cluster rest frame; the second
  hadron takes the rest, so the four-momentum is exact. Both hadrons at the mean space-time point
  of the two partons.
- **Below the two-meson threshold** the singlet stays with Pythia (counted; none seen so far).
- **Bookkeeping.** The hadrons go into `HH_hadrons` with a new `is_cluster` flag; with
  `<reco_hadrons_in_pythia>1` they are decayed in a Pythia call of their own (made only if there
  are any, so the random stream is untouched otherwise) and their decay products keep the flag and
  the cluster's position. The two partons leave `HH_pyremn`; the thermal partner stays marked as
  used and enters the negative pass as a hole, as before.
- **Run summary.** Candidates, decays (shower-thermal / thermal-thermal), above the threshold,
  below the two-meson threshold, heavy flavour, the hadron species, and per cluster the largest
  |p_partons − p_hadrons| component and the number of charge and strangeness mismatches.

## Files

| file | what |
|---|---|
| `cluster_mass_spectrum.py` | phase 0: reads the `HybridClusterMass` lines of logs, writes `<label>_strings.npz`, `_summary.txt`, `_mass.png` to `../results/hybrid_cluster_had/` (two-parton strings by end type, both passes; shower-thermal by the hardest parton's energy) |
| `cluster_checks.py` | `identity A B`: hadron files bit for bit (ASCII or the drivers' HDF5); `pairs FILE`: the cluster pairs of an ASCII file from a run with `<pythia_decays>off`, `<reco_hadrons_in_pythia>0` (pair mass below the threshold, net charge and strangeness of a light q q̄) |
| `run_checks.sh` | all runs and checks below: `./run_checks.sh REF_BUILD NEW_BUILD OUTDIR` (about 5 min on the M3) |

## What was run (Mac M3, Metal build, 2026-11-29)

Builds: `X-SCAPE-hybrid/build_hybrid` (branch `hybrid_hadronization` 54069868, the reference) and
`X-SCAPE-hybrid-cluster/build_cluster` (`hybrid_cluster_hadro`), same CMake options (Release; MUSIC,
iSS, 3DGlauber, ROOT, JS_CONTRIB, JS_PYJETSCAPE, METAL on). Mac against Mac, no GB10 files.

- **Brick:** `config/jetscape_user_brick_hybrid_hadronization.xml` (the setup of
  [2501.16482](https://arxiv.org/abs/2501.16482): 100 GeV quark gun, Matter + LBT, 0.3 GeV brick of
  4 fm, Hybrid with `reco_hadrons_in_pythia` 1), seed 42, 50 events per run (500 for phase 0).
- **O+O 200 GeV:** `prod_OO_isr/run_prod_oo_isr.py --jet-hadronization hybrid` (ISR, 3dMCGlauber,
  MUSIC on Metal, Matter + LBT; Hybrid samples its thermal partons on MUSIC's own surface,
  T_c = 0.15 GeV), seed 4242, 4 events per run (100 events, seed 5150, for phase 0). No Au+Au
  "run 1′" input on the Mac.

## Checks (code checks)

1. **Switches off = identical.** Brick, 50 events: the final-state hadron files of `build_hybrid`
   and of `build_cluster` with the defaults are identical (sha256), also with
   `<debug_cluster_mass>2`; two `build_hybrid` runs are identical to each other. O+O, 4 events: all
   `hadrons/*` datasets of the `_hadrons_jet_frag.h5` files identical, off and with the diagnostic.
2. **Conservation per cluster.** Brick, 50 events, cluster step on: 693 clusters, largest
   |p_partons − p_hadrons| component 1.8e-15 GeV, 0 charge and 0 strangeness mismatches; O+O,
   4 events: 40 clusters, 2.9e-15 GeV, 0 and 0. From the output file (`pairs`, decays off,
   reco hadrons not given to Pythia): 693 pairs, every event an even number of +832 hadrons, pair
   masses 0.30–3.64 GeV (all below 3.8), net charge and strangeness of every pair in {−1, 0, +1}.
   With decays off and `reco_hadrons_in_pythia` 1 the file holds exactly the 1386 cluster hadrons
   the summary reports.
3. **Phase 0 spectrum:** in `phys_readme.md`; the method in `cluster_mass_spectrum.py`.

## Points that differ from the plan

- **Thermal-thermal singlets.** Most two-parton strings of the positive pass have two thermal ends
  (thermal partons that recombination or the string repair used get their colour line closed by
  their nearest thermal "sibling", `findthermalsibling`). They are light (about 1 GeV) and, with
  the rule "at least one end thermal", the cluster step decays them too: in the brick 594 of 693
  clusters, in O+O 19 of 40. The plan's picture (a jet parton with a thermal partner) is the
  shower-thermal class. Whether thermal-thermal singlets should be clusters is a choice to make
  before phase 2; a switch for it is not built.
- **Two-hadron threshold.** No candidate was below it (the lightest pair is ππ).
- **Space-time point.** The cluster hadrons' decay products get the cluster's point (Pythia's
  decay vertex is not added), as the outline asks.
