# hybrid_cluster_had: Hybrid + cluster hadronization, phases 0 to 3b

HybridHadronization with a cluster step: after Hybrid's recombination and string repair, a colour
singlet of one light quark and one light antiquark, at least one of them a thermal parton, with
invariant mass below a threshold decays to two mesons with exact four-momentum instead of going to
Pythia as a string; heavier singlets go to Pythia as before. POWLANG's mass rule
([2202.08732](https://arxiv.org/abs/2202.08732)) applied to the string ends Hybrid repairs with
thermal partons. X-SCAPE branch `hybrid_cluster_hadro` (from `hybrid_hadronization` 54069868),
js-contrib branch `hybrid_cluster_hadro` (from `hybrid_hadronization` 700ec71). Started 2026-11-29
(Mac M3 session; Metal build). Phase 2 (partner choice) added in X-SCAPE 134767a8, with the cluster
step restricted to shower-thermal singlets by default. Phase 3 (negative clusters), gluon ends and
baryons are not built.

**Status (2026-11-29): frozen.** The cluster route is parked while the thermal return
(`hybrid_thermal_return`) is studied. Working configuration if picked up again: `<cluster_step>1`,
`<cluster_mmax>2.0`, `<drop_thermal_pairs>1`, `<cluster_partner>nearest`, `<cluster_negative>0`,
isotropic, channel weights 1. The tuned weights (vector 0.3, heavy 0.1, strange 0.7) were a closure test,
not a recommendation. The final picture and the open items are in `phys_readme.md`.

**Model results, not vetted physics results.** The numbers of the mass spectrum are in the
git-ignored `phys_readme.md` next to this file, as for the other OO-RHIC folders.

## The switches (`<JetHadronization>`, all off by default)

| switch | default | what |
|---|---|---|
| `<debug_cluster_mass>` | 0 | phase 0, diagnostic, no hadron changes: 1 = the strings handed to Pythia after `stringprep()` (invariant mass, parton count, end types shower / thermal / fake, hardest parton's energy, pass) summarised in the run summary; 2 = also one `HybridClusterMass` line per string |
| `<cluster_step>` | 0 | phase 1: 1 = the cluster decay (positive pass only) |
| `<cluster_mmax>` | 3.8 | cluster mass threshold in GeV |
| `<cluster_strange_weight>` | -1 | weight of the popped s s̄ pair against u ū and d d̄ (1 each); < 0 = Pythia's `StringFlav:probStoUD` (0.217) |
| `<cluster_thermal_pairs>` | 0 | 0 = the cluster step takes only singlets of one shower and one thermal parton; 1 = also two thermal partons (the behaviour of 46a6d37e, reproduced bit for bit) |
| `<cluster_partner>` | nearest | phase 2: the thermal parton that repairs an open quark or antiquark end of a non-thermal parton: `nearest` (as before), `min_mass`, `comoving` (see below). Changes the hadrons also with `cluster_step` 0 |
| `<drop_thermal_pairs>` | 0 | phase 3a: 1 = a plain two-parton thermal-thermal string leaves the positive pass and its two partons are not added as holes (the same partons leave both passes) |
| `<cluster_negative>` | 0 | phase 3b (experimental, off in the working configuration): 1 = hole-hole pairs of the negative pass decay as clusters before its recombination (status −831/−832) |
| `<cluster_direction>` | 0 | 1 = in the two-meson decay of a shower-thermal cluster the meson with the shower quark keeps its direction (Herwig's smearing) |
| `<cluster_smear>` | 0.78 | the smearing of `<cluster_direction>` (cos θ = 1 + smear ln R); 0.78 not confirmed as a Herwig 7 default |
| `<cluster_light>` | 0 | 1 = light pairs: strings below the lightest resonance window, one off-shell meson inside a window below `<cluster_one_hadron_mmax>`, else two mesons |
| `<cluster_one_hadron_mmax>` | 1.3 | the one-meson limit of `<cluster_light>` (GeV) |
| `<cluster_vector_weight>` | 1 | closure test: factor per vector meson in a two-meson channel's weight |
| `<cluster_heavy_weight>` | 1 | closure test: factor per L=1 (or J=2) meson in a two-meson channel's weight |
| `<debug_cluster_pairs>` | 0 | diagnostic, no hadron changes: N = each pair the cluster step takes is also hadronized N times as cluster and as Pythia string (HybridPairDiag) |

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
  links, no fake parton, one shower and one thermal parton (both thermal only with
  `<cluster_thermal_pairs>1`), both u, d or s, mass below `cluster_mmax`.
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

## The partner choice (phase 2, `<cluster_partner>`)

In `findcloserepl`, which every string repair calls (recombination's colour repair, `stringform`,
the string ends and junction legs in `stringprep`), the open end of a **non-thermal** parton gets:

- `nearest`: the nearest acceptable thermal parton in position and time (findcloserepl's distance
  d² = |Δx|² + Δt²), as before;
- `min_mass`: among the acceptable thermal partons with d ≤ `<thermreco_distmax>` (5 fm by
  default, the recombination distance cut), the one with the smallest pair mass with the end;
- `comoving`: among the same candidates, the smallest opening angle with the end.

"Acceptable" is findcloserepl's own test (partner flavour sign, not used, no colour tag yet). If no
thermal parton is within the cut, the nearest is taken as before; if the nearest candidate is an
LBT parton, it stays. Thermal ends (closed by their thermal sibling) and gluon ends
(`findcloserepl_glu`) are unchanged. The run summary counts the calls, the changed partners, the
calls without a candidate in the cut and the mean number of candidates. The diagnostic records the
energy and pT of the thermal end of every shower-thermal two-parton string and of all thermal
partons in the positive pass's strings, next to all sampled thermal partons (`HybridThermalHist`),
to show the bias of the choice.

## The negative pass and thermal-thermal singlets

Every thermal parton that carries a colour tag after recombination (a repair partner or a sibling
closure) is added to the remnants and marked `is_used` at the end of `recomb()`; the repairs in
`stringprep()` mark theirs as well; the negative pass adds every used thermal parton as a hole. The
diagnostic checks it per run: every thermal parton of the positive pass's plain strings is found in
the thermal list and marked used (brick 50 events: 1359 of 1359, 1180 of them in thermal-thermal
pairs; O+O 4 events: 72 of 72, 40 in thermal-thermal pairs). So both partons of a positive-pass
thermal-thermal string enter the negative pass as holes, where they are hadronized on strings with
fake partons. This is why the cluster step leaves thermal-thermal singlets to Pythia by default.

One caveat from the O+O runs (not in the brick): about 1 % of the thermal partons in the positive
pass's strings sit at the position of a used thermal parton but with a different momentum (roughly
half, not a uniform factor); their hole in the negative pass carries the original momentum. Beam
remnants raise the rate but are not the only cause; the pairwise mass adjustment
`set_initial_parton_masses(SP_remnants)` in `stringprep()` is the candidate, not yet confirmed. The
diagnostic's level 2 prints them (`HybridThermalUnmatched`).

## Phase 3a: dropping thermal-thermal pairs (`<drop_thermal_pairs>`)

With `<drop_thermal_pairs>1` a plain two-parton thermal-thermal singlet leaves the positive pass's
Pythia list and its two partons are not added to the negative pass as holes. Each string copy is tied
to its thermal-list entry by flavour, position and momentum; a pair with a momentum mismatch (the O+O
caveat above) is kept, so exactly the same partons leave both passes (checked per event to 1e-13
GeV). Thermal partons in junction systems are kept; there are no thermal-only chains of more than two
partons. Since the same partons leave both sides, positive minus negative would not change if the
negative pass treated these partons as the positive pass does; its change measures that bias. It
changed by more than a few per cent in the brick (numbers in `phys_readme.md`), so phase 3b (clusters
for the remaining holes) was not started.

## Energy account and phase 3b (`<cluster_negative>`)

The diagnostic (`<debug_cluster_mass>`) also keeps a per-pass energy account: partons in (negative
pass: LBT holes, thermal holes, extra partons), thermal partons used, hadrons before Pythia, partons
given to Pythia (shower, thermal, fake), dropped pairs, hadrons after Pythia and after the mass-shell
step. It showed that the positive pass balances and that the negative pass's energy deficit (the
reason for the energy factor above 1) is in its recombination of holes, partly offset by the
fake partons' masses; Pythia is exact.

With `<cluster_negative>1` the negative pass pairs quark and antiquark holes (LBT and thermal) with
each other, nearest first in findcloserepl's distance, before its recombination; a light pair below
`cluster_mmax` decays by the phase 1 two-body rule into two negative mesons (status −832 with a
thermal hole, −831 without). Unpaired holes, heavier or heavy-flavour pairs, gluon holes and extra
partons keep today's treatment. Holes pair only with holes. The pairing's mass spectrum is reported
by the diagnostic also without the switch. The energy factor moves from about 1.2 to about 0.9-0.95
and the fake partons of the negative pass drop by about 70 %, but positive minus negative falls
strongly at low pT (numbers in `phys_readme.md`).

## Direction memory and the one-meson rule

`<cluster_direction>1` (with `<cluster_smear>`, default 0.78): in the two-meson decay of a
shower-thermal cluster the meson with the shower parton's quark goes along that parton's direction in
the cluster rest frame, the other opposite, the angle smeared as in Herwig's ClusterDecayer
(cos θ = 1 + smear ln R, redrawn below −1; checked in Herwig++ 2.6, whose own default is 0.0). Hole
clusters stay isotropic. `<cluster_light>1` (with `<cluster_one_hadron_mmax>`, default 1.3 GeV): a pair
below the lightest resonance window of its flavour content goes to strings, a pair inside a window and
below the limit becomes one meson with m = M (kept out of the mass-shell correction; **with
`<pythia_decays>off` it is written with its off-shell mass m = M**), otherwise two mesons. Both passes.

## Channel weights (closure test)

`<cluster_vector_weight>` and `<cluster_heavy_weight>` (default 1) multiply a two-meson channel's weight per
vector meson (L=0, J=1) and per heavier meson (L=1 or J=2). They were used to test whether the cluster
reproduces the string when the species match (round 4), not as tuned values.

## Files

| file | what |
|---|---|
| `cluster_mass_spectrum.py` | phase 0: reads the `HybridClusterMass` lines of logs, writes `<label>_strings.npz`, `_summary.txt`, `_mass.png` to `../results/hybrid_cluster_had/` (two-parton strings by end type, both passes; shower-thermal by the hardest parton's energy) |
| `cluster_checks.py` | `identity A B`: hadron files bit for bit (ASCII or the drivers' HDF5); `pairs FILE`: the cluster pairs of an ASCII file from a run with `<pythia_decays>off`, `<reco_hadrons_in_pythia>0` (pair mass below the threshold, net charge and strangeness of a light q q̄) |
| `run_checks.sh` | the runs and checks of phase 0 and 1: `./run_checks.sh REF_BUILD NEW_BUILD OUTDIR` (about 5 min on the M3; written for 46a6d37e, where the cluster step also took thermal-thermal singlets: add `<cluster_thermal_pairs>1` to compare with those numbers) |
| `run_partner_compare.sh` | phase 2: the three partner choices at fixed seeds, diagnostic only and with the cluster step on, brick and O+O: `./run_partner_compare.sh BUILD OUTDIR [BRICK_EVENTS] [OO_EVENTS]` |
| `run_phase3.sh` | phase 3: configurations of the negative pass at the phase 2 seeds: `./run_phase3.sh BUILD OUTDIR NB NO NAME=elem:val,elem:val ...` |
| `compare_phase3.py` | phase 3: hadrons per event against a reference with paired per-event errors, pT spectra of positive minus negative, energy factor, fake partons, retries: `python compare_phase3.py OUTDIR REF NAME ...` |
| `auau_run1p_b_mac.sh` | Au+Au run 1′ (b) on the Mac: GB10's launcher recipe (`run1p_b_hybrid.sh`, function `one`) on the `hybrid_cluster_hadro` build: `auau_run1p_b_mac.sh SEED EVENTS OUTDIR [--xml-set=...]` |
| `compare_auau.py` | Au+Au campaigns per event (n_frag samples averaged): counts, pos − neg pT spectra, paired or independent errors against a reference; pooled energy factor, fake partons, retries, energy account, string masses, from the job logs |
| `c_benchmark.py` | benchmark C: energy per primary hadron and species mix of the iSS bulk (`--bulk-hadrons 1 --keep-primaries 1`) against the negative hadrons (decays off, no scaling) by status class |
| `auau_run_round2.sh` | the Au+Au runs of round 2 (direction memory, smear variation, light rule, negative clusters, mmax 1.0 / 1.6) |
| `pair_diag.py` | round 3: the same shower-thermal pairs as cluster (isotropic, direction 0.78) and as a Pythia string, from the `HybridPairDiag` lines of runs with `<debug_cluster_pairs> N`: leading-hadron z, hadrons per pair, species, (m1+m2)/M per mass and parton-energy bin |
| `auau_run_round3.sh` | round 3: the cluster_mmax scan (1.5, 2.0, 2.5) and the pair diagnostic runs |
| `auau_run_round4.sh` | round 4: the tags-on runs, the closure run with tuned channel weights, the weight grids |
| `compare_partner.py` | phase 2: mass spectra, partner spectra against all sampled thermal partons, cluster hadrons (+832) and all jet hadrons per option: `python compare_partner.py OUTDIR` |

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
3. **Phase 0 spectrum and the phase 2 comparison** (brick 1000 events, O+O 200 events per option and
   mode): in `phys_readme.md`; the method in `cluster_mass_spectrum.py`.
4. **Shower-thermal only (134767a8).** Defaults and the diagnostic still bit-identical to
   `build_hybrid` (brick 50 events, O+O 4 events); `<cluster_thermal_pairs>1` reproduces the
   hadrons of 46a6d37e with the cluster step bit for bit (brick and O+O). Restricted step: brick 98
   clusters in 50 events (all shower-thermal; 589 thermal-thermal singlets left to Pythia, 21 above
   3.8 GeV), O+O 17 in 4 events (21 left, 4 above); largest |p_partons − p_hadrons| 1.8e-15 GeV, no
   charge or strangeness mismatch; `pairs`: 98 pairs, masses 0.35–3.78 GeV, light q q̄ quantum
   numbers. The default partner `nearest` is bit-identical as well (it is the old code path).

## Points that differ from the plan

- **Thermal-thermal singlets.** Most two-parton strings of the positive pass have two thermal ends
  (thermal partons that recombination or the string repair used get their colour line closed by
  their nearest thermal "sibling"). They are light (about 1 GeV); with the rule "at least one end
  thermal" (46a6d37e) the cluster step decayed them too: in the brick 594 of 693 clusters, in O+O
  19 of 40. Decision (2026-11-29): shower-thermal only by default, `<cluster_thermal_pairs>1` keeps
  the old behaviour; their treatment is deferred to phase 3.
- **Two-hadron threshold.** No candidate was below it (the lightest pair is ππ).
- **Space-time point.** The cluster hadrons' decay products get the cluster's point (Pythia's
  decay vertex is not added), as the outline asks.
