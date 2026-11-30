# hybrid_had: HybridHadronization against iColored and Colorless on the same partons

How X-SCAPE's HybridHadronization (recombination, also with thermal partons from MUSIC's freeze-out
surface, then Pythia strings) compares with iColored (with the real beam remnants, `iCol-R`) and
Colorless (with and without its close-pair shift, `CL+CPS` / `CL`) when all of them hadronize **the same
partons**: run 1′ part (c) of `../auau_calibration/` (Au+Au 200 GeV, 0–10 %, XS-ISR Type 3, MUSIC reused
20×, p<sub>T</sub>Hat windows 5–7 and 7–9 GeV, 16k events). Started 2026-11-28 (GB10 session; X-SCAPE and
js-contrib branch `hybrid_hadronization`).

**Model results, not vetted physics results.** Findings go to the git-ignored `phys_readme.md`.

## Samples

| name | what | where (GB10) |
|---|---|---|
| `icol` | iCol-R, closure reconnect, n<sub>frag</sub> 10 (offline, `rehadronize_jets.py`) | `~/prod/AuAu-RHIC_runs/rehad/run1p/icol_remn/c` |
| `icol_job` | iCol-R in the job, n<sub>frag</sub> 1 (check) | `.../run1p/c` |
| `icol_reco`, `icol_rglobal`, `icol_thermal`, `icol_fake` | iColored with the real remnants and closure reconnect / reconnect_global / thermal / fake, n<sub>frag</sub> 10 (`rehadronize_icolored.py --beam-ends stored`) | `.../rehad/run1p/icol_remn_*/c` |
| `cl_shift`, `cl_noshift` | Colorless with / without the close-pair shift, n<sub>frag</sub> 10 | `.../rehad/run1p/cl_*/c` |
| `hyb_orig` | Hybrid as close to JETSCAPE's as here possible: no remnants (`--hybrid-remnants 0`), LBT's partons without colour tags (`--lbt-colour-tags 0`), `eCMforHadronization` 0; n<sub>frag</sub> 5 in the job | `~/prod/AuAu-RHIC_runs/hybrid/run1p_c_orig` |
| `hyb_remn` | Hybrid with the real remnants and LBT's colour tags; n<sub>frag</sub> 5 | `.../hybrid/run1p_c_remn` |
| `hyb_fix` | `hyb_orig` with the local negative pass (`<negative_pass_local>1`, X-SCAPE `8343be9f`; thermal sampler as before: `<thermal_lab_flow>0`, `<thermal_surface_tau>0`); n<sub>frag</sub> 5 | `.../hybrid/run1p_c_fix` (`run1p_bc_fix.sh`) |
| `hyb_fix2` | both fixes, X-SCAPE `71575ff1`'s defaults: the local negative pass and the thermal-parton sampler corrected on the 3+1D surface (`<thermal_lab_flow>1`, `<thermal_surface_tau>1`); n<sub>frag</sub> 5; part (b) as well (`run1p_b_fix2`, n<sub>frag</sub> 2) | `.../hybrid/run1p_c_fix2` (`run1p_bc_fix2.sh`) |
| `hyb_fix3` | as `hyb_fix2` plus X-SCAPE `1c61608e`'s `<junction_baryon_mmax>2.0`: a junction cut out of a junction network becomes one baryon only up to 2 GeV, heavier it goes to Pythia as a Y-shaped string; part (c) with `<debug_bookkeeping>1`; part (b) as well (`run1p_b_fix3`) | `.../hybrid/run1p_c_fix3` (`run1p_bc_fix3.sh`) |

Both Hybrid samples: `prod_OO_isr/run_prod_oo_isr.py --jet-hadronization hybrid` with run 1′'s seeds
and job settings (`~/prod/AuAu-RHIC_runs/hybrid/run1p_c_hybrid.sh`), so the partons are identical to
run 1′ event by event (checked); MUSIC's own surface, T<sub>c</sub> = MUSIC's freeze-out temperature
(0.15 GeV), thermal partons sampled again for every fragmentation sample.

**Negative hadrons.** Colorless and Hybrid hadronize the medium's holes themselves (pstat < 0).
iColored drops them; its holes + partner copies are hadronized by `prod_OO_isr/negative_hadrons.py`
into `<stem>_hadrons_jet_neg.h5`: for reconnect from run 1′'s stored Pythia input
(`hybrid/icol_neg/c`), for the other closures from their own input (`rehadronize_icolored.py
--store-input`, n<sub>frag</sub> 1, `hybrid/icol_closure_in/<closure>/c`; `icol_closure_neg_c.sh`), since
the closures differ exactly in their partners. All with `--pairing random` (`hybrid/neg_random/<closure>/c`,
`neg_random_c.sh`): the nearest-angle pairing used before recombined nearby holes into hadrons harder than
the holes (kept as the check `icol_negnear`; `icol_negfar`: the largest-angle pairing, 20 files). Hybrid's
own negative pass has a hard tail as well: at |η| < 1 it makes negative charged hadrons above 4 GeV, where
there are no holes. They are string hadrons (classes −821, −822). Hybrid's energy factor for its negative
hadrons does not cause them: `<JetHadronization><scale_negative_hadrons>0` leaves them in place (X-SCAPE
`ae76e4c0`; factor 1.04 on average, range 0.82–1.27, on seed 969001; `hybrid/negscale_test*.sh`). Their
origin, from `<debug_string_pt>` (`hybrid/negstring_*.sh`): every thermal hole is attached to a fake parton
at rest (68 per event, all in the negative pass); Pythia collapses these tiny strings into one hadron each
and hands the excess mass to the untreated string with the largest invariant mass; a string that has taken
recoil is picked again (its partons copied with status 72 a dozen times and more) and ends as hadrons with
2–4 times its partons' energy.

**Hard tails, counted** (`hybrid_hard_tail.py`: charged hadrons at |η| < 1 above z = p<sub>T</sub>/p<sub>T</sub>Hat 1 and 1.5, per window, sign and class). The local negative pass (`hyb_fix`) has no negative hadrons above z = 1. With the corrected thermal sampler (`hyb_fix2`), positive class-812 hadrons appear above z = 1, most in the 5–7 GeV window. They are decay products of baryons that `stringprep()` forms from the three partons of a junction whose legs are shared with other junctions (`Recombearly1`). There is no kinematic check, and the baryon's mass is the three partons' invariant mass. Once the thermal partons on those legs move with their cells, that mass can reach 20 GeV or more, and Pythia decays the baryon isotropically. Found with a temporary print (`hybrid/diag_heavy/`, seed 969013, 60 events): three junction baryons above 3 GeV, of 3.4, 21 and 26 GeV. The 26 GeV one is the parent of the campaign's back-to-back 13 GeV anti-proton and π<sup>−</sup> in that event. X-SCAPE `1c61608e` adds `<junction_baryon_mmax>` (GeV, default 2): heavier junctions go to Pythia as a junction with three one-quark legs (a Y-shaped string, Hybrid's existing single-junction path) instead of one baryon; `<= 0` is the original, bit-identical.

**Cone bookkeeping** (`hybrid_bookkeeping.py`). The negative pass hadronizes the holes and, by design, every thermal parton the positive pass used (its thermal hole), so the borrowed medium partons cancel in positive − negative. With `<debug_bookkeeping>1` Hybrid logs the negative pass's input partons per event and sample; the script compares, in the cone of parton jets, the partons entering each pass with the hadrons leaving it. A run with `<thermal_partons>0` on the same seeds (`hybrid/diag_vacuum/`) is the reference without the medium's partons.

The notebooks show the positive hadrons first (the jet hadronization of the same partons; each model also
adds medium partons of its own: iColored the partners, Hybrid the thermal partons), then the negative
hadrons, then positive − negative.

## p+p 200 GeV: the models on the same partons (R4)

Does Hybrid "as is" give the same p+p hard spectrum as pp_ref, the denominator of every Au+Au R<sub>AA</sub>
(`../auau_calibration/auau_raa.py`)? pp_ref's chain (oo_bias.py phase 3: `pp200_isr_rhictune.xml`, soft MPI,
b < 3 fm, vacuum jets, MUSIC and iSS in the job), 8 p<sub>T</sub>Hat windows 5–40 GeV, the first 10 jobs of each
pp_ref window (seeds 880000 + 1000 k + 0..9, 500 events each). Started 2026-11-29 (RTX session).

| name | what | where (GB10; RTX: `/data/OO-RHIC_phys/...`) |
|---|---|---|
| `icol_job` | pp_ref itself: iColored in the job, real remnants, closure reconnect, n<sub>frag</sub> 1 | `~/prod/OO-RHIC_phys/pp_ref_w*` |
| `icol` | iCol-R offline from pp_ref's stored input, n<sub>frag</sub> 10 | `~/prod/AuAu-RHIC_runs/rehad/pp_ref/icol_remn/pp_ref_w*` |
| `cl_shift`, `cl_noshift` | Colorless with / without the close-pair shift, n<sub>frag</sub> 10 | `.../rehad/pp_ref/cl_shift`, `cl_noshift` |
| `hyb_orig` | Hybrid in the job: `--jet-hadronization hybrid --n-frag 5 --hybrid-remnants 0`, `eCMforHadronization` 0 (the fakes closing its strings at rest), `--store-partons` | `~/prod/OO-RHIC_phys/hybrid_pp/hyb_orig_w*` (run on the RTX: `hybrid_pp/scripts/`) |
| `hyb_ecm200` | the same with `eCMforHadronization` 200 (R4b): the fakes along the beam, p<sub>z</sub> = ±√s/6, as JETSCAPE runs p+p | `.../hybrid_pp/hyb_ecm200_w*` |
| `hyb_remn200` | R4b with `--hybrid-remnants 1` (R4c): 3dMCGlauber's real beam remnants into Hybrid, as the Au+Au `hyb_remn` | `.../hybrid_pp/hyb_remn_ecm200_w*` |
| `hyb_vac200` | R4b with `<JetHadronization><thermal_partons>0` (R4d, X-SCAPE `e148de14`): no thermal partons even where a fluid exists; in the events without a fluid the same model as R4b (statistically: Hybrid's Pythia draws extra random numbers in every fluid event of R4b, so the later events differ event by event) | `.../hybrid_pp/hyb_vac_ecm200_w*` |
| `py8_monash`, `py8_detroit` | standalone Pythia 8.312, Monash and STAR's Detroit tune (`../refs/pythia_ref.py`, the 8 windows, 4 × 10k events each, seeds 975000–3 / 975100–3), with X-SCAPE's decays (`--line "111:mayDecay = on" --line "221:mayDecay = on" --line "ParticleDecays:limitTau0 = on" --line "ParticleDecays:tau0Max = 10"`); other events, so unpaired | `~/prod/OO-RHIC_phys/pythia_ref_pp/{default,detroit}` (RTX: `/data/...`) |

The Hybrid jobs' stored partons are identical to pp_ref's event by event (first job: 498 of 500 bit-identical,
2 within 1e-9; all jobs: `hybrid_pp/scripts/verify_partons.py --json hybrid_pp/verify_partons.json`), so
pp_ref's own iColored is iColored on the same partons. The vacuum jets have no holes; in the ~35 % of
events with a fluid Hybrid samples thermal partons on MUSIC's surface and hadronizes the used ones' holes as
negative hadrons. Every observable is kept per event with its `has_medium` flag: the notebook shows all events,
the events without a fluid (Hybrid on the jet partons alone) and those with one, each stitched on its own
(w = σ<sub>k</sub> / N<sub>k</sub>, the same weights for every model). Errors: bootstrap over the events of each window,
paired across models.

**Against data:** the hard tune's p+p tables (`../data/data.json`, `../hard_tune/fetch_data.py`): PHENIX π⁰
|y| < 0.35, STAR π⁰ 0 < y < 1 (E d³σ/dp³; (π⁺ + π⁻)/2 stands in, the π⁰ being decayed) and STAR full jets R = 0.5
at |η| < 0.5 and 0.5–0.9 (`../hard_tune/observables.py`'s definition, perpendicular-cone underlying event;
the charged-constituent requirement not applied). STAR's η/π⁰ cannot be formed (η decayed). The windows start at
p<sub>T</sub>Hat 5 GeV: hadrons below ~5 GeV and jets below ~7 GeV are incomplete. The paths are found per machine (`pp_compare.PP_ROOT`, `REHAD_ROOT`, `HYB_ROOT`; env
`PP_REF_ROOT`, `PP_REHAD_ROOT`, `PP_HYB_ROOT`, `PP_PY8_ROOT`).

## Method

Per p<sub>T</sub>Hat window and paired on the event (the models see the same events; within a window every
event has the same weight): spectra (1/N<sub>ev</sub>) d²N/(dp<sub>T</sub> dη) at |η| < 1, positive − negative,
of h<sup>±</sup>, π<sup>±</sup>, K<sup>±</sup>, p, Λ, K⁰<sub>S</sub>; the same against z = p<sub>T</sub> / p<sub>T</sub>Hat (the two
windows as two jet scales: a difference that lines up in z is fragmentation-like, one in p<sub>T</sub>
medium-like); particle ratios; charged anti-k<sub>T</sub> jets R = 0.2, 0.4 with the negative charged hadrons
in the cone subtracted, and p<sub>T,jet</sub> / p<sub>T</sub>Hat; the same jets with 2/3 of the parton-level
negatives in the cone subtracted instead (the holes, for iColored plus its partner copies from each closure's own
Pythia input; the charged fraction as in `../auau_calibration/auau_raa.py`), compared with the negative-hadron
subtraction per model; Hybrid's hadron classes; multiplicity and
energy at mid-rapidity. Errors: bootstrap over the events sharing a reused medium, paired for model
ratios. Not an R<sub>AA</sub>: hadrons above ~5 GeV need the higher windows.

## Files

| file | what |
|---|---|
| `had_compare.py` | per-event rows per model → `../results/hybrid_had/<model>.npz` (`python had_compare.py -j 6 [models]`; redoes a model when its file count changed) |
| `had_plots.py` | figures and tables of the notebooks (spectra with ratio panels, z, particle ratios, Hybrid's classes) |
| `make_hybrid_had_nbs.py` | writes the two notebooks (committed without outputs); `--execute` runs them into `../results/hybrid_had/` (with outputs, + HTML) |
| `hybrid_had_models_c.ipynb` | iCol-R, CL+CPS, CL, Hybrid original-like, with the local negative pass, with both fixes, Hybrid with remnants; checks (iCol-R three ways) |
| `hybrid_vs_icol_closures_c.ipynb` | Hybrid against iColored's four closures (reconnect as reference) |
| `pp_compare.py` | p+p (R4): per-event rows per model → `../results/hybrid_had/pp_<model>.npz` (`python pp_compare.py -j 8 [models]`), the stitching, paired bootstrap and figures of the p+p notebook |
| `make_pp_had_nb.py` | writes `hybrid_had_pp.ipynb` (committed without outputs); `--execute` runs it into `../results/hybrid_had/` |
| `hybrid_had_pp.ipynb` | p+p: pp_ref, iCol-R, CL+CPS, CL, Hybrid original-like on the same partons; all events / no fluid / with fluid |
| `raa_compare.py` | Au+Au hard-hadron and charged-jet R<sub>AA</sub> of run 1′ parts (b) + (c) against PHENIX π<sup>0</sup>, STAR π<sup>±</sup>, STAR h<sup>±</sup> and STAR charged jets 0–10 % (R = 0.2, 0.3, 0.4): reads `../auau_calibration/auau_raa.py`'s results (`~/prod/AuAu-RHIC_runs/hybrid/raa_bc.sh` and `raa_negpt.sh` on the GB10), figures and per-bin tables, with and without the stitching rule |
| `make_hybrid_had_raa_nb.py` | writes `hybrid_had_raa.ipynb` (committed without outputs); `--execute` runs it into `../results/hybrid_had/` |
| `hybrid_had_raa.ipynb` | hard hadrons and charged jets (STAR's definition) for iCol-R (random-pairing negatives), CL+CPS, Hybrid original-like as is (net and positive only) and Hybrid with both fixes over pp_ref; Hybrid also over its own vacuum p+p (R4d); Hybrid's hard negative tail and the stitching rule (`--neg-ptmax 4`, all windows) |
| `eta_flow.py` | where the jet hadronization puts the jet's hadrons in η: dN/dη and dE/dη per model, and the charged hadrons around the leading parton jet in Δη, Au+Au (run 1′ part c) and p+p (R4 seeds), p<sub>T</sub>Hat 5–9 GeV → `../results/hybrid_had/eta_<system>_<model>.npz`, figures |
| `make_hybrid_had_eta_nb.py` | writes `hybrid_had_eta.ipynb` (committed without outputs); `--execute` runs `eta_flow.py` and the notebook into `../results/hybrid_had/` |
| `hybrid_hard_tail.py` | Hybrid's hard tail at mid-rapidity: charged hadrons above z = p<sub>T</sub>/p<sub>T</sub>Hat 0.8, 1, 1.5 per window, sign and class, per 1000 samples (`python hybrid_hard_tail.py <dir> ...`) |
| `hybrid_bookkeeping.py` | Hybrid's two passes in the cone of parton jets, partons in and hadrons out, from jobs run with `<debug_bookkeeping>1` (the negative pass's input partons: holes, thermal holes split by their use in the positive pass, extras), plus the masses of the junction baryons (`python hybrid_bookkeeping.py <dir> ...`) |
| `hybrid_had_eta.ipynb` | the close-pair shift in η, Au+Au against p+p: iCol-R / pp_ref, CL+CPS, CL, Hybrid |
