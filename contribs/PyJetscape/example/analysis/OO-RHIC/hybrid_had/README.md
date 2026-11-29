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

The notebooks show the positive hadrons first (the jet hadronization of the same partons; each model also
adds medium partons of its own: iColored the partners, Hybrid the thermal partons), then the negative
hadrons, then positive − negative.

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
| `hybrid_had_models_c.ipynb` | iCol-R, CL+CPS, CL, Hybrid original-like, Hybrid with remnants; checks (iCol-R three ways) |
| `hybrid_vs_icol_closures_c.ipynb` | Hybrid against iColored's four closures (reconnect as reference) |
