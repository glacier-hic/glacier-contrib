# liquefier-scan: how the jet's energy enters the medium, setting by setting

A systematic check of the jet-deposition (liquefier) settings, in the simplest setting where
their effect can be seen: **one parton per event**, of fixed energy and type, shot from the
centre of a 0–10 % Au+Au 200 GeV medium. Every setting is changed alone from a baseline, on the
same backgrounds and the same events, so that each difference is a paired one. Model results,
not vetted.

Why a gun and not PYTHIA: Z+jet or dijet events mix the wakes of many partons with a falling
p̂<sub>T</sub> spectrum, a vertex distribution, ISR and MPI. With one parton per event the wake is
one parton's response to the deposition settings, separately for quarks and gluons, two
energies, and the directions in and out of the participant plane.

## The runs

| | |
|---|---|
| medium | Au+Au 200 GeV 0–10 %: `config/AuAu_JS_tune_AA22_3d.xml`, the validated tune of run 1 (`../AuAu-RHIC`: 3dMCGlauber with the RHIC bulk tune, b < 4.7 fm; 3D MUSIC on a ±13 fm grid; JETSCAPE's Type 3 MATTER + LBT), run with two MUSIC legs (the background, and the jet leg with the droplets) by `prod_AuAu_0_10_jet/run_prod_jet.py --hard pgun` |
| energy loss start | `<Eloss><tStart>` 0.6 fm/c (from the main XML, `<tStartFromHydro>` 0), the default from now on. Run 1 started at MUSIC's τ<sub>0</sub> ≈ 0.4 fm/c (X-SCAPE's rule up to v1.6), so this scan's baseline differs from run 1 there |
| parton | at the origin (PGun's vertex is always the origin), p<sub>T</sub> 20 and 40 GeV (`PTS`); u quark (`--pgun-id 2`) and gluon (21); φ = 0 and π/2 |
| rapidity | y = 0 for every setting; also y = 1.5 for the baseline and the two other frames, where the frames differ |
| backgrounds | `NBG` = 4 seeds (81001–81004), the same for every setting, species and direction |
| statistics | `PER` = 10 events per p<sub>T</sub> per background: 40 events per point (setting, y, species, direction, p<sub>T</sub>) |
| outputs | pair file and particlize file (`--write-particlize both`); hadrons: the wake with correlated sampling and common seeds (`bulk_jet`, `bulk_bg`, `--oversample 100`), the parton's fragments 20 times (`jet_frag`, `--n-frag 20`) |

**The settings** (one change from the baseline each):

| setting | change | y | what stays identical with the baseline |
|---|---|---|---|
| `baseline` | `<frame>` bjorken, `tau_delay` 1.0 fm, `e_threshold` 2.0 GeV, `d_diff` 0.08 fm, `time_relax` 0.1 fm (the XML's values) | 0, 1.5 | |
| `frame_lab` | `--liquefier-frame lab` (the liquefier's paper; X-SCAPE before 2026-11) | 0, 1.5 | showers and droplets |
| `frame_fluid` | `--liquefier-frame fluid` (the background fluid's rest frame) | 0, 1.5 | showers and droplets |
| `tau_delay_0p5`, `tau_delay_2p0` | `<CausalLiquefier><tau_delay>` 0.5, 2.0 fm | 0 | showers and droplets |
| `d_diff_0p04` | `<CausalLiquefier><d_diff>` 0.04 fm: diffusion speed c = √(d_diff / time_relax) 0.63 instead of 0.89 | 0 | showers and droplets |
| `e_threshold_1p0`, `e_threshold_3p0` | `<Liquefier><e_threshold>` 1.0, 3.0 GeV: partons below it leave LBT for the fluid | 0 | events and backgrounds (the energy loss changes) |

The variant XMLs are made from `AuAu_JS_tune_AA22_3d.xml` by `../zjet/wake_scan/make_xml.py` (one value
changed in the text, everything else byte for byte) into `$OUT/xml/`.

**The holes go into the fluid.** In this two-leg chain the medium's holes (LBT's negative
partons) are liquefied as negative droplets and enter MUSIC_2 with the rest of the deposit, so
the wake (`bulk_jet` − `bulk_bg`) already contains them. The final partons carry no hole status
(−1), and `jet_frag` has no negative hadrons: there is no hadron-level hole subtraction here
(unlike `../AuAu-RHIC/auau_raa.py` for run 1, which has no liquefier).

**A job** is one background, one species, one direction and one rapidity: 20 events (2 p<sub>T</sub>
× 10), all on that job's background. Per setting and y: 4 backgrounds × 2 species × 2
directions = 16 jobs. A job has a single rapidity because the PGun shoots point `i mod K` and
the showers' random numbers follow the events in order: with the same points in every setting,
event *k* of a setting is event *k* of the baseline.

**Size:** 11 groups (8 settings at y = 0, 3 at y = 1.5) × 16 jobs = **176 jobs, 3,520 events**.

**In-plane / out-of-plane.** At 0–10 % the almond comes from fluctuations, so the participant
plane Ψ<sub>2</sub> is random from background to background and unrelated to the impact parameter (3dMCGlauber puts b along x). The
analysis computes Ψ<sub>2</sub> of each background from its initial energy density and classifies
each event by the angle between the parton and Ψ<sub>2</sub>. φ = 0 and π/2 are 90° apart, so in every
background exactly one of the two directions is within 45° of Ψ<sub>2</sub> (in plane), the other
not (out of plane): every background gives one of each.

## Running

```bash
cd contribs/PyJetscape/example/analysis/liquefier-scan
./run_scan.sh list                 # the 176 jobs and which are done (nothing runs)
OUT=/data/liquefier_scan ./run_scan.sh pilot      # baseline, one background, y = 0: 4 jobs, 80 events, then hadrons
OUT=/data/liquefier_scan ./run_scan.sh prod       # every setting (or: prod baseline frame_lab ...)
OUT=/data/liquefier_scan ./run_scan.sh hadronize  # the hadron files of finished jobs (CPU)
OUT=/data/liquefier_scan ./run_scan.sh check      # every finished job's XML and JSON (below)
```

- **`check`:** each finished job's own XML has `<Eloss><tStart>` 0.6 with `<tStartFromHydro>` 0,
  the ±13 fm grid, and its setting's frame and value; its JSON reports no event hitting the grid's
  edge (`events_hit_edge`). `tStart` comes from the main XML, so a change there would show here.
- **Hadronization XML:** `config/hadronize.xml` for the wake and the fragments. Its Colorless
  block is identical to run 1's `../AuAu-RHIC/refs/hadronize_pp19_icdecays.xml`, which has no
  SoftParticlization block and so cannot sample the wake.

- **GPUs:** jobs round-robin over `NGPU` GPUs, `JPG` (8) at a time on each, one CUDA MPS daemon
  per GPU, `OMP` = 3 threads per job, the first jobs on a GPU started `STAGGER` = 10 s apart,
  `MUSIC_CUDA_SYNC=block`, `OMP_WAIT_POLICY=passive`, the LBT table cache. This is the setup of
  `docs/BENCHMARK_2x3090.md` (8–10 jobs per GPU with MPS is the measured optimum on the 2 × RTX
  3090 box; 10 per GPU peaks at ~105 GB host memory).
- **Hadronization:** `HJOBS` (12) jobs at once with `HOMP` (2) threads each, on the CPU, after the
  production: `hadronize.py --tags bulk_jet,bulk_bg --correlated --common-seeds --oversample 100`,
  then `--tags jet_frag --n-frag 20`.
- **Shared hadronization seeds** (`SHARED_SEEDS=1`, the default): `hadronize.py --seed-uuid` with a
  UUID fixed by (y group, species, direction, seed), the same for every setting, instead of each
  job's random file UUID. Every setting then draws the same random numbers: with the cell-addressed
  correlated sampling it gives the same hadrons wherever its surface agrees with the baseline's,
  and the same fragments where its partons do (bit-identical `jet_frag` for the settings that act
  after the energy loss). Tested on the pilot's background (80 events per setting, 4 December
  2026): the error of the mean wake difference to the baseline (charged hadrons, |η| < 1) is 1.2–1.6
  times smaller for `tau_delay_0p5` and 2–3 times smaller for `frame_fluid` than with per-file seeds,
  i.e. worth 1.5–2.5 and 4–9 times the events. With per-file seeds the fluid frame's ΣpT difference
  came out −0.40 ± 0.14 GeV (2.8σ); with shared seeds −0.07 ± 0.06 GeV.
- **Resuming:** a job whose `.json` and particlize file exist is skipped; `hadronize.py
  --skip-complete` redoes only missing or incomplete hadron files. The same command resumes.
- **Layout:** `$OUT/<setting>/<y0|y1p5>/<q|g>_phi<0|90>/gun_seed<seed>.*`, with the job's log
  (`gun_seed<seed>.log`) and the hadronization's (`gun_seed<seed>_hadronize.log`).
- **Environment:** `OUT`, `SEED0`, `NBG`, `PTS`, `PER`, `JPG`, `NGPU`, `OMP`, `STAGGER`, `HJOBS`,
  `HOMP`, `OVERSAMPLE`, `NFRAG`, `SHARED_SEEDS`, `XSCAPE_BUILD`, `LBT_TABLE_CACHE`, `CONDA_ENV` (the script's header).

**Expected cost** on the 2 × RTX 3090 box (from `docs/BENCHMARK_2x3090.md`, not measured for this
scan): ~1,100–2,200 events/h, so the production takes 2–3 h; disk ~0.24 GB per event with pair
and particlize files, ~0.85 TB in all (plus the hadron files). The pilot measures both for these
jobs.

## Analysis (to come)

- the energy bookkeeping per event: lost by the parton, deposited, gained by the fluid;
- the wake in the hydro (pair file): its energy in |η<sub>s</sub>| < 1 at τ = 2, 4, 8 fm/c, its centroid and
  shape relative to the parton, per setting and against the baseline;
- the wake's hadrons without sampling noise (`../../liquefier_frame_test/smooth_cf.py`: a smooth
  Cooper–Frye integral over each event's jet surface minus its background's), and with sampling
  (correlated) as a check: yields and ⟨p<sub>T</sub>⟩ of π, K, p versus Δφ and Δη to the parton;
- the parton's fragments (`jet_frag`, 20 fragmentations per event);
- quark against gluon, 20 against 40 GeV, in plane against out of plane, each setting against the
  baseline (paired, event by event, errors from the backgrounds).

## Files

| file | |
|---|---|
| `run_scan.sh` | the variant XMLs, the production (GPUs, MPS) and the hadronization; `list`, `pilot`, `prod`, `hadronize`, `all` |

Related: `../../liquefier_frame_test/` (the three frames on tutorial 06's Au+Au event, LHC Z+jet,
and one quark at a time on an LHC background), `../zjet/wake_scan/` (the Z+jet wake versus
`tau_delay` and `e_threshold`).
