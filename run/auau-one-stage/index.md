# Au+Au jets in one stage (one hydro leg)

Validation status

With JETSCAPE's published AA22 settings, this chain on our 3D medium (3dMCGlauber + 3D MUSIC) gives RAA of jets and hadrons in central Au+Au at 200 GeV close to JETSCAPE's published result and compatible with the STAR and PHENIX data ([the validation](https://jhputschke.github.io/js-contrib/analysis/auau-rhic/index.md)). The validation at the LHC (Pb+Pb) still has to be done. Model results, not vetted.

**Requires js-contrib 1.6 or later** (release `v1.6`, its `cu*-v1.6` containers and the xscape 1.6 Mac wheel, or `main`) and X-SCAPE `contrib` with the hadronization fixes. Version 1.5 and its container image and Mac wheel do not have the one-stage driver options or the configuration file. The validation (`analysis/AuAu-RHIC` of [js-analysis](https://github.com/jhputschke/js-analysis)) needs js-contrib 1.9 or later.

`prod_AuAu_0_10_jet/run_prod_jet_single.py` runs central Au+Au collisions at 200 GeV with a jet in **one** MUSIC run per medium: the medium is made once, the jet's energy loss runs in it with recoils and holes, and the medium does not respond to the jet (no liquefier, no second hydro leg). Because the medium does not depend on the jet, one MUSIC event serves many jets (`--reuse N`), which makes a job several times cheaper than the [two-stage production](https://jhputschke.github.io/js-contrib/run/auau-jet/index.md). This is JETSCAPE's recoil-and-hole picture of jet and hadron suppression ([arXiv:2204.01163](https://arxiv.org/abs/2204.01163)). Use it for inclusive jet and hadron RAA and for jet observables with the medium's bulk as background; for the medium's hydrodynamic response to the jet (the wake) use the two-stage production.

With the settings of this page the chain is compared with STAR, PHENIX and JETSCAPE's published calculation in [Au+Au RAA at RHIC: the one-stage validation](https://jhputschke.github.io/js-contrib/analysis/auau-rhic/index.md) (model results, not vetted).

## The chain

```text
IS (3dMCGlauber: nucleons, strings) -> Hard (PythiaGun at a binary collision)
   -> MUSIC (once per --reuse jets)                       the medium
   -> Matter + LBT in MUSIC's medium (recoils, holes)     -> final partons
   -> Colorless, in the job (--n-frag times)              -> <stem>_hadrons_jet_frag.h5
MUSIC's freeze-out surface -> iSS, in the job (default)   -> <stem>_hadrons_bulk_bg.h5
```

The driver builds the job XML from the user XML: it keeps the first `<Hydro><MUSIC>` block and drops any second hydro leg, `<Liquefier>`, `<JetHadronization>` and `<SoftParticlization>` (the hadronization is done by the driver), sets `<AddLiquefier>` false and Matter's and LBT's `in_vac` 0, keeps MUSIC's evolution in memory for the energy loss, and builds the freeze-out surface only for the bulk hadrons. One hard scattering per event (`<extraHard>` is removed).

## The settings: `config/AuAu_JS_tune_AA22_3d.xml`

[`config/AuAu_JS_tune_AA22_3d.xml`](https://github.com/jhputschke/js-contrib/blob/main/contribs/PyJetscape/example/config/AuAu_JS_tune_AA22_3d.xml) holds every physics setting, so `--user-xml` with it is enough (the driver options below only choose windows, cuts, output and hadronization). It is the user XML of the Au+Au validation's run 1.

| stage             | setting                                                                                                                                               | value                                                                                                                                                                                                                                                                                                              |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| initial state     | 3dMCGlauber, Au+Au, √sNN                                                                                                                              | 200 GeV, strings from all collisions (`generateOnlyPositions` 0), no hard-momentum subtraction (`Subtract_hard_momentum` 0)                                                                                                                                                                                        |
|                   | impact parameter                                                                                                                                      | 0 ≤ b < 4.7 fm, P(b) ∝ b: the geometric 0–10 % (`cenMin`/`cenMax` are ignored inside X-SCAPE)                                                                                                                                                                                                                      |
|                   | RHIC bulk tune (strings)                                                                                                                              | `BG` 5.0, `shadowing_factor` 0.45, rapidity loss (method 4) nodes `ylossParam4At2/4/6/10` 1.6 / 2.15 / 2.15 / 2.15 with `ylossParam4var` 0.45, `remnant_energy_loss_fraction` 0.536 (var 0.4), `tau_form_mean` 0.424 fm/c, valence quarks on, `d_min` 0.9 fm                                                       |
|                   | grid                                                                                                                                                  | x, y ±13 fm in 0.3 fm, ηs ±6 in 0.2                                                                                                                                                                                                                                                                                |
| pre-equilibrium   |                                                                                                                                                       | none (`NullPreDynamics`): the strings deposit into MUSIC directly                                                                                                                                                                                                                                                  |
| hydro             | MUSIC (GPU)                                                                                                                                           | 3+1D, string sources (`InitialProfile` 131, σx 0.207 fm, ση 0.458), τ0 0.424 fm/c, EOS 91 (hotQCD + the SMASH hadron list), Δτ 0.02 fm/c, 0.05 fm/c from 3 fm/c                                                                                                                                                    |
|                   | viscosities                                                                                                                                           | η/s(T): 0.108 at the kink, Tkink 0.206 GeV, slopes ∓1.999 GeV⁻¹; ζ/s(T): peak 0.092 at 0.180 GeV, width 0.067 GeV, asymmetry −0.8; second-order terms on                                                                                                                                                           |
|                   | freeze-out                                                                                                                                            | Tfo = 0.15 GeV                                                                                                                                                                                                                                                                                                     |
| hard process      | PythiaGun                                                                                                                                             | Pythia 8, `HardQCD:all`, Pythia's ISR and MPI on, FSR off (`FSR_on` 0: MATTER does the final-state shower), `softMomentumCutoff` 2 GeV (Pythia's final partons below 2 GeV are dropped, as in 2204.01163), at a binary collision of the initial state; p̂T from the command line                                    |
| energy loss       | JETSCAPE's **AA22** (2204.01163, Table II, Type 3)                                                                                                    | MATTER above Q0 = Qsw = 2 GeV: `QhatParametrizationType` 5 (q̂HTL with running coupling times f(Q²)), `qhatA` 10, `qhatB` 100, αsfix 0.3, `vir_factor` 0.25 (initial virtuality ≤ pT²/4), recoils on; LBT below 2 GeV, αs 0.3 (running, `run_alphas` 1); `<mutex>` arbitrates the handover                          |
|                   | start                                                                                                                                                 | `<Eloss><tStart>` = 0.6 fm/c, AA22's (MATTER at each point's own proper time, `tStart_at_point` 1; LBT at tStart cosh ηs); up to v1.6 MUSIC's τ0 = 0.40 fm/c replaced it (`<tStartFromHydro>` 1 restores that)                                                                                                     |
|                   | stop                                                                                                                                                  | no medium interaction below T = 160 MeV (`hydro_Tc` 0.16); time steps of 0.1 fm/c up to 20 fm/c                                                                                                                                                                                                                    |
| jet hadronization | Colorless (`--hadronize-xml`, default `config/hadronize.xml`; js-analysis's `analysis/AuAu-RHIC/refs/hadronize_pp19_icdecays.xml` has the same block) | Lund strings in Pythia 8 without colour flow, recoils included (`take_recoil` 1), `eCMforHadronization` = the PythiaGun's eCM, the close-pair shift at its default 1; decays by Pythia with `tau0Max` 10 mm: π⁰, η, Σ⁰ and resonances decay, K⁰S, K⁰L, Λ, Σ±, Ξ, Ω do not; the holes hadronized separately (below) |
| bulk hadrons      | iSS (`--iss-xml`, default `config/hadronize.xml`)                                                                                                     | on MUSIC's freeze-out surface, δf shear and bulk (Grad 22-moment), the SMASH list decayed by iSS (`decay_smash_list` 1) with π⁰, η, Σ⁰, K⁰ stable                                                                                                                                                                  |

Since 2026-12-02 the two-stage XMLs carry the same energy-loss values ([The physics](https://jhputschke.github.io/js-contrib/about/physics/#4-jet-energy-loss-matter-and-lbt)).

## Commands

From js-contrib's `prod_AuAu_0_10_jet`, with your clone of [js-analysis](https://jhputschke.github.io/js-contrib/install/#two-folders-of-yours-the-examples-and-the-analyses) as `JSA` (its `analysis/AuAu-RHIC` holds the validation's options and hadronization XML). The first two lines are for the Mac wheel; in the container use `/work/examples/prod_AuAu_0_10_jet` and `/work/js-analysis`, in a source build the tree's `contribs/PyJetscape/example/prod_AuAu_0_10_jet` and your clone:

```bash
cd ~/xscape/examples/prod_AuAu_0_10_jet      # your copy of the examples (xscape-examples)
JSA=~/xscape/js-analysis                     # your js-analysis clone

# jets and bulk (the default): 200 jet events, 10 MUSIC events, the validation's windows and cuts
python run_prod_jet_single.py --events 200 --seed 1 --reuse 20 --user-xml ../config/AuAu_JS_tune_AA22_3d.xml \
    --pthat-bins 5-7,7-9,9-11,11-14,14-18,18-23,23-30,30-40,40-55,55-80 \
    --parton-ymax 1 --parton-y-mode any --eta-max 1.5 --outdir OUT

# exactly as the validation's run 1: its driver options, its hadronization XML, no bulk file
python run_prod_jet_single.py --events 200 --seed 942001 --reuse 20 \
    --pthat-bins 5-7,7-9,9-11,11-14,14-18,18-23,23-30,30-40,40-55,55-80 \
    $(cat $JSA/analysis/AuAu-RHIC/auau_run1_args.txt) \
    --hadronize-xml $JSA/analysis/AuAu-RHIC/refs/hadronize_pp19_icdecays.xml --no-bulk-hadrons --outdir OUT

# the p+p reference: JETSCAPE's PP19 (Matter in vacuum to Q0 = 1 GeV), CPU only
python run_prod_vacuum.py --events 20000 --seed 995000 --user-xml ../config/pp19_200.xml \
    --pthat-bins 5-7,7-9,9-11,11-14,14-18,18-23,23-30,30-40,40-55,55-80 \
    --hadronize-xml $JSA/analysis/AuAu-RHIC/refs/hadronize_pp19_icdecays.xml --eta-max 1.5 --outdir OUT_pp

python run_prod_jet_single.py --events 1 --seed 1 --dry-run     # check the XML, print the plan
```

**The whole validation** (run 1's three parts, PP19, the Pythia references) is one launcher in js-analysis, which finds these drivers by itself; its `quick` part is one small job of each, a test of the chain in a few minutes:

```bash
cd ~/xscape/js-analysis/analysis/AuAu-RHIC   # your js-analysis clone
./run_validation.sh --out ~/xscape/val quick
python auau_raa.py --auau-glob "$HOME/xscape/val/quick/run1_a/*_hadrons_jet_frag.h5" \
    --pp-glob "$HOME/xscape/val/quick/pp19/*_hadrons_jet_frag.h5" --tag quick   # -> results/auau_raa_quick.json
```

The full runs, the OSDF copy of the stored samples and the figures: [Au+Au RAA at RHIC](https://jhputschke.github.io/js-contrib/analysis/auau-rhic/index.md).

- **Campaigns** go through the campaign runner with this driver named: `PROD_SCRIPT=$PWD/run_prod_jet_single.py TAG_PREFIX=single_jet_seed ../prod_AuAu_0_10/run_jobs.sh ...` (or `xscape-run-jobs` with the same variables). This folder's own `run_jobs.sh` always runs `run_prod_jet.py`. js-analysis's `analysis/AuAu-RHIC/run_validation.sh` (in your clone) does that for run 1 and PP19 (`--n-frag N`, `--bulk`).
- **The p+p reference must be PP19.** Given the Au+Au XML instead, `run_prod_vacuum.py` takes that file's Matter and runs it in vacuum to Q0 = 2 GeV, which is not PP19.
- **The bulk alone** (no hard process, no energy loss, no jet file): js-analysis's `analysis/AuAu-RHIC/run_bulk.sh --out DIR quick` (two MUSIC events) or `run_bulk.sh --out DIR 300`; the driver's `--bulk-only`.

## Options

| option                                                                      | default                                    |                                                                                                                                                                                                                                                                          |
| --------------------------------------------------------------------------- | ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `--events N`                                                                | 10                                         | jet events in the job; a multiple of `--reuse` and of the number of p̂T windows                                                                                                                                                                                           |
| `--seed S`                                                                  |                                            | the framework seed (Pythia, the initial state, MUSIC, Matter, LBT); 0 draws one and records it; `--campaign`, `--index` for the file names                                                                                                                               |
| `--reuse N`                                                                 | 1                                          | jet events per MUSIC event (`setReuseHydro`): event *i* uses MUSIC event *i* // N                                                                                                                                                                                        |
| `--user-xml FILE`                                                           | `config/AuAu_MCGlauber_MUSIC_0_10_jet.xml` | the physics; use `config/AuAu_JS_tune_AA22_3d.xml`                                                                                                                                                                                                                       |
| `--xml-set PATH=VALUE`                                                      |                                            | change an element of the user XML first, e.g. `Eloss/Lbt/colour_tags=1` (repeatable, recorded); `Hydro/MUSIC/...` names the medium's block, the one the driver keeps; checked as in every driver ([Run](https://jhputschke.github.io/js-contrib/run/#the-general-shape)) |
| `--pthat-bins A-B,C-D,…`                                                    |                                            | K p̂T windows, one Pythia each: event *i* in window *i* mod K (N a multiple of K); or one window with `--pthat-min`, `--pthat-max`                                                                                                                                        |
| `--parton-ymax Y`, `--parton-y-mode`                                        | off, `leading`                             | regenerate the event until the hardest partons pass                                                                                                                                                                                                                      |
| `--trigger Z`, `--trigger-ymax`, `--lepton-ptmin`, `--lepton-etamax`        |                                            | a Z + parton process with lepton cuts, as for the Z+jet production                                                                                                                                                                                                       |
| `--hadronize-xml FILE`                                                      | `config/hadronize.xml`                     | the Colorless settings                                                                                                                                                                                                                                                   |
| `--n-frag F`                                                                | 1                                          | Colorless fragmentations of each event's partons (samples of the jet unit; sample 0 is the F = 1 fragmentation). Use several for hadron spectra: a bin that a few high-weight events carry scatters far more than its error with one                                     |
| `--decay-level base\|legacy`                                                | `base`                                     | the jets' decay level (after v1.7): π⁰, η, Σ⁰, K⁰ undecayed as in the bulk, decayed when read; `legacy` lets Pythia decay them as up to v1.7 ([Run](https://jhputschke.github.io/js-contrib/run/index.md), the box at the top)                                           |
| `--hadronize-seed S`                                                        | 1                                          | the base seed of the fragmentation; every event's seeds derive from it and the file identifier                                                                                                                                                                           |
| `--file-uuid UUID\|FILE`                                                    | a new identifier per job                   | take a stored file's identifier, so the fragmentation repeats (below); refuses to overwrite                                                                                                                                                                              |
| `--eta-max X`, `--charged`, `--no-x`, `--hadron-keep-bits-p/-x B`           | all                                        | what the jet file keeps:                                                                                                                                                                                                                                                 |
| `--no-bulk-hadrons`                                                         | bulk on                                    | no bulk file, no surface, no iSS                                                                                                                                                                                                                                         |
| `--bulk-oversample B`                                                       | 1                                          | independent bulk samples per jet event (sample 0 is the B = 1 sample; further ones from more iSS passes over the same surface, each with its own seed)                                                                                                                   |
| `--bulk-eta-max X`                                                          | the jet file's `--eta-max`                 | the bulk file's acceptance (0: full); equal acceptances keep jet + bulk observables right                                                                                                                                                                                |
| `--bulk-charged`, `--bulk-no-x`, `--bulk-keep-bits-p/-x B`                  |                                            | what the bulk file keeps                                                                                                                                                                                                                                                 |
| `--bulk-only`                                                               |                                            | the medium's bulk only, B samples per MUSIC event                                                                                                                                                                                                                        |
| `--iss-xml FILE`                                                            | `config/hadronize.xml`                     | the iSS settings                                                                                                                                                                                                                                                         |
| `--outdir`, `--out`, `--workdir`, `--keep-workdir`, `--build`, `--main-xml` |                                            | where the files go and which X-SCAPE build runs                                                                                                                                                                                                                          |
| `--dry-run`                                                                 |                                            | write the job XML and print the plan, run nothing                                                                                                                                                                                                                        |

`python run_prod_jet_single.py --help` prints them all.

## What a job writes

| file                         | what                                                                                                                                                                                                                                                                                                                                                                                                                                                                              | unit      |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- |
| `<stem>_hadrons_jet_frag.h5` | the jet's hadrons (`--n-frag` samples per event), the holes' hadrons with pstat −1, `partons/` (the final partons with the holes, for the hole subtraction and for hadronizing again), `initiators/`, and the event record `units/` (p̂T, window, the hardest partons' rapidities, the MUSIC event, and the medium's 3dMCGlauber b, Ncoll, Npart as `glauber_b`, `glauber_ncoll`, `glauber_npart`; −1 for TRENTo media); the windows' cross sections and acceptances as attributes | jet event |
| `<stem>_hadrons_bulk_bg.h5`  | the medium's bulk hadrons (iSS), `--bulk-oversample` samples per jet event; `units/bg_unit` in the jet file pairs the two files in `HadronFileReader`                                                                                                                                                                                                                                                                                                                             | jet event |
| `<stem>.json`, `<stem>.xml`  | the job's summary (events, reuse, holes per event, wall time, file identifier) and the job XML that ran                                                                                                                                                                                                                                                                                                                                                                           | job       |

- **Pairing** of F fragmentations with B bulk samples: combined sample k (k = 0 … max(F, B) − 1) uses fragmentation k mod F and bulk sample k mod B, as the reader pairs them.
- **The bulk is the unmodified background event**: jet events that share a MUSIC event get independent samples of the same medium. A subtraction with it is an additional, experiment-style option; the model's own background subtraction is the hole subtraction.
- **Decays differ between the files**: iSS keeps π⁰, η, Σ⁰ and K⁰ stable, Colorless decays π⁰, η and Σ⁰ and writes K⁰S/K⁰L: match them before combining jet and bulk hadrons.

## Hydro reuse and errors

`--reuse N` runs MUSIC once per N jet events: event *i* uses MUSIC event *i* // N and, with K windows, window *i* mod K, so every MUSIC event carries N / K jets per window (20 events with 10 windows: two per window). The jets of one MUSIC event share its medium, so they are not independent: an analysis treats them as one error group (the validation's `auau_raa.py` does). The medium does not depend on the jet, so reuse is valid here; it is not with initial-state radiation, where the strings depend on the hard scattering.

## The holes: subtracted at hadron level

MATTER's and LBT's scatterings kick partons out of the medium (the recoils, hadronized with the jet) and leave holes, negative-energy partons that carry the momentum missing from the medium. Colorless hadronizes the holes separately, in a negative pass, into hadrons with pstat −1 (stored with E > 0). As in JETSCAPE's paper (2204.01163, eq. 28) an analysis subtracts them: spectra are positive minus negative hadrons, jets are clustered from the positive hadrons and the negative hadrons within ΔR < R of the axis are subtracted. In the validation the subtraction lowers the charged-jet RAA by 2–13 % (model results, not vetted).

## Costs (GB10, measured)

|                                                        |                                                                                                                                          |
| ------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------- |
| one job of 200 jet events (10 MUSIC events), jets only | about 100 s alone; about 7.6 GB resident memory (measured on a 20-event job)                                                             |
| the bulk hadrons                                       | about +2.7 s per MUSIC event (surface and iSS), about +28 % for the job                                                                  |
| a campaign                                             | about 23,000 jet events per hour with `--reuse 20`, 6 jobs on one GPU with CUDA MPS (the validation's run 1, 78,042 events: about 3.2 h) |
| files, per jet event                                   | jet file about 25 kB (                                                                                                                   |
| the bulk alone (`--bulk-only`)                         | about 11 s per MUSIC event with one sample                                                                                               |
| the p+p reference (CPU, one core)                      | about 405 s per 20,000 events with 10 windows from 5 GeV, about 154 s per 8,000 events at 5–9 GeV                                        |

## Reproducing a job

- **The same seed and settings** repeat everything before the hadronization (the medium, the partons, the event record) bit for bit, in the same build environment.
- **The hadrons** repeat only with the same file identifier: the fragmentation is seeded per event from the job's file identifier, a new random one per job. `--file-uuid STORED.h5` takes the stored file's, so a rerun repeats that file in every dataset; it refuses to overwrite an existing output and records the reuse. js-analysis's `analysis/AuAu-RHIC/check_stored.py NEW STORED --build BUILD` then compares the files dataset by dataset (for files made without it, it replays the stored hadronization on the new partons).
- **Another build environment** (another machine or container) does not reproduce a file: a PP19 job made in the production container on an x86 RTX box, rerun on the GB10 (aarch64) with the same seed, had the same p̂T in only 12,243 of 20,000 events.
- **macOS (Metal) makes another medium from the same seed.** Measured on 2 December 2026 with one run-1 job: two Linux machines (aarch64 and x86_64, CUDA) produce the same strings per hydro event, the Mac does not (for example 962 against 727 strings in the first hydro event). A Mac job is statistically equivalent to a Linux job but never reproduces it, and a Mac medium cannot be matched to a Linux one by its seed. The likely cause, not verified: 3dMCGlauber draws its random numbers through the C++ standard library's distributions, which differ between macOS and Linux.
- **LBT's colour tags** are off by default since X-SCAPE `hadronization_fixes` (Colorless does not read them); files made before have them, so their partons differ in those two columns unless `--xml-set Eloss/Lbt/colour_tags=1`.

## Next steps

- The comparison with data: [Au+Au RAA at RHIC](https://jhputschke.github.io/js-contrib/analysis/auau-rhic/index.md).
- Reading the files: [Hadrons](https://jhputschke.github.io/js-contrib/analysis/hadrons/index.md), [Jets with FastJet](https://jhputschke.github.io/js-contrib/analysis/jets/index.md).
- The medium's response to the jet: [Au+Au jets in two stages](https://jhputschke.github.io/js-contrib/run/auau-jet/index.md).
- The driver's README: [`prod_AuAu_0_10_jet/README.md`](https://github.com/jhputschke/js-contrib/blob/main/contribs/PyJetscape/example/prod_AuAu_0_10_jet/README.md#one-hydro-leg-run_prod_jet_singlepy).
