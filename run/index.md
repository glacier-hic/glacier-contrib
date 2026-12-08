# Running the productions

A *production* is a set of ready-made scripts that run one physics setup of X-SCAPE many times and write the results as HDF5 files for analysis and for training the ML hydro surrogates. This section shows how to run them, from the fastest to the most complete:

- [rapid: 2+1D hydro](https://jhputschke.github.io/js-contrib/run/rapid-2d/index.md): Au+Au jets in one stage on a boost-invariant medium (TRENTo + free streaming + 2+1D MUSIC) with JETSCAPE's tunes, soft and hard: the SIMS tune of the medium ([arXiv:2011.01430](https://arxiv.org/abs/2011.01430); its parameters still provisional here) and AA22 for MATTER + LBT ([arXiv:2204.01163](https://arxiv.org/abs/2204.01163)). A seventh of the memory per job: 2.3–4.5 times the jet events per hour of 3D at the same number of jobs, about 7 times on a machine filled with jobs, as in a campaign (1,000,800 Au+Au events in 4 h 10 min on two RTX 3090s);
- [wake approx. in 2+1D](https://jhputschke.github.io/js-contrib/run/wake-2d/index.md): the jet's medium response on the same 2+1D medium and tunes from η-moment legs, a quick exploration tool, not for physics results;
- [Au+Au jets in one stage](https://jhputschke.github.io/js-contrib/run/auau-one-stage/index.md): the 3D medium reused for many jets, recoils and holes, no liquefier: JETSCAPE's picture of jet and hadron suppression;
- [Au+Au jets in two stages](https://jhputschke.github.io/js-contrib/run/auau-jet/index.md): the real wake, a background/jet pair of 3D hydro evolutions with the causal liquefier, hadronized on GPU-free nodes afterwards;
- [hydro only](#hydro-only-prod_auau_0_10): the 3D medium without a jet, for training the ML hydro;
- [ISR: O+O as example](https://jhputschke.github.io/js-contrib/run/oo-isr/index.md): initial-state radiation, here in O+O, also for Au+Au with the same chain;
- [Z+jet and other systems](https://jhputschke.github.io/js-contrib/run/zjet-other/index.md): Pb+Pb with a Z trigger, or your own collision system;
- [multiple hard scatterings and minimum bias](https://jhputschke.github.io/js-contrib/run/extra-hard/index.md): the event's other hard scatterings, minimum bias, O+O and Ne+Ne;
- and how to scale up to [clusters with many GPUs](https://jhputschke.github.io/js-contrib/run/clusters/index.md) and share the outputs on [the OSDF](https://jhputschke.github.io/js-contrib/run/osdf/index.md).

You need one of the two ready-made setups, the [production container](https://jhputschke.github.io/js-contrib/install/container/index.md) (Linux with an NVIDIA GPU, or an HPC cluster) or the [xscape wheel](https://jhputschke.github.io/js-contrib/install/mac/index.md) (Apple Silicon Mac), or a [source build](https://jhputschke.github.io/js-contrib/install/source/index.md).

Decay levels: what the productions store (defaults, releases after v1.7)

**Default in every production driver: `--decay-level base`.** The jets' Pythia keeps π⁰, η, Σ⁰ and K⁰ undecayed (four `mayDecay = off` lines), the level at which iSS with the SMASH hadron list (EOS 91) already stores the bulk. Both legs of an event are then at one level, and the files record it (`decay_level = "base"`). Analyses need to do nothing: the readers decay such files to the experiments' usual particle level (`standard`, cτ > 10 mm stable) when reading, with the mother of every decay product kept ([Analyse](https://jhputschke.github.io/js-contrib/analysis/index.md), box at the top; [Rivet / HepMC](https://jhputschke.github.io/js-contrib/rivet/index.md)).

**Where the level is set: where the hadrons are made.** Every script that makes hadrons takes `--decay-level base|legacy`, default `base`, and records it in the files:

| when                                               | script                                                                                                                                                               | makes the hadrons from                                                                                                             |
| -------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| **in the production job**                          | `run_prod_jet.py --hadrons-only`, `run_prod_jet_single.py`, `run_prod_vacuum.py`, `run_prod_wake_2d.py`, `run_prod_oo_isr.py` (jets; the bulk with `--bulk-hadrons`) | the event itself, in the GPU job: the level is fixed with the job                                                                  |
| **afterwards, from the stored surfaces** (stage 2) | `run_hadronize.py OUT --decay-level ...` (passed on to `hadronize.py`)                                                                                               | the surfaces and partons of a two-stage job, which have no decay level: hadronize them again at another level at any time, on CPUs |
| **afterwards, from the stored partons**            | `rehadronize_colorless.py`, `rehadronize_icolored.py`; `rehadronize_jets.py` (`--check` replays at the file's own level, `--decays off` writes the primary hadrons)  | the jet partons a hadron file stores (`partons/`, or O+O's `hadronization_input/`): also for jets made in the job                  |

**Why base: flexibility, and no reruns on GPU nodes.** A decay cannot be undone, but it can always be done later. Files at the base level keep the decay choice open: the same files give `standard`, π⁰ stable, ALICE primaries or any list of stable pids, with the full decay history, chosen per analysis when reading. A new observable (π⁰, decay photons, a different experiment's particle definition) then needs no new production: the GPU stage, by far the expensive one, is never repeated for a decay setting, and neither is the CPU hadronization.

**`--decay-level legacy`** decays the jets in Pythia as before (everything with cτ < 10 mm: π⁰, η, Σ⁰, resonances; K⁰ → K⁰S/K⁰L) and records no level; the bulk is the same either way. Its files are those of v1.7, dataset for dataset, for the same seeds and file identifier (checked for stage 2, p+p, O+O and the one-stage jobs, whose event record only gains the medium's `glauber_b`, `glauber_ncoll`, `glauber_npart`). The jet hadrons are then already at the particle level, and nothing is decayed when reading. Use it

- when you only want the jet hadrons, or only the bulk, and want to avoid the decays when reading (about 0.1 ms per jet event, 8 ms per Au+Au bulk sample);
- with `--charged` (base needs every hadron stored), with the UrQMD hadron list (EOS 9, whose iSS decays η and Σ⁰), or to continue an older campaign.

The downsides of `legacy`, which cannot be undone later except by hadronizing again from the stored surfaces or partons ("afterwards" in the table above):

- **no decay history:** the jet π⁰ are not in the files (Pythia decayed them), so analyses that take the π⁰ from the record, as Rivet's π⁰ routines do, find none in the jets, and every jet photon looks prompt to a direct-photon analysis;
- **two decay levels** when jets and bulk are combined (the bulk keeps its π⁰, η, Σ⁰, K⁰) unless the bulk is decayed when read (`--decay-to standard`).

**Disk, and storing with `--eta-max`.** Base-level jet files are smaller, and the bulk files do not change (iSS stores the base level already). Same seeds, p+p jets:

|                             | legacy  | base            |
| --------------------------- | ------- | --------------- |
| hadrons stored per event    | 45.4    | 33.2 (−27 %)    |
| hadron datasets             | 2.20 MB | 1.63 MB (−26 %) |
| whole file, no η cut        | 4.67 MB | 4.55 MB (−3 %)  |
| whole file, `--eta-max 1.5` | 1.20 MB | 1.04 MB (−13 %) |

Read at `standard`, the base files give the legacy particles within statistics (all final particles +0.15 ± 0.27 %, every species within 1σ). With `--eta-max`, hadrons stored just outside the cut lose their decay products inside it. A margin of 0.5 beyond the analysis' acceptance is enough for charged particles (0.15 % lost) and photons above 0.5 GeV (none lost); photons below 0.5 GeV need about 1.5 (stored at |η| < 1.5, 3.9 % of the photons at |η| < 1 are lost, all below 0.5 GeV). The drivers print this note.

Energy-loss start time: `<Eloss><tStart>` decides after v1.6

From the release after v1.6 on, the `<Eloss><tStart>` of the user XML is the start of the medium interaction of MATTER, LBT and AdS/CFT, also with a hydro (as in JETSCAPE). Up to v1.6 X-SCAPE replaced it by MUSIC's τ0, 0.40 fm/c in the 3D chain (the strings are deposited at 0.424 fm/c). The A+A XMLs now set AA22's (the hard tune's) 0.6 fm/c, so samples made with v1.6 and earlier and with later versions are not combinable; JETSCAPE's paper finds RAA insensitive to the start between 0.3 and 0.9 fm/c (2204.01163, Fig. 9). `<Eloss><tStartFromHydro> 1` restores the old rule. MUSIC prints the start per event (`Energy loss start time = ... fm/c`), MATTER and LBT once at the start of the run, and the production files record it (`eloss_tstart`).

## The productions

All productions live in [`contribs/PyJetscape/example/`](https://github.com/jhputschke/js-contrib/tree/main/contribs/PyJetscape/example), each in a folder with a driver script, a user XML in `example/config/`, and a `run_jobs.sh` for campaigns. In the container they are under `/opt/X-SCAPE/external_packages/js-contrib/contribs/PyJetscape/example` (Docker starts in its `prod_AuAu_0_10_jet`; the productions run from there with their output under `/work`), and `xscape-examples /work/examples` copies them into your mounted directory. On a Mac, `xscape-examples ~/xscape/examples` does the same. The analyses of the outputs are in [js-analysis](https://github.com/jhputschke/js-analysis) ([Analyse](https://jhputschke.github.io/js-contrib/analysis/index.md)).

| production                                                                                                            | physics                                                                                                                                                                                                                                                  | writes                                                                                                                                           | page                                                                                                                        |
| --------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------- |
| `prod_AuAu_0_10`                                                                                                      | 0–10 % Au+Au at 200 GeV: 3D MC-Glauber strings, MUSIC on the GPU, no jet                                                                                                                                                                                 | hydro evolutions on a chosen output grid, in the FNO4d training format (`run_prod.py`)                                                           | [below](#hydro-only-prod_auau_0_10)                                                                                         |
| `prod_AuAu_0_10_jet`                                                                                                  | the same medium with a jet: PythiaGun, Matter + LBT, the causal liquefier feeding the energy lost back into a second MUSIC run                                                                                                                           | a background/jet **pair** of hydro evolutions per event, the freeze-out surfaces and final partons, and (in stage 2) the hadron files            | [Au+Au jets](https://jhputschke.github.io/js-contrib/run/auau-jet/index.md)                                                 |
| `prod_AuAu_0_10_jet`, one hydro leg (`run_prod_jet_single.py`)                                                        | Au+Au with a jet in one MUSIC run that stays as it is (no liquefier), reused for `--reuse N` jets; Matter + LBT with recoils and holes, Colorless in the job: JETSCAPE's recoil-and-hole picture of jet and hadron suppression                           | the jet hadrons with the holes for their subtraction and, by default, the medium's bulk hadrons (`--no-bulk-hadrons`: jets only); no hydro files | [Au+Au jets in one stage](https://jhputschke.github.io/js-contrib/run/auau-one-stage/index.md)                              |
| `prod_AuAu_0_10_jet`, one hydro leg on a 2+1D medium (`run_prod_jet_single.py --fs-gpu` with `AuAu_SIMS_2d_AA22.xml`) | the same jets on TRENTo + free streaming + 2+1D MUSIC: a seventh of the memory, 2.3–4.5 times the events per hour of the 3D chain at the same number of jobs, about 7 times on a machine filled with jobs (after v1.6)                                   | as the one-stage production                                                                                                                      | [Rapid: 2+1D hydro](https://jhputschke.github.io/js-contrib/run/rapid-2d/index.md)                                          |
| `prod_AuAu_0_10_jet`, the 2+1D medium with an approximate wake (`run_prod_wake_2d.py --fs-gpu`)                       | the jet's medium response on the 2+1D medium from η-moment legs: η-integrated correlations to 5–10 % of 3D, Δy shapes not reliable; an exploration tool, not for physics results; 3–4 times the events per hour of the 3+1D two-stage chain (after v1.7) | background + four moment-leg hadron files + jet hadrons                                                                                          | [Wake approx. in 2+1D](https://jhputschke.github.io/js-contrib/run/wake-2d/index.md)                                        |
| `prod_OO_isr`                                                                                                         | O+O at 200 GeV with initial-state radiation (PythiaIsrGun + iMATTER), one MUSIC run per event, Matter (+ LBT with `--eloss matter+lbt`, experimental with iColored), iColored or Hybrid jet hadronization                                                | the hydro evolution, the jet hadrons, the bulk hadrons (in the job or later)                                                                     | [O+O with ISR](https://jhputschke.github.io/js-contrib/run/oo-isr/index.md)                                                 |
| `prod_OO_isr` for Au+Au                                                                                               | the O+O chain with Au nuclei: ISR, one MUSIC run per event or, opt-in, one per N events (`--reuse N`), Matter (+ LBT experimental), iColored with the real beam remnants                                                                                 | as O+O                                                                                                                                           | [Au+Au with the same chain](https://jhputschke.github.io/js-contrib/run/oo-isr/#auau-with-the-same-chain)                   |
| Z+jet (`utils/zjet/`)                                                                                                 | Pb+Pb at 5.02 TeV, 0–30 %, with a Z → ee/μμ trigger, through the jet production's driver                                                                                                                                                                 | hadron files with the Z and its leptons recorded per event                                                                                       | [Z+jet and other systems](https://jhputschke.github.io/js-contrib/run/zjet-other/index.md)                                  |
| your own system                                                                                                       | e.g. Pb+Pb at the LHC: a copy of the jet XML with the collision changed                                                                                                                                                                                  | as `prod_AuAu_0_10_jet`                                                                                                                          | [Z+jet and other systems](https://jhputschke.github.io/js-contrib/run/zjet-other/#another-collision-system-pbpb-at-the-lhc) |
| extra hard scatterings, minimum bias, O+O and Ne+Ne at 5.36 TeV                                                       | any jet production plus the event's other hard scatterings (`--extra-hard`), or the bulk and its hard scatterings alone (`--hard none`); `OO_5360_jet.xml`, `NeNe_5360_jet.xml`                                                                          | as `prod_AuAu_0_10_jet`, plus `<stem>_hadrons_extra_frag.h5`                                                                                     | [Extra hard scatterings](https://jhputschke.github.io/js-contrib/run/extra-hard/index.md)                                   |

The Pythonic example [`pythonic/oo_workflow.py`](https://github.com/jhputschke/js-contrib/blob/main/contribs/PyJetscape/example/pythonic/oo_workflow.py) runs the O+O chain in about 140 lines of Python and is the quickest way to see the whole chain work: [Your first event](https://jhputschke.github.io/js-contrib/run/first-event/index.md).

## The general shape

Every production works the same way.

- **A driver and a user XML.** The driver (`run_prod_jet.py`, `run_prod_oo_isr.py`, `run_prod.py`) runs *one job*: one seed, N events, one set of output files. The physics is in the user XML; the driver takes it (or yours, with `--user-xml`), fills in the job (events, seed, the hard process and its pT̂ windows, what to store), checks it, and writes the XML it ran next to the output (`<stem>.xml`) and into the files. `--xml-set PATH=VALUE` changes an element of the user XML first, in every driver the same way: a path names one element (a tag that occurs more than once needs its index, `Hydro[2]/MUSIC/...`), not one with child elements, and a value the driver sets itself, or in a block it does not run, stops the job at start instead of being lost. What the drivers share (options, the medium, the hard process, the XML editing) is the package jetscape.prod, from v1.9.
- **`run_jobs.sh` for campaigns.** It runs many jobs, `-j P` at a time on one GPU, each in its own working directory, and is resumable: run the same command again and finished jobs are skipped.

```text
./run_jobs.sh [-j P] [--mps] [--stagger S] [--campaign NAME] [--dry-run] NJOBS EVENTS_PER_JOB FIRST_SEED [OUTDIR] [driver options]
```

From v1.9 the runner is the package's jetscape.jobs (also the command `xscape-run-jobs`, with the driver in `$PROD_SCRIPT`); the three `run_jobs.sh` set their production's driver and file names and run it. `--dry-run` prints every job's command and writes nothing.

- **Seeds.** `FIRST_SEED 0` gives every job a new seed drawn from OS entropy and checked against the seed registry `seeds_used.tsv` next to OUTDIR, so two campaigns never share a collision. `FIRST_SEED > 0` gives exactly those seeds, for reproducing a file or comparing settings on the same events. The seed that ran is stored in every file, and `--seed <it>` reproduces everything up to the hadronization bit for bit. The hadrons are seeded also from the job's file identifier, a new random one per job; `--file-uuid STORED.h5` gives a rerun the stored one, and then the hadron files repeat too ([Reproducing a job](https://jhputschke.github.io/js-contrib/run/auau-jet/#reproducing-a-job)).
- **Two stages, or the hadrons in the job.** The expensive part, hydro and jets, runs on a GPU. The two-stage way stores the freeze-out surfaces and final partons and hadronizes them later on CPUs (`run_hadronize.py`), as often as wanted: the most flexible way, for heavy oversampling (hundreds of iSS samples per surface, many fragmentations per event) and for changing the hadronization afterwards. The hadrons can also be made **in the GPU job**, with no stage 2 and no surface files: `run_prod_jet.py --hadrons-only`, the one-stage `run_prod_jet_single.py`, `run_prod_vacuum.py`, `run_prod_wake_2d.py` and O+O with `--bulk-hadrons`; the simpler way for little or no oversampling. Both ways write the same hadron files at the same decay level (`--decay-level`, default `base`: the box at the top), and with the same settings the same hadrons, bit for bit.

```mermaid
%%{init: {"themeVariables": {"fontSize": "18px"}, "flowchart": {"nodeSpacing": 18, "rankSpacing": 26, "subGraphTitleMargin": {"top": 6, "bottom": 22}}}}%%
flowchart TB
  subgraph S1 ["Stage 1 · GPU: one job per seed"]
    direction LR
    X["user XML<br/>+ driver options"] --> R["run_jobs.sh<br/>→ driver"]
    R --> P["stem.h5<br/>hydro (pair)"] --> F["FNO training,<br/>hydro analysis"]
    R --> Q["stem_particlize.h5<br/>surfaces + partons"]
    R -.->|"or"| HJ["stem_hadrons_*.h5<br/>made in the job:<br/>#45;#45;hadrons-only,<br/>one stage, vacuum, O+O"]
  end
  subgraph S2 ["Stage 2 · CPU: any time, as often as wanted"]
    direction LR
    Z["run_hadronize.py<br/>→ hadronize.py<br/>(#45;#45;oversample, #45;#45;n-frag)"] --> H["stem_hadrons_*.h5<br/>hadron files"]
    H --> A["analysis venv,<br/>ROOT export,<br/>HepMC3 / Rivet"]
  end
  S1 -->|"stem_particlize.h5"| S2
```

Every file can be published on the OSDF (`osdf:///fno4hic`, [Data on the OSDF](https://jhputschke.github.io/js-contrib/run/osdf/index.md)). The hadron files of both ways are at the decay level the job chose (`--decay-level`, the box at the top) and are read the same way.

**Why two stages, and when the hadrons in the job.** Hydro needs a GPU; sampling hadrons from a freeze-out surface (iSS) and fragmenting partons (Pythia) does not, and it is cheap per sample. Storing the surfaces, with their full viscous information, lets you choose the number of oversamples, the hadron selection and the precision after the expensive part is done, on any CPU nodes, without rerunning the hydro. The result is the same as hadronizing in the job, checked bit for bit. Hadrons made in the job save the surface files (large) and the second step, but more samples later mean rerunning the GPU job: right for campaigns with one or a few samples per event. The decay choice stays open either way: at the default base level the readers decay when reading, to whatever level an analysis asks for, so no decay setting ever needs a rerun on GPU nodes.

## Hydro only (`prod_AuAu_0_10`)

The simplest production writes 0–10 % Au+Au hydro evolutions (no jet) straight to FNO4d training HDF5 on an output grid chosen in a YAML file (default `example/config/grid_fno.yaml`). It is the training-data production for the FNO surrogates and uses the same `run_jobs.sh` as the others:

```bash
cd prod_AuAu_0_10                                # in your copy of the examples
python run_prod.py --events 10 --seed 1          # -> out/AuAu_0_10_seed0001.h5
python run_prod.py --events 1 --seed 1 --grid my_grid.yaml --dry-run   # check a grid
./run_jobs.sh --campaign mb_a 20 25 0            # 20 jobs x 25 events, unique seeds
```

Each job writes `<stem>.h5` (the evolutions), `.xml`, `.json` and, through `run_jobs.sh`, `.log`. Since 2026-12-02 the medium's string parameters are the RHIC bulk tune, as in the other Au+Au files ([The physics](https://jhputschke.github.io/js-contrib/about/physics/#7-hydrodynamics-music)). Hydro evolutions made before and after are not the same medium: do not mix them in one training set. Full options: the folder's [README](https://github.com/jhputschke/js-contrib/blob/main/contribs/PyJetscape/example/prod_AuAu_0_10/README.md). What the files hold: [What a production writes](https://jhputschke.github.io/js-contrib/analysis/files/index.md).

## What a job writes

| file                                            | written by                                     | content                                                                                                  |
| ----------------------------------------------- | ---------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| `<stem>.h5`                                     | stage 1                                        | the hydro evolution (Au+Au jet: the background and jet-leg pair) on the output grid                      |
| `<stem>_particlize.h5`                          | stage 1 (`--write-particlize`; O+O by default) | the freeze-out surfaces, the final partons and the shower initiators: the input to hadronization         |
| `<stem>_hadrons_{bulk_jet,bulk_bg,jet_frag}.h5` | stage 2, or the job itself                     | the hadrons: iSS on the jet-leg surface (bulk + wake), on the background, and the fragmented jet partons |
| `<stem>_hadrons_extra_frag.h5`                  | as above, only with `--extra-hard`             | the fragments of the event's other hard scatterings                                                      |
| `<stem>.xml`, `.json`, `.log`                   | stage 1                                        | the job XML as run, a summary (seed, events, cross sections, checks), the log                            |

The stem is `AuAu_0_10_jet_seedNNNN` for an explicit seed and `AuAu_0_10_jet_<campaign>_NNNN` (job number) in a `FIRST_SEED 0` campaign; O+O files start with `OO_isr_`. The formats are described in [What a production writes](https://jhputschke.github.io/js-contrib/analysis/files/index.md).

## Next steps

- [Your first event](https://jhputschke.github.io/js-contrib/run/first-event/index.md): one O+O event through the whole chain, then two Au+Au jet events.
- [Au+Au jets (two stages)](https://jhputschke.github.io/js-contrib/run/auau-jet/index.md): the main production, from the first job to a campaign.
- [Extra hard scatterings, O+O and Ne+Ne](https://jhputschke.github.io/js-contrib/run/extra-hard/index.md): the event's other hard scatterings, minimum bias, the light ions at the LHC.
- [Clusters, GPUs and monitoring](https://jhputschke.github.io/js-contrib/run/clusters/index.md): SLURM, several GPUs, `jobmon.py`.
- [Data on the OSDF](https://jhputschke.github.io/js-contrib/run/osdf/index.md): download existing productions or share yours.
- Running and writing from a Python script of your own: [Python API → Run events](https://jhputschke.github.io/js-contrib/python/api/run/index.md) and [Write the files](https://jhputschke.github.io/js-contrib/python/api/write/index.md).
