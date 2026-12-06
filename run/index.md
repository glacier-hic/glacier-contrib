# Running the productions

A *production* is a set of ready-made scripts that run one physics setup of X-SCAPE many times and write the results as HDF5 files for analysis and for training the ML hydro surrogates. This section shows how to run them: a first event, the two-stage Au+Au jet production, O+O with initial-state radiation, Z+jet and other collision systems, and how to scale up to clusters with many GPUs and share the outputs on the OSDF. You need one of the two ready-made setups, the [production container](https://jhputschke.github.io/js-contrib/install/container/index.md) (Linux with an NVIDIA GPU, or an HPC cluster) or the [xscape wheel](https://jhputschke.github.io/js-contrib/install/mac/index.md) (Apple Silicon Mac), or a [source build](https://jhputschke.github.io/js-contrib/install/source/index.md).

Energy-loss start time: `<Eloss><tStart>` decides after v1.6

From the release after v1.6 on, the `<Eloss><tStart>` of the user XML is the start of the medium interaction of MATTER, LBT and AdS/CFT, also with a hydro (as in JETSCAPE). Up to v1.6 X-SCAPE replaced it by MUSIC's τ0, 0.40 fm/c in the 3D chain (the strings are deposited at 0.424 fm/c). The A+A XMLs now set AA22's (the hard tune's) 0.6 fm/c, so samples made with v1.6 and earlier and with later versions are not combinable; JETSCAPE's paper finds RAA insensitive to the start between 0.3 and 0.9 fm/c (2204.01163, Fig. 9). `<Eloss><tStartFromHydro> 1` restores the old rule. MUSIC prints the start per event (`Energy loss start time = ... fm/c`), MATTER and LBT once at the start of the run, and the production files record it (`eloss_tstart`).

## The productions

All productions live in [`contribs/PyJetscape/example/`](https://github.com/jhputschke/js-contrib/tree/main/contribs/PyJetscape/example), each in a folder with a driver script, a user XML in `example/config/`, and a `run_jobs.sh` for campaigns. In the container they are under `/opt/X-SCAPE/external_packages/js-contrib/contribs/PyJetscape/example`; on a Mac `xscape-examples` copies them into a directory of yours.

| production                                                                                                            | physics                                                                                                                                                                                                                                                  | writes                                                                                                                                           | page                                                                                                                        |
| --------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------- |
| `prod_AuAu_0_10`                                                                                                      | 0–10 % Au+Au at 200 GeV: 3D MC-Glauber strings, MUSIC on the GPU, no jet                                                                                                                                                                                 | hydro evolutions on a chosen output grid, in the FNO4d training format (`run_prod.py`)                                                           | [below](#hydro-only-prod_auau_0_10)                                                                                         |
| `prod_AuAu_0_10_jet`                                                                                                  | the same medium with a jet: PythiaGun, Matter + LBT, the causal liquefier feeding the energy lost back into a second MUSIC run                                                                                                                           | a background/jet **pair** of hydro evolutions per event, the freeze-out surfaces and final partons, and (in stage 2) the hadron files            | [Au+Au jets](https://jhputschke.github.io/js-contrib/run/auau-jet/index.md)                                                 |
| `prod_AuAu_0_10_jet`, one hydro leg (`run_prod_jet_single.py`)                                                        | Au+Au with a jet in one MUSIC run that stays as it is (no liquefier), reused for `--reuse N` jets; Matter + LBT with recoils and holes, Colorless in the job: JETSCAPE's recoil-and-hole picture of jet and hadron suppression                           | the jet hadrons with the holes for their subtraction and, by default, the medium's bulk hadrons (`--no-bulk-hadrons`: jets only); no hydro files | [Au+Au jets in one stage](https://jhputschke.github.io/js-contrib/run/auau-one-stage/index.md)                              |
| `prod_AuAu_0_10_jet`, one hydro leg on a 2+1D medium (`run_prod_jet_single.py --fs-gpu` with `AuAu_SIMS_2d_AA22.xml`) | the same jets on TRENTo + free streaming + 2+1D MUSIC: 2.3–4.5 times the events per hour of the 3D chain, a seventh of the memory (after v1.6)                                                                                                           | as the one-stage production                                                                                                                      | [Rapid: 2+1D hydro](https://jhputschke.github.io/js-contrib/run/rapid-2d/index.md)                                          |
| `prod_AuAu_0_10_jet`, the 2+1D medium with an approximate wake (`run_prod_wake_2d.py --fs-gpu`)                       | the jet's medium response on the 2+1D medium from η-moment legs: η-integrated correlations to 5–10 % of 3D, Δy shapes not reliable; an exploration tool, not for physics results; 3–4 times the events per hour of the 3+1D two-stage chain (after v1.7) | background + four moment-leg hadron files + jet hadrons                                                                                          | [Wake approx. in 2+1D](https://jhputschke.github.io/js-contrib/run/wake-2d/index.md)                                        |
| `prod_OO_isr`                                                                                                         | O+O at 200 GeV with initial-state radiation (PythiaIsrGun + iMATTER), one MUSIC run per event, Matter (+ LBT with `--eloss matter+lbt`, experimental with iColored), iColored or Hybrid jet hadronization                                                | the hydro evolution, the jet hadrons, the bulk hadrons (in the job or later)                                                                     | [O+O with ISR](https://jhputschke.github.io/js-contrib/run/oo-isr/index.md)                                                 |
| `prod_OO_isr` for Au+Au                                                                                               | the O+O chain with Au nuclei: ISR, one MUSIC run per event or, opt-in, one per N events (`--reuse N`), Matter (+ LBT experimental), iColored with the real beam remnants                                                                                 | as O+O                                                                                                                                           | [Au+Au with the same chain](https://jhputschke.github.io/js-contrib/run/oo-isr/#auau-with-the-same-chain)                   |
| Z+jet (`utils/zjet/`)                                                                                                 | Pb+Pb at 5.02 TeV, 0–30 %, with a Z → ee/μμ trigger, through the jet production's driver                                                                                                                                                                 | hadron files with the Z and its leptons recorded per event                                                                                       | [Z+jet and other systems](https://jhputschke.github.io/js-contrib/run/zjet-other/index.md)                                  |
| your own system                                                                                                       | e.g. Pb+Pb at the LHC: a copy of the jet XML with the collision changed                                                                                                                                                                                  | as `prod_AuAu_0_10_jet`                                                                                                                          | [Z+jet and other systems](https://jhputschke.github.io/js-contrib/run/zjet-other/#another-collision-system-pbpb-at-the-lhc) |
| extra hard scatterings, minimum bias, O+O and Ne+Ne at 5.36 TeV                                                       | any jet production plus the event's other hard scatterings (`--extra-hard`), or the bulk and its hard scatterings alone (`--hard none`); `OO_5360_jet.xml`, `NeNe_5360_jet.xml`                                                                          | as `prod_AuAu_0_10_jet`, plus `<stem>_hadrons_extra_frag.h5`                                                                                     | [Extra hard scatterings](https://jhputschke.github.io/js-contrib/run/extra-hard/index.md)                                   |

The Pythonic example [`pythonic/oo_workflow.py`](https://github.com/jhputschke/js-contrib/blob/main/contribs/PyJetscape/example/pythonic/oo_workflow.py) runs the O+O chain in about 140 lines of Python and is the quickest way to see the whole chain work: [Your first event](https://jhputschke.github.io/js-contrib/run/first-event/index.md).

## The general shape

Every production works the same way.

- **A driver and a user XML.** The driver (`run_prod_jet.py`, `run_prod_oo_isr.py`, `run_prod.py`) runs *one job*: one seed, N events, one set of output files. The physics is in the user XML; the driver takes it (or yours, with `--user-xml`), fills in the job (events, seed, the hard process and its pT̂ windows, what to store), checks it, and writes the XML it ran next to the output (`<stem>.xml`) and into the files.
- **`run_jobs.sh` for campaigns.** It runs many jobs, `-j P` at a time on one GPU, each in its own working directory, and is resumable: run the same command again and finished jobs are skipped.

```text
./run_jobs.sh [-j P] [--mps] [--stagger S] [--campaign NAME] NJOBS EVENTS_PER_JOB FIRST_SEED [OUTDIR] [driver options]
```

- **Seeds.** `FIRST_SEED 0` gives every job a new seed drawn from OS entropy and checked against the seed registry `seeds_used.tsv` next to OUTDIR, so two campaigns never share a collision. `FIRST_SEED > 0` gives exactly those seeds, for reproducing a file or comparing settings on the same events. The seed that ran is stored in every file, and `--seed <it>` reproduces everything up to the hadronization bit for bit. The hadrons are seeded also from the job's file identifier, a new random one per job; `--file-uuid STORED.h5` gives a rerun the stored one, and then the hadron files repeat too ([Reproducing a job](https://jhputschke.github.io/js-contrib/run/auau-jet/#reproducing-a-job)).
- **Stages.** The expensive part, hydro and jets, runs on a GPU. Hadronization, which needs only the stored freeze-out surfaces and final partons, runs later on CPUs, as often as wanted. Productions with little oversampling can make the hadrons in the GPU job instead and skip the second stage.

```mermaid
flowchart LR
    X["user XML<br/>+ driver options"] --> S1
    subgraph S1 ["Stage 1: GPU"]
        R["run_jobs.sh<br/>→ driver, one job per seed"]
    end
    S1 --> P["stem.h5<br/>hydro (pair)"]
    S1 --> Q["stem_particlize.h5<br/>surfaces + partons"]
    S1 -.->|"--hadrons-only,<br/>O+O --bulk-hadrons"| H
    Q --> S2
    subgraph S2 ["Stage 2: CPU"]
        Z["run_hadronize.py<br/>→ hadronize.py"]
    end
    S2 --> H["stem_hadrons_*.h5<br/>hadron files"]
    P --> F["FNO training,<br/>hydro analysis"]
    H --> A["analysis venv,<br/>ROOT export"]
    P & Q & H -.-> O[("OSDF<br/>osdf:///fno4hic")]
```

**Why two stages.** Hydro needs a GPU; sampling hadrons from a freeze-out surface (iSS) and fragmenting partons (Pythia) does not, and it is cheap per sample. Storing the surfaces, with their full viscous information, lets you choose the number of oversamples, the hadron selection and the precision after the expensive part is done, on any CPU nodes, without rerunning the hydro. The result is the same as hadronizing in the job, checked bit for bit.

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
