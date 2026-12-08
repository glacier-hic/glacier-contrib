# Rapid: 2+1D hydro

Requires js-contrib later than 1.6

The 2+1D chain is in the releases after v1.6: the [production container](https://jhputschke.github.io/js-contrib/install/container/index.md) and the [xscape Mac wheel](https://jhputschke.github.io/js-contrib/install/mac/index.md) of a later version run it as they are; v1.6 and its containers and Mac wheel do not have it. Its tune is **provisional**: the SIMS parameters come from the example XML in the X-SCAPE repository and may not be JETSCAPE's final ones; clarification and improvements are forthcoming. Model results, not vetted.

The [one-stage Au+Au jet production](https://jhputschke.github.io/js-contrib/run/auau-one-stage/index.md) also runs on a **boost-invariant 2+1D medium**, JETSCAPE's original soft chain: TRENTo with JETSCAPE's SIMS tune ([arXiv:2011.01430](https://arxiv.org/abs/2011.01430)), free streaming (freestream-milne) to 1.46 fm/c and 2+1D MUSIC on the GPU, with the same energy loss (MATTER + LBT, JETSCAPE's AA22 settings), Colorless hadronization and outputs as the 3D chain. A 2+1D medium has one cell in ηs instead of 60, so it is made in well under a second and a job needs about a seventh of the memory: **2.3–4.5 times the jet events per hour** of the 3D chain at the same number of jobs, and about 7 times on a machine filled with jobs (below).

Use it for quick studies, many jets per configuration, and comparisons with JETSCAPE's 2+1D results. The medium does not respond to the jets here; for an approximate wake on the same medium see [Wake approx. in 2+1D](https://jhputschke.github.io/js-contrib/run/wake-2d/index.md) (an exploration tool, not for physics results). It has no longitudinal structure: the medium is the same at every ηs, and iSS samples one unit of ηs around mid-rapidity (the bulk hadrons are a slice, see [`bulk_2d_vs_3d`](https://github.com/jhputschke/js-analysis/tree/main/analysis/AuAu-RHIC/bulk_2d_vs_3d) for dN/dη from it).

## The chain

| stage           | setting                                                                                                                                                                          |
| --------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| initial state   | TRENTo, Au+Au 200 GeV, JETSCAPE's SIMS tune (p 0.063, k 1.05, w 1.12 fm, d 1.4 fm), centrality 0–10 % from TRENTo's own table                                                    |
| pre-equilibrium | free streaming from 0.06 to 1.46 fm/c (`<Preequilibrium><FreestreamMilne>`), its evolution kept in memory and joined to MUSIC's frames                                           |
| hydro           | 2+1D MUSIC on the GPU, η/s(T) and ζ/s(T) of the SIMS tune, Tsw 136 MeV, grid ±15 fm in 0.2 fm                                                                                    |
| energy loss     | the 3D chain's `<Eloss>` block: AA22 (MATTER + LBT), starting at `<Eloss><tStart>` = 0.6 fm/c, i.e. inside free streaming (the free-streaming medium's T from its conformal EoS) |
| hadronization   | Colorless for the jets; iSS for the bulk (one unit of ηs)                                                                                                                        |
| user XML        | [`config/AuAu_SIMS_2d_AA22.xml`](https://github.com/jhputschke/js-contrib/blob/main/contribs/PyJetscape/example/config/AuAu_SIMS_2d_AA22.xml)                                    |

## Running

From `prod_AuAu_0_10_jet` in the examples (in the container: wrap each command as shown on [the container page](https://jhputschke.github.io/js-contrib/install/container/index.md); on a Mac: in the wheel's environment, in the copy `xscape-examples` makes). Every job runs in its own working directory, so several can run at once:

```bash
# one job: 10 jet events, a new medium every event, free streaming on the GPU
python run_prod_jet_single.py --user-xml ../config/AuAu_SIMS_2d_AA22.xml --fs-gpu \
    --events 10 --seed 1 --outdir OUT/test2d

# the campaign setting: one medium for 20 jets, ten pTHat windows, jets only (no bulk hadrons)
python run_prod_jet_single.py --user-xml ../config/AuAu_SIMS_2d_AA22.xml --fs-gpu \
    --events 200 --reuse 20 --pthat-bins 5-7,7-9,9-11,11-14,14-18,18-23,23-30,30-40,40-55,55-80 \
    --parton-ymax 1 --parton-y-mode any --no-bulk-hadrons --seed 2 --outdir OUT/jets2d

# the medium alone: bulk hadrons only, 100 media, 5 iSS samples each
python run_prod_jet_single.py --user-xml ../config/AuAu_SIMS_2d_AA22.xml --fs-gpu \
    --bulk-only --bulk-oversample 5 --events 100 --seed 3 --outdir OUT/bulk2d
```

A campaign of many jobs, 10 at a time (`run_jobs.sh`: N jobs of E events, new seeds, finished jobs skipped when the command is run again; on one NVIDIA GPU add `--mps`):

```bash
PROD_SCRIPT=$PWD/run_prod_jet_single.py TAG_PREFIX=single_jet_seed \
  ../prod_AuAu_0_10/run_jobs.sh -j 10 100 200 0 OUT/campaign2d \
  --user-xml ../config/AuAu_SIMS_2d_AA22.xml --fs-gpu --reuse 20 --no-bulk-hadrons
```

### Bulk hadrons

The jobs write the medium's bulk hadrons by default, next to the jet file (`<stem>_hadrons_bulk_bg.h5`, read together with it by `jetscape.hadrons_h5.HadronFileReader`): iSS samples MUSIC's freeze-out surface, and every jet event gets its own sample of the unmodified medium (the medium does not respond to the jet).

| option                               | what                                                                                                                                                                            |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| (default, `--bulk-hadrons`)          | one bulk sample per jet event                                                                                                                                                   |
| `--no-bulk-hadrons`                  | no bulk file: no freeze-out surface, no iSS (jets only, the cheapest)                                                                                                           |
| `--bulk-oversample N`                | N independent bulk samples per jet event (sample 0 is the N = 1 sample; the others come from further iSS passes over the same surface); with `--bulk-only` N samples per medium |
| `--bulk-only`                        | the medium and its bulk hadrons alone: no hard process, no energy loss, no jet file                                                                                             |
| `--decay-level base\|legacy`         | the jets' decay level, default `base` (after v1.7; [Run](https://jhputschke.github.io/js-contrib/run/index.md), the box at the top)                                             |
| `--bulk-eta-max X`, `--bulk-charged` | keep only hadrons with                                                                                                                                                          |
| `--bulk-2d-ymax Y`                   | 2+1D media: the bulk file is a complete boost-invariant event at                                                                                                                |

```bash
# jets with 5 bulk samples per jet event
python run_prod_jet_single.py --user-xml ../config/AuAu_SIMS_2d_AA22.xml --fs-gpu \
    --events 200 --reuse 20 --bulk-oversample 5 --seed 4 --outdir OUT/jets_bulk2d
```

- **Cost:** one bulk sample adds about 0.1 s per jet event on an M3 Max; with `--bulk-oversample 5` a 2+1D jet event takes about 1.1 s (a new medium every event), 1.2 s on the GB10.
- **A complete event at |η| < 1:** the 2+1D medium is boost-invariant. For it iSS runs in its boost-invariant mode and samples the primary hadrons in |y| < Y + 2 (`--bulk-2d-ymax Y`, default 1, RHIC's usual jet acceptance), so that resonance decays fill |η| < Y from both sides; the bulk file keeps the hadrons at |η| < Y (or `--bulk-eta-max` if smaller). It is then counted as a 3D one: dN/dη at |η| < 1 directly. (Sampled only in |y| < 1, decays would empty its edges: −6.5 % at |η| < 1.) `--bulk-2d-ymax 0` gives the earlier files: the yield of one unit of ηs, emitted at ηs = 0, whose dN/dη at η = 0 is Σ pT/mT over a sample's hadrons (as in [`bulk_2d_vs_3d`](https://github.com/jhputschke/js-analysis/tree/main/analysis/AuAu-RHIC/bulk_2d_vs_3d)).

#### Which rapidities iSS samples

iSS has two ways to sample a freeze-out surface: `hydro_mode` 2 emits every hadron at its surface cell's own ηs, with y − ηs up to ±3 (`sample_y_minus_eta_s_range`); `hydro_mode` 1, for a boost-invariant surface, samples y uniformly in \[`y_LB`, `y_RB`\] and scales the yield by the width. What a run gets:

| how it runs                                                                 | medium | iSS samples                                                                              | the bulk file                                                            |
| --------------------------------------------------------------------------- | ------ | ---------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| a driver (`run_prod_jet_single.py`), default                                | 2+1D   | `hydro_mode` 1, y in [−3, 3]                                                             | a complete boost-invariant event at                                      |
| the same with `--bulk-2d-ymax Y`                                            | 2+1D   | `hydro_mode` 1, y in [−(Y + 2), Y + 2]                                                   | complete at                                                              |
| the same with `--bulk-2d-ymax 0`                                            | 2+1D   | `hydro_mode` 2 (`config/hadronize.xml`)                                                  | the yield of one unit of ηs, at ηs = 0                                   |
| any driver (`run_prod_jet_single.py`, `hadronize.py`, `run_prod_oo_isr.py`) | 3+1D   | `hydro_mode` 2: every cell of MUSIC's ηs grid (±6)                                       | the event, cut at `--bulk-eta-max` (default: the jet file's `--eta-max`) |
| X-SCAPE alone with `jetscape_main.xml`'s iSS block                          | 2+1D   | `hydro_mode` 1, y in \[`y_LB`, `y_RB`\] = [−5, 5]                                        | complete at                                                              |
| the same                                                                    | 3+1D   | `hydro_mode` 2 (X-SCAPE sets it for a non-boost-invariant medium); `y_LB`, `y_RB` unused | the event                                                                |

`<SoftParticlization><iSS><y_LB>` and `<y_RB>` set the window of `hydro_mode` 1 in an XML (default ±5, iSS's own); the 2+1D driver sets them from `--bulk-2d-ymax`. A 3+1D run never uses them.

The Au+Au RAA validation on the 2+1D medium (the 3D run's parts, seeds and statistics, 78,042 events; [results](https://jhputschke.github.io/js-contrib/analysis/auau-rhic/index.md)), from `analysis/AuAu-RHIC` of your [js-analysis](https://github.com/jhputschke/js-analysis) clone:

```bash
./run_validation.sh --out OUT --medium 2d --n-frag 10 -j 10 a b c
AUAU_RUN1_2D=OUT/run1_2d PP19_ROOT=... python auau_raa.py --medium 2d -j 12
```

| option                                                    | what                                                                                           |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `--fs-gpu`                                                | free streaming's streaming and stress tensor on the GPU (Metal or CUDA); without it on the CPU |
| `--fs-dim-phip N`, `--fs-ntau N`                          | free streaming's directions and time steps (the XML: 100 and 14)                               |
| `--reuse N`                                               | one medium for N jet events                                                                    |
| `--no-bulk-hadrons`, `--bulk-oversample N`, `--bulk-only` | no bulk hadrons, N bulk samples per jet event, the bulk alone ([above](#bulk-hadrons))         |
| `--xml-set Eloss/tStart=1.46`                             | e.g. start the energy loss with the hydro instead of in free streaming                         |

The other options are the one-stage driver's ([Au+Au jets in one stage](https://jhputschke.github.io/js-contrib/run/auau-one-stage/index.md)); the GPU settings behind `--fs-gpu` are on [GPU acceleration](https://jhputschke.github.io/js-contrib/about/gpu/#two-more-opt-in-kernels-the-strings-source-and-free-streaming). Each job's log prints the energy loss's start time per event, and the job's JSON records it (`eloss_tstart`) with free streaming's back end and time (`free_streaming_*`).

## Speed

Jet events per hour on an **Apple M3 Max** (16 cores, 64 GB, Metal), jobs of 200 events with one medium for 20 jets, 3 threads per job ([the full benchmark](https://github.com/jhputschke/js-contrib/blob/main/docs/BENCHMARK_2d_vs_3d_M3MAX.md)):

| jobs at once | 3D                      | 2+1D, free streaming on the CPU | 2+1D, free streaming on the GPU | 2+1D / 3D |
| ------------ | ----------------------- | ------------------------------- | ------------------------------- | --------- |
| 1            | 7,820                   | 17,020                          | 17,750                          | 2.3       |
| 3            | 17,840                  | 49,620                          | 51,330                          | 2.9       |
| 6            | 22,930                  | 98,530                          | 103,550                         | 4.5       |
| 10           | (not run: 8 GB per job) | 135,000                         | **157,860**                     |           |

- **Jets only:** these rates are for jet events without the bulk hadrons (`--no-bulk-hadrons`: no freeze-out surface, no iSS). With the default, one bulk sample per jet event, a job takes longer: on the same Mac, one job alone, 200 events, +29 % for 2+1D (+0.045 s per jet event) and +42 % for 3D (+0.18 s).
- **Memory:** a 2+1D job needs about **1.1 GB**, a 3D job 7.5–8.2 GB (0.9 M against 46 M stored fluid cells per medium), so many more jobs fit on one machine: 3D stops at about 6 jobs on 64 GB, 2+1D still gains at 10.
- **In a production:** the validation run above, with ten Colorless fragmentations per event, made 78,042 events in 57 minutes on the same Mac (10 jobs at once). The 1M campaign on the same medium, 1,000,800 Au+Au events with their bulk hadrons and one fragmentation each, took 4 h 10 min on two RTX 3090s ([results](https://jhputschke.github.io/js-contrib/analysis/auau-rhic/#results)).
- **The 3D chain can catch up a little** with its own opt-in GPU kernel for the strings' source (`--string-gpu`: +41 / +33 / +17 % at 1 / 3 / 6 jobs on the M3 Max).
