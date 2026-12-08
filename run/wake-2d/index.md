# Wake approx. in 2+1D

A quick exploration tool, not suited for physics results

The jet's medium response (the wake) here is an **approximation**: computed in 2+1D hydro, its distribution in rapidity rebuilt from a few η moments. Against the same events in 3+1D hydro it gets **η-integrated correlations** (wake yields, Δφ correlations to the jet, cone sums) to **5–10 %**. **Rapidity (Δη, Δy) shapes are not reliable:** the wake of a single parton comes out 15–20 % too narrow in Δy, two wakes more than about 2 units apart are smeared into one, and no structure finer than about one unit in rapidity can be reproduced. Use it to explore correlation observables, detector responses and parameter dependences quickly; for results to compare with data, use the full 3+1D chain ([Au+Au jets (two stages)](https://jhputschke.github.io/js-contrib/run/auau-jet/index.md): the real wake). Model results, not vetted. The comparison with 3D and its figures: [Wake approx. in 2+1D](https://jhputschke.github.io/js-contrib/analysis/wake-2d/index.md) under Analyse.

Requires js-contrib later than 1.7

The wake approximation is in the releases after v1.7: js-contrib's `run_prod_wake_2d.py` and `jetscape.wake2d`, with X-SCAPE contrib's liquefier 2D mode, per-leg droplet weights and η-moment solver, and iSS with `decay_vertex_at_production`. v1.7 and its containers and Mac wheel do not have it. Tested with CUDA (NVIDIA GB10); Apple Metal is untested.

The [rapid 2+1D production](https://jhputschke.github.io/js-contrib/run/rapid-2d/index.md) puts jets into a boost-invariant 2+1D medium (TRENTo + free streaming + 2+1D MUSIC, JETSCAPE's SIMS and AA22 settings) but the medium does not respond to them. This production adds the **medium's response to the jet on the same 2+1D medium**: the energy and momentum the jet loses to the medium (the CausalLiquefier's droplets) drive 2+1D hydro runs of the jet event, and the wake's hadrons come out of their freeze-out surfaces, weighted so that together they give the wake's distribution in rapidity. It is **3–4 times faster** per jet event than the 3+1D two-stage production with the liquefier ([below](#speed)).

## How it works

A 2+1D medium has no rapidity dependence, so one 2+1D hydro run of the jet can only give the wake integrated over ηs. The trick: in linear response on a boost-invariant background, a 2+1D run whose droplets are weighted by a power of u = ηd − ηc (ηd a droplet's rapidity, ηc the energy-weighted mean of the event's droplets) gives the corresponding ηs **moment** of the 3D wake at every transverse point. Each jet event therefore runs the background and four 2+1D **moment legs**:

| leg                  | droplet weight                | hadron file                    | gives                                                     |
| -------------------- | ----------------------------- | ------------------------------ | --------------------------------------------------------- |
| background (MUSIC_1) | (no droplets)                 | `bulk_bg`                      | the medium, which the energy loss reads                   |
| A (MUSIC_2)          | 1                             | `bulk_jet`                     | M0 = A − bg: the η-integrated wake (exact)                |
| B+, B− (MUSIC_3, 4)  | u where u > 0, −u where u < 0 | `bulk_jet_m1p`, `bulk_jet_m1m` | M1 = B+ − B−: the wake's shift in η (exact)               |
| C (MUSIC_5)          | u²                            | `bulk_jet_m2`                  | M2: the wake's width in η (approximate, two routes below) |

At the analysis, `jetscape.wake2d` rebuilds the wake's ηs distribution from these moments (one Gram–Charlier basis per event around ηc) and gives each hadron of each leg a weight that depends on the ηs where it was made. The weighted hadrons of all legs together, minus the background's, are the event's rapidity-resolved wake. The jet's own hadrons (`jet_frag`) are written unweighted, as in every other production.

**The second moment, two routes** (`--m2`):

- **calibrated** (default): M2 = (C − bg) + σr² M0. σr is the hydro's own longitudinal spreading, calibrated on 3D: `jetscape.wake2d.SIGMA_R_DEFAULT` = 0.20. The 3D runs ask for σr² ≈ 0.02 at τ = 4 fm/c and 0.035–0.05 at 8 fm/c, the same in 0–10 % and 20–30 % Au+Au.
- **solver** (opt-in): leg C also runs X-SCAPE's linearized η-moment solver (ideal hydro), so no width is calibrated. It gives about 3/4 of the 3D spreading for single partons; the calibrated route is the better one for now. `--m2 both` writes both legs (`bulk_jet_m2` and `bulk_jet_m2s`).

What it cannot do, by construction: moments up to M2 give **one bump in η per transverse point**. Two jets far apart in rapidity, or a depletion and an excess with different η structure in the same place, come out as one smooth shape. (`--moments 3` adds two legs for M3; it did not help in the comparison with 3D.) The ISR of X-SCAPE (3dMCGlauber, 3+1D) and the extra hard scatterings are not part of this route; Pythia's own ISR and MPI are on, as in the AA22 XMLs.

## The chain

The [rapid 2+1D chain](https://jhputschke.github.io/js-contrib/run/rapid-2d/#the-chain) with the CausalLiquefier in its 2D mode:

| stage                                 | setting                                                                                                                                                                                 |
| ------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| initial state, pre-equilibrium, hydro | as the rapid 2+1D runs: TRENTo (SIMS tune, 0–10 %), free streaming to 1.46 fm/c, 2+1D MUSIC on the GPU                                                                                  |
| energy loss                           | AA22 (MATTER + LBT), starting at 0.6 fm/c                                                                                                                                               |
| medium response                       | CausalLiquefier, 2D mode: each droplet deposits its causal kernel integrated over ηs (exact kernel moments), Bjorken frame, τdelay 1 fm/c; four (`--moments 3`: six) jet legs per event |
| hadronization                         | Colorless for the jets (`jet_frag`); iSS on every leg's surface, boost-invariant sampling in                                                                                            |
| user XML                              | [`config/AuAu_SIMS_2d_AA22_v2.xml`](https://github.com/jhputschke/js-contrib/blob/main/contribs/PyJetscape/example/config/AuAu_SIMS_2d_AA22_v2.xml)                                     |

## Running

From `prod_AuAu_0_10_jet` in the examples (in the container: wrap each command as shown on [the container page](https://jhputschke.github.io/js-contrib/install/container/index.md)). `run_prod_wake_2d.py` takes the rapid runs' options for the medium and the hard process (`--fs-gpu`, `--pthat-bins`, `--parton-ymax`, `--hard pgun`, seeds, campaigns, work directories) and adds the moment legs:

```bash
# a pilot: 4 jet events, one medium for 2 of them
python run_prod_wake_2d.py --events 4 --reuse 2 --fs-gpu --correlated --oversample 5 \
    --seed 1 --outdir OUT/wake2d_test

# PythiaGun in two pTHat windows, one medium for 5 jets per window (10 per medium)
python run_prod_wake_2d.py --events 100 --pthat-bins 20-30,30-40 --jets-per-bin 5 \
    --parton-ymax 1 --fs-gpu --correlated --oversample 10 --seed 2 --outdir OUT/wake2d

# a parton gun: a 40 GeV gluon at y = 0, phi random per event
python run_prod_wake_2d.py --events 20 --hard pgun --pgun-pt 40 --pgun-y 0 --pgun-id 21 \
    --pgun-phi random --fs-gpu --correlated --oversample 10 --seed 3 --outdir OUT/wake2d_gun
```

A campaign, 4 jobs at a time on one GPU, with `run_jobs.sh` (N jobs of E events, new seeds, finished jobs skipped when run again):

```bash
PROD_SCRIPT=$PWD/run_prod_wake_2d.py TAG_PREFIX=wake_2d_seed \
  ../prod_AuAu_0_10/run_jobs.sh -j 4 100 100 0 OUT/campaign_wake2d \
  --fs-gpu --pthat-bins 20-30,30-40 --jets-per-bin 5 --parton-ymax 1 --correlated --oversample 10
```

| option                                    | what                                                                                                                                                                                                                                                           |
| ----------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--m2 calibrated\|solver\|both`           | the second moment: calibrated σr (default), the η-moment solver, or both legs                                                                                                                                                                                  |
| `--moments 2\|3`                          | highest moment: 2 = legs A, B+, B−, C (default); 3 adds D+ and D− (M3)                                                                                                                                                                                         |
| `--correlated`                            | **recommended**: iSS's correlated sampling with the background's seed on every leg, so the weighted differences leg − background are far less noisy                                                                                                            |
| `--oversample N`                          | N iSS samples per leg and event; the weighted wake of sampled hadrons is noisy (see below)                                                                                                                                                                     |
| `--y-window Y`                            | keep hadrons at                                                                                                                                                                                                                                                |
| `--pthat-bins`, `--jets-per-bin`          | PythiaGun pTHat windows; one medium serves windows × jets-per-bin events (sets `--reuse`)                                                                                                                                                                      |
| `--hard pythia\|pgun\|pgun-dijet`         | the hard process: PythiaGun (default), one parton, or a back-to-back pair                                                                                                                                                                                      |
| `--eta-c event\|ETA`                      | the moments' centre: the event's droplets (default) or a fixed rapidity                                                                                                                                                                                        |
| `--no-kernel-moments`                     | without the kernel's own η width in leg C (only for tests)                                                                                                                                                                                                     |
| `--decay-level base\|legacy`              | the jets' decay level, default `base` (after v1.7; [Run](https://jhputschke.github.io/js-contrib/run/index.md), the box at the top)                                                                                                                            |
| `--file-uuid UUID\|FILE`                  | the job's file identifier, which seeds the hadronization (default: a new one per job): a stored hadron file's makes a rerun repeat that job's files bit for bit ([Reproducing a job](https://jhputschke.github.io/js-contrib/run/auau-jet/#reproducing-a-job)) |
| `--write-surfaces`, `--write-fields TAUS` | also store the surfaces, the droplets and the hydro fields (for the 3D comparison)                                                                                                                                                                             |

Every option with `python run_prod_wake_2d.py --help`.

### Outputs

One call = one job, files `<stem>_hadrons_<tag>.h5` in the usual hadron format ([what a production writes](https://jhputschke.github.io/js-contrib/analysis/files/index.md)):

| file                                                                   | what                                                                                                                                                                                                     |
| ---------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `_hadrons_bulk_bg.h5`                                                  | iSS on the background's surface; unit = medium                                                                                                                                                           |
| `_hadrons_bulk_jet.h5`, `_m1p`, `_m1m`, `_m2` (`_m2s`, `_m3p`, `_m3m`) | iSS on each moment leg; unit = jet event; `units/` also holds `eta_c`, `eta_var` (the droplets' energy-weighted rapidity variance), `n_droplets`, `e_droplets`, `bg_unit`, `pthat` (with `--pthat-bins`) |
| `_hadrons_jet_frag.h5`                                                 | Colorless on the jet's final partons, unweighted                                                                                                                                                         |
| `.json`, `.xml`                                                        | the job's summary and the XML that ran                                                                                                                                                                   |

Read them together with `jetscape.wake2d.Wake2D` (the analysis page: [how to use the files](https://jhputschke.github.io/js-contrib/analysis/wake-2d/#using-the-files)). The leg files are ordinary hadron files, so `HadronFileReader` and the other tools open them, but only the weighted combination of all legs is the wake.

**Sampling noise.** Each leg differs from the background by a small amount, and iSS's correlated sampling shares only about 40 % of a leg's hadrons with the background's sample. The weighted wake of sampled hadrons is therefore noisy: plan for many jet events and `--oversample` of 10 or more. How many samples a given observable needs has not been studied yet.

## Speed

Jet events per hour on an **NVIDIA GB10** (CUDA), 40 GeV gluon (parton gun), jobs of 10 events, one medium for 5 jet events, one iSS sample per leg, 8 OpenMP threads alone, 5 with 4 jobs at once:

| production                                                                                                                                                                                                                                    | per jet event, one job alone | 4 jobs at once                       | memory per job |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------- | ------------------------------------ | -------------- |
| 3+1D two stages with the liquefier, the real wake ([Au+Au jets (two stages)](https://jhputschke.github.io/js-contrib/run/auau-jet/index.md), `run_prod_jet.py`: 3dMCGlauber + 3+1D MUSIC, jet leg restarted from the background's checkpoint) | 5.9 s                        | 3.5 s per event, **~1,000 events/h** | 5.9 GB         |
| 2+1D + wake approx. (`run_prod_wake_2d.py`: background + 4 moment legs)                                                                                                                                                                       | 1.9 s                        | 0.9 s per event, **~4,100 events/h** | 1.5 GB         |
| ratio                                                                                                                                                                                                                                         | 3.1                          | 3.9                                  | 1/4            |

- **Not the same media:** the 3D chain is 3dMCGlauber + 3+1D MUSIC, the 2D one TRENTo + free streaming
- 2+1D MUSIC (as the rapid runs); both with the same energy loss and the liquefier.
- **Where the time goes in 2D:** four 2+1D hydro runs of the jet per event (each well under a second on the GPU) and five iSS passes. `--m2 both` adds a fifth leg, `--write-surfaces` and `--write-fields` add I/O: the jobs of the comparison with 3D took about 5 s per event alone.
- **Memory:** a quarter of the 3D job's, so more jobs fit on one GPU; how far that scales has not been measured.
- **For comparison, without any wake:** the [rapid 2+1D runs](https://jhputschke.github.io/js-contrib/run/rapid-2d/#speed) (no liquefier) are faster still, but the medium does not respond to the jet there.
