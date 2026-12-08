# Rivet analysis examples

[`rivet_ana`](https://github.com/jhputschke/js-analysis/tree/main/rivet_ana) of js-analysis holds Rivet analyses for the converted files, the helpers to combine pT-hat windows and to form RAA, and a README with every detail. Requires js-contrib later than 1.7.

Examples, not vetted analyses

`XSCAPE_HEPMC_TEST` and `XSCAPE_PI0_TRACE` check the files; `XSCAPE_AUAU_RAA` is the Au+Au validation's analysis in Rivet form. Model results, not vetted.

| file                            | what                                                                                                                                                                   |
| ------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `XSCAPE_HEPMC_TEST.cc`          | charged hadrons and anti-kT R = 0.4 jets at                                                                                                                            |
| `XSCAPE_AUAU_RAA.cc`            | the observables of the [one-stage Au+Au validation](https://jhputschke.github.io/js-contrib/analysis/auau-rhic/index.md) with JETSCAPE's hadron-level hole subtraction |
| `XSCAPE_PI0_TRACE.cc`           | π⁰ through their photons: from the record, from blind photon pairs, the photons' mothers                                                                               |
| `merge_pthat_windows.py`        | the Rivet outputs of pT-hat windows, also from several campaigns, into one YODA file                                                                                   |
| `raa_from_yoda.py`              | RAA from the Au+Au and p+p outputs, and a bin-by-bin comparison with `auau_raa.py`                                                                                     |
| `compare_raa.ipynb`, `results/` | the RAA comparison below, runnable on its own                                                                                                                          |

## Rivet in its own conda environment

```bash
conda create -n rivet -c conda-forge --override-channels rivet yoda python=3.12
conda activate rivet
rivet --version                     # tested: Rivet 4.1.5, YODA 2.1.5 (linux-aarch64)
```

A separate environment keeps Rivet apart from the one X-SCAPE or `jetscape` runs in (its compilers and libraries cannot clash with X-SCAPE's, PyTorch's or ROOT's), and it is what a user with only the HepMC3 files has. conda-forge has ready-built Rivet packages (`conda search -c conda-forge rivet` for your platform); Rivet's Docker images work too.

```bash
git clone https://github.com/jhputschke/js-analysis.git ~/js-analysis   # rivet_ana is in js-analysis; Rivet needs nothing else of it
cd ~/js-analysis/rivet_ana
rivet-build RivetXSCAPE.so XSCAPE_HEPMC_TEST.cc && export RIVET_ANALYSIS_PATH=$PWD
F=~/data/AuAu200_eloss_validation_hepmc/run1_a/auau_pthat7-9.hepmc.gz    # one HepMC3 file (below)
rivet -a XSCAPE_HEPMC_TEST $F -o auau_pthat7-9.yoda
rivet-mkhtml auau_pthat7-9.yoda                # plots, in rivet-plots/
```

`F` is any HepMC3 file of the converter: here one p̂T window of the validation's files, which the [next section](#the-validations-hepmc3-files-on-the-osdf) downloads (11 MB for this one: `download RHIC/AuAu200_eloss_validation_hepmc/run1_a/auau_pthat7-9.hepmc.gz --to ~/data/AuAu200_eloss_validation_hepmc/run1_a`), or a file of your own ([HepMC3 files](https://jhputschke.github.io/js-contrib/rivet/hepmc/index.md)). The validation's files carry their beams. Convert your own with the campaign's collision, `--beams Au,Au,200`: a file without beams stops Rivet here with `Could not identify beam particles` ([HepMC3 files](https://jhputschke.github.io/js-contrib/rivet/hepmc/index.md), the box at the top).

## The validation's HepMC3 files on the OSDF

The HepMC3 files of the [Au+Au validation](https://jhputschke.github.io/js-contrib/analysis/auau-rhic/index.md) (run 1 and its p+p reference PP19) and of the π⁰ example are public on the OSDF at `osdf:///fno4hic/RHIC/AuAu200_eloss_validation_hepmc/` (1.3 GB, 178 files, uploaded 6 December 2026, with a README; reading needs no login). With them the examples below run in the `rivet` environment alone, without a production or X-SCAPE.

| folder                                 | what                                                                                                                                  | size            |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- | --------------- |
| `run1_a/`, `run1_b/`, `run1_c/`        | run 1 of the Au+Au validation, one file per pT-hat window: 78,042 events, one Colorless fragmentation each, hole hadrons (status 120) | 158, 319, 84 MB |
| `pp19/`, `pp19_ext/`                   | the p+p reference PP19 and its 5–9 GeV extension: 243,758 events in the parton cut                                                    | 284, 125 MB     |
| `pp_base_standard/`, `pp_base_stored/` | a base-level p+p sample decayed to `standard` (π⁰ with their photons) and as stored (π⁰ final), for `XSCAPE_PI0_TRACE`                | 209, 99 MB      |
| `yoda/`, `yoda_pi0/`                   | the Rivet outputs of the RAA and π⁰ examples, for comparison                                                                          | 1.3 MB          |

Download with js-contrib's OSDF tool ([Data on the OSDF](https://jhputschke.github.io/js-contrib/run/osdf/index.md); `utils/remote_transfer/js_osdf.py` makes its own Python environment on its first run, so it does not touch the `rivet` environment; in the Mac wheel the same command is `xscape-osdf`):

```bash
git clone https://github.com/jhputschke/js-contrib.git && cd js-contrib
./utils/remote_transfer/js_osdf.py download RHIC/AuAu200_eloss_validation_hepmc --to ~/data        # everything
./utils/remote_transfer/js_osdf.py download RHIC/AuAu200_eloss_validation_hepmc/run1_c --to ~/data/AuAu200_eloss_validation_hepmc  # or one folder
./utils/remote_transfer/js_osdf.py ls RHIC/AuAu200_eloss_validation_hepmc                           # what is there
```

The Au+Au RAA from them, in the `rivet` environment (all run-1 and PP19 files, about 1 GB: about a minute on one core, 2–3 s per file):

```bash
conda activate rivet
cd ~/js-analysis/rivet_ana
H=~/data/AuAu200_eloss_validation_hepmc
rivet-build RivetXSCAPEAuAu.so XSCAPE_AUAU_RAA.cc && export RIVET_ANALYSIS_PATH=$PWD
mkdir -p yoda
for f in $H/run1_*/*.hepmc.gz $H/pp19*/*.hepmc.gz; do
  rivet -q -a XSCAPE_AUAU_RAA "$f" -o "yoda/$(basename "$(dirname "$f")")_$(basename "$f" .hepmc.gz).yoda"
done
python merge_pthat_windows.py auau.yoda yoda/run1_*.yoda
python merge_pthat_windows.py pp.yoda yoda/pp19*.yoda
python raa_from_yoda.py auau.yoda pp.yoda --compare ../analysis/AuAu-RHIC/results/auau_raa_run1.json
```

The windows of `run1_a`, `run1_b` and `run1_c` (and of `pp19`, `pp19_ext`) that overlap are merged as equivalent runs, then all windows as different processes ([below](#pt-hat-windows-and-several-campaigns)). For a quick look add `-n 500` to `rivet`.

## pT-hat windows and several campaigns

One Rivet run per HepMC3 file, then `merge_pthat_windows.py`, which groups the YODA files by the window in their names:

```bash
python merge_pthat_windows.py merged.yoda a/*_pthat*.yoda b/*_pthat*.yoda
```

- Runs of the same window (several campaigns, jobs or `--parts`) are merged as equivalent runs (`rivet-merge -e`): their cross sections averaged by events, as the readers combine the jobs' estimates.
- The windows are then merged as different processes (`rivet-merge` without `-e`), each with its own cross section. Check: a merged spectrum equals the sum of its windows'.
- **`rivet-merge` silently drops every analysis whose `.info` lacks `Reentrant: true`.** It reruns `finalize()` on the merged histograms, which is right only when `finalize()` scales with `sumW()` and `crossSection()` alone. Many stock analyses are not marked; for those whose `finalize()` is safe, `merge_pthat_windows.py --assume-reentrant` keeps them (e.g. `STAR_2014_I1253360`).

## Centrality

Rivet's heavy-ion analyses take the centrality from the option `cent`:

| `cent=` | centrality from                                                                                |
| ------- | ---------------------------------------------------------------------------------------------- |
| `RAW`   | the generator's value in the heavy-ion record: the converter's `--centrality`                  |
| `GEN`   | the analysis's centrality observable, calibrated with a minimum-bias run (preloaded with `-p`) |
| `IMP`   | the impact parameter, with the same calibration                                                |
| `REF`   | the experiment's calibration                                                                   |

A campaign at fixed centrality has no minimum-bias sample to calibrate with: use `cent=RAW` with a matching `--centrality`, e.g. `rivet -a BRAHMS_2004_I647076:cent=RAW` with `--centrality 2.5` for its 0–5 %.

## The Au+Au RAA with the hole subtraction

`XSCAPE_AUAU_RAA` has `auau_raa.py`'s observables, bins and cuts: pions, charged hadrons, STAR's acceptances, charged jets R = 0.2–0.4 with and without the leading-track cut, full jets R = 0.4. The holes (Colorless's negative pass, status 120) are subtracted as in JETSCAPE (2204.01163 eq. 28): spectra positive minus hole hadrons; jets clustered from the positive hadrons, the holes within ΔR < R subtracted from the jet's transverse momentum; every jet spectrum also without (`_raw`).

```bash
# in the environment with jetscape (container, Mac wheel or analysis venv), in ~/js-analysis/rivet_ana:
EX=$(python -c 'from jetscape import paths; print(paths.examples_dir())')   # js-contrib's examples, in any setup
python $EX/prod_AuAu_0_10_jet/hadrons_to_hepmc3.py RUN1/a --out hepmc/run1_a/auau.hepmc.gz --no-bulk --centrality 5 --beams Au,Au,200
python $EX/prod_AuAu_0_10_jet/hadrons_to_hepmc3.py PP19 --out hepmc/pp19/pp.hepmc.gz --parton-ymax 1 --beams p,p,200
# then in the rivet environment (conda activate rivet), in the same folder:
rivet-build RivetXSCAPEAuAu.so XSCAPE_AUAU_RAA.cc && export RIVET_ANALYSIS_PATH=$PWD
mkdir -p yoda
for f in hepmc/*/*.hepmc.gz; do rivet -q -a XSCAPE_AUAU_RAA "$f" -o "yoda/$(echo "$f" | tr / _ | sed 's/.hepmc.gz/.yoda/')"; done
python merge_pthat_windows.py auau.yoda yoda/hepmc_run1_*.yoda
python merge_pthat_windows.py pp.yoda yoda/hepmc_pp19_*.yoda
python raa_from_yoda.py auau.yoda pp.yoda --compare ../analysis/AuAu-RHIC/results/auau_raa_run1.json
```

On run 1 (78,042 Au+Au events in three sets with different window sets) and PP19 (288,000 p+p events), Rivet and `auau_raa.py` on the same files agree to 2 × 10⁻⁴ in every spectrum and RAA, with and without the hole subtraction. The published validation result is from 10 fragmentations per event; the HepMC3 files carry one, so it differs statistically: the jets agree within about 1σ, the hadron spectra less well, since one fragmentation leaves a few high-weight events per hadron bin. For hadron RAA use the h5 files with all fragmentations.

**Parton-level subtraction of status-3 holes: example in progress.** Where the holes are partons (iColored files, and X-SCAPE's C++ HepMC writers when the holes are not hadronized), they are written as status 3 without an end vertex: JEWEL's convention for its thermal recoil partons. The subtraction is then JEWEL's: the four-momenta of the status-3 partons within the jet are subtracted from the jet ([arXiv:1707.01539](https://arxiv.org/abs/1707.01539), its 4MomSub and GridSub methods; constituent subtraction in [arXiv:2207.14814](https://arxiv.org/abs/2207.14814)). A Rivet example is in preparation; for iColored it also needs the copies of the holes' colour partners, which the converter does not write yet (below).

## π⁰ and photons

`XSCAPE_PI0_TRACE` (with the stock `STAR_2014_I1253360`, π⁰ in p+p at 200 GeV, 0.8 < η < 2.0) on three versions of the same p+p sample:

| file                                           | π⁰ that Rivet finds                                                              | blind photon pairs in the π⁰ peak (side band) | photons with a π⁰ mother |
| ---------------------------------------------- | -------------------------------------------------------------------------------- | --------------------------------------------- | ------------------------ |
| base level, decayed to `standard`              | all, as decayed particles with their photons; mγγ = 0.13498 GeV                  | 774 (66), 94 % from one π⁰                    | 225,101 of 240,841       |
| the same, `--decay-to base` (π⁰ stored stable) | all, as final particles (Rivet 4.1.5's `UnstableParticles` returns final π⁰ too) | **none**: no π⁰ photons                       | none                     |
| legacy files (jets decayed in Pythia)          | **none**                                                                         | 1,055 (93), not checkable                     | none: no mothers         |

What matters is that the π⁰ is in the record, for analyses that count π⁰, and that the photons exist and know their mothers, for photon analyses: only the decayed record with the history serves both.

## Limits

- **Stock analyses do not subtract holes:** Rivet's projections take status 1 only, so hole hadrons (120) and hole partons (3) are left out, not subtracted. `XSCAPE_AUAU_RAA` subtracts the hole hadrons: the validated route (Colorless), and the one for physics now. The parton-level subtraction of status-3 holes, JEWEL's approach (above), is an example in progress; for iColored files it subtracts the holes plus the copies of their colour partners, as `analysis/OO-RHIC/oo_analysis_rhic.py` does. The information is stored, but the converter does not yet write the partner copies.
- **`Could not identify beam particles`** (and no `.yoda`): the HepMC3 file has no beams. The converter found no collision system and warned (hadrons written away from their particlize files, or a file converted with js-contrib 1.8). Convert it again with `--beams Au,Au,200` (the collision of the campaign) ([HepMC3 files](https://jhputschke.github.io/js-contrib/rivet/hepmc/index.md), the box at the top).
- **Statistical errors** are Rivet's: every particle an independent entry, not the per-event or per-medium errors of the Python analyses. The central values are the same.
- **p+p and jet-only files** have no heavy-ion record unless the jobs stored one; Rivet's `HepMCHeavyIon` then warns and returns −1.
