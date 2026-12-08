# Rivet and HepMC3

The hadron files of a production can be written as HepMC3 event files and analysed with [Rivet](https://rivet.hepforge.org), the standard tool for comparing generator output with measurements. Every decayed hadron comes with its decay vertex and its daughters, so Rivet's π⁰ routines find the π⁰, photons know whether they came from a hadron decay, and an analysis on the HepMC3 files sees exactly the particles a Python analysis of the h5 files sees. The route needs no X-SCAPE: Rivet runs in a conda environment of its own, as for anyone who gets only the HepMC3 files.

Requires js-contrib later than 1.7

The converter `hadrons_to_hepmc3.py` and the decay history are in js-contrib from v1.8 on; the Rivet analyses are in [js-analysis](https://github.com/jhputschke/js-analysis)'s `rivet_ana`. Files made by earlier releases convert too, without the decay history of their jets ([Run](https://jhputschke.github.io/js-contrib/run/#running-the-productions), the decay-level box).

```mermaid
%%{init: {"themeVariables": {"fontSize": "18px"}, "flowchart": {"nodeSpacing": 18, "rankSpacing": 26, "subGraphTitleMargin": {"top": 6, "bottom": 22}}}}%%
flowchart TB
  subgraph conv["1 · convert (jetscape + pyhepmc)"]
    direction LR
    H["stem_hadrons_*.h5<br/>(base level)"] --> C["hadrons_to_hepmc3.py<br/>decay to standard,<br/>mother links"]
    C --> F["auau_pthat7-9<br/>.hepmc.gz: one file<br/>per pT-hat window"]
  end
  subgraph riv["2 · analyse (conda env rivet, no X-SCAPE)"]
    direction LR
    R["rivet -a<br/>ANALYSIS"] --> Y["one .yoda<br/>per window"]
    Y --> M["merge_pthat<br/>_windows.py"]
    M --> P["raa_from_yoda.py<br/>rivet-mkhtml"]
  end
  conv --> riv
```

## Quick start

No production at hand? The validation's HepMC3 files are public on the OSDF: download them with js-contrib's OSDF tool and start at step 2 ([Rivet analysis examples](https://jhputschke.github.io/js-contrib/rivet/rivet/#the-validations-hepmc3-files-on-the-osdf)).

```bash
# 1. HepMC3 files (in the environment with jetscape and pyhepmc: container, Mac wheel or analysis venv)
EX=$(python -c 'from jetscape import paths; print(paths.examples_dir())')   # js-contrib's examples, in any setup
python $EX/prod_AuAu_0_10_jet/hadrons_to_hepmc3.py OUT/campaign --out ~/hepmc/auau.hepmc.gz -j 8 --centrality 5 \
    --beams Au,Au,200          # the campaign's collision (best practice)

# 2. Rivet in its own conda environment, once
conda create -n rivet -c conda-forge --override-channels rivet yoda python=3.12
conda activate rivet

# 3. An analysis per pT-hat file, then the windows merged (rivet_ana is in js-analysis)
git clone https://github.com/jhputschke/js-analysis.git ~/js-analysis   # once, if not there yet
cd ~/js-analysis/rivet_ana && rivet-build RivetXSCAPE.so XSCAPE_HEPMC_TEST.cc && export RIVET_ANALYSIS_PATH=$PWD
mkdir -p yoda
for f in ~/hepmc/*.hepmc.gz; do
  rivet -q -a XSCAPE_HEPMC_TEST "$f" -o "yoda/$(basename "$f" .hepmc.gz).yoda"
done
python merge_pthat_windows.py merged.yoda yoda/*.yoda
```

Step 1 names the collision with `--beams`: Rivet refuses files without beams. Without it the converter takes the collision from the production's files and warns when it finds none ([HepMC3 files](https://jhputschke.github.io/js-contrib/rivet/hepmc/index.md), the box at the top).

## What the decay history gives

Checked on the GB10 (2026-12-06), p+p at 200 GeV and the Au+Au validation:

| check                                                       | base level, decayed to `standard` with mother links                   | legacy files (jets decayed in Pythia) |
| ----------------------------------------------------------- | --------------------------------------------------------------------- | ------------------------------------- |
| π⁰ cross section, `STAR_2014_I1253360` (π⁰ from the record) | found; MC/data 0.9–2.7 (STAR's errors 40–145 %)                       | **no jet π⁰ at all**                  |
| π⁰ from photon pairs, blind, then checked with the links    | a peak of 774 pairs against 66 in the side band; 94 % from one π⁰     | a peak, but no mothers to check it    |
| photons called prompt by Rivet's `PromptFinalState`         | 2.7 % (shower photons)                                                | **100 %** (no mothers)                |
| Au+Au RAA in Rivet against the Python analysis, same events | equal to 2 × 10⁻⁴ in every bin, with and without the hole subtraction | the same (no decays needed)           |

Rivet's own routines never rebuild π⁰ from photons: the 347 bundled π⁰ analyses all take the π⁰ from the event record. Direct- and prompt-photon analyses decide by ancestry. Both need the decay history.

## The pages

| page                                                                                         | what                                                                                                                                                          |
| -------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [HepMC3 from the hadron files](https://jhputschke.github.io/js-contrib/rivet/hepmc/index.md) | `hadrons_to_hepmc3.py`: options, what an event holds, statuses, pT-hat windows and cross sections, the decay level, the checker                               |
| [Rivet analysis examples](https://jhputschke.github.io/js-contrib/rivet/rivet/index.md)      | Rivet in a conda environment, the examples in `rivet_ana`, merging windows, centrality, the Au+Au RAA with hole subtraction, the π⁰ and photon checks, limits |

The examples, with a README covering everything here, are in [`rivet_ana`](https://github.com/jhputschke/js-analysis/tree/main/rivet_ana) of js-analysis.
