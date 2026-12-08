# js-contrib

**GPU-accelerated X-SCAPE heavy-ion simulations, driven from Python, with the data out in the open.**

js-contrib is the contrib package of the [JETSCAPE](https://github.com/JETSCAPE/JETSCAPE) / [X-SCAPE](https://github.com/JETSCAPE/X-SCAPE) event generator, much like [fastjet-contrib](https://fastjet.hepforge.org/contrib/) is for FastJet. It takes the full multistage simulation (3+1D viscous hydrodynamics, MATTER + LBT jets with the medium response, Cooper–Frye particlization and hadronization) and makes it fast enough, scriptable enough and portable enough to produce large event samples. Those samples are used for physics analyses and as training data for machine-learned surrogates.

js-contrib is the side that **produces the files**: the simulation, the productions and their campaigns, and the readers and converters for what they write. The **analyses of those files** live in their own repository, [js-analysis](https://github.com/jhputschke/js-analysis): the physics analyses (RAA, the jet wake, Z+jet, bulk and flow, O+O, Pb+Pb), their notebooks, the ROOT readers and the Rivet analyses, as worked examples of how to use the output. Both work in every setup; see [the two folders](https://jhputschke.github.io/js-contrib/install/#two-folders-of-yours-the-examples-and-the-analyses) and [Writing an analysis](https://jhputschke.github.io/js-contrib/analysis/writing/index.md).

*A Pb+Pb Z+jet event at 5.02 TeV, 3 fm/c after the collision: the medium without the jet's deposit, with it, and the difference, the jet's wake. The Z (white arrow, its muons in green) recoils against the parton shower. Drawn by `wake_pyvista.py` from the [example on the OSDF](https://jhputschke.github.io/js-contrib/python/visualization/#example-data-a-pbpb-zjet-event-on-the-osdf).*

- **GPU acceleration**

  ______________________________________________________________________

  MUSIC hydro runs on the GPU: CUDA on NVIDIA cards, Metal on Apple Silicon. Several jobs share one GPU, so a single workstation produces thousands of Au+Au events with jets per hour.

  [GPU acceleration](https://jhputschke.github.io/js-contrib/about/gpu/index.md)

- **Python and PyTorch**

  ______________________________________________________________________

  The whole framework is available in Python. You can run events, read results as numpy or awkward arrays, write your own modules in Python, and put a live PyTorch FNO in place of the hydro.

  [Python and ML](https://jhputschke.github.io/js-contrib/about/python-ml/index.md)

- **Runs anywhere**

  ______________________________________________________________________

  Choose a production container (Docker or Apptainer, NVIDIA GPUs), a native Mac wheel (Metal), a lightweight analysis environment, or a full source build in conda.

  [Choose your setup](https://jhputschke.github.io/js-contrib/install/index.md)

- **Open data on the OSDF**

  ______________________________________________________________________

  Productions are shared on the Open Science Data Federation and can be read without an account, either by downloading them or by opening them in place over `osdf://`.

  [Data on the OSDF](https://jhputschke.github.io/js-contrib/run/osdf/index.md)

## From zero to an analysed event

Each block below goes line by line from nothing to an analysed event: the software, a clone of [js-analysis](https://github.com/jhputschke/js-analysis) (where the analyses live), one O+O event through the whole chain (3D MC-Glauber, Pythia with initial-state radiation, MUSIC on the GPU, Matter, iColored and iSS), and its analysis with js-analysis's `analysis/tutorials/first_event.py`.

**Linux + NVIDIA GPU (container):**

```bash
docker pull jhputschke/xscape-prod:cu126-v1.9
mkdir -p work
git clone https://github.com/jhputschke/js-analysis.git work/js-analysis   # the analyses (once)
# one O+O event on the GPU: the examples copied to work/examples, the hadron files to work/out_oo
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD/work:/work" -w /work \
  jhputschke/xscape-prod:cu126-v1.9 bash -c \
  'test -d /work/examples || xscape-examples /work/examples; cd /work/examples/pythonic &&
   python oo_workflow.py --events 1 --outdir /work/out_oo'
# its analysis, from the js-analysis clone (no GPU needed)
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/work:/work" -w /work/js-analysis \
  jhputschke/xscape-prod:cu126-v1.9 python analysis/tutorials/first_event.py /work/out_oo
```

Everything lands in `./work/`, which the container sees as `/work`: the examples, the js-analysis clone and the event's hadron files. Other CUDA versions, Apptainer and Jupyter: [Production container](https://jhputschke.github.io/js-contrib/install/container/index.md).

**Mac, Apple Silicon (wheel):**

```bash
curl -LsSf https://raw.githubusercontent.com/jhputschke/xscape-macos/main/install.sh | sh
source ~/.venvs/xscape-1.9/bin/activate
git clone https://github.com/jhputschke/js-analysis.git ~/xscape/js-analysis
xscape-examples ~/xscape/examples
cd ~/xscape/examples/pythonic && python oo_workflow.py --events 1 --outdir ~/xscape/out_oo
cd ~/xscape/js-analysis && python analysis/tutorials/first_event.py ~/xscape/out_oo
```

The script installs uv, the environment of the latest release and the LBT tables, runs the self-test and prints the `source` line; the clone of the analyses is needed once; the event runs on the Mac's GPU in under a minute. These lines have no comments on purpose: zsh, the Mac's shell, hands a pasted `# ...` on to the command ([Mac: pasting commands](https://jhputschke.github.io/js-contrib/install/mac/#pasting-commands-into-the-terminal-zsh)). `git` comes with the Command Line Tools, which macOS offers to install the first time; without them, download js-analysis instead ([Mac, step 6](https://jhputschke.github.io/js-contrib/install/mac/#step-6-get-the-analyses-js-analysis-and-analyse-the-event)).

The installation by hand

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then, in a new Terminal window (so that `uv` is found); `VER` is the latest release on [the Releases page](https://github.com/jhputschke/xscape-macos/releases), `xscape-fetch-data lbt` fetches the LBT tables (240 MB) and `xscape-selftest` checks the environment:

```bash
VER=1.9
mkdir -p ~/xscape && cd ~/xscape
curl -LO https://github.com/jhputschke/xscape-macos/releases/download/v$VER/xscape-$VER-cp313.lock.txt
uv venv --managed-python ~/.venvs/xscape-$VER --python 3.13
source ~/.venvs/xscape-$VER/bin/activate
uv pip sync xscape-$VER-cp313.lock.txt
xscape-fetch-data lbt
xscape-selftest
```

Then the last four lines of the block above.

**Source build:**

```bash
cd X-SCAPE                                             # your built tree (Source build)
conda activate js_fno
git clone https://github.com/jhputschke/js-analysis.git ~/js-analysis   # the analyses (once)
(cd external_packages/js-contrib/contribs/PyJetscape/example/pythonic &&
 python oo_workflow.py --events 1 --outdir ~/out_oo)
source ~/js-analysis/env/use_tree.sh "$PWD"            # js-analysis on this tree
cd ~/js-analysis && python analysis/tutorials/first_event.py ~/out_oo
```

Building the tree: [Source build](https://jhputschke.github.io/js-contrib/install/source/index.md).

**Any computer (analysis only):**

```bash
git clone https://github.com/jhputschke/js-analysis.git && cd js-analysis
env/setup_analysis_env.sh                              # venv in ~/.venvs/js_analysis
source ~/.venvs/js_analysis/bin/activate
python env/check_env.py                                # checks the environment
python analysis/tutorials/first_event.py /path/to/out_oo   # an event run elsewhere
```

No GPU and no X-SCAPE build: only what reading and analysing the files needs, including files on the [OSDF](https://jhputschke.github.io/js-contrib/run/osdf/index.md). See [Analysis environment](https://jhputschke.github.io/js-contrib/install/analysis-env/index.md).

`first_event.py` prints the event's record, the charged-hadron multiplicity and mean pT of the medium, and the jets of the jet's hadrons. One event on a GB10 (v1.9) gave:

```text
HadronArray(7819 hadrons in 20 samples) | HadronArray(87 hadrons in 1 samples)
event 0: pT-hat 20.6 GeV, b 1.88 fm, N_part 24, N_coll 26
medium: dN_ch/deta at |eta| < 0.5 = 22.0 (mean over 20 oversamples; they share one fluid)
medium: <pT> of those = 0.409 GeV
jet hadrons, sample 0: 2 anti-kT R=0.4 jets above 5 GeV, leading pT 15.2 GeV at eta 0.24
```

Another GPU gives slightly different numbers. The script is a short one on js-contrib's readers (`HadronArray`, `select`, `jetscape.jets`): read it, copy it, change it. An analysis of your own builds on the same blocks, the analyses of js-analysis (RAA, the jet wake, Z+jet, bulk and flow, O+O, Pb+Pb, ROOT, Rivet) on productions: [Writing an analysis](https://jhputschke.github.io/js-contrib/analysis/writing/index.md), [Analyse](https://jhputschke.github.io/js-contrib/analysis/index.md). More on this event and its files: [Your first event](https://jhputschke.github.io/js-contrib/run/first-event/index.md); productions to analyse without running one: [Data on the OSDF](https://jhputschke.github.io/js-contrib/run/osdf/index.md).

From there, the site follows the order you work in:

1. **[Install](https://jhputschke.github.io/js-contrib/install/index.md):** choose one of the four setups.
1. **[Run](https://jhputschke.github.io/js-contrib/run/index.md):** start with [your first event](https://jhputschke.github.io/js-contrib/run/first-event/index.md), then run the productions: [Au+Au with jets](https://jhputschke.github.io/js-contrib/run/auau-jet/index.md), [O+O with initial-state radiation](https://jhputschke.github.io/js-contrib/run/oo-isr/index.md), [Z+jet in Pb+Pb](https://jhputschke.github.io/js-contrib/run/zjet-other/index.md), and [at scale on clusters](https://jhputschke.github.io/js-contrib/run/clusters/index.md).
1. **[Analyse](https://jhputschke.github.io/js-contrib/analysis/index.md)** with the analyses of [js-analysis](https://github.com/jhputschke/js-analysis) or [your own](https://jhputschke.github.io/js-contrib/analysis/writing/index.md): [hadrons](https://jhputschke.github.io/js-contrib/analysis/hadrons/index.md), [jets with FastJet](https://jhputschke.github.io/js-contrib/analysis/jets/index.md), [hydro and hadrons together](https://jhputschke.github.io/js-contrib/analysis/hydro-hadrons/index.md) (the jet wake), [O+O](https://jhputschke.github.io/js-contrib/analysis/oo/index.md), and [ROOT](https://jhputschke.github.io/js-contrib/analysis/root/index.md). The physics analysis scripts are work in progress and need further vetting: examples of how to use the outputs, not validated results.
1. **[Extend in Python](https://jhputschke.github.io/js-contrib/python/index.md):** the [Pythonic interface](https://jhputschke.github.io/js-contrib/python/pythonic/index.md), [your own modules](https://jhputschke.github.io/js-contrib/python/modules/index.md), and the [live PyTorch FNO hydro](https://jhputschke.github.io/js-contrib/python/fno/index.md).
1. **[Rivet / HepMC](https://jhputschke.github.io/js-contrib/rivet/index.md):** the hadron files as [HepMC3 files](https://jhputschke.github.io/js-contrib/rivet/hepmc/index.md) with the full decay history, analysed with [Rivet](https://jhputschke.github.io/js-contrib/rivet/rivet/index.md) in a conda environment of its own (from v1.8).

## What is in the box

```mermaid
%%{init: {"flowchart": {"subGraphTitleMargin": {"top": 6, "bottom": 22}}}}%%
flowchart TB
  subgraph engine["Simulation engine (C++)"]
    direction TB
    XS["X-SCAPE<br/>framework"] --- M4G["MUSIC4GPU<br/>CUDA / Metal"]
    XS --- ISS["iSS<br/>Cooper–Frye"]
    XS --- GLB["3D MC-Glauber"]
    XS --- JET["MATTER + LBT<br/>+ liquefier"]
  end
  subgraph py["Python (js-contrib)"]
    direction TB
    CORE["pyjetscape_core<br/>bindings"] --> JS["jetscape package<br/>Pythonic layer"]
    JS --> MOD["your Python modules<br/>PyFNOHydro (PyTorch)"]
  end
  engine --> CORE
  JS --> PROD["productions<br/>Au+Au · O+O · Z+jet"]
  PROD --> H5[("HDF5 / ROOT files")]
  H5 --> OSDF[("OSDF<br/>osdf:///fno4hic")]
  H5 --> ANA["analysis<br/>numpy · awkward · FastJet · ROOT"]
  OSDF --> ANA
  H5 --> HM["HepMC3 files<br/>with decay history"]
  OSDF --> HM
  HM --> RIV["Rivet<br/>(own conda env)"]
```

The physics behind each box is explained in [The physics](https://jhputschke.github.io/js-contrib/about/physics/index.md). If you use these simulations in a publication, cite the papers listed in [Publications and citing](https://jhputschke.github.io/js-contrib/about/references/index.md).

Status

js-contrib follows the X-SCAPE `contrib` branch and MUSIC4GPU `XSCAPE`. The current release is **v1.9**. From 1.5 on, the Mac wheel, the `pyjetscape` package and the production container images all carry js-contrib's release number: the images are tagged by CUDA version (`cu126`, `cu130`, `cu124`) and, per release, `cu126-v1.9` etc. See [Contribs and repositories](https://jhputschke.github.io/js-contrib/reference/contribs/index.md) for the full list of components.

- **v1.9** gives the same production outputs as v1.8 (checked file by file). The analyses moved to their own repository, [js-analysis](https://github.com/jhputschke/js-analysis); their building blocks and the drivers' shared code are in the `jetscape` package ([Writing an analysis](https://jhputschke.github.io/js-contrib/analysis/writing/index.md)); the campaign runner behind `run_jobs.sh` is `jetscape.jobs` (also the command `xscape-run-jobs`), with a dry run; every driver checks `--xml-set` the same way.
- **v1.8:** the decay levels, productions stored at the base level and decayed when read, with the decay history ([Run](https://jhputschke.github.io/js-contrib/run/index.md) and [Analyse](https://jhputschke.github.io/js-contrib/analysis/index.md), the boxes at the top), and the [Rivet / HepMC](https://jhputschke.github.io/js-contrib/rivet/index.md) route.
- **v1.7:** the 2+1D chain (TRENTo + free streaming + 2+1D MUSIC, with free streaming and the strings' source optionally on the GPU), the energy loss starting at `<Eloss><tStart>` (0.6 fm/c in the A+A configs), the faster iSS.

All changes: [Changes](https://jhputschke.github.io/js-contrib/reference/changes/index.md) and the [v1.9 release notes](https://github.com/jhputschke/js-contrib/blob/main/docs/RELEASE_v1.9.md).
