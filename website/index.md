---
hide:
  - navigation
---

# js-contrib

**GPU-accelerated X-SCAPE heavy-ion simulations, driven from Python, with the data out in the open.**

js-contrib is the contrib package of the [JETSCAPE](https://github.com/JETSCAPE/JETSCAPE) /
[X-SCAPE](https://github.com/JETSCAPE/X-SCAPE) event generator, much like
[fastjet-contrib](https://fastjet.hepforge.org/contrib/) is for FastJet. It takes the full
multistage simulation (3+1D viscous hydrodynamics, MATTER + LBT jets with the medium
response, Cooper–Frye particlization and hadronization) and makes it fast enough, scriptable
enough and portable enough to produce large event samples. Those samples are used for physics
analyses and as training data for machine-learned surrogates.

js-contrib is the side that **produces the files**: the simulation, the productions and their
campaigns, and the readers and converters for what they write. The **analyses of those files**
live in their own repository, [js-analysis](https://github.com/jhputschke/js-analysis): the
physics analyses (R<sub>AA</sub>, the jet wake, Z+jet, bulk and flow, Pb+Pb), their
notebooks, the ROOT readers and the Rivet analyses, as worked examples of how to use the output.
Both work in every setup; see [the two folders](install/index.md#two-folders-of-yours-the-examples-and-the-analyses)
and [Writing an analysis](analysis/writing.md).

![A Pb+Pb Z+jet event at t = 3 fm/c: the medium without the jet's deposit, with it, and the wake](assets/img/zjet_wake_event1_t3.jpg)

*A Pb+Pb Z+jet event at 5.02 TeV, 3 fm/c after the collision: the medium without the jet's
deposit, with it, and the difference, the jet's wake. The Z (white arrow, its muons in green)
recoils against the parton shower. Drawn by `wake_pyvista.py` from the
[example on the OSDF](python/visualization.md#example-data-a-pbpb-zjet-event-on-the-osdf).*

<div class="grid cards" markdown>

-   :material-expansion-card-variant:{ .lg .middle } **GPU acceleration**

    ---

    MUSIC hydro runs on the GPU: CUDA on NVIDIA cards, Metal on Apple Silicon. Several jobs
    share one GPU, so a single workstation produces thousands of Au+Au events with jets per hour.

    [:octicons-arrow-right-24: GPU acceleration](about/gpu.md)

-   :material-language-python:{ .lg .middle } **Python and PyTorch**

    ---

    The whole framework is available in Python. You can run events, read results as numpy
    or awkward arrays, write your own modules in Python, and put a live PyTorch FNO in place
    of the hydro.

    [:octicons-arrow-right-24: Python and ML](about/python-ml.md)

-   :material-package-variant-closed:{ .lg .middle } **Runs anywhere**

    ---

    Choose a production container (Docker or Apptainer, NVIDIA GPUs), a native Mac wheel
    (Metal), a lightweight analysis environment, or a full source build in conda.

    [:octicons-arrow-right-24: Choose your setup](install/index.md)

-   :material-database-arrow-down:{ .lg .middle } **Open data on the OSDF**

    ---

    Productions are shared on the Open Science Data Federation and can be read without an
    account, either by downloading them or by opening them in place over `osdf://`.

    [:octicons-arrow-right-24: Data on the OSDF](run/osdf.md)

</div>

## From zero to an analysed event

Each block below goes line by line from nothing to an analysed event: the software, a clone of
[js-analysis](https://github.com/jhputschke/js-analysis) (where the analyses live), one central
(0–10 %) Au+Au event at 200 GeV with a jet through the whole chain, and its analysis with
js-analysis's `analysis/tutorials/first_event.py`. The chain is the
[one-stage Au+Au production](run/auau-one-stage.md) with JETSCAPE's AA22 settings, the one
[validated against RHIC data](analysis/auau-rhic.md): 3D MC-Glauber, Pythia, 3+1D MUSIC on the
GPU, MATTER + LBT with recoils and holes in that medium, Colorless hadronization of the jet and
iSS for the medium's hadrons.

=== "Linux + NVIDIA GPU (container)"

    ```bash
    docker pull jhputschke/xscape-prod:cu126-v1.9
    mkdir -p work
    git clone https://github.com/jhputschke/js-analysis.git work/js-analysis   # the analyses (once)
    # one Au+Au event with a jet on the GPU: the examples copied to work/examples, the hadron files to work/out_auau
    docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD/work:/work" -w /work \
      jhputschke/xscape-prod:cu126-v1.9 bash -c \
      'test -d /work/examples || xscape-examples /work/examples; cd /work/examples/prod_AuAu_0_10_jet &&
       python run_prod_jet_single.py --events 1 --seed 1 --user-xml ../config/AuAu_JS_tune_AA22_3d.xml \
         --pthat-min 30 --pthat-max 40 --parton-ymax 1 --outdir /work/out_auau'
    # its analysis, from the js-analysis clone (no GPU needed)
    docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/work:/work" -w /work/js-analysis \
      jhputschke/xscape-prod:cu126-v1.9 python analysis/tutorials/first_event.py /work/out_auau
    ```

    Everything lands in `./work/`, which the container sees as `/work`: the examples, the
    js-analysis clone and the event's hadron files. Other CUDA versions, Apptainer and Jupyter:
    [Production container](install/container.md).

=== "Mac, Apple Silicon (wheel)"

    ```bash
    curl -LsSf https://raw.githubusercontent.com/jhputschke/xscape-macos/main/install.sh | sh
    source ~/.venvs/xscape-1.9/bin/activate
    git clone https://github.com/jhputschke/js-analysis.git ~/xscape/js-analysis
    xscape-examples ~/xscape/examples
    cd ~/xscape/examples/prod_AuAu_0_10_jet && python run_prod_jet_single.py --events 1 --seed 1 --user-xml ../config/AuAu_JS_tune_AA22_3d.xml --pthat-min 30 --pthat-max 40 --parton-ymax 1 --outdir ~/xscape/out_auau
    cd ~/xscape/js-analysis && python analysis/tutorials/first_event.py ~/xscape/out_auau
    ```

    The script installs uv, the environment of the latest release and the LBT tables (LBT is part
    of the energy loss), runs the self-test and prints the `source` line; the clone of the analyses
    is needed once; MUSIC runs on the Mac's GPU (Metal). These lines have no comments on purpose: zsh, the Mac's shell, hands a pasted `# ...` on to the command ([Mac: pasting commands](install/mac.md#pasting-commands-into-the-terminal-zsh)). `git` comes with the
    Command Line Tools, which macOS offers to install the first time; without them, download
    js-analysis instead ([Mac, step 6](install/mac.md#step-6-get-the-analyses-js-analysis-and-analyse-the-event)).

    ??? note "The installation by hand"

        ```bash
        curl -LsSf https://astral.sh/uv/install.sh | sh
        ```

        Then, in a new Terminal window (so that `uv` is found); `VER` is the latest release on
        [the Releases page](https://github.com/jhputschke/xscape-macos/releases), `xscape-fetch-data lbt`
        fetches the LBT tables (240 MB) and `xscape-selftest` checks the environment:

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

=== "Source build"

    ```bash
    cd X-SCAPE
    conda activate js_fno
    git clone https://github.com/jhputschke/js-analysis.git ~/js-analysis
    (cd external_packages/js-contrib/contribs/PyJetscape/example/prod_AuAu_0_10_jet &&
     python run_prod_jet_single.py --events 1 --seed 1 --user-xml ../config/AuAu_JS_tune_AA22_3d.xml \
       --pthat-min 30 --pthat-max 40 --parton-ymax 1 --outdir ~/xscape/out_auau)
    source ~/js-analysis/env/use_tree.sh "$PWD"
    cd ~/js-analysis && python analysis/tutorials/first_event.py ~/xscape/out_auau
    ```

    In your built X-SCAPE tree, in its conda environment; the clone is needed once, and
    `use_tree.sh` points js-analysis at this tree. Building the tree: [Source build](install/source.md).

=== "Any computer (analysis only)"

    ```bash
    git clone https://github.com/jhputschke/js-analysis.git && cd js-analysis
    env/setup_analysis_env.sh
    source ~/.venvs/js_analysis/bin/activate
    python env/check_env.py
    python analysis/tutorials/first_event.py /path/to/out_auau
    ```

    `setup_analysis_env.sh` makes the venv `~/.venvs/js_analysis`, `check_env.py` checks it, and
    `/path/to/out_auau` is an event run elsewhere. No GPU and no X-SCAPE build: only what reading and analysing the files needs, including
    files on the [OSDF](run/osdf.md). See [Analysis environment](install/analysis-env.md).

The driver picks p̂<sub>T</sub> between 30 and 40 GeV and regenerates the hard process until its
leading parton is at |y| < 1; `--seed 1` makes the file stem `single_jet_seed0001`. In the
container on a GB10 the event took 6 s, 16 s with the start-up. `first_event.py` finds the files in the directory and
prints the event's record, the charged-hadron multiplicity and mean p<sub>T</sub> of the medium,
and the jets of the jet's hadrons, with the hadrons of the medium's holes subtracted inside each
jet. One event on a GB10 (`cu130-v1.9`, 2026-12-08) gave:

```text
HadronArray(9131 hadrons in 1 samples) | HadronArray(267 hadrons in 1 samples)
event 0: pT-hat 30.3 GeV, b 4.23 fm, N_part 284, N_coll 852
medium: dN_ch/deta at |eta| < 0.5 = 566.0 (one sample)
medium: <pT> of those = 0.578 GeV
jet hadrons, sample 0: 3 anti-kT R=0.4 jets above 5 GeV, leading pT 20.5 GeV, 19.7 GeV after subtracting the holes' hadrons (76 in the event) at eta 1.10
```

Another GPU gives slightly different numbers. The script is a short one on js-contrib's readers
(`HadronArray`, `select`, `jetscape.jets`): read it, copy it, change it. An analysis of your
own builds on the same blocks, the analyses of js-analysis (R<sub>AA</sub>, the jet wake, Z+jet,
bulk and flow, Pb+Pb, ROOT, Rivet) on productions: [Writing an analysis](analysis/writing.md),
[Analyse](analysis/index.md). More on this event and its files:
[Your first event](run/first-event.md); productions to analyse without running one:
[Data on the OSDF](run/osdf.md).

From there, the site follows the order you work in:

1. **[Install](install/index.md):** choose one of the four setups.
2. **[Run](run/index.md):** start with [your first event](run/first-event.md), then run the
   productions: [Au+Au with jets in one stage](run/auau-one-stage.md), the
   [two-stage production with the jet's wake](run/auau-jet.md),
   [Z+jet in Pb+Pb](run/zjet-other.md), and [at scale on clusters](run/clusters.md).
3. **[Analyse](analysis/index.md)** with the analyses of
   [js-analysis](https://github.com/jhputschke/js-analysis) or [your own](analysis/writing.md):
   [hadrons](analysis/hadrons.md),
   [jets with FastJet](analysis/jets.md), [hydro and hadrons together](analysis/hydro-hadrons.md)
   (the jet wake), the [Au+Au R<sub>AA</sub> validation](analysis/auau-rhic.md), and
   [ROOT](analysis/root.md). The physics analysis
   scripts are work in progress and need further vetting: examples of how to use the outputs,
   not validated results.
4. **[Extend in Python](python/index.md):** the [Pythonic interface](python/pythonic.md),
   [your own modules](python/modules.md), and the [live PyTorch FNO hydro](python/fno.md).
5. **[Rivet / HepMC](rivet/index.md):** the hadron files as [HepMC3 files](rivet/hepmc.md) with
   the full decay history, analysed with [Rivet](rivet/rivet.md) in a conda environment of its
   own (from v1.8).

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
  JS --> PROD["productions<br/>Au+Au · Pb+Pb · Z+jet"]
  PROD --> H5[("HDF5 / ROOT files")]
  H5 --> OSDF[("OSDF<br/>osdf:///fno4hic")]
  H5 --> ANA["analysis<br/>numpy · awkward · FastJet · ROOT"]
  OSDF --> ANA
  H5 --> HM["HepMC3 files<br/>with decay history"]
  OSDF --> HM
  HM --> RIV["Rivet<br/>(own conda env)"]
```

The physics behind each box is explained in [The physics](about/physics.md). If you use these
simulations in a publication, cite the papers listed in
[Publications and citing](about/references.md).

!!! info "Status"
    js-contrib follows the X-SCAPE `contrib` branch and MUSIC4GPU `XSCAPE`. The current release
    is **v1.9**. From 1.5 on, the Mac wheel, the `pyjetscape` package and the production
    container images all carry js-contrib's release number: the images are tagged by CUDA
    version (`cu126`, `cu130`, `cu124`) and, per release, `cu126-v1.9` etc. See
    [Contribs and repositories](reference/contribs.md) for the full list of components.

    - **v1.9** gives the same production outputs as v1.8 (checked file by file). The analyses
      moved to their own repository, [js-analysis](https://github.com/jhputschke/js-analysis);
      their building blocks and the drivers' shared code are in the `jetscape` package
      ([Writing an analysis](analysis/writing.md)); the campaign runner behind `run_jobs.sh` is
      `jetscape.jobs` (also the command `xscape-run-jobs`), with a dry run; every driver checks
      `--xml-set` the same way.
    - **v1.8:** the decay levels, productions stored at the base level and decayed when read,
      with the decay history ([Run](run/index.md) and [Analyse](analysis/index.md), the boxes at
      the top), and the [Rivet / HepMC](rivet/index.md) route.
    - **v1.7:** the 2+1D chain (TRENTo + free streaming + 2+1D MUSIC, with free streaming and the
      strings' source optionally on the GPU), the energy loss starting at `<Eloss><tStart>`
      (0.6 fm/c in the A+A configs), the faster iSS.

    All changes: [Changes](reference/changes.md) and the
    [v1.9 release notes](https://github.com/jhputschke/js-contrib/blob/main/docs/RELEASE_v1.9.md).
