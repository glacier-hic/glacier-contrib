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

Three steps: run one event, look at it with the `jetscape` package, then take the analyses
from [js-analysis](https://github.com/jhputschke/js-analysis). The simulation needs the
production container or the Mac wheel (or a [source build](run/first-event.md)); the analysis
runs in any of the setups.

**1. Run one O+O event** through the whole chain: 3D MC-Glauber, Pythia with initial-state
radiation, MUSIC on the GPU, Matter, iColored and iSS.

=== "Linux + NVIDIA GPU (container)"

    ```bash
    docker pull jhputschke/xscape-prod:cu126-v1.9
    mkdir -p work
    docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD/work:/work" -w /work \
      jhputschke/xscape-prod:cu126-v1.9 bash -c \
      'xscape-examples /work/examples && cd /work/examples/pythonic &&
       python oo_workflow.py --events 1 --outdir /work/out_oo'
    ```

    The hadron files are written to `./work/out_oo/`. Other CUDA versions, Apptainer and
    Jupyter are covered in [Production container](install/container.md).

=== "Mac, Apple Silicon (wheel)"

    ```bash
    curl -LsSf https://raw.githubusercontent.com/jhputschke/xscape-macos/main/install.sh | sh
    source ~/.venvs/xscape-1.9/bin/activate                # the line the script printed
    xscape-examples ~/xscape/examples
    cd ~/xscape/examples/pythonic && python oo_workflow.py --events 1 --outdir ~/xscape/out_oo
    ```

    The script installs uv, the environment of the latest release, and the LBT tables, then
    runs the self-test. The event then runs on the Mac's GPU in under a minute. See
    [Mac (xscape wheel)](install/mac.md).

    ??? note "The same by hand"

        ```bash
        curl -LsSf https://astral.sh/uv/install.sh | sh        # once; then open a new Terminal
        VER=1.9                                                # latest: github.com/jhputschke/xscape-macos/releases
        mkdir -p ~/xscape && cd ~/xscape
        curl -LO https://github.com/jhputschke/xscape-macos/releases/download/v$VER/xscape-$VER-cp313.lock.txt
        uv venv --managed-python ~/.venvs/xscape-$VER --python 3.13
        source ~/.venvs/xscape-$VER/bin/activate
        uv pip sync xscape-$VER-cp313.lock.txt
        xscape-fetch-data lbt                                  # the LBT tables (240 MB download)
        xscape-selftest                                        # checks the environment
        xscape-examples ~/xscape/examples
        cd ~/xscape/examples/pythonic && python oo_workflow.py --events 1 --outdir ~/xscape/out_oo
        ```

**2. Look at it.** The event's two hadron files, the medium's (bulk) and the jet's, are read
by the `jetscape` package, which every setup has. Save this as `look.py` next to `out_oo/`
(in `work/` for the container, in `~/xscape/` on the Mac):

```python
import awkward as ak
import jetscape as js

bulk = js.HadronArray.from_h5("out_oo/oo_workflow_hadrons_bulk_bg.h5")   # the medium's hadrons
jet = js.HadronArray.from_h5("out_oo/oo_workflow_hadrons_jet_frag.h5")   # the jet's hadrons
print(bulk, "|", jet)
print("pT-hat:", jet.info["units"]["pthat"])                    # the event record

b = bulk.to_awkward(by_unit=True)                               # events x oversamples x hadrons
ch = b[js.select(b, "charged")]
mid = ch[abs(ch.eta) < 0.5]
print("dN_ch/deta at |eta| < 0.5:", ak.mean(ak.num(mid, axis=2)))       # mean over the oversamples
print("<pT> of those [GeV]:", ak.mean(mid.pt))
```

and run it: `docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/work:/work" -w /work
jhputschke/xscape-prod:cu126-v1.9 python look.py` (container), `cd ~/xscape && python look.py`
(Mac). One event on a GB10 (v1.9) gave:

```text
HadronArray(7819 hadrons in 20 samples) | HadronArray(87 hadrons in 1 samples)
pT-hat: [20.63180061]
dN_ch/deta at |eta| < 0.5: 22.0
<pT> of those [GeV]: 0.4094195972789418
```

Another GPU gives slightly different numbers. The 20 oversamples of the bulk share one fluid:
average over them, they are not independent collisions. More on this event, its files and the
`xscape-run` route without Python: [Your first event](run/first-event.md).

**3. The analyses.** The physics analyses (R<sub>AA</sub>, the jet wake, Z+jet, bulk and flow,
O+O, Pb+Pb, the ROOT readers and the Rivet analyses) live in their own repository,
[js-analysis](https://github.com/jhputschke/js-analysis). They only read production files, so
they run in any setup; work from a clone of it:

=== "Mac (wheel)"

    ```bash
    git clone https://github.com/jhputschke/js-analysis.git ~/xscape/js-analysis
    source ~/.venvs/xscape-1.9/bin/activate                # has everything the analyses need
    cd ~/xscape/js-analysis
    ```

=== "Container"

    ```bash
    git clone https://github.com/jhputschke/js-analysis.git work/js-analysis
    docker run --rm -it --user "$(id -u):$(id -g)" -v "$PWD/work:/work" -w /work/js-analysis \
      jhputschke/xscape-prod:cu126-v1.9 bash               # no --gpus needed to analyse
    ```

=== "Any computer (analysis only)"

    ```bash
    git clone https://github.com/jhputschke/js-analysis.git && cd js-analysis
    env/setup_analysis_env.sh                              # venv in ~/.venvs/js_analysis
    source ~/.venvs/js_analysis/bin/activate
    python env/check_env.py                                # checks the environment
    ```

    No GPU and no X-SCAPE build: only what reading and analysing the files needs, including
    files on the OSDF. See [Analysis environment](install/analysis-env.md).

Productions to analyse without running one: [Data on the OSDF](run/osdf.md). An analysis of
your own is a short script on the same building blocks the analyses use (reading at a decay
level, kinematics, jets with the medium's holes subtracted, p&#770;<sub>T</sub> windows and
their errors): [Writing an analysis](analysis/writing.md).

From there, the site follows the order you work in:

1. **[Install](install/index.md):** choose one of the four setups.
2. **[Run](run/index.md):** start with [your first event](run/first-event.md), then run the
   productions: [Au+Au with jets](run/auau-jet.md), [O+O with initial-state radiation](run/oo-isr.md),
   [Z+jet in Pb+Pb](run/zjet-other.md), and [at scale on clusters](run/clusters.md).
3. **[Analyse](analysis/index.md)** with the analyses of
   [js-analysis](https://github.com/jhputschke/js-analysis) or [your own](analysis/writing.md):
   [hadrons](analysis/hadrons.md),
   [jets with FastJet](analysis/jets.md), [hydro and hadrons together](analysis/hydro-hadrons.md)
   (the jet wake), [O+O](analysis/oo.md), and [ROOT](analysis/root.md). The physics analysis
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
  JS --> PROD["productions<br/>Au+Au · O+O · Z+jet"]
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
