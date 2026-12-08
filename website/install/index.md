# Choose your setup

There are four ways to get js-contrib running. Two of them come ready-made, with X-SCAPE,
MUSIC4GPU, iSS, 3dMCGlauber and the Python bindings already compiled: the **production
container** for Linux machines with an NVIDIA GPU, and the **xscape wheel** for Apple Silicon
Macs. The third, the **analysis environment**, only reads and analyses the files a production
writes, on any computer. The fourth, the **source build**, is for changing the code itself.
Pick by your hardware and by what you want to do; you can have more than one side by side.

## Which one?

```mermaid
flowchart TD
    A[What do you want to do?] -->|change C++ code, the bindings<br/>or the jetscape package,<br/>FnoHydro with LibTorch, ROOT output| S[Source build<br/>js_fno conda env]
    A -->|run simulations,<br/>your own scripts and notebooks| B{Which machine?}
    A -->|only read and analyse<br/>production files| N[Analysis environment<br/>Python venv]
    B -->|Linux with an NVIDIA GPU,<br/>an HPC cluster| C[Production container<br/>Docker / Apptainer]
    B -->|Apple Silicon Mac,<br/>macOS 26 or later| M[xscape wheel<br/>installed with uv]
    B -->|no supported GPU| N
```

| | Production container | xscape wheel | Analysis environment | Source build |
|---|---|---|---|---|
| **runs on** | Linux with an NVIDIA GPU (Docker); HPC clusters (Apptainer); without a GPU for analysis and hadronization | Apple Silicon Mac (M1 or later), macOS 26 or later | any computer with Python 3.10 or later | Linux (x86_64, aarch64), Apple Silicon Mac |
| **hydro on** | the NVIDIA GPU (CUDA) | the Mac's GPU (Metal) | no simulation | CUDA, Metal, or MUSIC on the CPU |
| **you need** | Docker with the NVIDIA Container Toolkit, or Apptainer | uv (one command) | Python 3.10 or later; the setup script of js-analysis, or one `pip install` | conda, compilers (the env brings them), CUDA toolkit or Xcode with its Metal toolchain |
| **productions** | yes | yes | no | yes |
| **your own scripts, notebooks, Python modules** | yes | yes | reading files only | yes |
| **analysis** (HDF5, uproot, FastJet, Jupyter) | yes | yes | yes | yes |
| **the analyses** ([js-analysis](https://github.com/jhputschke/js-analysis)) | clone on the host into the mounted folder, at `/work/js-analysis` | clone next to the examples, `~/xscape/js-analysis` | the clone the venv is made from | a clone, pointed at the tree with `env/use_tree.sh` |
| **ROOT / PyROOT** | no (uproot reads ROOT files) | no (uproot reads ROOT files) | optional, next to it | yes |
| **change C++, bindings, `jetscape`** | no | no | no | yes |
| **FNO hydro with PyTorch** | no PyTorch in the image | no PyTorch in the environment | no | yes |
| **page** | [Production container](container.md) | [Mac (xscape wheel)](mac.md) | [Analysis environment](analysis-env.md) | [Source build](source.md) |

!!! tip "Precompiled still means extensible"
    The container and the wheel come compiled, so they need no compiler. You can still write
    your own physics modules in Python (a hard process, energy loss, hadronization, an
    afterburner, a writer) and run them inside X-SCAPE's event loop next to the C++ modules:
    see [Writing modules in Python](../python/modules.md). Only changes to the C++ code, the
    bindings or the `jetscape` package itself need the source build.

## The four setups in one paragraph each

**[Production container](container.md)** (`jhputschke/xscape-prod`). One image holds X-SCAPE
with MUSIC on the GPU, iSS, 3dMCGlauber, Matter, LBT, iColored and Pythia, PyJetscape and its
Pythonic layer, and the analysis packages with JupyterLab. It runs the productions, your own
scripts and notebooks, and the analysis. The same image runs on CPU-only nodes for the second
(hadronization) stage and for analysis. It can't use a Mac's GPU: Docker on macOS runs
containers in a Linux VM without Metal.

**[xscape wheel](mac.md)** (Apple Silicon). The same software as the container, installed
natively from a lock file with uv, with MUSIC on the Mac's GPU through Metal. There is no
compiler, Xcode, Homebrew, conda or Docker to install. It has js-contrib's production tools
as commands (`xscape-prodwizard`, `xscape-jobmon`, `xscape-osdf`, ...) and pelicanfs. It does
not include ROOT, PyTorch, SMASH and a few other modules
([what runs with it](mac.md#what-runs-with-the-wheel)), and it can't rebuild X-SCAPE. Intel
Macs are not supported.

**[Analysis environment](analysis-env.md)**. A plain Python venv with the HDF5 readers,
uproot, awkward, FastJet, the notebooks and pelicanfs for files on the OSDF. It needs no GPU,
no X-SCAPE build and no conda. It can't run X-SCAPE, so no productions and no
re-hadronization. ROOT can be added next to it from conda.

!!! info "The analyses are in their own repository"
    The physics analyses (R<sub>AA</sub>, the jet wake, Z+jet, bulk and flow, O+O, Pb+Pb, the
    ROOT readers and the Rivet analyses) live in
    [js-analysis](https://github.com/jhputschke/js-analysis), split from js-contrib with their
    history. Whichever setup you use, clone it and run the analyses from the clone: the
    analysis venv, the Mac wheel and the production container all carry the analysis packages,
    and a source build points it at its tree
    ([Analysis environment](analysis-env.md#the-three-environments)).

**[Source build](source.md)** (the `js_fno` conda environment). X-SCAPE (branch `contrib`) and
its external packages built from source, with js-contrib in the tree. This is the setup for
changing C++ (X-SCAPE modules, MUSIC4GPU, iSS, 3dMCGlauber), the PyJetscape bindings or the
`jetscape` package, for the C++ FNO hydro (FnoHydro, through LibTorch), the live PyTorch FNO
hydro, and ROOT output. On Linux with an NVIDIA GPU, the dev container
`jhputschke/xscape-fno4d-dev` provides the same build environment.

!!! note "Keep them apart"
    The wheel and a source build can share a Mac, and the container and a source build can
    share a Linux machine. Use them in separate terminals: a source build sets `PYTHONPATH`,
    `XSCAPE` or `JETSCAPE_BUILD`, and those variables point the ready-made setups at the wrong
    tree.

## Two folders of yours: the examples and the analyses

Whichever setup you pick, you work in two folders, one for running and one for analysing. The
quick starts make both:

| | the examples | the analyses |
|---|---|---|
| comes from | js-contrib: installed with the image and the wheel, copied out with `xscape-examples` | [js-analysis](https://github.com/jhputschke/js-analysis), its own repository: `git clone` |
| where | container `work/examples` (`/work/examples` inside), Mac `~/xscape/examples`; source build: `external_packages/js-contrib/contribs/PyJetscape/example` of the tree | container `work/js-analysis` (`/work/js-analysis` inside), Mac `~/xscape/js-analysis`; analysis venv and source build: any clone |
| for | **running** X-SCAPE | **analysing** the files a run writes |
| holds | the production drivers (`prod_AuAu_0_10_jet/run_prod_jet.py`, ...) and `run_jobs.sh`, the user XMLs (`config/`), the Pythonic examples (`pythonic/oo_workflow.py`), Python modules (`python_modules/`) | the physics analyses (R<sub>AA</sub>, the jet wake, Z+jet, bulk and flow, O+O, Pb+Pb) and their notebooks, the ROOT readers, the Rivet analyses, `env/` (the analysis venv), `analysis/tutorials/first_event.py` |
| needs | X-SCAPE (container, wheel or source build), usually a GPU | only the `jetscape` readers: any setup, no GPU |

What links them is the `jetscape` package, which is part of the environment, not of either
folder: the examples run events with it, js-analysis reads their files with it. In the quick
start, `examples/pythonic/oo_workflow.py` writes the event to `out_oo/`, and
js-analysis's `analysis/tutorials/first_event.py` reads it from there.

- **Why a copy of the examples:** many of them write next to themselves (a production's
  `out/`, the seed registry, the notebooks' outputs), and you edit them (the XMLs, the scripts).
  In the image the tree is read-only; in the wheel the installed files belong to the
  environment, which an update replaces. Each release gets its own copy.
- **A few notebooks among the examples read outputs too** (`pythonic/oo_workflow.ipynb`,
  `oo_analysis.ipynb`, `prod_AuAu_0_10_jet/jet_wake.ipynb`, `prod_OO_isr/oo_isr_overview.ipynb`):
  each checks the run of its own example or production; the physics analyses are js-analysis's.

## Next steps

- Install one of the four setups: [container](container.md), [Mac](mac.md),
  [analysis environment](analysis-env.md), [source build](source.md).
- Clone [js-analysis](https://github.com/jhputschke/js-analysis) for the analyses: each page
  says where it goes in that setup ([container](container.md#7-the-analyses-js-analysis-and-analysis-without-a-gpu),
  [Mac](mac.md#step-6-get-the-analyses-js-analysis-and-analyse-the-event), [analysis environment](analysis-env.md#1-make-the-venv),
  [source build](source.md#7-the-analyses-js-analysis)).
- Then [run your first event](../run/first-event.md).
- Working with Claude Code or another AI assistant: [AI assistants](../reference/ai-assistants.md).
