# The contribs

glacier-contrib's contribs: modules and tools in their own repository that plug into
[GLACIER](https://github.com/glacier-hic/glacier) (X-SCAPE and its Python package `pyglacier`),
as [fastjet-contrib](https://fastjet.hepforge.org/contrib/) does for FastJet. GLACIER's manifest
pins this branch (`glacier`); `tools/glacier fetch` puts it into
`external/xscape/external_packages/js-contrib` of a glacier checkout. Up to v1.9 this folder also
held PyJetscape, which is GLACIER's `pyglacier` now; that state is the branch `main` and the tag
[`v1.9`](https://github.com/glacier-hic/glacier-contrib/tree/v1.9/contribs).

## Contribs at a glance

| Contrib | What it does | Language, build |
|---------|--------------|-----------------|
| [FastHydro](FastHydro/README.md) | MC-Glauber initial state and a fast 3+1D Milne finite-volume hydro solver as JETSCAPE modules, with the MATTER + LBT → CausalLiquefier jet-deposition workflow; paired background/jet evolutions on an identical initial condition. | Python (`fasthydro`, `fast_data`); PyTorch for the solver |
| [PyFNOHydro](PyFNOHydro/README.md) | A hydro module in Python backed by a PyTorch FNO: a live surrogate in place of MUSIC, and the FNO's tensor helpers. | Python (`pyfnohydro`) |
| [PyFnoHydro3d](PyFnoHydro3d/README.md) | A 3+1D hydro module whose evolution comes from a file (MUSIC's production files or glacier-ml-fno's FNO predictions), with the freeze-out surface built by X-SCAPE's SurfaceFinder: the hadronic validation of the 3+1D FNO, MUSIC and FNO through the same freeze-out. | Python (`pyfnohydro3d`) |
| [FnoHydro](FnoHydro/README.md) | The FNO hydro as a C++ module through LibTorch (FnoHydro: live; FnoRooIn: replay from ROOT), the bulk ROOT I/O library, and `fnoHydroRun`, a run that checks the module. | C++, built with X-SCAPE |
| [Visualization](Visualization/README.md) | 3D PyVista rendering of the hydro evolution, resampled from Milne `(τ,x,y,η_s)` to Cartesian lab spacetime `(t,x,y,z)`, with the jet's shower and its wake: movies, ParaView VTK series, an interactive viewer. | Python scripts |

## Environment and installation

The contribs use GLACIER's environment: the **`js_fno` conda environment** (the C++ build tools,
ROOT, PyTorch, the analysis and visualization packages), made by
[glacier's `tools/conda_install`](https://github.com/glacier-hic/glacier/tree/main/tools/conda_install).
Run from a glacier checkout, its install scripts end with `pip install -e` of `pyglacier` and of
this repository. The production image has the Python contribs too. Setup guides on the site:
[Source build](https://glacier-hic.github.io/glacier/install/source/),
[Production container](https://glacier-hic.github.io/glacier/install/container/),
[Mac](https://glacier-hic.github.io/glacier/install/mac/).

By hand, in an environment with `pyglacier`, from this checkout:

```bash
pip install -e .            # FastHydro, PyFNOHydro's config and rebinning helpers
pip install -e ".[fno]"     # + PyTorch: PyFNOHydro, FastHydro's torch solver
```

**FnoHydro** is C++ and builds with X-SCAPE. In a glacier checkout, with `js_fno` active:

```bash
export TORCH_CMAKE=$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')
tools/glacier build --preset cuda-fno      # X-SCAPE + FnoHydro in external/xscape/build_fno
```

Then `fnoHydroRun` (in `build_fno`) runs FnoHydro on its own and checks the evolution it
predicts; the model files and the XML: [FnoHydro/README.md](FnoHydro/README.md).

### What each contrib needs

| Contrib | Needs | In `js_fno` |
|---|---|---|
| FastHydro | numpy, scipy, h5py; PyTorch for the solver; `pyglacier`'s core for the JETSCAPE modules | yes |
| PyFNOHydro | PyTorch, neuraloperator, a model file; `pyglacier`'s core to run in X-SCAPE | yes |
| PyFnoHydro3d | numpy, h5py; `pyglacier`'s core (FluidDynamics, SurfaceFinder); MUSIC's hotQCD table | yes |
| FnoHydro | an X-SCAPE build, LibTorch (PyTorch's CMake files), ROOT, a model file | the `*_build_*` scripts |
| Visualization | pyvista (+ vtk), imageio, imageio-ffmpeg; live runs: `pyglacier`'s core | yes |
| FNO4d training and evaluation | FNO4d's 4D neuraloperator fork, `loc_libs`; on a Mac `neuralop_mlx` + MLX | after FNO4d's `install.sh --conda` ([below](#fno4d-in-the-js_fno-environment)) |
| Tests (`contribs/*/tests`) | pytest | yes |

**Only analysing production files?** No conda and no X-SCAPE build are needed:
[glacier-analysis's `env/`](https://github.com/glacier-hic/glacier-analysis/blob/main/env/README.md)
makes a plain Python venv with the readers, the analysis packages and, on request, FastHydro and
the visualization packages (`--with-fasthydro`, viz by default).

### FNO4d in the js_fno environment

The install scripts don't install FNO4d itself. To run FNO4d from the env, add it from an FNO4d
checkout with its own installer, into the active env:

```bash
conda activate js_fno
cd ~/FNO4d
bash install.sh --conda      # refuses to run in 'base'; add --gcs / --s3 for cloud storage
```

The js_fno env alone falls short of FNO4d in three places, which `install.sh --conda` fills:

- **neuraloperator**: the scripts install `neuraloperator` from PyPI. Its FNO model works for
  4D, but `H1Loss`, `HdivLoss`, `FiniteDiff` and `FourierDiff` accept only `d ≤ 3`, so the
  FNO4d training scripts (`H1Loss(d=4)`) fail with it. `install.sh` replaces it with the
  editable fork `neuraloperator-4d-2.0.0` from the checkout.
- **FNO4d's own packages**: `loc_libs` (editable) and, on Apple Silicon, `neuralop_mlx`
  (editable; MLX itself is already in the env).
- **two dependencies**: `scikit-image` (contour plots in `loc_libs`) and `zarr` (the zarr data
  path in `loc_libs/data`).

PyTorch is not touched: `install.sh` sees it importable and keeps the env's build.

Check that `neuralop` resolves to the fork afterwards (`install.sh` prints this check, too):

```bash
python -c "import neuralop, loc_libs; print(neuralop.__file__); print(loc_libs.__file__)"
```

`fast_data` exists both in FastHydro and in FNO4d; FastHydro refuses a foreign one on the
path ([`FastHydro/VENDORING.md`](FastHydro/VENDORING.md#name-collision)).

## Visualization: the PyVista packages

The [Visualization](Visualization/) contrib is pure Python, with no build of its own. On stored
files (`--file`, `wake_pyvista.py`, `hydro_jet_particles_pyvista.py`) it needs no X-SCAPE
build. Live runs read the hydro's `EvolutionHistory` through `pyglacier`'s bindings
(`EvolutionHistory.to_numpy_full()`, the full `(ntau,nx,ny,neta,nf)` grid), so they need a
current build of the core: `tools/glacier build --preset cuda` (or `metal`, `cpu`) in the glacier
checkout.

Its packages are in `js_fno` and, with the default viz option, in glacier-analysis's analysis
venv. For another env:

| Package | Use |
|---------|-----|
| pyvista | 3D volume + isosurface rendering, movie and VTK export |
| vtk | rendering backend (installed with pyvista) |
| scipy | `RegularGridInterpolator` for the Milne → Cartesian resampling |
| imageio (+ `imageio-ffmpeg` for `.mp4`) | writes the `.gif` / `.mp4` animation |
| numpy | array handling |

```bash
pip install pyvista imageio imageio-ffmpeg        # vtk is pulled in by pyvista
```

For live runs in an env of its own, `pyglacier`'s compiled core must match that env's Python
(built for CPython 3.13 → importable only in a 3.13 env); `js_fno` avoids that, since X-SCAPE is
built with its Python. Live runs execute from the X-SCAPE build directory (e.g. `build_gpu`) so
MUSIC finds its inputs. Full usage and options: [Visualization/README.md](Visualization/README.md).

## Tests

```bash
pytest contribs/FastHydro/tests contribs/PyFNOHydro/tests contribs/Visualization/tests
```

GLACIER's gate (`tools/gate.py` in the glacier repository) runs them for every GLACIER change,
on CUDA and on Metal.

## Troubleshooting

**`conda: command not found` after the install**
: The installer does not change your shell config. Run the init command printed at the end of
  the install, e.g. `~/miniconda3/bin/conda init zsh` (or `bash`), then open a new terminal.

**`mamba: command not found` warning**
: Not an error: the scripts fall back to `conda`. For faster solves:
  `conda install -n base mamba -c conda-forge`.

**ROOT not found by CMake on macOS**
: Activate the environment (`conda activate js_fno`) before CMake runs. If CMake still does not
  find ROOT, add the conda prefix: `-DCMAKE_PREFIX_PATH="${CONDA_PREFIX}"`.

**`MPS: False` on Apple Silicon**
: Install the CPU/MPS PyTorch variant (`none` as the CUDA argument of the install scripts); CUDA
  wheels disable MPS. Check that Python runs natively, not under Rosetta 2:
  `python -c "import platform; print(platform.machine())"` should print `arm64`.

**Segfault on `import pyglacier` after `import ROOT`**
: Import `torch` before `pyglacier` (and before any ROOT import): see
  [Prerequisites](https://github.com/glacier-hic/glacier/blob/main/python/README.md#prerequisites)
  in pyglacier's README.

**`ModuleNotFoundError: No module named 'jetscape'` or `'pyglacier'`**
: The contribs import `pyglacier` (GLACIER). Use them with a GLACIER checkout or installation.

**`Environment 'js_fno' exists already`**
: The install scripts don't replace an environment silently. Remove it
  (`conda env remove -n js_fno`), replace it with `JS_FNO_FORCE=1`, or install next to it with
  `JS_FNO_ENV_NAME=js_fno_new`.

**The pip packages land in another environment, or `torch` is missing after the install**
: Scripts from before 2026-10-01 ran `conda run -n js_fno pip`, which takes the first `pip` on
  `PATH`, e.g. that of an active venv. The current scripts call the new environment's own
  Python. Re-run them, or install with `$CONDA_PREFIX/bin/python -m pip install ...` in the
  activated env.
