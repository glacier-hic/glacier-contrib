# glacier-contrib

The contribs of [GLACIER](https://github.com/glacier-hic/glacier), which builds on the
[JETSCAPE](https://github.com/JETSCAPE/JETSCAPE) / [X-SCAPE](https://github.com/JETSCAPE/X-SCAPE)
framework with the hydrodynamics and liquefier on the GPU, much faster particlization, Python
bindings of the whole framework and machine-learning integration: contributions in their own
repository that plug into the framework, as
[fastjet-contrib](https://fastjet.hepforge.org/contrib/) does for FastJet. Up to its release
v1.9 this repository was **js-contrib**, which also held what is now GLACIER itself (the Python
package, the productions, the tools, the images, the site); that is the tag
[`v1.9`](https://github.com/glacier-hic/glacier-contrib/tree/v1.9) and its
[release notes](https://github.com/glacier-hic/glacier/blob/main/docs/notes/RELEASE_v1.9.md).

> **Documentation:** <https://glacier-hic.github.io/glacier/>, with a page per contrib
> ([FastHydro](https://glacier-hic.github.io/glacier/python/fasthydro/),
> [Live PyTorch FNO hydro](https://glacier-hic.github.io/glacier/python/fno/),
> [3D visualization](https://glacier-hic.github.io/glacier/python/visualization/)).

| contrib | what it is | build |
|---|---|---|
| [`contribs/FastHydro`](contribs/FastHydro/README.md) | MC-Glauber initial state and a fast 3+1D Milne finite-volume hydro, with the MATTER + LBT → CausalLiquefier jet-deposition workflow and paired background/jet evolutions | Python (`fasthydro`, `fast_data`) |
| [`contribs/PyFNOHydro`](contribs/PyFNOHydro/README.md) | a hydro module in Python backed by a PyTorch FNO, and the FNO's tensor helpers | Python (`pyfnohydro`) |
| [`contribs/FnoHydro`](contribs/FnoHydro/README.md) | the FNO hydro as a C++ module through LibTorch, and the bulk ROOT I/O library | C++, in X-SCAPE's tree (`-DUSE_JS_CONTRIB=ON -DUSE_JS_FNO_HYDRO=ON`) |
| [`contribs/Visualization`](contribs/Visualization/README.md) | 3D PyVista rendering of the hydro evolution, with the jet's shower | Python scripts |

## Installing

**GLACIER's productions don't need glacier-contrib.** The build presets compile X-SCAPE without it
(`USE_JS_CONTRIB=OFF`), and no production driver imports it. It is needed only for FastHydro,
PyFNOHydro (the live 2+1D PyTorch FNO hydro), PyFnoHydro3d (the 3+1D FNO hydro, on CUDA with
PyTorch or on a Mac with MLX), the C++ FnoHydro and the Visualization scripts. From GLACIER 1.3 it
is pure Python and pip-installed, no longer in X-SCAPE's tree; its releases follow GLACIER's
(`glacier-v1.4.0`, with the wheel `glacier_contrib-1.4.0-py3-none-any.whl` attached).

| setup | glacier-contrib |
|---|---|
| production image | included: pip-installed from `/opt/glacier/external/glacier-contrib` (GLACIER 1.3; before, FastHydro and PyFNOHydro on `PYTHONPATH`); the image has no PyTorch, glacier-ml-fno's image has |
| analysis venv (glacier-analysis's `env/`) | the Visualization scripts, cloned into the venv's glacier checkout; FastHydro with `--with-fasthydro` |
| source build (the conda environment, `js_fno` by default) | `tools/glacier fetch` puts it in `external/glacier-contrib` (GLACIER 1.3 on; up to 1.2 in X-SCAPE's `external_packages/js-contrib`, which the fetch moves). The environment's install script installs it (editable) only if the fetch ran first; in the guide's order (environment, then fetch), install it once after the fetch: `pip install -e "external/glacier-contrib[fno]"` |
| Mac wheel | included from GLACIER 1.3: its lock installs this release's wheel (PyFnoHydro3d with glacierfno on MLX: the 3+1D FNO hydro, no PyTorch); up to 1.2, clone this repository and install it as below |

glacier-contrib is not on PyPI; from a clone of this repository (branch `glacier`), into an
environment that has `pyglacier` (GLACIER's `python/`, the Mac wheel or the image):

```bash
git clone -b glacier https://github.com/glacier-hic/glacier-contrib.git && cd glacier-contrib
pip install -e .            # FastHydro, PyFNOHydro's config and rebinning helpers
pip install -e ".[fno]"     # + PyTorch: PyFNOHydro, FastHydro's torch solver
```

The Python contribs need `pyglacier`'s compiled core (`pyjetscape_core`) for anything that runs
X-SCAPE; FastHydro's readers and `fast_data` work without it. FnoHydro is built with X-SCAPE
(GLACIER's [Source build](https://glacier-hic.github.io/glacier/install/source/)).

## Tests

```bash
pytest contribs/FastHydro/tests contribs/PyFNOHydro/tests contribs/Visualization/tests
```

GLACIER's gate (`tools/gate.py` in the glacier repository) runs them against each GLACIER
change.

## Where things went (js-contrib up to v1.9 → GLACIER)

| js-contrib | now |
|---|---|
| `contribs/PyJetscape` (the `jetscape` package, the drivers, the examples) | glacier's `python/` (`pyglacier`; `import jetscape` still works), `production/`, `examples/` |
| `utils/` | glacier's `tools/` and `packaging/` |
| `website/`, `docs/`, `tutorials/` | glacier's `docs/site/`, `docs/notes/`, `tutorials/` |
| the analyses | [glacier-analysis](https://github.com/glacier-hic/glacier-analysis) |
| the images `jhputschke/xscape-prod`, the Mac wheels on xscape-macos | GLACIER's images `ghcr.io/glacier-hic/glacier-prod` and the glacier releases |

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). GPL-3.0-or-later, like X-SCAPE.
