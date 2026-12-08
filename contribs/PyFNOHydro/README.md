# PyFNOHydro

`PyFNOHydro`: a JETSCAPE hydro module (a Python `FluidDynamics`) backed by a PyTorch
Fourier Neural Operator, and the FNO's data helpers. It was `jetscape.fno_hydro` in
js-contrib's PyJetscape (up to v1.9) and `pyglacier.fno_hydro` in GLACIER until step 6.7; the
old names still forward here, with a `DeprecationWarning`.

```bash
pip install "glacier-contrib[fno]"        # pyfnohydro with PyTorch (from a glacier-contrib checkout: pip install -e ".[fno]")
```

```python
import pyglacier as js                     # first: on macOS it imports torch before its core
from pyfnohydro import PyFNOHydro, fno_config_from_xml

cfg = fno_config_from_xml("jetscape_user.xml")         # <Hydro><FNO> of the user XML
hydro = PyFNOHydro("models/traced.pt", cfg)            # a TorchScript model, a checkpoint or a live model
```

| file | what |
|---|---|
| [`python/pyfnohydro/fno_hydro.py`](python/pyfnohydro/fno_hydro.py) | `PyFNOHydro` (three ways to load the model: traced `.pt`, checkpoint + class, live module) and `fno_config_from_xml` |
| [`python/pyfnohydro/tensors.py`](python/pyfnohydro/tensors.py) | `bulk_info_to_tensor` / `tensor_to_bulk_info` (the hydro evolution as the FNO's `(1, n_features, nx, ny, ntau)` tensor and back) and `rebin_preeq_to_fno_grid` (the pre-equilibrium fields on the FNO grid); the numpy helpers they use stay in `pyglacier.utils` |
| [`example/python_fno_test.py`](example/python_fno_test.py) | TRENTo → free streaming → PyFNOHydro → MATTER → hadronization, with the FnoHydro contrib's models and XMLs |
| [`tests/test_pyfnohydro.py`](tests/test_pyfnohydro.py) | the config, the rebinning and the tensor helpers on stand-ins |

`import pyfnohydro` does not load torch (libtorch costs about a second per process); torch is
imported when a `PyFNOHydro` is built or a tensor helper runs. `PyFNOHydro` needs pyglacier's
compiled core. The C++ module with the same role is [`../FnoHydro`](../FnoHydro/README.md)
(libtorch, `USE_JS_FNO_HYDRO`).
