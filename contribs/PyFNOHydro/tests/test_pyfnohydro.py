"""
contribs/PyFNOHydro/tests/test_pyfnohydro.py -- PyFNOHydro's package (glacier-contrib[fno]):
importing it costs no torch, the XML config, the pre-equilibrium rebinning and the tensor
helpers on stand-ins (no model, no X-SCAPE run).  Needs pyglacier with its compiled core
(PyFNOHydro is a FluidDynamics); torch only for the tensor test.

    pytest contribs/PyFNOHydro/tests        (pyglacier and contribs/PyFNOHydro/python importable)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))      # pyfnohydro, when not installed

pytest.importorskip("pyglacier.pyjetscape_core", reason="needs pyglacier's compiled core")

import pyfnohydro  # noqa: E402
from pyfnohydro import fno_config_from_xml, rebin_preeq_to_fno_grid  # noqa: E402

FNO_XML = HERE.parents[1] / "FnoHydro" / "config" / "jetscape_user_root_bulk_test.xml"


def test_import_does_not_load_torch():
    code = ("import sys; sys.path.insert(0, %r); import pyfnohydro; "
            "print('torch' in sys.modules)" % str(HERE.parent / "python"))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    # macOS: pyglacier imports torch, when installed, before its core (the libomp order)
    assert out.stdout.strip() == ("True" if sys.platform == "darwin" and
                                  _has("torch") else "False")


def _has(mod):
    import importlib.util
    return importlib.util.find_spec(mod) is not None


def test_config_from_the_fnohydro_xml():
    if not FNO_XML.is_file():
        pytest.skip("FnoHydro's config not here")
    c = fno_config_from_xml(str(FNO_XML), device="cpu")
    assert (c["nx"], c["ny"], c["n_features"]) == (60, 60, 3)
    assert c["tau_normalise"] is True and c["device"] == "cpu"
    assert c["T_freeze"] == pytest.approx(0.136)


def test_config_without_an_fno_block(tmp_path):
    xml = tmp_path / "u.xml"
    xml.write_text("<jetscape><Hydro><MUSIC/></Hydro></jetscape>")
    with pytest.raises(ValueError, match="No <Hydro><FNO> block"):
        fno_config_from_xml(str(xml))


class _Ini:
    """A 4 x 3 pre-equilibrium grid from x, y = -2 fm in 1 fm steps."""
    def GetXStep(self): return 1.0
    def GetYStep(self): return 1.0
    def GetXMax(self): return 2.0
    def GetYMax(self): return 2.0
    def GetXSize(self): return 4
    def GetYSize(self): return 3


class _Preeq:
    def __init__(self):
        n = 4 * 3
        self.e, self.ux, self.uy = np.arange(n) + 1.0, np.full(n, 0.1), np.full(n, -0.2)
    def get_e_numpy(self): return self.e
    def get_ux_numpy(self): return self.ux
    def get_uy_numpy(self): return self.uy


def test_rebin_preeq_nearest_neighbour():
    out = rebin_preeq_to_fno_grid(_Preeq(), _Ini(), nx_fno=2, ny_fno=2, x_min_fno=-2.0,
                                  y_min_fno=-2.0, dx_fno=2.0, dy_fno=1.0, n_features=3)
    assert out.shape == (3, 2, 2, 1) and out.dtype == np.float32
    # (x, y) = (-2, -2) -> cell (0, 0) = e[0]; (0, -1) -> cell (2, 1) = e[2*3 + 1]
    assert out[0, 0, 0, 0] == 1.0 and out[0, 1, 1, 0] == 8.0
    assert np.allclose(out[1], 0.1) and np.allclose(out[2], -0.2)
    four = rebin_preeq_to_fno_grid(_Preeq(), _Ini(), 2, 2, -2.0, -2.0, 2.0, 1.0, n_features=4)
    assert four.shape == (4, 2, 2, 1) and np.all(four[1] == 0.0)     # T: the caller's
    with pytest.raises(ValueError):
        rebin_preeq_to_fno_grid(_Preeq(), _Ini(), 2, 2, -2.0, -2.0, 2.0, 1.0, n_features=5)


def test_tensor_to_bulk_info_writes_the_numpy_layout():
    torch = pytest.importorskip("torch")

    class _Hydro:
        def store_fluid_cells_from_numpy(self, arr):
            self.arr = arr
    h = _Hydro()
    t = torch.arange(2 * 3 * 4 * 5, dtype=torch.float64).reshape(1, 2, 3, 4, 5)
    pyfnohydro.tensor_to_bulk_info(t, h)
    assert h.arr.shape == (2, 3, 4, 5) and h.arr.dtype == np.float32
    assert h.arr.flags["C_CONTIGUOUS"] and h.arr[1, 2, 3, 4] == t[0, 1, 2, 3, 4].item()
