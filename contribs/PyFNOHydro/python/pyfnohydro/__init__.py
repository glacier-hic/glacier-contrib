"""
pyfnohydro -- PyFNOHydro, a hydro module backed by a PyTorch FNO model, and the FNO's tensor
helpers: glacier-contrib's contribs/PyFNOHydro (pip install -e ".[fno]" in a glacier-contrib clone).

Up to GLACIER step 6.7 this was pyglacier.fno_hydro and part of pyglacier.utils (jetscape's in
js-contrib up to v1.9); those names still forward here, with a DeprecationWarning.

    import pyglacier as js                      # first: on macOS it imports torch before its core
    from pyfnohydro import PyFNOHydro, fno_config_from_xml
    hydro = PyFNOHydro("models/traced.pt", fno_config_from_xml("jetscape_user.xml"))

torch is imported when a PyFNOHydro is built or a tensor helper runs, not by
`import pyfnohydro`.  PyFNOHydro needs pyglacier's compiled core (FluidDynamics).
"""

from .fno_hydro import PyFNOHydro, fno_config_from_xml
from .tensors import bulk_info_to_tensor, rebin_preeq_to_fno_grid, tensor_to_bulk_info

__all__ = ["PyFNOHydro", "fno_config_from_xml", "bulk_info_to_tensor", "tensor_to_bulk_info",
           "rebin_preeq_to_fno_grid"]
