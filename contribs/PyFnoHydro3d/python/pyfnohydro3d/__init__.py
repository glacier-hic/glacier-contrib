"""
pyfnohydro3d -- PyFnoHydro3d, a 3+1D hydro module whose evolution comes from a file (MUSIC's
production files or glacier-ml-fno's prediction files) and whose freeze-out surface is built by
X-SCAPE's SurfaceFinder: glacier-contrib's contribs/PyFnoHydro3d.

    from pyfnohydro3d import PyFnoHydro3d, EvolutionFile, HotQcdEos, surface_summary
    evo = EvolutionFile("AuAu_0_10_v1_test_0001.h5")
    eos = HotQcdEos.from_attrs(evo.attrs)
    hydro = PyFnoHydro3d()
    hydro.load(evo.event(0), evo.grid, eos)
    surface = hydro.surface(T_sw=0.15)                 # (N, 32), what iSS reads

For the hadronic validation of the FNO: a MUSIC event and its FNO prediction go through the
same EoS, speed limit, lattice and SurfaceFinder, so their hadrons differ only through the
predicted (e, v).  Needs pyglacier with its compiled core.  The live FNO source
(:class:`~pyfnohydro3d.live.LiveFnoEvolution`: the evolution predicted on the GPU, no
prediction file) and the framework module (:class:`~pyfnohydro3d.framework.FnoHydro3d`:
the FNO as a GLACIER job's hydro, the strings deposited by its own MUSIC) also need torch and
glacier-ml-fno's glacierfno, imported only when used.
"""

# torch before pyglacier's compiled core (.hydro imports it), when torch is installed: the core
# links the CUDA runtime it was built with (libcudart.so.12).  When that is a system CUDA older
# than torch's (Ubuntu's 12.4 next to torch's 12.6 on an RTX 3090 workstation), loading the core
# first makes the later `import torch` (the live FNO) fail with "undefined symbol:
# cudaGetDriverEntryPointByVersion"; the other way round both run on torch's newer runtime.
# pyglacier itself imports torch only on macOS (libtorch costs ~1 s per process); this package
# is the FNO's, so it pays that.  A process that imported pyglacier before this package still
# has the old order: there, import torch first.
try:
    import torch  # noqa: F401
except ImportError:
    pass

from .eos import HotQcdEos, file_eos_id
from .evolution import EvolutionFile
from .live import LiveFnoEvolution
from .hydro import BULK_FIELDS, V_MAX, W_MAX, PyFnoHydro3d, limit_speed
from .smooth import flow_vectors, integrated_vn
from .surface import edge_report, energy_flux, initial_energy, surface_summary

__all__ = ["PyFnoHydro3d", "EvolutionFile", "LiveFnoEvolution", "HotQcdEos", "file_eos_id", "limit_speed",
           "BULK_FIELDS", "W_MAX", "V_MAX", "surface_summary", "energy_flux", "initial_energy",
           "edge_report", "flow_vectors", "integrated_vn"]
