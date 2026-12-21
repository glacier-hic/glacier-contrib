"""
pyfnohydro3d.viscous -- the opt-in viscous terms of the FNO's freeze-out surface.

The FNO predicts e and the flow velocity only, so its surface carries no pi^{mu nu} and no Pi,
and iSS applies no delta f.  With ``viscous`` on, :meth:`PyFnoHydro3d.surface` rebuilds both
from the stored evolution (pyglacier's ``viscous_history.fill_viscous``, X-SCAPE's
``HistoryViscous``): MUSIC's relaxation equations integrated through the stored frames with
MUSIC's eta/s(T) and zeta/s(T) (parametrization 3), then interpolated to the surface cells.
On MUSIC's own evolution, written on the FNO grid, this gives iSS's hadrons within 1 % of
MUSIC's surface in yields, <pT>, v2 and v3 (0-10 % Au+Au, glacier-analysis
validation/hydro_hist_vs_surface, variant hist_visc).

The transport parameters are those of the evolution's production: its ``prod_user_xml`` (a
MUSIC file, or a live prediction from one) or, for a prediction file that records none, the
string stage's XML of the model's training production (``config/string_stage_*.xml``, the
production's ``<Hydro><MUSIC>`` block).  ``gpu``: music4gpu's HistoryViscousGPU (Metal or
CUDA, float) when the build has it, else the CPU (OpenMP).

Off by default: whether the FNO route should rebuild them is decided after the comparison
with MUSIC.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

__all__ = ["available", "transport_params", "params_from_xml_reader", "describe", "fill",
           "METHOD", "SHEAR_TAG", "BULK_TAG"]

#: what the files record as the method
METHOD = ("X-SCAPE HistoryViscous: MUSIC's relaxation equations through the stored "
          "evolution, eta/s(T) and zeta/s(T) parametrization 3")

SHEAR_TAG = "T_dependent_Shear_to_S_ratio"
BULK_TAG = "temperature_dependent_bulk_viscosity"


def _need():
    try:
        from pyglacier import viscous_history
    except ImportError as err:
        raise RuntimeError("the viscous terms need pyglacier.viscous_history (glacier with "
                           "X-SCAPE's HistoryViscous, glacier PR #33); for an ideal surface "
                           "set the module's <viscous> 0 (run_fno_live.py --no-viscous)") from err
    return viscous_history


def available() -> bool:
    """Whether this pyglacier can rebuild the viscous terms."""
    try:
        from pyglacier import FluidDynamics
        _need()
    except Exception:
        return False
    return hasattr(FluidDynamics, "fill_viscous_from_history")


def _str(v):
    return v.decode() if isinstance(v, bytes) else str(v)


def transport_params(attrs=None, xml=None):
    """(parameters, where they come from): the MUSIC block of ``xml`` (a path or XML text)
    when given, else of ``attrs["prod_user_xml"]``, else of the AuAu_0_10_v1 string stage
    (``pyfnohydro3d.job.STRING_STAGE``)."""
    vh = _need()
    if xml is not None:
        p = Path(str(xml)) if "<" not in str(xml) else None
        text, origin = (p.read_text(), str(p)) if p is not None else (str(xml), "xml")
    elif attrs is not None and attrs.get("prod_user_xml") is not None:
        text, origin = _str(attrs["prod_user_xml"]), "prod_user_xml"
    else:
        from .job import STRING_STAGE
        text, origin = STRING_STAGE.read_text(), str(STRING_STAGE)
    return vh.music_transport_params(text), origin


def params_from_xml_reader(text_of):
    """The parameters from the job's ``<Hydro><MUSIC>`` settings, ``text_of(tag)`` giving
    each tag's text ('' when absent): the framework module's route."""
    vh = _need()
    tags = (SHEAR_TAG, BULK_TAG, *vh.MUSIC_TAGS)
    block = "".join(f"<{t}>{v}</{t}>" for t in tags if (v := str(text_of(t)).strip()))
    return vh.music_transport_params(f"<MUSIC>{block}</MUSIC>")


def describe(params, origin, gpu) -> str:
    """The JSON the hadron files record as ``viscous``."""
    return json.dumps({"method": METHOD, "params": params, "params_from": origin,
                       "gpu_requested": bool(gpu)})


def fill(fd, eos, params, gpu=False) -> dict:
    """pi^{mu nu} and Pi on the cells of ``fd``'s last surface search; ``eos`` a
    :class:`~pyfnohydro3d.eos.HotQcdEos`.  Returns {"backend", "seconds"}."""
    vh = _need()
    t0 = time.time()
    r = vh.fill_viscous(fd, params=dict(params), gpu=bool(gpu), eos=(eos.e, eos._P, eos._T))
    return {"backend": r["backend"], "seconds": time.time() - t0}
