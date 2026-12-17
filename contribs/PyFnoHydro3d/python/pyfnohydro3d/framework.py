"""
pyfnohydro3d.framework -- the 3+1D FNO as GLACIER's hydro module, in a real framework job.

    <Hydro>
      <CustomModuleFnoHydro3d>
        <run>/path/to/runs/larger_check/MV_s2</run>      <!-- a glacier-ml-fno run -->
      </CustomModuleFnoHydro3d>
    </Hydro>

in a user XML with the production's initial state (3dMCGlauber strings) and NullPreDynamics,
and :func:`register` called before ``JetScape.Init()``; :func:`pyfnohydro3d.job.prepare_job`
writes the job's XMLs.  Per event:

1. the strings are deposited and evolved to the FNO's first frame by MUSIC, which this module
   creates and runs itself (it is not a task of the job: the jets, the soft particlization
   and the writers see only this module).  MUSIC runs with the settings of the model's
   training production (InitialProfile 131, the same EoS, viscosities, string source widths
   and time step), from the job's main XML, and stops a few steps after the first frame;
2. that frame is put on the FNO grid exactly as the training production's writer did
   (``pyglacier.bulk_sources.event_array``, grid mode, the production's grid YAML);
3. the FNO (glacier-ml-fno's ``FnoPredictor``) predicts the whole evolution on the GPU;
4. the evolution becomes this module's ``bulk_info`` (the medium jets read, as MUSIC's
   would be) and its freeze-out surface is found by X-SCAPE's SurfaceFinder.

The surface is ideal (the FNO predicts no viscous stress).  ``timing`` holds the time of each
stage of the last event, ``handoff`` its input frame.
"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .eos import HotQcdEos
from .hydro import W_MAX, PyFnoHydro3d

__all__ = ["FnoHydro3d", "register", "XML_NAME", "DEFAULTS"]

#: the module's name in the XML (the automatic task list takes Python modules whose element
#: name contains CustomModule)
XML_NAME = "CustomModuleFnoHydro3d"

#: its parameters and their defaults (main XML entry); ``run`` and ``grid`` must be given
DEFAULTS = {
    "run": "",               # a glacier-ml-fno run directory (with checkpoints/)
    "checkpoint": "best",    # best | last
    "grid": "",              # the training production's grid YAML (pyglacier grid format)
    "device": "",            # torch device; empty: cuda:0 when available
    "T_sw": 0.15,            # switching temperature [GeV]
    "w_max": W_MAX,          # speed limit in the local Bjorken frame (PyFnoHydro3d.load)
    "find_surface": 1,       # 0: no surface (e.g. a jet-only medium)
}


def defaults_xml() -> str:
    return "".join(f"<{k}>{v}</{k}>" for k, v in DEFAULTS.items())


def register():
    """Register :class:`FnoHydro3d` in the module factory as ``CustomModuleFnoHydro3d``
    (section Hydro), before ``JetScape.Init()``."""
    from pyglacier import pyjetscape_core as core
    core.register_module(XML_NAME, FnoHydro3d, "Hydro", defaults_xml())


class FnoHydro3d(PyFnoHydro3d):
    """The FNO as a FluidDynamics module; see the module docstring.  Keyword arguments
    override the XML (for a hand-built pipeline)."""

    #: the instances made in this process (the factory makes them; a driver finds them here)
    instances: list = []

    def __init__(self, run=None, **overrides):
        super().__init__()
        self.SetId(XML_NAME)
        self._overrides = dict(overrides, **({"run": run} if run else {}))
        self.settings = {}
        self.predictor = None
        self.music = None
        self.eos = None
        self.fno_grid = None
        self.n_tau = None
        self.surface_cells = None
        self.evolution = None
        self.handoff = None
        self.timing = {}
        FnoHydro3d.instances.append(self)

    # -- configuration -----------------------------------------------------------------
    def _setting(self, key):
        if key in self._overrides:
            return self._overrides[key]
        default = DEFAULTS[key]
        v = self.get_xml_element_text(["Hydro", XML_NAME, key], False).strip()
        if not v:
            return default
        return type(default)(float(v)) if isinstance(default, int) else type(default)(v)

    def InitializeHydro(self, params):
        from glacierfno.inference import FnoPredictor
        from pyglacier import pyjetscape_core as core
        from pyglacier.bulk_sources import Grid
        from pyglacier.prod.bulk import load_grid_yaml

        s = self.settings = {k: self._setting(k) for k in DEFAULTS}
        if not s["run"]:
            raise ValueError(f"<Hydro><{XML_NAME}><run>: the glacier-ml-fno run to use")
        if not s["grid"]:
            raise ValueError(f"<Hydro><{XML_NAME}><grid>: the training production's grid YAML")
        self.predictor = FnoPredictor.from_run(s["run"], checkpoint=s["checkpoint"],
                                               device=s["device"] or None)
        grid, max_ntau, _ = load_grid_yaml(str(s["grid"]))
        self.n_tau = int(max_ntau or self.predictor.n_tau or 0)
        if self.n_tau < 2:
            raise ValueError(f"{s['grid']}: tau.max_ntau must give the frames to predict")
        self.out0 = replace(grid, ntau=1)          # the first frame only: the FNO's input
        self.fno_grid = {k: float(getattr(grid, k)) for k in
                         ("x_min", "dx", "y_min", "dy", "eta_min", "deta", "tau_min", "dtau")}
        self.predictor.check_grid(self.fno_grid)   # tau and eta axes of the training
        eos_id = self.get_xml_element_int(["Hydro", "MUSIC", "EOS"])
        self.eos = HotQcdEos.from_attrs({"eos": str(eos_id)})

        # the string stage: MUSIC, made here and not a task of the job
        self.music = core.create_module("MUSIC")
        self.music.Init()
        if not self.music.get_dump_hydro_only():
            raise RuntimeError("the string stage needs <Hydro><MUSIC><dump_hydro_only> 1 "
                               "(pyfnohydro3d.job.prepare_job writes it)")

    # -- one event ------------------------------------------------------------------------
    def EvolveHydro(self):
        from pyglacier.bulk_sources import event_array
        t0 = time.time()
        m = self.music
        m.Exec()                                    # strings -> MUSIC to its end time
        t1 = time.time()
        arr, src, out = event_array(m, "grid", out_spec=self.out0)
        if arr.shape[0] < 1 or src.tau_max < self.out0.tau_min:
            raise RuntimeError(f"the string stage ended at tau = {src.tau_max:.3f} fm/c, "
                               f"before the FNO's first frame {self.out0.tau_min:g}")
        ic = np.ascontiguousarray(np.moveaxis(np.asarray(arr[0], dtype=np.float32), -1, 0))
        tau0_music = float(src.tau_min)
        m.clear_hydro_info_from_memory()
        m.Clear()
        t2 = time.time()
        evo = self.predictor.predict(ic, grid=self.fno_grid, n_tau=self.n_tau,
                                     batch_size=1)[0]
        t3 = time.time()
        s = self.settings
        load = self.load(evo, self.fno_grid, self.eos, w_max=float(s["w_max"]))
        self.surface_cells = self.surface(float(s["T_sw"])) if int(s["find_surface"]) else None
        t4 = time.time()
        self.handoff, self.evolution = ic, evo
        self.timing = {"seconds_string_stage": round(t1 - t0, 3),
                       "seconds_handoff": round(t2 - t1, 3),
                       "seconds_fno": round(t3 - t2, 3),
                       "seconds_surface": round(t4 - t3, 3),
                       "tau0_music": tau0_music,
                       "clipped_cells": load["clipped_cells"],
                       "clipped_cells_matter": load["clipped_cells_matter"]}
