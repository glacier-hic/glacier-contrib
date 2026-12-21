"""
pyfnohydro3d.framework -- the 3+1D FNO as GLACIER's hydro module, in a real framework job.

    <Hydro>
      <CustomModuleFnoHydro3d>
        <run>/path/to/runs/larger_check/U800_s2</run>      <!-- a glacier-ml-fno run -->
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

The FNO predicts no viscous stress: ``<viscous>`` 1 (the default) rebuilds pi^{mu nu} and
Pi from the predicted evolution with the string stage's (the training production's)
eta/s(T) and zeta/s(T) (:mod:`pyfnohydro3d.viscous`; ``<viscous_gpu>`` 1 on the GPU), so iSS
applies delta f as on MUSIC's surface; ``<viscous>`` 0 leaves the surface ideal.  ``timing`` holds the time of each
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
    "device": "",            # empty: MLX on a Mac with mlx, else cuda:0 when available (a
                             # named device, e.g. cuda:0 or cpu, is PyTorch's)
    "T_sw": 0.15,            # switching temperature [GeV]
    "w_max": W_MAX,          # speed limit in the local Bjorken frame (PyFnoHydro3d.load)
    "find_surface": 1,       # 0: no surface (e.g. a jet-only medium)
    "isothermal_surface": 1,  # e, P, T of every cell at the isotherm (as MUSIC); 0: interpolated
    "surface_gpu": 0,        # 1: the SurfaceFinder's cubes and Cornelius on the GPU (float;
                             # a GPU build); 0: on the CPU
    "viscous": 1,            # 1 (default): pi^{mu nu} and Pi rebuilt from the predicted
                             # evolution (pyfnohydro3d.viscous; MUSIC's transport parameters
                             # from the job's <Hydro><MUSIC>); 0: an ideal surface
    "viscous_gpu": 0,        # 1: that rebuild on the GPU (float; a GPU build); 0: the CPU
}


#: the prefix of this module's log lines (after the framework's "[Info]")
LOG_TAG = "[PyFno3d]"


def log(msg):
    """A log line in the framework's style, flushed so it lands between the C++ module lines."""
    import sys
    sys.stderr.flush()
    for line in str(msg).splitlines():
        print(f"[Info] {LOG_TAG} {line}", flush=True)


def _event_scale(info) -> str:
    """The init line's note on glacier-ml-fno's normalization.event_scale (empty without it,
    or with a glacierfno that does not report it)."""
    if not info.get("event_scale"):
        return ""
    ref = info.get("event_scale_ref")
    where = info.get("event_scale_channel")
    return (f", event scale {info['event_scale']}"
            + (f" (s_ref {ref:.6g})" if ref is not None else "")
            + (f", scale channel {where}" if where else "")
            + f", {info.get('in_channels', 5)} input channels")

def _contrib_version():
    import subprocess
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty"],
                              cwd=Path(__file__).resolve().parent, capture_output=True,
                              text=True, timeout=5).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _music_input_value(path, key):
    import re
    try:
        m = re.search(rf"(?m)^\s*{key}\s+(\S+)", Path(path).read_text())
        return m.group(1) if m else None
    except OSError:
        return None


def defaults_xml() -> str:
    return "".join(f"<{k}>{v}</{k}>" for k, v in DEFAULTS.items())


def register():
    """Register :class:`FnoHydro3d` in the module factory as ``CustomModuleFnoHydro3d``
    (section Hydro), before ``JetScape.Init()``."""
    from pyglacier import pyjetscape_core as core
    core.register_module(XML_NAME, FnoHydro3d, "Hydro", defaults_xml())



def _backend(info):
    """'torch 2.11.0' or 'mlx 0.31.2' from FnoPredictor.info (older glacierfno: torch only)."""
    backend = info.get("backend", "torch")
    version = info.get(f"{backend}_version") or info.get("torch_version")
    return f"{backend} {version}"


def _mlx_memory(reset=False):
    """MLX's memory figures in GB (mlx.core.get_*_memory; mlx.core.metal.* before 0.24)."""
    import mlx.core as mx
    mod = mx if hasattr(mx, "get_peak_memory") else mx.metal
    if reset:
        mod.reset_peak_memory()
        return {"gpu_fno_resident_gb": mod.get_active_memory() / 1e9}
    return {"gpu_fno_peak_allocated_gb": round(mod.get_peak_memory() / 1e9, 3)}

def _viscous_text(v):
    p = v["params"]
    return (f"eta/s kink {p.get('shear_at_kink', 0):g} at {p.get('shear_T_kink', 0):g} GeV, "
            f"zeta/s max {p.get('bulk_max', 0):g} at {p.get('bulk_T_peak', 0):g} GeV")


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
        self.viscous = None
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
        self.viscous = None
        if int(s["viscous"]) or int(s["viscous_gpu"]):     # <viscous_gpu> implies <viscous>
            from .viscous import params_from_xml_reader
            params = params_from_xml_reader(lambda t: self.get_xml_element_text(
                ["Hydro", "MUSIC", t], False))
            self.viscous = {"params": params, "gpu": bool(int(s["viscous_gpu"]))}

        self._report_init(grid)

        # the string stage: MUSIC, made here and not a task of the job
        self.music = core.create_module("MUSIC")
        self.music.Init()
        if not self.music.get_dump_hydro_only():
            raise RuntimeError("the string stage needs <Hydro><MUSIC><dump_hydro_only> 1 "
                               "(pyfnohydro3d.job.prepare_job writes it)")
        log("String stage (MUSIC) initialized; it is not a task of the job: the framework "
            "medium is the FNO's")

    def _report_init(self, grid):
        """What runs: the model and its weights, the grid, the string stage, freeze-out."""
        s, info = self.settings, self.predictor.info
        x = lambda key: self.get_xml_element_text(["Hydro", "MUSIC", key], False).strip()  # noqa: E731
        music_input = x("MUSIC_input_file")
        tau_end = _music_input_value(music_input, "Total_evolution_time_tau")
        tau_max = grid.tau_min + (self.n_tau - 1) * grid.dtau
        log(f"Initialize FnoHydro3d: the 3+1D FNO as the hydro "
            f"(glacier-contrib PyFnoHydro3d {_contrib_version()})\n"
            f"  run:         {s['run']}\n"
            f"  weights:     {info['checkpoint']} ({s['checkpoint']} checkpoint)\n"
            f"  config:      {info['train_config']}\n"
            f"  model:       {info['model_type']}, normalization {info['normalization']}, "
            f"vz target {info['vz_target']}{_event_scale(info)}\n"
            f"  glacierfno:  {info['glacierfno_version']} ({info['glacierfno_git']}), "
            f"{_backend(info)}, device {info['device']}\n"
            f"  grid:        {s['grid']}\n"
            f"               x {grid.x_min:g} .. {grid.x_min + (grid.nx - 1) * grid.dx:g} fm "
            f"({grid.nx}, dx {grid.dx:g}), y {grid.y_min:g} .. "
            f"{grid.y_min + (grid.ny - 1) * grid.dy:g} fm ({grid.ny}), eta_s {grid.eta_min:g} .. "
            f"{grid.eta_min + (grid.neta - 1) * grid.deta:g} ({grid.neta}, deta {grid.deta:g})\n"
            f"               tau {grid.tau_min:g} .. {tau_max:g} fm/c ({self.n_tau} frames, "
            f"dtau {grid.dtau:g}): the FNO's input is the frame at {grid.tau_min:g} fm/c\n"
            f"  string stage: MUSIC InitialProfile {x('InitialProfile')}, tau_0 "
            f"{x('Initial_time_tau_0')} fm/c, runs for {tau_end} fm/c "
            f"(Total_evolution_time_tau in {music_input}), string source on the "
            f"{'GPU' if x('string_source_gpu') == '1' else 'CPU'}\n"
            f"  EoS:         {self.eos.eos_id} ({self.eos.path})\n"
            f"  freeze-out:  T_sw {float(s['T_sw']):g} GeV, speed limit {float(s['w_max']):g} "
            f"in the local Bjorken frame, surface "
            f"{('on the GPU' if int(s['surface_gpu']) else 'on') if int(s['find_surface']) else 'off'}"
            + (f", viscous terms rebuilt from the evolution"
               f"{' on the GPU' if self.viscous['gpu'] else ''} ({_viscous_text(self.viscous)})"
               if self.viscous and int(s['find_surface']) else ", ideal (no viscous terms)"))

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
        log(f"String stage done: MUSIC {tau0_music:.3f} .. {src.tau_max:.3f} fm/c "
            f"({t1 - t0:.2f} s); the frame at {self.out0.tau_min:g} fm/c on the FNO grid")
        log(f"Predicting Hydro Evolution ... ({self.n_tau} frames to "
            f"{self.out0.tau_min + (self.n_tau - 1) * self.out0.dtau:g} fm/c)")
        gpu = self._gpu_peak_reset()
        evo = self.predictor.predict(ic, grid=self.fno_grid, n_tau=self.n_tau,
                                     batch_size=1)[0]
        gpu = self._gpu_peak(gpu)
        t3 = time.time()
        s = self.settings
        load = self.load(evo, self.fno_grid, self.eos, w_max=float(s["w_max"]))
        t3b = time.time()
        self.surface_cells = (self.surface(float(s["T_sw"]),
                                           isothermal=bool(int(s["isothermal_surface"])),
                                           gpu=bool(int(s["surface_gpu"])),
                                           viscous=self.viscous)
                              if int(s["find_surface"]) else None)
        t4 = time.time()
        mem = (f", GPU peak {gpu['gpu_fno_peak_allocated_gb']:.1f} GB" if gpu else "")
        log(f"Hydro evolution predicted in {t3 - t2:.2f} s{mem}; "
            + (f"freeze-out surface at T = {float(s['T_sw']):g} GeV: "
               f"{len(self.surface_cells)} cells ({t4 - t3:.2f} s"
               + (f", of it the viscous terms {self.surface_info['seconds_viscous']:.2f} s on "
                  f"the {self.surface_info['viscous_backend'].upper()}" if self.viscous else "")
               + ")"
               if self.surface_cells is not None else f"medium stored ({t4 - t3:.2f} s)"))
        self.handoff, self.evolution = ic, evo
        self.timing = {"seconds_string_stage": round(t1 - t0, 3),
                       "seconds_handoff": round(t2 - t1, 3),
                       "seconds_fno": round(t3 - t2, 3),
                       "seconds_load": round(t3b - t3, 3),
                       "seconds_surface": round(t4 - t3b, 3),
                       "tau0_music": tau0_music,
                       "clipped_cells": load["clipped_cells"],
                       "clipped_cells_matter": load["clipped_cells_matter"], **gpu}
        if self.viscous and self.surface_cells is not None:
            si = self.surface_info
            self.timing.update(seconds_viscous=round(si["seconds_viscous"], 3),
                               viscous_gpu=int(si["viscous_backend"] == "gpu"))

    # -- the FNO's GPU memory (what a discrete GPU must hold for the FNO) -----------------
    def _gpu_peak_reset(self):
        dev = self.predictor.device
        if dev.type == "mlx":
            return _mlx_memory(reset=True)
        if dev.type != "cuda":
            return {}
        import torch                          # only here: the MLX backend runs without it
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        return {"gpu_fno_resident_gb": torch.cuda.memory_allocated(dev) / 1e9}

    def _gpu_peak(self, before):
        """torch's peak over the prediction: allocated (weights + activations + output) and
        reserved by its caching allocator; resident = held between events (the weights).
        MLX (unified memory): its peak and active memory over the prediction."""
        dev = self.predictor.device
        if dev.type == "mlx":
            return {"gpu_fno_resident_gb": round(before.get("gpu_fno_resident_gb", 0.0), 3),
                    **_mlx_memory()}
        if dev.type != "cuda":
            return {}
        import torch
        torch.cuda.synchronize(dev)
        return {"gpu_fno_resident_gb": round(before["gpu_fno_resident_gb"], 3),
                "gpu_fno_peak_allocated_gb": round(torch.cuda.max_memory_allocated(dev) / 1e9, 3),
                "gpu_fno_peak_reserved_gb": round(torch.cuda.max_memory_reserved(dev) / 1e9, 3)}
