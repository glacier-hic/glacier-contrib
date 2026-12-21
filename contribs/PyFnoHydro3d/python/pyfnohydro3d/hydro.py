"""
pyfnohydro3d.hydro -- PyFnoHydro3d, a 3+1D hydro module (a Python ``FluidDynamics``) whose
evolution comes from a file (MUSIC's, or a glacier-ml-fno prediction) or, later, from an FNO
run live; either way the framework's SurfaceFinder builds the freeze-out surface.

    hydro = PyFnoHydro3d()
    evo = EvolutionFile("AuAu_0_10_v1_test_0001.h5")     # or ..._U800_s2_best.h5
    eos = HotQcdEos.from_attrs(evo.attrs)
    info = hydro.load(evo.event(0), evo.grid, eos)        # bulk_info: e, T, P, s, vx, vy, vz
    surface = hydro.surface(T_sw=0.15)                     # (N, 32), SURFACE_CELL_COLUMNS

The same code runs for both sources, so a MUSIC event and its FNO prediction differ only in
the (e, v) they bring: same EoS table, same speed limit (in the local Bjorken frame, above
anything MUSIC reaches: it only reins in predicted cells at or past the speed of light), same
Cornelius lattice (by default
the stored grid itself, whose nodes are then the cube corners: no interpolation), same
SurfaceFinder.  The stored fields hold no viscous stress, so the surface is ideal (pi^{mu nu}
and Pi zero) unless ``surface(viscous=...)`` rebuilds them from the evolution
(:mod:`pyfnohydro3d.viscous`, opt-in).
"""

from __future__ import annotations

import numpy as np

from pyglacier import FluidDynamics

__all__ = ["PyFnoHydro3d", "limit_speed", "BULK_FIELDS", "W_MAX", "V_MAX", "UNSET_COLUMNS"]

#: what bulk_info holds per cell: the file's channels plus T, P, s from the EoS (pressure is
#: needed: X-SCAPE refuses a surface from a copy without it)
BULK_FIELDS = ("energy_density", "temperature", "pressure", "entropy_density", "vx", "vy", "vz")

#: surface columns X-SCAPE's SurfaceFinder leaves unset (net baryon, charge, strangeness
#: densities); ``surface`` zeroes them
UNSET_COLUMNS = ("nB", "nQ", "nS")

#: default speed limit, in the local Bjorken frame (boosted by -eta_s along z): MUSIC's
#: largest speed there is 0.88 (AuAu_0_10_v1, e > 0.1 GeV/fm^3), the FNO's unphysical cells
#: reach and pass 1.  A limit on the lab speed instead would let a predicted |v| -> 1 at
#: large eta_s become gamma ~ 700 against Bjorken's cosh(eta_s) ~ 60 there.
W_MAX = 0.9
#: cells with a lab speed above this are unphysical and get the Bjorken-frame limit; it
#: sits above MUSIC's 0.99999 at the eta edges, so no MUSIC cell is touched
V_MAX = 1.0 - 1e-6


try:                                   # pyglacier's compiled speed test (glacier >= 1.4)
    from pyglacier.pyjetscape_core import speed_above as _speed_above
except ImportError:
    _speed_above = None


def _speed_report(over, e):
    return int(over.sum()), int((over & (e > 0.3)).sum())


def limit_speed(ev, eta=None, *, w_max=W_MAX, frame="bjorken", v_lab=V_MAX):
    """Rein in unphysical flow in place; ``ev`` is ``(4, nx, ny, neta, ntau)`` (e, vx, vy,
    vz) with Cartesian lab velocities, ``eta`` the cell-centre eta_s.  Returns the number of
    cells changed, overall and where e > 0.3 GeV/fm^3.

    ``frame="bjorken"`` (default): only cells at or past the speed of light (lab
    |v| > ``v_lab``) are changed.  Each is boosted by -eta_s along z (the local Bjorken frame,
    where Bjorken flow is at rest), its speed w there set to ``w_max`` if above, direction
    kept, and boosted back -- a sane flow instead of gamma ~ 700.  Cells whose boost is
    singular (vz tanh(eta) >= 1) get the Bjorken flow (w = 0).  Physical cells are not
    touched, so MUSIC's evolutions pass unchanged.

    ``frame="lab"``: scale every lab speed above ``w_max`` down to it (glacierfno's
    ``limit_speed``)."""
    e = ev[0]
    v = ev[1:4]
    if (frame == "bjorken" and _speed_above is not None and ev.dtype == np.float32
            and ev.flags.c_contiguous):
        # the same test in one compiled pass (pyglacier's speed_above, numpy's rounding),
        # and the rule on the flat indices it returns (in C order, as a mask selects)
        return _limit_bjorken_at(e, v, _speed_above(ev, float(v_lab)), eta, w_max)
    speed = np.sqrt((v.astype(np.float64) ** 2).sum(axis=0))
    if frame == "lab":
        over = speed > w_max
        if over.any():
            v *= np.where(over, w_max / np.where(over, speed, 1.0), 1.0).astype(v.dtype)[None]
        return _speed_report(over, e)
    if frame != "bjorken":
        raise ValueError(f"frame is 'bjorken' or 'lab', not {frame!r}")
    return _limit_bjorken(ev, e, v, speed > v_lab, eta, w_max)


def _limit_bjorken(ev, e, v, over, eta, w_max):
    """limit_speed's Bjorken-frame rule on the cells of the mask ``over``."""
    if not over.any():
        return 0, 0
    eta = np.broadcast_to(np.asarray(eta, dtype=np.float64)[:, None], over.shape)[over]
    th, ch = np.tanh(eta), np.cosh(eta)
    vx, vy, vz = (c[over].astype(np.float64) for c in v)
    den = 1.0 - vz * th
    bad = den <= 1e-12
    den = np.where(bad, 1.0, den)
    wx, wy, wz = vx / (ch * den), vy / (ch * den), (vz - th) / den
    w = np.sqrt(wx ** 2 + wy ** 2 + wz ** 2)
    f = np.where(bad, 0.0, np.where(w > w_max, w_max / np.where(w > 0, w, 1.0), 1.0))
    wx, wy, wz = wx * f, wy * f, wz * f
    back = 1.0 + wz * th
    v[0][over] = (wx / (ch * back)).astype(v.dtype)
    v[1][over] = (wy / (ch * back)).astype(v.dtype)
    v[2][over] = ((wz + th) / back).astype(v.dtype)
    return _speed_report(over, e)


def _limit_bjorken_at(e, v, idx, eta, w_max):
    """The same rule on the cells at the flat C-order indices ``idx`` (increasing, as a mask
    selects them) of a C-contiguous ``(4, ...)`` event: the same arithmetic on the same
    values in the same order, without a pass over the whole grid per step."""
    if len(idx) == 0:
        return 0, 0
    flat = [c.reshape(-1) for c in v]          # views of the C-contiguous event
    eta = np.asarray(eta, dtype=np.float64)[(idx // e.shape[-1]) % e.shape[-2]]
    th, ch = np.tanh(eta), np.cosh(eta)
    vx, vy, vz = (c[idx].astype(np.float64) for c in flat)
    den = 1.0 - vz * th
    bad = den <= 1e-12
    den = np.where(bad, 1.0, den)
    wx, wy, wz = vx / (ch * den), vy / (ch * den), (vz - th) / den
    w = np.sqrt(wx ** 2 + wy ** 2 + wz ** 2)
    f = np.where(bad, 0.0, np.where(w > w_max, w_max / np.where(w > 0, w, 1.0), 1.0))
    wx, wy, wz = wx * f, wy * f, wz * f
    back = 1.0 + wz * th
    flat[0][idx] = (wx / (ch * back)).astype(v.dtype)
    flat[1][idx] = (wy / (ch * back)).astype(v.dtype)
    flat[2][idx] = ((wz + th) / back).astype(v.dtype)
    return int(len(idx)), int((e.reshape(-1)[idx] > 0.3).sum())


class PyFnoHydro3d(FluidDynamics):
    """A FluidDynamics that holds a stored or predicted 3+1D evolution and builds its
    freeze-out surface with X-SCAPE's SurfaceFinder.

    ``load`` puts one event into ``bulk_info``; ``surface`` runs the SurfaceFinder.  Use it
    standalone (as here) or, with ``SurfaceReplay`` and iSS, to hadronize the surface."""

    def __init__(self):
        super().__init__()
        self.SetId("PyFnoHydro3d")
        self.set_preserve_bulk_info(True)
        self.grid = None
        self.load_info = {}

    def load(self, ev, grid, eos, *, w_max=W_MAX, frame="bjorken"):
        """Fill ``bulk_info`` with one event.

        ``ev`` is float32 ``(4, nx, ny, neta, ntau)`` (e, vx, vy, vz; physical units, as the
        files store them), ``grid`` its origins and steps (``EvolutionFile.grid``), ``eos`` a
        :class:`~pyfnohydro3d.eos.HotQcdEos`.  Speeds above ``w_max`` in the local Bjorken
        frame (``frame="lab"``: in the lab) are scaled down, :func:`limit_speed` (None: no
        limit).  The grid must be symmetric about x = y = eta = 0 (the
        SurfaceFinder's 4D lattice assumes it).  Returns a dict of what was done."""
        ev = np.array(ev, dtype=np.float32, copy=True)
        if ev.ndim != 5 or ev.shape[0] != 4:
            raise ValueError(f"an event is (4, nx, ny, neta, ntau); got {ev.shape}")
        _, nx, ny, neta, ntau = ev.shape
        for ax, n in (("x", nx), ("y", ny), ("eta", neta)):
            lo, d = float(grid[f"{ax}_min"]), float(grid[f"d{ax}"])
            if not np.isclose(lo + (n - 1) * d, -lo, rtol=0, atol=1e-4 * d):
                raise ValueError(f"the {ax} grid [{lo:g}, {lo + (n - 1) * d:g}] is not "
                                 f"symmetric about 0, which the SurfaceFinder assumes")
        eta = float(grid["eta_min"]) + float(grid["deta"]) * np.arange(neta)
        clipped = (0, 0) if w_max is None else limit_speed(ev, eta, w_max=w_max, frame=frame)
        # One compiled pass (pyglacier's store_fluid_cells_with_eos_3d: T, P, s as np.interp
        # gives them, bit for bit, and the copy into bulk_info) when pyglacier has it and the
        # EoS is a table whose np.interp rounding it reproduces; else the numpy route.
        fma = (eos.numpy_interp_fma() if hasattr(self, "store_fluid_cells_with_eos_3d")
               and hasattr(eos, "numpy_interp_fma") else None)
        arr = None
        if fma is None:
            e = ev[0].astype(np.float64)
            arr = np.empty((len(BULK_FIELDS), nx, ny, neta, ntau), dtype=np.float32)
            arr[0] = ev[0]
            arr[1] = eos.T(e)
            arr[2] = eos.P(e)
            arr[3] = eos.s(e)
            arr[4:7] = ev[1:4]
            del e
        self.clear_up_evolution_data()
        self.set_hydro_grid_info(
            tau_min=float(grid["tau_min"]), dtau=float(grid["dtau"]), ntau=int(ntau),
            x_min=float(grid["x_min"]), dx=float(grid["dx"]), nx=int(nx),
            y_min=float(grid["y_min"]), dy=float(grid["dy"]), ny=int(ny),
            eta_min=float(grid["eta_min"]), deta=float(grid["deta"]), neta=int(neta),
            boost_inv=False)
        if arr is None:
            self.store_fluid_cells_with_eos_3d(ev, eos.e, eos._T, eos._P, eos._s, fma)
        else:
            self.store_fluid_cells_from_numpy_3d(arr, list(BULK_FIELDS))
        self.set_hydro_status_finished()
        self.grid = dict(grid, nx=nx, ny=ny, neta=neta, ntau=ntau)
        self.eos = eos
        self.load_info = {"w_max": w_max, "speed_frame": frame, "clipped_cells": clipped[0],
                          "clipped_cells_matter": clipped[1], "eos": getattr(eos, "path", None),
                          "fill": "numpy" if arr is not None else "compiled"}
        return dict(self.load_info)

    def surface(self, T_sw=0.15, *, lattice="grid", isothermal=True, gpu=False, viscous=None):
        """The constant-temperature surface at ``T_sw`` [GeV]: float32 ``(N, 32)``, columns
        ``pyglacier.pyjetscape_core.SURFACE_CELL_COLUMNS`` (what iSS reads).

        ``isothermal`` (default): every cell's e, P and T are the isotherm's, e_sw = e(T_sw),
        P(e_sw) and T_sw, as MUSIC writes its freeze-out cells.  The SurfaceFinder interpolates
        e at a point of each surface element that is not exactly on the isotherm (on the FNO
        grid: 0.236 .. 0.42 GeV/fm^3 for e_sw = 0.243), and iSS takes each cell's T from its e
        (regulate_surface_cells, HRG EoS): those cells were sampled hotter, +2 to 3 % in the
        yields, and iSS recomputed every species' thermal integrals cell by cell (it reuses
        them only while (mu, T) stays exactly the same), 4x its time.  ``False``: the
        interpolated values, as before.  ``self.surface_info`` has the e range found.

        ``lattice``: ``"grid"`` (default) the stored grid's (dtau, dx, deta), so the
        Cornelius cubes are the grid cells; ``"default"`` the SurfaceFinder's own
        (0.1 fm, 0.2 fm, 0.2), interpolating between the stored cells; or a tuple.

        ``gpu``: the SurfaceFinder's search (the crossing cubes and Cornelius) on the GPU
        (pyglacier's ``find_freezeout_surface(..., gpu=True)``, a GPU build): the same cubes,
        Cornelius in float, the cells' fields interpolated on the CPU as before.  Only with
        ``lattice="grid"``; elsewhere the SurfaceFinder says so and searches on the CPU.

        ``viscous`` (opt-in; default None: pi^{mu nu} = Pi = 0): ``{"params": transport
        parameters, "gpu": bool}``, pi^{mu nu} and Pi rebuilt from the loaded evolution
        (:func:`pyfnohydro3d.viscous.fill`; parameters from
        :func:`~pyfnohydro3d.viscous.transport_params`).  ``surface_info`` then has
        ``viscous_backend`` ("cpu" or "gpu") and ``seconds_viscous``."""
        if self.grid is None:
            raise RuntimeError("load() an event first")
        if lattice == "grid":
            spacing = (self.grid["dtau"], self.grid["dx"], self.grid["deta"])
        elif lattice == "default":
            spacing = (0.0, 0.0, 0.0)
        else:
            spacing = tuple(float(v) for v in lattice)
        if gpu:
            self.find_freezeout_surface(float(T_sw), *map(float, spacing), gpu=True)
        else:
            self.find_freezeout_surface(float(T_sw), *map(float, spacing))
        visc = None
        if viscous is not None:
            from .viscous import fill
            visc = fill(self, self.eos, viscous["params"], gpu=bool(viscous.get("gpu", False)))
        surf = self.surface_to_numpy()
        # X-SCAPE's SurfaceFinder (PrepareASurfaceCell, glacier X-SCAPE 2154005) leaves the
        # net baryon, charge and strangeness densities unset: memory garbage (seen: 1e18),
        # which iSS reads (Bn in its delta-f).  This fluid carries no charges: zero them.
        from pyglacier.pyjetscape_core import SURFACE_CELL_COLUMNS
        cols = list(SURFACE_CELL_COLUMNS)
        for name in UNSET_COLUMNS:
            surf[:, cols.index(name)] = 0.0
        ie, iP, iT = cols.index("e"), cols.index("P"), cols.index("T")
        info = {"isothermal": bool(isothermal), "T_sw": float(T_sw), "gpu": bool(gpu),
                "viscous": visc is not None}
        if visc is not None:
            info.update(viscous_backend=visc["backend"], seconds_viscous=visc["seconds"])
        if len(surf):
            info.update(e_cells_min=float(surf[:, ie].min()), e_cells_max=float(surf[:, ie].max()))
        if isothermal:
            eos = getattr(self, "eos", None)
            if eos is None:
                raise RuntimeError("an isothermal surface needs the EoS: load() an event first")
            e_sw = float(eos.e_of_T(float(T_sw)))
            P_sw = float(eos.P(e_sw))
            surf[:, ie], surf[:, iP], surf[:, iT] = e_sw, P_sw, float(T_sw)
            info.update(e_sw=e_sw, P_sw=P_sw)
        self.surface_info = info
        return surf
