"""
pyfnohydro3d.evolution -- one event of a hydro-evolution file (glacier's production layout,
``pyglacier.evolution_layout``): ``arr`` (events, 4, nx, ny, neta, ntau), channels
(e, vx, vy, vz) with Cartesian lab velocities, the grid in the root attributes.

MUSIC's files and glacier-ml-fno's prediction files (``workflow_torch/predict.py``) have the
same layout, so both are read here by the same code.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = ["EvolutionFile", "GRID_KEYS"]

GRID_KEYS = ("x_min", "dx", "y_min", "dy", "eta_min", "deta", "tau_min", "dtau")


class EvolutionFile:
    """A hydro-evolution file, read one event at a time.

    ``grid`` holds the cell-centre origins and steps (``x_min``, ``dx``, ... ``tau_min``,
    ``dtau``) and the counts ``nx, ny, neta, ntau``; ``attrs`` all root attributes;
    ``is_prediction`` whether glacier-ml-fno wrote it."""

    def __init__(self, path, key="arr"):
        import h5py
        try:                                   # Blosc, the productions' default
            import hdf5plugin  # noqa: F401
        except ImportError:
            pass
        self.path = str(Path(path))
        self.key = key
        with h5py.File(self.path, "r") as f:
            self.attrs = dict(f.attrs)
            ds = f[key]
            self.shape = tuple(ds.shape)
            self.ntau_freezeout = f["ntau_freezeout"][:] if "ntau_freezeout" in f else None
        n, c, nx, ny, neta, ntau = self.shape
        if c != 4:
            raise ValueError(f"{self.path}: {key} has {c} channels, expected 4 (e, vx, vy, vz)")
        self.nevents = n
        self.grid = {k: float(self.attrs[k]) for k in GRID_KEYS}
        self.grid.update(nx=nx, ny=ny, neta=neta, ntau=ntau)

    @property
    def is_prediction(self) -> bool:
        v = self.attrs.get("evolution_source", "")
        return (v.decode() if isinstance(v, bytes) else str(v)) == "fno_prediction"

    @property
    def evolution_source(self) -> str:
        """``"fno_prediction"`` for a glacier-ml-fno prediction file, else ``"hydro"``."""
        return "fno_prediction" if self.is_prediction else "hydro"

    @property
    def label(self) -> str:
        v = self.attrs.get("hydro", "")
        return v.decode() if isinstance(v, bytes) else str(v)

    def event(self, i) -> np.ndarray:
        """Event ``i``: float32 ``(4, nx, ny, neta, ntau)``, physical units."""
        import h5py
        if not 0 <= int(i) < self.nevents:
            raise IndexError(f"event {i} of {self.nevents} in {self.path}")
        with h5py.File(self.path, "r") as f:
            return np.asarray(f[self.key][int(i)], dtype=np.float32)

    def iter_events(self, rows=None):
        """``(row, evolution, seconds)`` per event, ``seconds`` the time to read it (the
        same interface as :class:`~pyfnohydro3d.live.LiveFnoEvolution`)."""
        import time
        rows = range(self.nevents) if rows is None else rows
        for r in rows:
            t0 = time.time()
            ev = self.event(r)
            yield int(r), ev, time.time() - t0

    def __len__(self):
        return self.nevents

    def __repr__(self):
        g = self.grid
        return (f"<EvolutionFile {Path(self.path).name}: {self.nevents} event(s), "
                f"{g['nx']}x{g['ny']}x{g['neta']}x{g['ntau']}, {self.label or 'hydro ?'}>")
