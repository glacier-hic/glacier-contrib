"""
pyfnohydro3d.live -- the evolution predicted live by a trained FNO (glacier-ml-fno's
``glacierfno.inference.FnoPredictor``), with no prediction file in between.

    from pyfnohydro3d.live import LiveFnoEvolution
    live = LiveFnoEvolution("AuAu_0_10_v1_test_0001.h5", "runs/larger_check/U800_s2")
    for row, ev, seconds in live.iter_events([0, 1]):
        hydro.load(ev, live.grid, eos)      # as an EvolutionFile event
    hadronize_file(live, "out/..._U800_s2_live_hadrons.h5")   # the whole chain, in one process

Each event is predicted on the GPU from the initial frame of the same event of a
hydro-evolution file (MUSIC's), cropped as the run's training cropped it
(``FnoPredictor.training_view``), and handed over as a float32 ``(4, nx, ny, neta, ntau)``
array in physical units: what :class:`~pyfnohydro3d.evolution.EvolutionFile` gives for a
prediction file.  Only the initial frame is read from the file.

With the same batch size and event order as ``workflow_torch/predict.py`` (default 2, the
file's rows in order) the live evolution equals that prediction file bit for bit (checked:
MV_s2 and B0_s2 on AuAu_0_10_v1_test_0001).  Another batch size changes the cuFFT plans:
single cells with e > 0.3 GeV/fm^3 move by up to 0.6 % in e (99.9 % of them below
0.2 %), velocities by up to 1e-3.

Needs glacierfno importable (glacier-ml-fno's ``python/`` and its neuraloperator fork) and
torch; the rest of pyfnohydro3d does not.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .evolution import GRID_KEYS, EvolutionFile

__all__ = ["LiveFnoEvolution", "EVOLUTION_SOURCE"]

#: what the hadron files' ``evolution_source`` says for a live prediction
EVOLUTION_SOURCE = "fno_live"


class LiveFnoEvolution:
    """Events of a hydro-evolution file, predicted live from their initial frames.

    ``source``: an :class:`EvolutionFile` or its path (MUSIC's file: its initial frames are
    the input, its attributes the provenance); ``predictor``: a ``FnoPredictor`` or a run
    directory (then built with ``checkpoint``, ``device``, ``v_max``, ``vacuum_e_min``, as
    ``predict.py`` builds it); ``batch_size``: events per forward pass in
    :meth:`iter_events`.

    Has what :func:`~pyfnohydro3d.hadronize.hadronize_file` reads of an evolution:
    ``path``, ``attrs``, ``grid``, ``nevents``, ``label``, ``evolution_source``,
    :meth:`event` and :meth:`iter_events`."""

    evolution_source = EVOLUTION_SOURCE
    is_prediction = True

    def __init__(self, source, predictor, *, batch_size=2, checkpoint="best", device=None,
                 v_max=None, vacuum_e_min=None, h5_key="arr", log=None):
        self.source = source if isinstance(source, EvolutionFile) else EvolutionFile(source, key=h5_key)
        if isinstance(predictor, (str, Path)):
            from glacierfno.inference import FnoPredictor
            predictor = FnoPredictor.from_run(predictor, checkpoint=checkpoint, device=device,
                                              v_max=v_max, vacuum_e_min=vacuum_e_min, log=log)
        self.predictor = predictor
        self.batch_size = int(batch_size)
        src = self.source
        shape = src.shape[1:]
        self.slices, eff, self.n_tau = predictor.training_view(
            {k: src.grid[k] for k in GRID_KEYS}, shape)
        sl = self.slices
        self.t0 = range(*sl["tauslice"].indices(int(shape[-1])))[0]
        n = lambda s, length: len(range(*s.indices(int(length))))      # noqa: E731
        self.grid = {k: float(eff[k]) for k in GRID_KEYS}
        self.grid.update(nx=n(sl["xyslice"], shape[1]), ny=n(sl["xyslice"], shape[2]),
                         neta=n(sl["etaslice"], shape[3]), ntau=int(self.n_tau))
        self.path = src.path
        self.nevents = src.nevents
        info = dict(predictor.info)
        run = Path(info.get("model_dir", "")).parent.name
        self._label = f"FNO live (glacier-ml-fno FnoPredictor): {run} {info.get('checkpoint_type', '')}"
        self.attrs = dict(src.attrs)
        self.attrs.update(hydro=self._label, source_hydro=src.label,
                          evolution_source=EVOLUTION_SOURCE,
                          source_file=str(Path(src.path).resolve()),
                          fno_info=json.dumps(info), fno_batch_size=self.batch_size)
        for k in GRID_KEYS:                     # the cropped grid, as a prediction file's
            self.attrs[k] = self.grid[k]

    @property
    def label(self) -> str:
        return self._label

    # -- the input ---------------------------------------------------------------------
    def initial_frame(self, rows) -> np.ndarray:
        """The initial frames of source rows: float32 ``(B, 4, nx, ny, neta)``, cropped as
        in training; read alone, not the whole evolution."""
        import h5py
        try:
            import hdf5plugin  # noqa: F401
        except ImportError:
            pass
        sl = self.slices
        with h5py.File(self.source.path, "r") as f:
            ds = f[self.source.key]
            return np.stack([np.asarray(ds[int(r), :, sl["xyslice"], sl["xyslice"],
                                           sl["etaslice"], self.t0], dtype=np.float32)
                             for r in rows])

    # -- the evolution ------------------------------------------------------------------
    def predict(self, ic) -> np.ndarray:
        """The physical evolution ``(B, 4, nx, ny, neta, ntau)`` from initial frames ``ic``
        ``(B, 4, nx, ny, neta)`` on this grid (e.g. handed over from MUSIC)."""
        return self.predictor.predict(np.asarray(ic, dtype=np.float32), grid=self.grid,
                                      n_tau=self.n_tau, batch_size=self.batch_size)

    def event(self, i) -> np.ndarray:
        """Event ``i`` alone (a forward pass of one event): ``(4, nx, ny, neta, ntau)``."""
        if not 0 <= int(i) < self.nevents:
            raise IndexError(f"event {i} of {self.nevents} in {self.source.path}")
        return self.predictor.predict(self.initial_frame([i]), grid=self.grid,
                                      n_tau=self.n_tau, batch_size=1)[0]

    def iter_events(self, rows=None):
        """``(row, evolution, seconds)`` per event, ``batch_size`` events per forward pass;
        ``seconds`` is the batch's time (reading the frames and predicting) per event."""
        rows = list(range(self.nevents)) if rows is None else [int(r) for r in rows]
        for s in range(0, len(rows), self.batch_size):
            batch = rows[s:s + self.batch_size]
            t0 = time.time()
            evo = self.predict(self.initial_frame(batch))
            dt = (time.time() - t0) / len(batch)
            for r, ev in zip(batch, evo):
                yield r, ev, dt
            del evo

    def __len__(self):
        return self.nevents

    def __repr__(self):
        g = self.grid
        return (f"<LiveFnoEvolution {Path(self.source.path).name}: {self.nevents} event(s), "
                f"{g['nx']}x{g['ny']}x{g['neta']}x{g['ntau']}, {self.label}, "
                f"batch {self.batch_size}>")
