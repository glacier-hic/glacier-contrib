"""
tests/test_hydro_start_time.py

FluidDynamics' hydro start time is what Matter and LBT use as their tStart (the start of the
medium interaction, GetHydroTau0Signal) with <Eloss><tStartFromHydro> 1 (X-SCAPE's only rule up
to js-contrib v1.6; the default now is <Eloss><tStart>), so it must be defined from the moment a
hydro module exists: 0 until the module sets it (MpiMusic: MUSIC's tau0 after each run, X-SCAPE branch
tstart_hydro_tau0).  Before, the members were left uninitialised, and a module made in memory
another one had freed inherited that one's value.  Needs the compiled extension.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
# a pyjetscape_core that is there but does not load is an error, not a skip
core = pytest.importorskip("jetscape.pyjetscape_core", exc_type=ModuleNotFoundError)


def test_a_new_hydro_module_starts_at_zero():
    for _ in range(5):
        m = core.create_module("MUSIC")
        assert m.GetHydroStartTime() == 0.0
        assert m.GetHydroEndTime() == 0.0
        # dirty the memory this module leaves behind for the next one (the base class's
        # setter: no MUSIC object exists before Init)
        core.FluidDynamics.SetHydroStartTime(m, 3.7)
        assert m.GetHydroStartTime() == pytest.approx(3.7)
        del m
