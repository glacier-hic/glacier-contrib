"""
tests/test_decays.py

jetscape.decays (decay-history plan, Phase A step 2): decays of base-level hadrons with
history on the pythia8 Python module.  Only the levels "base" and "standard" are tested
(TESTED_LEVELS); the others are labelled implemented but untested.  Needs the pythia8
module (pip install pythia8mc, or conda's pythia8); skipped without it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

try:  # conda-forge's pythia8, or PyPI's pythia8mc (the same bindings)
    import pythia8  # noqa: F401
except ImportError:
    pytest.importorskip("pythia8mc")

from jetscape.decays import LEVELS, TESTED_LEVELS, Decayer, decay_seed  # noqa: E402

M = {111: 0.138, 221: 0.5478, 3212: 1.1926, 311: 0.4976, 310: 0.4976, 3122: 1.1157,
     3312: 1.3217, 211: 0.1396, -211: 0.1396, 321: 0.4937, 2212: 0.9383}


def _hadrons(pids, seed=1, pmax=5.0):
    """Hadrons with random momenta, on their mass shell, at random positions [fm]."""
    rng = np.random.default_rng(seed)
    pids = np.asarray(pids, np.int32)
    p3 = rng.normal(0.0, pmax / 2.0, (len(pids), 3))
    m = np.array([M[abs(int(q))] if abs(int(q)) in M else M[int(q)] for q in pids])
    p = np.column_stack([np.sqrt((p3 ** 2).sum(1) + m ** 2), p3])
    x = np.column_stack([rng.uniform(1, 10, len(pids)), rng.normal(0, 3, (len(pids), 3))])
    return pids, p, x


@pytest.fixture(scope="module")
def standard():
    return Decayer("standard")


def test_decay_seed_deterministic_and_in_range():
    s = decay_seed(12345, 3)
    assert s == decay_seed(12345, 3)
    assert 1 <= s < 900_000_000
    assert len({decay_seed(12345, k) for k in range(100)}) == 100
    assert decay_seed(12345, 0, stream=1) != decay_seed(12345, 0)


def test_tested_levels_are_known():
    assert set(TESTED_LEVELS) <= set(LEVELS)
    assert Decayer("standard").tested and Decayer("base").tested
    assert not Decayer("standard", stable=[111]).tested
    with pytest.raises(ValueError):
        Decayer("no_such_level")


def test_base_is_identity():
    pid, p, x = _hadrons([111, 221, 3212, 311, 211], seed=2)
    out = Decayer("base").decay(pid, p, x=x, pstat=[0, 0, 0, -1, 0])
    f = out["final"]
    assert out["decay_backend"] == "none"
    assert len(out["decayed"]["pid"]) == 0
    np.testing.assert_array_equal(f["pid"], pid)
    np.testing.assert_array_equal(f["p"], p)
    np.testing.assert_array_equal(f["parent"], -1)
    np.testing.assert_array_equal(f["pstat"], [0, 0, 0, -1, 0])


def test_standard_decays_base_level_species(standard):
    pid, p, x = _hadrons([111] * 200 + [221] * 100 + [3212] * 50 + [311] * 100, seed=3)
    out = standard.decay(pid, p, x=x, seed=decay_seed(1, 0))
    fin = set(np.abs(out["final"]["pid"]).tolist())
    assert not fin & {111, 221, 3212, 311}          # all decayed at c*tau0 < 10 mm
    assert 22 in fin and 3122 in fin and 211 in fin  # gamma, Lambda (from Sigma0), pions
    assert fin & {310, 130}                          # K0 -> K0S / K0L
    assert set(out["decayed"]["pid"].tolist()) >= {111, 221, 3212, 311}


def test_standard_keeps_long_lived(standard):
    pid, p, x = _hadrons([310, 3122, 3312, 211, -211, 321, 2212], seed=4)
    out = standard.decay(pid, p, x=x, seed=5)
    assert len(out["decayed"]["pid"]) == 0
    np.testing.assert_array_equal(out["final"]["pid"], pid)
    np.testing.assert_array_equal(out["final"]["p"], p)


def test_four_momentum_conserved_per_decay(standard):
    pid, p, x = _hadrons([111] * 50 + [221] * 50 + [3212] * 20 + [311] * 30, seed=6)
    out = standard.decay(pid, p, x=x, seed=7)
    f, d = out["final"], out["decayed"]
    np.testing.assert_allclose(f["p"].sum(0), p.sum(0), rtol=1e-9, atol=1e-9)
    # each decayed hadron = the sum of its direct daughters (final or decayed)
    for k in range(len(d["pid"])):
        kids = np.vstack([f["p"][f["parent"] == k], d["p"][d["parent"] == k]])
        np.testing.assert_allclose(kids.sum(0), d["p"][k], rtol=1e-6, atol=1e-9)


def test_parent_chain_eta_to_pi0_to_photons(standard):
    pid, p, x = _hadrons([221] * 300, seed=8)
    out = standard.decay(pid, p, x=x, seed=9)
    f, d = out["final"], out["decayed"]
    gam = np.flatnonzero(f["pid"] == 22)
    two_step = [g for g in gam if f["parent"][g] >= 0
                and d["pid"][f["parent"][g]] == 111
                and d["parent"][f["parent"][g]] >= 0
                and d["pid"][d["parent"][f["parent"][g]]] == 221]
    assert two_step, "eta -> pi0 -> gamma gamma chains expected"
    # origin points at the input row every product descends from
    assert np.all(pid[f["origin"]] == 221)


def test_same_seed_same_output_other_seed_differs(standard):
    pid, p, x = _hadrons([111] * 100 + [221] * 50, seed=10)
    a = standard.decay(pid, p, x=x, seed=11)
    b = standard.decay(pid, p, x=x, seed=11)
    c = standard.decay(pid, p, x=x, seed=12)
    for k in ("pid", "p", "x", "parent", "origin"):
        np.testing.assert_array_equal(a["final"][k], b["final"][k])
    assert not np.array_equal(a["final"]["p"], c["final"]["p"])


def test_holes_stay_holes(standard):
    pid, p, x = _hadrons([111, 221, 311, 3212], seed=13)
    out = standard.decay(pid, p, x=x, pstat=[-1, -822, 0, 11], seed=14)
    f, d = out["final"], out["decayed"]
    np.testing.assert_array_equal(f["pstat"], np.array([-1, -822, 0, 11])[f["origin"]])
    np.testing.assert_array_equal(d["pstat"], np.array([-1, -822, 0, 11])[d["origin"]])


def test_iss_mass_kept_rounded_mass_reset(standard):
    pid, p, x = _hadrons([111] * 10, seed=15)            # iSS pi0 at 0.138 GeV
    out = standard.decay(pid, p, x=x, seed=16)
    assert out["n_mass_reset"] == 0
    d = out["decayed"]
    m = np.sqrt(d["p"][:, 0] ** 2 - (d["p"][:, 1:] ** 2).sum(1))
    np.testing.assert_allclose(m, 0.138, rtol=1e-6)
    bad = p.copy()
    bad[:, 0] = np.sqrt((bad[:, 1:] ** 2).sum(1)) * (1 + 1e-9)   # mass ~ 0 after rounding
    out = standard.decay(pid, bad, x=x, seed=16)
    assert out["n_mass_reset"] == 10


def test_decay_vertices(standard):
    pid, p, x = _hadrons([111] * 50, seed=17)
    out = standard.decay(pid, p, x=x, seed=18)
    f, d = out["final"], out["decayed"]
    np.testing.assert_allclose(d["x"], x[d["origin"]], rtol=1e-9, atol=1e-6)
    assert np.all(d["x_decay"][:, 0] > d["x"][:, 0])           # decays later in time
    # the photons start where their pi0 decayed
    np.testing.assert_allclose(f["x"], d["x_decay"][f["parent"]], rtol=1e-9, atol=1e-6)


def test_info_records_backend_and_version(standard):
    info = standard.info()
    assert info["decay_backend"] in ("core", "pythia8")  # auto: core when importable
    assert info["decay_pythia_version"] is not None
    assert info["decay_level"] == "standard" and info["decay_tested"]


def test_without_vertices_same_particles_positions_from_input(standard):
    pid, p, x = _hadrons([111] * 40 + [221] * 20, seed=19)
    a = standard.decay(pid, p, x=x, seed=20, vertices=False)
    f, d = a["final"], a["decayed"]
    np.testing.assert_allclose(f["p"].sum(0), p.sum(0), rtol=1e-9, atol=1e-9)
    np.testing.assert_array_equal(f["x"], x[f["origin"]])
    assert np.isnan(d["x_decay"]).all()


def test_core_backend_matches_pythia8_module():
    """The C++ backend (pyjetscape_core.HadronDecayer) and the pythia8 module take the same
    steps, so with the same Pythia version, seed and input order the output is identical.
    Skipped where the installed core has no HadronDecayer (older builds)."""
    from jetscape.decays import _core_module
    core = _core_module()
    if core is None:
        pytest.skip("pyjetscape_core without HadronDecayer")
    py = Decayer("standard", backend="pythia8")
    cc = Decayer("standard", backend="core")
    if cc.pythia_version != py.pythia_version:
        pytest.skip(f"Pythia versions differ: core {cc.pythia_version}, "
                    f"module {py.pythia_version}")
    pid, p, x = _hadrons([111] * 300 + [221] * 100 + [3212] * 50 + [311] * 100 + [211] * 200,
                         seed=21)
    pstat = np.where(np.arange(len(pid)) % 7 == 0, -1, 11)
    for vertices in (True, False):
        a = py.decay(pid, p, x=x, pstat=pstat, seed=22, vertices=vertices)
        b = cc.decay(pid, p, x=x, pstat=pstat, seed=22, vertices=vertices)
        for part in ("final", "decayed"):
            for k in a[part]:
                np.testing.assert_array_equal(a[part][k], b[part][k], err_msg=f"{part}/{k}")


def test_a_hadron_decays_alike_alone_in_an_event_and_reordered(standard):
    """Per-hadron seeds: a hadron's decay depends only on itself and the sample seed, so the
    two legs of correlated sampling (identical hadrons, different neighbours) decay alike."""
    pid, p, x = _hadrons([111, 221, 211, 3212, 111, 311], seed=23)
    whole = standard.decay(pid, p, x=x, seed=24)
    perm = np.array([5, 2, 0, 4, 1, 3])
    shuffled = standard.decay(pid[perm], p[perm], x=x[perm], seed=24)
    for i in (0, 1, 3, 4):                                  # the ones that decay
        alone = standard.decay(pid[i:i + 1], p[i:i + 1], x=x[i:i + 1], seed=24)
        for res, row in ((whole, i), (shuffled, int(np.flatnonzero(perm == i)[0]))):
            got = np.sort(res["final"]["p"][res["final"]["origin"] == row], axis=0)
            want = np.sort(alone["final"]["p"], axis=0)
            np.testing.assert_array_equal(got, want)
