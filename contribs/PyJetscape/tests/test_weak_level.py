"""The decay level "weak" (jetscape.decays): standard plus the weak decays of Lambda,
Sigma+-, Xi, Omega and K0S, with decay vertices from the lifetimes.  Mechanics only (each
species decays, the long-lived ones stay, four-momentum conserved, proper decay lengths at
c*tau); the level is not validated against data.

Run:  python -m pytest contribs/PyJetscape/tests/test_weak_level.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

try:  # a decay backend: conda's pythia8 / PyPI's pythia8mc, or the core's HadronDecayer
    import pythia8  # noqa: F401
except ImportError:
    pytest.importorskip("pythia8mc")

from jetscape.decays import LEVELS, TESTED_LEVELS, Decayer  # noqa: E402

MASS = {3122: 1.115683, 310: 0.497611, 3222: 1.18937, 3112: 1.197449, 3312: 1.32171,
        3322: 1.31486, 3334: 1.67245, 311: 0.497611, 111: 0.1349768, 211: 0.13957,
        321: 0.493677, 130: 0.497611, 2212: 0.938272, 2112: 0.939565}
WEAK = (3122, 310, 3222, 3112, 3312, 3322, 3334)
CTAU_MM = {3122: 78.9, 310: 26.84}                         # PDG / Pythia tau0 [mm]


def _hadrons(pids, rng, pmax=3.0):
    pid = np.asarray(pids, np.int32)
    p3 = rng.normal(0, pmax / 2, (len(pid), 3))
    m = np.array([MASS[abs(int(q))] for q in pid])
    p = np.column_stack([np.sqrt((p3 ** 2).sum(1) + m ** 2), p3])
    return pid, p


def test_weak_is_a_level_but_not_validated():
    assert "weak" in LEVELS and LEVELS["weak"].tau0_max_mm == 1000.0
    assert "weak" not in TESTED_LEVELS
    assert Decayer("weak").info()["decay_tested"] is False


def test_weak_decays_the_strange_hadrons_and_keeps_the_long_lived():
    rng = np.random.default_rng(3)
    stay = (211, -211, 321, -321, 130, 2212, 2112)
    pid, p = _hadrons(list(WEAK) * 30 + [-3122, -3312, 311, -311, 111] * 30 + list(stay) * 30, rng)
    out = Decayer("weak").decay(pid, p, seed=7)
    fin = np.abs(out["final"]["pid"])
    assert not np.isin(fin, [*WEAK, 311, 111, 221, 3212]).any()
    for q in stay:                                          # the long-lived inputs untouched
        assert (out["final"]["pid"] == q).sum() >= 30
    dec = out["decayed"]
    assert set(np.abs(dec["pid"])) >= set(WEAK) | {311}
    # standard on the same hadrons leaves the weak ones
    std = Decayer("standard").decay(pid, p, seed=7)
    assert np.isin(np.abs(std["final"]["pid"]), list(WEAK)).any()


def test_weak_conserves_four_momentum_at_every_decay():
    rng = np.random.default_rng(5)
    pid, p = _hadrons([3312, 3334, 3222, 3112, 311, -3122] * 40, rng)
    out = Decayer("weak").decay(pid, p, seed=11)
    f, d = out["final"], out["decayed"]
    for i in range(len(d["pid"])):
        kids = np.vstack([np.asarray(f["p"])[f["parent"] == i], np.asarray(d["p"])[d["parent"] == i]])
        np.testing.assert_allclose(kids.sum(0), d["p"][i], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("q", sorted(CTAU_MM))
def test_proper_decay_length_is_c_tau(q):
    """d / (beta gamma) of the decay vertex averages to c*tau0 (exponential: error 1/sqrt(N))."""
    rng = np.random.default_rng(17)
    n = 4000
    pid, p = _hadrons([q] * n, rng)
    out = Decayer("weak").decay(pid, p, x=np.zeros((n, 4)), seed=23)
    d = out["decayed"]
    m = (d["pid"] == q) & (d["parent"] < 0)                 # the input hadrons themselves
    pd = np.asarray(d["p"])[m]
    flight_fm = np.linalg.norm(np.asarray(d["x_decay"])[m][:, 1:], axis=1)
    betagamma = np.linalg.norm(pd[:, 1:], axis=1) / MASS[q]
    proper_mm = flight_fm / betagamma * 1e-12              # fm -> mm
    assert m.sum() == n
    assert proper_mm.mean() == pytest.approx(CTAU_MM[q], rel=5 / np.sqrt(n))   # 5 sigma
