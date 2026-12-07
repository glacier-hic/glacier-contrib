"""The analyses that read hadron files with h5py (after v1.7): oo_bias.read_hadrons / _units
(used by oo_bias, oo_bias_jets, oo_analysis_rhic, auau_raa) and wake_hadrons.Unit decay base-level
files exactly as the jetscape.hadrons_h5 readers do, and read older files as before.

Run:  python -m pytest contribs/PyJetscape/tests/test_analysis_decay_to.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ANA = HERE.parent / "example" / "analysis"
sys.path.insert(0, str(HERE.parent / "python"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ANA / "OO-RHIC"))
sys.path.insert(0, str(ANA))

import test_read_decays as T  # noqa: E402  (a decay backend, _write)
from jetscape.hadrons_h5 import Hadrons  # noqa: E402

h5py = pytest.importorskip("h5py")


def _first_units(h, n):
    """Hadrons h (Hadrons.from_h5) restricted to the first n units: p, pid, pstat, sample offsets."""
    ns = int(h.unit_offsets[n])
    stop = int(h.sample_offsets[ns])
    return (np.asarray(h.p[:stop], np.float64), h.pid[:stop], h.pstat[:stop],
            np.asarray(h.sample_offsets[: ns + 1]))


@pytest.mark.parametrize("n", [1, 2, 3])
def test_read_hadrons_decays_like_the_readers(tmp_path, n):
    import oo_bias as B

    path = T._write(tmp_path / "x_hadrons_jet_frag.h5", "jet_frag", [2, 1, 3], [11, 12, 13])
    with h5py.File(path) as f:
        r = B.read_hadrons(f, n)                        # module default: "auto"
    assert r["level"] == "standard"
    p, pid, pst, so = _first_units(Hadrons.from_h5(path), n)
    np.testing.assert_array_equal(r["p"], p)
    np.testing.assert_array_equal(r["pid"], pid)
    np.testing.assert_array_equal(r["pstat"], pst)
    np.testing.assert_array_equal(r["sample_offsets"], so)
    assert not np.isin(np.abs(r["pid"]), [111, 221, 3212, 311]).any()
    assert r["counts"].sum() == len(r["pid"]) and len(r["counts"]) == n


def test_read_hadrons_legacy_files_as_before(tmp_path):
    import oo_bias as B

    path = T._write(tmp_path / "l_hadrons_jet_frag.h5", "jet_frag", [2, 2], [21, 22], level=None)
    with h5py.File(path) as f:
        r = B.read_hadrons(f, 2)
        g = f["hadrons"]
        stop = int(g["sample_offsets"][int(g["unit_offsets"][2])])
        assert r["level"] is None
        np.testing.assert_array_equal(r["p"], g["p"][:stop].astype(np.float64))
        np.testing.assert_array_equal(r["pid"], g["pid"][:stop])
        # the old _units (stored hadrons, charged filter) is unchanged
        p, counts = B._units(f, 2)
        keep = np.isin(np.abs(g["pid"][:stop]), B.charged_ids())
        np.testing.assert_array_equal(p, g["p"][:stop].astype(np.float64)[keep])
        assert counts.sum() == keep.sum()


def test_decay_to_choices_and_workers(tmp_path):
    import oo_bias as B

    path = T._write(tmp_path / "c_hadrons_bulk_bg.h5", "bulk_bg", [1, 2], [31, 32])
    with h5py.File(path) as f:
        stored = B.read_hadrons(f, 2, decay_to=None)
        kept = B.read_hadrons(f, 2, decay_to=[111])
    assert stored["level"] is None and (np.abs(stored["pid"]) == 111).any()
    assert (np.abs(kept["pid"]) == 111).any() and not (np.abs(kept["pid"]) == 221).any()
    old = B.DECAY_TO
    try:
        kw = B.pool_kwargs([path])
        B._init_worker(None)                            # what a worker does with initargs
        with h5py.File(path) as f:
            assert B.read_hadrons(f, 2)["level"] is None
        assert kw["initargs"] == (old,)
    finally:
        B.DECAY_TO = old


def test_wake_hadrons_unit_decays_like_the_readers(tmp_path):
    pytest.importorskip("scipy")                        # wake_observables
    import wake_hadrons as W

    path = T._write(tmp_path / "w_hadrons_bulk_jet.h5", "bulk_jet", [3, 2], [41, 42])
    h = Hadrons.from_h5(path)
    with h5py.File(path) as f:
        dec = W.file_decay(f, "auto")
        assert dec is not None and dec[0] == "standard"
        for u in range(2):
            unit = W.Unit(f, u, dec)
            for k in range(int(h.samples_per_unit[u])):
                ev = h.sample_event(u, k)
                m = unit.sample == k
                np.testing.assert_array_equal(unit.pid[m], ev["pid"])
                np.testing.assert_allclose(unit.E[m], np.asarray(ev["p"], np.float64)[:, 0])
        stored = W.Unit(f, 0, W.file_decay(f, None))
        assert (np.abs(stored.pid) == 111).any()
    legacy = T._write(tmp_path / "wl_hadrons_bulk_jet.h5", "bulk_jet", [1], [43], level=None)
    with h5py.File(legacy) as f:
        assert W.file_decay(f, "auto") is None
