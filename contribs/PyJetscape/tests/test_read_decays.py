"""
tests/test_read_decays.py

Decays when reading (decay-history plan, step 4a; branch decay_hist_hepmc3): decay_to in
Hadrons.from_h5, HadronFile, JetEvents (HadronFileReader passes it on).  Synthetic
base-level files with hadrons that decay (pi0, eta, Sigma0, K0).  Needs Pythia (the
compiled core or Pythia's Python module); skipped without it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

try:  # a decay backend: conda's pythia8 / PyPI's pythia8mc, or the core's HadronDecayer
    import pythia8  # noqa: F401
except ImportError:
    pytest.importorskip("pythia8mc")

from jetscape.hadrons_h5 import HadronFile, HadronH5Writer, Hadrons, JetEvents  # noqa: E402

M = {111: 0.138, 221: 0.5478, 3212: 1.1926, 311: 0.4976, 211: 0.1396, 2212: 0.9383}


def _sample(rng, n=40):
    pid = rng.choice([111, 221, 3212, 311, 211, -211, 2212], n).astype(np.int32)
    p3 = rng.normal(0, 1.5, (n, 3))
    m = np.array([M[abs(int(q))] for q in pid])
    p = np.column_stack([np.sqrt((p3 ** 2).sum(1) + m ** 2), p3]).astype(np.float32)
    x = np.column_stack([rng.uniform(5, 12, n), rng.normal(0, 4, (n, 3))]).astype(np.float32)
    return {"pid": pid, "pstat": np.zeros(n, np.int32), "p": p, "x": x}


def _write(path, tag, samples_per_unit, seeds, level="base", units=None, extra=None):
    """One hadron file: units[u] holds samples_per_unit[u] samples."""
    w = HadronH5Writer(str(path), tag=tag, n_samples=max(samples_per_unit),
                       attrs={"source": "x", **({"decay_level": level} if level else {})})
    for u, (ns, seed) in enumerate(zip(samples_per_unit, seeds)):
        w.append_unit(units[u] if units else [_sample(np.random.default_rng(10 * u + k))
                                             for k in range(ns)],
                      unit=u, event=u, seed=seed, **(extra[u] if extra else {}))
    w.close(complete=True)
    return str(path)


def _final_sum(ev):
    return np.asarray(ev["p"], np.float64).sum(0)


def test_decay_to_standard_leaves_no_base_species_and_conserves_momentum(tmp_path):
    path = _write(tmp_path / "b.h5", "bulk_bg", [2, 3], [11, 12])
    stored = Hadrons.from_h5(path, decay_to="base")
    h = Hadrons.from_h5(path, decay_to="standard")
    assert not np.isin(np.abs(h.pid), [111, 221, 3212, 311]).any()
    assert (np.abs(h.pid) == 22).any() and h.decay_info["decay_level"] == "standard"
    for u in range(2):
        for k in range(int(h.samples_per_unit[u])):
            a, b = stored.sample_event(u, k), h.sample_event(u, k)
            np.testing.assert_allclose(_final_sum(b), _final_sum(a), rtol=1e-5, atol=1e-4)
            d = b["decayed"]
            # every decayed hadron = the sum of its direct daughters
            for i in range(len(d["pid"])):
                kids = np.vstack([np.asarray(b["p"], np.float64)[b["parent"] == i],
                                  d["p"][d["parent"] == i]])
                np.testing.assert_allclose(kids.sum(0), d["p"][i], rtol=1e-4, atol=1e-4)


def test_readers_agree_and_rereads_repeat(tmp_path):
    path = _write(tmp_path / "j.h5", "bulk_jet", [3, 2], [21, 22])
    h1 = Hadrons.from_h5(path, decay_to="standard")
    h2 = Hadrons.from_h5(path, decay_to="standard")
    with HadronFile(path, decay_to="standard") as hf:
        for u in range(2):
            for k in range(int(h1.samples_per_unit[u])):
                a, b, c = h1.sample_event(u, k), h2.sample_event(u, k), hf.sample_event(u, k)
                for key in ("pid", "pstat", "p", "x", "parent"):
                    np.testing.assert_array_equal(a[key], b[key])
                    np.testing.assert_array_equal(a[key], c[key])
                for key in a["decayed"]:
                    np.testing.assert_array_equal(a["decayed"][key], c["decayed"][key])


def test_correlated_legs_decay_identical_hadrons_identically(tmp_path):
    rng = np.random.default_rng(5)
    common = _sample(rng, 30)
    extra = _sample(rng, 6)                                 # the wake: only in the jet leg
    jet = {k: np.concatenate([extra[k], common[k]]) for k in common}
    # common seeds: the jet leg's unit seed is its background's (hadronizer.bulk_jet_seed)
    pj = _write(tmp_path / "s_hadrons_bulk_jet.h5", "bulk_jet", [1], [77], units=[[jet]])
    pb = _write(tmp_path / "s_hadrons_bulk_bg.h5", "bulk_bg", [1], [77], units=[[common]])
    ej = HadronFile(pj, decay_to="standard").sample_event(0, 0)
    eb = HadronFile(pb, decay_to="standard").sample_event(0, 0)
    key = lambda e: sorted(map(tuple, np.round(np.asarray(e["p"], np.float64), 5)))
    jet_products = set(key(ej))
    assert set(key(eb)) <= jet_products                    # every bg product is in the jet leg


def test_jet_event_links_survive_the_concatenation(tmp_path):
    stem = tmp_path / "e"
    _write(f"{stem}_hadrons_bulk_jet.h5", "bulk_jet", [2, 2], [31, 32])
    _write(f"{stem}_hadrons_jet_frag.h5", "jet_frag", [1, 1], [41, 42])
    with JetEvents(bulk_jet=f"{stem}_hadrons_bulk_jet.h5",
                   jet_frag=f"{stem}_hadrons_jet_frag.h5", decay_to="standard") as je:
        ev = je.jet_event(1, 1)
        d = ev["decayed"]
        assert len(ev["parent"]) == len(ev["pid"]) == len(ev["origin"])
        assert len(d["pid"]) == len(ev["decayed_origin"])
        for i in range(len(d["pid"])):
            kids = np.vstack([np.asarray(ev["p"], np.float64)[ev["parent"] == i],
                              d["p"][d["parent"] == i]])
            np.testing.assert_allclose(kids.sum(0), d["p"][i], rtol=1e-4, atol=1e-4)
            # a product and its mother come from the same part (bulk or fragment)
            assert set(ev["origin"][ev["parent"] == i]) <= {ev["decayed_origin"][i]}


def test_legacy_files_read_as_before_and_can_be_decayed(tmp_path):
    path = _write(tmp_path / "l.h5", "bulk_bg", [1], [51], level=None)
    as_before = Hadrons.from_h5(path)
    assert as_before.parent is None and (np.abs(as_before.pid) == 111).any()
    h = Hadrons.from_h5(path, decay_to="standard")
    assert not (np.abs(h.pid) == 111).any()


def test_a_pid_list_keeps_those_species(tmp_path):
    path = _write(tmp_path / "p.h5", "bulk_bg", [1], [61])
    h = Hadrons.from_h5(path, decay_to=[111])
    assert (np.abs(h.pid) == 111).any() and not (np.abs(h.pid) == 221).any()


def test_per_file_type_levels(tmp_path):
    """decay_to as a dict: the jet fragments decayed, the bulk as stored (decay_for)."""
    from jetscape.hadrons_h5 import HadronFileReader, decay_for, decay_levels

    stem = tmp_path / "e"
    _write(f"{stem}_hadrons_bulk_jet.h5", "bulk_jet", [1], [31])
    _write(f"{stem}_hadrons_jet_frag.h5", "jet_frag", [1], [41])
    mixed = {"jet_frag": "standard", "bulk_jet": "base"}
    with JetEvents(bulk_jet=f"{stem}_hadrons_bulk_jet.h5",
                   jet_frag=f"{stem}_hadrons_jet_frag.h5", decay_to=mixed) as je:
        ev = je.jet_event(0, 0)
        bulk, frag = ev["origin"] == 0, ev["origin"] == 1
        assert np.isin(np.abs(ev["pid"][bulk]), [111, 221]).any()      # bulk as stored
        assert not np.isin(np.abs(ev["pid"][frag]), [111, 221, 3212, 311]).any()
        assert (ev["parent"][bulk] == -1).all() and (ev["parent"][frag] >= 0).any()
        assert set(ev["decayed_origin"]) <= {1}
    # the same as decaying each file on its own
    a = HadronFile(f"{stem}_hadrons_jet_frag.h5", decay_to="standard").sample_event(0, 0)
    b = HadronFile(f"{stem}_hadrons_jet_frag.h5", decay_to=mixed).sample_event(0, 0)
    np.testing.assert_array_equal(a["p"], b["p"])
    # "default" covers the types not named; a type with neither is "auto" (base -> standard)
    assert decay_for({"default": "standard", "bulk_bg": "base"}, "jet_frag") == "standard"
    assert decay_levels({"default": "standard", "bulk_bg": "base"}, ("bulk_bg", "jet_frag")) == \
        {"bulk_bg": "base", "jet_frag": "standard"}
    assert HadronFile(f"{stem}_hadrons_bulk_jet.h5", decay_to={"jet_frag": "base"}).decay_to == \
        "standard"
    with pytest.raises(ValueError, match="unknown file type"):
        HadronFile(f"{stem}_hadrons_jet_frag.h5", decay_to={"jetfrag": "standard"})
    h = Hadrons.from_h5(f"{stem}_hadrons_bulk_jet.h5", decay_to=mixed)
    assert np.isin(np.abs(h.pid), [111]).any() and h.decay_info is None


def test_default_decays_base_files_to_standard_and_says_so_once(tmp_path, capsys):
    """decay_to "auto" (the default): base-level files decayed to standard, one info line per
    process; legacy files as stored; decay_to=None reads base files as stored."""
    import jetscape.hadrons_h5 as H

    H._AUTO_ANNOUNCED.clear()
    pb = _write(tmp_path / "b.h5", "bulk_bg", [1], [11])
    pl = _write(tmp_path / "l.h5", "bulk_bg", [1], [11], level=None)
    a = HadronFile(pb).sample_event(0, 0)
    b = HadronFile(pb, decay_to="standard").sample_event(0, 0)
    np.testing.assert_array_equal(a["p"], b["p"])
    assert not np.isin(np.abs(a["pid"]), [111, 221]).any() and "parent" in a
    Hadrons.from_h5(pb)                                       # a second base file read: no new line
    err = capsys.readouterr().err
    assert err.count("info:") == 1 and "decayed to 'standard'" in err
    legacy = HadronFile(pl).sample_event(0, 0)
    assert np.isin(np.abs(legacy["pid"]), [111]).any() and "parent" not in legacy
    stored = HadronFile(pb, decay_to=None).sample_event(0, 0)
    assert np.isin(np.abs(stored["pid"]), [111]).any()
    assert capsys.readouterr().err == ""


def test_parse_decay_to():
    from jetscape.hadrons_h5 import AUTO, parse_decay_to

    assert parse_decay_to("auto") == AUTO and parse_decay_to("") == AUTO
    assert parse_decay_to("stored") is None and parse_decay_to("none") is None
    assert parse_decay_to("standard") == "standard" and parse_decay_to("pi0_stable") == "pi0_stable"
    assert parse_decay_to("111,221") == [111, 221] and parse_decay_to("111") == [111]
    assert parse_decay_to("jet_frag=standard,bulk_bg=stored") == {"jet_frag": "standard",
                                                                  "bulk_bg": None}
    with pytest.raises(ValueError, match="unknown file type"):
        parse_decay_to("jetfrag=standard")


# ── HadronArray.from_h5(decay_to=...) (after v1.7) ───────────────────────────────────
def _same_events(arr, h):
    """A HadronArray and a Hadrons of the same file: the same final hadrons and history."""
    for key in ("pid", "pstat", "p", "x", "parent"):
        np.testing.assert_array_equal(np.asarray(getattr(arr, key)), np.asarray(getattr(h, key)))
    np.testing.assert_array_equal(arr.sample_offsets, h.sample_offsets)
    np.testing.assert_array_equal(arr.decayed_offsets, h.decayed_offsets)
    for key in h.decayed:
        np.testing.assert_array_equal(arr.decayed[key], h.decayed[key])


def test_hadron_array_decays_like_the_readers(tmp_path):
    from jetscape import HadronArray

    path = _write(tmp_path / "a_bulk_jet.h5", "bulk_jet", [3, 2], [81, 82])
    arr = HadronArray.from_h5(path)                       # default "auto": base -> standard
    assert arr.info["decay_level"] == "standard"
    assert not np.isin(np.abs(arr.pid), [111, 221, 3212, 311]).any()
    _same_events(arr, Hadrons.from_h5(path))
    # read as stored, then decayed in memory: the same
    raw = HadronArray.from_h5(path, decay_to=None)
    assert raw.parent is None and (np.abs(raw.pid) == 111).any()
    _same_events(raw.decayed_to("standard"), Hadrons.from_h5(path, decay_to="standard"))
    with pytest.raises(ValueError, match="already decayed"):
        arr.decayed_to("pi0_stable")
    # to_hadrons keeps the history
    h = arr.to_hadrons()
    assert h.parent is not None and len(h.decayed["pid"]) == len(arr.decayed["pid"])


def test_hadron_array_units_decay_with_their_own_seeds(tmp_path):
    from jetscape import HadronArray

    path = _write(tmp_path / "u_bulk_bg.h5", "bulk_bg", [2, 3, 1], [91, 92, 93])
    full = HadronArray.from_h5(path, decay_to="standard")
    one = HadronArray.from_h5(path, units=[1], decay_to="standard")
    s0, s1 = full.info["unit_offsets"][1], full.info["unit_offsets"][2]
    a, b = full.sample_offsets[s0], full.sample_offsets[s1]
    np.testing.assert_array_equal(one.pid, full.pid[a:b])
    np.testing.assert_array_equal(one.p, full.p[a:b])
    np.testing.assert_array_equal(one.parent, full.parent[a:b])


def test_hadron_array_legacy_and_per_type(tmp_path):
    from jetscape import HadronArray

    legacy = _write(tmp_path / "l_bulk_bg.h5", "bulk_bg", [1], [95], level=None)
    arr = HadronArray.from_h5(legacy)
    assert arr.parent is None and arr.info["decay_level"] is None
    base = _write(tmp_path / "t_bulk_bg.h5", "bulk_bg", [1], [96])
    kept = HadronArray.from_h5(base, decay_to={"jet_frag": "standard", "bulk_bg": "base"})
    assert kept.info["decay_level"] == "base" and (np.abs(kept.pid) == 111).any()
    assert (kept.parent == -1).all() and len(kept.decayed["pid"]) == 0


def test_hadron_array_awkward_history(tmp_path):
    pytest.importorskip("awkward")
    pytest.importorskip("vector")
    from jetscape import HadronArray

    path = _write(tmp_path / "w_bulk_jet.h5", "bulk_jet", [2], [97])
    arr = HadronArray.from_h5(path)
    had = arr.to_awkward(by_unit=True)
    dec = arr.decayed_array().to_awkward(position=True, by_unit=True)
    assert "parent" in had.fields and "decay_position" in dec.fields
    with pytest.raises(ValueError, match="read as stored"):
        HadronArray.from_h5(path, decay_to=None).decayed_array()
    # photons from a pi0, found with the links; each decayed hadron = sum of its daughters
    for k in range(2):
        h, d = had[0, k], dec[0, k]
        par = np.asarray(h.parent)
        photons = (np.asarray(h.pid) == 22) & (par >= 0)
        assert photons.any()
        assert set(np.asarray(d.pid)[par[photons]]) <= {111, 221, 3212}
        for i in range(len(d)):
            kids = [np.asarray([h.E, h.px, h.py, h.pz]).T[par == i],
                    np.asarray([d.E, d.px, d.py, d.pz]).T[np.asarray(d.parent) == i]]
            np.testing.assert_allclose(np.vstack(kids).sum(0),
                                       [d.E[i], d.px[i], d.py[i], d.pz[i]], rtol=1e-4, atol=1e-4)
