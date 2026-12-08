"""
tests/test_hepmc3_out.py

The h5 -> HepMC3 converter (decay-history plan, step 4b): jetscape.hepmc3_out.event_to_hepmc
on events decayed by the readers, with holes and hole partons, checked by
jetscape.hepmc3_check.  Needs pyhepmc and a decay backend; skipped without them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tests"))

pyhepmc = pytest.importorskip("pyhepmc")
try:
    import pythia8  # noqa: F401
except ImportError:
    pytest.importorskip("pythia8mc")

from jetscape.hadrons_h5 import JetEvents  # noqa: E402
from jetscape.hepmc3_check import check_event  # noqa: E402
from jetscape.hepmc3_out import beam_particles, event_to_hepmc  # noqa: E402

from test_read_decays import _sample, _write  # noqa: E402


def _event(tmp_path, holes=False):
    stem = tmp_path / "e"
    rng = np.random.default_rng(3)
    jet = _sample(rng, 25)
    if holes:                                              # a hole pi0 and a hole eta
        jet["pid"][:2] = (111, 221)
        jet["pstat"][:2] = -1
    _write(f"{stem}_hadrons_bulk_jet.h5", "bulk_jet", [1], [5])
    _write(f"{stem}_hadrons_jet_frag.h5", "jet_frag", [1], [6], units=[[jet]])
    with JetEvents(bulk_jet=f"{stem}_hadrons_bulk_jet.h5",
                   jet_frag=f"{stem}_hadrons_jet_frag.h5", decay_to="standard") as je:
        return je.jet_event(0, 0)


def test_layout_beams_statuses_and_links(tmp_path):
    ev = _event(tmp_path)
    beams = beam_particles("Au+Au 200 GeV, b in [0, 4.7] fm")
    evt = event_to_hepmc(ev, number=7, beams=beams, weight=0.5, cross_section=(3.0, 0.1),
                         heavy_ion={"Ncoll": 900, "impact_parameter": 3.2, "Npart": 350,
                                    "centrality": 5.0})
    problems, st = check_event(evt)
    assert problems == []
    assert st[1] == len(ev["pid"]) and st[2] == len(ev["decayed"]["pid"]) and st[4] == 2
    assert evt.event_number == 7 and evt.weights[0] == 0.5
    assert evt.cross_section.xsec() == pytest.approx(3.0) and evt.heavy_ion.Ncoll == 900
    assert evt.heavy_ion.impact_parameter == pytest.approx(3.2)
    assert evt.heavy_ion.centrality == pytest.approx(5.0)
    assert int(evt.attributes["js_npart"]) == 350 and evt.heavy_ion.Npart_proj == -1
    # the bulk, jet and the beams' collision vertex: two hadronization vertices hang on it
    tops = [v for v in evt.vertices if any(p.status == 4 for p in v.particles_in)]
    assert len(tops) == 1 and len(tops[0].particles_out) == 2


def test_holes_decay_into_holes_and_hole_partons_are_status_3(tmp_path):
    ev = _event(tmp_path, holes=True)
    hole_partons = np.array([[21, 5.0, 1.0, 2.0, 4.4], [1, 3.0, -1.0, 0.5, 2.7]])
    evt = event_to_hepmc(ev, hole_partons=hole_partons)
    problems, st = check_event(evt)
    assert problems == []
    # the hole pi0 and eta decayed, and so did the eta's (hole) pi0s: all 121
    n_hole_decayed = int(np.sum(np.asarray(ev["decayed"]["pstat"]) < 0))
    assert st[121] == n_hole_decayed >= 2
    assert st[120] >= 4 and st[3] == 2
    for p in evt.particles:
        if p.status == 3:
            assert p.end_vertex is None
        if p.status in (120, 121):                         # hole products stay holes
            v = p.production_vertex
            assert v.particles_in[0].status in (0, 121)
    # js_status keeps the stored status (-1) where it is not the HepMC3 one
    js = [int(p.attributes["js_status"]) for p in evt.particles if "js_status" in p.attributes]
    assert js and set(js) == {-1}


def test_beam_particles():
    au = beam_particles("Au+Au 200 GeV, b in [0.0, 4.7] fm")
    assert au[0][0] == 1000791970 and au[0][1][3] == pytest.approx(197 * 100.0)
    assert au[0][1][2] > 0 > au[1][1][2]
    pp = beam_particles("p+p 5.02 TeV")
    assert pp[0][0] == 2212 and pp[0][1][3] == pytest.approx(2510.0)
    assert beam_particles("no system here") is None
    assert beam_particles(beams=("O", "O", 200.0))[0][0] == 1000080160
    with pytest.raises(ValueError):
        beam_particles(beams=("Xx", "Au", 200.0))


def test_checker_catches_a_broken_event(tmp_path):
    ev = _event(tmp_path)
    evt = event_to_hepmc(ev)
    d = next(p for p in evt.particles if p.status == 2)
    d.momentum = pyhepmc.FourVector(d.momentum.px * 1.1, d.momentum.py, d.momentum.pz,
                                    d.momentum.e)
    problems, _ = check_event(evt)
    assert any("decay of" in t for t in problems)


def test_campaign_without_a_jet_leg_bulk_takes_the_background(tmp_path):
    from jetscape.hepmc3_out import _physical_event

    stem = tmp_path / "s"
    bg = _write(f"{stem}_hadrons_bulk_bg.h5", "bulk_bg", [2], [7])
    _write(f"{stem}_hadrons_jet_frag.h5", "jet_frag", [1], [8])
    with JetEvents(bulk_bg=bg, jet_frag=f"{stem}_hadrons_jet_frag.h5",
                   decay_to="standard") as je:
        ev = _physical_event(je, 0)
        bulk0 = je.background_event(0, 0)
        frag0 = je.jet_frag.sample_event(0, 0)
        assert (ev["origin"] == 0).sum() == len(bulk0["pid"]) > 0
        assert (ev["origin"] == 1).sum() == len(frag0["pid"]) > 0
        np.testing.assert_array_equal(ev["pid"][ev["origin"] == 0], bulk0["pid"])
        assert (_physical_event(je, 0, bulk=False)["origin"] == 1).all()
        problems, _ = check_event(event_to_hepmc(ev))
        assert problems == []


def test_split_ext_keeps_the_compression_suffix():
    from jetscape.hepmc3_out import _split_ext

    assert _split_ext("a/run.hepmc.gz") == ("a/run", ".hepmc.gz")
    assert _split_ext("run.hepmc") == ("run", ".hepmc")
    assert _split_ext("run") == ("run", "")


def test_pthat_tag_names_the_window():
    from jetscape.hepmc3_out import pthat_tag

    assert pthat_tag((7.0, 9.0)) == "pthat7-9" and pthat_tag((5.5, 7)) == "pthat5.5-7"



def test_convert_refuses_mixed_decay_levels(tmp_path):
    """Per-type decay levels are a reader option; a HepMC3 file is one final state."""
    from jetscape.hadrons_h5 import HadronH5Writer
    from jetscape.hepmc3_out import convert

    stem = tmp_path / "j_seed1"
    rng = np.random.default_rng(1)
    for tag, seed in (("bulk_bg", 5), ("jet_frag", 6)):
        w = HadronH5Writer(f"{stem}_hadrons_{tag}.h5", tag=tag, n_samples=1,
                           attrs={"source": "x", "decay_level": "base", "hadrons_only": True})
        w.append_unit([_sample(rng, 20)], unit=0, event=0, seed=seed,
                      **({"bg_unit": 0} if tag == "jet_frag" else {}))
        w.close(complete=True)
    mixed = {"jet_frag": "standard", "bulk_bg": "base"}
    with pytest.raises(ValueError, match="one decay level"):
        convert(str(stem), str(tmp_path / "x.hepmc"), decay_to=mixed)
    # without the bulk only the jet's level counts
    out = convert(str(stem), str(tmp_path / "y.hepmc"), decay_to=mixed, bulk=False)
    problems, _ = check_event(next(iter(pyhepmc.open(out[0]))))
    assert problems == []


def test_convert_records_the_decayer(tmp_path):
    """Every converted file names the decay level asked for, the decayer and its Pythia
    version (GenRunInfo attributes): decays of different Pythia versions differ hadron for
    hadron."""
    from jetscape.hadrons_h5 import HadronH5Writer, _decayer
    from jetscape.hepmc3_out import convert

    stem = tmp_path / "r_seed1"
    rng = np.random.default_rng(2)
    for tag, seed in (("bulk_bg", 5), ("jet_frag", 6)):
        w = HadronH5Writer(f"{stem}_hadrons_{tag}.h5", tag=tag, n_samples=1,
                           attrs={"source": "x", "decay_level": "base", "hadrons_only": True})
        w.append_unit([_sample(rng, 20)], unit=0, event=0, seed=seed,
                      **({"bg_unit": 0} if tag == "jet_frag" else {}))
        w.close(complete=True)
    out = convert(str(stem), str(tmp_path / "d.hepmc"), decay_to="standard")
    info = _decayer("standard").info()
    events = list(pyhepmc.open(out[0]))
    assert events
    a = events[0].run_info.attributes
    assert str(a["js_decay_to"]) == "standard"
    assert str(a["js_decay_backend"]) == str(info["decay_backend"])
    assert str(a["js_decay_pythia_version"]) == str(info["decay_pythia_version"])
    stored = convert(str(stem), str(tmp_path / "s.hepmc"), decay_to="base")
    a = next(iter(pyhepmc.open(stored[0]))).run_info.attributes
    assert str(a["js_decay_to"]) == "base" and "js_decay_backend" not in list(a)


def test_convert_at_the_weak_level_passes_the_graph_checks(tmp_path):
    """decay_to="weak" (not validated): Lambda, Xi, Omega, Sigma+-, K0S decayed with their
    vertices; the HepMC3 graph holds the chains (Xi -> Lambda pi -> p pi pi), conserves
    four-momentum at every decay vertex, and the decay vertices sit centimetres away."""
    from jetscape.hadrons_h5 import HadronH5Writer
    from jetscape.hepmc3_out import convert

    rng = np.random.default_rng(4)
    mass = {3122: 1.115683, 3312: 1.32171, 3334: 1.67245, 3222: 1.18937, 310: 0.497611,
            311: 0.497611, 111: 0.1349768, 211: 0.13957}
    pid = np.array([3122, -3122, 3312, 3334, 3222, 310, 311, 111, 211] * 4, np.int32)
    p3 = rng.normal(0, 1.5, (len(pid), 3))
    p = np.column_stack([np.sqrt((p3 ** 2).sum(1) + np.array([mass[abs(q)] for q in pid]) ** 2),
                         p3]).astype(np.float32)
    x = np.column_stack([rng.uniform(5, 10, len(pid)), rng.normal(0, 3, (len(pid), 3))])
    smp = {"pid": pid, "pstat": np.zeros(len(pid), np.int32), "p": p, "x": x.astype(np.float32)}
    stem = tmp_path / "w_seed1"
    for tag, seed in (("bulk_bg", 5), ("jet_frag", 6)):
        w = HadronH5Writer(f"{stem}_hadrons_{tag}.h5", tag=tag, n_samples=1,
                           attrs={"source": "x", "decay_level": "base", "hadrons_only": True})
        w.append_unit([smp], unit=0, event=0, seed=seed, **({"bg_unit": 0} if tag == "jet_frag" else {}))
        w.close(complete=True)
    out = convert(str(stem), str(tmp_path / "w.hepmc"), decay_to="weak")
    evt = next(iter(pyhepmc.open(out[0])))
    problems, _ = check_event(evt)
    assert problems == []
    final = [abs(q.pid) for q in evt.particles if q.status == 1]
    assert not set(final) & {3122, 3312, 3334, 3222, 310, 311, 111}
    lam = [q for q in evt.particles if abs(q.pid) == 3122 and q.status == 2]
    assert lam and all(q.end_vertex is not None for q in lam)
    flight = [np.linalg.norm([q.end_vertex.position.x - q.production_vertex.position.x,
                              q.end_vertex.position.y - q.production_vertex.position.y,
                              q.end_vertex.position.z - q.production_vertex.position.z]) for q in lam]
    assert np.median(flight) > 1.0                       # mm: Lambda flies centimetres
    assert str(evt.run_info.attributes["js_decay_to"]) == "weak"


def _hadrons_only_job(stem, rng):
    """A hadrons-only job's two hadron files with no ``system`` attribute, as hadronize.py
    (stage 2) writes them."""
    from jetscape.hadrons_h5 import HadronH5Writer

    for tag, seed in (("bulk_bg", 5), ("jet_frag", 6)):
        w = HadronH5Writer(f"{stem}_hadrons_{tag}.h5", tag=tag, n_samples=1,
                           attrs={"source": "x", "hadrons_only": True})
        w.append_unit([_sample(rng, 20)], unit=0, event=0, seed=seed,
                      **({"bg_unit": 0} if tag == "jet_frag" else {}))
        w.close(complete=True)


def _beams_of(path):
    ev = next(iter(pyhepmc.open(path)))
    return sorted(p.pid for p in ev.particles if p.status == 4)


def test_collision_system_falls_back_to_the_particlize_and_pair_files(tmp_path):
    """Stage-2 hadron files (hadronize.py) carry no ``system``; the particlize file and the
    pair file of stage 1 do, and the particlize file comes first."""
    import h5py

    from jetscape.hepmc3_out import _collision_system

    stem = tmp_path / "j_seed1"
    _hadrons_only_job(stem, np.random.default_rng(4))
    assert _collision_system(str(stem)) is None
    with h5py.File(f"{stem}.h5", "w") as f:
        f.attrs["system"] = "Au+Au 200 GeV, b in [0.0, 4.7] fm"
    assert _collision_system(str(stem)).startswith("Au+Au 200 GeV")
    with h5py.File(f"{stem}_particlize.h5", "w") as f:
        f.attrs["system"] = "Pb+Pb 5020 GeV, b in [0.0, 8.57] fm"
    assert _collision_system(str(stem)).startswith("Pb+Pb 5020 GeV")


def test_convert_takes_the_beams_from_the_pair_file_or_warns(tmp_path):
    import h5py

    from jetscape.hepmc3_out import convert

    stem = tmp_path / "j_seed1"
    _hadrons_only_job(stem, np.random.default_rng(5))
    with pytest.warns(UserWarning, match="no collision system"):
        out = convert(str(stem), str(tmp_path / "none.hepmc"), decay_to="standard")
    assert _beams_of(out[0]) == []
    out = convert(str(stem), str(tmp_path / "given.hepmc"), decay_to="standard",
                  beams=("Au", "Au", 200.0))
    au = 1000791970
    assert _beams_of(out[0]) == [au, au]
    with h5py.File(f"{stem}.h5", "w") as f:
        f.attrs["system"] = "Au+Au 200 GeV, b in [0.0, 4.7] fm"
    out = convert(str(stem), str(tmp_path / "pair.hepmc"), decay_to="standard")
    assert _beams_of(out[0]) == [au, au]
