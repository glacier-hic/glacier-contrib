"""
contribs/PyFnoHydro3d/tests/test_pyfnohydro3d.py -- pyfnohydro3d on a small Bjorken-like
fireball: the EoS lookup, the evolution file, the speed limit, the surface of X-SCAPE's
SurfaceFinder and its checks.  Needs pyglacier with its compiled core; no torch, no
production file.

    pytest contribs/PyFnoHydro3d/tests        (pyglacier and contribs/PyFnoHydro3d/python importable)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))      # pyfnohydro3d, when not installed

pytest.importorskip("pyglacier.pyjetscape_core", reason="needs pyglacier's compiled core")
fno_h5_writer = pytest.importorskip("pyglacier.fno_h5_writer")

from pyfnohydro3d import (EvolutionFile, HotQcdEos, PyFnoHydro3d, W_MAX,  # noqa: E402
                          file_eos_id, limit_speed, surface_summary)
from pyfnohydro3d.surface import columns  # noqa: E402

GRID = dict(x_min=-3.75, dx=0.5, y_min=-3.75, dy=0.5, eta_min=-2.0, deta=0.5,
            tau_min=0.5, dtau=0.2)
NX, NETA, NTAU = 16, 9, 30
T_SW = 0.15


@pytest.fixture(scope="module")
def eos(tmp_path_factory):
    """A conformal stand-in for MUSIC's table: e = a T^4 with e(150 MeV) = 0.243, P = e/3."""
    T = np.linspace(0.01, 0.6, 4000)
    e = 0.243 * (T / 0.15) ** 4
    P = e / 3
    s = (e + P) / T
    path = tmp_path_factory.mktemp("eos") / "hrg_hotqcd_eos_SMASH_binary.dat"
    np.stack([e, P, s, T], axis=1).astype("<f8").tofile(path)
    return HotQcdEos(path)


def _fireball(seed=0):
    """(4, nx, ny, neta, ntau): e ~ tau^{-4/3}, Gaussian in r and eta, Bjorken flow plus a
    small radial flow; hot at the centre until tau ~ 4.8 fm, cold before the grid ends."""
    x = GRID["x_min"] + GRID["dx"] * np.arange(NX)
    eta = GRID["eta_min"] + GRID["deta"] * np.arange(NETA)
    tau = GRID["tau_min"] + GRID["dtau"] * np.arange(NTAU)
    X, Y, E, Tau = np.meshgrid(x, x, eta, tau, indexing="ij")
    e = 5.0 * (0.5 / Tau) ** (4 / 3) * np.exp(-(X ** 2 + Y ** 2) / (2 * 1.5 ** 2)) \
        * np.exp(-E ** 2 / (2 * 1.5 ** 2))
    vr = 0.05 * np.sqrt(X ** 2 + Y ** 2)
    r = np.where(X ** 2 + Y ** 2 > 0, np.sqrt(X ** 2 + Y ** 2), 1.0)
    vz = np.tanh(E)
    # transverse flow scaled so that |v| < 1
    vt = vr / np.cosh(E)
    return np.stack([e, vt * X / r, vt * Y / r, vz]).astype(np.float32)


def _file(path, events, extra=None):
    attrs = fno_h5_writer.grid_attrs(NX, NX, NETA, GRID["dx"], GRID["dy"], GRID["deta"],
                                     GRID["tau_min"], GRID["dtau"], NTAU,
                                     x_min=GRID["x_min"], y_min=GRID["y_min"],
                                     eta_min=GRID["eta_min"])
    xml = "<jetscape><Hydro><MUSIC><EOS>91</EOS></MUSIC></Hydro></jetscape>"
    with fno_h5_writer.FnoH5Writer(path, attrs, nevents=len(events), growable_tau=False,
                                   extra_attrs=dict({"prod_user_xml": xml}, **(extra or {}))) as w:
        for i, ev in enumerate(events):
            w.append_event(i, ev, NTAU, GRID["tau_min"] + (NTAU - 1) * GRID["dtau"])
    return path


def test_eos_id_and_table(eos, tmp_path):
    assert file_eos_id({"eos": "9"}) == "9"
    assert file_eos_id({"prod_user_xml": "<MUSIC> <EOS> 91 </EOS> </MUSIC>"}) == "91"
    with pytest.raises(ValueError, match="no EoS"):
        file_eos_id({})
    assert eos.T(0.243) == pytest.approx(0.15, rel=1e-4)
    assert eos.e_of_T(0.15) == pytest.approx(0.243, rel=1e-4)
    t = HotQcdEos.from_attrs({"prod_user_xml": "<EOS>91</EOS>"}, eos_table=eos.path)
    assert t.eos_id == "91" and t.T(1.0) == pytest.approx(eos.T(1.0))


def test_evolution_file(tmp_path):
    ev = _fireball()
    evo = EvolutionFile(_file(tmp_path / "f.h5", [ev, ev[::-1].copy()]))
    assert len(evo) == 2 and evo.grid["neta"] == NETA and evo.grid["ntau"] == NTAU
    assert evo.grid["eta_min"] == GRID["eta_min"] and not evo.is_prediction
    np.testing.assert_array_equal(evo.event(0), ev)
    pred = EvolutionFile(_file(tmp_path / "p.h5", [ev], {"evolution_source": "fno_prediction"}))
    assert pred.is_prediction
    with pytest.raises(IndexError):
        evo.event(2)


def test_speed_limit_touches_only_superluminal_cells():
    eta = GRID["eta_min"] + GRID["deta"] * np.arange(NETA)
    ev = _fireball()
    ref = ev.copy()
    assert limit_speed(ev, eta) == (0, 0)                      # physical: untouched
    np.testing.assert_array_equal(ev, ref)
    ev[3, 2, 3, -1, 4] = 1.02                                  # past c at eta = +2
    ev[1, 2, 3, 4, 4], ev[3, 2, 3, 4, 4] = 1.5, 0.0            # past c at eta = 0
    n, n_matter = limit_speed(ev, eta)
    assert n == 2
    for k, l in ((-1, 4), (4, 4)):
        v = ev[1:, 2, 3, k, l].astype(np.float64)
        assert np.linalg.norm(v) < 1
        th, ch = np.tanh(eta[k]), np.cosh(eta[k])
        den = 1 - v[2] * th
        w = np.linalg.norm([v[0] / (ch * den), v[1] / (ch * den), (v[2] - th) / den])
        assert w == pytest.approx(W_MAX, rel=1e-5)             # capped in the Bjorken frame
    np.testing.assert_array_equal(np.delete(ev.reshape(4, -1), [], 1)[0], ref.reshape(4, -1)[0])
    lab = ref.copy()
    lab[1, 0, 0, 4, 0] = 0.95
    assert limit_speed(lab, eta, w_max=0.9, frame="lab")[0] >= 1
    assert np.sqrt((lab[1:] ** 2).sum(axis=0)).max() <= 0.9 + 1e-6


def test_speed_limit_compiled_route_matches_numpy(monkeypatch):
    """pyglacier's speed_above and the rule on flat indices change the same cells to the
    same values as the numpy route, the Bjorken-singular cells (vz tanh(eta) >= 1) too."""
    import pyfnohydro3d.hydro as hydro
    if hydro._speed_above is None:
        pytest.skip("pyglacier has no speed_above")
    eta = GRID["eta_min"] + GRID["deta"] * np.arange(NETA)
    rng = np.random.default_rng(7)
    ev = _fireball()
    ev[1:] = rng.uniform(-0.9, 0.9, ev[1:].shape).astype(np.float32)
    ev[3, :, :, -1, :5] = 1.3                                  # singular at eta = +2
    fast, slow = ev.copy(), ev.copy()
    got = limit_speed(fast, eta)
    monkeypatch.setattr(hydro, "_speed_above", None)
    want = limit_speed(slow, eta)
    assert got == want and got[0] > 100
    assert fast.tobytes() == slow.tobytes()


def test_compiled_load_matches_numpy_route(eos, monkeypatch):
    """PyFnoHydro3d.load through store_fluid_cells_with_eos_3d (when pyglacier has it and
    the EoS's np.interp rounding is reproduced) gives bulk_info bit for bit as the numpy
    route."""
    if not hasattr(PyFnoHydro3d(), "store_fluid_cells_with_eos_3d") or eos.numpy_interp_fma() is None:
        pytest.skip("pyglacier has no store_fluid_cells_with_eos_3d")
    ev = _fireball()
    ev[0].flat[:5] = [np.nan, -1.0, 0.0, 1e6, eos.e[10]]
    a = PyFnoHydro3d()
    assert a.load(ev, GRID, eos)["fill"] == "compiled"
    monkeypatch.setattr(type(eos), "numpy_interp_fma", lambda self: None)
    b = PyFnoHydro3d()
    assert b.load(ev, GRID, eos)["fill"] == "numpy"
    da = np.array(a.get_bulk_info().data_vector_numpy())
    db = np.array(b.get_bulk_info().data_vector_numpy())
    assert da.tobytes() == db.tobytes()


def test_surface_of_a_fireball(eos):
    ev = _fireball()
    hydro = PyFnoHydro3d()
    info = hydro.load(ev, GRID, eos)
    assert info["clipped_cells"] == 0
    surf = hydro.surface(T_SW)
    assert surf.ndim == 2 and surf.shape[1] == 32 and len(surf) > 100
    c = columns(surf)
    assert np.all(np.abs(c["T"] - T_SW) < 0.02)
    assert c["tau"].max() < GRID["tau_min"] + (NTAU - 1) * GRID["dtau"]
    assert not surf[:, 21:].any()                              # ideal: no pi, no Pi
    assert not surf[:, 15:21].any()                            # no charges (X-SCAPE leaves nB.. unset)
    assert np.isfinite(surf).all()
    uu = c["u0"] ** 2 - c["u1"] ** 2 - c["u2"] ** 2 - c["u3"] ** 2
    assert np.abs(uu - 1).max() < 1e-3
    s = surface_summary(surf, ev, GRID, eos, T_SW)
    assert s["hot_last_frame"] == 0 and s["hot_xy_edges"] == 0
    assert s["energy_tau0_hot"] > 0 and s["energy_through_surface"] > 0
    assert sum(v for k, v in s.items() if k.startswith("energy_eta_")) == \
        pytest.approx(s["energy_through_surface"], rel=1e-9)
    # the same evolution again (a second event in the same module): the same surface
    hydro.load(ev, GRID, eos)
    np.testing.assert_array_equal(hydro.surface(T_SW), surf)


def test_surface_on_the_gpu_matches_the_cpu(eos):
    """surface(gpu=True): the SurfaceFinder's cubes and Cornelius on the GPU (a GPU build;
    elsewhere it says so and searches on the CPU): the same cells to float precision, the
    same energy through the surface."""
    from pyfnohydro3d.surface import energy_flux
    ev = _fireball()
    hydro = PyFnoHydro3d()
    hydro.load(ev, GRID, eos)
    cpu = hydro.surface(T_SW)
    gpu = hydro.surface(T_SW, gpu=True)
    assert hydro.surface_info["gpu"] is True
    assert gpu.shape == cpu.shape
    c, g = columns(cpu), columns(gpu)
    for k in ("tau", "x", "y", "eta"):
        np.testing.assert_allclose(g[k], c[k], rtol=0, atol=1e-5)
    for k in ("ds0", "ds1", "ds2", "ds3"):
        np.testing.assert_allclose(g[k], c[k], rtol=0, atol=1e-5 * np.abs(c[k]).max())
    assert energy_flux(gpu)[0] == pytest.approx(energy_flux(cpu)[0], rel=1e-5)


def test_asymmetric_grid_refused(eos):
    with pytest.raises(ValueError, match="symmetric"):
        PyFnoHydro3d().load(_fireball(), dict(GRID, x_min=-3.0), eos)


def test_hadronize_file_end_to_end(tmp_path, eos):
    """evolution file -> SurfaceFinder -> iSS -> hadron file, on the fireball (2 samples).
    Needs the X-SCAPE build's iSS (tables, hadronize.xml): skipped without them."""
    from pyglacier import paths as gpaths
    core = pytest.importorskip("pyglacier.pyjetscape_core")
    if not getattr(core, "SOFT_HAS_SAMPLE_CELLS", False):
        pytest.skip("this pyglacier core has no soft_sample_cells")
    try:
        xml = gpaths.production_dir() / "config" / "hadronize.xml"
        iss = gpaths.xscape_root() / "external_packages" / "iSS" / "iSS_tables"
    except Exception as err:                                  # no glacier tree
        pytest.skip(f"no glacier production tree: {err}")
    if not (xml.exists() and iss.is_dir()):
        pytest.skip("no hadronize.xml or iSS tables")
    import h5py
    from pyfnohydro3d.hadronize import TAG, hadronize_file
    src = _file(tmp_path / "fireball.h5", [_fireball()], {"prod_seed": 11})
    out = hadronize_file(src, tmp_path / "out" / "fireball_hadrons.h5", oversample=2,
                         eos_table=eos.path, log=lambda *a: None)
    with h5py.File(out, "r") as f:
        assert f.attrs["tag"] == TAG and f.attrs["complete"]
        assert f.attrs["T_sw"] == pytest.approx(T_SW) and f.attrs["surface_ideal"]
        assert "EOS_to_use 91" in f.attrs["music_input"]
        assert f.attrs["iss_sampling"] == "correlated"     # hadronize.xml's default
        u = f["units"]
        assert int(u["n_samples"][0]) == 2 and int(u["n_cells"][0]) > 100
        assert u["energy_ratio"][0] > 0 and u["clipped_cells"][0] == 0
    with pytest.raises(FileExistsError):
        hadronize_file(src, out, oversample=2, eos_table=eos.path, log=lambda *a: None)


def test_iss_sampling_mode_and_opt_out():
    """hadronize.xml samples correlated (since 2026-12); --uncorrelated-sampling sets
    <correlated_sampling> 0, also where the block has none; the mode is what the files record."""
    import xml.etree.ElementTree as ET
    from pyfnohydro3d.hadronize import iss_sampling
    xml = "<jetscape><SoftParticlization><iSS>{}</iSS></SoftParticlization></jetscape>"
    on = ET.fromstring(xml.format("<correlated_sampling>1</correlated_sampling>"))
    assert iss_sampling(on) == "correlated"
    assert iss_sampling(on, uncorrelated=True) == "conventional"
    assert on.findtext("SoftParticlization/iSS/correlated_sampling") == "0"
    bare = ET.fromstring(xml.format(""))
    assert iss_sampling(bare) == "conventional"        # X-SCAPE's default
    assert iss_sampling(bare, uncorrelated=True) == "conventional"
    assert bare.findtext("SoftParticlization/iSS/correlated_sampling") == "0"
    with pytest.raises(ValueError):
        iss_sampling(ET.fromstring("<jetscape/>"))
    try:                                   # the production's hadronize.xml, when there is one
        from pyglacier import paths as gpaths
        prod = gpaths.production_dir() / "config" / "hadronize.xml"
    except Exception:
        return
    if prod.exists():
        assert iss_sampling(ET.parse(prod).getroot()) == "correlated"


def test_smooth_flow_vectors(eos):
    """The phi-resolved smooth Cooper-Frye: V_0 is pyglacier's spectra; a round fireball has
    no v2, one squeezed in y flows more along x (Psi_2 = 0)."""
    from pyglacier import cooper_frye as cf
    from pyfnohydro3d.smooth import PT_GRID, flow_vectors, integrated_vn
    hydro = PyFnoHydro3d()
    hydro.load(_fireball(), GRID, eos)
    surf = hydro.surface(T_SW)
    fv = flow_vectors(surf, orders=(2, 3), eta_cut=2.0)
    ref = cf.spectra(surf, 0.0, backend="numpy", y_half=0.5, eta_cut=2.0, ny=5, pt_grid=PT_GRID)
    np.testing.assert_allclose(fv["spectra"], ref, rtol=1e-10)
    assert integrated_vn(fv, 2)[0] < 1e-3                       # round: no v2
    ev = _fireball()
    y = GRID["y_min"] + GRID["dy"] * np.arange(NX)
    ev[0] *= np.exp(-y[None, :, None, None] ** 2 / (2 * 1.0 ** 2)
                    + y[None, :, None, None] ** 2 / (2 * 1.5 ** 2))   # narrower in y
    gx = ev[1] / np.maximum(np.abs(ev[1]), 1e-9)
    ev[1] = np.where(np.isfinite(gx), ev[1] * 1.5, ev[1])         # stronger flow along x
    hydro.load(ev, GRID, eos)
    v2, psi2 = integrated_vn(flow_vectors(hydro.surface(T_SW), orders=(2,), eta_cut=2.0), 2)
    assert v2 > 0.01 and abs(psi2) < 0.05


def test_smooth_ive_torch():
    """The scaled Bessel functions of the GPU path (series below a = 12, recurrence above)
    against scipy, orders 0-6, a in [0, 80]."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from scipy.special import ive
    from pyfnohydro3d.smooth import _ive_torch
    a = np.concatenate([np.linspace(0, 20, 2001), np.linspace(20, 80, 601), [11.9999999, 12.0000001]])
    got = _ive_torch(6, torch.as_tensor(a, dtype=torch.float64, device="cuda"))
    for k, t in enumerate(got):
        np.testing.assert_allclose(t.cpu().numpy(), ive(k, a), rtol=1e-13, atol=1e-300)


def test_smooth_flow_vectors_torch_matches_numpy(eos):
    """flow_vectors on the GPU (backend torch) equals the numpy path: the spectra, and V_n
    relative to the spectrum (v_n), on a squeezed fireball."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    from pyfnohydro3d.smooth import flow_vectors
    ev = _fireball()
    y = GRID["y_min"] + GRID["dy"] * np.arange(NX)
    ev[0] *= np.exp(-y[None, :, None, None] ** 2 / (2 * 1.0 ** 2)
                    + y[None, :, None, None] ** 2 / (2 * 1.5 ** 2))
    ev[1] *= 1.5
    hydro = PyFnoHydro3d()
    hydro.load(ev, GRID, eos)
    surf = hydro.surface(T_SW)
    fn = flow_vectors(surf, orders=(2, 3, 4), eta_cut=2.0, backend="numpy")
    ft = flow_vectors(surf, orders=(2, 3, 4), eta_cut=2.0, backend="torch", chunk=1000)
    assert fn["backend"] == "numpy" and ft["backend"] == "torch"
    np.testing.assert_allclose(ft["spectra"], fn["spectra"], rtol=1e-12)
    for n in (2, 3, 4):                  # v_n(pT) = |V_n| / V_0: the error on v_n, not on a tiny V_n
        assert np.max(np.abs(ft["V"][n] - fn["V"][n]) / fn["spectra"]) < 1e-12
    with pytest.raises(ValueError):
        flow_vectors(surf, backend="cupy")


class _FakePredictor:
    """Stands in for glacierfno's FnoPredictor (no torch): ``predict`` returns the stored
    evolution whose initial frame is the input, after the training's crops (``cfg``)."""

    def __init__(self, evolutions, cfg=None):
        self.evolutions = [np.asarray(e, dtype=np.float32) for e in evolutions]
        self.cfg = dict(cfg or {})
        self.calls = []

    def training_view(self, grid, shape):
        sl = {k: slice(*self.cfg[k]) if self.cfg.get(k) else slice(None)
              for k in ("xyslice", "etaslice", "tauslice")}
        out = dict(grid)
        for key, n_ax, s in (("x", 1, sl["xyslice"]), ("y", 2, sl["xyslice"]),
                             ("eta", 3, sl["etaslice"]), ("tau", 4, sl["tauslice"])):
            start = range(*s.indices(int(shape[n_ax])))[0]
            out[f"{key}_min"] = grid[f"{key}_min"] + start * grid[f"d{key}"]
        return sl, out, len(range(*sl["tauslice"].indices(int(shape[-1]))))

    def _crop(self, ev):
        sl, _, _ = self.training_view(GRID, ev.shape)
        return ev[:, sl["xyslice"], sl["xyslice"], sl["etaslice"], sl["tauslice"]]

    def predict(self, ic, *, grid, n_tau, batch_size):
        self.calls.append((len(ic), batch_size, n_tau, dict(grid)))
        out = []
        for frame in ic:
            match = [self._crop(e) for e in self.evolutions
                     if np.array_equal(self._crop(e)[..., 0], frame)]
            assert match, "no stored evolution starts with this frame"
            out.append(match[0][..., :n_tau])
        return np.stack(out)

    @property
    def info(self):
        return {"model_dir": "/runs/FAKE/checkpoints", "checkpoint_type": "best"}


def test_live_source_crops_batches_and_labels(tmp_path):
    from pyfnohydro3d.live import EVOLUTION_SOURCE, LiveFnoEvolution
    evs = [_fireball(), 0.5 * _fireball(), 2.0 * _fireball()]
    src = _file(tmp_path / "music.h5", evs, {"prod_seed": 7})
    fake = _FakePredictor(evs, cfg={"etaslice": [1, 8], "tauslice": [2, None]})
    live = LiveFnoEvolution(src, fake, batch_size=2)
    assert live.grid["neta"] == NETA - 2 and live.grid["ntau"] == NTAU - 2
    assert live.grid["eta_min"] == pytest.approx(GRID["eta_min"] + GRID["deta"])
    assert live.grid["tau_min"] == pytest.approx(GRID["tau_min"] + 2 * GRID["dtau"])
    np.testing.assert_array_equal(live.initial_frame([1])[0], evs[1][:, :, :, 1:8, 2])
    got = list(live.iter_events([2, 0, 1]))
    assert [r for r, _, _ in got] == [2, 0, 1]
    assert [c[0] for c in fake.calls] == [2, 1]                 # batches of 2, then 1
    for r, ev, sec in got:
        np.testing.assert_array_equal(ev, evs[r][:, :, :, 1:8, 2:])
        assert sec >= 0
    np.testing.assert_array_equal(live.event(1), evs[1][:, :, :, 1:8, 2:])
    a = live.attrs
    assert a["evolution_source"] == EVOLUTION_SOURCE and a["prod_seed"] == 7
    assert a["source_file"] == str((tmp_path / "music.h5").resolve())
    assert a["eta_min"] == live.grid["eta_min"] and "FAKE" in live.label


def test_live_hadronization_equals_the_file_route(tmp_path, eos):
    """The live source and the stored evolution give the same hadrons (same surface, same
    seeds) -- the plumbing of hadronize_file for a LiveFnoEvolution.  Needs iSS."""
    from pyglacier import paths as gpaths
    core = pytest.importorskip("pyglacier.pyjetscape_core")
    if not getattr(core, "SOFT_HAS_SAMPLE_CELLS", False):
        pytest.skip("this pyglacier core has no soft_sample_cells")
    try:
        xml = gpaths.production_dir() / "config" / "hadronize.xml"
        iss = gpaths.xscape_root() / "external_packages" / "iSS" / "iSS_tables"
    except Exception as err:
        pytest.skip(f"no glacier production tree: {err}")
    if not (xml.exists() and iss.is_dir()):
        pytest.skip("no hadronize.xml or iSS tables")
    import h5py
    from pyfnohydro3d.hadronize import hadronize_file
    from pyfnohydro3d.live import LiveFnoEvolution
    evs = [_fireball(), 0.8 * _fireball()]
    src = _file(tmp_path / "music.h5", evs, {"prod_seed": 11})
    quiet = dict(oversample=2, eos_table=eos.path, smooth_cf=False, log=lambda *a: None)
    ref = hadronize_file(src, tmp_path / "file" / "h.h5", **quiet)
    live = hadronize_file(LiveFnoEvolution(src, _FakePredictor(evs)),
                          tmp_path / "live" / "h.h5", **quiet)
    with h5py.File(ref, "r") as a, h5py.File(live, "r") as b:
        assert b.attrs["evolution_source"] == "fno_live"
        assert b.attrs["source"] == a.attrs["source"] == "music.h5"
        np.testing.assert_array_equal(a["units"]["seed"][:], b["units"]["seed"][:])
        np.testing.assert_array_equal(a["units"]["n_cells"][:], b["units"]["n_cells"][:])
        assert "seconds_evolution" in b["units"]
        for k in a["hadrons"]:
            np.testing.assert_array_equal(a["hadrons"][k][:], b["hadrons"][k][:])


def test_sample_unit_stores_the_sampling_time():
    """units/seconds_iss is the sampling's own time (h.bulk wrote the time taken before the
    call: 0 in every A5 file)."""
    import time as _time
    from pyfnohydro3d.hadronize import sample_unit

    class _Writer:
        def append_unit(self, hadrons, initiators, **units):
            self.units = units

    class _Hadronizer:
        writers = {"bulk_bg": _Writer()}

        def sample(self, cells, seed, n):
            _time.sleep(0.05)
            return None, seed + 1, None

    h = _Hadronizer()
    had, used, dt = sample_unit(h, "bulk_bg", 3, np.zeros((7, 32)), 11, 2, event=3, extra=1.5)
    u = h.writers["bulk_bg"].units
    assert had is None and used == 12 and dt >= 0.05
    assert u["seconds_iss"] >= 0.05 and u["unit"] == 3 and u["n_cells"] == 7
    assert u["seed"] == 12 and u["extra"] == 1.5


def test_prepare_job_keeps_music_out_of_the_user_xml(tmp_path):
    """The job's user XML has the module and no MUSIC; the main XML has the string stage."""
    import xml.etree.ElementTree as ET
    from pyglacier import paths as gpaths
    try:
        build = gpaths.build_dir()
        main = gpaths.main_xml()
    except Exception as err:
        pytest.skip(f"no X-SCAPE build: {err}")
    if not (Path(build) / "music_input").exists():
        pytest.skip("no music_input in the build")
    from pyfnohydro3d.framework import XML_NAME
    from pyfnohydro3d.job import USER_XML, prepare_job
    cwd = Path.cwd()
    try:
        m, u = prepare_job(USER_XML, tmp_path / "job", run=tmp_path / "run", events=2, seed=5)
    finally:
        import os
        os.chdir(cwd)
    ur, mr = ET.parse(u).getroot(), ET.parse(m).getroot()
    assert ur.find("Hydro/MUSIC") is None
    assert ur.find(f"Hydro/{XML_NAME}/run").text.strip() == str((tmp_path / "run").resolve())
    assert ur.find("nEvents").text.strip() == "2" and ur.find("Random/seed").text.strip() == "5"
    music = mr.find("Hydro/MUSIC")
    assert music.find("InitialProfile").text.strip() == "131"
    assert music.find("dump_hydro_only").text.strip() == "1"
    stage = Path(music.find("MUSIC_input_file").text.strip())
    assert stage.parent == tmp_path / "job"
    assert "Total_evolution_time_tau 0.3" in stage.read_text()
    assert ur.find(f"Hydro/{XML_NAME}/viscous").text.strip() == "1"     # on by default
    try:
        _, uv = prepare_job(USER_XML, tmp_path / "jobv", run=tmp_path / "run", viscous_gpu=True)
        _, ui = prepare_job(USER_XML, tmp_path / "jobi", run=tmp_path / "run", viscous=False)
    finally:
        os.chdir(cwd)
    mod = ET.parse(uv).getroot().find(f"Hydro/{XML_NAME}")
    assert mod.findtext("viscous").strip() == "1" and mod.findtext("viscous_gpu").strip() == "1"
    assert ET.parse(ui).getroot().find(f"Hydro/{XML_NAME}/viscous").text.strip() == "0"
    bad = tmp_path / "bad.xml"
    bad.write_text("<jetscape><Hydro><MUSIC/></Hydro></jetscape>")
    with pytest.raises(ValueError, match="task of the job"):
        prepare_job(bad, tmp_path / "job2", run=tmp_path / "run")


def test_jet_xml_is_the_live_xml_plus_matter_lbt():
    """config/AuAu_0_10_fno_live_jet.xml: the live XML's initial state and hydro unchanged,
    plus PythiaGun and Matter + LBT in the FNO's medium, without a liquefier or a second
    hydro leg (the FNO has no jet source)."""
    import xml.etree.ElementTree as ET
    from pyfnohydro3d.framework import XML_NAME
    from pyfnohydro3d.job import CONFIG, USER_XML
    live = ET.parse(USER_XML).getroot()
    jet = ET.parse(CONFIG / "AuAu_0_10_fno_live_jet.xml").getroot()
    for tag in ("IS", "Preequilibrium", "Hydro"):
        a, b = jet.find(tag), live.find(tag)
        a.tail = b.tail = None                               # the whitespace after the block
        assert ET.tostring(a) == ET.tostring(b), tag
    assert len(jet.findall("Hydro")) == 1 and jet.find(f"Hydro/{XML_NAME}") is not None
    assert jet.find("Hydro/MUSIC") is None and jet.find("Liquefier") is None
    assert jet.find("Hard/PythiaGun/extraHard") is None
    assert jet.findtext("Hard/PythiaGun/eCM").strip() == "200"
    eloss = jet.find("Eloss")
    assert eloss.findtext("AddLiquefier").strip() == "false"
    assert float(eloss.findtext("tStart")) > 0.5          # after the FNO's first frame
    assert [m.tag for m in eloss if m.tag in ("Matter", "Lbt")] == ["Matter", "Lbt"]
    assert all(eloss.findtext(f"{m}/in_vac").strip() == "0" for m in ("Matter", "Lbt"))
    tags = [c.tag for c in jet]
    assert tags.index("Hydro") < tags.index("Eloss")      # the framework's order


def test_isothermal_surface(eos):
    """By default every cell carries the isotherm's e, P, T (as MUSIC writes them): iSS takes
    each cell's T from its e, so interpolated values sample some cells hotter and defeat its
    yield cache.  isothermal=False keeps the interpolated values; the geometry is the same."""
    ev = _fireball()
    hydro = PyFnoHydro3d()
    hydro.load(ev, GRID, eos)
    iso = hydro.surface(T_SW)
    info = dict(hydro.surface_info)
    raw = hydro.surface(T_SW, isothermal=False)
    assert hydro.surface_info["isothermal"] is False
    ci, cr = columns(iso), columns(raw)
    e_sw = eos.e_of_T(T_SW)
    assert info["isothermal"] and info["e_sw"] == pytest.approx(e_sw)
    assert np.all(ci["e"] == np.float32(e_sw)) and np.all(ci["T"] == np.float32(T_SW))
    assert np.all(ci["P"] == np.float32(eos.P(e_sw)))
    assert len(np.unique(cr["e"])) > 1                         # interpolated: they vary
    assert info["e_cells_min"] == pytest.approx(float(cr["e"].min()))
    keep = [k for k in ci if k not in ("e", "P", "T")]
    for k in keep:                                             # positions, normals, flow equal
        np.testing.assert_array_equal(ci[k], cr[k])


def test_live_outputs_read_by_hadron_file_reader(tmp_path):
    """run_fno_live.py's files (live_outputs, reader_attrs, bg_unit in the jet file's units)
    are a --hadrons-only job for pyglacier's HadronFileReader: it finds the events, pairs the
    two files, and reads both tags.  Without the pairing it finds nothing."""
    hh5 = pytest.importorskip("pyglacier.hadrons_h5")
    from pyfnohydro3d.job import live_outputs, reader_attrs

    def sample(E):
        return dict(pid=np.array([211, -211], np.int32), pstat=np.zeros(2, np.int32),
                    p=np.array([[E, 0.3, 0.0, 0.1], [E, 0.0, 0.4, -0.1]], np.float32),
                    x=np.zeros((2, 4), np.float32))

    n_ev, n_bulk, n_frag = 3, 4, 2
    bulk_path, jet_path = live_outputs(tmp_path, "AuAu_live_seed1")
    assert bulk_path.name == "AuAu_live_seed1_hadrons_bulk_bg.h5"
    assert jet_path.name == "AuAu_live_seed1_hadrons_jet_frag.h5"
    bulk_attrs, jet_attrs = reader_attrs("0123-uuid", jets=True)
    assert bulk_attrs["source_uuid"] == jet_attrs["source_uuid"] == "0123-uuid"
    assert jet_attrs["hadrons_only"] and not bulk_attrs["hadrons_only"]
    assert reader_attrs("u", jets=False)[0]["hadrons_only"]      # as --bulk-only
    with hh5.HadronH5Writer(str(bulk_path), tag="bulk_bg", n_samples=n_bulk,
                            attrs=bulk_attrs) as w:
        for e in range(n_ev):
            w.append_unit([sample(1.0 + k + 10.0 * e) for k in range(n_bulk)], unit=e,
                          event=e)
    with hh5.HadronH5Writer(str(jet_path), tag="jet_frag", n_samples=n_frag,
                            attrs=jet_attrs) as w:
        for e in range(n_ev):
            w.append_unit([sample(5.0)] * n_frag, unit=e, event=e, bg_unit=e,
                          n_cells_bg=100, pthat=35.0, pthat_bin=0)
    r = hh5.HadronFileReader(str(tmp_path), decay_to="base")
    assert r.n_events == n_ev and set(r.tags()) == {"bulk_bg", "jet_frag"}
    for e in range(n_ev):                                         # event e -> its own bulk
        assert r.background_event(e, 2)["p"][0, 0] == pytest.approx(3.0 + 10.0 * e)
    bins = np.linspace(0.0, 1.0, 3)
    dn_bulk, _ = r.hist("bulk_bg", "pt", bins, mask="charged")
    dn_jet, _ = r.hist("jet_frag", "pt", bins, mask="charged")
    assert dn_bulk.sum() == pytest.approx(2.0) and dn_jet.sum() == pytest.approx(2.0)
    r.close()
    with h5py_open(jet_path) as f:                               # without the pairing:
        del f.attrs["hadrons_only"]
    with pytest.raises(FileNotFoundError):
        hh5.HadronFileReader(str(tmp_path))


def h5py_open(path):
    import h5py
    return h5py.File(path, "a")


def test_framework_event_scale_log():
    """The init line names glacier-ml-fno's normalization.event_scale, its s_ref and where the
    scale channel is set; nothing without event_scale or with an older glacierfno."""
    from pyfnohydro3d import framework
    assert framework._event_scale({}) == ""
    assert framework._event_scale({"event_scale": None, "in_channels": 4}) == ""
    s = framework._event_scale({"event_scale": "input_mean", "event_scale_ref": 0.308,
                                "event_scale_channel": "matter", "in_channels": 5})
    assert s == ", event scale input_mean (s_ref 0.308), scale channel matter, 5 input channels"
    s = framework._event_scale({"event_scale": "input_mean", "in_channels": 5})   # no ref, no channel key
    assert s == ", event scale input_mean, 5 input channels"


def test_framework_runs_the_mlx_backend_without_torch(monkeypatch):
    """FnoPredictor's MLX backend (glacierfno, no PyTorch): the log line names it, and the
    GPU-memory statistics import torch only for a CUDA device (GLACIER's Mac wheel has none)."""
    from types import SimpleNamespace
    from pyfnohydro3d import framework
    assert framework._backend({"backend": "mlx", "mlx_version": "0.31.2",
                               "torch_version": None}) == "mlx 0.31.2"
    assert framework._backend({"torch_version": "2.11.0"}) == "torch 2.11.0"   # older glacierfno
    monkeypatch.setitem(sys.modules, "torch", None)          # any `import torch` now fails
    cpu = SimpleNamespace(predictor=SimpleNamespace(device=SimpleNamespace(type="cpu")))
    assert framework.FnoHydro3d._gpu_peak_reset(cpu) == {}
    assert framework.FnoHydro3d._gpu_peak(cpu, {}) == {}
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        return
    mlx = SimpleNamespace(predictor=SimpleNamespace(device=SimpleNamespace(type="mlx")))
    before = framework.FnoHydro3d._gpu_peak_reset(mlx)
    after = framework.FnoHydro3d._gpu_peak(mlx, before)
    assert set(after) == {"gpu_fno_resident_gb", "gpu_fno_peak_allocated_gb"}


# -- the opt-in viscous terms (pyfnohydro3d.viscous; glacier with X-SCAPE's HistoryViscous) --

def _need_viscous():
    from pyfnohydro3d import viscous
    if not viscous.available():
        pytest.skip("this pyglacier has no viscous_history / fill_viscous_from_history")
    return viscous


@pytest.fixture(scope="module")
def eos_visc(tmp_path_factory):
    """As ``eos`` but with c_s^2 = 0.3: the bulk relaxation time diverges at 1/3."""
    T = np.linspace(0.01, 0.6, 4000)
    e = 0.243 * (T / 0.15) ** 4
    P = 0.3 * e
    s = (e + P) / T
    path = tmp_path_factory.mktemp("eos_visc") / "hrg_hotqcd_eos_SMASH_binary.dat"
    np.stack([e, P, s, T], axis=1).astype("<f8").tofile(path)
    return HotQcdEos(path)


def test_viscous_transport_parameters_and_their_origin():
    """From a given XML, from the file's prod_user_xml, else the AuAu_0_10_v1 string stage;
    MUSIC's parametrization 3 only; the framework route reads the same tags."""
    viscous = _need_viscous()
    from pyfnohydro3d.job import STRING_STAGE
    p, origin = viscous.transport_params({})
    assert origin == str(STRING_STAGE)
    assert p["shear_at_kink"] == pytest.approx(0.108) and p["bulk_max"] == pytest.approx(0.092)
    assert p["shear_T_kink"] == pytest.approx(0.206) and p["bulk_lambda_asymm"] == -0.8
    assert viscous.transport_params({"prod_user_xml": STRING_STAGE.read_bytes()}) == \
        (p, "prod_user_xml")
    assert viscous.transport_params({}, STRING_STAGE) == (p, str(STRING_STAGE))
    other = STRING_STAGE.read_text().replace(
        "<bulk_viscosity_3_max>0.092<", "<bulk_viscosity_3_max>0.05<")
    assert viscous.transport_params({"prod_user_xml": other})[0]["bulk_max"] == 0.05
    with pytest.raises(ValueError, match="parametrization"):
        viscous.transport_params({"prod_user_xml": "<MUSIC><EOS>91</EOS></MUSIC>"})
    import xml.etree.ElementTree as ET
    music = ET.parse(STRING_STAGE).getroot().find("Hydro/MUSIC")
    assert viscous.params_from_xml_reader(lambda t: music.findtext(t) or "") == p
    d = __import__("json").loads(viscous.describe(p, "here", True))
    assert d["params"] == p and d["params_from"] == "here" and d["gpu_requested"] is True


def test_viscous_surface(eos_visc):
    """surface(viscous=...): the ideal surface's cells and fields, plus pi^{mu nu} (transverse
    to u, traceless) and Pi (< 0 in an expansion); on the GPU the same to float precision."""
    viscous = _need_viscous()
    params, _ = viscous.transport_params({})
    ev = _fireball()
    hydro = PyFnoHydro3d()
    hydro.load(ev, GRID, eos_visc)
    ideal = hydro.surface(T_SW)
    assert hydro.surface_info["viscous"] is False
    surf = hydro.surface(T_SW, viscous={"params": params, "gpu": False})
    info = hydro.surface_info
    assert info["viscous"] is True and info["viscous_backend"] == "cpu"
    assert info["seconds_viscous"] >= 0
    np.testing.assert_array_equal(surf[:, :21], ideal[:, :21])
    c = columns(surf)
    pi = np.stack([surf[:, 21:31][:, k] for k in range(10)])
    assert np.isfinite(surf).all() and np.abs(pi).max() > 0
    assert np.mean(c["Pi"] < 0) > 0.9
    u = np.stack([c["u0"], c["u1"], c["u2"], c["u3"]])
    idx = {(0, 0): 0, (0, 1): 1, (0, 2): 2, (0, 3): 3, (1, 1): 4, (1, 2): 5, (1, 3): 6,
           (2, 2): 7, (2, 3): 8, (3, 3): 9}
    P = np.empty((4, 4, len(surf)))
    for (m, n), k in idx.items():
        P[m, n] = P[n, m] = pi[k]
    g = np.array([1.0, -1.0, -1.0, -1.0])
    scale = np.abs(pi).max()
    assert np.abs(np.einsum("m,mi,mni->ni", g, u, P)).max() < 1e-3 * scale   # u_mu pi^{mu nu}
    assert np.abs(np.einsum("m,mmi->i", g, P)).max() < 1e-3 * scale          # pi^mu_mu
    gpu = hydro.surface(T_SW, viscous={"params": params, "gpu": True})
    if hydro.surface_info["viscous_backend"] == "gpu":
        np.testing.assert_array_equal(gpu[:, :21], ideal[:, :21])
        np.testing.assert_allclose(gpu[:, 21:], surf[:, 21:], rtol=0,
                                   atol=1e-4 * np.abs(surf[:, 21:]).max())


def test_hadronize_file_viscous(tmp_path, eos_visc):
    """hadronize_file(viscous=True): the file says so (surface_ideal False, viscous with the
    parameters and their origin) and its units have the rebuild's time; a prod_user_xml
    without MUSIC's parametrization 3 is refused unless viscous_xml gives one."""
    viscous = _need_viscous()
    from pyglacier import paths as gpaths
    core = pytest.importorskip("pyglacier.pyjetscape_core")
    if not getattr(core, "SOFT_HAS_SAMPLE_CELLS", False):
        pytest.skip("this pyglacier core has no soft_sample_cells")
    try:
        xml = gpaths.production_dir() / "config" / "hadronize.xml"
        iss = gpaths.xscape_root() / "external_packages" / "iSS" / "iSS_tables"
    except Exception as err:
        pytest.skip(f"no glacier production tree: {err}")
    if not (xml.exists() and iss.is_dir()):
        pytest.skip("no hadronize.xml or iSS tables")
    import json
    import h5py
    from pyfnohydro3d.hadronize import hadronize_file
    from pyfnohydro3d.job import STRING_STAGE
    src = _file(tmp_path / "fireball.h5", [_fireball()], {"prod_seed": 11})
    quiet = {"oversample": 2, "eos_table": eos_visc.path, "log": lambda *a: None,
             "smooth_cf": False}
    with pytest.raises(ValueError, match="parametrization"):
        hadronize_file(src, tmp_path / "bad.h5", viscous=True, **quiet)
    out = hadronize_file(src, tmp_path / "out" / "visc_hadrons.h5", viscous=True,
                         viscous_xml=STRING_STAGE, **quiet)
    with h5py.File(out, "r") as f:
        assert f.attrs["complete"] and not f.attrs["surface_ideal"]
        assert "Include_Bulk_Visc_Yes_1_No_0 1" in f.attrs["music_input"]
        d = json.loads(f.attrs["viscous"])
        assert d["params"] == viscous.transport_params({})[0]
        assert d["params_from"] == str(STRING_STAGE) and d["gpu_requested"] is False
        u = f["units"]
        assert u["seconds_viscous"][0] >= 0 and int(u["viscous_gpu"][0]) == 0
        assert int(u["n_cells"][0]) > 100
    ideal = hadronize_file(src, tmp_path / "out" / "ideal_hadrons.h5", **quiet)
    with h5py.File(ideal, "r") as f:
        assert f.attrs["surface_ideal"] and "viscous" not in f.attrs
        assert "Include_Bulk_Visc_Yes_1_No_0 0" in f.attrs["music_input"]
        assert "seconds_viscous" not in f["units"]
