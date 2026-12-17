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
        u = f["units"]
        assert int(u["n_samples"][0]) == 2 and int(u["n_cells"][0]) > 100
        assert u["energy_ratio"][0] > 0 and u["clipped_cells"][0] == 0
    with pytest.raises(FileExistsError):
        hadronize_file(src, out, oversample=2, eos_table=eos.path, log=lambda *a: None)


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
