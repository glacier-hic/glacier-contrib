"""
contribs/PyFnoHydro3d/tests/test_smooth_iss.py -- pyfnohydro3d.smooth_iss: the kernel against
float64 NumPy, the decay table, the settings it refuses, and the whole of it against iSS's own
samples of the same surface.  Needs an iSS tree; the kernel's tests an NVIDIA GPU and nvcc.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from test_pyfnohydro3d import (GRID, T_SW, _file, _fireball, _need_viscous,  # noqa: F401
                               eos_visc)

from pyglacier import paths as gpaths
from pyfnohydro3d import PyFnoHydro3d, smooth_decays, smooth_iss

#: decays per species and pT node in these tests' table (default 4000)
SAMPLES = 500


@pytest.fixture(scope="module")
def tables():
    try:
        path = gpaths.xscape_root() / "external_packages" / "iSS" / "iSS_tables"
    except Exception as err:
        pytest.skip(f"no X-SCAPE tree: {err}")
    if not (path / smooth_iss.DELTAF_TABLE).exists():
        pytest.skip("no iSS tables")
    return path


@pytest.fixture(scope="module")
def own_cache(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("PYFNOHYDRO3D_CACHE", str(tmp_path_factory.mktemp("cache")))
        yield


def _need_gpu():
    if not smooth_iss.available():
        pytest.skip("no NVIDIA GPU, or no nvcc")


def _viscous_surface(eos):
    viscous = _need_viscous()
    hydro = PyFnoHydro3d()
    hydro.load(_fireball(), GRID, eos)
    params, _ = viscous.transport_params({})
    return hydro.surface(T_SW, viscous={"params": params, "gpu": False})


@pytest.mark.parametrize("delta_f", [True, False])
def test_kernel_matches_numpy(tables, eos_visc, own_cache, delta_f):
    _need_gpu()
    cells = _viscous_surface(eos_visc)[::40]
    args = (cells, [0.138, 0.938, 1.5], [0.3, 1.1, 2.7], [-0.7, 0.4], [0.2, 2.9])
    kw = {"tables": tables, "shear": delta_f, "bulk": delta_f}
    ref = smooth_iss.primaries_numpy(*args, **kw)
    assert (ref > 0).all()
    np.testing.assert_allclose(smooth_iss.primaries(*args, **kw), ref, rtol=2e-4)


def test_kernel_sums_all_that_counts(tables, eos_visc, own_cache):
    """More cells than one stretch of the kernel and flow in all directions, where most cells give
    nothing at a point: the cut on small terms and the stretches lose nothing.  And the same bits
    in every run."""
    _need_gpu()
    cells = np.concatenate([_viscous_surface(eos_visc)] * 3)
    assert len(cells) > 2 * 8192
    pt, y, phi = [0.2, 1.5, 3.8], [-3.9, 0.3], 2 * np.pi * np.arange(40) / 40
    out = smooth_iss.primaries(cells, [0.138, 2.3], pt, y, phi, tables=tables)
    ref = smooth_iss.primaries_numpy(cells, [0.138, 2.3], pt, y, phi[[0, 13, 39]],
                                     tables=tables)
    np.testing.assert_allclose(out[..., [0, 13, 39]], ref, rtol=2e-4)
    again = smooth_iss.primaries(cells, [0.138, 2.3], pt, y, phi, tables=tables)
    assert np.array_equal(out, again)


def test_narrow_rapidity_bins(tables, eos_visc, own_cache):
    """Bins of 0.25 with two points each add up to those of 0.5 with three."""
    _need_gpu()
    cells = _viscous_surface(eos_visc)
    kw = {"decay_samples": SAMPLES, "pt_edges": (0.5, 1, 2)}         # a small decay table
    wide = smooth_iss.SmoothHadrons(tables, **kw)(cells)
    fine = smooth_iss.SmoothHadrons(tables, dy=0.25, y_points=2, **kw)
    assert len(fine.y) == 32 and fine.y[0] == pytest.approx(-3.875)
    both = fine(cells).reshape(wide.shape[:2] + (16, 2, 32)).sum(3)
    for axes, tol in ((0, 2, 3), 0.015), ((0, 1, 3), 0.06), ((1, 2, 3), 0.015):     # pT, y, group
        np.testing.assert_allclose(both.sum(axes), wide.sum(axes), rtol=tol)


def test_kernel_refuses_what_it_cannot_do(tables):
    cells = np.zeros((2, 32), dtype=np.float32)
    with pytest.raises(ValueError, match="SURFACE_CELL_COLUMNS"):
        smooth_iss.primaries(cells[:, :31], [0.138], [1.0], [0.0], [0.0], tables=tables)
    cells[:, 18] = 0.1                                        # muB
    with pytest.raises(ValueError, match="conserved charges"):
        smooth_iss.primaries(cells, [0.138], [1.0], [0.0], [0.0], tables=tables)


def test_yield_is_kept_within_its_bounds(tables):
    """A bulk pressure far too large: iSS cuts the yield at 0 and at twice the equilibrium's."""
    cells = np.zeros((3, 32), dtype=np.float32)
    cells[:, [0, 4, 8, 12, 13]] = 5.0, 1.0, 1.0, 0.24, 0.15    # tau, ds0, u0, e, T: at rest
    cells[1:, 31] = 10.0, -10.0
    n = smooth_iss._prepare(cells, [0.138, 0.938], tables, True, True)[1]
    assert (n[0] > 0).all()
    assert sorted(n[1:, 0] / n[0, 0]) == pytest.approx([0, 2])
    assert sorted(n[1:, 1] / n[0, 1]) == pytest.approx([0, 2])


def test_no_cells_no_hadrons(tables):
    empty = np.zeros((0, 32), dtype=np.float32)
    assert not smooth_iss.primaries(empty, [0.138], [1.0], [0.0], [0.0], tables=tables).any()


def test_decays_conserve_energy_and_momentum(tables):
    hadrons = smooth_decays.HadronList(tables)
    rng = np.random.default_rng(3)
    n = 200
    for pid in (113, 223, 2224, 333):                         # rho0, omega (3-body), Delta++, phi
        m = np.full(n, hadrons[pid]["m"])
        p = rng.normal(size=(3, n))
        P = np.vstack([np.sqrt(m ** 2 + (p ** 2).sum(0)), p])
        total, daughters = np.zeros((4, n)), np.zeros(n, dtype=int)
        for d, md, pd, i in smooth_decays._decay(rng, hadrons, pid, m, P):
            np.add.at(total.T, i, pd.T)
            np.add.at(daughters, i, 1)
            np.testing.assert_allclose(pd[0] ** 2 - (pd[1:] ** 2).sum(0), md ** 2, atol=1e-9)
        np.testing.assert_allclose(total, P, atol=1e-9)
        assert set(daughters) <= {2, 3}


def _settings(**iss):
    root = ET.Element("jetscape")
    node = ET.SubElement(ET.SubElement(root, "SoftParticlization"), "iSS")
    values = {"hydro_mode": 2, "include_deltaf_shear": 1, "include_deltaf_bulk": 1,
              "deltaf_type": 20, "Perform_resonance_decays": 1, "decay_smash_list": 1}
    for k, v in {**values, **iss}.items():
        ET.SubElement(node, k).text = f" {v} "
    return root


def test_settings_of_the_job():
    music = "EOS_to_use 91  # hotQCD, SMASH\nInclude_Rhob_Yes_1_No_0 0\n"
    check = smooth_iss.check_settings
    assert check(_settings(), music) == {"shear": True, "bulk": True}
    assert check(ET.tostring(_settings(include_deltaf_bulk=0)), music.encode()) == \
        {"shear": True, "bulk": False}
    for bad in ({"deltaf_type": 21}, {"Perform_resonance_decays": 0}, {"decay_smash_list": 0},
                {"hydro_mode": 1}):
        with pytest.raises(ValueError, match=next(iter(bad))):
            check(_settings(**bad), music)
    with pytest.raises(ValueError, match="SMASH"):
        check(_settings(), "EOS_to_use 9\n")
    # GLACIER's music_input template has it on, the job's XML switches it off
    check(_settings(), "EOS_to_use 91\nInclude_Rhob_Yes_1_No_0 1\n")


def test_against_iss(tables, tmp_path, eos_visc, own_cache):
    """The same viscous surface through iSS (sampled, decayed) and through SmoothHadrons with
    the job's settings: every group's yield, pT spectrum, rapidity and phi distribution agree
    within iSS's statistics."""
    _need_gpu()
    _need_viscous()
    h5py = pytest.importorskip("h5py")
    core = pytest.importorskip("pyglacier.pyjetscape_core")
    if not getattr(core, "SOFT_HAS_SAMPLE_CELLS", False):
        pytest.skip("this pyglacier core has no soft_sample_cells")
    if not getattr(core, "ISS_DECAYS_SMASH_LIST", False):
        pytest.skip("this iSS does not decay the SMASH list")
    from pyfnohydro3d.hadronize import hadronize_file
    from pyfnohydro3d.job import STRING_STAGE
    n = 4000
    src = _file(tmp_path / "fireball.h5", [_fireball()], {"prod_seed": 11})
    out = hadronize_file(src, tmp_path / "hadrons.h5", oversample=n, eos_table=eos_visc.path,
                         log=lambda *a: None, smooth_cf=False, viscous=True,
                         viscous_xml=STRING_STAGE, save_surface=tmp_path)
    cells, = tmp_path.glob("*_surface.npy")
    with h5py.File(out, "r") as f:
        smooth = smooth_iss.SmoothHadrons.from_job(
            f.attrs["hadronize_xml"], f.attrs["music_input"], tables, decay_samples=SAMPLES)
        E, px, py, pz = f["hadrons/p"][:].astype(float).T
        pid = np.abs(f["hadrons/pid"][:])
    assert smooth.shear and smooth.bulk
    mean = smooth(np.load(cells))
    group = np.full(len(pid), 6)
    for k, g in smooth_decays._GROUP.items():
        group[pid == k] = g
    sample = np.stack([group, np.hypot(px, py), np.arctanh(pz / E),
                       np.arctan2(py, px) % (2 * np.pi)], axis=1)
    edges = [np.arange(8) - 0.5, smooth.pt_edges, np.arange(-4, 4.25, 0.5),
             np.linspace(0, 2 * np.pi, 33)]
    drawn = np.histogramdd(sample, edges)[0]
    pull = []
    # per group: yields, pT, y, phi; then pT and y of all together
    for axes in ((1, 2, 3), (2, 3), (1, 3), (1, 2), (0, 2, 3), (0, 1, 3)):
        a, b = drawn.sum(axes), mean.sum(axes) * n
        big = b > 200
        pull.append(((a - b) / np.sqrt(b))[big])
        # 1.5 % beside iSS's statistics (the short decay table, resonances' spread of counts)
        assert (np.abs(a - b)[big] < 4.5 * np.sqrt(b[big]) + 0.015 * b[big]).all(), axes
    assert len(np.concatenate(pull)) > 100
    assert mean.sum() * n == pytest.approx(drawn.sum(), rel=0.01)
