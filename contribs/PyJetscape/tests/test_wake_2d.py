"""
tests/test_wake_2d.py

The 2+1D wake's moment legs (run_prod_wake_2d.py, jetscape.wake2d):

* the Gram-Charlier weights give back the moments they are built from, and the legs'
  coefficients cancel the bulk (identical emission in every leg -> no wake);
* fold_2d's wake integrates over y to leg A minus the background;
* with a built pyjetscape_core: the droplet weights and the CausalLiquefier's 2D kernel
  (normalized to one, eta-integral of the 3D kernel), and the 2D deposit of synthetic droplets
  on a boost-invariant grid (J^x exact, J^eta = 0);
* the driver's job XML (--dry-run): the background before <Eloss>, one weighted jet leg per
  moment after it, a 3D user XML refused.
"""

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from jetscape import wake2d  # noqa: E402

EXAMPLE = ROOT / "example"
DRIVER = EXAMPLE / "prod_AuAu_0_10_jet" / "run_prod_wake_2d.py"
XML_2D = EXAMPLE / "config" / "AuAu_SIMS_2d_AA22_v2.xml"
XML_3D = EXAMPLE / "config" / "AuAu_JS_tune_AA22_3d.xml"


def _core():
    try:
        from jetscape import pyjetscape_core as core
    except ImportError:
        pytest.skip("no compiled pyjetscape_core")
    return core


# ── the weights ──────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("n_max", [2, 3])
def test_gram_charlier_weights_reproduce_the_moments(n_max):
    eta_c, sigma2 = 0.7, 0.3
    eta = np.linspace(eta_c - 12, eta_c + 12, 24001)
    de = eta[1] - eta[0]
    u = eta - eta_c
    w = wake2d.gram_charlier_weights(eta, eta_c, sigma2, n_max)
    for n in range(n_max + 1):
        for m in range(n_max + 1):
            got = np.sum(w[n] * u ** m) * de
            assert got == pytest.approx(1.0 if n == m else 0.0, abs=1e-9), (n, m)


@pytest.mark.parametrize("n_max", [2, 3])
def test_identical_legs_give_no_wake(n_max):
    eta = np.linspace(-3, 3, 101)
    tags = ["bulk_bg", "bulk_jet", "bulk_jet_m1p", "bulk_jet_m1m", "bulk_jet_m2"]
    if n_max == 3:
        tags += ["bulk_jet_m3p", "bulk_jet_m3m"]
    total = sum(wake2d.leg_weight(t, eta, 0.2, 0.05, 0.4, n_max) for t in tags)
    assert np.max(np.abs(total)) < 1e-12


def test_leg_coefficients():
    r2 = 0.4 ** 2
    assert wake2d.leg_coefficients("bulk_jet", 0.4) == {0: 1.0, 2: pytest.approx(r2)}
    assert wake2d.leg_coefficients("bulk_jet_m1m", 0.4) == {1: -1.0}
    assert wake2d.leg_coefficients("bulk_jet_m1p", 0.4, n_max=3) == {1: 1.0,
                                                                     3: pytest.approx(3 * r2)}
    assert wake2d.leg_coefficients("bulk_bg", 0.4) == {0: -1.0, 2: pytest.approx(-(1 + r2))}
    with pytest.raises(ValueError):
        wake2d.leg_coefficients("bulk_jet_m3p", n_max=2)
    # the solver route: M2 = C - bg, no sigma_r in it
    assert wake2d.leg_coefficients("bulk_jet", 0.4, m2="solver") == {0: 1.0, 2: 0.0}
    assert wake2d.leg_coefficients("bulk_bg", 0.4, m2="solver") == {0: -1.0, 2: -1.0}
    with pytest.raises(ValueError):
        wake2d.leg_coefficients("bulk_jet", m2="fitted")


@pytest.mark.parametrize("m2", ["calibrated", "solver"])
def test_identical_legs_give_no_wake_either_route(m2):
    eta = np.linspace(-3, 3, 101)
    tags = ["bulk_bg", "bulk_jet", "bulk_jet_m1p", "bulk_jet_m1m", "bulk_jet_m2"]
    total = sum(wake2d.leg_weight(t, eta, 0.2, 0.05, 0.3, 2, m2) for t in tags)
    assert np.max(np.abs(total)) < 1e-12


def test_eta_s_of():
    eta = np.array([-1.5, 0.0, 0.3, 2.0])
    tau = np.array([3.0, 5.0, 1.0, 8.0])
    x = np.column_stack([tau * np.cosh(eta), np.zeros(4), np.zeros(4), tau * np.sinh(eta)])
    assert np.allclose(wake2d.eta_s_of(x), eta)


def test_fold_integrates_to_a_minus_bg():
    delta = np.linspace(-5, 5, 201)
    bulk = 100 * np.exp(-0.5 * delta ** 2)              # the same bulk in every leg
    wake_a = 3 * np.exp(-0.5 * (delta / 0.8) ** 2)       # leg A's extra emission
    em = {"bulk_bg": bulk, "bulk_jet": bulk + wake_a, "bulk_jet_m1p": bulk + 0.4 * wake_a,
          "bulk_jet_m1m": bulk + 0.1 * wake_a, "bulk_jet_m2": bulk + 0.2 * wake_a}
    y = np.linspace(-8, 8, 321)
    wake = sum(wake2d.fold_2d(em[t], delta, t, y, 0.5, 0.1) for t in em)
    assert np.trapezoid(wake, y) == pytest.approx(np.trapezoid(wake_a, delta), rel=1e-6)
    # B+ - B- > 0: the wake moves forward of eta_c, by M1 / M0 = 0.3 in eta_s
    mean = np.trapezoid(y * wake, y) / np.trapezoid(wake, y)
    assert mean == pytest.approx(0.5 + 0.3, abs=1e-3)


def test_replicate_2d_surface_weights_and_eta():
    cells = np.zeros((3, 32))
    cells[:, 0] = 5.0
    cells[:, 4] = [1.0, 2.0, 3.0]
    rep = wake2d.replicate_2d_surface(cells, "bulk_jet", 0.4, 0.1, n_eta=41)
    assert rep.shape == (3 * 41, 32)
    eta = rep[::3, 3]
    w = wake2d.leg_weight("bulk_jet", eta, 0.4, 0.1) * (eta[1] - eta[0])
    assert np.allclose(rep[::3, 4], w)
    assert np.allclose(rep[2::3, 4], 3 * w)


# ── the C++ (needs a build) ───────────────────────────────────────────────────────────
def test_droplet_weights():
    core = _core()
    if not hasattr(core.LiquefierBase, "droplet_weight"):
        pytest.skip("X-SCAPE without droplet weights")
    f = core.LiquefierBase.droplet_weight
    assert f("1", 2.0, 0.5) == 1.0
    assert f("eta+", 2.0, 0.5) == pytest.approx(1.5) and f("eta+", 0.0, 0.5) == 0.0
    assert f("eta-", 0.0, 0.5) == pytest.approx(0.5) and f("eta-", 1.0, 0.5) == 0.0
    assert f("eta2", -1.0, 0.5) == pytest.approx(2.25)
    assert f("eta3-", -1.0, 0.0) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        f("eta+-", 0.0, 0.0)


def test_kernel_2d_is_normalized_and_the_eta_integral():
    core = _core()
    if not hasattr(core.CausalLiquefier, "kernel_2d"):
        pytest.skip("X-SCAPE without the liquefier's 2D mode")
    lq = core.CausalLiquefier(0.02, 0.2, 0.2, 0.1)
    lq.set_t_delay(1.0)
    tau_d, tau = 0.8, 1.8
    rmax = lq.c_diff * (tau - tau_d)
    r = np.linspace(1e-4, rmax, 3001)
    a = np.array([lq.kernel_2d(tau, tau_d, x)[0] for x in r])
    # ~1 (the 3D kernel's own normalization: 1.003 at tau - tau_d = 1 fm, from its finite
    # wave-front shell; the normalization on the hydro grid takes it out)
    assert np.trapezoid(2 * np.pi * r * a, r) * tau * lq.dtau == pytest.approx(1.0, abs=1e-2)
    # the eta' integral of the 3D kernel's flux at one radius, brute force
    rho = 0.4 * rmax
    e = np.linspace(-2, 2, 40001)
    dt, z = tau * np.cosh(e) - tau_d, tau * np.sinh(e)
    rr = np.hypot(rho, z)
    rh = np.array([lq.kernel_rho(t, x) for t, x in zip(dt, rr)])
    jr = np.array([lq.kernel_j(t, x) for t, x in zip(dt, rr)])
    jt = (rh * np.cosh(e) - z / rr * jr * np.sinh(e)) / lq.dtau
    assert lq.kernel_2d(tau, tau_d, rho)[0] == pytest.approx(np.sum(jt) * (e[1] - e[0]),
                                                           rel=1e-4)


def test_kernel_moments_and_eta_current():
    core = _core()
    if not hasattr(core.CausalLiquefier, "kernel_2d_moments"):
        pytest.skip("X-SCAPE without the kernel moments")
    lq = core.CausalLiquefier(0.02, 0.2, 0.2, 0.1)
    lq.set_t_delay(1.0)
    tau_d, tau, rho = 0.8, 1.8, 0.3
    k = lq.kernel_2d_moments(tau, tau_d, rho)
    e = np.linspace(-2, 2, 40001)
    dt, z = tau * np.cosh(e) - tau_d, tau * np.sinh(e)
    rr = np.hypot(rho, z)
    rh = np.array([lq.kernel_rho(t, x) for t, x in zip(dt, rr)])
    jr = np.array([lq.kernel_j(t, x) for t, x in zip(dt, rr)])
    jt = (rh * np.cosh(e) - z / rr * jr * np.sinh(e)) / lq.dtau
    de = e[1] - e[0]
    assert k["b"] == pytest.approx(np.sum(jt * e ** 2) * de, rel=1e-4)
    assert k["bc"] == pytest.approx(np.sum(jt * e ** 2 * np.cosh(e)) * de, rel=1e-4)
    assert k["s1"] == pytest.approx(np.sum(jt * e * np.sinh(e)) * de, rel=1e-4)


def test_2d_deposit_of_weighted_droplets():
    core = _core()
    if not hasattr(core.LiquefierBase, "get_source_weighted"):
        pytest.skip("X-SCAPE without droplet weights")
    dtau, dx, nx = 0.02, 0.2, 61
    lq = core.CausalLiquefier(dtau, dx, dx, 0.1)
    lq.set_t_delay(0.5)
    lq.set_hydro_step(dtau)
    drops = [(0.6, 0.3, -0.2, 0.8, 4.0, 1.0, -0.5), (1.0, -0.5, 0.4, -0.3, 3.0, -0.7, 0.2)]
    for td, x, y, eta, E, px, py in drops:
        mT = np.sqrt(max(E ** 2 - px ** 2 - py ** 2, 0.0)) / np.cosh(eta)
        lq.add_a_droplet(core.Droplet([td, x, y, eta], [E, px, py, mT * np.sinh(eta)]))
    x0 = -0.5 * nx * dx
    lq.set_hydro_grid(nx, nx, x0, x0, dx, dx)
    assert lq.boost_invariant()
    xs = x0 + dx * np.arange(nx)
    eta_c = lq.droplet_eta_stats()["eta_mean"]
    tot = np.zeros(4)
    for n in range(int(round((1.6 - 0.9) / dtau)) + 1):
        tau = 0.9 + n * dtau
        lq.prepare_active_droplets(tau - dtau, tau + 2 * dtau)
        lq.normalize_active_droplets(tau, dtau)
        for ix in range(nx):
            for iy in range(nx):
                tot += np.array(lq.get_source_weighted(tau, xs[ix], xs[iy], 0.0, "eta+",
                                                       eta_c)) * tau * dtau * dx * dx
    w = [core.LiquefierBase.droplet_weight("eta+", d[3], eta_c) for d in drops]
    assert tot[1] == pytest.approx(sum(wi * d[5] for wi, d in zip(w, drops)), rel=1e-4)
    assert tot[3] == 0.0


def test_2d_kernel_moments_add_the_kernel_width():
    core = _core()
    if not hasattr(core.CausalLiquefier, "kernel_2d_moments"):
        pytest.skip("X-SCAPE without the kernel moments")
    dtau, dx, nx = 0.02, 0.2, 41
    lq = core.CausalLiquefier(dtau, dx, dx, 0.1)
    lq.set_t_delay(0.5)
    lq.set_hydro_step(dtau)
    td, eta, E, px = 0.6, 0.7, 4.0, 1.0
    mT = np.sqrt(E ** 2 - px ** 2) / np.cosh(eta)
    lq.add_a_droplet(core.Droplet([td, 0.0, 0.0, eta], [E, px, 0.0, mT * np.sinh(eta)]))
    x0 = -0.5 * nx * dx
    lq.set_hydro_grid(nx, nx, x0, x0, dx, dx)
    xs = x0 + dx * np.arange(nx)
    eta_c = 0.2
    tot = {k: np.zeros(4) for k in ("plain", "exact", "cur")}
    for n in range(int(round((1.3 - 0.9) / dtau)) + 1):
        tau = 0.9 + n * dtau
        lq.prepare_active_droplets(tau - dtau, tau + 2 * dtau)
        lq.normalize_active_droplets(tau, dtau)
        for ix in range(nx):
            for iy in range(nx):
                f = tau * dtau * dx * dx
                args = (tau, xs[ix], xs[iy], 0.0)
                tot["plain"] += np.array(lq.get_source_weighted(*args, "eta2", eta_c, False)) * f
                tot["exact"] += np.array(lq.get_source_weighted(*args, "eta2", eta_c, True)) * f
                tot["cur"] += np.array(lq.get_source_weighted(*args, "eta_current", eta_c)) * f
    u2 = (eta - eta_c) ** 2
    assert tot["plain"][1] == pytest.approx(u2 * px, rel=1e-4)
    extra = tot["exact"][1] / px - u2               # the kernel's <eta'^2> (normalized)
    assert 0.02 < extra < 0.12                       # rms ~0.2 at tau_d = 0.6
    assert tot["cur"][3] < 0 and tot["cur"][:3].tolist() == [0.0, 0.0, 0.0]


# ── the driver (--dry-run: no build needed) ───────────────────────────────────────────
def _dry(tmp_path, *extra, user_xml=XML_2D):
    cmd = [sys.executable, str(DRIVER), "--events", "4", "--seed", "3", "--reuse", "2",
           "--user-xml", str(user_xml), "--seed-registry", "none", "--outdir", str(tmp_path),
           "--dry-run", *extra]
    return subprocess.run(cmd, cwd=DRIVER.parent, capture_output=True, text=True, timeout=300,
                          check=False)


def test_driver_job_xml(tmp_path):
    r = _dry(tmp_path, "--moments", "3", "--eta-c", "0.25")
    assert r.returncode == 0, r.stderr + r.stdout
    root = ET.parse(next(tmp_path.glob("wake_2d*.xml"))).getroot()
    names = [h.findtext("MUSIC/name").strip() for h in root.findall("Hydro")]
    assert names == ["MUSIC_1", "MUSIC_2", "MUSIC_3", "MUSIC_4", "MUSIC_5", "MUSIC_6",
                     "MUSIC_7"]
    kids = [c.tag for c in root]
    assert kids.index("Eloss") == kids.index("Hydro") + 1          # the background first
    weights = [h.findtext("MUSIC/droplet_weight") for h in root.findall("Hydro")[1:]]
    assert weights == ["1", "eta+", "eta-", "eta2", "eta3+", "eta3-"]
    assert all(h.findtext("MUSIC/droplet_weight_eta_c") == "0.25"
               for h in root.findall("Hydro")[1:])
    assert root.findtext("Hydro/AddLiquefier").strip() == "false"
    assert root.find("Hard/PythiaGun/extraHard") is None
    assert "bulk_jet_m3m" in r.stdout


def test_driver_solver_route(tmp_path):
    r = _dry(tmp_path, "--m2", "solver")
    assert r.returncode == 0, r.stderr + r.stdout
    root = ET.parse(next(tmp_path.glob("wake_2d*.xml"))).getroot()
    legs = {h.findtext("MUSIC/name").strip(): h.find("MUSIC") for h in root.findall("Hydro")}
    assert legs["MUSIC_2"].findtext("store_evolution").strip() == "1"
    assert legs["MUSIC_5"].findtext("eta_moment_leg") == "MUSIC_2"
    assert legs["MUSIC_5"].findtext("eta_moment_background") == "MUSIC_1"
    assert legs["MUSIC_3"].find("eta_moment_leg") is None
    # the calibrated route (default) has no solver
    r = _dry(tmp_path / "cal")
    root = ET.parse(next((tmp_path / "cal").glob("wake_2d*.xml"))).getroot()
    assert all(h.find("MUSIC/eta_moment_leg") is None for h in root.findall("Hydro"))


def test_driver_both_routes(tmp_path):
    r = _dry(tmp_path, "--m2", "both", "--write-surfaces", "--write-fields", "2,4")
    assert r.returncode == 0, r.stderr + r.stdout
    root = ET.parse(next(tmp_path.glob("wake_2d*.xml"))).getroot()
    legs = {h.findtext("MUSIC/name").strip(): h.find("MUSIC") for h in root.findall("Hydro")}
    assert len(legs) == 6 and legs["MUSIC_6"].findtext("droplet_weight") == "eta2"
    assert legs["MUSIC_6"].findtext("eta_moment_leg") == "MUSIC_2"
    assert legs["MUSIC_5"].find("eta_moment_leg") is None            # C: calibrated
    assert all(legs[m].findtext("store_evolution").strip() == "1"
               for m in ("MUSIC_2", "MUSIC_3", "MUSIC_6"))           # --write-fields
    assert "bulk_jet_m2s" in r.stdout


def test_liquefier_in_2d_scripts_import():
    import importlib.util
    d = EXAMPLE / "liquefier_in_2d"
    for name in ("smooth_phi", "smooth2d", "compare", "ref3d"):
        spec = importlib.util.spec_from_file_location(f"_l2d_{name}", d / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(d))
        spec.loader.exec_module(mod)
    assert len(mod.DPHI) == 24 if hasattr(mod, "DPHI") else True


def test_smooth_phi_integrates_to_smooth_cf():
    import importlib.util
    d = EXAMPLE / "liquefier_in_2d"
    sys.path.insert(0, str(d))
    spec = importlib.util.spec_from_file_location("_l2d_sp", d / "smooth_phi.py")
    sp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sp)
    rng = np.random.default_rng(1)
    n = 200
    cells = np.zeros((n, 32))
    cells[:, 0] = rng.uniform(5, 9, n)
    cells[:, 1:3] = rng.normal(0, 4, (n, 2))
    cells[:, 3] = rng.normal(0, 0.5, n)
    cells[:, 4] = rng.uniform(0.1, 1, n)
    cells[:, 5:7] = rng.normal(0, 0.3, (n, 2))
    ux, uy = rng.normal(0, 0.6, (2, n))
    cells[:, 9], cells[:, 10] = ux, uy
    cells[:, 8] = np.sqrt(1 + ux ** 2 + uy ** 2)
    cells[:, 13] = 0.136
    phis = np.linspace(0, 2 * np.pi, 181)[:-1]
    s = sp.spectra_phi(cells, 0.3, phis, backend="numpy")
    sp.scf.Y_HALF, sp.scf.NY, sp.scf.PT_GRID = 1e-6, 1, sp.PT_GRID
    ref = sp.scf.spectra(cells, 0.3, backend="numpy")
    assert np.allclose(s.sum(-1) * (2 * np.pi / 180), ref, rtol=1e-10)


def test_driver_refuses_a_3d_medium(tmp_path):
    r = _dry(tmp_path, user_xml=XML_3D)
    assert r.returncode != 0 and "grid_max_z" in (r.stderr + r.stdout)
