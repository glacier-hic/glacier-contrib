"""
tests/test_analysis_api.py

The analyses' reading, kinematics, jet and pT-hat window functions (GLACIER plan step 4(a)):
jetscape.hadrons_h5 read_units / unit_momenta / decay_level_for / samples_of /
rows_to_samples / mean_over_samples, jetscape.kinematics, jetscape.jets and
jetscape.stitching, on synthetic files and arrays.  The vectorised hole subtraction and
leading-track test against plain loops; read_units against the readers (needs a decay backend,
skipped without one); anti-kT needs FastJet (skipped without it).
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from jetscape import hadrons_h5 as H  # noqa: E402
from jetscape import jets as J  # noqa: E402
from jetscape import kinematics as K  # noqa: E402
from jetscape import stitching as S  # noqa: E402

MASS = {111: 0.138, 221: 0.5478, 211: 0.1396, 2212: 0.9383, 22: 0.0}


def _sample(rng, n=30, pids=(111, 221, 211, -211, 2212, 22)):
    pid = rng.choice(pids, n).astype(np.int32)
    p3 = rng.normal(0, 1.5, (n, 3))
    m = np.array([MASS[abs(int(q))] for q in pid])
    p = np.column_stack([np.sqrt((p3 ** 2).sum(1) + m ** 2), p3]).astype(np.float32)
    x = np.column_stack([rng.uniform(5, 12, n), rng.normal(0, 4, (n, 3))]).astype(np.float32)
    return {"pid": pid, "pstat": np.zeros(n, np.int32), "p": p, "x": x}


def _write(path, samples_per_unit, level="base", tag="jet_frag", pids=None, attrs=None):
    w = H.HadronH5Writer(str(path), tag=tag, n_samples=max(samples_per_unit),
                         attrs={"source": "x", **({"decay_level": level} if level else {}),
                                **(attrs or {})})
    for u, ns in enumerate(samples_per_unit):
        kw = {"pids": pids} if pids else {}
        w.append_unit([_sample(np.random.default_rng(10 * u + k), **kw) for k in range(ns)],
                      unit=u, event=u, seed=100 + u)
    w.close(complete=True)
    return str(path)


# ── reading ───────────────────────────────────────────────────────────────────────────────
def test_read_units_as_stored(tmp_path):
    path = _write(tmp_path / "a.h5", [2, 3, 1], level=None, pids=(211, -211, 2212, 22))
    with h5py.File(path) as f:
        r = H.read_units(f, 2)
        assert r["level"] is None and H.decay_level_for(f) is None
        assert list(r["unit_offsets"]) == [0, 2, 5] and len(r["sample_offsets"]) == 6
        assert r["p"].dtype == np.float64 and r["counts"].sum() == len(r["pid"])
        stored = np.asarray(f["hadrons/p"][: len(r["pid"])], np.float64)
        assert np.array_equal(r["p"], stored)
        p, counts, pid = H.unit_momenta(f, 2, with_pid=True)
        assert np.isin(np.abs(pid), H.CHARGED_ABS).all() and counts.sum() == len(p)
        assert counts.sum() == np.isin(np.abs(r["pid"]), H.CHARGED_ABS).sum()
        p_all, c_all = H.unit_momenta(f, 2, charged=False)
        assert np.array_equal(c_all, r["counts"])


def test_read_units_decays_as_the_readers(tmp_path):
    try:  # a decay backend: conda's pythia8 / PyPI's pythia8mc, or the core's HadronDecayer
        import pythia8  # noqa: F401
    except ImportError:
        pytest.importorskip("pythia8mc")
    path = _write(tmp_path / "b.h5", [2, 3])
    h = H.Hadrons.from_h5(path, decay_to="standard")
    with h5py.File(path) as f:
        assert H.decay_level_for(f, "base") == "base"
        assert H.decay_level_for(f, None) is None
        r = H.read_units(f, 2, "standard")
    assert r["level"] == "standard" and not np.isin(np.abs(r["pid"]), [111, 221]).any()
    so = r["sample_offsets"]
    for u in range(2):
        for k in range(int(h.samples_per_unit[u])):
            s = int(r["unit_offsets"][u]) + k
            ev = h.sample_event(u, k)
            assert np.array_equal(r["pid"][so[s]:so[s + 1]], ev["pid"])
            np.testing.assert_array_equal(r["p"][so[s]:so[s + 1]],
                                          np.asarray(ev["p"], np.float64))


def test_sample_layout_helpers():
    uo = np.array([0, 2, 3, 6])                 # 3 units: 2, 1 and 3 samples
    so = np.array([0, 4, 4, 7, 9, 10, 12])      # sample 1 empty (not hadronized)
    nsu, ns, unit_of, cs, samp, first = H.samples_of(so, uo, 3)
    assert list(nsu) == [2, 1, 3] and ns == 6 and list(unit_of) == [0, 0, 1, 2, 2, 2]
    assert list(cs) == [4, 0, 3, 2, 1, 2] and len(samp) == 12
    assert first.sum() == 4 + 3 + 2               # the particles of each unit's first sample
    idx, sample = H.rows_to_samples([2, 0], nsu, uo)
    assert list(idx) == [0, 0, 0, 1, 1] and list(sample) == [3, 4, 5, 0, 1]
    v = np.array([[2.0], [9.0], [4.0], [1.0], [2.0], [6.0]])
    m = H.mean_over_samples(v, unit_of, cs, 3)
    assert np.allclose(m[:, 0], [2.0, 4.0, 3.0])  # unit 0 without its empty sample


# ── kinematics ────────────────────────────────────────────────────────────────────────────
def test_kinematics():
    rng = np.random.default_rng(3)
    p3 = rng.normal(0, 3, (500, 3))
    p = np.column_stack([np.sqrt((p3 ** 2).sum(1) + 0.02), p3])
    pt, eta, phi = K.pt_eta_phi(p)
    assert np.allclose(pt, np.hypot(p3[:, 0], p3[:, 1]))
    assert np.allclose(eta, np.arcsinh(p3[:, 2] / pt))
    assert np.allclose(eta, H.pseudorapidity(p))
    assert np.allclose(phi, np.arctan2(p3[:, 1], p3[:, 0]))
    d = K.delta_phi(phi, phi[::-1])
    assert (d >= 0).all() and (d <= np.pi).all()
    assert np.allclose(np.cos(d), np.cos(phi - phi[::-1]))
    w = K.wrap_dphi(phi - phi[::-1])
    assert (w >= -np.pi / 2).all() and (w < 3 * np.pi / 2).all()
    assert np.allclose(np.cos(w), np.cos(phi - phi[::-1]))
    ev = rng.integers(0, 4, 500)
    edges = np.array([0.5, 1.0, 2.0, 4.0])
    hh = K.hist_per_event(ev, pt, edges, 5, w=eta)
    for e in range(5):
        assert np.allclose(hh[e], np.histogram(pt[ev == e], edges, weights=eta[ev == e])[0])
    assert np.allclose(K.hist_per_event(ev, pt, edges, 5).sum(1),
                       [((pt[ev == e] >= 0.5) & (pt[ev == e] < 4.0)).sum() for e in range(5)])


# ── jets ──────────────────────────────────────────────────────────────────────────────────
def _jets_and_negatives(rng, nev=6, nj=20, nneg=60):
    je = np.sort(rng.integers(0, nev, nj))
    jeta, jphi = rng.uniform(-1, 1, nj), rng.uniform(-np.pi, np.pi, nj)
    jx, jy = rng.normal(0, 20, nj), rng.normal(0, 20, nj)
    neg = np.column_stack([rng.integers(0, nev, nneg), rng.normal(0, 3, (nneg, 4))])
    neg[:, 1] = np.abs(neg[:, 1]) + np.sqrt((neg[:, 2:] ** 2).sum(1))
    return je, jeta, jphi, jx, jy, neg


def test_subtract_negatives_is_the_loop():
    rng = np.random.default_rng(5)
    je, jeta, jphi, jx, jy, neg = _jets_and_negatives(rng)
    _, neta, nphi = K.pt_eta_phi(neg[:, 1:5])
    sx, sy = np.zeros(len(je)), np.zeros(len(je))
    for i in range(len(je)):
        q = neg[:, 0].astype(int) == je[i]
        inside = np.hypot(neta[q] - jeta[i], K.delta_phi(nphi[q], jphi[i])) < 0.6
        sx[i], sy[i] = neg[q][inside, 2].sum(), neg[q][inside, 3].sum()
    for frac in (1.0, J.CHARGED_FRAC):
        got = J.subtract_negatives(je, jeta, jphi, jx, jy, neg, 0.6, frac)
        assert np.allclose(got, np.hypot(jx - frac * sx, jy - frac * sy), rtol=1e-12)
    assert np.array_equal(J.subtract_negatives(je, jeta, jphi, jx, jy, neg[:0], 0.6),
                          np.hypot(jx, jy))


def test_has_leading_track_is_the_loop():
    rng = np.random.default_rng(6)
    je, jeta, jphi = rng.integers(0, 5, 15), rng.uniform(-1, 1, 15), rng.uniform(-np.pi, np.pi, 15)
    ev, pt = rng.integers(0, 5, 300), rng.exponential(3, 300)
    eta, phi = rng.uniform(-1, 1, 300), rng.uniform(-np.pi, np.pi, 300)
    got = J.has_leading_track(je, jeta, jphi, ev, pt, eta, phi, 0.6, 4.0)
    ref = np.array([((ev == je[i]) & (pt > 4.0)
                     & (np.hypot(eta - jeta[i], K.delta_phi(phi, jphi[i])) < 0.6)).any()
                    for i in range(len(je))])
    assert np.array_equal(got, ref) and got.any() and not got.all()


def test_partons_holes_and_flavour(tmp_path):
    # event 0: a hole and its partner copy in hadronization_input; event 1: no hole
    partons = np.array([[0, 21, 1000, 5.0, 3.0, 0.0, 4.0],      # (shower, pid, pstat, E, px, py, pz)
                        [0, 1, -1, 2.0, 0.0, 1.5, 1.0],
                        [1, 2, 0, 9.0, 0.0, 9.0, 0.0]])
    hin = np.array([[0, 501, 0, 2.2, 0.0, 1.5, 1.0],            # (pid, col, acol, E, px, py, pz)
                    [0, 0, 0, 1.0, 0.3, 0.0, 0.0]])
    init = np.array([[0, 21, 1000, 3.0, 0.0, 4.0, 5.0], [0, 2, 1000, -3.0, 0.0, -4.0, 5.0],
                     [1, 1, 1000, 0.0, 9.0, 0.0, 9.0]])     # (shower, pid, pstat, px, py, pz, E)
    with h5py.File(tmp_path / "j.h5", "w") as h:
        h["partons/data"], h["partons/offsets"] = partons, [0, 2, 3]
        h["hadronization_input/data"], h["hadronization_input/offsets"] = hin, [0, 2, 2]
        h["initiators/data"], h["initiators/offsets"] = init, [0, 2, 3]
    with h5py.File(tmp_path / "j.h5") as h:
        neg = J.negative_partons(h, 2)
        hard = J.hard_partons(h, 2)
    assert np.array_equal(neg, [[0, 2.0, 0.0, 1.5, 1.0], [0, 2.2, 0.0, 1.5, 1.0]])
    assert hard.shape == (3, 4) and list(hard[:, 0]) == [0, 0, 1] and list(hard[:, 1]) == [21, 2, 1]
    _, eta0, phi0 = K.pt_eta_phi(np.array([[5.0, 3.0, 0.0, 4.0]]))
    fl = J.jet_flavour(np.array([0, 1, 1]), np.array([eta0[0], 0.0, 3.0]),
                       np.array([phi0[0], np.pi / 2, np.pi / 2]), hard, 0.4)
    assert list(fl) == [2, 1, 0]
    with h5py.File(tmp_path / "e.h5", "w"):
        pass
    with h5py.File(tmp_path / "e.h5") as h:
        assert J.negative_partons(h, 1).shape == (0, 5) and J.hard_partons(h, 1).shape == (0, 4)


def test_antikt_back_to_back():
    pytest.importorskip("fastjet")
    pytest.importorskip("awkward")
    # event 0: two back-to-back 20 GeV pencils; event 1: one soft particle (below ptmin)
    p = np.array([[20.0, 20.0, 0.0, 0.0], [5.0, 5.0, 0.1, 0.0], [20.0, -20.0, 0.0, 0.0],
                  [0.5, 0.0, 0.5, 0.0]])
    ev = np.array([0, 0, 0, 1])
    je, pt, eta, phi, jx, jy = J.antikt(p, ev, 2, 0.4, ptmin=1.0, full=True)
    assert list(je) == [0, 0] and np.allclose(sorted(pt), [20.0, np.hypot(25.0, 0.1)])
    assert np.allclose(np.sort(jx), [-20.0, 25.0])
    assert len(J.antikt(p[:0], ev[:0], 2, 0.4)[0]) == 0


# ── pT-hat windows ────────────────────────────────────────────────────────────────────────
def test_pooled_window_sigma():
    files = [([(5.0, 7.0), (7.0, 9.0)], np.array([2.0, 1.0]), np.array([100.0, 50.0])),
             ([(7.0, 9.0), (9.0, 11.0)], np.array([3.0, 0.5]), np.array([150.0, 40.0]))]
    wl, sigma, index = S.pooled_window_sigma(files)
    assert wl == [(5.0, 7.0), (7.0, 9.0), (9.0, 11.0)]
    assert np.allclose(sigma, [2.0, (1.0 * 50 + 3.0 * 150) / 200, 0.5])
    assert [list(g) for g in index] == [[0, 1], [1, 2]]


def test_stitch_pieces_without_and_with_overlap():
    rng = np.random.default_rng(9)
    wins = [(5.0, 7.0), (7.0, 9.0)]
    win = rng.integers(0, 2, 300)
    pthat = np.array([rng.uniform(*wins[k]) for k in win])
    sigma = np.array([4.0, 1.0])
    w, j, pieces, group, groups, wide = S.stitch_pieces(wins, win, pthat, sigma)
    nk = np.bincount(win, minlength=2)
    assert np.allclose(w, sigma[win] / nk[win]) and pieces == wins and list(group) == list(win)
    # a narrow window inside the wide one: pieces 5-6, 6-7; the total cross section is kept
    wins2 = [(5.0, 7.0), (6.0, 7.0)]
    win2 = np.r_[np.zeros(200, int), np.ones(100, int)]
    pthat2 = np.r_[rng.uniform(5, 7, 200), rng.uniform(6, 7, 100)]
    w2, j2, pieces2, group2, groups2, wide2 = S.stitch_pieces(wins2, win2, pthat2,
                                                              np.array([4.0, 2.0]))
    assert pieces2 == [(5.0, 6.0), (6.0, 7.0)] and wide2 == [0] and set(group2) == {0}
    n56 = np.sum(pthat2[:200] < 6.0)
    assert np.isclose(w2[j2 == 0].sum(), 4.0 * n56 / 200)


def test_error_groups_and_grouped_sum():
    keys = np.array([[0, 0], [0, 0], [0, 1], [1, 0]])
    gidx, ng = S.error_groups(keys)
    assert list(gidx) == [0, 0, 1, 2] and ng == 3
    x = np.array([[1.0, 2.0], [3.0, 0.0], [0.5, 1.0], [2.0, 2.0]])
    s, eg, ee = S.grouped_sum(x, gidx, ng)
    assert np.allclose(s, x.sum(0)) and np.allclose(ee, np.sqrt((x ** 2).sum(0)))
    assert np.allclose(eg, np.sqrt([4.0 ** 2 + 0.5 ** 2 + 2.0 ** 2, 2.0 ** 2 + 1.0 + 4.0]))
    s1, eg1, ee1 = S.grouped_sum(x, np.arange(4), 4)
    assert np.array_equal(eg1, ee1)
    assert S.error_groups(np.zeros((0, 2)))[1] == 0
