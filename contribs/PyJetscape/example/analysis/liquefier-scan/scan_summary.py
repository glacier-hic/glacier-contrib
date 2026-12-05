#!/usr/bin/env python3
"""
scan_summary.py -- the liquefier scan (run_scan.sh) reduced to one small file, job by job in
parallel processes, then merged.

    python scan_summary.py [OUT] [-j 16] [--parts hydro,hadrons[,cf]] [--force] [--only SETTING ...]
    -> OUT/summary/jobs/<setting>__<y>__<q|g>_phi<0|90>__<seed>.npz   (one per job, kept: a rerun
       redoes only missing jobs or parts)
    -> OUT/summary/scan_summary.npz                                  (all jobs, one row per event)

OUT defaults to $OUT, else ~/liquefier_scan.  Every per-event array has the event axis first;
the merged file adds the event's setting, y group, species, direction, background seed, index
in its job, gun pT and y, the background's participant plane and in-/out-of-plane flag.  Event
k of a job is event k of the same job in every other setting (same gun point, same background,
and for the settings that act after the energy loss the same showers and droplets), so
differences to the baseline can be taken event by event.

Parts
-----
hydro    (pair file; no sampling noise)
  bal_*            energy bookkeeping (../jet_edep_balance_check.py): E_ini (the gun), E_surv
                   (partons left to hadronize), E_drop (droplets, holes negative), E_double
  drop_cum         (ev, tau) droplet energy deposited by tau (tau_drop + tau_delay)
  drop_Epos, drop_Eneg, drop_n, drop_xpar, drop_r   per event: droplet energy by sign, count,
                   energy-weighted distance along the parton and transverse to it at deposit
  dE, dPpar, dPperp  (ev, tau) the fluid's lab energy and momentum along / across the parton,
                   jet leg - background, whole grid [GeV]
  dE_win           (ev, tau) the energy at |eta_s - y_gun| < 1
  dPz              (ev, tau) the fluid's lab P_z, jet leg - background, whole grid [GeV]
  dE_wide, dPz_wide  (ev, tau) E and P_z at |eta_s - y_gun| < ETA_WIDE (2.5): the wake's momentum
                   rapidity is atanh(sum P_z / sum E)
  eta_cen          (ev, tau) the wake's energy centroid in eta_s (positive part, |eta_s - y_gun| < 2.5)
  dE_eta           (ev, PROF_TAUS, eta_s) the energy per eta_s slice
  map              (ev, MAP_TAUS, x', y') delta epsilon summed over |eta_s - y_gun| < 0.5 times
                   deta [GeV/fm^3 * 1], rotated so that the parton runs along +x'
  psi2, eps2       the background's participant plane and eccentricity, from the energy
                   density at |eta_s| < 0.5 of the first stored frame (tau = 0.5 fm/c)
hadrons  (hadron files; per event the mean over the samples of sample k of the jet leg minus
          sample k of the background, common seeds, and its error std / sqrt(K))
  w_dphi           (ev, 2, n_ptw, n_dphi) charged, |eta - y_gun| < 1, per PTW_EDGES bin,
                   dN/dphi bins of DPHI_EDGES (the parton at 0); value, error
  w_dphi_pt        (ev, 2, n_dphi) the same weighted with pT, all pT
  w_deta           (ev, 2, n_eta) charged dN per ETA_EDGES bin (eta - y_gun), all pT, all phi
  w_spec           (ev, 2, 3, n_pt) pi+-, K+-, p pbar per PT_EDGES bin at |y - y_gun| < 1
  b_spec           (ev, 2, 3, n_pt) the same of the background alone (bulk_bg: no jet, no
                   deposit), the event's background (the same for the 20 events of a job)
  w_sp, b_sp       (ev, 2, 3, 2) pi+-, K+-, p pbar at |y - y_gun| < 1: N and sum pT, wake and
                   background alone (exact <pT> = sum pT / N)
  b_tot            (ev, 2, TOT columns) the background alone, as w_tot
  w_tot            (ev, 2, TOT columns)
  f_tot            (ev, 2, TOT columns) the fragments (jet_frag: mean over the fragmentations)
  f_spec           (ev, 2, n_ptf) charged fragments within R < 0.4 of the parton, PTF_EDGES
dep      (pair file; fast) the droplets' energy that lands in cells MUSIC cannot invert (it reverts
          them, and the deposit there is lost): dep_absE, dep_bad_absE, dep_bad_E per event
cf       (particlize file) the wake's direct pi+, K+, p by a smooth Cooper-Frye integral
          (../../liquefier_frame_test/smooth_cf.py, on the GPU with torch: ~1 s per surface;
          use fewer processes, e.g. -j 8, each holds a CUDA context), jet minus background
  cf_spec          (ev, 3, n_pt_cf) dN/(dy pT dpT) at |y - y_gun| < 1
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LFT = os.path.normpath(os.path.join(HERE, "..", "..", "liquefier_frame_test"))
ANA = os.path.normpath(os.path.join(HERE, ".."))
PYJ = os.path.normpath(os.path.join(HERE, "..", "..", "..", "python"))      # the jetscape package
for p in (LFT, ANA) + ((PYJ,) if os.path.isdir(os.path.join(PYJ, "jetscape")) else ()):
    if p not in sys.path:
        sys.path.insert(0, p)

PROF_TAUS = (2.0, 4.0, 8.0)
ETA_WIDE = 2.5            # |eta_s - y_gun| window of the wake's E, Pz and energy centroid
MAP_TAUS = (2.0, 4.0, 8.0)
DPHI_EDGES = np.linspace(-np.pi / 2, 3 * np.pi / 2, 49)   # pi/24; figures merge pairs, one at 0
PTW_EDGES = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 20.0])
ETA_EDGES = np.arange(-5.125, 5.13, 0.25)        # a bin centred on the parton (eta - y_gun = 0)
PT_EDGES = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
PTF_EDGES = np.array([0.0, 1.0, 2.0, 4.0, 6.0, 10.0, 15.0, 20.0, 30.0, 45.0])
SPECIES = (("pi", 211), ("K", 321), ("p", 2212))
CONES = (0.2, 0.4, 0.6, 0.8, 1.0)
TOT = (("N_ch", "charged, |eta - y| < 1"), ("sumpt_ch", "sum pT charged, |eta - y| < 1"),
       ("sumpt_near", "sum pT charged, |eta - y| < 1, |dphi| < pi/2"),
       ("sumpt_away", "sum pT charged, |eta - y| < 1, |dphi| > pi/2"),
       ("ppar_ch", "sum pT cos(dphi) charged, |eta - y| < 1"),
       ("E_all", "sum E all hadrons, all eta"), ("ppar_all", "sum p . parton direction, all"),
       ) + tuple((f"cone{r:g}", f"sum pT charged within dR < {r:g} of the parton")
                 for r in CONES)
TOT_KEYS = tuple(k for k, _ in TOT)
SKIP_DIRS = {"summary", "xml"}


def default_out():
    return os.environ.get("OUT") or os.path.expanduser("~/liquefier_scan")


def find_jobs(out, only=None):
    """[(setting, ygroup, species, phi_deg, seed, stem)] of every job with a .json."""
    jobs = []
    for js in sorted(glob.glob(os.path.join(out, "*", "y*", "*", "gun_seed*.json"))):
        rel = os.path.relpath(js, out).split(os.sep)
        setting, yg, sd, name = rel
        if setting in SKIP_DIRS or (only and setting not in only):
            continue
        m = re.fullmatch(r"([qg])(?:_phi(\d+))?", sd)       # q_phi90 (PHI=fixed) or q (random)
        s = re.fullmatch(r"gun_seed(\d+)\.json", name)
        if not (m and s):
            continue
        phi = int(m.group(2)) if m.group(2) is not None else -1      # -1: random per event
        jobs.append((setting, yg, m.group(1), phi, int(s.group(1)), js[:-5]))
    return jobs


def job_name(j):
    if j[3] < 0:                                             # random phi per event
        return f"{j[0]}__{j[1]}__{j[2]}__{j[4]}"
    return f"{j[0]}__{j[1]}__{j[2]}_phi{j[3]}__{j[4]}"


# ── hydro ───────────────────────────────────────────────────────────────────────────────
def tmunu_per_eta(fr, tau, etas, cell, pressure):
    """(4, neta): lab E, Px, Py, Pz through the tau slice, per eta_s slice, of one frame
    (4, nx, ny, neta: e, vx, vy, vz with vz the lab longitudinal velocity); the ideal part,
    T^{tau mu} = cosh(eta) T^{0 mu} - sinh(eta) T^{z mu}."""
    e, vx, vy, vz = (fr[c].astype(np.float64) for c in range(4))
    g2 = 1.0 / (1.0 - np.clip(vx * vx + vy * vy + vz * vz, 0, 1 - 1e-12))
    p = pressure(e)
    w = (e + p) * g2
    ch, sh = np.cosh(etas), np.sinh(etas)
    E = ch * (w - p) - sh * w * vz
    k = w * (ch - sh * vz)
    Pz = ch * w * vz - sh * (w * vz * vz + p)
    out = np.stack([E.sum(axis=(0, 1)), (k * vx).sum(axis=(0, 1)), (k * vy).sum(axis=(0, 1)),
                    Pz.sum(axis=(0, 1))])
    return out * tau * cell


def rotate_map(m, phi, coords=None):
    """m[ix, iy] on a square grid symmetric about 0, rotated by -phi so that the direction phi
    becomes +x'.  A multiple of pi/2: exact (np.rot90); else bilinear interpolation of m at
    (x, y) = R(phi) (x', y') on the same grid (coords: the axis values; 0 outside)."""
    q = int(round(phi / (np.pi / 2))) % 4
    if np.isclose(np.mod(phi - q * np.pi / 2 + np.pi, 2 * np.pi) - np.pi, 0.0, atol=1e-9):
        return np.rot90(m, k=-q, axes=(0, 1)) if q else m
    from scipy.ndimage import map_coordinates
    n = m.shape[0]
    x = np.arange(n) - (n - 1) / 2.0 if coords is None else (coords - coords.mean()) / (coords[1] - coords[0])
    X, Y = np.meshgrid(x, x, indexing="ij")                     # (x', y') in cells from the centre
    c, s = np.cos(phi), np.sin(phi)
    xs, ys = c * X - s * Y, s * X + c * Y                     # where (x', y') comes from
    centre = (n - 1) / 2.0
    return map_coordinates(m, [xs + centre, ys + centre], order=1, mode="constant", cval=0.0)


def _check_rotation():
    m = np.zeros((5, 5))
    m[2, 4] = 1.0                       # x = 0, y = +2: direction pi/2
    r = rotate_map(m, np.pi / 2)
    assert r[4, 2] == 1.0, "rotate_map: pi/2 does not go to +x'"
    m = np.zeros((41, 41))
    m[20 + 10, 20 + 10] = 1.0                                   # x = y = 10 cells: direction pi/4
    r = rotate_map(m, np.pi / 4)
    i, j = np.unravel_index(np.argmax(r), r.shape)
    assert abs(i - 20 - 14) <= 1 and abs(j - 20) <= 1, "rotate_map: pi/4 does not go to +x'"


def participant_plane(e2d, x, y):
    X, Y = np.meshgrid(x, y, indexing="ij")
    w = np.clip(e2d, 0, None)
    xc, yc = (w * X).sum() / w.sum(), (w * Y).sum() / w.sum()
    X, Y = X - xc, Y - yc
    r2 = X * X + Y * Y
    c = -(w * (X * X - Y * Y)).sum() / (w * r2).sum()
    s = -(w * 2 * X * Y).sum() / (w * r2).sum()
    return 0.5 * np.arctan2(s, c), float(np.hypot(c, s))


def hydro_part(stem, pressure):
    import h5py
    import hdf5plugin  # noqa: F401
    from jet_edep_balance_check import balance
    out = {}
    with h5py.File(stem + ".h5", "r") as f:
        a = f.attrs
        etas = a["eta_min"] + a["deta"] * np.arange(a["neta"])
        xs = a["x_min"] + a["dx"] * np.arange(a["nx"])
        ys = a["y_min"] + a["dy"] * np.arange(a["ny"])
        dx, dy, de, t0, dt = (float(a[k]) for k in ("dx", "dy", "deta", "tau_min", "dtau"))
        cell = dx * dy * de
        nev, ntau = f["arr"].shape[0], f["arr"].shape[-1]
        taus = t0 + dt * np.arange(ntau)
        if "gun_phi" in f["diag"]:                               # random phi: per event
            phis = f["diag/gun_phi"][:].astype(float)
        else:
            phis = np.full(f["arr"].shape[0], float(a.get("pgun_phi", 0.0)))
        tau_delay = float(a.get("liquefier_tau_delay", np.nan))
        gy = f["diag/gun_y"][:]
        nfj, nfb = f["ntau_freezeout"][:], f["ntau_freezeout_bg"][:]
        rows = f["arr_bg_rows"][:] if "arr_bg_rows" in f else np.arange(nev)
        kp = [int(round((t - t0) / dt)) for t in PROF_TAUS]
        km = [int(round((t - t0) / dt)) for t in MAP_TAUS]
        bg = {}
        for i in range(nev):
            r = int(rows[i])
            if r in bg:
                continue
            B = f["arr_bg"][i]                                    # (4, nx, ny, neta, ntau)
            per = np.full((ntau, 4, len(etas)), np.nan)
            for k in range(int(nfb[i])):
                per[k] = tmunu_per_eta(B[..., k], taus[k], etas, cell, pressure)
            mid = np.abs(etas) < 0.5
            psi2, eps2 = participant_plane(B[0][..., mid, 0].sum(axis=-1), xs, ys)
            bg[r] = dict(per=per, psi2=psi2, eps2=eps2, e=B[0][..., km])   # (nx, ny, neta, nmap)
            del B
        dE = np.full((nev, ntau), np.nan)
        dPpar, dPperp, dE_win = (np.full((nev, ntau), np.nan) for _ in range(3))
        dPz, dEw, dPzw, eta_cen = (np.full((nev, ntau), np.nan) for _ in range(4))
        dE_eta = np.full((nev, len(PROF_TAUS), len(etas)), np.nan)
        maps = np.full((nev, len(MAP_TAUS), len(xs), len(ys)), np.nan, dtype=np.float32)
        for i in range(nev):
            b = bg[int(rows[i])]
            J = f["arr"][i]
            n = int(min(nfj[i], nfb[i]))
            nh = np.array([np.cos(phis[i]), np.sin(phis[i])])
            win = np.abs(etas - gy[i]) < 1.0
            wide = np.abs(etas - gy[i]) < ETA_WIDE
            mid = np.abs(etas - gy[i]) < 0.5
            for k in range(n):
                d = tmunu_per_eta(J[..., k], taus[k], etas, cell, pressure) - b["per"][k]
                dE[i, k] = d[0].sum()
                dE_win[i, k] = d[0][win].sum()
                P = d[1:3].sum(axis=1)
                dPz[i, k] = d[3].sum()
                dEw[i, k], dPzw[i, k] = d[0][wide].sum(), d[3][wide].sum()
                pos = np.clip(d[0], 0, None) * wide
                if pos.sum() > 0:
                    eta_cen[i, k] = (pos * etas).sum() / pos.sum()
                dPpar[i, k] = P @ nh
                dPperp[i, k] = P @ np.array([-nh[1], nh[0]])
                if k in kp:
                    dE_eta[i, kp.index(k)] = d[0]
            for j, k in enumerate(km):
                if k < n:
                    m = ((J[0][..., k] - b["e"][..., j])[..., mid]).sum(axis=-1) * de
                    maps[i, j] = rotate_map(m, phis[i], xs)
            del J
        # droplets and the bookkeeping
        off = f["source/offsets"][:]
        D = f["source/droplets"][:]
        cum = np.zeros((nev, ntau))
        Epos, Eneg, nd, xpar, rperp = (np.zeros(nev) for _ in range(5))
        for i in range(nev):
            d = D[off[i]:off[i + 1]]
            nd[i] = len(d)
            if not len(d):
                continue
            E = d[:, 4]
            Epos[i], Eneg[i] = E[E > 0].sum(), E[E < 0].sum()
            td = d[:, 0] + tau_delay
            cum[i] = (E[None, :] * (td[None, :] <= taus[:, None] + 1e-6)).sum(axis=1)
            nh = np.array([np.cos(phis[i]), np.sin(phis[i])])
            par = d[:, 1] * nh[0] + d[:, 2] * nh[1]
            perp = -d[:, 1] * nh[1] + d[:, 2] * nh[0]
            aw = np.abs(E)
            xpar[i] = (aw * par).sum() / aw.sum()
            rperp[i] = np.sqrt((aw * perp ** 2).sum() / aw.sum())
        bal = [balance(f, i) for i in range(nev)]
        psi2 = np.array([bg[int(r)]["psi2"] for r in rows])
        eps2 = np.array([bg[int(r)]["eps2"] for r in rows])
        out.update(
            tau=taus, etas=etas, x=xs, y=ys, tau_delay=tau_delay,
            frame=np.array(str(a.get("liquefier_frame", "lab"))),
            gun_pt=f["diag/gun_pt"][:], gun_y=gy, gun_point=f["diag/gun_point"][:],
            gun_phi=phis, tau0=f["diag/tau0_music"][:],
            ntau_fo=nfj, ntau_fo_bg=nfb, psi2=psi2, eps2=eps2,
            dE=dE, dE_win=dE_win, dPpar=dPpar, dPperp=dPperp, dE_eta=dE_eta, map=maps,
            dPz=dPz, dE_wide=dEw, dPz_wide=dPzw, eta_cen=eta_cen,
            drop_cum=cum, drop_Epos=Epos, drop_Eneg=Eneg, drop_n=nd, drop_xpar=xpar,
            drop_r=rperp, drops=D, drop_ev=np.repeat(np.arange(nev), np.diff(off)),
            hit_edge=f["diag/jet_hit_edge"][:],
            **{f"bal_{k}": np.array([b[k] for b in bal]) for k in
               ("E_ini", "E_surv", "E_drop", "E_double", "E_11", "E_13", "E_17")})
    return out


# ── hadrons ─────────────────────────────────────────────────────────────────────────────
def _dphi(phi, phi0):
    return np.mod(phi - phi0 + np.pi / 2, 2 * np.pi) - np.pi / 2


def features(h, y0, phi0, frag=False):
    """(K samples, nfeat) per-sample sums of one Hadrons object holding one unit."""
    K = len(h.sample_offsets) - 1
    s = h.sample - h.sample.min() if len(h.sample) else h.sample
    ch = h.charged
    eta_rel = h.eta - y0
    dphi = _dphi(h.phi, phi0)
    near = ch & (np.abs(eta_rel) < 1.0)

    def acc(mask, idx, nb, w=None):
        """(K, nb) sums of w over the rows in mask, binned by idx (-1: out)."""
        m = mask & (idx >= 0) & (idx < nb)
        ww = np.ones(m.sum()) if w is None else w[m]
        return np.bincount(s[m] * nb + idx[m], weights=ww, minlength=K * nb).reshape(K, nb)

    def bin_of(v, edges):
        i = np.searchsorted(edges, v, side="right") - 1
        return np.where((v >= edges[0]) & (v < edges[-1]), i, -1)

    blocks = {}
    dR = np.hypot(eta_rel, dphi)
    tot = [acc(near, np.zeros(len(s), int), 1)[:, 0],
           acc(near, np.zeros(len(s), int), 1, h.pt)[:, 0],
           acc(near & (np.abs(dphi) < np.pi / 2), np.zeros(len(s), int), 1, h.pt)[:, 0],
           acc(near & (np.abs(dphi) >= np.pi / 2), np.zeros(len(s), int), 1, h.pt)[:, 0],
           acc(near, np.zeros(len(s), int), 1, h.pt * np.cos(dphi))[:, 0],
           acc(np.ones(len(s), bool), np.zeros(len(s), int), 1, h.E)[:, 0],
           acc(np.ones(len(s), bool), np.zeros(len(s), int), 1,
               h.px * np.cos(phi0) + h.py * np.sin(phi0))[:, 0]]
    for r in CONES:
        tot.append(acc(ch & (dR < r), np.zeros(len(s), int), 1, h.pt)[:, 0])
    blocks["tot"] = np.stack(tot, axis=1)
    if frag:
        blocks["spec"] = acc(ch & (dR < 0.4), bin_of(h.pt, PTF_EDGES), len(PTF_EDGES) - 1)
        return blocks
    nd = len(DPHI_EDGES) - 1
    ib = bin_of(dphi, DPHI_EDGES)
    ip = bin_of(h.pt, PTW_EDGES)
    blocks["dphi"] = np.stack([acc(near & (ip == j), ib, nd) for j in range(len(PTW_EDGES) - 1)],
                              axis=1)
    blocks["dphi_pt"] = acc(near, ib, nd, h.pt)
    blocks["deta"] = acc(ch, bin_of(eta_rel, ETA_EDGES), len(ETA_EDGES) - 1)
    rap = np.abs(h.y - y0) < 1.0
    ipt = bin_of(h.pt, PT_EDGES)
    blocks["spec"] = np.stack([acc(rap & (np.abs(h.pid) == pid), ipt, len(PT_EDGES) - 1)
                               for _, pid in SPECIES], axis=1)
    zero = np.zeros(len(s), int)
    blocks["sp"] = np.stack([np.stack([acc(rap & (np.abs(h.pid) == pid), zero, 1)[:, 0],
                                       acc(rap & (np.abs(h.pid) == pid), zero, 1, h.pt)[:, 0]],
                                      axis=1) for _, pid in SPECIES], axis=1)   # (K, 3, N/sum pT)
    return blocks


def _mean_err(x):
    K = x.shape[0]
    return np.stack([x.mean(axis=0), x.std(axis=0, ddof=1) / np.sqrt(K)])


def hadron_part(stem, gun_y, gun_phi):
    import h5py
    import hdf5plugin  # noqa: F401
    from jetscape.hadrons_h5 import Hadrons
    paths = {t: f"{stem}_hadrons_{t}.h5" for t in ("bulk_jet", "bulk_bg", "jet_frag")}
    for t, p in paths.items():
        if not os.path.exists(p):
            raise FileNotFoundError(p)
    units = {}
    for t, p in paths.items():
        with h5py.File(p, "r") as f:
            if not f.attrs.get("complete", False):
                raise RuntimeError(f"{p}: not complete")
            units[t] = f["units/event"][:]
    with h5py.File(stem + "_particlize.h5", "r") as f:
        bg_unit = f["events/bg_unit"][:]
    nev = len(gun_y)
    bgs = {}                                         # the background's hadrons, read once
    res = {k: [] for k in ("w_dphi", "w_dphi_pt", "w_deta", "w_spec", "w_tot", "f_tot", "f_spec",
                           "b_spec", "w_sp", "b_sp", "b_tot")}
    for i in range(nev):
        y0 = float(gun_y[i])
        phi0 = float(gun_phi[i])
        ub = int(bg_unit[i])
        if ub not in bgs:
            bgs[ub] = Hadrons.from_h5(paths["bulk_bg"], units=np.array([ub]))
        fkey = (ub, y0, phi0)
        if fkey not in bgs:                          # its features for this event's y and phi
            bgs = {k: v for k, v in bgs.items() if not isinstance(k, tuple)}
            bgs[fkey] = features(bgs[ub], y0, phi0)
        uj = int(np.flatnonzero(units["bulk_jet"] == i)[0])
        h = Hadrons.from_h5(paths["bulk_jet"], units=np.array([uj]))
        J = features(h, y0, phi0)
        del h
        B = bgs[fkey]
        if J["tot"].shape[0] != B["tot"].shape[0]:
            raise RuntimeError(f"{stem} event {i}: {J['tot'].shape[0]} jet samples, "
                               f"{B['tot'].shape[0]} background samples")
        res["w_dphi"].append(_mean_err(J["dphi"] - B["dphi"]))
        res["w_dphi_pt"].append(_mean_err(J["dphi_pt"] - B["dphi_pt"]))
        res["w_deta"].append(_mean_err(J["deta"] - B["deta"]))
        res["w_spec"].append(_mean_err(J["spec"] - B["spec"]))
        res["b_spec"].append(_mean_err(B["spec"]))
        res["w_sp"].append(_mean_err(J["sp"] - B["sp"]))
        res["b_sp"].append(_mean_err(B["sp"]))
        res["b_tot"].append(_mean_err(B["tot"]))
        res["w_tot"].append(_mean_err(J["tot"] - B["tot"]))
        uf = int(np.flatnonzero(units["jet_frag"] == i)[0])
        h = Hadrons.from_h5(paths["jet_frag"], units=np.array([uf]))
        F = features(h, y0, phi0, frag=True)
        del h
        res["f_tot"].append(_mean_err(F["tot"]))
        res["f_spec"].append(_mean_err(F["spec"]))
    return {k: np.array(v) for k, v in res.items()}


# ── smooth Cooper-Frye ──────────────────────────────────────────────────────────────────
def cf_part(stem, gun_y):
    import h5py
    import hdf5plugin  # noqa: F401
    from smooth_cf import spectra
    with h5py.File(stem + "_particlize.h5", "r") as f:
        off, boff = f["surface/jet/offsets"][:], f["surface/bg/offsets"][:]
        unit = f["events/bg_unit"][:]
        bgs, out = {}, []
        for i in range(len(gun_y)):
            key = (int(unit[i]), float(gun_y[i]))
            if key not in bgs:
                bgs[key] = spectra(f["surface/bg/cells"][boff[key[0]]:boff[key[0] + 1]], key[1])
            out.append(spectra(f["surface/jet/cells"][off[i]:off[i + 1]], float(gun_y[i]))
                       - bgs[key])
    return {"cf_spec": np.array(out)}


# ── deposits: the share MUSIC cannot take ───────────────────────────────────────────────
def dep_part(stem):
    """Per event: the droplets' |E| and the part of it (|E| and signed E) that lands in cells MUSIC
    cannot invert after the deposit (|M| >= T^tautau with the background at that tau; MUSIC
    reverts such cells and the deposit there is lost), by the Python port of the kernel
    (../../liquefier_frame_test/frame_summary.deposits, liquefier_kernel.py) on MUSIC's grid with
    the file's own frame, tau_delay and d_diff.  Droplets deposited before the first stored
    frame have no background to test and count as not lost."""
    import h5py
    import hdf5plugin  # noqa: F401
    import frame_summary as fs
    P = fs.pressure_of()
    with h5py.File(stem + ".h5", "r") as f:
        fluid = f["source/fluid"][:]
        D = f["source/droplets"][:]
        off = f["source/offsets"][:]
        fr = str(f.attrs.get("liquefier_frame", "lab"))
    dep = fs.deposits(stem + ".h5", (fr,), fluid, P)[fr]
    bad = dep[:, list(fs.DEP_COLUMNS).index("bad_share")]
    bad = np.where(np.isfinite(bad), bad, 0.0)
    E = D[:, 4]
    nev = len(off) - 1
    ev = np.repeat(np.arange(nev), np.diff(off))
    return {"dep_absE": np.bincount(ev, np.abs(E), nev),
            "dep_bad_absE": np.bincount(ev, np.abs(E) * bad, nev),
            "dep_bad_E": np.bincount(ev, E * bad, nev)}


# ── one job, all jobs ───────────────────────────────────────────────────────────────────
def run_job(args):
    job, path, parts, force = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    t0 = time.time()
    old = {}
    if os.path.exists(path):
        old = dict(np.load(path, allow_pickle=False))
    have = set(str(x) for x in old.get("parts", []))
    todo = list(parts) if force else [p for p in parts if p not in have]   # the other parts stay
    if not todo:
        return job, path, "kept", 0.0
    stem = job[5]
    try:
        if "hydro" in todo:
            import frame_summary as fs
            old.update(hydro_part(stem, fs.pressure_of()))
            have.add("hydro")
        need = old if "gun_y" in old else None
        if need is None and any(p in todo for p in ("hadrons", "cf")):
            import h5py
            import hdf5plugin  # noqa: F401
            with h5py.File(stem + ".h5", "r") as f:
                need = {"gun_y": f["diag/gun_y"][:],
                        "gun_phi": (f["diag/gun_phi"][:] if "gun_phi" in f["diag"] else np.full(
                            len(f["diag/gun_y"]), float(f.attrs.get("pgun_phi", 0.0))))}
        if "hadrons" in todo:
            old.update(hadron_part(stem, need["gun_y"], need["gun_phi"]))
            have.add("hadrons")
        if "cf" in todo:
            old.update(cf_part(stem, need["gun_y"]))
            have.add("cf")
        if "dep" in todo:
            old.update(dep_part(stem))
            have.add("dep")
    except Exception as e:                                         # noqa: BLE001
        return job, path, f"FAILED: {type(e).__name__}: {e}", time.time() - t0
    old["parts"] = np.array(sorted(have))
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **old)
    os.replace(tmp, path)
    return job, path, "ok " + ",".join(todo), time.time() - t0


PER_JOB_CONST = ("tau", "etas", "x", "y", "parts")
TAU_KEYS = ("dE", "dE_win", "dPpar", "dPperp", "drop_cum", "dPz", "dE_wide", "dPz_wide", "eta_cen")


def merge(out, jobs, dest):
    rows, cols = [], {}
    first = None
    for j in jobs:
        p = os.path.join(out, "summary", "jobs", job_name(j) + ".npz")
        if not os.path.exists(p):
            continue
        d = dict(np.load(p, allow_pickle=False))
        if first is None:
            first = d
        n = len(d["gun_pt"]) if "gun_pt" in d else len(d["w_tot"])
        rows.append((j, n))
        for k, v in d.items():
            if k in PER_JOB_CONST or k in ("drops", "drop_ev"):
                continue
            if k in ("tau_delay", "frame"):
                v = np.repeat(np.asarray(v)[None], n)
            cols.setdefault(k, []).append(v)
        cols.setdefault("drops", []).append(d.get("drops", np.zeros((0, 8))))
        cols.setdefault("_drop_ev", []).append(d.get("drop_ev", np.zeros(0, int)))
    if not rows:
        raise SystemExit("nothing to merge")
    lens = {k: len(v) for k, v in cols.items()}
    if len(set(lens.values())) != 1:
        bad = {k: n for k, n in lens.items() if n != len(rows)}
        raise SystemExit(f"jobs with different parts, rerun them: {bad}")
    M = {}
    base = np.cumsum([0] + [n for _, n in rows])
    # jobs store different numbers of tau frames (the longest-lived event decides): pad the
    # (ev, tau) arrays to the longest, NaN after the fluid froze out, the droplet sum held
    taus = [np.load(os.path.join(out, "summary", "jobs", job_name(j) + ".npz"))["tau"]
            for j, _ in rows] if "dE" in cols else []
    if taus:
        tau = max(taus, key=len)
        for t in taus:
            if not np.allclose(t, tau[:len(t)]):
                raise SystemExit("jobs with different tau grids")
        first["tau"] = tau
        for k in TAU_KEYS:
            if k in cols:
                mode = dict(mode="edge") if k == "drop_cum" else dict(constant_values=np.nan)
                cols[k] = [np.pad(v, ((0, 0), (0, len(tau) - v.shape[1])), **mode)
                           for v in cols[k]]
    for k, v in cols.items():
        if k == "_drop_ev":
            M["drop_event"] = np.concatenate([e + base[i] for i, e in enumerate(v)])
        else:
            M[k] = np.concatenate(v)
    for name, idx in (("setting", 0), ("ygroup", 1), ("species", 2)):
        M[name] = np.concatenate([np.full(n, j[idx]) for j, n in rows])
    M["phi_deg"] = np.concatenate([np.full(n, j[3]) for j, n in rows])
    M["bg_seed"] = np.concatenate([np.full(n, j[4]) for j, n in rows])
    M["event"] = np.concatenate([np.arange(n) for _, n in rows])
    if "psi2" in M:
        phi_ev = M["gun_phi"] if "gun_phi" in M else np.deg2rad(M["phi_deg"])
        dphi = np.mod(phi_ev - M["psi2"], np.pi)
        M["angle_psi2"] = np.minimum(dphi, np.pi - dphi)          # 0 .. pi/2: the parton to Psi_2
        M["in_plane"] = M["angle_psi2"] < np.pi / 4
    for k in PER_JOB_CONST:
        if k in first:
            M[k] = first[k]
    M.update(prof_taus=np.array(PROF_TAUS), map_taus=np.array(MAP_TAUS), dphi_edges=DPHI_EDGES,
             ptw_edges=PTW_EDGES, eta_edges=ETA_EDGES, pt_edges=PT_EDGES, ptf_edges=PTF_EDGES,
             species_names=np.array([s for s, _ in SPECIES]), tot_keys=np.array(TOT_KEYS),
             tot_desc=np.array([d for _, d in TOT]), cones=np.array(CONES))
    try:
        from smooth_cf import PT_GRID
        M["pt_cf"] = PT_GRID
    except ImportError:
        pass
    tmp = dest + ".tmp.npz"
    np.savez_compressed(tmp, **M)
    os.replace(tmp, dest)
    return len(rows), int(base[-1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", default=default_out())
    ap.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    ap.add_argument("--parts", default="hydro,hadrons")
    ap.add_argument("--only", nargs="*", default=None, help="only these settings")
    ap.add_argument("--limit", type=int, default=None, help="only the first N jobs (tests)")
    ap.add_argument("--force", action="store_true",
                    help="redo the parts asked for (the job's other parts are kept)")
    ap.add_argument("--no-merge", action="store_true")
    a = ap.parse_args(argv)
    _check_rotation()
    parts = [p for p in a.parts.split(",") if p]
    jobs = find_jobs(a.out, a.only)[:a.limit]
    jdir = os.path.join(a.out, "summary", "jobs")
    os.makedirs(jdir, exist_ok=True)
    print(f"{len(jobs)} jobs, parts {parts}, {a.jobs} processes", flush=True)
    import multiprocessing as mp
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    t0 = time.time()
    fails = 0
    tasks = [(j, os.path.join(jdir, job_name(j) + ".npz"), parts, a.force) for j in jobs]
    with mp.get_context("spawn").Pool(a.jobs, maxtasksperchild=4) as pool:
        for n, (j, path, status, dt) in enumerate(pool.imap_unordered(run_job, tasks), 1):
            fails += status.startswith("FAILED")
            print(f"[{time.time() - t0:6.0f} s] {n}/{len(tasks)} {job_name(j)}: {status} "
                  f"({dt:.0f} s)", flush=True)
    if fails:
        print(f"{fails} job(s) FAILED: not merged", flush=True)
        return 1
    if not a.no_merge:
        dest = os.path.join(a.out, "summary", "scan_summary.npz")
        nj, ne = merge(a.out, find_jobs(a.out, a.only), dest)
        print(f"-> {dest}: {nj} jobs, {ne} events ({os.path.getsize(dest) / 1e6:.0f} MB, "
              f"{time.time() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
