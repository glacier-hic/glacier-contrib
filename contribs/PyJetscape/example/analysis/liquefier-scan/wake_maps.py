#!/usr/bin/env python3
"""
wake_maps.py -- two-dimensional (Delta eta, Delta phi) maps of the liquefier scan's wake and jet
fragments, per event, for one setting (default: the baseline).  Model results, not vetted.

    python wake_maps.py [OUT] [--setting baseline] [-j 16] [-o OUT/summary/wake_maps_baseline.npz]

Per event, charged hadrons relative to the event's parton (Delta eta = eta - y_gun, Delta phi =
phi - phi_gun), per p_T bin of scan_summary's PTW_EDGES:

  wake   bulk_jet - bulk_bg (sampled, after decays; the mean over the samples of each, which
         share their seeds), all eta, i.e. the medium's response with its holes
  frag   jet_frag (the mean over the fragmentations), the jet's own hadrons

as counts per event in bins of Delta eta (scan_summary's ETA_EDGES: 0.25, one bin centred on 0)
and Delta phi (pi/12, one bin centred on 0 and one on pi, from -pi/2 - pi/24).  The npz also
holds each event's y group, parton, p_T, job seed and event number: errors are a bootstrap over
whole jobs (the 20 events of a job share their background's samples), as in scan_figures.py.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scan_summary import ETA_EDGES, PTW_EDGES, default_out, find_jobs  # noqa: E402

DPHI0 = -np.pi / 2 - np.pi / 24
DPHI_EDGES = DPHI0 + np.pi / 12 * np.arange(25)              # 24 bins of pi/12, one at 0


def wrap_dphi(dphi):
    return np.mod(dphi - DPHI0, 2 * np.pi) + DPHI0


def maps_of(h, y0, phi0):
    """(npt, neta, nphi) charged counts per sample (summed over samples / number of samples)."""
    K = len(h.sample_offsets) - 1
    ch = np.asarray(h.charged)
    deta = np.asarray(h.eta)[ch] - y0
    dphi = wrap_dphi(np.asarray(h.phi)[ch] - phi0)
    pt = np.asarray(h.pt)[ch]
    out, _ = np.histogramdd(np.column_stack([pt, deta, dphi]),
                            bins=(PTW_EDGES, ETA_EDGES, DPHI_EDGES))
    return out / max(K, 1)


def job_maps(stem):
    import h5py
    import hdf5plugin  # noqa: F401
    from jetscape.hadrons_h5 import Hadrons
    paths = {t: f"{stem}_hadrons_{t}.h5" for t in ("bulk_jet", "bulk_bg", "jet_frag")}
    units = {}
    for t, p in paths.items():
        with h5py.File(p, "r") as f:
            units[t] = f["units/event"][:]
    with h5py.File(stem + "_particlize.h5", "r") as f:
        ev = f["events"]
        gy, gphi, gpt, bgu = (ev[k][:] for k in ("gun_y", "gun_phi", "gun_pt", "bg_unit"))
    wake, frag = [], []
    bg_cache = {}
    for i in range(len(gy)):
        y0, phi0 = float(gy[i]), float(gphi[i])
        ub = int(bgu[i])
        key = (ub, y0, phi0)
        if key not in bg_cache:
            hb = Hadrons.from_h5(paths["bulk_bg"], units=np.array([ub]))
            bg_cache = {key: maps_of(hb, y0, phi0)}
        uj = int(np.flatnonzero(units["bulk_jet"] == i)[0])
        J = maps_of(Hadrons.from_h5(paths["bulk_jet"], units=np.array([uj])), y0, phi0)
        uf = int(np.flatnonzero(units["jet_frag"] == i)[0])
        Fr = maps_of(Hadrons.from_h5(paths["jet_frag"], units=np.array([uf])), y0, phi0)
        wake.append(J - bg_cache[key])
        frag.append(Fr)
    return (np.array(wake, np.float32), np.array(frag, np.float32), gpt.astype(float),
            np.arange(len(gy)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", default=default_out())
    ap.add_argument("--setting", default="baseline")
    ap.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    ap.add_argument("-o", "--output", default=None)
    a = ap.parse_args(argv)
    jobs = find_jobs(a.out, only=[a.setting])
    if not jobs:
        raise SystemExit(f"no jobs of setting {a.setting} in {a.out}")
    out = a.output or os.path.join(a.out, "summary", f"wake_maps_{a.setting}.npz")
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs) as ex:
        res = list(ex.map(job_maps, [j[5] for j in jobs]))
    rows = {k: [] for k in ("wake", "frag", "gun_pt", "event", "ygroup", "species", "seed")}
    for j, (w, f, pt, ev) in zip(jobs, res):
        n = len(pt)
        rows["wake"].append(w); rows["frag"].append(f); rows["gun_pt"].append(pt)
        rows["event"].append(ev)
        rows["ygroup"].append(np.full(n, j[1])); rows["species"].append(np.full(n, j[2]))
        rows["seed"].append(np.full(n, j[4]))
    M = {k: np.concatenate(v) for k, v in rows.items()}
    np.savez_compressed(out, **M, setting=a.setting, ptw_edges=PTW_EDGES, eta_edges=ETA_EDGES,
                        dphi_edges=DPHI_EDGES)
    print(f"{len(jobs)} jobs, {len(M['gun_pt'])} events -> {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
