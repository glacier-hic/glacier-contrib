#!/usr/bin/env python3
"""
smooth_cf.py -- the wake's hadron spectra without sampling noise: a smooth Cooper-Frye integral
over each event's jet-leg freeze-out surface minus its background's, from the particlize files
of make_gun_data.sh (or make_data.sh).

    python smooth_cf.py DATA [-o DATA/smooth_cf.npz] [--workers N]

Per frame directory of DATA, per event, per species (direct pi+, K+, p): dN/(dy pT dpT) on
PT_GRID within |y - y_c| < Y_HALF, y_c the event's gun rapidity (0 for events without a gun),
jet surface minus background surface.  Written: f/spec (events, species, pT) and the grids.

The integrand is iSS's (emissionfunction.cpp, the surface fields as iSS receives them from
X-SCAPE: particlize_h5.SURFACE_COLUMNS):

    dN/dy d^2pT = g / (2 pi)^3 sum_cells tau f0(p.u / T) (pt da0 + px da1 + py da2 + pz da3 / tau)

with pt = mT cosh(y - eta), pz = mT sinh(y - eta), p.u = pt u0 - px u1 - py u2 - pz u3.
Simplifications, the same in every frame (so they cancel in frame comparisons): Boltzmann f0
(the phi integral then analytic: I0 and I1), the ideal part only (no shear or bulk delta f),
direct (thermal) hadrons only (no resonance decays), mu = 0.  Units: dN/(dy pT dpT) per event
[GeV^-2], the surface's da [fm^3] converted with hbar c.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
# the integral itself is jetscape.cooper_frye (GLACIER step 4(c)); its names stay here
from jetscape import cooper_frye as _cf  # noqa: E402
from jetscape.cooper_frye import (COLS, ETA_CUT, HBARC, NY, PT_GRID, SPECIES,  # noqa: E402,F401
                                  Y_HALF, _cuda)


def spectra(cells, yc, chunk=None, backend="auto"):
    """jetscape.cooper_frye.spectra with this module's Y_HALF, ETA_CUT, NY and PT_GRID, read at the
    call: the studies that load this script set them (liquefier_in_2d/smooth_phi.py)."""
    return _cf.spectra(cells, yc, chunk, backend, y_half=Y_HALF, eta_cut=ETA_CUT, ny=NY,
                       pt_grid=PT_GRID)


def _job(args):
    path, group, lo, hi, yc = args
    import h5py
    import hdf5plugin  # noqa: F401
    with h5py.File(path, "r") as f:
        cells = f[f"surface/{group}/cells"][lo:hi]
    return args, spectra(cells, yc)


def main(argv=None):
    import multiprocessing as mp
    import h5py
    import hdf5plugin  # noqa: F401
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("data")
    p.add_argument("-o", "--out", default=None)
    p.add_argument("--frames", nargs="+", default=["lab", "bjorken", "fluid"])
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--events", type=int, default=None, help="only the first N events (tests)")
    a = p.parse_args(argv)
    out_path = a.out or os.path.join(a.data, "smooth_cf.npz")
    jobs, meta = [], {}
    for fr in a.frames:
        d = os.path.join(a.data, fr)
        path = os.path.join(d, next(n for n in os.listdir(d) if n.endswith("_particlize.h5")))
        with h5py.File(path, "r") as f:
            off = f["surface/jet/offsets"][:]
            boff = f["surface/bg/offsets"][:]
            nev = len(off) - 1 if a.events is None else min(a.events, len(off) - 1)
            ev = f["events"]
            yc = ev["gun_y"][:nev] if "gun_y" in ev else np.zeros(nev)
            unit = ev["bg_unit"][:nev] if "bg_unit" in ev else np.zeros(nev, int)
        meta[fr] = (nev, yc, unit)
        for i in range(nev):
            jobs.append((path, "jet", int(off[i]), int(off[i + 1]), float(yc[i]), fr, "jet", i))
        for u in np.unique(unit):
            for y in np.unique(yc[unit == u]):
                jobs.append((path, "bg", int(boff[u]), int(boff[u + 1]), float(y), fr, "bg",
                             (int(u), float(y))))
    t0 = time.time()
    res = {}
    with mp.get_context("spawn").Pool(a.workers) as pool:
        keyed = {x[:5]: x[5:] for x in jobs}            # the surface -> (frame, leg, key)
        it = pool.imap_unordered(_job, list(keyed))
        for n, (args, spec) in enumerate(it, 1):
            res[keyed[args]] = spec
            if n % 10 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} surfaces, {time.time() - t0:.0f} s", flush=True)
    S = {}
    for fr in a.frames:
        nev, yc, unit = meta[fr]
        jet = np.array([res[(fr, "jet", i)] for i in range(nev)])
        bg = np.array([res[(fr, "bg", (int(unit[i]), float(yc[i])))] for i in range(nev)])
        S[f"{fr}/spec"] = jet - bg
        S[f"{fr}/bg"] = bg
    np.savez_compressed(out_path, **S, pt=PT_GRID, species=np.array([s[0] for s in SPECIES]),
                        y_half=Y_HALF, y_center=meta[a.frames[0]][1])
    print(f"-> {out_path} ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
