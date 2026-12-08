#!/usr/bin/env python3
"""
wake_2d_smooth.py -- the rebuilt eta-resolved wake of run_prod_wake_2d.py --write-surfaces
without sampling noise: a smooth Cooper-Frye integral (liquefier_frame_test/smooth_cf.py) of
each leg's boost-invariant surface as a function of y - eta_s, folded with the leg's weights
(jetscape.wake2d.fold_2d), summed over the legs and the background.

    python wake_2d_smooth.py OUT/wake_2d_seed0001_surfaces.h5 [-o wake.npz] [--sigma-r 0.4]
        [--y-range -2,4] [--events N]

Per event, per species (direct pi+, K+, p): dN/(dy pT dpT) on a y grid (step --dy) and
smooth_cf.PT_GRID.  Written: wake (events, y, species, pT), its parts per leg (parts: events,
legs, y, species, pT), the boost-invariant (eta-integrated) wake of leg A (A - bg per unit y:
the rebuilt wake's integral over y must equal it), the events' eta_c and eta_var.  With
smooth_cf's simplifications (Boltzmann, ideal part, direct hadrons), as its 3D frame
comparisons, so 2D-rebuilt and 3D wakes compare like with like.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "python"))
# the smooth Cooper-Frye integral (until GLACIER step 4(c) loaded from the frame study's
# liquefier_frame_test/smooth_cf.py by its path)
from jetscape import cooper_frye as scf  # noqa: E402


def emission(cells, delta, backend):
    """A boost-invariant surface's dN/(dy pT dpT) per unit eta_s at y - eta_s = delta ->
    (len(delta), species, pT)."""
    # point values in y (y_half 1e-4), every cell (eta_cut 1e9)
    return np.array([scf.spectra(cells, float(d), backend=backend, y_half=1e-4, eta_cut=1e9)
                     for d in delta])


def main(argv=None):
    import h5py

    from jetscape import wake2d

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("surfaces")
    p.add_argument("-o", "--out", default=None)
    p.add_argument("--sigma-r", type=float, default=wake2d.SIGMA_R_DEFAULT, dest="sigma_r")
    p.add_argument("--y-range", default="-3,5", dest="y_range", help="y grid ends (default -3,5)")
    p.add_argument("--dy", type=float, default=0.1)
    p.add_argument("--delta-max", type=float, default=5.0, dest="delta_max",
                   help="the emission is computed at |y - eta_s| <= this (default 5)")
    p.add_argument("--n-delta", type=int, default=201, dest="n_delta")
    p.add_argument("--events", type=int, default=None)
    p.add_argument("--backend", default="auto", choices=("auto", "torch", "numpy"))
    p.add_argument("--m2", choices=("calibrated", "solver"), default=None,
                   help="the route for a file made with --m2 both (default calibrated)")
    a = p.parse_args(argv)
    y0, y1 = (float(v) for v in a.y_range.split(","))
    y = np.arange(y0, y1 + 0.5 * a.dy, a.dy)
    delta = np.linspace(-a.delta_max, a.delta_max, a.n_delta)
    out = a.out or os.path.splitext(a.surfaces)[0] + "_smooth.npz"
    with h5py.File(a.surfaces, "r") as f:
        tags = list(f["surface"].keys())
        n_max = 3 if "bulk_jet_m3p" in tags else 2
        made = f.attrs.get("wake_2d_m2", "calibrated")
        made = made.decode() if isinstance(made, bytes) else str(made)
        m2 = a.m2 or ("calibrated" if made == "both" else made)
        drop = "bulk_jet_m2" if (m2 == "solver" and "bulk_jet_m2s" in tags) else "bulk_jet_m2s"
        legs = [t for t in wake2d.LEG_TAGS if t in tags and t != drop]
        ev = {k: f["events"][k][:] for k in f["events"]}
        n_ev = len(ev["event"]) if a.events is None else min(a.events, len(ev["event"]))

        def cells(tag, unit):
            off = f[f"surface/{tag}/offsets"]
            return f[f"surface/{tag}/cells"][int(off[unit]):int(off[unit + 1])]

        order = ["bulk_bg"] + legs
        ns, npt = len(scf.SPECIES), len(scf.PT_GRID)
        parts = np.zeros((n_ev, len(order), len(y), ns, npt))
        bi = np.zeros((n_ev, ns, npt))
        bg_cache = {}
        for i in range(n_ev):
            eta_c, eta_var = float(ev["eta_c"][i]), float(ev["eta_var"][i])
            em = {}
            for tag in order:
                unit = int(ev["bg_unit"][i]) if tag == "bulk_bg" else i
                if tag == "bulk_bg" and unit in bg_cache:
                    em[tag] = bg_cache[unit]
                    continue
                em[tag] = emission(cells(tag, unit), delta, a.backend)
                if tag == "bulk_bg":
                    bg_cache = {unit: em[tag]}
            for il, tag in enumerate(order):
                parts[i, il] = wake2d.fold_2d(em[tag], delta, tag, y, eta_c, eta_var,
                                              a.sigma_r, n_max, m2=m2)
            bi[i] = np.trapezoid(em["bulk_jet"] - em["bulk_bg"], delta, axis=0)
            wake = parts[i].sum(axis=0)
            dpt = scf.PT_GRID[1] - scf.PT_GRID[0]
            dndy = (wake[:, 0] * scf.PT_GRID).sum(-1) * dpt
            tot = np.trapezoid(dndy, y)
            ref = (bi[i, 0] * scf.PT_GRID).sum() * dpt
            print(f"wake_2d_smooth: event {i + 1}/{n_ev}, eta_c {eta_c:+.3f}, eta_var "
                  f"{eta_var:.3f}: pi+ wake: mean y {np.trapezoid(y * dndy, y) / tot:+.3f}, "
                  f"int dy {tot:+.4f} (A - bg per unit y {ref:+.4f})", flush=True)
    np.savez_compressed(out, wake=parts.sum(axis=1), parts=parts, legs=np.array(order), y=y,
                        pt=scf.PT_GRID, species=np.array([s[0] for s in scf.SPECIES]),
                        boost_invariant_wake=bi, eta_c=ev["eta_c"][:n_ev],
                        eta_var=ev["eta_var"][:n_ev], sigma_r=a.sigma_r)
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
