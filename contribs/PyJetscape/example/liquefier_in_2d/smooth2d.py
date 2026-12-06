#!/usr/bin/env python3
"""
smooth2d.py -- the 2D rebuild of the wake without sampling noise, resolved in rapidity, pT and
the azimuth relative to the parton, for both routes of the second moment.

    python smooth2d.py OUT/case/wake_2d_seed0001 [--sigma-r 0.2] [--y-range=-3,5 --dy 0.2]

Input: the job's <stem>_surfaces.h5 (run_prod_wake_2d.py --write-surfaces).  Per event and leg
the boost-invariant emission dN/(dy pT dpT dphi) per unit eta_s is computed once against
y - eta_s (smooth_phi.spectra_phi at the azimuths phi_gun + dphi), then folded with the legs'
weights (jetscape.wake2d.fold_2d) of each route: calibrated (M2 = (C - bg) + sigma_r^2 M0) and,
for a job made with --m2 both, the solver's (M2 = C_s - bg).

Output <stem>_smooth2d.npz: wake_calibrated [, wake_solver] (events, y, species, pT, dphi),
y, pt, dphi, species, eta_c, eta_var, gun_y, gun_phi, sigma_r.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "..", "python"))

from smooth_phi import PT_GRID, SPECIES, GPUSurface, scf, spectra_phi  # noqa: E402


def _gpu():
    return scf._cuda()

#: dphi to the parton: 24 bins of pi/12, one centred on the parton (as the liquefier scan)
DPHI = np.arange(-11, 13) * np.pi / 12


def main(argv=None):
    import h5py

    from jetscape import wake2d

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stem")
    p.add_argument("--sigma-r", type=float, default=wake2d.SIGMA_R_DEFAULT, dest="sigma_r")
    p.add_argument("--y-range", default="-3,5", dest="y_range")
    p.add_argument("--dy", type=float, default=0.25)
    p.add_argument("--delta-max", type=float, default=4.0, dest="delta_max")
    p.add_argument("--y-half", type=float, default=3.2, dest="y_half",
                   help="only |y - y_gun| <= this (default 3.2, as ref3d.py); 0 outside")
    p.add_argument("--n-delta", type=int, default=81, dest="n_delta")
    p.add_argument("--events", type=int, default=None)
    p.add_argument("--backend", default="auto", choices=("auto", "torch", "numpy"))
    p.add_argument("-o", "--out", default=None)
    a = p.parse_args(argv)
    y0, y1 = (float(v) for v in a.y_range.split(","))
    y = np.arange(y0, y1 + 0.5 * a.dy, a.dy)
    delta = np.linspace(-a.delta_max, a.delta_max, a.n_delta)
    out = a.out or a.stem + "_smooth2d.npz"
    with h5py.File(a.stem + "_surfaces.h5", "r") as f:
        tags = list(f["surface"].keys())
        made = f.attrs.get("wake_2d_m2", "calibrated")
        made = made.decode() if isinstance(made, bytes) else str(made)
        ev = {k: f["events"][k][:] for k in f["events"]}
        n_ev = len(ev["event"]) if a.events is None else min(a.events, len(ev["event"]))
        n_max = 3 if "bulk_jet_m3p" in tags else 2
        routes = {"calibrated": [t for t in wake2d.LEG_TAGS if t in tags and t != "bulk_jet_m2s"]}
        if made in ("solver", "both"):
            drop = "bulk_jet_m2" if made == "both" else "bulk_jet_m2s"
            routes["solver"] = [t for t in wake2d.LEG_TAGS if t in tags and t != drop]
        if made == "solver":
            routes.pop("calibrated")

        def cells(tag, unit):
            off = f[f"surface/{tag}/offsets"]
            return f[f"surface/{tag}/cells"][int(off[unit]):int(off[unit + 1])]

        res = {r: np.zeros((n_ev, len(y), len(SPECIES), len(PT_GRID), len(DPHI))) for r in routes}
        bg_cache = {}
        import results
        axes = results.event_axes(a.stem)              # gun direction or leading jet
        for i in range(n_ev):
            phi0 = float(axes["phi"][i]) if np.isfinite(axes["phi"][i]) else 0.0
            eta_c, eta_var = float(ev["eta_c"][i]), float(ev["eta_var"][i])
            needed = sorted({t for v in routes.values() for t in v} | {"bulk_bg"})
            em = {}
            for tag in needed:
                unit = int(ev["bg_unit"][i]) if tag == "bulk_bg" else i
                key = (unit, round(phi0, 12))
                if tag == "bulk_bg" and key in bg_cache:
                    em[tag] = bg_cache[key]
                    continue
                c = cells(tag, unit)
                if a.backend != "numpy" and _gpu():
                    g = GPUSurface(c, phi0 + DPHI)
                    em[tag] = np.array([g.spectra(float(d)) for d in delta])
                    del g
                else:
                    em[tag] = np.array([spectra_phi(c, float(d), phi0 + DPHI, backend=a.backend)
                                        for d in delta])
                if tag == "bulk_bg":
                    bg_cache = {key: em[tag]}
            y_gun = float(axes["y"][i]) if np.isfinite(axes["y"][i]) else 0.0
            inside = np.abs(y - y_gun) <= a.y_half + 1e-9
            for r, legs in routes.items():
                for tag in ["bulk_bg"] + legs:
                    res[r][i, inside] += wake2d.fold_2d(em[tag], delta, tag, y[inside], eta_c,
                                                        eta_var, a.sigma_r, n_max, m2=r)
            print(f"smooth2d: event {i + 1}/{n_ev}, eta_c {eta_c:+.3f}, eta_var {eta_var:.3f}",
                  flush=True)
    np.savez_compressed(out, **{f"wake_{r}": v for r, v in res.items()}, y=y, pt=PT_GRID,
                        dphi=DPHI, species=np.array([s[0] for s in SPECIES]),
                        eta_c=ev["eta_c"][:n_ev], eta_var=ev["eta_var"][:n_ev],
                        gun_y=axes["y"][:n_ev], gun_phi=axes["phi"][:n_ev],
                        sigma_r=a.sigma_r)
    print(f"smooth2d: -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
