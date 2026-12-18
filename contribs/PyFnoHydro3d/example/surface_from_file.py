#!/usr/bin/env python
"""
contribs/PyFnoHydro3d/example/surface_from_file.py -- freeze-out surfaces of hydro-evolution
files (MUSIC's or glacier-ml-fno's predictions) with X-SCAPE's SurfaceFinder, and their checks.

    python surface_from_file.py AuAu_0_10_v1_test_0001.h5 AuAu_0_10_v1_test_0001_MV_s2_best.h5 \\
        --events 0 --T-sw 0.15 --out-dir surfaces/

For each file and event: <out-dir>/<file stem>_ev<i>_surface.npz with ``surface`` (N, 32)
float32 (SURFACE_CELL_COLUMNS, what iSS reads), ``columns``, and ``summary`` (JSON: cells,
ranges, energy through the surface against the energy at tau_0, open edges, clipped speeds);
the summaries are printed side by side.  An existing output is refused.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))   # when not installed

from pyfnohydro3d import EvolutionFile, HotQcdEos, PyFnoHydro3d, W_MAX, surface_summary  # noqa: E402

ROWS = ("cells", "T_min", "T_max", "tau_max", "eta_abs_max", "energy_through_surface",
        "energy_eta_0_1", "energy_eta_1_3", "energy_eta_3_4", "energy_eta_4_inf", "energy_inward", "energy_tau0_hot", "energy_ratio", "hot_eta_edges", "hot_xy_edges",
        "hot_last_frame", "clipped_cells", "clipped_cells_matter", "uu_dev_max", "seconds")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--events", default="0", help="'0', '0,2' or '0:5'")
    ap.add_argument("--T-sw", type=float, default=0.15, help="switching temperature [GeV]")
    ap.add_argument("--lattice", default="grid", choices=["grid", "default"])
    ap.add_argument("--no-isothermal", action="store_true", dest="no_isothermal",
                    help="keep the SurfaceFinder's interpolated e, P, T per cell instead of the isotherm's (the files before 2026-12-17; iSS then samples some cells hotter and takes 4x longer)")
    ap.add_argument("--w-max", type=float, default=W_MAX,
                    help="speed limit (default %(default)s, in the local Bjorken frame)")
    ap.add_argument("--speed-frame", default="bjorken", choices=["bjorken", "lab"])
    ap.add_argument("--eos-table", default=None)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    ev_ids = (list(range(*map(int, a.events.split(":")))) if ":" in a.events
              else [int(x) for x in a.events.split(",")])
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    hydro = PyFnoHydro3d()
    table = {}
    for path in a.files:
        evo = EvolutionFile(path)
        eos = HotQcdEos.from_attrs(evo.attrs, eos_table=a.eos_table)
        print(f"{evo}\n  {eos}")
        for i in ev_ids:
            dest = out / f"{Path(path).stem}_ev{i}_surface.npz"
            if dest.exists():
                sys.exit(f"refusing to overwrite {dest}")
            t0 = time.time()
            ev = evo.event(i)
            load = hydro.load(ev, evo.grid, eos, w_max=a.w_max, frame=a.speed_frame)
            surf = hydro.surface(a.T_sw, lattice=a.lattice, isothermal=not a.no_isothermal)
            summ = surface_summary(surf, ev, evo.grid, eos, a.T_sw)
            summ.update(clipped_cells=load["clipped_cells"],
                        clipped_cells_matter=load["clipped_cells_matter"],
                        seconds=round(time.time() - t0, 1), file=str(path), event=i,
                        T_sw=a.T_sw, lattice=a.lattice, w_max=a.w_max, speed_frame=a.speed_frame, eos=eos.path,
                        hydro=evo.label)
            from pyglacier.pyjetscape_core import SURFACE_CELL_COLUMNS
            np.savez(dest, surface=surf, columns=np.array(SURFACE_CELL_COLUMNS),
                     summary=json.dumps(summ))
            table[f"{Path(path).stem[-24:]} ev{i}"] = summ
            print(f"  event {i}: {summ['cells']} cells, {summ['seconds']} s -> {dest}")

    names = list(table)
    print("\n" + f"{'':24s}" + "".join(f"{n:>34s}" for n in names))
    for r in ROWS:
        vals = [table[n].get(r) for n in names]
        print(f"{r:24s}" + "".join(f"{v:>34.6g}" if isinstance(v, float) else f"{v!s:>34s}"
                                   for v in vals))


if __name__ == "__main__":
    main()
