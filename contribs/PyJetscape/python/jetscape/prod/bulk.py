"""jetscape.prod.bulk -- the medium of the production drivers: the hydro grid (YAML, MUSIC's
box, the checks), the collision system and MUSIC's freeze-out temperature from the job XML, and the
one-stage drivers' medium description and 2+1D rapidity margin.  Until GLACIER step 4(c) in
example/prod_AuAu_0_10/run_prod.py and prod_AuAu_0_10_jet/run_prod_jet_single.py."""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET

from ..bulk_sources import Grid
from . import xmledit

#: slack for comparing grid edges; the MUSIC grid is float32
_TOL = 1e-4


def load_grid_yaml(path: str):
    """Read the grid YAML -> (Grid with ntau = max_ntau, max_ntau, file text)."""
    import yaml

    text = open(path).read()
    cfg = yaml.safe_load(text) or {}

    def section(d, name, keys):
        if not isinstance(d.get(name), dict):
            sys.exit(f"run_prod.py: {path}: missing section '{name}'")
        s = d[name]
        extra, missing = set(s) - set(keys), [k for k in keys if k not in s]
        if extra or missing:
            sys.exit(f"run_prod.py: {path}: '{name}' needs exactly {list(keys)}"
                     + (f"; unknown {sorted(extra)}" if extra else "")
                     + (f"; missing {missing}" if missing else ""))
        return s

    unknown = set(cfg) - {"grid", "tau"}
    if unknown:
        sys.exit(f"run_prod.py: {path}: unknown top-level keys {sorted(unknown)}")
    g = section(cfg, "grid", ("x", "y", "eta"))
    axes = {ax: section(g, ax, ("min", "max", "n")) for ax in ("x", "y", "eta")}
    t = section(cfg, "tau", ("min", "dtau", "max_ntau"))
    for ax, s in axes.items():
        if not isinstance(s["n"], int):
            sys.exit(f"run_prod.py: {path}: grid.{ax}.n must be an integer, got {s['n']!r}")
    if not isinstance(t["max_ntau"], int) or t["max_ntau"] < 0:
        sys.exit(f"run_prod.py: {path}: tau.max_ntau must be an integer >= 0")
    if t["min"] <= 0:
        sys.exit(f"run_prod.py: {path}: tau.min must be > 0")

    try:
        grid = Grid.from_bounds(**{ax: (s["min"], s["max"], s["n"]) for ax, s in axes.items()},
                                tau_min=t["min"], dtau=t["dtau"], ntau=t["max_ntau"])
    except ValueError as exc:
        sys.exit(f"run_prod.py: {path}: {exc}")
    return grid, int(t["max_ntau"]), text


def music_box(user_root, main_xml: str) -> dict:
    """MUSIC's cell-centre range per axis, from the <IS> grid it inherits (Initial_profile
    131 uses the initial-state lattice): n = 2*max/step cells from -max, so the upper edge
    is max - step (x: -15 .. 14.7 for max 15, step 0.3)."""
    main_root = ET.parse(main_xml).getroot()

    def val(tag):
        for root in (user_root, main_root):
            node = root.find(f"IS/{tag}")
            if node is not None and node.text and node.text.strip():
                return float(node.text)
        sys.exit(f"run_prod.py: <IS><{tag}> not found in the user or main XML")

    box = {}
    for ax, tag in (("x", "x"), ("y", "y"), ("eta", "z")):
        hi, step = val(f"grid_max_{tag}"), val(f"grid_step_{tag}")
        n = int(round(2 * hi / step))
        box[ax] = (-hi, -hi + (n - 1) * step, n, step)
    return box


def collision_system(user_root, main_xml: str) -> str:
    """'Au+Au 200 GeV, b in [0.0, 4.7] fm' from the job XML's <IS><MCGlauber> (the main
    XML's defaults for tags it lacks): the `system` attribute of the output files, so a copy
    of the template for another system is labelled by what it runs."""
    main_root = ET.parse(main_xml).getroot()

    def val(tag):
        for root in (user_root, main_root):
            node = root.find(f"IS/MCGlauber/{tag}")
            if node is not None and node.text and node.text.strip():
                return node.text.strip()
        return "?"

    try:
        sqrts = f"{float(val('sqrts')):g}"
    except ValueError:
        sqrts = val("sqrts")
    return (f"{val('projectile')}+{val('target')} {sqrts} GeV, "
            f"b in [{val('b_min')}, {val('b_max')}] fm")


def music_freezeout_temperature(user_root, main_xml: str) -> float:
    """<freezeout_temperature> of the first <Hydro><MUSIC> block [GeV] (the main XML's
    default if it has none)."""
    for root in (user_root, ET.parse(main_xml).getroot()):
        node = root.find("Hydro/MUSIC/freezeout_temperature")
        if node is not None and node.text and node.text.strip():
            return float(node.text)
    return 0.15


def check_inside(grid: Grid, box: dict) -> None:
    bad = []
    for ax in ("x", "y", "eta"):
        axis = grid.axis(ax)
        lo, hi = box[ax][0], box[ax][1]
        if axis[0] < lo - _TOL or axis[-1] > hi + _TOL:
            bad.append(f"{ax}: requested {axis[0]:g} .. {axis[-1]:g}, "
                       f"MUSIC covers {lo:g} .. {hi:g}")
    if bad:
        sys.exit("run_prod.py: the output grid leaves MUSIC's box (those cells would be "
                 "written as zeros):\n  " + "\n  ".join(bad))


def describe(grid: Grid, max_ntau: int) -> str:
    rows = []
    for ax, n, d in (("x", grid.nx, grid.dx), ("y", grid.ny, grid.dy),
                     ("eta", grid.neta, grid.deta)):
        a = grid.axis(ax)
        rows.append(f"{ax:>3} {a[0]:g} .. {a[-1]:g}, n = {n}, step = {d:g}")
    t_end = grid.tau_min + (max_ntau - 1) * grid.dtau if max_ntau else None
    rows.append(f"tau {grid.tau_min:g} + k*{grid.dtau:g}, max_ntau = {max_ntau or 'auto'}"
                + (f" (to {t_end:g} fm/c)" if t_end else ""))
    mb = 4 * 4 * grid.nx * grid.ny * grid.neta / 2**20
    rows.append(f"    {mb:.1f} MB per frame uncompressed")
    return "\n".join("           " + r for r in rows)


def medium_desc(root, ecm) -> str:
    """The job's system: 3dMCGlauber (b range) or TRENTo (centrality, free streaming, MUSIC's
    dimension)."""
    if root.find("IS/MCGlauber") is not None:
        return (f"{xmledit.text(root, 'IS/MCGlauber/projectile') or '?'}+"
                f"{xmledit.text(root, 'IS/MCGlauber/target') or '?'} {ecm:g} GeV, b in "
                f"[{xmledit.text(root, 'IS/MCGlauber/b_min') or 0}, "
                f"{xmledit.text(root, 'IS/MCGlauber/b_max') or '?'}] fm")
    tr = root.find("IS/Trento")
    if tr is None:
        return f"{ecm:g} GeV"
    phys, cut = tr.find("PhysicsInputs"), tr.find("CutInputs")
    desc = (f"{phys.get('projectile', '?') if phys is not None else '?'}+"
            f"{phys.get('target', '?') if phys is not None else '?'} {ecm:g} GeV, TRENTo")
    if cut is not None:
        desc += f" centrality {cut.get('centrality-low', '?')}-{cut.get('centrality-high', '?')} %"
    if root.find("Preequilibrium/FreestreamMilne") is not None:
        desc += f", free streaming to {xmledit.text(root, 'Preequilibrium/taus') or '?'} fm/c"
    zmax = xmledit.text(root, "IS/grid_max_z")
    desc += ", MUSIC " + ("2+1D" if zmax is not None and float(zmax) == 0 else "3+1D")
    return desc


#: --bulk-2d-ymax: the primaries are sampled this much wider in y than the kept |eta| < Y, so that the
#: decay products that leave |eta| < Y are replaced by those that come in (a 100-event check: sampled
#: only in |y| < 1, dN/deta at |eta| < 1 came out 6.5 % low)
BULK_2D_Y_MARGIN = 2.0
