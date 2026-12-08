#!/usr/bin/env python3
"""
example/prod_AuAu_0_10/run_prod.py

Production of 0-10% Au+Au 200 GeV hydro evolutions -- 3D MC-Glauber (dynamical strings) ->
MUSIC (GPU in build_gpu) -- written straight to FNO4d-schema HDF5 from MUSIC's native
in-memory store.  No ROOT file, no framework copy of the evolution, no root2hdf5 step.

One call = one job = one seed = one .h5 file.  --seed 0 draws a unique seed from OS entropy
(recorded in the file, the .json and the seed registry, so the job stays reproducible) and
names the file by campaign and job number instead of by seed; see add_seed_args().  The output grid (x/y/eta range and cell
counts, tau start, spacing and max frames) comes from a YAML file, ../config/grid_fno.yaml by
default.
Files from jobs with different seeds and the same grid YAML can be trained on together
(FNO4d MultiH5Array / read_3d_data_hdf5).

    conda activate js_fno
    python run_prod.py --events 10 --seed 1                 # -> out/AuAu_0_10_seed0001.h5
    python run_prod.py --events 10 --seed 1 --grid ../config/grid_x10_eta2p5.yaml
    python run_prod.py --events 50 --seed 7 --outdir /data/AuAu_0_10
    python run_prod.py --events 1 --seed 1 --dry-run        # check the grid, print the plan
    python run_prod.py --events 10 --seed 0 --campaign test # -> out/AuAu_0_10_test_0001.h5
    ./run_jobs.sh 20 25 0                                   # 20 jobs x 25 events, unique seeds
    ./run_jobs.sh 20 25 1                                   # the same with seeds 1..20

Everything this needs is in this folder and ../config (the user XML, the grid YAMLs), and it
can be launched from anywhere.  Each job
runs in its own working directory (OUTDIR/work/<tag>, see enter_workdir()) with a private
copy of music_input, reading the shared assets from the build tree, so concurrent jobs never
touch the same file.  See README.md.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import sys
import time
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
PYJETSCAPE = os.path.dirname(os.path.dirname(HERE))          # contribs/PyJetscape
#: the productions' inputs: one user XML per setup, the shared hadronize.xml, the grid YAMLs
CONFIG = os.path.join(os.path.dirname(HERE), "config")
sys.path.insert(0, os.path.join(PYJETSCAPE, "python"))

# One OpenBLAS thread per job unless set otherwise.  The resampling's small matrix
# products gain nothing from more threads, and the idle workers spin between them: with
# the jet leg read frame by frame that was +8 % CPU per event for the same output and
# wall time (docs/BENCHMARK_GB10.md).  It has to be set before numpy is first imported
# (just below; run_prod_jet.py loads this module first too).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from jetscape.bulk_sources import Grid, ntau_to_end         # noqa: E402  (pure Python)
# The working directory and the seeds (shared by every production script) live in
# jetscape.workdir since PLAN_container_user.md; re-exported under their old names, so
# the drivers keep calling rp.enter_workdir(a, ...), rp.resolve_seed(a, ...), ...
from jetscape.workdir import (  # noqa: E402,F401
    SEED_MAX, WORKDIR_LINKS, _absolute_parent_paths, add_file_uuid_arg, add_seed_args,
    add_workdir_args, resolve_file_uuid,
    enter_workdir, hydro_label, job_workdir, leave_workdir, output_name, pythia_data_problem,
    resolve_seed, seed_args_problems, seed_provenance, seed_registry)
from jetscape import paths as _paths  # noqa: E402
# The drivers' shared options and medium helpers are jetscape.prod (GLACIER step 4(c)); their
# names stay here, for this script and whatever loads it.
from jetscape.prod.bulk import (_TOL, check_inside, collision_system, describe,  # noqa: E402,F401
                                load_grid_yaml, music_box, music_freezeout_temperature)
from jetscape.prod.options import (HYDRO_FIXES, add_active_region_arg,  # noqa: E402,F401
                                   add_eloss_threads_arg, add_h5_args, add_hydro_fixes_arg,
                                   add_string_gpu_arg, apply_active_region, apply_eloss_threads,
                                   apply_hydro_fixes, apply_string_gpu, check_env,
                                   eloss_start_rule, h5_args_problems)

#: the X-SCAPE tree: $XSCAPE (the production image sets it), else the tree this js-contrib
#: is in -- so a copy of the examples outside the tree (xscape-examples) finds the build too
XSCAPE = str(_paths.xscape_root())
#: the defaults of --build and --main-xml for every production script: $JETSCAPE_BUILD,
#: else <XSCAPE>/build_gpu (an installed tree: the tree itself); <XSCAPE>/config
BUILD = str(_paths.build_dir())
MAIN_XML = str(_paths.main_xml())

USER_XML = os.path.join(CONFIG, "AuAu_MCGlauber_MUSIC_0_10_fast.xml")
GRID_YAML = os.path.join(CONFIG, "grid_fno.yaml")

def parse_args() -> argparse.Namespace:
    # no abbreviations: run_jobs.sh must recognise --campaign and the options it sets per job
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--events", type=int, default=10, help="events in this job (default 10)")
    p.add_argument("--grid", default=GRID_YAML,
                   help="output grid YAML (default: ../config/grid_fno.yaml)")
    p.add_argument("--outdir", default=os.path.join(HERE, "out"),
                   help="output directory (default: ./out next to this script)")
    p.add_argument("--out", default=None,
                   help="output file name (default: AuAu_0_10[_<campaign>]_seed<NNNN>.h5, "
                        "or AuAu_0_10_<campaign>_<NNNN>.h5 with --seed 0)")
    p.add_argument("--build", default=BUILD,
                   help="X-SCAPE build tree the PyJetscape extension is linked against "
                        "(default: $JETSCAPE_BUILD, else build_gpu)")
    p.add_argument("--main-xml", default=MAIN_XML,
                   dest="main_xml")
    p.add_argument("--user-xml", default=USER_XML, dest="user_xml",
                   help="template user XML (default: ../config/AuAu_MCGlauber_MUSIC_0_10_fast.xml)")
    p.add_argument("--native", action="store_true",
                   help="ignore the YAML's grid and tau min/dtau and write MUSIC's own grid "
                        "(100x100x60 here, ~10 MB per frame); max_ntau still applies")
    p.add_argument("--dry-run", action="store_true", dest="dry_run",
                   help="check the grid, write the job XML and print the plan; do not run")
    add_seed_args(p, "3dMCGlauber")
    add_workdir_args(p)
    add_h5_args(p)
    add_active_region_arg(p)
    add_string_gpu_arg(p)
    add_hydro_fixes_arg(p)
    return p.parse_args()


# ───────────────────────────────────────────────────────────────── grid YAML
# ───────────────────────────────────────────────────────────────── job setup
def job_xml(a, out_h5: str):
    """Write the per-job user XML next to the output file -> (path, parsed root)."""
    tree = ET.parse(a.user_xml)
    root = tree.getroot()
    root.find("nEvents").text = f" {a.events} "
    root.find("Random/seed").text = str(a.seed)
    # Guard against a hand-edited template that would silently change what is written.
    music = root.find("Hydro/MUSIC")
    for tag, want in (("output_evolution_to_memory", "1"), ("dump_hydro_only", "1")):
        node = music.find(tag)
        if node is None or node.text.strip() != want:
            sys.exit(f"run_prod.py: {a.user_xml}: <Hydro><MUSIC><{tag}> must be {want}")
    problems = apply_active_region(a, music, a.main_xml)
    problems += apply_string_gpu(a, music, a.main_xml)
    problems += apply_hydro_fixes(a, music, a.main_xml)
    if problems:
        sys.exit(f"run_prod.py: {a.user_xml}: " + "; ".join(problems))
    for tag in ("Eloss", "SoftParticlization", "Afterburner", "RootBulkWriter",
                "FastRootBulkWriter"):
        if root.find(tag) is not None:
            sys.exit(f"run_prod.py: {a.user_xml}: remove <{tag}> -- this is a hydro-only "
                     "dump (the framework medium is left empty).")
    path = os.path.splitext(out_h5)[0] + ".xml"
    tree.write(path)
    return path, root


def main() -> int:
    a = parse_args()
    a.build = os.path.abspath(a.build)
    a.outdir = os.path.abspath(a.outdir)
    a.main_xml = os.path.abspath(a.main_xml)
    a.user_xml = os.path.abspath(a.user_xml)
    a.grid = os.path.abspath(a.grid)
    check_env(a)

    grid, max_ntau, grid_text = load_grid_yaml(a.grid)
    os.makedirs(a.outdir, exist_ok=True)
    out_h5 = os.path.join(a.outdir, output_name(a, "AuAu_0_10"))
    resolve_seed(a, out_h5, record=not a.dry_run)
    xml, root = job_xml(a, out_h5)
    box = music_box(root, a.main_xml)
    grid_mode = "native" if a.native else "grid"
    if not a.native:
        check_inside(grid, box)

    print(f"prod_AuAu_0_10: {a.events} event(s), seed {a.seed}"
          + (" (from OS entropy)" if a.seed_source == "os_entropy" else "")
          + (f", campaign {a.campaign} #{a.index}" if a.campaign else "")
          + f", grid_mode {grid_mode}")
    print(f"  build    {a.build}")
    print(f"  job XML  {xml}")
    print(f"  grid     {a.grid}")
    if a.native:
        print("  grid     MUSIC native: " + ", ".join(
            f"{ax} {b[0]:g} .. {b[1]:g} (n = {b[2]})" for ax, b in box.items())
            + f"; max_ntau = {max_ntau or 'auto'}")
    else:
        print(describe(grid, max_ntau))
    print(f"  output   {out_h5}")
    if a.dry_run:
        return 0

    import numpy as np
    import h5py
    import jetscape as js
    from jetscape.fast_h5_bulk import H5BulkWriter

    provenance = {
        "prod": "PyJetscape/example/prod_AuAu_0_10",
        **seed_provenance(a),
        "prod_host": socket.gethostname(),
        "prod_platform": platform.platform(),
        "prod_build": a.build,
        "prod_user_xml": open(xml).read(),
        "prod_grid_yaml": grid_text,
        "system": collision_system(root, a.main_xml),
        "initial_state_kind": "3dMCGlauber_strings",
        "hydro": hydro_label(a.build),
        "T_fo": music_freezeout_temperature(root, a.main_xml),
    }
    writer = H5BulkWriter(out_file_name=out_h5, grid_mode=grid_mode, tau_stride=1,
                          choose_ntau=max_ntau, out_grid=None if a.native else grid,
                          compression=a.compression, keep_bits=a.keep_bits,
                          extra_attrs=provenance, verbose=True)

    # MUSIC / 3dMCGlauber resolve their input files relative to the working directory.
    if a.in_build:
        os.chdir(a.build)
        main_xml, workdir = a.main_xml, a.build
    else:
        workdir = job_workdir(a, out_h5)
        main_xml = enter_workdir(a, workdir, xml)
    print(f"  workdir  {workdir}")
    jetscape = js.JetScapePerEvent()
    jetscape.SetXMLMainFileName(main_xml)
    jetscape.SetXMLUserFileName(xml)
    jetscape.Init()

    wall, tau0 = [], []                      # per WRITTEN event
    late = truncated = 0
    t_job = time.time()
    writer.Init()
    try:
        jetscape.ExecInit()
        for i in range(jetscape.GetNumberOfEvents()):
            t0 = time.time()
            jetscape.ExecPerEvent()
            # With dump_hydro_only, bulk_info.tau_min is this event's MUSIC tau0.
            hydro = js.JetScapeSignalManager.Instance().GetHydroPointer()
            t0_music, n_full = np.nan, None
            if hydro is not None:
                b = hydro.get_bulk_info()
                t0_music = float(b.tau_min)
                # frames from tau.min to this event's end, before any max_ntau cut
                n_full = ntau_to_end(Grid.from_bulk_info(b), grid.tau_min, grid.dtau)
            n_before = writer.GetNumberOfEventsWritten()
            writer.Exec()                    # MUSIC's native store is live here
            jetscape.ClearPerEvent()
            if writer.GetNumberOfEventsWritten() > n_before:
                wall.append(time.time() - t0)
                tau0.append(t0_music)
            msg = (f"prod_AuAu_0_10: event {i + 1}/{a.events} done in "
                   f"{time.time() - t0:.1f} s, MUSIC tau0 = {t0_music:.3f} fm/c")
            if not a.native and t0_music > grid.tau_min + _TOL:
                late += 1
                msg += (f"  WARNING: after tau.min = {grid.tau_min:g}, so the first "
                        f"frame(s) of this event are zeros")
            if not a.native and max_ntau and n_full is not None and n_full > max_ntau:
                truncated += 1
                msg += (f", kept the first {max_ntau} of {n_full} frames "
                        f"(tau.max_ntau)")
            print(msg)
        jetscape.Finish()
    finally:
        # JetScape::Finish() does not propagate to sub-tasks: close the file by hand.
        writer.Finish()

    n = writer.GetNumberOfEventsWritten()
    if n:
        with h5py.File(out_h5, "a") as f:
            g = f.require_group("diag")
            for name, vals in (("wall_s", wall), ("tau0_music", tau0)):
                if name in g:
                    del g[name]
                g[name] = np.asarray(vals, dtype=np.float64)
            f.attrs["prod_wall_s_total"] = time.time() - t_job
    summary = {"out": out_h5, "seed": a.seed, "seed_source": a.seed_source,
               "campaign": a.campaign, "index": a.index, "grid": a.grid,
               "events_requested": a.events,
               "events_written": n, "events_tau0_after_tau_min": late,
               "events_cut_at_max_ntau": truncated, "hydro": getattr(a, "hydro", None),
               "wall_s": round(time.time() - t_job, 1)}
    with open(os.path.splitext(out_h5)[0] + ".json", "w") as f:
        json.dump(summary, f, indent=1)
    print("prod_AuAu_0_10:", json.dumps(summary))
    leave_workdir(a, workdir, n == a.events)
    return 0 if n == a.events else 1


if __name__ == "__main__":
    raise SystemExit(main())
