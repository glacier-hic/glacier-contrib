#!/usr/bin/env python
"""
contribs/PyFnoHydro3d/example/run_fno_live.py -- a GLACIER job with the 3+1D FNO as the hydro:
3D MC-Glauber strings -> FnoHydro3d (the strings deposited and evolved to tau = 0.5 fm/c by
MUSIC inside the module, then the FNO's evolution on the GPU) -> X-SCAPE's SurfaceFinder ->
iSS (oversampled, resonance decays) -> one pyglacier hadron file (tag bulk_bg).

    python run_fno_live.py                                   # 5 events, MV_s2, 10 samples
    python run_fno_live.py --events 20 --seed 7 --string-gpu --out-dir fno_live/
    # -> fno_live/AuAu_0_10_fno_live_MV_s2_best_seed7_hadrons.h5

The user XML (default config/AuAu_0_10_fno_live.xml) has the production's initial state and
<Hydro><CustomModuleFnoHydro3d>; MUSIC is not in it (pyfnohydro3d.job puts the string stage's
settings, those of the model's training production, into the job's main XML).  Matter + LBT
can be added to the user XML like in any production job: they read the FNO's medium.

Per event the hadron file's units/ hold the time of each stage (seconds_string_stage,
seconds_handoff, seconds_fno, seconds_surface, seconds_iss), MUSIC's tau_0, the surface
checks; --save-handoff DIR also writes each event's FNO input frame (.npy).  The working
directory (OUT_DIR/work/<name>: the job's XMLs, MUSIC's input) is removed after a successful
job, as in the production drivers (--keep-workdir keeps it).  The surface is
ideal (the FNO predicts no viscous stress).

Needs pyglacier with its compiled core and the X-SCAPE build, torch, and glacier-ml-fno's
glacierfno with FnoPredictor.training_view (--glacier-ml-fno, or installed).  The model's
files on the OSDF: see live_fno_hadrons.py.
"""

import argparse
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))      # pyfnohydro3d, when not installed

HOME = Path.home()
BEST_RUN = HOME / "Glacier/glacier-ml-fno/workflow_torch/runs/larger_check/MV_s2"


def main(argv=None):
    from pyfnohydro3d.job import GRID, USER_XML
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--user-xml", default=str(USER_XML))
    ap.add_argument("--run", default=str(BEST_RUN), help="the glacier-ml-fno run (MV_s2)")
    ap.add_argument("--checkpoint", default="best", choices=["best", "last"])
    ap.add_argument("--grid", default=str(GRID), help="the training production's grid YAML")
    ap.add_argument("--events", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1, help="<Random><seed> of the job")
    ap.add_argument("--iss-seed", type=int, default=1,
                    help="iSS's base seed; per event with the job seed (pyglacier unit_seed), "
                         "as hadronize_evolution.py's --seed with a file's prod_seed")
    ap.add_argument("--oversample", type=int, default=10, help="iSS samples per event")
    ap.add_argument("--string-gpu", action="store_true",
                    help="fill the strings' source on the GPU (MUSIC string_source_gpu)")
    ap.add_argument("--task-offset", type=int, default=0, metavar="N",
                    help="framework tasks to count before the job, to reproduce the per-task "
                         "seeds of another driver: 1 for production/prod_hydro/run_prod.py "
                         "(its HDF5 writer is a task made before the job), so --seed and "
                         "--task-offset 1 give the collisions of that seed's hydro file")
    ap.add_argument("--save-handoff", default=None, metavar="DIR",
                    help="also save each event's FNO input frame (.npy)")
    ap.add_argument("--glacier-ml-fno", default=str(HOME / "Glacier/glacier-ml-fno"),
                    help="a glacier-ml-fno checkout, used when glacierfno is not installed")
    ap.add_argument("--out-dir", default="fno_live")
    ap.add_argument("--workdir", default=None, help="default OUT_DIR/work/<output stem>")
    ap.add_argument("--keep-workdir", action="store_true",
                    help="keep the working directory (job XMLs, MUSIC input) after a "
                         "successful job; it is removed otherwise, as in the production drivers")
    a = ap.parse_args(argv)

    try:
        import glacierfno  # noqa: F401
    except ImportError:
        sys.path.insert(0, str(Path(a.glacier_ml_fno) / "python"))
    from pyfnohydro3d import framework
    from pyfnohydro3d.hadronize import TAG, UNIT_KEYS, music_input_text, sample_unit
    from pyfnohydro3d.job import prepare_job
    from pyfnohydro3d.surface import surface_summary

    out_dir = Path(a.out_dir).resolve()
    stem = f"{Path(a.user_xml).stem}_{Path(a.run).name}_{a.checkpoint}_seed{a.seed}"
    out = out_dir / f"{stem}_hadrons.h5"
    if out.exists():
        sys.exit(f"refusing to overwrite {out}")
    out_dir.mkdir(parents=True, exist_ok=True)
    workdir = Path(a.workdir).resolve() if a.workdir else out_dir / "work" / stem

    framework.register()
    main_xml, user_xml = prepare_job(a.user_xml, workdir, run=a.run, grid=a.grid,
                                     checkpoint=a.checkpoint, events=a.events, seed=a.seed,
                                     string_gpu=a.string_gpu)

    from pyglacier import hadronizer as hz
    from pyglacier import paths as gpaths
    from pyglacier import pyjetscape_core as core

    if a.task_offset:
        core.set_next_task_number(core.next_task_number() + int(a.task_offset))
    js = core.JetScapePerEvent()
    js.SetXMLMainFileName(main_xml)
    js.SetXMLUserFileName(user_xml)
    js.Init()
    fno = framework.FnoHydro3d.instances[-1]
    eos = fno.eos

    # iSS as glacier's two-stage hadronization runs it: the production's hadronize.xml, its
    # <SoftParticlization> added to the job in memory (after Init: not a task of the job)
    tree = ET.parse(gpaths.production_dir() / "config" / "hadronize.xml")
    hroot = tree.getroot()
    hz.configure_hadronize_xml(hroot, xscape=str(gpaths.xscape_root()), seed=a.iss_seed,
                               n_events=a.events, oversample=a.oversample, keep_primaries=0)
    hz.set_base_level(hroot)
    soft = ET.tostring(hroot.find("SoftParticlization"), encoding="unicode")
    core.xml_add_user_blocks(f"<jetscape>{soft}</jetscape>")
    Path("music_input").write_text(music_input_text(eos.eos_id))   # what iSS reads
    iss = core.create_module("iSS")
    iss.Init()
    decay_attrs = hz.iss_decay_attrs(core, eos.eos_id, hroot, str(gpaths.xscape_root()))
    h = hz.Hadronizer(core, iss=iss, base_seed=a.iss_seed, prod=a.seed)
    T_sw = float(fno.settings["T_sw"])
    attrs = {
        "source": Path(a.user_xml).name, "source_hydro": "FnoHydro3d (live FNO)",
        "evolution_source": "fno_framework", "job_seed": int(a.seed),
        "job_user_xml": Path(user_xml).read_text(), "fno_info": __import__("json").dumps(
            fno.predictor.info), "fno_grid_yaml": str(a.grid),
        "string_source_gpu": int(a.string_gpu), "task_offset": int(a.task_offset), "hadronize_xml": ET.tostring(hroot, encoding="unicode"),
        "base_seed": int(a.iss_seed), "seed_scheme": "prod_seed", "prod_seed_key": int(a.seed),
        "music_input": music_input_text(eos.eos_id), "eos": str(eos.eos_id),
        "eos_table": eos.path, "T_sw": T_sw, "speed_limit": f"bjorken:{fno.settings['w_max']}",
        "surface_lattice": "grid", "surface_ideal": True,
        **hz.tag_attrs(TAG, core, decay_attrs, decay_level="base")}
    h.open(TAG, str(out), n_samples=int(a.oversample), attrs=attrs)
    print(f"FNO live: {a.events} event(s), seed {a.seed}, run {a.run}\n  workdir {workdir}"
          f"\n  -> {out}")
    ok = False
    try:
        js.ExecInit()
        for e in range(js.GetNumberOfEvents()):
            t0 = time.time()
            js.ExecPerEvent()
            t1 = time.time()
            surf = fno.surface_cells
            summ = surface_summary(surf, fno.evolution, fno.grid, eos, T_sw)
            if a.save_handoff:
                import numpy as np
                Path(a.save_handoff).mkdir(parents=True, exist_ok=True)
                np.save(Path(a.save_handoff) / f"{stem}_ev{e}_handoff.npy", fno.handoff)
            had, used, t_iss = sample_unit(h, TAG, e, surf, h.seed(TAG, e), int(a.oversample),
                                           event=e, seconds_event=round(t1 - t0, 3),
                                           **fno.timing, **{k: summ[k] for k in UNIT_KEYS})
            n = 0 if had is None else int(had["sample_counts"].sum())
            tm = fno.timing
            print(f"  event {e}: string stage {tm['seconds_string_stage']:.1f} s (MUSIC tau0 "
                  f"{tm['tau0_music']:.3f}), hand-off {tm['seconds_handoff']:.1f} s, FNO "
                  f"{tm['seconds_fno']:.1f} s, surface {tm['seconds_surface']:.1f} s, iSS "
                  f"{t_iss:.1f} s; {summ['cells']} cells, energy ratio "
                  f"{summ['energy_ratio']:.3f}, {n / max(a.oversample, 1):.0f} hadrons per sample")
            js.ClearPerEvent()
        h.close(complete=True)
        h = None
        js.Finish()
        ok = True
    finally:
        if h is not None:
            h.close(complete=False)
        # as the production drivers: removed after a successful job unless --keep-workdir
        # (OUT_DIR/work too, once empty); kept, and said so, after a failure
        from types import SimpleNamespace
        from pyglacier.workdir import leave_workdir
        leave_workdir(SimpleNamespace(in_build=False, keep_workdir=a.keep_workdir,
                                      workdir=a.workdir), str(workdir), ok)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
