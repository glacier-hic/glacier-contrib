#!/usr/bin/env python
"""
contribs/PyFnoHydro3d/example/run_fno_live.py -- a GLACIER job with the 3+1D FNO as the hydro:
3D MC-Glauber strings -> FnoHydro3d (the strings deposited and evolved to tau = 0.5 fm/c by
MUSIC inside the module, then the FNO's evolution on the GPU) -> X-SCAPE's SurfaceFinder ->
iSS (oversampled, resonance decays) -> one pyglacier hadron file (tag bulk_bg).

    python run_fno_live.py                                   # 5 events, U800_s2, 10 samples
    python run_fno_live.py --events 20 --seed 7 --string-gpu --out-dir fno_live/
    # -> fno_live/AuAu_0_10_fno_live_U800_s2_best_seed7_hadrons_bulk_bg.h5

The user XML (default config/AuAu_0_10_fno_live.xml) has the production's initial state and
<Hydro><CustomModuleFnoHydro3d>; MUSIC is not in it (pyfnohydro3d.job puts the string stage's
settings, those of the model's training production, into the job's main XML).

Jets: a user XML with <Hard><PythiaGun> and <Eloss> (config/AuAu_0_10_fno_live_jet.xml: Matter
+ LBT, AA22) runs the energy loss in the FNO's medium, as in a production job; the final
partons are then hadronized with Colorless (--n-frag times, glacier's hadronize.xml, as
production/prod_jet/run_prod_jet_single.py does) into a second file (tag jet_frag):

    python run_fno_live.py --user-xml ../config/AuAu_0_10_fno_live_jet.xml --pthat 30 40 \
        --events 5 --string-gpu --out-dir fno_jet/
    # -> fno_jet/AuAu_0_10_fno_live_jet_U800_s2_best_seed1_hadrons_bulk_bg.h5    (bulk_bg)
    #    fno_jet/AuAu_0_10_fno_live_jet_U800_s2_best_seed1_hadrons_jet_frag.h5   (jet_frag)

The medium does not respond to the jet (no liquefier: the FNO has no jet source).  The files
are named and paired as production/prod_jet/run_prod_jet_single.py's (one source_uuid; the jet
file hadrons_only, with units/bg_unit), so pyglacier's HadronFileReader reads a jet job:

    from pyglacier.hadrons_h5 import HadronFileReader
    r = HadronFileReader("fno_jet/")             # r.hist("bulk_bg" | "jet_frag", ...)

Per event the hadron file's units/ hold the time of each stage (seconds_string_stage,
seconds_handoff, seconds_fno, seconds_load, seconds_surface, seconds_iss), MUSIC's tau_0, the surface
checks; --save-handoff DIR also writes each event's FNO input frame (.npy).  The working
directory (OUT_DIR/work/<name>: the job's XMLs, MUSIC's input) is removed after a successful
job, as in the production drivers (--keep-workdir keeps it).  The FNO predicts no viscous
stress; by default pi^{mu nu} and Pi are rebuilt on the surface from the predicted evolution
(pyfnohydro3d.viscous, the training production's eta/s(T) and zeta/s(T); --viscous-gpu on the
GPU), --no-viscous leaves the surface ideal; the file records which as surface_ideal and
viscous.

Needs pyglacier with its compiled core and the X-SCAPE build, torch, and glacier-ml-fno's
glacierfno with FnoPredictor.training_view (--glacier-ml-fno, or installed).  The model's
files on the OSDF: see live_fno_hadrons.py.
"""

import argparse
import sys
import time
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))      # pyfnohydro3d, when not installed

HOME = Path.home()
BEST_RUN = HOME / "Glacier/glacier-ml-fno/workflow_torch/runs/larger_check/U800_s2"


def main(argv=None):
    from pyfnohydro3d.hadronize import UNCORRELATED_HELP, iss_sampling
    from pyfnohydro3d.job import GRID, USER_XML
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--user-xml", default=str(USER_XML))
    ap.add_argument("--run", default=str(BEST_RUN), help="the glacier-ml-fno run (default U800_s2, the default run of glacierfno.models)")
    ap.add_argument("--checkpoint", default="best", choices=["best", "last"])
    ap.add_argument("--grid", default=str(GRID), help="the training production's grid YAML")
    ap.add_argument("--events", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1, help="<Random><seed> of the job")
    ap.add_argument("--iss-seed", type=int, default=1,
                    help="iSS's base seed; per event with the job seed (pyglacier unit_seed), "
                         "as hadronize_evolution.py's --seed with a file's prod_seed")
    ap.add_argument("--oversample", type=int, default=10, help="iSS samples per event")
    ap.add_argument("--uncorrelated-sampling", action="store_true",
                    dest="uncorrelated_sampling", help=UNCORRELATED_HELP)
    ap.add_argument("--string-gpu", action="store_true",
                    help="fill the strings' source on the GPU (MUSIC string_source_gpu)")
    ap.add_argument("--surface-gpu", action="store_true",
                    help="find the freeze-out surface's cubes and Cornelius on the GPU (the "
                         "module's <surface_gpu>; float, the same cubes; a GPU build)")
    ap.add_argument("--viscous", action=argparse.BooleanOptionalAction, default=True,
                    help="rebuild pi^{mu nu} and Pi on the surface from the predicted evolution "
                         "(the module's <viscous>; MUSIC's relaxation equations with the string "
                         "stage's eta/s(T), zeta/s(T)), so iSS applies delta f (the default); "
                         "--no-viscous: an ideal surface")
    ap.add_argument("--viscous-gpu", action="store_true", dest="viscous_gpu",
                    help="--viscous on the GPU (the module's <viscous_gpu>; float; a GPU build)")
    ap.add_argument("--task-offset", type=int, default=0, metavar="N",
                    help="framework tasks to count before the job, to reproduce the per-task "
                         "seeds of another driver: 1 for production/prod_hydro/run_prod.py "
                         "(its HDF5 writer is a task made before the job), so --seed and "
                         "--task-offset 1 give the collisions of that seed's hydro file")
    j = ap.add_argument_group("jets", "with <Hard> and <Eloss> in the user XML")
    j.add_argument("--pthat", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                   help="PythiaGun's pTHat window [GeV] (default: the user XML's)")
    j.add_argument("--n-frag", type=int, default=1, help="Colorless passes per event")
    j.add_argument("--hadronize-seed", type=int, default=1,
                   help="Colorless's base seed (per event and pass with the job seed)")
    j.add_argument("--hadronize-xml", default=None,
                   help="its <JetHadronization> (default glacier's production/config/"
                        "hadronize.xml)")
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
    from pyfnohydro3d.job import live_outputs, prepare_job, reader_attrs
    from pyfnohydro3d.surface import surface_summary

    out_dir = Path(a.out_dir).resolve()
    stem = f"{Path(a.user_xml).stem}_{Path(a.run).name}_{a.checkpoint}_seed{a.seed}"
    out, out_jet = live_outputs(out_dir, stem)
    if out.exists():
        sys.exit(f"refusing to overwrite {out}")
    out_dir.mkdir(parents=True, exist_ok=True)
    workdir = Path(a.workdir).resolve() if a.workdir else out_dir / "work" / stem

    jets = ET.parse(a.user_xml).getroot().find("Eloss") is not None
    if jets and out_jet.exists():
        sys.exit(f"refusing to overwrite {out_jet}")
    if a.pthat and not jets:
        sys.exit("--pthat needs <Hard> and <Eloss> in the user XML")

    framework.register()
    main_xml, user_xml = prepare_job(a.user_xml, workdir, run=a.run, grid=a.grid,
                                     checkpoint=a.checkpoint, events=a.events, seed=a.seed,
                                     string_gpu=a.string_gpu, surface_gpu=a.surface_gpu,
                                     viscous=a.viscous, viscous_gpu=a.viscous_gpu)
    if jets:
        utree = ET.parse(user_xml)
        gun_xml = utree.getroot().find("Hard/PythiaGun")
        if gun_xml is None:
            sys.exit(f"{a.user_xml}: <Eloss> needs <Hard><PythiaGun>")
        if a.pthat:
            gun_xml.find("pTHatMin").text = f"{a.pthat[0]:g}"
            gun_xml.find("pTHatMax").text = f"{a.pthat[1]:g}"
            utree.write(user_xml)
        ecm = float(gun_xml.findtext("eCM"))
        pthat = (float(gun_xml.findtext("pTHatMin")), float(gun_xml.findtext("pTHatMax")))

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
    tasks = {t.GetId(): t for t in js.GetTaskList()}
    mgr = gun = None
    if jets:
        mgr = core.JetScapeSignalManager.Instance().GetJetEnergyLossManagerPointer()
        gun = tasks.get("PythiaGun")
        if mgr is None or gun is None:
            sys.exit(f"no JetEnergyLossManager or PythiaGun task (tasks: {sorted(tasks)})")
    # the modules made below (iSS, Colorless) are not tasks: their task numbers are given
    # back, so the per-shower Matter/LBT clones get the random engines they get without them
    n_task = core.next_task_number()

    # iSS as glacier's two-stage hadronization runs it: the production's hadronize.xml, its
    # <SoftParticlization> added to the job in memory (after Init: not a task of the job)
    tree = ET.parse(gpaths.production_dir() / "config" / "hadronize.xml")
    hroot = tree.getroot()
    hz.configure_hadronize_xml(hroot, xscape=str(gpaths.xscape_root()), seed=a.iss_seed,
                               n_events=a.events, oversample=a.oversample, keep_primaries=0)
    sampling = iss_sampling(hroot, uncorrelated=a.uncorrelated_sampling)
    hz.set_base_level(hroot)
    soft = ET.tostring(hroot.find("SoftParticlization"), encoding="unicode")
    core.xml_add_user_blocks(f"<jetscape>{soft}</jetscape>")
    bulk = fno.viscous is not None
    Path("music_input").write_text(music_input_text(eos.eos_id, bulk))   # what iSS reads
    iss = core.create_module("iSS")
    iss.Init()
    decay_attrs = hz.iss_decay_attrs(core, eos.eos_id, hroot, str(gpaths.xscape_root()))
    colorless = had_text = None
    if jets:
        from types import SimpleNamespace
        from pyglacier.prod.hadronization import hadronize_blocks
        had_text, had_doc, _ = hadronize_blocks(SimpleNamespace(
            hadronize_xml=a.hadronize_xml or str(gpaths.production_dir() / "config"
                                                 / "hadronize.xml"),
            decay_level="base"), ecm)
        core.xml_add_user_blocks(had_doc)
        colorless = core.create_module("ColorlessHadronization")
        colorless.Init()
    core.set_next_task_number(n_task)
    h = hz.Hadronizer(core, iss=iss, colorless=colorless, base_seed=a.iss_seed, prod=a.seed)
    T_sw = float(fno.settings["T_sw"])
    bulk_pair, jet_pair = reader_attrs(uuid.uuid4(), jets)
    attrs = {
        "source": Path(a.user_xml).name, "source_hydro": "FnoHydro3d (live FNO)",
        "evolution_source": "fno_framework", "job_seed": int(a.seed),
        "job_user_xml": Path(user_xml).read_text(), "fno_info": __import__("json").dumps(
            fno.predictor.info), "fno_grid_yaml": str(a.grid),
        "string_source_gpu": int(a.string_gpu), "surface_gpu": int(a.surface_gpu),
        "task_offset": int(a.task_offset), "hadronize_xml": ET.tostring(hroot, encoding="unicode"),
        "base_seed": int(a.iss_seed), "seed_scheme": "prod_seed", "prod_seed_key": int(a.seed),
        "iss_sampling": sampling,
        "music_input": music_input_text(eos.eos_id, bulk), "eos": str(eos.eos_id),
        "eos_table": eos.path, "T_sw": T_sw, "speed_limit": f"bjorken:{fno.settings['w_max']}",
        "surface_lattice": "grid", "surface_ideal": fno.viscous is None,
        "surface_isothermal": bool(int(fno.settings["isothermal_surface"])),
        **bulk_pair, **hz.tag_attrs(TAG, core, decay_attrs, decay_level="base")}
    if fno.viscous is not None:
        from pyfnohydro3d.viscous import describe
        attrs["viscous"] = describe(fno.viscous["params"], "the job's <Hydro><MUSIC> (string "
                                    "stage)", fno.viscous["gpu"])
    h.open(TAG, str(out), n_samples=int(a.oversample), attrs=attrs)
    if jets:
        eloss = ET.parse(user_xml).getroot().find("Eloss")
        jattrs = {k: v for k, v in attrs.items() if k not in (
            "hadronize_xml", "base_seed", "decay_level", "may_decay_off", "generator",
            "decayed", "hadron_list", "iss_decays", "iss_sampling")}
        jattrs.update({
            "hadronize_xml": had_text, "base_seed": int(a.hadronize_seed),
            "legs": ["jet"], "x_had": "none", "medium_responds_to_jet": False,
            "bulk_bg": out.name, "prod_hard": f"PythiaGun pTHat {pthat[0]:g}-{pthat[1]:g} GeV",
            "jet": "; ".join(f"{m.tag} (" + ", ".join(
                f"{n.tag} {n.text.strip()}" for n in m
                if n.text and n.text.strip() and n.tag != "name") + ")"
                for m in eloss if m.tag in ("Matter", "Lbt")) + "; the FNO's medium, no liquefier",
            "eloss_tstart": float(eloss.findtext("tStart")), **jet_pair,
            **hz.tag_attrs("jet_frag", core, {}, decay_level="base")})
        h.open("jet_frag", str(out_jet), n_samples=int(a.n_frag), attrs=jattrs,
               initiators=True, partons=True)
        hj = hz.Hadronizer(core, colorless=colorless, base_seed=a.hadronize_seed, prod=a.seed)
    surface_kind = ("ideal" if fno.viscous is None else "viscous terms rebuilt"
                    + (" on the GPU" if fno.viscous["gpu"] else ""))
    print(f"FNO live: {a.events} event(s), seed {a.seed}, run {a.run}, iSS {sampling} "
          f"sampling, surface {surface_kind}\n  workdir {workdir}"
          f"\n  -> {out}" + (f"\n  jets: PythiaGun pTHat {pthat[0]:g}-{pthat[1]:g} GeV, "
                             f"Matter + LBT in the FNO's medium, Colorless x {a.n_frag}"
                             f"\n  -> {out_jet}" if jets else ""))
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
            jet_msg = ""
            if jets:
                import numpy as np
                from pyglacier.particlize_h5 import FINAL_PARTON_COLUMNS
                from pyglacier.prod.hard import pthat_diag
                from pyglacier.showers import initiators_from_manager
                tj = time.time()
                partons = np.asarray(mgr.final_partons_numpy(), dtype=np.float64).reshape(
                    -1, len(FINAL_PARTON_COLUMNS))
                ini = initiators_from_manager(mgr)
                d = pthat_diag(gun)
                d.update(bg_unit=e, n_cells_bg=int(summ["cells"]))   # the event record
                frags = h.fragments(e, partons,
                                    [hj.seed("jet_frag", e, s) for s in range(a.n_frag)],
                                    initiators=ini, n_showers=len(ini), **d)
                holes = int((partons[:, 2] == -1).sum()) if len(partons) else 0
                e_holes = float(partons[partons[:, 2] == -1, 3].sum()) if holes else 0.0
                jet_msg = (f"\n    jets: pTHat {d['pthat']:.1f} GeV, {len(ini)} showers, "
                           f"{len(partons)} final partons ({holes} holes, {e_holes:.1f} GeV), "
                           f"{sum(len(f['pid']) for f in frags) / a.n_frag:.0f} jet hadrons "
                           f"per fragmentation; Colorless {time.time() - tj:.1f} s")
            tm = fno.timing
            print(f"  event {e}: string stage {tm['seconds_string_stage']:.1f} s (MUSIC tau0 "
                  f"{tm['tau0_music']:.3f}), hand-off {tm['seconds_handoff']:.1f} s, FNO "
                  f"{tm['seconds_fno']:.1f} s, load {tm['seconds_load']:.2f} s, surface {tm['seconds_surface']:.2f} s"
                  + (f" (viscous {tm['seconds_viscous']:.2f} s)" if "seconds_viscous" in tm else "")
                  + f", iSS "
                  f"{t_iss:.1f} s; {summ['cells']} cells, energy ratio "
                  f"{summ['energy_ratio']:.3f}, {n / max(a.oversample, 1):.0f} hadrons per sample"
                  + jet_msg)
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
