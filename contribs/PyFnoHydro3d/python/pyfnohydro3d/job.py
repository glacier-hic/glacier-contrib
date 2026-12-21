"""
pyfnohydro3d.job -- the XMLs and working directory of a framework job with the live FNO
(:class:`pyfnohydro3d.framework.FnoHydro3d`).

    from pyfnohydro3d.job import prepare_job
    main_xml, user_xml = prepare_job("config/AuAu_0_10_fno_live.xml", "work/job1",
                                     run="runs/larger_check/U800_s2", events=5, seed=1)
    # now in work/job1: JetScape with main_xml and user_xml, after framework.register()

What it writes (all in ``workdir``, which becomes the working directory, as glacier's
production drivers do with ``pyglacier.workdir.enter_workdir``):

* ``job_user.xml``: the user XML with the run, checkpoint, grid, event count and seed;
  refused if it has a ``<Hydro><MUSIC>`` block (MUSIC would become a task of the job);
* ``jetscape_main.xml``: X-SCAPE's main XML with the string stage's MUSIC settings
  (``config/string_stage_AuAu_0_10_v1.xml``, those of the model's training production) and
  FnoHydro3d's defaults: MUSIC reads its settings there, so the user XML stays free of it;
* ``music_input_string_stage``: MUSIC's input file for the string stage, its
  ``Total_evolution_time_tau`` cut to ``string_stage_time`` (MUSIC stops a few steps after the
  FNO's first frame); ``music_input`` stays the build's (iSS reads it).
"""

from __future__ import annotations

import os
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

from .framework import DEFAULTS, XML_NAME

__all__ = ["prepare_job", "live_outputs", "reader_attrs", "CONFIG", "STRING_STAGE", "GRID",
           "USER_XML"]

CONFIG = Path(__file__).resolve().parents[2] / "config"
#: the string stage of the AuAu_0_10_v1-trained models
STRING_STAGE = CONFIG / "string_stage_AuAu_0_10_v1.xml"
#: their grid
GRID = CONFIG / "grid_AuAu_0_10_v1.yaml"
#: 0-10 % Au+Au with the live FNO, the training production's initial state
USER_XML = CONFIG / "AuAu_0_10_fno_live.xml"

#: MUSIC's run of the string stage [fm/c from its tau_0]: 15 steps of 0.02 from 0.424, so
#: the stored frames reach 0.724 and the FNO's first frame (0.5) lies between two of them
STRING_STAGE_TIME = 0.3


def live_outputs(out_dir, stem):
    """The hadron files of a live job, named as production/prod_jet/run_prod_jet_single.py
    names its own: ``<stem>_hadrons_bulk_bg.h5`` (iSS on the FNO's surface, one unit per
    event) and, with jets, ``<stem>_hadrons_jet_frag.h5`` (the jet's fragmentation, which
    carries the event record).  With :func:`reader_attrs` and ``bg_unit`` in the jet file's
    units, pyglacier's HadronFileReader reads a jet job as a --hadrons-only one."""
    out_dir = Path(out_dir)
    return out_dir / f"{stem}_hadrons_bulk_bg.h5", out_dir / f"{stem}_hadrons_jet_frag.h5"


def reader_attrs(file_uuid, jets):
    """The attributes that pair a live job's hadron files for HadronFileReader, as
    run_prod_jet_single.py sets them: one ``source_uuid`` for both files; ``hadrons_only``
    on the jet file (no particlize file: its units/ are the event record) and on the bulk
    file of a job without jets (as --bulk-only).  Returns (bulk attrs, jet attrs)."""
    return ({"source_uuid": str(file_uuid), "hadrons_only": not jets},
            {"source_uuid": str(file_uuid), "hadrons_only": True})


def _set(parent, tag, text):
    el = parent.find(tag)
    if el is None:
        el = ET.SubElement(parent, tag)
    el.text = str(text)
    return el


def prepare_job(user_xml, workdir, *, run, grid=None, checkpoint="best", events=None,
                seed=None, string_gpu=False, surface_gpu=False, viscous=True,
                viscous_gpu=False, string_stage=None,
                string_stage_time=STRING_STAGE_TIME, build=None, main_xml=None):
    """Write the job's XMLs into ``workdir`` and make it the working directory; returns
    ``(main_xml, user_xml)`` for ``JetScape``.  ``string_gpu``: the strings' source filled on
    the GPU (MUSIC ``<string_source_gpu>``; float, about 1e-6 of the source from the CPU
    fill, which the AuAu_0_10_v1 production used).  ``surface_gpu``: the module's
    ``<surface_gpu>`` 1, the freeze-out surface's search on the GPU (PyFnoHydro3d.surface).
    ``viscous``: the module's ``<viscous>``, pi^{mu nu} and Pi rebuilt from the predicted
    evolution with the string stage's transport parameters (pyfnohydro3d.viscous; on by
    default, False for an ideal surface); ``viscous_gpu``: that on the GPU (implies
    ``viscous``)."""
    from pyglacier import paths as gpaths
    from pyglacier.workdir import enter_workdir

    build = str(build or gpaths.build_dir())
    main_xml = str(main_xml or gpaths.main_xml())
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    grid = Path(grid or GRID).resolve()
    string_stage = Path(string_stage or STRING_STAGE)

    # the user XML: the module's settings, events, seed
    utree = ET.parse(user_xml)
    uroot = utree.getroot()
    if uroot.find("Hydro/MUSIC") is not None:
        raise ValueError(f"{user_xml}: <Hydro><MUSIC> would make MUSIC a task of the job; "
                         f"FnoHydro3d runs the string stage itself (settings: {string_stage})")
    hydro = uroot.find("Hydro")
    mod = hydro.find(XML_NAME) if hydro is not None else None
    if mod is None:
        raise ValueError(f"{user_xml}: no <Hydro><{XML_NAME}>")
    _set(mod, "run", Path(run).resolve())
    _set(mod, "grid", grid)
    _set(mod, "checkpoint", checkpoint)
    if surface_gpu:
        _set(mod, "surface_gpu", 1)
    _set(mod, "viscous", 1 if (viscous or viscous_gpu) else 0)
    if viscous_gpu:
        _set(mod, "viscous_gpu", 1)
    if events is not None:
        _set(uroot, "nEvents", int(events))
    if seed is not None:
        _set(uroot.find("Random") if uroot.find("Random") is not None
             else ET.SubElement(uroot, "Random"), "seed", int(seed))
    job_user = workdir / "job_user.xml"
    utree.write(job_user)

    # the main XML: the string stage's MUSIC settings and the module's defaults
    mtree = ET.parse(main_xml)
    mroot = mtree.getroot()
    music = mroot.find("Hydro/MUSIC")
    stage = ET.parse(string_stage).getroot().find("Hydro/MUSIC")
    for c in stage:
        _set(music, c.tag, (c.text or "").strip())
    _set(music, "MUSIC_input_file", workdir / "music_input_string_stage")
    if string_gpu:
        if music.find("string_source_gpu") is None:
            raise ValueError(f"{main_xml} has no <Hydro><MUSIC><string_source_gpu>: X-SCAPE "
                             f"without the GPU string source")
        _set(music, "string_source_gpu", 1)
    mhydro = mroot.find("Hydro")
    if mhydro.find(XML_NAME) is None:
        d = ET.SubElement(mhydro, XML_NAME)
        for k, v in DEFAULTS.items():
            _set(d, k, v)
    staged_main = workdir / "jetscape_main_fno.xml"
    mtree.write(staged_main)

    main = enter_workdir(SimpleNamespace(build=build, main_xml=str(staged_main)),
                         str(workdir), str(job_user))
    # the string stage's own MUSIC input: the build's, with its run cut short
    text = Path(build, "music_input").read_text()
    text, n = re.subn(r"(?m)^(\s*Total_evolution_time_tau\s+)\S+",
                      rf"\g<1>{float(string_stage_time):g}", text)
    if n != 1:
        raise ValueError(f"{build}/music_input: no Total_evolution_time_tau line")
    (workdir / "music_input_string_stage").write_text(text)
    return main, str(job_user)
