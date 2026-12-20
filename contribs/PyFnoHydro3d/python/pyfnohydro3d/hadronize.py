"""
pyfnohydro3d.hadronize -- hydro-evolution file to hadrons in one pass per event: the event's
evolution -> PyFnoHydro3d (EoS, speed limit, X-SCAPE's SurfaceFinder) -> iSS (oversampled,
resonance decays) -> a pyglacier hadron file.  The surface stays in memory.

    from pyfnohydro3d.hadronize import hadronize_file
    hadronize_file("AuAu_0_10_v1_test_0001.h5", "out/AuAu_0_10_v1_test_0001_hadrons.h5",
                   events=[0], oversample=100)

iSS runs as glacier's two-stage hadronization runs it (``pyglacier.hadronizer.Hadronizer``:
``core.soft_sample_cells``, the production's ``hadronize.xml``, its decays and decay level),
so a MUSIC file and an FNO prediction file get exactly the same hadronization, and the same
iSS seed per event: the seed comes from the event index and the production's ``prod_seed``,
which a prediction file keeps from its source.

The file is pyglacier's hadron format with tag ``bulk_bg`` (bulk hadrons, no jet): read it
with ``pyglacier.hadrons_h5`` (``HadronFileReader``) or glacier-analysis.  Per event,
``units/`` holds the surface checks (cells, energy through the surface against the energy at
tau_0, per |eta_s| window, the open edges, the cells past c) and the time taken.

The surface is ideal (the files hold no viscous stress): ``music_input`` says no bulk
viscosity and no baryon density, and pi^{mu nu} is zero on every cell, so iSS's delta f
vanishes.  Not a comparison with data: a comparison of the two evolutions.
"""

from __future__ import annotations

import json
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .eos import HotQcdEos
from .evolution import EvolutionFile
from .hydro import W_MAX, PyFnoHydro3d
from .smooth import flow_vectors
from .surface import surface_summary

__all__ = ["hadronize_file", "iss_sampling", "music_input_text", "sample_unit", "TAG",
           "UNCORRELATED_HELP"]

#: the hadron file's tag: bulk hadrons of an event without a jet
TAG = "bulk_bg"

#: the flow harmonics of the smooth Cooper-Frye pass
SMOOTH_ORDERS = (2, 3, 4)

#: the per-event surface checks stored in units/ (the writer adds n_cells, seed)
UNIT_KEYS = ("energy_ratio", "energy_through_surface", "energy_tau0_hot",
             "energy_eta_0_1", "energy_eta_1_3", "energy_eta_3_4", "energy_eta_4_inf",
             "tau_max", "hot_eta_edges", "hot_last_frame", "uu_dev_max")


#: --uncorrelated-sampling's help, as glacier's drivers give it
UNCORRELATED_HELP = (
    "iSS's conventional sampling (one random stream in the order of the draws, the sampling "
    "loop on one thread; <correlated_sampling> 0), the default before 2026-12, instead of "
    "hadronize.xml's correlated sampling (random numbers addressed by the cell: the sampling "
    "on the job's threads, the same hadrons at any thread count). The same distributions, "
    "other draws: use it to continue a campaign begun with it. The hadron files record the "
    "mode (iss_sampling)")


def iss_sampling(root, *, uncorrelated=False) -> str:
    """How iSS samples in a parsed hadronize.xml (``root``), the mode the hadron files record
    as ``iss_sampling``: "correlated" (``<correlated_sampling>`` 1, hadronize.xml's default
    since 2026-12) or "conventional".  ``uncorrelated``: set ``<correlated_sampling>`` 0
    first (--uncorrelated-sampling).  The same as glacier's ``iss_sampling_mode`` and
    ``set_uncorrelated_sampling``, here so that an older pyglacier works too."""
    iss = root.find("SoftParticlization/iSS")
    if iss is None:
        raise ValueError("no <SoftParticlization><iSS> in the hadronize XML")
    node = iss.find("correlated_sampling")
    if uncorrelated:
        if node is None:
            node = ET.SubElement(iss, "correlated_sampling")
        node.text = "0"
    try:
        on = node is not None and node.text is not None and int(float(node.text.strip())) != 0
    except ValueError:
        on = False
    return "correlated" if on else "conventional"


def music_input_text(eos_id, bulk=False) -> str:
    """What iSS reads from MUSIC's music_input: the EoS (its hadron list), no net baryon
    density or diffusion on the surface, and bulk viscosity only with ``bulk`` (the viscous
    terms rebuilt).  iSS reads the bulk flag only with a surface file: in memory
    (``soft_sample_cells``) it takes each cell's Pi as it is, so here it records the surface."""
    return (f"EOS_to_use {eos_id}\n"
            f"Include_Bulk_Visc_Yes_1_No_0 {int(bool(bulk))}\n"
            "Include_Rhob_Yes_1_No_0 0\n"
            "turn_on_baryon_diffusion 0\n")


def sample_unit(h, tag, unit, cells, seed, n_samples, *, event, **units):
    """iSS on one surface into ``tag``'s file of Hadronizer ``h``, with the sampling's own
    time stored as ``units/seconds_iss`` (``h.bulk`` writes the unit in the same call, so a
    time taken around it cannot be stored) -> (hadrons or None, seed used, seconds)."""
    t0 = time.time()
    had, used, _ = h.sample(cells, seed, n_samples)
    dt = time.time() - t0
    h.writers[tag].append_unit(had if had is not None else [], None, unit=unit, event=event,
                               seed=used, n_cells=len(cells), seconds_iss=round(dt, 3),
                               **units)
    return had, used, dt


def _version():
    import subprocess
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty"],
                              cwd=Path(__file__).resolve().parent, capture_output=True,
                              text=True, timeout=5).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def hadronize_file(path, out_path, *, events=None, oversample=100, seed=1, T_sw=0.15,
                   w_max=W_MAX, speed_frame="bjorken", lattice="grid", eos_table=None,
                   hadronize_xml=None, workdir=None, decay_level="base", save_surface=None,
                   smooth_cf=True, isothermal=True, uncorrelated=False, viscous=False,
                   viscous_gpu=False, viscous_xml=None, log=print):
    """Hadronize events of a hydro-evolution file (MUSIC's or an FNO prediction) into
    ``out_path`` (an existing file is refused).  ``path`` may also be an evolution object:
    an :class:`~pyfnohydro3d.evolution.EvolutionFile` or a
    :class:`~pyfnohydro3d.live.LiveFnoEvolution` (the FNO run live, no prediction file).

    ``events``: source rows (default all); ``oversample``: iSS samples per event;
    ``seed``: the base seed (per event: ``pyglacier.hadronizer.unit_seed`` with the
    production's ``prod_seed``); ``T_sw``: the switching temperature [GeV];
    ``w_max``/``speed_frame``/``lattice``: as :meth:`PyFnoHydro3d.load` and ``surface``;
    ``hadronize_xml``: default the production's ``config/hadronize.xml``;
    ``save_surface``: a directory to also write each surface to (debugging);
    ``smooth_cf``: also the noise-free Cooper-Frye spectra and flow vectors of each surface
    (:func:`pyfnohydro3d.smooth.flow_vectors`, |y| < 0.5, n = 2, 3, 4), written at the end to
    ``<out stem>_smoothcf.npz``.  ``isothermal`` (default): every surface cell at the isotherm's
    e, P and T (:meth:`PyFnoHydro3d.surface`), recorded as ``surface_isothermal``.
    ``uncorrelated``: iSS's conventional sampling instead of hadronize.xml's (correlated since
    2026-12); the file records the mode as ``iss_sampling``.
    ``viscous`` (opt-in): pi^{mu nu} and Pi rebuilt from each evolution
    (:mod:`pyfnohydro3d.viscous`), so iSS applies delta f, with the transport parameters of
    ``viscous_xml`` (a jetscape XML with MUSIC's block) or else of the file's
    ``prod_user_xml`` or else of the AuAu_0_10_v1 string stage; ``viscous_gpu``: on the GPU
    (implies ``viscous``).  The file records ``surface_ideal`` and, when rebuilt, ``viscous``
    (method, parameters, their origin) and per unit ``seconds_viscous`` and ``viscous_gpu``.
    The smooth Cooper-Frye pass stays ideal.  Returns ``out_path``."""
    from pyglacier import hadronizer as hz
    from pyglacier import paths as gpaths
    from pyglacier import pyjetscape_core as core
    from pyglacier.workdir import _absolute_parent_paths

    out_path = Path(out_path).resolve()
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists")
    evo = path if hasattr(path, "iter_events") else EvolutionFile(path)
    path = evo.path
    eos = HotQcdEos.from_attrs(evo.attrs, eos_table=eos_table)
    visc = visc_attr = None
    if viscous or viscous_gpu:
        from .viscous import describe, transport_params
        vparams, vorigin = transport_params(evo.attrs, viscous_xml)
        visc = {"params": vparams, "gpu": bool(viscous_gpu)}
        visc_attr = describe(vparams, vorigin, viscous_gpu)
    rows = list(range(evo.nevents)) if events is None else [int(e) for e in events]
    xscape, build = str(gpaths.xscape_root()), str(gpaths.build_dir())
    hadronize_xml = hadronize_xml or str(gpaths.production_dir() / "config" / "hadronize.xml")
    workdir = Path(workdir or out_path.parent / f"work_{out_path.stem}").resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    music_input = music_input_text(eos.eos_id, bulk=visc is not None)
    (workdir / "music_input").write_text(music_input)

    # the job XML: the production's hadronize.xml with this run's iSS paths, seed, count
    tree = ET.parse(hadronize_xml)
    root = tree.getroot()
    hz.configure_hadronize_xml(root, xscape=xscape, seed=seed, n_events=len(rows),
                               oversample=oversample, keep_primaries=0)
    sampling = iss_sampling(root, uncorrelated=uncorrelated)
    if decay_level == "base":
        hz.set_base_level(root)
    job_xml, main_xml = workdir / "hadronize_job.xml", workdir / "jetscape_main.xml"
    tree.write(job_xml)
    _absolute_parent_paths(str(gpaths.main_xml()), str(main_xml), build)
    decay_attrs = hz.iss_decay_attrs(core, eos.eos_id, root, xscape)

    prod_seed = evo.attrs.get("prod_seed")
    prod = int(prod_seed) if prod_seed is not None else hz.uuid_key(Path(path).name)
    common = {
        "source": Path(path).name, "source_hydro": evo.label,
        "evolution_source": evo.evolution_source,
        "hadronize_xml": ET.tostring(root, encoding="unicode"), "base_seed": int(seed),
        "seed_scheme": "prod_seed", "prod_seed_key": int(prod), "music_input": music_input,
        "eos": str(eos.eos_id), "eos_table": eos.path, "T_sw": float(T_sw),
        "speed_limit": f"{speed_frame}:{w_max}", "surface_lattice": str(lattice),
        "surface_isothermal": bool(isothermal),
        "surface_ideal": visc is None, "pyfnohydro3d": _version(), "iss_sampling": sampling,
        **({"viscous": visc_attr} if visc is not None else {}),
        **hz.tag_attrs(TAG, core, decay_attrs, decay_level=decay_level)}
    for k in ("fno_info", "fno_batch_size", "source_file", "prod_campaign", "system"):
        if k in evo.attrs:
            v = evo.attrs[k]
            common[f"evolution_{k}"] = v.decode() if isinstance(v, bytes) else v

    smooth, smooth_path = [], out_path.with_name(out_path.stem + "_smoothcf.npz")
    if smooth_cf and smooth_path.exists():
        raise FileExistsError(f"{smooth_path} exists")
    cwd = os.getcwd()
    os.chdir(workdir)                     # iSS reads music_input from its working path "."
    h = None
    try:
        jetscape = core.JetScapePerEvent()      # reads the XML; no framework events
        jetscape.SetXMLMainFileName(str(main_xml))
        jetscape.SetXMLUserFileName(str(job_xml))
        jetscape.Init()
        iss = core.create_module("iSS")
        iss.Init()
        h = hz.Hadronizer(core, iss=iss, base_seed=seed, prod=prod)
        h.open(TAG, str(out_path), n_samples=int(oversample), attrs=common)
        hydro = PyFnoHydro3d()
        log(f"{evo}\n  {eos}; iSS oversample {oversample}, T_sw {T_sw:g} GeV, decays: "
            f"{decay_attrs['iss_decays']}\n  surface: "
            + ("ideal" if visc is None else
               f"viscous terms rebuilt from the evolution{' on the GPU' if viscous_gpu else ''}"
               f" (parameters from {vorigin})") + f"\n  -> {out_path}")
        for e, ev, t_evo in evo.iter_events(rows):
            t0 = time.time()
            load = hydro.load(ev, evo.grid, eos, w_max=w_max, frame=speed_frame)
            surf = hydro.surface(T_sw, lattice=lattice, isothermal=isothermal, viscous=visc)
            vunit = ({} if visc is None else
                     {"seconds_viscous": round(hydro.surface_info["seconds_viscous"], 3),
                      "viscous_gpu": int(hydro.surface_info["viscous_backend"] == "gpu")})
            summ = surface_summary(surf, ev, evo.grid, eos, T_sw)
            if save_surface:
                Path(save_surface).mkdir(parents=True, exist_ok=True)
                np.save(Path(save_surface) / f"{Path(path).stem}_ev{e}_surface.npy", surf)
            t1 = time.time()
            had, used, t_iss = sample_unit(
                h, TAG, e, surf, h.seed(TAG, e), int(oversample), event=e,
                clipped_cells=load["clipped_cells"],
                clipped_cells_matter=load["clipped_cells_matter"],
                seconds_evolution=round(t_evo, 3), seconds_surface=round(t1 - t0, 3),
                **vunit, **{k: summ[k] for k in UNIT_KEYS})
            n = 0 if had is None else int(np.sum(had["sample_counts"]))
            log(f"  event {e}: {summ['cells']} cells (energy ratio "
                f"{summ['energy_ratio']:.3f}), {n / max(int(oversample), 1):.0f} hadrons per "
                f"sample; evolution {t_evo:.1f} s, surface {t1 - t0:.1f} s, iSS {t_iss:.1f} s")
            if smooth_cf:
                t2 = time.time()
                fv = flow_vectors(surf, orders=SMOOTH_ORDERS)
                smooth.append(fv)
                log(f"    smooth Cooper-Frye {time.time() - t2:.1f} s ({fv['backend']})")
            del ev, surf
        h.close(complete=True)
        h = None
        if smooth_cf and smooth:
            np.savez(smooth_path, events=np.asarray(rows), pt=smooth[0]["pt"],
                     species=np.asarray(smooth[0]["species"]),
                     spectra=np.stack([f["spectra"] for f in smooth]),
                     **{f"V{n}": np.stack([f["V"][n] for f in smooth]) for n in SMOOTH_ORDERS},
                     info=json.dumps({"source": Path(path).name, "y_half": 0.5, "eta_cut": 3.0,
                                      "T_sw": float(T_sw), "speed_limit": f"{speed_frame}:{w_max}",
                                      "backend": smooth[0]["backend"],
                                      "what": "smooth Cooper-Frye: direct pi+, K+, p, Boltzmann, "
                                              "ideal; V_n = int dphi e^{i n phi} dN/(dy pT dpT dphi)"}))
    finally:
        if h is not None:
            h.close(complete=False)
        os.chdir(cwd)
    return out_path
