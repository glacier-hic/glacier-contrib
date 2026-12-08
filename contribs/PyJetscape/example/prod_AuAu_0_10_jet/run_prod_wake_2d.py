#!/usr/bin/env python3
"""
example/prod_AuAu_0_10_jet/run_prod_wake_2d.py

The jet's medium response in 2+1D hydro with an eta response: the moment legs of the plan
"the liquefier wake in 2+1D hydro with an eta response" (docs/Plans/PLAN_wake_2d.md).

The medium is the 2D chain of config/AuAu_SIMS_2d_AA22_v2.xml: TRENTo, free streaming,
boost-invariant 2+1D MUSIC (MUSIC_1, the background, which Matter + LBT read), and the AA22
hard part.  X-SCAPE's ISR module and the extra hard scatterings are not used (the 2D route;
the first needs 3dMCGlauber and 3+1D hydro).  The CausalLiquefier runs in its 2D mode: each
droplet deposits its kernel integrated over eta_s, per unit eta_s.  After the energy loss
every event runs 2+1D jet legs, each with the background's initial state plus the droplets
weighted by a power of u = eta_d - eta_c (eta_c: the energy-weighted mean rapidity of the
event's droplets):

    leg      MUSIC    droplet weight            hadron file tag     gives
    A        MUSIC_2  1                         bulk_jet            M0 = A - bg
    B+       MUSIC_3  u where u > 0             bulk_jet_m1p        M1 = B+ - B-
    B-       MUSIC_4  -u where u < 0            bulk_jet_m1m
    C        MUSIC_5  u^2                       bulk_jet_m2         M2 = (C - bg) + sigma_r^2 M0
    (--moments 3: D+ / D- with u^3 / (-u)^3 on one side each, bulk_jet_m3p / bulk_jet_m3m)

In linear response M0 and M1 are the exact eta_s moments of the 3D wake about eta_c; M2 needs
the longitudinal response width sigma_r (calibrated on 3D).  jetscape.wake2d rebuilds the
eta_s distribution from them with one Gram-Charlier basis per event and gives each hadron its
weight w(eta_s), eta_s = atanh(z / t) of its production point.

One call = one job = one seed:

    <stem>_hadrons_bulk_bg.h5        iSS on MUSIC_1's surface, unit = background (bg_unit)
    <stem>_hadrons_bulk_jet.h5       iSS on leg A, unit = event; units/: eta_c, eta_var
                                     (energy-weighted variance of the droplets' eta_d),
                                     n_droplets, e_droplets, bg_unit, pthat, ...
    <stem>_hadrons_bulk_jet_m1p.h5   leg B+ (the same units/)
    <stem>_hadrons_bulk_jet_m1m.h5   leg B-
    <stem>_hadrons_bulk_jet_m2.h5    leg C
    <stem>_hadrons_jet_frag.h5       Colorless on the final partons (unweighted), unit = event
    <stem>.json, <stem>.xml          the summary and the job XML that ran

iSS samples each boost-invariant surface in |y| < Y + 2 (hydro_mode 1, --y-window Y, default
1.5) and the files keep |eta| < Y; the decay products start at their primary's production
point (<decay_vertex_at_production>), so atanh(z / t) is the emitting cell's eta_s for every
hadron.  --correlated (recommended): iSS's correlated sampling with the background's seed for
every leg, so sample k of a leg and sample k of its background give the same hadrons where
their surfaces agree, and the weighted differences are far less noisy.

    conda activate js_fno
    python run_prod_wake_2d.py --events 2 --seed 1 --dry-run
    python run_prod_wake_2d.py --events 10 --seed 1 --pthat-bins 20-30,30-40 --jets-per-bin 5 \\
        --correlated --oversample 5 --fs-gpu
    python run_prod_wake_2d.py --events 4 --seed 1 --hard pgun --pgun-pt 60 --pgun-y 1 --pgun-id 21
    python run_prod_wake_2d.py --events 4 --seed 1 --hard pgun-dijet --pgun-pt 100 \\
        --pgun-id 21 --pgun2-dy -1.25         # a gluon pair, y 0 and -1.25

Needs X-SCAPE with the liquefier's 2D mode and the per-leg droplet weights
(XSCAPE_LIQUEFIER_DROPLET_WEIGHT, MpiMusic.set_droplet_weight) and iSS with
decay_vertex_at_production: js-contrib later than 1.7 and X-SCAPE contrib from e2776513 on
(X-SCAPE #202).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import socket
import sys
import time
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))

# One OpenBLAS thread per job unless set otherwise (before numpy is first imported) and
# PyJetscape/python first on sys.path: what loading ../prod_AuAu_0_10/run_prod.py did until
# GLACIER step 4(c).  The drivers' shared code is the package jetscape.prod.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "python"))
from jetscape import prod as jsprod, workdir as jswd  # noqa: E402,F401
from jetscape.prod import (bulk as jsbulk, hadronization as jshad, hard as jshard,  # noqa: E402,F401
                           options as jsopt, xmledit as jsxml)
#: the examples' config/ (user XMLs, hadronize.xml, grid YAMLs)
CONFIG = os.path.join(os.path.dirname(HERE), "config")

USER_XML = os.path.join(CONFIG, "AuAu_SIMS_2d_AA22_v2.xml")
BG_ID = "MUSIC_1"

#: (droplet weight, hadron file tag, MUSIC id) of the jet legs, per --moments
LEGS = {
    2: (("1", "bulk_jet"), ("eta+", "bulk_jet_m1p"), ("eta-", "bulk_jet_m1m"),
        ("eta2", "bulk_jet_m2")),
    3: (("1", "bulk_jet"), ("eta+", "bulk_jet_m1p"), ("eta-", "bulk_jet_m1m"),
        ("eta2", "bulk_jet_m2"), ("eta3+", "bulk_jet_m3p"), ("eta3-", "bulk_jet_m3m")),
}

#: user-XML blocks dropped: hadronization runs here, outside the task list
DROP = ("JetHadronization", "SoftParticlization", "Afterburner")


def legs_of(a):
    """[(MUSIC id, droplet weight, tag)] of this job's jet legs (--m2 both: leg C twice, the
    second with the solver, bulk_jet_m2s)."""
    legs = list(LEGS[a.moments]) + ([("eta2", "bulk_jet_m2s")] if a.m2 == "both" else [])
    return [(f"MUSIC_{k + 2}", w, tag) for k, (w, tag) in enumerate(legs)]


def solver_tag(a):
    """The tag of the leg that runs the second-moment solver (None: none)."""
    return {"solver": "bulk_jet_m2", "both": "bulk_jet_m2s"}.get(a.m2)


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--events", type=int, default=10, help="jet events in this job (default 10)")
    p.add_argument("--reuse", type=int, default=1,
                   help="jet events per background (setReuseHydro); the jet legs run every event")
    p.add_argument("--outdir", default=os.path.join(HERE, "out_wake_2d"),
                   help="output directory (default: ./out_wake_2d next to this script)")
    p.add_argument("--out", default=None,
                   help="output stem name (default: wake_2d[_<campaign>]_seed<NNNN>.h5)")
    p.add_argument("--build", default=jsprod.BUILD,
                   help="X-SCAPE build tree (default: $JETSCAPE_BUILD, else build_gpu)")
    p.add_argument("--main-xml", default=jsprod.MAIN_XML, dest="main_xml")
    p.add_argument("--user-xml", default=USER_XML, dest="user_xml",
                   help="2+1D user XML: <IS> with grid_max_z 0, <Hard><PythiaGun>, the first "
                        "<Hydro><MUSIC> (the background), <Eloss>, <Liquefier><CausalLiquefier> "
                        "(default ../config/AuAu_SIMS_2d_AA22_v2.xml)")
    p.add_argument("--xml-set", action="append", default=[], dest="xml_set", metavar="PATH=VALUE",
                   help="set an element of the user XML first (path below <jetscape>); repeatable")
    m = p.add_argument_group("moment legs")
    m.add_argument("--moments", type=int, choices=(2, 3), default=2,
                   help="highest eta moment: 2 = legs A, B+, B-, C (default); 3 adds D+ and D-")
    m.add_argument("--m2", choices=("calibrated", "solver", "both"), default="calibrated",
                   help="the second moment: 'calibrated' (default) M2 = (C - bg) + sigma_r^2 M0, "
                        "sigma_r the hydro's longitudinal spreading, calibrated on 3D; 'solver' "
                        "leg C carries X-SCAPE's second-moment solver (linearized eta-momentum "
                        "transport on the 2D background), M2 = C - bg; leg A then stores its "
                        "evolution; 'both': leg C twice, calibrated (bulk_jet_m2) and with the "
                        "solver (bulk_jet_m2s), for paired comparisons")
    m.add_argument("--kernel-moments", action=argparse.BooleanOptionalAction, default=True,
                   dest="kernel_moments",
                   help="(default: on) legs C, D+/-: the exact eta-moments of each droplet's "
                        "source, its kernel's own eta width included")
    m.add_argument("--eta-c", default="event", dest="eta_c", metavar="event|ETA",
                   help="the centre of the weights: 'event' (the energy-weighted mean rapidity "
                        "of the event's droplets, default) or a number")
    g = p.add_argument_group("hard process")
    g.add_argument("--hard", choices=("pythia", "pgun", "pgun-dijet"), default="pythia",
                   help="PythiaGun with the XML's settings (default; production) or a particle "
                        "gun (validation against 3D)")
    g.add_argument("--pthat-min", type=float, default=None, dest="pthat_min")
    g.add_argument("--pthat-max", type=float, default=None, dest="pthat_max")
    g.add_argument("--pthat-bins", default=None, dest="pthat_bins",
                   help="PythiaGun pTHat windows, e.g. 20-30,30-40 [GeV]: event i uses window "
                        "i mod K; one background serves K x --jets-per-bin events (sets --reuse)")
    g.add_argument("--jets-per-bin", type=int, default=1, dest="jets_per_bin",
                   help="with --pthat-bins: jet events per window and background (default 1)")
    g.add_argument("--parton-ymax", type=float, default=None, dest="parton_ymax")
    g.add_argument("--parton-y-mode", choices=("leading", "both", "any"), default="leading",
                   dest="parton_y_mode")
    g.add_argument("--trigger", choices=("none", "Z"), default=None)
    g.add_argument("--trigger-ymax", type=float, default=None, dest="trigger_ymax", metavar="Y")
    g.add_argument("--lepton-ptmin", type=float, default=None, dest="lepton_ptmin")
    g.add_argument("--lepton-etamax", type=float, default=None, dest="lepton_etamax")
    g.add_argument("--pgun-pt", type=float, default=60.0, dest="pgun_pt")
    g.add_argument("--pgun-y", type=float, default=None, dest="pgun_y")
    g.add_argument("--pgun-phi", type=jshard.phi_arg, default=None, dest="pgun_phi")
    g.add_argument("--pgun-id", type=int, default=None, dest="pgun_id")
    g.add_argument("--pgun2-id", default=None, dest="pgun2_id", type=jshard.recoil_id)
    g.add_argument("--pgun2-pt", type=float, default=None, dest="pgun2_pt")
    g.add_argument("--pgun2-xj", type=float, default=None, dest="pgun2_xj")
    g.add_argument("--pgun2-dy", type=float, default=None, dest="pgun2_dy")
    g.add_argument("--pgun-fire", choices=("both", "first", "second"), default=None,
                   dest="pgun_fire")
    f = p.add_argument_group("free streaming")
    f.add_argument("--fs-gpu", action="store_true", dest="fs_gpu",
                   help="free streaming's streaming and stress tensor on the GPU")
    f.add_argument("--fs-dim-phip", type=int, default=None, dest="fs_dim_phip", metavar="N")
    f.add_argument("--fs-ntau", type=int, default=None, dest="fs_ntau", metavar="N")
    h = p.add_argument_group("hadrons")
    h.add_argument("--hadronize-xml", default=os.path.join(CONFIG, jshad.HADRONIZE_XML_NAME), dest="hadronize_xml",
                   help="<SoftParticlization><iSS> and <JetHadronization> (default "
                        "../config/hadronize.xml)")
    h.add_argument("--hadronize-seed", type=int, default=1, dest="hadronize_seed")
    h.add_argument("--oversample", type=int, default=1,
                   help="iSS samples per leg and event, and per background (default 1)")
    h.add_argument("--correlated", action="store_true",
                   help="iSS's correlated sampling, every leg with its background's seed: "
                        "sample k of a leg pairs with sample k of the background")
    h.add_argument("--n-frag", type=int, default=1, dest="n_frag")
    h.add_argument("--y-window", type=float, default=1.5, dest="y_window", metavar="Y",
                   help="the hadron files hold complete boost-invariant events at |eta| < Y "
                        f"(iSS samples |y| < Y + {jsbulk.BULK_2D_Y_MARGIN:g}); default 1.5")
    h.add_argument("--hadron-keep-bits-p", type=int, default=None, dest="hadron_keep_bits_p")
    h.add_argument("--hadron-keep-bits-x", type=int, default=None, dest="hadron_keep_bits_x")
    h.add_argument("--charged", action="store_true")
    from jetscape import hadronizer as hz
    hz.add_decay_level_option(h)
    jswd.add_file_uuid_arg(h)
    h.add_argument("--write-surfaces", action="store_true", dest="write_surfaces",
                   help="also <stem>_surfaces.h5: every leg's and background's freeze-out "
                        "surface and the event's droplets, eta_c and eta_var, for the noise-free "
                        "fold (wake_2d_smooth.py) and the 3D replay (liquefier_in_2d/ref3d.py)")
    h.add_argument("--write-fields", default=None, dest="write_fields", metavar="TAU,TAU,...",
                   help="with --write-surfaces: also the background's and every leg's e, vx, vy "
                        "at these tau [fm/c] (the nearest stored frames; the legs store their "
                        "evolution), for the fluid-level comparison with 3D")
    p.add_argument("--dry-run", action="store_true", dest="dry_run")
    jswd.add_seed_args(p, "Pythia, the initial state, MUSIC, Matter, LBT")
    jswd.add_workdir_args(p)
    return p.parse_args(argv)


def check_args(a) -> None:
    problems = jswd.seed_args_problems(a)
    a.pgun_grid, a.pgun_points, a.pgun_per_point = None, None, 1
    a.extra_hard = False
    if a.events < 1 or a.reuse < 1 or a.oversample < 1 or a.n_frag < 1:
        problems.append("--events, --reuse, --oversample and --n-frag must be >= 1")
    elif a.events % a.reuse:
        problems.append(f"--events {a.events} is not a multiple of --reuse {a.reuse}")
    if not a.y_window > 0:
        problems.append("--y-window must be > 0")
    # --decay-level base: no --charged (no note for --y-window: the files hold complete
    # boost-invariant events at |eta| < Y, iSS samples a margin beyond it)
    from jetscape import hadronizer as hz
    hz.check_decay_level_args("run_prod_wake_2d.py", a.decay_level, charged=a.charged)
    if a.eta_c != "event":
        try:
            float(a.eta_c)
        except ValueError:
            problems.append(f"--eta-c is 'event' or a number, not {a.eta_c!r}")
    for k in ("hadron_keep_bits_p", "hadron_keep_bits_x"):
        v = getattr(a, k)
        if v is not None and not 1 <= v <= 23:
            problems.append(f"--{k.replace('_', '-')} must be 1..23")
    for s in a.xml_set:
        if "=" not in s:
            problems.append(f"--xml-set {s!r}: need PATH=VALUE")
    if a.write_fields:
        try:
            a.field_taus = [float(v) for v in a.write_fields.split(",") if v.strip()]
        except ValueError:
            problems.append(f"--write-fields takes TAU,TAU,..., got {a.write_fields!r}")
        if not a.write_surfaces:
            problems.append("--write-fields goes with --write-surfaces")
    try:
        if a.hard == "pythia":
            jshard.check_pthat_bins(a)      # sets --reuse = windows x --jets-per-bin
            jshard.check_parton_ycut(a)
            jshard.check_trigger(a)
        else:
            a.pthat_windows = None
            if a.pthat_bins or a.parton_ymax is not None or a.trigger not in (None, "none"):
                raise ValueError("--pthat-bins / --parton-ymax / --trigger go with --hard pythia")
            jshard.check_pgun(a)
    except ValueError as exc:
        problems.append(str(exc))
    if problems:
        sys.exit("run_prod_wake_2d.py: cannot start:\n  " + "\n  ".join(problems))


def job_xml(a, stem: str):
    """The job XML: the user XML's medium, energy loss and liquefier, its first MUSIC as the
    background (surface for iSS), one 2D jet leg per moment weight -> (path, eCM, root)."""
    root = copy.deepcopy(ET.parse(a.user_xml).getroot())
    # the first <Hydro><MUSIC> block only (the background), before --xml-set: Hydro/MUSIC/...
    # then names it; the jet legs are made below
    first = [h for h in root.findall("Hydro") if h.find("MUSIC") is not None][:1]
    for h in root.findall("Hydro"):
        if first and h is not first[0]:
            root.remove(h)
    problems, xml_set_applied = jsxml.apply_xml_set(root, a.xml_set)
    if (root.findtext("IS/grid_max_z") or "").strip() not in ("0", "0.0"):
        problems.append("the moment legs are 2+1D: <IS><grid_max_z> must be 0 (TRENTo + free "
                        "streaming, e.g. config/AuAu_SIMS_2d_AA22_v2.xml)")
    fs = root.find("Preequilibrium/FreestreamMilne")
    if fs is not None:
        if a.fs_gpu:
            jsxml.set_value(fs, "gpu", 1)
        if a.fs_dim_phip is not None:
            jsxml.set_value(fs, "dim_phip", a.fs_dim_phip)
        if a.fs_ntau is not None:
            jsxml.set_value(fs, "ntau", a.fs_ntau)
    elif a.fs_gpu or a.fs_dim_phip is not None or a.fs_ntau is not None:
        problems.append("--fs-* need <Preequilibrium><FreestreamMilne>")
    for tag in DROP:
        for node in root.findall(tag):
            root.remove(node)

    # the hard process: exactly one block
    hard = root.find("Hard")
    pg_t = None if hard is None else hard.find("PythiaGun")
    if hard is None:
        problems.append("need <Hard>")
    else:
        for child in list(hard):
            hard.remove(child)
    ecm = None
    if a.hard == "pythia" and hard is not None:
        if pg_t is None:
            problems.append("need <Hard><PythiaGun>")
        else:
            xh = pg_t.find("extraHard")
            if xh is not None:
                if (xh.findtext("on") or "0").strip() not in ("0", ""):
                    print("run_prod_wake_2d.py: the user XML switches the extra hard "
                          "scatterings on; this driver runs without them (the 2D route)",
                          file=sys.stderr)
                pg_t.remove(xh)
            hard.append(pg_t)
            problems += jshard.configure_pythia_gun(a, pg_t)
            ecm = float(jsxml.text(pg_t, "eCM"))
    elif hard is not None:
        a.trigger_kind, a.min_partons = "none", None
        block = "PGunDiJet" if a.hard == "pgun-dijet" else "PGun"
        pgun = ET.SubElement(hard, block)
        jsxml.set_value(pgun, "name", block)
        jsxml.set_value(pgun, "pT", a.pgun_pt)
        for tag, v in (("rapidity", a.pgun_y), ("phi", a.pgun_phi), ("parID", a.pgun_id)):
            if v is not None:
                jsxml.set_value(pgun, tag, v)
        if a.hard == "pgun-dijet":
            rec = ET.SubElement(pgun, "recoil")
            jsxml.set_value(rec, "parID", "auto" if a.pgun2_id is None else a.pgun2_id)
            for tag, v in (("pT", a.pgun2_pt), ("xJ", a.pgun2_xj), ("dy", a.pgun2_dy)):
                if v is not None:
                    jsxml.set_value(rec, tag, v)
            jsxml.set_value(pgun, "fire", a.pgun_fire or "both")
        if pg_t is not None and pg_t.find("eCM") is not None:
            ecm = float(jsxml.text(pg_t, "eCM"))

    # the background (MUSIC_1): Matter and LBT read it, iSS samples its surface
    hydros = root.findall("Hydro")
    musics = [h for h in hydros if h.find("MUSIC") is not None]
    if not musics:
        problems.append("need a <Hydro><MUSIC> block (the background)")
    for h in hydros:
        root.remove(h)
    eloss = root.find("Eloss")
    if eloss is None or eloss.find("Matter") is None:
        problems.append("need <Eloss><Matter> (and usually <Lbt>)")
    liq = root.find("Liquefier/CausalLiquefier")
    if liq is None:
        problems.append("need <Liquefier><CausalLiquefier>")
    else:
        frame = (liq.findtext("frame") or "bjorken").strip()
        if frame != "bjorken":
            problems.append(f"<CausalLiquefier><frame> is {frame}: the 2D mode needs the "
                            "Bjorken frame")
    if problems:
        sys.exit(f"run_prod_wake_2d.py: {a.user_xml}:\n  " + "\n  ".join(problems))
    bg = musics[0]
    jsxml.set_value(bg, "AddLiquefier", "false")
    mb = bg.find("MUSIC")
    jsxml.set_text(mb, "name", BG_ID)
    jsxml.set_value(mb, "output_evolution_to_memory", 1)
    jsxml.set_value(mb, "dump_hydro_only", 0)
    jsxml.set_value(mb, "freeze_out_surface", 1)
    jsxml.set_value(mb, "skip_surface", 0)
    jsxml.set_value(mb, "surface_in_memory", 1)
    for tag in ("restart_from", "checkpoint_tau", "droplet_weight", "droplet_weight_eta_c"):
        if mb.find(tag) is not None:
            mb.remove(mb.find(tag))
    jsxml.set_value(eloss, "AddLiquefier", "true")
    for mod in ("Matter", "Lbt"):
        if eloss.find(mod) is not None:
            jsxml.set_value(eloss.find(mod), "in_vac", 0)
    # the hydro blocks: the background before <Eloss>, the jet legs after it
    pos = list(root).index(eloss)
    root.insert(pos, bg)
    for k, (mid, weight, tag) in enumerate(legs_of(a)):
        hy = ET.Element("Hydro")
        jsxml.set_value(hy, "AddLiquefier", "true")
        mu = ET.SubElement(hy, "MUSIC")
        jsxml.set_text(mu, "name", mid)
        jsxml.set_value(mu, "dump_hydro_only", 1)       # nothing to the framework
        jsxml.set_value(mu, "store_evolution", 0)       # only the surface is needed
        jsxml.set_value(mu, "freeze_out_surface", 1)
        jsxml.set_value(mu, "skip_surface", 0)
        jsxml.set_text(mu, "droplet_weight", weight)
        jsxml.set_text(mu, "droplet_weight_eta_c", a.eta_c)
        jsxml.set_value(mu, "droplet_weight_kernel_moments", int(a.kernel_moments))
        if (a.m2 != "calibrated" and weight == "1") or a.write_fields:
            jsxml.set_value(mu, "store_evolution", 1)       # the solver reads leg A's frames
        if tag == solver_tag(a):
            jsxml.set_text(mu, "eta_moment_leg", "MUSIC_2")
            jsxml.set_text(mu, "eta_moment_background", BG_ID)
        root.insert(pos + 2 + k, hy)
    jsxml.set_value(root, "nEvents", a.events)
    jsxml.set_value(root, "setReuseHydro", "true" if a.reuse > 1 else "false")
    jsxml.set_value(root, "nReuseHydro", a.reuse)
    rnd = root.find("Random") if root.find("Random") is not None else ET.SubElement(root, "Random")
    jsxml.set_value(rnd, "seed", a.seed)
    # --xml-set values the driver overwrote or removed: refused (on the job XML with the
    # background as its only <Hydro>, the block a Hydro/... setting names)
    view = copy.deepcopy(root)
    for h in view.findall("Hydro")[1:]:
        view.remove(h)
    bad = jsxml.check_xml_set(view, xml_set_applied)
    if bad:
        sys.exit(f"run_prod_wake_2d.py: {a.user_xml}:\n  " + "\n  ".join(bad))
    path = stem + ".xml"
    ET.ElementTree(root).write(path)
    if ecm is None:
        tr = root.find("IS/Trento/PhysicsInputs")
        ecm = float(tr.get("sqrts")) if tr is not None and tr.get("sqrts") else float("nan")
    return path, ecm, root


def hadronize_blocks(a, ecm):
    """--hadronize-xml with this job's iSS settings (boost-invariant window, decay vertex at
    production, correlated sampling) -> (its text, the <jetscape> document of the two blocks
    the modules read)."""
    from jetscape import hadronizer as hz

    root = ET.parse(a.hadronize_xml).getroot()
    soft, had = root.find("SoftParticlization"), root.find("JetHadronization")
    if soft is None or soft.find("iSS") is None or had is None:
        sys.exit(f"run_prod_wake_2d.py: {a.hadronize_xml} needs <SoftParticlization><iSS> and "
                 "<JetHadronization>")
    try:
        hz.configure_hadronize_xml(root, xscape=jsprod.XSCAPE, seed=a.hadronize_seed, n_events=1,
                                   oversample=a.oversample, keep_primaries=0,
                                   correlated=a.correlated)
    except ValueError as err:
        sys.exit(f"run_prod_wake_2d.py: {err}")
    iss = soft.find("iSS")
    a.y_sampled = a.y_window + jsbulk.BULK_2D_Y_MARGIN
    jsxml.set_value(iss, "hydro_mode", 1)               # boost invariant: y uniform in [y_LB, y_RB]
    jsxml.set_value(iss, "y_LB", -a.y_sampled)
    jsxml.set_value(iss, "y_RB", a.y_sampled)
    jsxml.set_value(iss, "decay_vertex_at_production", 1)
    if ecm == ecm:
        hz.set_hadronization_ecm(root, ecm)
    try:
        hz.apply_decay_level(root, a.decay_level)
    except ValueError as err:
        sys.exit(f"run_prod_wake_2d.py: {err}")
    blocks = ("<jetscape>" + ET.tostring(soft, encoding="unicode")
              + ET.tostring(had, encoding="unicode") + "</jetscape>")
    return ET.tostring(root, encoding="unicode"), blocks


class SurfaceFile:
    """--write-surfaces: <stem>_surfaces.h5, per tag a ragged (N, 32) cell table (one unit
    per event, the background's per background) and events/ (eta_c, eta_var, bg_unit, ...)."""

    def __init__(self, path, tags, attrs):
        import h5py
        from jetscape.particlize_h5 import SURFACE_COLUMNS

        self.f = h5py.File(path, "w")
        for k, v in attrs.items():
            self.f.attrs[k] = v
        self.f.attrs["surface_columns"] = ",".join(SURFACE_COLUMNS)
        for t in tags:
            g = self.f.create_group(f"surface/{t}")
            g.create_dataset("cells", shape=(0, 32), maxshape=(None, 32), dtype="f4",
                             chunks=(65536, 32), compression="gzip", compression_opts=1)
            g.create_dataset("offsets", data=[0], maxshape=(None,), dtype="i8")
        self.events = {}

    def add(self, tag, cells):
        import numpy as np

        g = self.f[f"surface/{tag}"]
        c = np.asarray(cells, dtype=np.float32).reshape(-1, 32)
        n0 = g["cells"].shape[0]
        g["cells"].resize((n0 + len(c), 32))
        g["cells"][n0:] = c
        off = g["offsets"]
        off.resize((len(off) + 1,))
        off[-1] = n0 + len(c)

    def ragged(self, group, rows, width):
        """Append one unit of (N, width) rows to group/{data, offsets}."""
        import numpy as np

        if group not in self.f:
            g = self.f.create_group(group)
            g.create_dataset("data", shape=(0, width), maxshape=(None, width), dtype="f8",
                             chunks=(4096, width))
            g.create_dataset("offsets", data=[0], maxshape=(None,), dtype="i8")
        g = self.f[group]
        r = np.asarray(rows, dtype=np.float64).reshape(-1, width)
        n0 = g["data"].shape[0]
        g["data"].resize((n0 + len(r), width))
        g["data"][n0:] = r
        g["offsets"].resize((len(g["offsets"]) + 1,))
        g["offsets"][-1] = n0 + len(r)

    def fields(self, tag, frames, taus):
        """One event's (n_tau, nx, ny, 3) e, vx, vy of tag at taus."""
        import numpy as np

        name = f"fields/{tag}"
        a = np.asarray(frames, dtype=np.float32)[None]
        if name not in self.f:
            self.f.create_dataset(name, data=a, maxshape=(None,) + a.shape[1:],
                                  chunks=(1,) + a.shape[1:], compression="gzip",
                                  compression_opts=1)
            self.f["fields"].attrs["tau"] = np.asarray(taus, dtype=np.float64)
        else:
            d = self.f[name]
            d.resize((d.shape[0] + 1,) + d.shape[1:])
            d[-1] = a[0]

    def event(self, row):
        for k, v in row.items():
            self.events.setdefault(k, []).append(v)

    def close(self, complete):
        import numpy as np

        for k, v in self.events.items():
            try:
                self.f.create_dataset(f"events/{k}", data=np.asarray(v))
            except TypeError:
                pass
        self.f.attrs["complete"] = bool(complete)
        self.f.close()


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    a = parse_args(argv)
    for k in ("build", "outdir", "main_xml", "user_xml", "hadronize_xml"):
        setattr(a, k, os.path.abspath(getattr(a, k)))
    check_args(a)
    os.makedirs(a.outdir, exist_ok=True)
    out_h5 = os.path.join(a.outdir, jswd.output_name(a, "wake_2d"))
    stem = os.path.splitext(out_h5)[0]
    jswd.resolve_seed(a, out_h5, record=not a.dry_run)
    xml, ecm, root = job_xml(a, stem)
    had_text, had_doc = hadronize_blocks(a, ecm)
    system = jsbulk.medium_desc(root, ecm)
    legs = legs_of(a)
    tags = ["bulk_bg"] + [t for _, _, t in legs] + ["jet_frag"]
    outs = {t: f"{stem}_hadrons_{t}.h5" for t in tags}
    file_uuid, uuid_reuse = jswd.resolve_file_uuid(a, list(outs.values()) + [stem + ".json"],
                                                 "run_prod_wake_2d.py")
    if a.hard == "pythia":
        hard_desc = ("PythiaGun pTHat windows " + ", ".join(f"{lo:g}-{hi:g}"
                                                           for lo, hi in a.pthat_windows) + " GeV"
                     if a.pthat_windows else
                     f"PythiaGun pTHat {jsxml.text(root, 'Hard/PythiaGun/pTHatMin')}-"
                     f"{jsxml.text(root, 'Hard/PythiaGun/pTHatMax')} GeV")
        if a.parton_ymax is not None:
            hard_desc += f", partons |y| < {a.parton_ymax:g} ({a.parton_y_mode})"
        if a.trigger_kind != "none":
            hard_desc += f", trigger {jshard.trigger_desc(a)}"
    elif a.hard == "pgun":
        hard_desc = (f"PGun pT {a.pgun_pt:g} GeV, y {a.pgun_y or 0:g}"
                     + (f", parID {a.pgun_id}" if a.pgun_id is not None else ""))
    else:
        hard_desc = (f"PGunDiJet pT {a.pgun_pt:g} GeV, y {a.pgun_y or 0:g}, recoil dy "
                     f"{a.pgun2_dy or 0:g}" + (f", parID {a.pgun_id}" if a.pgun_id else ""))
    if a.hard != "pythia" and a.pgun_phi is not None:
        hard_desc += f", phi {a.pgun_phi}"
    print(f"prod_wake_2d: {a.events} jet event(s), {a.events // a.reuse} background(s) "
          f"(reuse {a.reuse}), seed {a.seed}, {system}, {hard_desc}")
    print(f"  build    {a.build}")
    print(f"  job XML  {xml}")
    print("  legs     " + ", ".join(f"{mid} weight {w} -> {t}" for mid, w, t in legs)
          + f"; eta_c {a.eta_c}; M2 {a.m2}"
          + (", kernel moments exact" if a.kernel_moments else ""))
    print(f"  hadrons  iSS {a.oversample} sample(s) per leg"
          + (", correlated with the background" if a.correlated else "")
          + f", |y| < {a.y_sampled:g} sampled, |eta| < {a.y_window:g} kept, decay products at "
          f"their primary's production point; Colorless {a.n_frag} fragmentation(s), "
          f"eCMforHadronization {ecm:g}")
    for t in tags:
        print(f"  output   {outs[t]}")
    if a.write_surfaces:
        print(f"  output   {stem}_surfaces.h5")
    if a.dry_run:
        return 0

    import numpy as np
    import jetscape as js
    from jetscape import hadronizer as hz
    from jetscape import pyjetscape_core as core
    from jetscape.particlize_h5 import FINAL_PARTON_COLUMNS
    from jetscape.showers import initiators_from_manager

    for cap in ("SOFT_HAS_SAMPLE_CELLS", "HAS_NEXT_TASK_NUMBER"):
        if not getattr(core, cap, False):
            sys.exit(f"run_prod_wake_2d.py: this PyJetscape lacks {cap}")
    if a.m2 != "calibrated" and not hasattr(core.MpiMusic, "set_eta_moment_solver"):
        sys.exit("run_prod_wake_2d.py: --m2 solver needs X-SCAPE's second-moment solver "
                 "(MpiMusic.set_eta_moment_solver)")
    if not hasattr(core.MpiMusic, "set_droplet_weight"):
        sys.exit("run_prod_wake_2d.py: this X-SCAPE has no per-leg droplet weights "
                 "(MpiMusic.set_droplet_weight: X-SCAPE contrib from e2776513 on)")

    provenance = {
        "prod": "PyJetscape/example/prod_AuAu_0_10_jet/run_prod_wake_2d.py",
        **uuid_reuse, **jswd.seed_provenance(a),
        "prod_host": socket.gethostname(), "prod_platform": platform.platform(),
        "prod_build": a.build, "prod_user_xml": open(xml).read(),
        "prod_template_xml": a.user_xml, "prod_xml_set": json.dumps(a.xml_set),
        "prod_hard": hard_desc, "system": system, "reuse": a.reuse,
        "wake_2d": True, "wake_2d_moments": a.moments,
        "wake_2d_legs": json.dumps([[mid, w, t] for mid, w, t in legs]),
        "wake_2d_eta_c": a.eta_c, "wake_2d_m2": a.m2,
        "wake_2d_kernel_moments": bool(a.kernel_moments),
        "bulk_y_window": a.y_window, "bulk_y_sampled": a.y_sampled,
        "decay_vertex_at_production": True,
        "jet": "Matter + LBT, CausalLiquefier 2D mode (eta_s-integrated kernel) into the "
               "weighted 2+1D jet legs",
        **({"pthat_bins": np.asarray(a.pthat_windows, dtype=np.float64)}
           if a.pthat_windows else {}),
    }

    workdir = jswd.job_workdir(a, out_h5)
    main_xml = jswd.enter_workdir(a, workdir, xml)
    print(f"  workdir  {workdir}")
    jetscape = js.JetScapePerEvent()
    jetscape.SetXMLMainFileName(main_xml)
    jetscape.SetXMLUserFileName(xml)
    jetscape.Init()
    tasks = {t.GetId(): t for t in jetscape.GetTaskList()}
    missing = [mid for mid in [BG_ID] + [m for m, _, _ in legs] if mid not in tasks]
    if missing:
        sys.exit(f"run_prod_wake_2d.py: no task(s) {missing} (tasks: {sorted(tasks)})")
    for mid, w, _ in legs:
        if tasks[mid].get_droplet_weight() != w:
            sys.exit(f"run_prod_wake_2d.py: {mid} runs droplet weight "
                     f"{tasks[mid].get_droplet_weight()}, not {w}")
    gun = jshard.open_pthat_bins(a, jetscape) if a.hard == "pythia" else None
    pgun = jshard.open_pgun(a, jetscape)
    mgr = core.JetScapeSignalManager.Instance().GetJetEnergyLossManagerPointer()
    if mgr is None:
        sys.exit("run_prod_wake_2d.py: no JetEnergyLossManager (no <Eloss> task?)")

    # iSS and Colorless outside the task list; the task counter is set back, so the per-shower
    # clones get the random engines they get without them (run_prod_jet.py --hadrons-only)
    n_task = core.next_task_number()
    core.xml_add_user_blocks(had_doc)
    iss = core.create_module("iSS")
    iss.Init()
    colorless = core.create_module("ColorlessHadronization")
    colorless.Init()
    core.set_next_task_number(n_task)
    h = hz.Hadronizer(core, iss=iss, colorless=colorless, base_seed=a.hadronize_seed,
                      prod=hz.uuid_key(file_uuid), common_seeds=a.correlated)
    eos = jsxml.text(root, "Hydro/MUSIC/EOS") or ""
    decay = hz.iss_decay_attrs(core, eos, ET.fromstring(had_text), jsprod.XSCAPE)
    common = {"source": os.path.basename(stem), "source_uuid": file_uuid,
              "hadronize_xml": had_text, "base_seed": a.hadronize_seed, "stored_seeds": False,
              "seed_scheme": "production_file", "hadrons_only": True,
              "music_input": open("music_input").read() if os.path.exists("music_input") else "",
              "legs": json.dumps(["bg"] + [t for _, _, t in legs]), **provenance}
    keep_bits = {"p": a.hadron_keep_bits_p, "x": a.hadron_keep_bits_x}
    for mid, w, t in [(BG_ID, "", "bulk_bg")] + legs:
        try:
            extra = hz.tag_attrs(t, core, decay, common_seeds=a.correlated,
                                 correlated=a.correlated, decay_level=a.decay_level)
        except ValueError as err:
            sys.exit(f"run_prod_wake_2d.py: {err}")
        extra.update(hydro_id=mid, **({"droplet_weight": w} if w else {}))
        h.open(t, outs[t], n_samples=a.oversample, attrs=dict(common, **extra),
               keep_bits=keep_bits, eta_max=a.y_window, charged_only=a.charged, positions=True,
               initiators=t != "bulk_bg", partons=False)
    h.open("jet_frag", outs["jet_frag"], n_samples=a.n_frag,
           attrs=dict(common, x_had="none",
                      **hz.tag_attrs("jet_frag", core, decay, decay_level=a.decay_level)),
           keep_bits=keep_bits, eta_max=a.y_window, charged_only=a.charged, positions=True,
           initiators=True, partons=True)

    sfile = (SurfaceFile(stem + "_surfaces.h5", ["bulk_bg"] + [t for _, _, t in legs],
                         {k: v for k, v in common.items() if k != "hadronize_xml"})
             if a.write_surfaces else None)
    fs_task = tasks.get("Freestream-Milne")
    t_job = time.time()
    n = 0
    finished = False
    windows = None
    sums = {"droplets": 0, "e_droplets": 0.0, "t_hadronize": 0.0}
    try:
        jetscape.ExecInit()
        for i in range(jetscape.GetNumberOfEvents()):
            t0 = time.time()
            jetscape.ExecPerEvent()
            t_ev = time.time() - t0
            bg_unit = i // a.reuse
            d = jshard.pthat_diag(gun, a.trigger_kind) if gun is not None else {}
            d.update(jshard.pgun_diag(pgun))
            st = tasks[legs[0][0]].get_droplet_eta_stats()      # (n, sum E, mean, var)
            eta_c = float(tasks[legs[1][0]].get_droplet_weight_eta_c())
            d.update(bg_unit=bg_unit, n_droplets=int(st[0]), e_droplets=float(st[1]),
                     eta_c=eta_c, eta_mean=float(st[2]), eta_var=float(st[3]))
            if solver_tag(a):
                ms = tasks[next(m for m, _, t in legs if t == solver_tag(a))
                           ].get_eta_moment_status()
                d.update(m2_solver_steps=int(ms[0]), m2_solver_q_max=float(ms[1]),
                         m2_solver_q_total=float(ms[2]))
            th = time.time()
            if i % a.reuse == 0:
                cells = tasks[BG_ID].surface_to_numpy()
                h.bulk("bulk_bg", bg_unit, cells, h.seed("bulk_bg", bg_unit), a.oversample,
                       event=i)
                if sfile is not None:
                    sfile.add("bulk_bg", cells)
            partons = np.asarray(mgr.final_partons_numpy(), dtype=np.float64).reshape(
                -1, len(FINAL_PARTON_COLUMNS))
            ini = initiators_from_manager(mgr)
            n_had = {}
            for mid, w, t in legs:
                cells = tasks[mid].surface_to_numpy()
                if sfile is not None:
                    sfile.add(t, cells)
                seed = h.seed("bulk_bg", bg_unit) if a.correlated else h.seed(t, i)
                had, _ = h.bulk(t, i, cells, seed, a.oversample, event=i, initiators=ini,
                                **{k: v for k, v in d.items() if k not in ("unit", "event")})
                n_had[t] = 0 if had is None else len(had["pid"]) / a.oversample
            frags = h.fragments(i, partons, [h.seed("jet_frag", i, s) for s in range(a.n_frag)],
                                initiators=ini, **{k: v for k, v in d.items()
                                                   if k not in ("unit", "event")})
            if sfile is not None:
                liq = tasks[legs[0][0]].get_liquefier()
                sfile.ragged("droplets", np.asarray(liq.droplets_numpy()) if liq is not None
                             else np.zeros((0, 8)), 8)
                if a.write_fields:
                    from jetscape.bulk_sources import event_array

                    for mid, t in [(BG_ID, "bulk_bg")] + [(m, t) for m, _, t in legs]:
                        arr, src, _ = event_array(tasks[mid],
                                                  "framework" if mid == BG_ID else "native")
                        taus = src.tau_min + src.dtau * np.arange(arr.shape[0])
                        ks = [int(np.argmin(np.abs(taus - x))) for x in a.field_taus]
                        sfile.fields(t, arr[ks, :, :, 0, :3], [taus[k] for k in ks])
                        del arr
                sfile.event({"event": i, **{k: v for k, v in d.items()
                                             if isinstance(v, (int, float, np.integer,
                                                               np.floating))}})
            jetscape.ClearPerEvent()
            sums["t_hadronize"] += time.time() - th
            sums["droplets"] += int(st[0])
            sums["e_droplets"] += float(st[1])
            n += 1
            print(f"prod_wake_2d: event {i + 1}/{a.events} done in {time.time() - t0:.1f} s "
                  f"(framework {t_ev:.1f} s), background {bg_unit}, {int(st[0])} droplets "
                  f"({st[1]:.1f} GeV, E > 0), eta_c {eta_c:+.3f}, var {st[3]:.3f}, hadrons/sample "
                  + ", ".join(f"{t} {v:.0f}" for t, v in n_had.items())
                  + f", jet_frag {sum(len(f['pid']) for f in frags) / a.n_frag:.1f}"
                  + (f", pTHat {d['pthat']:.1f} GeV" if "pthat" in d else ""))
        if gun is not None:
            windows = jshard.pthat_windows_final(gun)
        jetscape.Finish()
        finished = True
    finally:
        fs_attrs = {}
        if fs_task is not None and hasattr(fs_task, "get_streaming_backend"):
            fs_attrs = {"free_streaming_backend": str(fs_task.get_streaming_backend())}
        end = {**(windows or {}), "prod_wall_s_total": time.time() - t_job, "nevents": n,
               "complete_job": finished, "prod_hadronize_s_total": round(sums["t_hadronize"], 2),
               **fs_attrs}
        h.set_attrs(end)
        h.close(complete=finished and n == a.events)
        if sfile is not None:
            sfile.close(complete=finished and n == a.events)

    summary = {"out": outs, "seed": a.seed, "seed_source": a.seed_source, "campaign": a.campaign,
               "index": a.index, "system": system, "hard": hard_desc, "reuse": a.reuse,
               "moments": a.moments, "legs": [[mid, w, t] for mid, w, t in legs],
               "m2": a.m2, "kernel_moments": a.kernel_moments,
               "eta_c": a.eta_c, "y_window": a.y_window, "oversample": a.oversample,
               "correlated": a.correlated, "n_frag": a.n_frag, "xml_set": a.xml_set,
               "events_requested": a.events, "events_written": n,
               "droplets_per_event": round(sums["droplets"] / max(n, 1), 1),
               "e_droplets_per_event": round(sums["e_droplets"] / max(n, 1), 2),
               "hadronize_s_total": round(sums["t_hadronize"], 1), "file_uuid": file_uuid,
               **uuid_reuse, **fs_attrs, "wall_s": round(time.time() - t_job, 1)}
    if windows is not None:
        summary.update(pthat_bins=windows["pthat_bins"].tolist(),
                       pthat_bin_sigma_gen_mb=list(windows["pthat_bin_sigma_gen"]))
    with open(stem + ".json", "w") as f:
        json.dump(summary, f, indent=1)
    print("prod_wake_2d:", json.dumps(summary))
    jswd.leave_workdir(a, workdir, n == a.events)
    return 0 if n == a.events else 1


if __name__ == "__main__":
    raise SystemExit(main())
