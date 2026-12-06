#!/usr/bin/env python3
"""
example/prod_AuAu_0_10_jet/run_prod_jet_single.py

Jets in a medium with ONE hydro leg: the initial state and MUSIC of the user XML (the first
<Hydro><MUSIC> block, the background leg of run_prod_jet.py), the jet's energy loss in it (the
user XML's <Eloss>: Matter + LBT, recoils and holes), no liquefier, no second (jet) hydro leg, and
Colorless on the final partons in the job.  For jet and hadron suppression without the medium's
hydrodynamic response to the jet (JETSCAPE's recoil + hole picture, e.g. arXiv:2204.01163): the
medium does not depend on the jet, so one hydro serves --reuse jets (setReuseHydro), which makes
the job a few times cheaper than run_prod_jet.py's two legs.

The hard process is the user XML's <Hard><PythiaGun> with run_prod_jet.py's pTHat windows, parton
rapidity cut and trigger options (its LinesToRead set Pythia's ISR/MPI); X-SCAPE places the hard
vertex at a binary collision of the initial state.  Colorless hadronizes the final partons --n-frag
times per event with run_prod_vacuum.py's code (jetscape.hadronizer) and the <JetHadronization>
block of --hadronize-xml (eCMforHadronization set to the PythiaGun's eCM).

One call = one job = one seed:

    <stem>_hadrons_jet_frag.h5   the jet's hadrons of every fragmentation (recoils included);
                                 units/ the event record (pthat, window, weight, the leading
                                 partons), initiators/, partons/ (with the holes, pstat -1, for the
                                 subtraction); attributes: the windows' cross sections, reuse
    <stem>_hadrons_bulk_bg.h5    the medium's bulk hadrons, one unit per jet event (default; not
                                 with --no-bulk-hadrons; see below)
    <stem>.json, <stem>.xml      the summary and the job XML that ran

    python run_prod_jet_single.py --events 20 --seed 1 --reuse 10 --pthat-bins 10-20,20-30 \\
        --user-xml ../config/AuAu_MCGlauber_MUSIC_0_10_jet.xml
    python run_prod_jet_single.py --events 1 --seed 1 --dry-run         # check, print the plan
    python run_prod_jet_single.py ... --no-bulk-hadrons                 # jets only, no bulk file

The medium is the user XML's: 3dMCGlauber + 3+1D MUSIC (the default, the RHIC bulk tune), or
TRENTo + free streaming + 2+1D MUSIC (JETSCAPE's original chain, e.g. config/AuAu_SIMS_2d_AA22.xml:
the SIMS soft tune with this driver's AA22 energy loss).  For the latter, --fs-gpu puts free
streaming's expensive part on the GPU (Metal or CUDA builds) and --fs-dim-phip / --fs-ntau set its
directions and time steps; the job .json records what ran (free_streaming_*), and a medium whose
free-streaming + MUSIC history does not line up is reported:

    python run_prod_jet_single.py --events 20 --seed 1 --reuse 20 --pthat-bins 10-20,20-30 \\
        --user-xml ../config/AuAu_SIMS_2d_AA22.xml --fs-gpu --no-bulk-hadrons

--xml-set PATH=VALUE changes an element of the user XML first (e.g.
Eloss/Matter/QhatParametrizationType=5).  Event i uses pTHat window i mod K and hydro event
i // reuse, so --events must be a multiple of the windows and of --reuse.

Bulk hadrons (on by default; --no-bulk-hadrons switches them off).  The medium here does not
respond to the jet (no liquefier, no second leg), so its hadrons are the unmodified background
event.  They cost about +28 % time and ~200 kB per jet event and sample at full acceptance
(~90 kB at |eta| < 1.5); their decays differ from the jet hadrons' (iSS keeps pi0, eta, Sigma0
stable, Colorless with tau0 < 10 mm decays them):

    --bulk-hadrons (default)     <stem>_hadrons_bulk_bg.h5: MUSIC builds its freeze-out surface
                                 (the evolution is bit-identical), iSS samples it in the job once
                                 per hydro event with reuse oversamples, and jet event i gets
                                 sample i mod reuse as its own unit; with --bulk-oversample B > 1,
                                 B - 1 further iSS passes over the same surface cells (own seeds)
                                 give samples 1 .. B - 1 the same way, so sample 0 is the B = 1
                                 sample.  units/bg_unit = i in the jet file, so
                                 jetscape.hadrons_h5.HadronFileReader reads the two together.
                                 Acceptance: --bulk-eta-max, default the jet file's --eta-max.
                                 Pairing with F fragmentations (--n-frag): combined sample k uses
                                 fragmentation k mod F and bulk sample k mod B (the reader's
                                 JetEvents rule: background sample k, fragmentation k mod F).
                                 iSS is seeded per hydro event from the job seed (bulk_seed), and
                                 the task counter is set back after Init: Matter, LBT and their
                                 per-shower clones keep the random engines of the same job without
                                 the switch, so the partons and the Colorless seeds are unchanged.
    --bulk-only                  the medium and its bulk hadrons, nothing else: no hard process,
                                 no energy loss, no jet file; --bulk-oversample N iSS samples per
                                 hydro event (one unit each)

The iSS settings are <SoftParticlization> of --iss-xml (../config/hadronize.xml, hadronize.py's);
--bulk-eta-max, --bulk-charged, --bulk-keep-bits-p/-x, --bulk-no-x select and round what the bulk
file keeps (iSS still samples everything).

    python run_prod_jet_single.py --events 20 --seed 1 --reuse 20 --bulk-hadrons --bulk-eta-max 1.5 ...
    python run_prod_jet_single.py --bulk-only --events 10 --seed 1 --bulk-oversample 5 \\
        --user-xml ../config/AuAu_JS_tune_AA22_3d.xml
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import platform
import socket
import sys
import time
import uuid as uuidlib
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))

# run_prod_vacuum.py (its hadronization blocks) and through it run_prod_jet.py (PythiaGun
# settings, trigger, event record, cross sections) and ../prod_AuAu_0_10/run_prod.py (seeds,
# working directory)
_spec = importlib.util.spec_from_file_location("_run_prod_vacuum",
                                               os.path.join(HERE, "run_prod_vacuum.py"))
rv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rv)
rj, rp = rv.rj, rv.rp

#: user-XML blocks dropped: the second leg, the liquefier, in-job hadronization (done here)
DROP = ("Liquefier", "JetHadronization", "SoftParticlization")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--events", type=int, default=10, help="events (jets) in this job (default 10)")
    p.add_argument("--reuse", type=int, default=1,
                   help="jets per hydro event (setReuseHydro); 1 = a new medium every event")
    p.add_argument("--outdir", default=os.path.join(HERE, "out_single"),
                   help="output directory (default: ./out_single next to this script)")
    p.add_argument("--out", default=None,
                   help="output stem name (default: single_jet[_<campaign>]_seed<NNNN>.h5)")
    p.add_argument("--build", default=rp.BUILD,
                   help="X-SCAPE build tree (default: $JETSCAPE_BUILD, else build_gpu)")
    p.add_argument("--main-xml", default=rp.MAIN_XML, dest="main_xml")
    p.add_argument("--user-xml", default=rj.USER_XML, dest="user_xml",
                   help="user XML with <IS>, <Hard><PythiaGun>, <Hydro><MUSIC> (the first one is "
                        "used) and <Eloss> (default: run_prod_jet.py's)")
    p.add_argument("--xml-set", action="append", default=[], dest="xml_set", metavar="PATH=VALUE",
                   help="set an element of the user XML (path below <jetscape>, e.g. "
                        "IS/MCGlauber/b_max=4.7); repeatable")
    p.add_argument("--pthat-min", type=float, default=None, dest="pthat_min")
    p.add_argument("--pthat-max", type=float, default=None, dest="pthat_max")
    p.add_argument("--pthat-bins", default=None, dest="pthat_bins",
                   help="PythiaGun pTHat windows, e.g. 10-20,20-30 [GeV]: event i uses window i mod K")
    p.add_argument("--parton-ymax", type=float, default=None, dest="parton_ymax")
    p.add_argument("--parton-y-mode", choices=("leading", "both", "any"), default="leading",
                   dest="parton_y_mode")
    p.add_argument("--trigger", choices=("none", "Z"), default=None)
    p.add_argument("--trigger-ymax", type=float, default=None, dest="trigger_ymax", metavar="Y")
    p.add_argument("--lepton-ptmin", type=float, default=None, dest="lepton_ptmin", metavar="PT")
    p.add_argument("--lepton-etamax", type=float, default=None, dest="lepton_etamax", metavar="ETA")
    f = p.add_argument_group(
        "free streaming", "for a user XML with <Preequilibrium><FreestreamMilne> (TRENTo + free "
        "streaming + 2+1D MUSIC, e.g. config/AuAu_SIMS_2d_AA22.xml); the same as --xml-set "
        "Preequilibrium/FreestreamMilne/...")
    f.add_argument("--fs-gpu", action="store_true", dest="fs_gpu",
                   help="free streaming's streaming and stress tensor on the GPU (<gpu>1; 2+1D, "
                        "Metal or CUDA builds; otherwise the CPU with a warning)")
    f.add_argument("--fs-dim-phip", type=int, default=None, dest="fs_dim_phip", metavar="N",
                   help="directions of the angular integral (<dim_phip>; 0: the input file's 500)")
    f.add_argument("--fs-ntau", type=int, default=None, dest="fs_ntau", metavar="N",
                   help="free-streaming time steps (<ntau>): the history's frame spacing is "
                        "(taus - tauj) / N, and MUSIC steps with that / output_evolution_every_N_timesteps")
    h = p.add_argument_group("hadrons", "Colorless on the final partons (run_prod_vacuum.py's code)")
    h.add_argument("--hadronize-xml", default=rj.HADRONIZE_XML, dest="hadronize_xml")
    h.add_argument("--hadronize-seed", type=int, default=1, dest="hadronize_seed")
    h.add_argument("--n-frag", type=int, default=1, dest="n_frag")
    h.add_argument("--hadron-keep-bits-p", type=int, default=None, dest="hadron_keep_bits_p")
    h.add_argument("--hadron-keep-bits-x", type=int, default=None, dest="hadron_keep_bits_x")
    h.add_argument("--eta-max", type=float, default=None, dest="eta_max")
    h.add_argument("--charged", action="store_true")
    h.add_argument("--no-x", action="store_true", dest="no_x")
    from jetscape import hadronizer as hz
    hz.add_decay_level_option(h)
    rv.add_file_uuid_arg(h)
    b = p.add_argument_group("bulk", "iSS on MUSIC's freeze-out surface: the medium alone (see above)")
    b.add_argument("--bulk-hadrons", action="store_true", dest="bulk_hadrons", default=True,
                   help="write <stem>_hadrons_bulk_bg.h5 next to the jet file (the default): "
                        "--bulk-oversample independent iSS samples per jet event of the unmodified medium "
                        "(it does not respond to the jet); about +28%% time and ~200 kB per jet event and "
                        "sample at full acceptance, ~90 kB at |eta| < 1.5")
    b.add_argument("--no-bulk-hadrons", action="store_false", dest="bulk_hadrons",
                   help="no bulk file (no surface, no iSS): the job as before the bulk default, e.g. to "
                        "repeat the stored run-1 files and their cost")
    b.add_argument("--bulk-only", action="store_true", dest="bulk_only",
                   help="no hard process, no energy loss, no jet file: the medium's bulk hadrons only "
                        "(implies --bulk-hadrons; --reuse 1)")
    b.add_argument("--bulk-oversample", type=int, default=1, dest="bulk_oversample", metavar="N",
                   help="bulk samples per unit (default 1): with jets N independent samples per jet event "
                        "(sample 0 is the N = 1 sample; samples 1.. come from further iSS passes over the "
                        "same surface with their own seeds); with --bulk-only N per hydro event. With F "
                        "fragmentations, combined sample k uses fragmentation k mod F and bulk sample k mod N")
    b.add_argument("--bulk-2d-ymax", type=float, default=1.0, dest="bulk_2d_ymax", metavar="Y",
                   help="2+1D (boost-invariant) media: the bulk file holds the hadrons of a complete "
                        "boost-invariant event at |eta| < Y (default 1, RHIC's usual jet acceptance): iSS in its "
                        f"boost-invariant mode (hydro_mode 1) samples the primaries in |y| < Y + {BULK_2D_Y_MARGIN:g}, "
                        "so that resonance decays fill |eta| < Y from both sides, and the file keeps |eta| < Y "
                        "(or --bulk-eta-max if smaller). 0: --iss-xml's hydro_mode 2, the yield of one unit of "
                        "eta_s emitted at eta_s = 0 (the files before this option). 3D media: not used")
    b.add_argument("--iss-xml", default=os.path.join(rp.CONFIG, "hadronize.xml"), dest="iss_xml",
                   help="the <SoftParticlization><iSS> settings (default ../config/hadronize.xml, "
                        "those of hadronize.py)")
    b.add_argument("--bulk-eta-max", type=float, default=None, dest="bulk_eta_max",
                   help="bulk file: keep only hadrons with |eta| < ETA (default: the jet file's --eta-max, so "
                        "both files cover the same acceptance; full acceptance without one; 0: full "
                        "acceptance)")
    b.add_argument("--bulk-charged", action="store_true", dest="bulk_charged",
                   help="bulk file: keep only charged hadrons")
    b.add_argument("--bulk-keep-bits-p", type=int, default=None, dest="bulk_keep_bits_p", metavar="B",
                   help="bulk file: round p to B float32 mantissa bits (1..23; default exact)")
    b.add_argument("--bulk-keep-bits-x", type=int, default=None, dest="bulk_keep_bits_x", metavar="B",
                   help="bulk file: round x to B mantissa bits (1..23)")
    b.add_argument("--bulk-no-x", action="store_true", dest="bulk_no_x",
                   help="bulk file: no positions")
    p.add_argument("--dry-run", action="store_true", dest="dry_run")
    rp.add_string_gpu_arg(p)
    rp.add_seed_args(p, "Pythia, the initial state, MUSIC, Matter, LBT")
    rp.add_workdir_args(p)
    return p.parse_args()


def check_args(a) -> None:
    rv.check_args(a)                                 # sets a.hard, a.reuse, a.jets_per_bin
    from jetscape import hadronizer as hz            # --decay-level base: the bulk file too
    hz.check_decay_level_args("run_prod_jet_single.py", a.decay_level, charged=a.bulk_charged)
    a.reuse = a.reuse_req
    problems = []
    if a.bulk_only:
        a.bulk_hadrons = True
        if a.reuse != 1 or a.pthat_bins or a.parton_ymax is not None or a.trigger not in (None, "none"):
            problems.append("--bulk-only runs no jets: no --reuse, --pthat-bins, --parton-ymax, --trigger")
        a.trigger_kind, a.pthat_windows = "none", None     # (set by configure_pythia_gun with jets)
    elif a.bulk_oversample != 1 and not a.bulk_hadrons:
        problems.append("--bulk-oversample goes with --bulk-hadrons or --bulk-only")
    if a.bulk_oversample < 1:
        problems.append("--bulk-oversample must be >= 1")
    for k in ("bulk_keep_bits_p", "bulk_keep_bits_x"):
        v = getattr(a, k)
        if v is not None and not 1 <= v <= 23:
            problems.append(f"--{k.replace('_', '-')} must be 1..23")
    if a.bulk_eta_max is None and not a.bulk_only:
        a.bulk_eta_max = a.eta_max                   # the jet file's acceptance
    elif a.bulk_eta_max is not None and a.bulk_eta_max < 0:
        problems.append("--bulk-eta-max must be >= 0 (0: full acceptance)")
    elif a.bulk_eta_max == 0:
        a.bulk_eta_max = None
    if a.reuse < 1:
        problems.append("--reuse must be >= 1")
    elif a.events % a.reuse:
        problems.append(f"--events {a.events} is not a multiple of --reuse {a.reuse}")
    for s in a.xml_set:
        if "=" not in s:
            problems.append(f"--xml-set {s!r}: need PATH=VALUE")
    if problems:
        sys.exit("run_prod_jet_single.py: cannot start:\n  " + "\n  ".join(problems))


def apply_xml_set(root, settings) -> None:
    for s in settings:
        path, value = s.split("=", 1)
        node = root.find(path.strip())
        if node is None:                             # create the missing elements
            node = root
            for tag in path.strip().split("/"):
                node = node.find(tag) if node.find(tag) is not None else ET.SubElement(node, tag)
        node.text = f" {value.strip()} "


def job_xml(a, stem: str):
    """The single-leg job XML: the user XML with --xml-set applied, its first <Hydro><MUSIC>
    only, no liquefier and no in-job hadronization -> (path, eCM, Eloss description)."""
    root = copy.deepcopy(ET.parse(a.user_xml).getroot())
    apply_xml_set(root, a.xml_set)
    problems = []
    fs = root.find("Preequilibrium/FreestreamMilne")
    if a.fs_gpu or a.fs_dim_phip is not None or a.fs_ntau is not None:
        if fs is None:
            problems.append("--fs-gpu / --fs-dim-phip / --fs-ntau need <Preequilibrium>"
                            "<FreestreamMilne> in the user XML")
        else:
            if a.fs_gpu:
                rj._set(fs, "gpu", 1)
            if a.fs_dim_phip is not None:
                rj._set(fs, "dim_phip", a.fs_dim_phip)
            if a.fs_ntau is not None:
                rj._set(fs, "ntau", a.fs_ntau)
    for tag in DROP + (("Hard", "Eloss") if a.bulk_only else ()):
        for node in root.findall(tag):
            root.remove(node)
    hydros = root.findall("Hydro")
    musics = [h for h in hydros if h.find("MUSIC") is not None]
    if not musics:
        problems.append("need a <Hydro><MUSIC> block")
    for h in hydros:                                 # keep the first MUSIC (the background leg)
        if musics and h is not musics[0]:
            root.remove(h)
    if musics:
        hy = musics[0]
        rj._set(hy, "AddLiquefier", "false")
        m = hy.find("MUSIC")
        rj._set(m, "output_evolution_to_memory", 1)  # Matter and LBT read the medium
        rj._set(m, "dump_hydro_only", 0)
        problems += rp.apply_string_gpu(a, m, a.main_xml)
        # the surface only for iSS (--bulk-hadrons); MUSIC's evolution is the same either way
        rj._set(m, "freeze_out_surface", int(a.bulk_hadrons))
        if rj._text(m, "skip_surface") is not None or a.bulk_hadrons:
            rj._set(m, "skip_surface", int(not a.bulk_hadrons))
        if a.bulk_hadrons:
            rj._set(m, "surface_in_memory", 1)
    eloss = root.find("Eloss")
    if a.bulk_only:
        pass
    elif eloss is None or eloss.find("Matter") is None:
        problems.append("need <Eloss><Matter> (and usually <Lbt>)")
    else:
        rj._set(eloss, "AddLiquefier", "false")
        for mod in ("Matter", "Lbt"):
            if eloss.find(mod) is not None:
                rj._set(eloss.find(mod), "in_vac", 0)
    if root.find("IS") is None:
        problems.append("need <IS> (the medium's initial state and the hard vertex)")
    pg = root.find("Hard/PythiaGun")
    if a.bulk_only:
        pass
    elif pg is None:
        problems.append("need <Hard><PythiaGun>")
    else:
        if pg.find("extraHard") is not None:         # one hard scattering per event
            pg.remove(pg.find("extraHard"))
        problems += rj.configure_pythia_gun(a, pg)
    if problems:
        sys.exit(f"run_prod_jet_single.py: {a.user_xml}:\n  " + "\n  ".join(problems))
    rj._set(root, "nEvents", a.events)
    rj._set(root, "setReuseHydro", "true" if a.reuse > 1 else "false")
    rj._set(root, "nReuseHydro", a.reuse)
    rnd = root.find("Random") if root.find("Random") is not None else ET.SubElement(root, "Random")
    rj._set(rnd, "seed", a.seed)
    if a.bulk_hadrons:
        # a 2+1D medium (TRENTo + free streaming, or any IS grid without eta): its boost-invariant
        # surface sampled in iSS's boost-invariant mode, in |y| < --bulk-2d-ymax
        two_d = (root.find("Preequilibrium/FreestreamMilne") is not None
                 or (root.findtext("IS/grid_max_z") or "").strip() in ("0", "0.0"))
        a.bulk_y_window = a.bulk_2d_ymax if (two_d and a.bulk_2d_ymax > 0) else 0.0
        a.bulk_y_sampled = a.bulk_y_window + BULK_2D_Y_MARGIN if a.bulk_y_window > 0 else 0.0
        if a.bulk_y_window > 0 and (a.bulk_eta_max is None or a.bulk_eta_max > a.bulk_y_window):
            a.bulk_eta_max = a.bulk_y_window            # complete only there
        add_inline_iss(root, a.iss_xml, a.bulk_oversample if a.bulk_only else a.reuse, a.bulk_y_sampled)
    path = stem + ".xml"
    ET.ElementTree(root).write(path)
    if a.bulk_only:
        return path, None, "none (--bulk-only)"
    desc = []
    for mod in ("Matter", "Lbt"):
        node = eloss.find(mod)
        if node is not None:
            desc.append(mod + " (" + ", ".join(f"{n.tag} {n.text.strip()}" for n in node
                                               if n.text and n.text.strip() and n.tag != "name") + ")")
    return path, float(rj._text(pg, "eCM")), "; ".join(desc)


def medium_desc(root, ecm) -> str:
    """The job's system: 3dMCGlauber (b range) or TRENTo (centrality, free streaming, MUSIC's
    dimension)."""
    if root.find("IS/MCGlauber") is not None:
        return (f"{rj._text(root, 'IS/MCGlauber/projectile') or '?'}+"
                f"{rj._text(root, 'IS/MCGlauber/target') or '?'} {ecm:g} GeV, b in "
                f"[{rj._text(root, 'IS/MCGlauber/b_min') or 0}, "
                f"{rj._text(root, 'IS/MCGlauber/b_max') or '?'}] fm")
    tr = root.find("IS/Trento")
    if tr is None:
        return f"{ecm:g} GeV"
    phys, cut = tr.find("PhysicsInputs"), tr.find("CutInputs")
    desc = (f"{phys.get('projectile', '?') if phys is not None else '?'}+"
            f"{phys.get('target', '?') if phys is not None else '?'} {ecm:g} GeV, TRENTo")
    if cut is not None:
        desc += f" centrality {cut.get('centrality-low', '?')}-{cut.get('centrality-high', '?')} %"
    if root.find("Preequilibrium/FreestreamMilne") is not None:
        desc += f", free streaming to {rj._text(root, 'Preequilibrium/taus') or '?'} fm/c"
    zmax = rj._text(root, "IS/grid_max_z")
    desc += ", MUSIC " + ("2+1D" if zmax is not None and float(zmax) == 0 else "3+1D")
    return desc


def add_inline_iss(root, iss_xml, n_samples, y_window: float = 0.0) -> None:
    """--bulk-hadrons: <SoftParticlization> of iss_xml (hadronize.py's settings) as the job's last
    task (its own random engine, so the other tasks' engines and the partons are unchanged), on
    MUSIC's surface, n_samples oversamples per hydro event; '../' paths are made absolute with
    the job XML's (enter_workdir)."""
    soft = ET.parse(iss_xml).getroot().find("SoftParticlization")
    if soft is None or soft.find("iSS") is None:
        sys.exit(f"run_prod_jet_single.py: {iss_xml} has no <SoftParticlization><iSS>")
    soft = copy.deepcopy(soft)
    rj._set(soft, "hydro_id", "first").text = "first"     # compared verbatim
    iss = soft.find("iSS")
    rj._set(iss, "iSS_working_path", ".").text = "."
    rj._set(iss, "number_of_repeated_sampling", int(n_samples))
    rj._set(iss, "keep_primaries", 0)
    if y_window > 0:      # a boost-invariant surface: iSS's boost-invariant mode, |y| < y_window
        rj._set(iss, "hydro_mode", 1)
        rj._set(iss, "y_LB", -float(y_window))
        rj._set(iss, "y_RB", float(y_window))
    root.append(soft)


#: --bulk-2d-ymax: the primaries are sampled this much wider in y than the kept |eta| < Y, so that the
#: decay products that leave |eta| < Y are replaced by those that come in (a 100-event check: sampled
#: only in |y| < 1, dN/deta at |eta| < 1 came out 6.5 % low)
BULK_2D_Y_MARGIN = 2.0


def bulk_seed(seed: int, hydro_event: int, b: int = 0) -> int:
    """iSS's seed for one hydro event (pass b of --bulk-oversample; b = 0 the in-task run): from
    the job seed, so a rerun repeats the bulk."""
    import hashlib
    key = f"{seed}:bulk_bg:{hydro_event}" + (f":{b}" if b else "")
    h = hashlib.sha256(key.encode()).digest()
    return int.from_bytes(h[:4], "little") % 2147483646 + 1


#: 3dMCGlauber's per-event summary in the working directory (Npart, Ncoll, strings, b)
GLAUBER_SUMMARY = "events_summary.dat"


def glauber_record() -> dict:
    """The current medium's 3dMCGlauber numbers (the last row of events_summary.dat): b [fm],
    N_coll and N_part, for the event record and the HepMC3 heavy-ion record.  Always the same
    keys, -1 where there is no summary (TRENTo, the 2+1D chain), so the columns never change."""
    out = {"glauber_b": -1.0, "glauber_ncoll": -1, "glauber_npart": -1}
    try:
        with open(GLAUBER_SUMMARY) as fh:
            rows = [ln.split() for ln in fh if ln.strip() and not ln.startswith("#")]
        _, npart, ncoll, _, b = rows[-1][:5]
        out.update(glauber_b=float(b), glauber_ncoll=int(ncoll), glauber_npart=int(npart))
    except (OSError, IndexError, ValueError):
        pass
    return out


def split_samples(bulk, n):
    """soft_hadrons_numpy's dict (sample_counts) -> a list of n per-sample dicts."""
    import numpy as np
    counts = np.asarray(bulk["sample_counts"], dtype=np.int64)
    if len(counts) != n:
        raise RuntimeError(f"iSS returned {len(counts)} samples, expected {n}")
    off = np.concatenate([[0], np.cumsum(counts)])
    keys = [k for k, v in bulk.items() if k != "sample_counts" and hasattr(v, "__len__")
            and len(v) == off[-1]]
    return [{k: bulk[k][off[j]:off[j + 1]] for k in keys} for j in range(n)]


def main() -> int:
    a = parse_args()
    a.reuse_req = a.reuse
    for k in ("build", "outdir", "main_xml", "user_xml", "hadronize_xml"):
        setattr(a, k, os.path.abspath(getattr(a, k)))
    check_args(a)
    os.makedirs(a.outdir, exist_ok=True)
    out_h5 = os.path.join(a.outdir, rp.output_name(a, "bulk" if a.bulk_only else "single_jet"))
    stem = os.path.splitext(out_h5)[0]
    rp.resolve_seed(a, out_h5, record=not a.dry_run)
    xml, ecm, eloss_desc = job_xml(a, stem)
    root = ET.parse(xml).getroot()
    if ecm is None:
        trento = root.find("IS/Trento/PhysicsInputs")
        ecm = float(rj._text(root, "IS/MCGlauber/sqrts")
                    or (trento.get("sqrts") if trento is not None else None) or "nan")
    if not a.bulk_only:
        had_text, had_doc, had_was = rv.hadronize_blocks(a, ecm)
    system = medium_desc(root, ecm)
    out_bulk = f"{stem}_hadrons_bulk_bg.h5" if a.bulk_hadrons else None
    if a.bulk_only and a.file_uuid:
        sys.exit("run_prod_jet_single.py: --file-uuid seeds the fragmentation; --bulk-only has none "
                 "(its bulk follows the job seed)")
    file_uuid, uuid_reuse = rv.resolve_file_uuid(
        a, [p for p in (None if a.bulk_only else f"{stem}_hadrons_jet_frag.h5", out_bulk, f"{stem}.json") if p],
        "run_prod_jet_single.py")
    n_bulk = a.bulk_oversample if a.bulk_only else a.reuse   # samples of the in-task iSS run
    if a.bulk_only:
        hard_desc = "none (--bulk-only)"
    elif a.pthat_windows:
        hard_desc = ("PythiaGun pTHat windows "
                     + ", ".join(f"{lo:g}-{hi:g}" for lo, hi in a.pthat_windows) + " GeV")
    else:
        hard_desc = (f"PythiaGun pTHat {rj._text(root, 'Hard/PythiaGun/pTHatMin')}-"
                     f"{rj._text(root, 'Hard/PythiaGun/pTHatMax')} GeV")
    if a.parton_ymax is not None:
        hard_desc += f", partons |y| < {a.parton_ymax:g} ({a.parton_y_mode})"
    if a.trigger_kind != "none":
        hard_desc += f", trigger {rj.trigger_desc(a)}"
    if a.bulk_only:
        print(f"prod_single: --bulk-only, {a.events} hydro event(s), {n_bulk} iSS sample(s) each, "
              f"seed {a.seed}, {system}")
    else:
        print(f"prod_single: {a.events} jet event(s), {a.events // a.reuse} hydro event(s) "
              f"(reuse {a.reuse}), seed {a.seed}, {system}, {hard_desc}")
    print(f"  build    {a.build}")
    print(f"  job XML  {xml}")
    fsx = root.find("Preequilibrium/FreestreamMilne")
    if fsx is not None:
        print(f"  free streaming  to {rj._text(root, 'Preequilibrium/taus')} fm/c, "
              f"{rj._text(fsx, 'ntau') or 'the main XML'} steps, "
              f"{rj._text(fsx, 'dim_phip') or 'the input file'} directions (0: the input file), "
              f"gpu {rj._text(fsx, 'gpu') or 0}")
    if not a.bulk_only:
        print(f"  eloss    {eloss_desc}; no liquefier, one hydro leg")
        print(f"  hadrons  Colorless from {a.hadronize_xml}, eCMforHadronization {ecm:g}"
              + (f" (the file has {had_was})" if had_was and float(had_was) != ecm else ""))
        print(f"  output   {stem}_hadrons_jet_frag.h5")
    if out_bulk:
        print(f"  bulk     iSS from {a.iss_xml}, {n_bulk} sample(s) per hydro event"
              + ("" if a.bulk_only else f", {a.bulk_oversample} per jet event")
              + (f", |eta| < {a.bulk_eta_max:g}" if a.bulk_eta_max else ", full acceptance"))
        print(f"  output   {out_bulk}")
    if uuid_reuse:
        print(f"  file id  {file_uuid} (reused, from {uuid_reuse['file_uuid_from']})")
    if a.dry_run:
        return 0

    import numpy as np
    import jetscape as js
    from jetscape import hadronizer as hz
    from jetscape import pyjetscape_core as core
    from jetscape.particlize_h5 import FINAL_PARTON_COLUMNS
    from jetscape.showers import initiators_from_manager

    provenance = {
        "prod": "PyJetscape/example/prod_AuAu_0_10_jet/run_prod_jet_single.py",
        **uuid_reuse,
        **rp.seed_provenance(a),
        "prod_host": socket.gethostname(),
        "prod_platform": platform.platform(),
        "prod_build": a.build,
        "prod_user_xml": open(xml).read(),
        "prod_template_xml": a.user_xml,
        "prod_xml_set": json.dumps(a.xml_set),
        "prod_hard": hard_desc,
        "system": system,
        "jet": ("none (--bulk-only)" if a.bulk_only else f"{eloss_desc}; one hydro leg, no liquefier"),
        "reuse": a.reuse,
        "vacuum": False,
        **({"pthat_bins": np.asarray(a.pthat_windows, dtype=np.float64)} if a.pthat_windows else {}),
        **({"parton_ymax": a.parton_ymax, "parton_y_mode": a.parton_y_mode}
           if a.parton_ymax is not None else {}),
        **({"trigger": a.trigger_kind,
            **{k: getattr(a, k) for k in rj.TRIGGER_CUTS if getattr(a, k) is not None}}
           if a.trigger_kind != "none" else {}),
    }

    workdir = rp.job_workdir(a, out_h5)
    main_xml = rp.enter_workdir(a, workdir, xml)
    # the energy loss's start (<Eloss><tStart>, or MUSIC's tau0 with <tStartFromHydro> 1)
    eloss_t, eloss_hydro = rp.eloss_start_rule(xml, main_xml)
    print(f"  workdir  {workdir}")
    jetscape = js.JetScapePerEvent()
    jetscape.SetXMLMainFileName(main_xml)
    jetscape.SetXMLUserFileName(xml)
    jetscape.Init()
    tasks = {t.GetId(): t for t in jetscape.GetTaskList()}
    hydro = iss = None
    if out_bulk:
        # iSS took one task number in Init: set the counter back, so the tasks made later (the
        # per-shower Matter/LBT clones) get the numbers, i.e. the random engines, they get without
        # it.  iSS itself never draws from its engine: it is seeded per hydro event (bulk_seed).
        core.set_next_task_number(core.next_task_number() - 1)
    if out_bulk:                                     # MUSIC's id is MUSIC_<n>
        hydro = next((t for k, t in sorted(tasks.items()) if k.startswith("MUSIC")), None)
        iss = tasks.get("iSS")
        if hydro is None or iss is None:
            sys.exit(f"run_prod_jet_single.py: --bulk-hadrons needs the tasks MUSIC and iSS "
                     f"(tasks: {sorted(tasks)})")
    gun = mgr = h = None
    if not a.bulk_only:
        gun = rj.open_pthat_bins(a, jetscape) or tasks.get("PythiaGun")
        if gun is None:
            sys.exit(f"run_prod_jet_single.py: no PythiaGun task (tasks: {sorted(tasks)})")
        mgr = core.JetScapeSignalManager.Instance().GetJetEnergyLossManagerPointer()
        if mgr is None:
            sys.exit("run_prod_jet_single.py: no JetEnergyLossManager (no <Eloss> task?)")

        # Colorless outside the task list (run_prod_vacuum.py / run_prod_jet.py --hadrons-only)
        n_task = core.next_task_number()
        core.xml_add_user_blocks(had_doc)
        colorless = core.create_module("ColorlessHadronization")
        colorless.Init()
        core.set_next_task_number(n_task)
        h = hz.Hadronizer(core, colorless=colorless, base_seed=a.hadronize_seed,
                          prod=hz.uuid_key(file_uuid))
    out_frag = None if a.bulk_only else f"{stem}_hadrons_jet_frag.h5"
    if h is not None:
        attrs = {"source": os.path.basename(stem), "source_uuid": file_uuid,
                 "hadronize_xml": had_text, "base_seed": a.hadronize_seed,
                 "stored_seeds": False, "seed_scheme": "production_file", "hadrons_only": True,
                 "legs": ["jet"], "music_input": "", "x_had": "none", **provenance,
                 **({"bulk_bg": os.path.basename(out_bulk)} if out_bulk else {}),
                 **hz.tag_attrs("jet_frag", core, {}, decay_level=a.decay_level)}
        h.open("jet_frag", out_frag, n_samples=a.n_frag, attrs=attrs,
               keep_bits={"p": a.hadron_keep_bits_p, "x": a.hadron_keep_bits_x},
               eta_max=a.eta_max, charged_only=a.charged, positions=not a.no_x,
               initiators=True, partons=True)
    bwriter = None
    if out_bulk:
        from jetscape.hadrons_h5 import HadronH5Writer
        core.soft_set_compact_output(iss, True)     # arrays, ~8x less memory per sample
        soft = root.find("SoftParticlization/iSS")
        smash = getattr(core, "ISS_DECAYS_SMASH_LIST", False) and rj._text(soft, "decay_smash_list") == "1"
        eos = rj._text(root, "Hydro/MUSIC/EOS")
        if eos == "91" and not smash:
            print("run_prod_jet_single.py: WARNING -- MUSIC runs EOS 91 (SMASH hadron list) and this "
                  "iSS does not decay that list: rho, omega, K*, Delta ... stay in the bulk hadrons",
                  file=sys.stderr)
        iss_decays = ("iSS, the SMASH list (Breit-Wigner masses for daughters of channels closed at "
                      "the pole masses); eta, Sigma0 stable" if eos == "91" and smash else
                      "none" if eos == "91" else "iSS, pole masses")
        keep = {"p": a.bulk_keep_bits_p, "x": a.bulk_keep_bits_x}
        try:
            level_attrs = hz.decay_level_attrs(
                "bulk_bg", a.decay_level, {"decayed": iss_decays != "none",
                                           "hadron_list": {"9": "UrQMD", "91": "SMASH"}.get(eos, "other")})
        except ValueError as err:
            sys.exit(f"run_prod_jet_single.py: {err}")
        bwriter = HadronH5Writer(
            out_bulk, tag="bulk_bg", n_samples=a.bulk_oversample,
            keep_bits=keep if any(v is not None for v in keep.values()) else None,
            eta_max=a.bulk_eta_max, charged_only=a.bulk_charged, positions=not a.bulk_no_x,
            attrs={"inline": True, "source": os.path.basename(stem), "source_uuid": file_uuid,
                   "generator": "iSS (X-SCAPE iSpectraSamplerWrapper), in the job",
                   "hadronize_xml": ET.tostring(root.find("SoftParticlization"), encoding="unicode"),
                   "music_input": open("music_input").read() if os.path.exists("music_input") else "",
                   "hadron_list": {"9": "UrQMD", "91": "SMASH"}.get(eos, "other"),
                   "iss_decays": iss_decays, "decayed": iss_decays != "none",
                   "bulk_sampling": ("--bulk-only: one unit per hydro event, "
                                     f"{n_bulk} samples" if a.bulk_only else
                                     f"one unit per jet event with {a.bulk_oversample} sample(s): iSS pass b "
                                     f"(b = 0 in the task, b > 0 on the same surface cells, seed bulk_seed(seed, "
                                     f"hydro, b)) samples each hydro event {n_bulk} times, and sample b of jet event "
                                     "i is sample i mod reuse of pass b; with F fragmentations and B bulk samples, "
                                     "combined sample k uses fragmentation k mod F and bulk sample k mod B"),
                   "medium_responds_to_jet": False, "hadrons_only": bool(a.bulk_only),
                   **level_attrs, **provenance})

    # free streaming (TRENTo + free streaming + MUSIC): what each medium used, and whether
    # its combined history is consistent (MpiMusic.get_history_info)
    fs_task = tasks.get("Freestream-Milne")
    music_task = next((t for k, t in sorted(tasks.items()) if k.startswith("MUSIC")), None)
    fs_rec = {"backends": set(), "seconds": 0.0, "media": 0, "history_bad": 0}
    t_job = time.time()
    n, n_had, n_holes, t_bulk, n_bulk_had = 0, 0.0, 0, 0.0, 0
    bulk_samples, iss_seed, n_cells = [], -1, 0
    finished = False
    windows = None
    try:
        jetscape.ExecInit()
        for i in range(jetscape.GetNumberOfEvents()):
            t0 = time.time()
            if bwriter is not None and i % a.reuse == 0:   # iSS runs in this event
                core.soft_set_next_random_seed(iss, bulk_seed(a.seed, i // a.reuse))
            jetscape.ExecPerEvent()
            if fs_task is not None and i % a.reuse == 0 and hasattr(fs_task, "get_streaming_backend"):
                fs_rec["backends"].add(fs_task.get_streaming_backend())
                fs_rec["seconds"] += fs_task.get_streaming_seconds()
                fs_rec["media"] += 1
                hist = (music_task.get_history_info()
                        if music_task is not None and hasattr(music_task, "get_history_info") else {})
                if hist and hist.get("consistent", 1.0) != 1.0:
                    fs_rec["history_bad"] += 1
                    print(f"run_prod_jet_single.py: WARNING -- hydro event {i // a.reuse}: the "
                          f"free-streaming + MUSIC history ends at {hist['tau_last']:.4g} fm/c, MUSIC "
                          f"at {hist['music_last']:.4g} fm/c: the energy loss reads the medium at "
                          "wrong times", file=sys.stderr)
            if bwriter is not None and i % a.reuse == 0:   # iSS ran (this hydro event's first)
                tb = time.time()
                cells = hydro.surface_to_numpy()
                n_cells = int(len(cells))
                bulk = core.soft_hadrons_numpy(iss) if n_cells else None
                iss_seed = int(core.soft_last_random_seed(iss))
                empty = {"pid": np.zeros(0, np.int64), "pstat": np.zeros(0, np.int64),
                         "p": np.zeros((0, 4)), "x": np.zeros((0, 4))}
                bulk_samples = split_samples(bulk, n_bulk) if bulk is not None else [empty] * n_bulk
                for b in range(1, 1 if a.bulk_only else a.bulk_oversample):
                    # further passes over the same cells, each with its own seed: iSS draws all
                    # samples of a species from one stream, so one pass with reuse x B samples would
                    # not keep pass 0 equal to the B = 1 bulk
                    extra = (core.soft_sample_cells(iss, cells, bulk_seed(a.seed, i // a.reuse, b), a.reuse)
                             if n_cells else None)
                    bulk_samples += split_samples(extra, a.reuse) if extra is not None else [empty] * a.reuse
                t_bulk += time.time() - tb
            if a.bulk_only:
                bwriter.append_unit(bulk_samples, unit=i, event=i, seed=iss_seed, n_cells=n_cells,
                                    hydro_event=i)
                n_bulk_had += sum(len(b["pid"]) for b in bulk_samples)
                jetscape.ClearPerEvent()
                n += 1
                print(f"prod_single: hydro event {i + 1}/{a.events} done in {time.time() - t0:.2f} s, "
                      f"{n_cells} surface cells, {n_bulk_had / n / n_bulk:.0f} bulk hadrons/sample",
                      flush=True)
                continue
            if bwriter is not None:
                bs = [bulk_samples[b * a.reuse + i % a.reuse] for b in range(a.bulk_oversample)]
                bwriter.append_unit(bs, unit=i, event=i, seed=iss_seed, sample=i % a.reuse,
                                    hydro_event=i // a.reuse, n_cells=n_cells)
                n_bulk_had += sum(len(b["pid"]) for b in bs)
            d = rj.pthat_diag(gun, a.trigger_kind)
            d.update(glauber_record())                  # the medium this jet ran in (reuse: its hydro event)
            if bwriter is not None:
                d.update(bg_unit=i, n_cells_bg=n_cells)
            partons = np.asarray(mgr.final_partons_numpy(), dtype=np.float64).reshape(
                -1, len(FINAL_PARTON_COLUMNS))
            ini = initiators_from_manager(mgr)
            d["n_showers"] = len(ini)
            frags = h.fragments(i, partons, [h.seed("jet_frag", i, s) for s in range(a.n_frag)],
                                initiators=ini, **d)
            jetscape.ClearPerEvent()
            n += 1
            holes = int((partons[:, 2] == -1).sum()) if len(partons) else 0
            n_holes += holes
            per_frag = sum(len(f["pid"]) for f in frags) / a.n_frag
            n_had += per_frag
            print(f"prod_single: event {i + 1}/{a.events} done in {time.time() - t0:.2f} s "
                  f"(hydro {i // a.reuse}), {len(ini)} showers, {len(partons)} final partons "
                  f"({holes} holes), {per_frag:.1f} particles/fragmentation, pTHat "
                  f"{d['pthat']:.1f} GeV (window {d['pthat_bin']})"
                  + (f", {len(bulk_samples[i % a.reuse]['pid'])} bulk hadrons" if bwriter else ""),
                  flush=True)
        if gun is not None:
            windows = rj.pthat_windows_final(gun)
        jetscape.Finish()
        finished = True
    finally:
        fs_attrs = {}
        if fs_task is not None and fs_rec["media"]:
            fs_attrs = {"free_streaming_backend": ", ".join(sorted(fs_rec["backends"])),
                        "free_streaming_directions": int(fs_task.get_directions()),
                        "free_streaming_time_steps": int(fs_task.get_time_steps()),
                        "free_streaming_s_total": round(fs_rec["seconds"], 3),
                        "free_streaming_history_bad": fs_rec["history_bad"]}
        end = {**(windows or {}), "prod_wall_s_total": time.time() - t_job,
               "nevents": n, "complete_job": finished, **fs_attrs}
        # the energy loss's start: <Eloss><tStart>, or MUSIC's tau0 with <tStartFromHydro> 1
        if eloss_hydro and music_task is not None:
            eloss_t = round(float(music_task.GetHydroStartTime()), 6)   # MUSIC keeps it in float
        eloss_attrs = ({} if a.bulk_only else
                       {"eloss_tstart": eloss_t, "eloss_tstart_from_hydro": int(eloss_hydro)})
        if h is not None:
            h.set_attrs({**end, **eloss_attrs})
            h.close(complete=finished and n == a.events)
        if bwriter is not None:
            # 2+1D: the bulk is a boost-invariant event in |y| < bulk_y_window (0: one unit of eta_s)
            for k, v in {**end, "prod_wall_s_bulk": t_bulk,
                         "bulk_y_window": float(getattr(a, "bulk_y_window", 0.0)),
                         "bulk_y_sampled": float(getattr(a, "bulk_y_sampled", 0.0))}.items():
                bwriter.f.attrs[k] = v
            bwriter.close(complete=finished and n == a.events)

    summary = {"out": out_frag or out_bulk, "seed": a.seed, "seed_source": a.seed_source,
               "campaign": a.campaign, "index": a.index, "system": system, "hard": hard_desc,
               "jet": provenance["jet"], "reuse": a.reuse, "xml_set": a.xml_set,
               **({"bulk_bg": out_bulk, "bulk_samples_per_hydro": n_bulk,
                   "bulk_samples_per_unit": a.bulk_oversample,
                   "bulk_hadrons_per_unit": round(n_bulk_had / max(n, 1), 1),
                   "bulk_wall_s_extraction": round(t_bulk, 2),
                   "bulk_y_window": float(getattr(a, "bulk_y_window", 0.0)),
                   "bulk_y_sampled": float(getattr(a, "bulk_y_sampled", 0.0))} if out_bulk else {}),
               "events_requested": a.events, "events_written": n, "n_frag": a.n_frag,
               "particles_per_fragmentation": round(n_had / max(n, 1), 1),
               "holes_per_event": round(n_holes / max(n, 1), 1),
               "hadronize_base_seed": a.hadronize_seed, "file_uuid": file_uuid, **uuid_reuse,
               **fs_attrs, **eloss_attrs, "wall_s": round(time.time() - t_job, 1)}
    if windows is not None:
        summary.update(pthat_bins=windows["pthat_bins"].tolist(),
                       pthat_bin_sigma_gen_mb=list(windows["pthat_bin_sigma_gen"]),
                       pthat_bin_seeds=[int(x) for x in windows["pthat_bin_seeds"]])
    with open(stem + ".json", "w") as f:
        json.dump(summary, f, indent=1)
    print("prod_single:", json.dumps(summary))
    rp.leave_workdir(a, workdir, n == a.events)
    return 0 if n == a.events else 1


if __name__ == "__main__":
    raise SystemExit(main())
