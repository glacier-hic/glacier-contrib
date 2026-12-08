"""jetscape.prod.hard -- the hard process of the production drivers: PythiaGun's pTHat windows
(parse, check, open, the final cross sections), the parton rapidity cut, the triggers (Z, photon),
the particle guns (single, dijet), and the checks a hard-process job's options pass.  Until GLACIER
step 4(c) in example/prod_AuAu_0_10_jet/run_prod_jet.py (check_hard_job_args:
run_prod_vacuum.py's check_args)."""

from __future__ import annotations

import os
import sys

from ..workdir import pythia_data_problem, seed_args_problems
from . import xmledit

#: the default user XML of the jet drivers (run_prod_jet.py, run_prod_vacuum.py,
#: run_prod_jet_single.py), in the examples' config/
JET_USER_XML_NAME = "AuAu_MCGlauber_MUSIC_0_10_jet.xml"

def parse_pthat_bins(text: str) -> list:
    """'20-40,50-70' -> [(20.0, 40.0), (50.0, 70.0)].

    PythiaGun hands the edges to Pythia with one decimal (as for pTHatMin/pTHatMax), so
    finer edges are refused rather than silently rounded.
    """
    bins = []
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        lo_hi = part.split("-")
        try:
            if len(lo_hi) != 2:
                raise ValueError
            lo, hi = float(lo_hi[0]), float(lo_hi[1])
        except ValueError:
            raise ValueError(f"--pthat-bins: {part!r} is not MIN-MAX") from None
        if not 0 <= lo < hi:
            raise ValueError(f"--pthat-bins: {part!r} needs 0 <= MIN < MAX")
        for x in (lo, hi):
            if abs(round(x, 1) - x) > 1e-9:
                raise ValueError(f"--pthat-bins: {x:g} has more than one decimal, which "
                                 "PythiaGun would round")
        bins.append((lo, hi))
    if not bins:
        raise ValueError("--pthat-bins: no window given")
    return bins


def check_pthat_bins(a) -> None:
    """--pthat-bins: parse, check against the other options, set --reuse."""
    a.pthat_windows = None
    if a.pthat_bins is None:
        if a.jets_per_bin != 1:
            raise ValueError("--jets-per-bin needs --pthat-bins")
        return
    if a.hard != "pythia":
        raise ValueError("--pthat-bins is for --hard pythia")
    if a.pthat_min is not None or a.pthat_max is not None:
        raise ValueError("--pthat-bins replaces --pthat-min/--pthat-max")
    if a.reuse != 1:
        raise ValueError("--pthat-bins sets --reuse itself (windows x --jets-per-bin); "
                         "give --jets-per-bin instead")
    if a.jets_per_bin < 1:
        raise ValueError("--jets-per-bin must be >= 1")
    a.pthat_windows = parse_pthat_bins(a.pthat_bins)
    a.reuse = len(a.pthat_windows) * a.jets_per_bin
    if a.events % a.reuse:
        raise ValueError(f"--events {a.events} is not a multiple of {a.reuse} (windows x "
                         "--jets-per-bin): the last background would miss windows")


DIJET_ONLY = (("--pgun2-id", "pgun2_id"), ("--pgun2-pt", "pgun2_pt"), ("--pgun2-xj", "pgun2_xj"),
              ("--pgun2-dy", "pgun2_dy"), ("--pgun-fire", "pgun_fire"))


FIRE_CODE = {"both": 0, "first": 1, "second": 2}


def phi_arg(v):
    """--pgun-phi: a number, or 'random'."""
    if str(v).strip().lower() == "random":
        return "random"
    return float(v)


def recoil_id(v):
    """--pgun2-id: 'auto' (None) or a PDG id."""
    if v is None or str(v).strip().lower() == "auto":
        return None
    try:
        return int(v)
    except ValueError:
        raise ValueError(f"--pgun2-id takes 'auto' or a PDG id, got {v!r}")


def check_pgun(a) -> None:
    """--pgun-*: parse --pgun-grid, check against the other options, set --reuse.  For
    pgun-dijet a.pgun_points holds (pT1, y1, pT2, dy)."""
    a.pgun_points = None
    dijet = a.hard == "pgun-dijet"
    given = [o for o, v in (("--pgun-y", a.pgun_y), ("--pgun-phi", a.pgun_phi),
                            ("--pgun-id", a.pgun_id), ("--pgun-grid", a.pgun_grid))
             if v is not None]
    given2 = [o for o, k in DIJET_ONLY if getattr(a, k) is not None]
    if a.hard not in ("pgun", "pgun-dijet"):
        if given or given2 or a.pgun_per_point != 1:
            raise ValueError(", ".join(given + given2 or ["--pgun-per-point"])
                             + " need(s) --hard pgun or pgun-dijet")
        return
    if given2 and not dijet:
        raise ValueError(", ".join(given2) + " need(s) --hard pgun-dijet")
    if dijet:
        a.pgun2_id = recoil_id(a.pgun2_id)
        trig = 21 if a.pgun_id is None else a.pgun_id
        if trig not in (*range(1, 6), *range(-5, 0), 21, 22, 23):
            raise ValueError(f"--pgun-id for pgun-dijet is 1..5, -1..-5, 21, 22 (photon) or "
                             f"23 (Z), got {trig}")
        if a.pgun2_id is None and trig in (22, 23):
            raise ValueError("a photon or Z trigger needs --pgun2-id (1..5, -1..-5 or 21)")
        if a.pgun2_id is not None and a.pgun2_id not in (*range(1, 6), *range(-5, 0), 21):
            raise ValueError(f"--pgun2-id is auto, 1..5, -1..-5 or 21, got {a.pgun2_id}")
        if a.pgun2_pt is not None and a.pgun2_xj is not None:
            raise ValueError("give --pgun2-pt or --pgun2-xj, not both")
        for o, k in (("--pgun2-pt", "pgun2_pt"), ("--pgun2-xj", "pgun2_xj")):
            if getattr(a, k) is not None and not getattr(a, k) > 0:
                raise ValueError(f"{o} must be > 0")
        a.pgun_id = trig
    if a.pgun_grid is None:
        if a.pgun_per_point != 1:
            raise ValueError("--pgun-per-point needs --pgun-grid")
        return
    if a.pgun_y is not None:
        raise ValueError("--pgun-grid gives the rapidities: drop --pgun-y")
    parts = a.pgun_grid.split(":")
    try:
        if len(parts) not in ((2, 3) if dijet else (2,)):
            raise ValueError
        pts = [float(v) for v in parts[0].split(",") if v.strip()]
        ys = [float(v) for v in parts[1].split(",") if v.strip()]
        dys = [float(v) for v in parts[2].split(",") if v.strip()] if len(parts) == 3 else None
    except ValueError:
        raise ValueError("--pgun-grid takes 'pT,pT,...:y,y,...'"
                         + (" (pgun-dijet: + ':dy,dy,...')" if dijet else "")
                         + f", got {a.pgun_grid!r}")
    if not pts or not ys or min(pts) <= 0:
        raise ValueError("--pgun-grid needs at least one pT > 0 and one rapidity")
    if a.reuse != 1:
        raise ValueError("--pgun-grid sets --reuse itself (points x --pgun-per-point); "
                         "give --pgun-per-point instead")
    if a.pgun_per_point < 1:
        raise ValueError("--pgun-per-point must be >= 1")
    if dijet:
        if dys is not None and a.pgun2_dy is not None:
            raise ValueError("--pgun-grid PTS:YS:DYS gives the dy values: drop --pgun2-dy")
        dys = dys or [0.0 if a.pgun2_dy is None else a.pgun2_dy]

        def pt2(pt):
            return a.pgun2_pt if a.pgun2_pt is not None else (
                a.pgun2_xj * pt if a.pgun2_xj is not None else pt)
        a.pgun_points = [(pt, y, pt2(pt), dy) for y in ys for dy in dys for pt in pts]
    else:
        a.pgun_points = [(pt, y) for y in ys for pt in pts]
    a.reuse = len(a.pgun_points) * a.pgun_per_point
    if a.events % a.reuse:
        raise ValueError(f"--events {a.events} is not a multiple of {a.reuse} (points x "
                         "--pgun-per-point): the last background would miss points")


def check_parton_ycut(a) -> None:
    """--parton-ymax / --parton-y-mode against the other options."""
    if a.parton_ymax is None:
        if a.parton_y_mode != "leading":
            raise ValueError("--parton-y-mode needs --parton-ymax")
        return
    if a.hard != "pythia":
        raise ValueError("--parton-ymax is for --hard pythia")
    if not a.parton_ymax > 0:
        raise ValueError(f"--parton-ymax must be > 0, got {a.parton_ymax:g}")


#: --trigger-ymax / --lepton-ptmin / --lepton-etamax -> PythiaGun's XML element
TRIGGER_CUTS = {"trigger_ymax": "triggerYMax", "lepton_ptmin": "leptonPtMin",
                "lepton_etamax": "leptonEtaMax"}


def check_trigger(a) -> None:
    """--trigger and its cuts against the other options (that a cut has trigger Z is
    checked in job_xml, where the template's <trigger> is known)."""
    given = [k for k in TRIGGER_CUTS if getattr(a, k) is not None]
    if a.hard != "pythia" and (given or a.trigger == "Z"):
        raise ValueError("--trigger Z and its cuts are for --hard pythia")
    for k in given:
        if not getattr(a, k) > 0:
            raise ValueError(f"--{k.replace('_', '-')} must be > 0, got {getattr(a, k):g}")


def pthat_bins_text(windows) -> str:
    """The <pTHatBins> text: 'min max min max ...'."""
    return " ".join(f"{lo:g} {hi:g}" for lo, hi in windows)


def configure_pythia_gun(a, pg) -> list:
    """This job's settings in a <PythiaGun> block, in place: the pTHat range or windows, the
    parton rapidity cut, the trigger and its cuts (a template's windows and cuts only with
    the options).  Sets ``a.trigger_kind`` and ``a.min_partons`` (the block's <trigger>,
    <minPartons>) -> the problems found.  Also run_prod_vacuum.py's."""
    problems = []
    if a.pthat_min is not None:
        xmledit.set_value(pg, "pTHatMin", a.pthat_min)
    if a.pthat_max is not None:
        xmledit.set_value(pg, "pTHatMax", a.pthat_max)
    if a.pthat_windows:
        xmledit.set_value(pg, "pTHatBins", pthat_bins_text(a.pthat_windows))
    elif pg.find("pTHatBins") is not None:
        pg.remove(pg.find("pTHatBins"))          # a template's windows: only with --pthat-bins
    if a.parton_ymax is not None:
        xmledit.set_value(pg, "partonYMax", f"{a.parton_ymax:g}")
        xmledit.set_value(pg, "partonYMode", a.parton_y_mode)
    else:                                        # a template's cut: only with --parton-ymax
        for tag in ("partonYMax", "partonYMode"):
            if pg.find(tag) is not None:
                pg.remove(pg.find(tag))
    if a.trigger is not None:
        xmledit.set_text(pg, "trigger", a.trigger)
    for k, tag in TRIGGER_CUTS.items():
        if getattr(a, k) is not None:
            xmledit.set_value(pg, tag, f"{getattr(a, k):g}")
        elif pg.find(tag) is not None:           # a template's cut: only with the option
            pg.remove(pg.find(tag))
    a.trigger_kind = xmledit.text(pg, "trigger") or "none"
    a.min_partons = xmledit.text(pg, "minPartons")
    if a.trigger_kind not in ("none", "Z"):
        problems.append(f"<PythiaGun><trigger> is none or Z, not {a.trigger_kind!r}")
    elif a.trigger_kind != "Z" and any(getattr(a, k) is not None for k in TRIGGER_CUTS):
        problems.append("--trigger-ymax / --lepton-ptmin / --lepton-etamax need trigger Z "
                        "(<trigger>Z</trigger> in <PythiaGun>, or --trigger Z)")
    return problems


def open_pthat_bins(a, jetscape):
    """--pthat-bins / --parton-ymax / trigger Z / <minPartons>: the PythiaGun task, after
    checking that it runs exactly these windows, cuts and trigger.

    A PythiaGun without <pTHatBins>, <partonYMax> or <trigger> would refuse the XML (no
    default in its main XML) or, built otherwise, ignore it, so the build is checked here
    rather than trusted.
    """
    z_gun = a.trigger_kind != "none" or a.min_partons is not None
    if not a.pthat_windows and a.parton_ymax is None and not z_gun:
        return None
    from jetscape import pyjetscape_core as core

    if not getattr(core, "PYTHIA_GUN_HAS_PTHAT_BINS", False):
        sys.exit("run_prod_jet.py: --pthat-bins / --parton-ymax need X-SCAPE's PythiaGun "
                 "with <pTHatBins> (branch N_ptHat_per_hydro) and PyJetscape built against it")
    if a.parton_ymax is not None and not getattr(core, "PYTHIA_GUN_HAS_PARTON_Y_CUT", False):
        sys.exit("run_prod_jet.py: --parton-ymax needs X-SCAPE's PythiaGun with <partonYMax> "
                 "(branch pyGun_eta_cut) and PyJetscape built against it")
    if z_gun and not getattr(core, "PYTHIA_GUN_HAS_Z_TRIGGER", False):
        sys.exit("run_prod_jet.py: <trigger> / <minPartons> need X-SCAPE's PythiaGun with "
                 "the Z trigger (branch zjet) and PyJetscape built against it")
    tasks = {t.GetId(): t for t in jetscape.GetTaskList()}
    gun = tasks.get("PythiaGun")
    if gun is None:
        sys.exit(f"run_prod_jet.py: --pthat-bins / --parton-ymax found no PythiaGun task "
                 f"(tasks: {sorted(tasks)})")
    info = core.pythia_gun_bins(gun)
    got = [tuple(b) for b in info["bins"]]
    if a.pthat_windows and got != [tuple(w) for w in a.pthat_windows]:
        sys.exit(f"run_prod_jet.py: PythiaGun runs the windows {got}, not "
                 f"{a.pthat_windows}")
    if a.parton_ymax is not None and (abs(info["y_max"] - a.parton_ymax) > 1e-12
                                      or info["y_mode"] != a.parton_y_mode):
        sys.exit(f"run_prod_jet.py: PythiaGun cuts |y| < {info['y_max']:g} "
                 f"({info['y_mode']}), not {a.parton_ymax:g} ({a.parton_y_mode})")
    if z_gun:
        want = {"trigger": a.trigger_kind,
                "min_partons": int(a.min_partons) if a.min_partons is not None else 2,
                **{f: getattr(a, k) or 0.0 for k, f in (("trigger_ymax", "trigger_y_max"),
                                                        ("lepton_ptmin", "lepton_pt_min"),
                                                        ("lepton_etamax", "lepton_eta_max"))}}
        got_z = {k: info.get(k) for k in want}
        if any(got_z[k] != v if isinstance(v, (str, int)) else abs(got_z[k] - v) > 1e-12
               for k, v in want.items()):
            sys.exit(f"run_prod_jet.py: PythiaGun runs {got_z}, not {want}")
    print("  pTHat    " + ", ".join(f"window {k}: {lo:g}-{hi:g} GeV (Pythia seed {s})"
                                    for k, ((lo, hi), s) in enumerate(zip(got,
                                                                          info["seeds"]))))
    if a.parton_ymax is not None:
        print(f"  cut      handed-over partons, two hardest, |y| < {a.parton_ymax:g} "
              f"({a.parton_y_mode})")
    if z_gun:
        print(f"  trigger  {trigger_desc(a)}; events need "
              f"{info['min_partons']} parton(s) (leptons do not count)")
    return gun


def trigger_desc(a) -> str:
    """'Z (|y_Z| < 2.4, lepton pT > 20 GeV, |eta| < 2.4)', or 'none'."""
    if a.trigger_kind != "Z":
        return a.trigger_kind
    cuts = ([f"|y_Z| < {a.trigger_ymax:g}"] if a.trigger_ymax is not None else []) \
        + ([f"lepton pT > {a.lepton_ptmin:g} GeV"] if a.lepton_ptmin is not None else []) \
        + ([f"lepton |eta| < {a.lepton_etamax:g}"] if a.lepton_etamax is not None else [])
    return "Z" + (f" ({', '.join(cuts)})" if cuts else "")


def pthat_diag(gun, trigger="none") -> dict:
    """The current event's window, pTHat and weight (and with trigger Z the Z), for diag/
    (and events/)."""
    if gun is None:
        return {}
    import numpy as np
    from jetscape import pyjetscape_core as core

    h = core.hard_process_info(gun)
    d = {"pthat_bin": int(core.pythia_gun_bins(gun)["active"]),
         "pthat": float(h["pthat"]), "event_weight": float(h["event_weight"])}
    if hasattr(core, "hard_partons_numpy"):
        # the partons handed to the framework (what --parton-ymax cuts on), hardest first:
        # pid, px, py, pz, E, pT, y; leptons (a trigger's) are not partons
        hp = core.hard_partons_numpy(gun)
        if hp.shape[1] > 7:                      # the scatter column: the trigger's only
            hp = hp[hp[:, 7] == 0]
        hp = hp[~np.isin(np.abs(hp[:, 0]), LEPTON_PIDS)]
        if len(hp):
            d.update(parton_y_lead=float(hp[0, 6]), parton_pt_lead=float(hp[0, 5]))
            if len(hp) > 1:
                d.update(parton_y_sub=float(hp[1, 6]), parton_pt_sub=float(hp[1, 5]))
    if trigger == "Z":
        from jetscape.hadrons_h5 import z_record
        d.update(z_record(core.pythia_gun_trigger(gun)["leptons"]))
    return d


def open_pgun(a, jetscape):
    """--hard pgun / pgun-dijet: the gun's task, after checking that it runs the asked
    points (a PGun without <points>/<rapidity> would ignore them) -> the task, or None."""
    if a.hard not in ("pgun", "pgun-dijet"):
        return None
    from jetscape import pyjetscape_core as core

    if a.hard == "pgun-dijet":
        return open_pgun_dijet(a, jetscape, core)
    asked = a.pgun_points or ([(a.pgun_pt, a.pgun_y)] if a.pgun_y is not None else None)
    if not getattr(core, "PGUN_HAS_POINTS", False):
        if asked or a.pgun_phi is not None:
            sys.exit("run_prod_jet.py: --pgun-grid / --pgun-y / --pgun-phi need X-SCAPE's PGun "
                     "with <points> (branch liquefier-rest-frame) and PyJetscape built against it")
        return None
    if a.pgun_phi == "random" and not getattr(core, "PGUN_HAS_RANDOM_PHI", False):
        sys.exit("run_prod_jet.py: --pgun-phi random needs X-SCAPE's PGun with <phi>random</phi> "
                 "(branch pgun_random_phi) and PyJetscape built against it")
    tasks = [t for t in jetscape.GetTaskList() if t.GetId() == "PGun"]
    if len(tasks) != 1:
        sys.exit(f"run_prod_jet.py: --hard pgun, but {len(tasks)} PGun task(s)")
    info = core.pgun_points(tasks[0])
    if asked and [tuple(p) for p in info["points"]] != [(float(p), float(y)) for p, y in asked]:
        sys.exit(f"run_prod_jet.py: PGun runs the points {info['points']}, not {asked}")
    if a.pgun_id is not None and int(info["parID"]) != a.pgun_id:
        sys.exit(f"run_prod_jet.py: PGun runs parID {info['parID']}, not {a.pgun_id}")
    if a.pgun_phi == "random" and not info.get("random_phi"):
        sys.exit("run_prod_jet.py: --pgun-phi random, but PGun runs a fixed phi")
    phi_desc = "random per event" if info.get("random_phi") else f"{info['phi']:g}"
    print(f"  gun      PGun parID {int(info['parID'])}, phi {phi_desc}, "
          f"{info['n_points']} (pT, y) point(s): {info['points']}")
    return tasks[0]


def open_pgun_dijet(a, jetscape, core):
    """--hard pgun-dijet: the PGunDiJet task, after checking that it runs what was asked."""
    import numpy as np
    if not getattr(core, "PGUN_HAS_DIJET", False):
        sys.exit("run_prod_jet.py: --hard pgun-dijet needs X-SCAPE's PGunDiJet (branch "
                 "pgun_random_phi) and PyJetscape built against it")
    tasks = [t for t in jetscape.GetTaskList() if t.GetId() == "PGunDiJet"]
    if len(tasks) != 1:
        sys.exit(f"run_prod_jet.py: --hard pgun-dijet, but {len(tasks)} PGunDiJet task(s)")
    info = core.pgun_dijet(tasks[0])
    if a.pgun_points:
        asked = [tuple(float(v) for v in p) for p in a.pgun_points]
    else:
        pt2 = a.pgun2_pt if a.pgun2_pt is not None else (
            a.pgun2_xj * a.pgun_pt if a.pgun2_xj is not None else a.pgun_pt)
        asked = [(float(a.pgun_pt), float(a.pgun_y or 0.0), float(pt2), float(a.pgun2_dy or 0.0))]
    got = [tuple(p) for p in info["points"]]
    if not np.allclose(np.asarray(got), np.asarray(asked), rtol=0, atol=1e-9):
        sys.exit(f"run_prod_jet.py: PGunDiJet runs the points {got}, not {asked}")
    want = {"trigger_id": a.pgun_id, "recoil_id": a.pgun2_id or 0, "fire": a.pgun_fire or "both",
            "random_phi": a.pgun_phi == "random"}
    have = {k: info[k] for k in want}
    if have != want:
        sys.exit(f"run_prod_jet.py: PGunDiJet runs {have}, not {want}")
    phi_desc = "random per event" if info["random_phi"] else f"{info['phi']:g}"
    rec = ("auto" if info["recoil_auto"] else str(info["recoil_id"]))
    print(f"  gun      PGunDiJet trigger parID {info['trigger_id']}"
          + (" (Z -> mu+ mu-)" if info["trigger_id"] == 23 else
             " (photon)" if info["trigger_id"] == 22 else "")
          + f", recoil parID {rec} at phi + pi, fire {info['fire']}, phi {phi_desc}, "
          f"{info['n_points']} (pT1, y1, pT2, dy) point(s): {got}")
    return tasks[0]


def pgun_diag(gun) -> dict:
    """The current event's PGun point and parton (PGunDiJet: trigger and recoil; a Z's
    muons), for diag/ (and events/)."""
    if gun is None:
        return {}
    from jetscape import pyjetscape_core as core

    if gun.GetId() == "PGunDiJet":
        info = core.pgun_dijet(gun)
        tr, rc = info["trigger"], info["recoil"]
        fire = FIRE_CODE[info["fire"]]
        d = {"gun_point": int(info["active"]), "gun_pt": tr["pt"], "gun_y": tr["y"],
             "gun_phi": tr["phi"], "gun_id": tr["id"], "gun2_id": rc["id"],
             "gun2_pt": rc["pt"], "gun2_y": rc["y"], "gun2_phi": rc["phi"], "gun_fire": fire}
        partons = ([tr] if fire != 2 and not info["boson"] else []) + ([rc] if fire != 1 else [])
        partons.sort(key=lambda o: -o["pt"])
        for tag, o in zip(("lead", "sub"), partons):
            d[f"parton_y_{tag}"], d[f"parton_pt_{tag}"] = o["y"], o["pt"]
        if info["trigger_id"] == 23:
            from jetscape.hadrons_h5 import z_record
            d.update(z_record(info["leptons"]))
        return d
    info = core.pgun_points(gun)
    k = int(info["active"])
    pt, y = info["points"][k]
    return {"gun_point": k, "gun_pt": float(pt), "gun_y": float(y),
            "gun_phi": float(info.get("phi_event", info["phi"])),
            "parton_y_lead": float(y), "parton_pt_lead": float(pt)}


#: |pid| of the leptons PythiaGun hands over (a Z's decay; Parton::isLepton)
LEPTON_PIDS = (11, 13)


def pthat_windows_final(gun) -> dict:
    """Each window's final Pythia cross section etc., as file attributes."""
    import numpy as np
    from jetscape import pyjetscape_core as core

    info = core.pythia_gun_bins(gun)
    out = {"pthat_bins": np.asarray(info["bins"], dtype=np.float64),
           "pthat_bin_sigma_gen": np.asarray(info["sigma_gen"], dtype=np.float64),
           "pthat_bin_sigma_err": np.asarray(info["sigma_err"], dtype=np.float64),
           "pthat_bin_n_accepted": np.asarray(info["n_accepted"], dtype=np.int64),
           "pthat_bin_seeds": np.asarray(info["seeds"], dtype=np.int64)}
    if info.get("y_max", 0) > 0 or info.get("trigger", "none") != "none":
        # sigma_gen is Pythia's x kept/tried; the raw values count the rejected events
        out.update(pthat_bin_n_tried=np.asarray(info["n_tried"], dtype=np.int64),
                   pthat_bin_n_kept=np.asarray(info["n_kept"], dtype=np.int64),
                   pthat_bin_acceptance=np.asarray(info["acceptance"], dtype=np.float64),
                   pthat_bin_sigma_gen_raw=np.asarray(info["sigma_gen_raw"],
                                                      dtype=np.float64),
                   pthat_bin_sigma_err_raw=np.asarray(info["sigma_err_raw"],
                                                      dtype=np.float64))
    return out


def check_hard_job_args(a) -> None:
    """The options against each other (sys.exit), with run_prod_jet.py's checks."""
    a.hard, a.reuse, a.jets_per_bin = "pythia", 1, 1
    problems = seed_args_problems(a)
    if a.events < 1:
        problems.append("--events must be >= 1")
    if a.n_frag < 1:
        problems.append("--n-frag must be >= 1")
    for k in ("hadron_keep_bits_p", "hadron_keep_bits_x"):
        v = getattr(a, k)
        if v is not None and not 1 <= v <= 23:
            problems.append(f"--{k.replace('_', '-')} must be 1..23")
    if a.eta_max is not None and not a.eta_max > 0:
        problems.append("--eta-max must be > 0")
    from jetscape import hadronizer as hz
    hz.check_decay_level_args(os.path.basename(sys.argv[0]) or "run_prod_vacuum.py",
                              a.decay_level, charged=a.charged, eta_max=a.eta_max)
    try:
        if a.pthat_bins is not None:
            k = len(parse_pthat_bins(a.pthat_bins))
            if a.events % k:
                raise ValueError(f"--events {a.events} is not a multiple of the {k} pTHat "
                                 f"windows (event i uses window i mod {k})")
        check_pthat_bins(a)
        check_parton_ycut(a)
        check_trigger(a)
    except ValueError as exc:
        problems.append(str(exc))
    pythia = pythia_data_problem()
    if pythia:
        problems.append(pythia)
    if problems:
        sys.exit("run_prod_vacuum.py: cannot start:\n  " + "\n  ".join(problems))
