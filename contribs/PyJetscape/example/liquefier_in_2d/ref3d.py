#!/usr/bin/env python3
"""
ref3d.py -- the 3D reference of a 2+1D moment-leg job: every event again in boost-invariant
3+1D hydro, with the same medium and the same droplets, so that the 2D rebuild and the 3D wake
differ only by the projection (and the non-linearity it neglects).

    python ref3d.py OUT/case/wake_2d_seed0001 [--eta-max 5 --deta 0.2] [--oversample 50]

Input: the job of run_prod_wake_2d.py --write-surfaces (<stem>_surfaces.h5: its job XML, every
event's droplets, eta_c).  The replay job is that XML without <Hard>, <Eloss> and the moment
legs (the same TRENTo + free-streaming events, the medium's tasks come first), the background
MUSIC_1 and the jet leg MUSIC_2 in 3+1D: the boost-invariant initial state extruded to
2 eta_max / deta cells in eta_s (<Hydro><MUSIC><extrude_eta>), a CausalLiquefier in its 3D
mode attached to MUSIC_2 by hand and given each event's droplets.

Output <stem>_ref3d.h5:
    curves/M{0,1,2}   (events, ntau): the eta_s moments about eta_c of the jet leg minus the
                      background in tau T^{tau tau} (ideal part), summed over the plane
                      [GeV], against curves/tau
    maps/M{0,1,2}     (events, len(--taus), nx, ny): the same per transverse cell [GeV/fm^2]
    smooth/wake       (events, y, species, pT, dphi): direct pi+, K+, p of jet minus
                      background surface (smooth Cooper-Frye, smooth_phi.py), at rapidity
                      smooth/y and azimuth phi_gun + smooth/dphi
and <stem>_ref3d_hadrons_{bulk_jet,bulk_bg}.h5: iSS on the 3D surfaces, --oversample samples,
correlated sampling with common seeds (sample k of the jet leg pairs with sample k of the
background), one unit per event.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXAMPLE, "..", "python"))

_spec = importlib.util.spec_from_file_location(
    "_smooth_cf", os.path.join(EXAMPLE, "liquefier_frame_test", "smooth_cf.py"))
scf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scf)
sys.path.insert(0, HERE)
from smooth2d import DPHI  # noqa: E402
from smooth_phi import spectra_phi  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "_replay", os.path.join(EXAMPLE, "liquefier_frame_test", "liquefier_replay.py"))
lr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lr)

LEG_TAGS = ("MUSIC_3", "MUSIC_4", "MUSIC_5", "MUSIC_6", "MUSIC_7", "MUSIC_8")
DROP_TAGS = ("droplet_weight", "droplet_weight_eta_c", "droplet_weight_kernel_moments",
             "eta_moment_leg", "eta_moment_background", "restart_from", "checkpoint_tau")


def _set(parent, tag, value):
    n = parent.find(tag)
    if n is None:
        n = ET.SubElement(parent, tag)
    n.text = str(value)
    return n


def replay_xml(job_xml, n_eta, deta):
    """The 2D job's XML as the 3D replay job (see the module docstring)."""
    root = ET.fromstring(job_xml)
    for tag in ("Hard", "Eloss", "JetHadronization", "SoftParticlization"):
        for el in root.findall(tag):
            root.remove(el)
    for h in root.findall("Hydro"):
        name = h.findtext("MUSIC/name", "").strip()
        if name not in ("MUSIC_1", "MUSIC_2"):
            root.remove(h)
            continue
        _set(h, "AddLiquefier", "false")                # attached by hand
        m = h.find("MUSIC")
        for tag in DROP_TAGS:
            for el in m.findall(tag):
                m.remove(el)
        _set(m, "dump_hydro_only", 1)
        _set(m, "store_evolution", 1)
        _set(m, "freeze_out_surface", 1)
        _set(m, "skip_surface", 0)
        _set(m, "surface_in_memory", 1)
        if name == "MUSIC_1":
            _set(m, "extrude_eta", n_eta)
            _set(m, "extrude_deta", deta)
            _set(m, "output_evolution_to_memory", 1)
    pre = root.find("Preequilibrium")
    if pre is not None:
        _set(pre, "evolutionInMemory", 0)              # no energy loss reads the medium
    return ET.tostring(root, encoding="unicode")


def ttt(frame, etas, pressure):
    """tau T^{tau tau} / tau = T^{tau tau} (ideal part) of a frame (nx, ny, neta, 4) with lab
    (e, vx, vy, vz) at the cells' eta_s."""
    e, vx, vy, vz = (frame[..., c].astype(np.float64) for c in range(4))
    g2 = 1.0 / (1.0 - np.clip(vx * vx + vy * vy + vz * vz, 0, 1 - 1e-12))
    p = pressure(e)
    ch, sh = np.cosh(etas), np.sinh(etas)
    utau2 = g2 * (ch - vz * sh) ** 2
    return (e + p) * utau2 - p


def main(argv=None):
    import h5py

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stem", help="the 2D job's output stem (<stem>_surfaces.h5)")
    p.add_argument("--eta-max", type=float, default=5.0, dest="eta_max",
                   help="3D grid |eta_s| < ETA (default 5)")
    p.add_argument("--deta", type=float, default=0.2, help="3D eta_s cell (default 0.2)")
    p.add_argument("--taus", default="2,4,8", help="tau of the stored maps [fm/c]")
    p.add_argument("--oversample", type=int, default=50, help="iSS samples per surface")
    p.add_argument("--hadronize-seed", type=int, default=1, dest="hadronize_seed")
    p.add_argument("--hadronize-xml", default=os.path.join(EXAMPLE, "config", "hadronize.xml"),
                   dest="hadronize_xml")
    p.add_argument("--no-hadrons", action="store_true", dest="no_hadrons")
    p.add_argument("--y-range", default="-3,5", dest="y_range")
    p.add_argument("--dy", type=float, default=0.2)
    p.add_argument("--events", type=int, default=None)
    p.add_argument("--backend", default="auto", choices=("auto", "torch", "numpy"))
    a = p.parse_args(argv)
    taus_keep = [float(v) for v in a.taus.split(",")]
    n_eta = int(round(2 * a.eta_max / a.deta))
    surf = a.stem + "_surfaces.h5"
    with h5py.File(surf, "r") as f:
        job_xml = f.attrs["prod_user_xml"]
        job_xml = job_xml.decode() if isinstance(job_xml, bytes) else job_xml
        ev = {k: f["events"][k][:] for k in f["events"]}
        off = f["droplets/offsets"][:]
        drops_all = f["droplets/data"][:]
        uuid = f.attrs.get("source_uuid", "00000000-0000-0000-0000-000000000000")
        uuid = uuid.decode() if isinstance(uuid, bytes) else str(uuid)
    n_ev = len(ev["event"]) if a.events is None else min(a.events, len(ev["event"]))
    print(f"ref3d: {a.stem}: {n_ev} event(s), 3D grid |eta_s| < {a.eta_max:g} in {n_eta} cells "
          f"of {a.deta:g}")

    import jetscape as js
    from jetscape import hadronizer as hz
    from jetscape import pyjetscape_core as core
    from jetscape.bulk_sources import event_array

    out_dir = os.path.dirname(os.path.abspath(a.stem))
    work = tempfile.mkdtemp(prefix="ref3d_", dir=out_dir)
    xml_path = os.path.join(work, "ref3d.xml")
    root = ET.fromstring(replay_xml(job_xml, n_eta, a.deta))
    _set(root, "nEvents", n_ev)
    with open(xml_path, "w") as fx:
        fx.write(ET.tostring(root, encoding="unicode"))
    pressure = lr.pressure_of()
    y = np.arange(*(float(v) for v in a.y_range.split(",")), a.dy)
    y = np.append(y, y[-1] + a.dy)
    out = a.stem + "_ref3d.h5"
    res = {"M0": [], "M1": [], "M2": [], "maps": [], "smooth": [], "tau": None}
    t_job = time.time()
    with js.JobDir(work, xml_path) as job:
        jet_scape = js.JetScapePerEvent()
        jet_scape.SetXMLMainFileName(job.main_xml)
        jet_scape.SetXMLUserFileName(job.user_xml)
        jet_scape.Init()
        legs = {t.GetId(): t for t in jet_scape.GetTaskList()}
        bg, jet = legs["MUSIC_1"], legs["MUSIC_2"]
        liq = core.CausalLiquefier()
        jet.add_a_liquefier(liq)
        h = None
        if not a.no_hadrons:
            hroot = ET.parse(a.hadronize_xml).getroot()
            hz.configure_hadronize_xml(hroot, xscape=os.environ.get("XSCAPE", ""),
                                       seed=a.hadronize_seed, n_events=1,
                                       oversample=a.oversample, keep_primaries=0,
                                       correlated=True)
            soft = hroot.find("SoftParticlization")
            _set(soft.find("iSS"), "decay_vertex_at_production", 1)
            n_task = core.next_task_number()
            core.xml_add_user_blocks("<jetscape>" + ET.tostring(soft, encoding="unicode")
                                     + "</jetscape>")
            iss = core.create_module("iSS")
            iss.Init()
            core.set_next_task_number(n_task)
            h = hz.Hadronizer(core, iss=iss, base_seed=a.hadronize_seed,
                              prod=hz.uuid_key(uuid), common_seeds=True)
            for tag in ("bulk_jet", "bulk_bg"):
                h.open(tag, f"{a.stem}_ref3d_hadrons_{tag}.h5", n_samples=a.oversample,
                       attrs={"ref3d": True, "source": os.path.basename(a.stem),
                              "extrude_eta": n_eta, "extrude_deta": a.deta,
                              "generator": "iSS (3D reference)",
                              "decay_vertex_at_production": True},
                       eta_max=None, positions=True, initiators=False)
        jet_scape.ExecInit()
        for i in range(n_ev):
            t0 = time.time()
            liq.ClearTask()
            d = drops_all[off[i]:off[i + 1]]
            liq.add_droplets_numpy(np.ascontiguousarray(d[:, :8]))
            jet_scape.ExecPerEvent()
            eta_c = float(ev["eta_c"][i])
            arr_b, src, _ = event_array(bg, "native")
            arr_j, srcj, _ = event_array(jet, "native")
            n = min(arr_b.shape[0], arr_j.shape[0])
            etas = src.eta_min + src.deta * np.arange(arr_b.shape[3])
            taus = src.tau_min + src.dtau * np.arange(n)
            u = etas - eta_c
            cur = np.zeros((3, n))
            maps = np.zeros((len(taus_keep), 3, arr_b.shape[1], arr_b.shape[2]), np.float32)
            keep = {int(np.argmin(np.abs(taus - t))): j for j, t in enumerate(taus_keep)}
            for k in range(n):
                dT = (ttt(arr_j[k], etas, pressure) - ttt(arr_b[k], etas, pressure)) * taus[k]
                for m in range(3):
                    mm = (dT * u ** m).sum(axis=2) * src.deta          # per cell [GeV/fm^2]
                    cur[m, k] = mm.sum() * src.dx * src.dy
                    if k in keep:
                        maps[keep[k], m] = mm
            del arr_b, arr_j
            res["tau"] = taus if res["tau"] is None or len(taus) < len(res["tau"]) else res["tau"]
            for m in range(3):
                res[f"M{m}"].append(cur[m])
            res["maps"].append(maps)
            cj = np.asarray(jet.surface_to_numpy(), np.float32)
            cb = np.asarray(bg.surface_to_numpy(), np.float32)
            phi0 = float(ev["gun_phi"][i]) if "gun_phi" in ev else 0.0
            sm = np.array([spectra_phi(cj, float(yc), phi0 + DPHI, eta_cut=3.0, backend=a.backend)
                           - spectra_phi(cb, float(yc), phi0 + DPHI, eta_cut=3.0,
                                         backend=a.backend) for yc in y])
            res["smooth"].append(sm)                   # (y, species, pT, dphi)
            if h is not None:
                seed = h.seed("bulk_bg", i)
                h.bulk("bulk_jet", i, cj, seed, a.oversample, event=i,
                       eta_c=eta_c, **{k: float(ev[k][i]) for k in ("gun_y", "gun_phi", "gun_pt")
                                       if k in ev})
                h.bulk("bulk_bg", i, cb, seed, a.oversample, event=i)
            jet_scape.ClearPerEvent()
            dpt = scf.PT_GRID[1] - scf.PT_GRID[0]
            dndy = (sm[:, 0].sum(-1) * (DPHI[1] - DPHI[0]) * scf.PT_GRID).sum(-1) * dpt
            print(f"ref3d: event {i + 1}/{n_ev} in {time.time() - t0:.0f} s: {len(d)} droplets, "
                  f"M0(tau={taus[min(n - 1, int(round((4 - taus[0]) / src.dtau)))]:.1f}) "
                  f"{cur[0, min(n - 1, int(round((4 - taus[0]) / src.dtau)))]:.2f} GeV, "
                  f"pi+ wake mean y {np.sum(y * dndy) / np.sum(dndy):+.3f}, "
                  f"int dy {np.sum(dndy) * a.dy:+.3f}", flush=True)
        if h is not None:
            h.close(complete=True)
    nt = min(len(c) for c in res["M0"])
    with h5py.File(out, "w") as f:
        f.attrs.update({"source": os.path.basename(a.stem), "extrude_eta": n_eta,
                        "extrude_deta": a.deta, "eta_max": a.eta_max,
                        "wall_s": time.time() - t_job,
                        "liquefier": json.dumps(liq.params())})
        f["curves/tau"] = res["tau"][:nt]
        for m in range(3):
            f[f"curves/M{m}"] = np.array([c[:nt] for c in res[f"M{m}"]])
        mp = np.array(res["maps"])                    # (events, taus, 3, nx, ny)
        f["maps/tau"] = np.array(taus_keep)
        for m in range(3):
            f[f"maps/M{m}"] = mp[:, :, m]
        f["smooth/y"] = y
        f["smooth/pt"] = scf.PT_GRID
        f["smooth/wake"] = np.array(res["smooth"])     # (events, y, species, pT, dphi)
        f["smooth/dphi"] = DPHI
        f["smooth/species"] = np.array([s[0] for s in scf.SPECIES], dtype="S")
    print(f"ref3d: -> {out} ({time.time() - t_job:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
