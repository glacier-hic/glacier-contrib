#!/usr/bin/env python3
"""
diag_width.py -- why the 2D rebuild's hadron wake is narrower in Delta y than the 3D one: the
diagnostics D1-D3 of the width correction (README), from a 3D replay of a 2D job's events.

    python diag_width.py OUT/gluon40_y0/wake_2d_seed0002 [--events 10] [-o diag.npz]

Per event and at tau = 2, 3, 4, 6, 8 fm/c (the 2D fields' times):
D1  the wake's energy per eta_s slice, tau T^{tau tau} of the jet leg minus the background summed
    over the plane (profile), to set against the Gram-Charlier rebuild from the 2D moments
D2  its longitudinal flow: per slice the eta momentum tau^2 T^{tau eta} = (e + P) u^tau (tau u^eta)
    (Pi; the boost-invariant background has none) and the enthalpy (e + P) (u^tau)^2 tau of the
    jet leg minus the background (H): y_L = Pi / H is the wake's longitudinal rapidity relative to
    the Bjorken flow, against u = eta_s - eta_c
D3  the direct hadrons (smooth Cooper-Frye, phi integrated) of the 3D jet minus background
    surface at y, and the same with the surfaces' longitudinal flow relative to Bjorken set to 0
    (u^eta = 0, u^tau from normalisation): if the flow broadens the wake, the second is narrower;
    with --tilt also without the surface normal's eta component (d sigma_eta = 0), alone and
    together with the flow

Output: an npz with the arrays and the events' eta_c, gun_y.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ref3d  # noqa: E402

scf, lr = ref3d.scf, ref3d.lr


def main(argv=None):
    import h5py

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stem")
    p.add_argument("--events", type=int, default=10)
    p.add_argument("--eta-max", type=float, default=5.0, dest="eta_max")
    p.add_argument("--deta", type=float, default=0.2)
    p.add_argument("--dy", type=float, default=0.1)
    p.add_argument("--y-half", type=float, default=3.0, dest="y_half")
    p.add_argument("-o", "--out", default=None)
    p.add_argument("--tilt", action="store_true",
                   help="D3 also without the surfaces' tilt in eta_s (d sigma_eta = 0), alone and "
                        "with the flow removed")
    a = p.parse_args(argv)
    n_eta = int(round(2 * a.eta_max / a.deta))
    with h5py.File(a.stem + "_surfaces.h5", "r") as f:
        job_xml = f.attrs["prod_user_xml"]
        job_xml = job_xml.decode() if isinstance(job_xml, bytes) else job_xml
        ev = {k: f["events"][k][:] for k in f["events"]}
        off = f["droplets/offsets"][:]
        drops_all = f["droplets/data"][:]
        taus_keep = f["fields"].attrs["tau"][:]
    n_ev = min(a.events, len(ev["event"]))
    out = a.out or a.stem + "_diag_width.npz"

    import jetscape as js
    from jetscape import pyjetscape_core as core
    from jetscape.bulk_sources import event_array

    work = tempfile.mkdtemp(prefix="diag_", dir=os.path.dirname(os.path.abspath(a.stem)))
    root = ET.fromstring(ref3d.replay_xml(job_xml, n_eta, a.deta))
    ref3d._set(root, "nEvents", n_ev)
    xml_path = os.path.join(work, "diag.xml")
    with open(xml_path, "w") as fx:
        fx.write(ET.tostring(root, encoding="unicode"))
    P = lr.pressure_of()
    R = {"profile": [], "Pi": [], "H": [], "spec": [], "spec_noflow": [], "spec_notilt": [],
         "spec_noflow_notilt": []}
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
        jet_scape.ExecInit()
        for i in range(n_ev):
            t0 = time.time()
            liq.ClearTask()
            liq.add_droplets_numpy(np.ascontiguousarray(drops_all[off[i]:off[i + 1], :8]))
            jet_scape.ExecPerEvent()
            ab, src, _ = event_array(bg, "native")
            aj, _, _ = event_array(jet, "native")
            etas = src.eta_min + src.deta * np.arange(ab.shape[3])
            taus = src.tau_min + src.dtau * np.arange(min(len(ab), len(aj)))
            ks = [int(np.argmin(np.abs(taus - t))) for t in taus_keep]
            ch, sh = np.cosh(etas), np.sinh(etas)

            def parts(fr, tau):
                e, vx, vy, vz = (fr[..., c].astype(np.float64) for c in range(4))
                g = 1.0 / np.sqrt(1.0 - np.clip(vx * vx + vy * vy + vz * vz, 0, 1 - 1e-12))
                p = P(e)
                ut = g * (ch - vz * sh)                  # u^tau
                ue = g * (vz * ch - sh)                  # tau u^eta
                w = e + p
                ttt = w * ut * ut - p
                sdx = src.dx * src.dy
                return (ttt.sum((0, 1)) * tau * sdx, (w * ut * ue).sum((0, 1)) * tau * sdx,
                        (w * ut * ut).sum((0, 1)) * tau * sdx)

            prof, pi, hh = [], [], []
            for k in ks:
                pj, pb = parts(aj[k], taus[k]), parts(ab[k], taus[k])
                prof.append(pj[0] - pb[0])
                pi.append(pj[1] - pb[1])
                hh.append(pj[2] - pb[2])
            R["profile"].append(prof)
            R["Pi"].append(pi)
            R["H"].append(hh)
            del ab, aj
            cj = np.asarray(jet.surface_to_numpy(), np.float64)
            cb = np.asarray(bg.surface_to_numpy(), np.float64)

            def noflow(c):
                c = c.copy()
                c[:, 11] = 0.0                                          # u^eta (MUSIC: tau u^eta)
                c[:, 8] = np.sqrt(1.0 + c[:, 9] ** 2 + c[:, 10] ** 2)   # u^tau
                return c

            y_gun = float(ev["gun_y"][i])
            ys = np.arange(-a.y_half, a.y_half + 1e-9, a.dy) + y_gun
            scf.Y_HALF, scf.NY = 0.5 * a.dy, 3
            R["spec"].append([scf.spectra(cj, yy) - scf.spectra(cb, yy) for yy in ys])
            cjn, cbn = noflow(cj), noflow(cb)
            R["spec_noflow"].append([scf.spectra(cjn, yy) - scf.spectra(cbn, yy) for yy in ys])

            def notilt(c):
                c = c.copy()
                c[:, 7] = 0.0                     # d sigma_eta: the surface's tilt in eta_s
                return c

            if a.tilt:
                cjt, cbt = notilt(cj), notilt(cb)
                R["spec_notilt"].append([scf.spectra(cjt, yy) - scf.spectra(cbt, yy) for yy in ys])
                cjb, cbb = notilt(cjn), notilt(cbn)
                R["spec_noflow_notilt"].append([scf.spectra(cjb, yy) - scf.spectra(cbb, yy)
                                                for yy in ys])
            jet_scape.ClearPerEvent()
            print(f"diag_width: event {i + 1}/{n_ev} in {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(out, taus=np.array([taus[k] for k in ks]), etas=etas,
                        profile=np.array(R["profile"]), Pi=np.array(R["Pi"]), H=np.array(R["H"]),
                        dy=np.arange(-a.y_half, a.y_half + 1e-9, a.dy), pt=scf.PT_GRID,
                        spec=np.array(R["spec"]), spec_noflow=np.array(R["spec_noflow"]),
                        spec_notilt=np.array(R["spec_notilt"]),
                        spec_noflow_notilt=np.array(R["spec_noflow_notilt"]),
                        eta_c=ev["eta_c"][:n_ev], eta_var=ev["eta_var"][:n_ev],
                        gun_y=ev["gun_y"][:n_ev])
    import shutil
    shutil.rmtree(work, ignore_errors=True)
    print(f"diag_width: -> {out} ({time.time() - t_job:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
