#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/stageD_pp_fullchain.py

Side check of stage D (bug report item 7): Hybrid on p+p in the FULL chain (strings, a small MUSIC fluid in some events)
against the vacuum reference, pTHat 20-22 GeV. PF: local negative pass, no deposition; PFD: deposition 2 GeV as in
Au+Au (holes and deposited partons not returned here, so its soft part is incomplete; compare above 2-3 GeV). PH: the
vacuum reference (no fluid, no thermal partons). Charged, |eta| < 1, per event; standard errors over events; events
with and without a fluid separately.

    python stageD_pp_fullchain.py BASE     # BASE/PF, BASE/PFD (OO_isr_seed*), BASE/PH (pp_isr_vacuum_seed*)

Model results, not vetted.
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys

import numpy as np

CHARGED = np.array([211, 321, 2212, 3222, 3112, 3312, 3334, 11, 13])
PT = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 20])


def per_event(path):
    import h5py
    import hdf5plugin  # noqa: F401
    with h5py.File(path) as f:
        n = int(f.attrs["nunits_written"])
        so, uo = f["hadrons/sample_offsets"][:], f["hadrons/unit_offsets"][: n + 1]
        m = int(so[uo[-1]])
        pid, pst, p = f["hadrons/pid"][:m], f["hadrons/pstat"][:m], f["hadrons/p"][:m].astype(float)
        med = f["units/has_medium"][:n].astype(bool) if "units/has_medium" in f else np.zeros(n, bool)
    pt = np.hypot(p[:, 1], p[:, 2])
    eta = np.arcsinh(p[:, 3] / np.maximum(pt, 1e-12))
    sel = np.isin(np.abs(pid), CHARGED) & (np.abs(eta) < 1)
    net, pos = np.zeros((n, len(PT) - 1)), np.zeros((n, len(PT) - 1))
    for u in range(n):
        k0, k1 = uo[u], uo[u + 1]
        a, b = so[k0], so[k1]
        ns = max(int(k1 - k0), 1)
        s = sel[a:b]
        w = np.where(pst[a:b] < 0, -1.0, 1.0)[s] / ns
        net[u] = np.histogram(pt[a:b][s], PT, weights=w)[0]
        pos[u] = np.histogram(pt[a:b][s], PT, weights=np.clip(w, 0, None))[0]
    return net, pos, med


def mean_err(x):
    return x.mean(0), x.std(0) / np.sqrt(max(len(x) - 1, 1))


def main(argv=None):
    base = (sys.argv[1:] if argv is None else argv)[0]
    res = {"pt_edges": PT.tolist(), "variants": {}}
    hi3 = PT[:-1] >= 3
    lines = []
    for v, pat in (("PH", "PH/pp_isr_vacuum_seed*_hadrons_jet_frag.h5"), ("PF", "PF/OO_isr_seed*_hadrons_jet_frag.h5"),
                   ("PFD", "PFD/OO_isr_seed*_hadrons_jet_frag.h5")):
        files = sorted(glob.glob(os.path.join(base, pat)))
        if not files:
            continue
        N, P, M = zip(*(per_event(f) for f in files))
        net, pos, med = np.vstack(N), np.vstack(P), np.concatenate(M)
        o = {"files": [os.path.basename(f) for f in files], "events": int(len(med)), "fluid_fraction": float(med.mean())}
        for tag, m in (("all", np.ones(len(med), bool)), ("fluid", med), ("no_fluid", ~med)):
            if not m.any():
                continue
            nm, ne = mean_err(net[m])
            pm, pe = mean_err(pos[m])
            y3 = net[m][:, hi3].sum(1)
            o[tag] = {"events": int(m.sum()), "net": nm.tolist(), "net_err": ne.tolist(), "pos": pm.tolist(),
                      "pos_err": pe.tolist(), "net_above3": [float(y3.mean()), float(y3.std() / np.sqrt(max(m.sum() - 1, 1)))]}
        # Hybrid's thermal partons (log summary) and the partners it used (medium export)
        th, part = [], []
        for f in files:
            log = os.path.join(os.path.dirname(f), "run_seed" + re.search(r"seed(\d+)", f).group(1) + ".log")
            if os.path.exists(log):
                mt = re.search(r"thermal samplings (\d+) \(([\d.]+) thermal partons each; surfaces: the hydro's (\d+), "
                               r"SurfaceFinder's (\d+)", open(log, errors="replace").read())
                if mt:
                    th.append([float(x) for x in mt.groups()])
            medf = f.replace("_hadrons_jet_frag.h5", "_hybrid_medium.h5")
            if os.path.exists(medf):
                import h5py
                with h5py.File(medf) as g:
                    t = g["thermal"][:]
                with h5py.File(f) as g:
                    n = int(g.attrs["nunits_written"])
                    hm = g["units/has_medium"][:n].astype(bool)
                for u in range(n):
                    tu = t[t[:, 0] == u]
                    part.append((hm[u], len(tu) / 2.0, float(tu[:, 4].sum()) / 2.0))   # n_frag 2
        if th:
            th = np.array(th)
            o["thermal_samplings"] = th[:, 0].sum()
            o["thermal_partons_per_sampling"] = float((th[:, 0] * th[:, 1]).sum() / max(th[:, 0].sum(), 1))
            o["surfaces_hydro"], o["surfaces_surfacefinder"] = th[:, 2].sum(), th[:, 3].sum()
        if part:
            pa = np.array(part, float)
            for tag, m in (("fluid", pa[:, 0] > 0), ("no_fluid", pa[:, 0] == 0)):
                if m.any():
                    o[f"partners_per_event_{tag}"] = [float(pa[m, 1].mean()), float(pa[m, 2].mean())]
        res["variants"][v] = o
        a = o["all"]
        lines.append(f"{v:4s} events {o['events']:5d}, fluid in {100 * o['fluid_fraction']:.0f} %: net charged above 3 GeV "
                     f"{a['net_above3'][0]:.4f} +- {a['net_above3'][1]:.4f}"
                     + (f" (fluid {o['fluid']['net_above3'][0]:.4f}, no fluid {o['no_fluid']['net_above3'][0]:.4f})"
                        if "fluid" in o and "no_fluid" in o else "")
                     + (f"; thermal samplings {o['thermal_samplings']:.0f} ({o['thermal_partons_per_sampling']:.1f} partons "
                        f"each; surfaces hydro {o['surfaces_hydro']:.0f}, SurfaceFinder {o['surfaces_surfacefinder']:.0f})"
                        if "thermal_samplings" in o else "")
                     + "".join(f"; partners/event {k[19:]} {o[k][0]:.2f} ({o[k][1]:.2f} GeV)" for k in o
                               if k.startswith("partners_per_event")))
    if "PH" in res["variants"]:
        ref = np.array(res["variants"]["PH"]["all"]["net"])
        for v, o in res["variants"].items():
            for tag in ("all", "fluid", "no_fluid"):
                if tag in o:
                    o[tag]["ratio_to_PH"] = (np.array(o[tag]["net"]) / np.where(ref != 0, ref, np.nan)).tolist()
        lines.append("ratio to PH, net charged per pT bin " + str([f"{PT[i]:g}-{PT[i + 1]:g}" for i in range(len(PT) - 1)]))
        for v, o in res["variants"].items():
            for tag in ("all", "fluid", "no_fluid"):
                if tag in o and v != "PH":
                    lines.append(f"  {v:4s} {tag:8s} " + " ".join(f"{x:6.3f}" for x in o[tag]["ratio_to_PH"]))
    os.makedirs(os.path.join(base, "results"), exist_ok=True)
    json.dump(res, open(os.path.join(base, "results", "stageD_pp_fullchain.json"), "w"), indent=1)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
