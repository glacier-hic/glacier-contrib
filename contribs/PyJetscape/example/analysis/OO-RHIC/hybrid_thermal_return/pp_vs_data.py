#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/pp_vs_data.py

The p+p reference spectra against measured p+p at 200 GeV (refs/star_auau200_hadrons/star_hadron_raa.json):
  pp_hadron: STAR nucl-ex/0305015 (PRL 91, 172302) Fig. 1, (h+ + h-)/2, |eta| < 0.5, NSD, 1/(2 pi pT) d2N/dpT deta
  pp_pion:   STAR 1110.0579 (PRL 108, 072302) Fig. 1, (pi+ + pi-)/2, |y| < 0.5, NSD, 1/(2 pi pT) d2N/dpT dy
  pi0:       PHENIX PRD 76, 051106 (ins749394), pi0 |eta| < 0.35, E d3sigma/dp3 (mb GeV^-2; the tune's data), against
             (pi+ + pi-)/2 at |y| < 0.35 (the pi0 are decayed in the files); no sigma_NSD needed
Model: the hard-event hadrons (jet_frag) of one p+p module, d sigma / dpT deta = sum_windows sigma_w / N_w sum_events
dN/dpT deta (mb), converted to the NSD invariant yield with sigma_NSD = 30 mb (STAR's): E d3N/dp3 = d sigma /
(2 pi pT dpT deta) / 30 mb. Only hard scatterings with pTHat in 7-40 GeV are generated (no MPI or underlying event in
the jet_frag hadrons), so the model is a lower bound where windows below 7 GeV (and above 40 GeV) contribute; per bin
the shares of the lowest and the highest generated window are the completeness diagnostic (key share_window_7_9 = the
lowest window's share, kept for old readers; share_lowest, share_highest, share_per_window). Several globs combine sets
generated with different window lists (ppwin.py: windows matched by their edges).
Shape: the model/data ratio divided by its error-weighted mean over --norm-range, and the local slopes
d ln(yield) / dpT of model and data between neighbouring bins.

    python pp_vs_data.py 'DIR/pp_isr_vacuum_seed*_hadrons_jet_frag.h5' ['EXT/...h5'] --name NAME --out OUT.json
Model code, not vetted.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ppwin  # noqa: E402
import star_ppi as SP  # noqa: E402
import stageB_raa as SR  # noqa: E402

SIGMA_NSD = 30.0   # mb
PHENIX = "/home/putschke/prod_test/js-contrib/contribs/PyJetscape/example/analysis/OO-RHIC/data/data.json"   # hard_tune data


def phenix_edges(path=PHENIX):
    d = json.load(open(path))["phenix_pi0"]
    e = d["edges"]
    return np.array([x[0] for x in e] + [e[-1][1]]), d


def one(args):
    path, wloc, gloc, nw = args          # per local window: weight, global window index
    import h5py
    import hdf5plugin  # noqa: F401
    j = json.load(open(SR.REF))
    hb = np.array([p["lo"] for p in j["pp_hadron"]["points"]] + [j["pp_hadron"]["points"][-1]["hi"]])
    pb = np.array([p["lo"] for p in j["pp_pion"]["points"]] + [j["pp_pion"]["points"][-1]["hi"]])
    with h5py.File(path) as f:
        n = int(f.attrs["nunits_written"])
        uo, so = f["hadrons/unit_offsets"][: n + 1], f["hadrons/sample_offsets"][:]
        m = int(so[uo[-1]])
        PID, P = f["hadrons/pid"][:m].copy(), f["hadrons/p"][:m].astype(np.float64)
        sig, pbin = f["units/sigma_gen"][:n], f["units/pthat_bin"][:n].astype(int)
    bad = ~np.isfinite(P).all(1)
    P[bad] = 0.0
    PID[bad] = 0
    xb, _ = phenix_edges()
    out = {"h": np.zeros((nw, len(hb) - 1)), "pi": np.zeros((nw, len(pb) - 1)), "pi0": np.zeros((nw, len(xb) - 1))}
    pt, eta, _ = SP.kin(P)
    ap = np.abs(PID)
    ch = np.isin(ap, SP.CHARGED) & (np.abs(eta) < 0.5)
    ypi = np.abs(SR.rap(P, 0.13957))
    pim = (ap == 211) & (ypi < 0.5)
    pim35 = (ap == 211) & (ypi < 0.35)          # PHENIX pi0 proxy: (pi+ + pi-)/2, |y| < 0.35 (pi0 decayed in the files)
    for u in range(n):
        ew = wloc[pbin[u]]
        g = gloc[pbin[u]]
        a0, a1 = so[uo[u]], so[uo[u + 1]]
        ns = max(int(uo[u + 1] - uo[u]), 1)
        s = slice(a0, a1)
        out["h"][g] += ew / ns * np.histogram(pt[s][ch[s]], hb)[0] / 2
        out["pi"][g] += ew / ns * np.histogram(pt[s][pim[s]], pb)[0] / 2
        out["pi0"][g] += ew / ns * np.histogram(pt[s][pim35[s]], xb)[0] / 2
    return out


def main(argv=None):
    import h5py
    import hdf5plugin  # noqa: F401
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="one or more globs (sets generated with different pTHat windows combine: "
                                                "windows are matched by their edges)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--norm-range", type=float, nargs=2, default=(6.0, 10.0))
    ap.add_argument("-j", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    files = ppwin.expand(a.files)
    windows, wgt, lmap = ppwin.table(files)      # per-window sigma_w / N_w, windows by their edges
    nw = len(windows)
    with Pool(a.j) as pool:
        parts = pool.map(one, [(f, wgt[lmap[f]], lmap[f], nw) for f in files])
    j = json.load(open(SR.REF))
    res = {"name": a.name, "files": len(files), "windows": windows, "window_weight": wgt.tolist(), "sigma_nsd_mb": SIGMA_NSD,
           "norm_range": a.norm_range, "obs": {}}
    nf = len(parts)
    xb, ph = phenix_edges()
    j["phenix_pi0"] = {"source": ph["ref"] + " (hard_tune data.json; normalisation +-9.7 % not in the errors)",
                       "points": [{"lo": float(xb[i]), "hi": float(xb[i + 1]), "value": float(ph["value"][i]),
                                   "stat_syst": float(np.hypot(ph["stat"][i], ph["sys"][i]))} for i in range(len(xb) - 1)]}
    for key, ref in (("h", "pp_hadron"), ("pi", "pp_pion"), ("pi0", "phenix_pi0")):
        pts = j[ref]["points"]
        lo = np.array([p["lo"] for p in pts]); hi = np.array([p["hi"] for p in pts])
        c = 0.5 * (lo + hi); dpt = hi - lo
        val = np.array([p["value"] for p in pts])
        err = np.array([p.get("stat_syst", np.hypot(p.get("stat", 0), p.get("syst", 0))) for p in pts])
        X = np.array([q[key] for q in parts])                      # files x windows x bins
        tot = X.sum((0, 1))
        conv = 1.0 / (2 * np.pi * c * dpt * SIGMA_NSD)               # mb per bin -> NSD invariant yield
        if key == "pi0":
            conv = 1.0 / (2 * np.pi * c * dpt * 0.7)                 # mb per bin -> E d3sigma/dp3 (mb GeV^-2), |y| < 0.35
        model = tot * conv
        jk = np.array([(tot - X[i].sum(0)) * conv for i in range(nf)])
        merr = np.sqrt((nf - 1) / nf * ((jk - jk.mean(0)) ** 2).sum(0))
        share7 = X.sum(0)[0] / np.maximum(tot, 1e-300)                 # lowest generated window
        share_hi = X.sum(0)[-1] / np.maximum(tot, 1e-300)              # highest generated window
        share_w = X.sum(0) / np.maximum(tot, 1e-300)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = model / val
            rerr = r * np.hypot(merr / np.maximum(model, 1e-300), err / val)
            nr = (c >= a.norm_range[0]) & (c <= a.norm_range[1]) & np.isfinite(r) & (rerr > 0)
            w = 1 / rerr[nr] ** 2
            norm = (r[nr] * w).sum() / w.sum() if nr.any() else np.nan
            shape = r / norm
            sl_m = np.diff(np.log(np.maximum(model, 1e-300))) / np.diff(c)
            sl_d = np.diff(np.log(val)) / np.diff(c)
        res["obs"][key] = {"source": j[ref]["source"], "pt_lo": lo.tolist(), "pt_hi": hi.tolist(), "data": val.tolist(),
                           "data_err": err.tolist(), "model": model.tolist(), "model_err": merr.tolist(),
                           "ratio": r.tolist(), "ratio_err": rerr.tolist(), "norm": float(norm),
                           "shape": shape.tolist(), "share_window_7_9": share7.tolist(), "share_lowest": share7.tolist(),
                           "share_highest": share_hi.tolist(), "share_per_window": share_w.tolist(),
                           "slope_model": sl_m.tolist(), "slope_data": sl_d.tolist()}
        sel = c >= 2.0
        print(f"pp_vs_data.py {a.name} {key}: model/data (norm over {a.norm_range} = {norm:.3f}):")
        print("   " + " ".join(f"{c[i]:.2f}:{r[i]:.2f}+-{rerr[i]:.2f}[low {share7[i]:.2f}]" for i in np.where(sel)[0]))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
