#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/pp_jets.py

p+p jet spectra of one hadronization set (jet_frag files, seven pTHat windows), with the per-window weights sigma_w / N_w
(star_ppi.window_weights; every fragmentation sample one realisation, 1/n_samples):
  full jets  STAR (arXiv:2603.28695, HEPData ins3137518; hard_tune/observables.py's definition): anti-kT R = 0.5 on the
             visible final particles (all but neutrinos) with pT > 0.2 GeV, |eta| < 1.5; at least one charged
             constituent; pT corrected for the underlying event with two off-axis cones (+-pi/2 in phi, same eta, R);
             |eta_jet| < 0.5 and 0.5-0.9; d2sigma/dpT deta in pb/GeV
  charged jets  STAR's definition (stageB_jet.py): anti-kT R = 0.2, 0.3, 0.4 on charged hadrons with pT > 0.2 GeV,
             |eta| < 1, |eta_jet| < 1 - R; all jets and with a constituent above 5 GeV; d2sigma/dpT deta in mb/GeV
Decays as in the files: pi0 decayed (its photons are visible particles of the full jets), Lambda, Sigma, Xi, Omega and
K0S final; n, K0L final (visible, as in the hard tune).
Errors: jackknife over files.

    python pp_jets.py 'FILES' ['EXT_FILES'] --name NAME --out OUT.json [-j 6]
Several globs combine sets generated with different pTHat window lists (windows matched by their edges, ppwin.py); per
bin the share of every window (share_per_window, share_lowest, share_highest) is the completeness diagnostic.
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

DATA = "/home/putschke/prod_test/js-contrib/contribs/PyJetscape/example/analysis/OO-RHIC/data/data.json"
CHREF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "refs", "star_auau200_chjet", "star_chjet_raa.json")
INVISIBLE = (12, 14, 16)
RS = (0.2, 0.3, 0.4)


def edges_full():
    d = json.load(open(DATA))["star_jets_eta0"]
    e = np.asarray(d["edges"], float)
    return np.append(e[:, 0], e[-1, 1])


def edges_ch():
    j = json.load(open(CHREF))["centrality"]["0-10"]
    return {R: np.array([p["lo"] for p in j[f"R{R}"]] + [j[f"R{R}"][-1]["hi"]]) for R in RS}


def one(args):
    path, wloc, gloc, nw = args
    import awkward as ak
    import fastjet
    import h5py
    import hdf5plugin  # noqa: F401
    EF, EC = edges_full(), edges_ch()
    with h5py.File(path) as f:
        n = int(f.attrs["nunits_written"])
        uo, so = f["hadrons/unit_offsets"][: n + 1], f["hadrons/sample_offsets"][:]
        m = int(so[uo[-1]])
        PID, P = f["hadrons/pid"][:m], f["hadrons/p"][:m].astype(np.float64)
        pbin = f["units/pthat_bin"][:n].astype(int)
    ok = np.isfinite(P).all(1)
    nsamp = np.diff(uo)
    k_of = np.repeat(np.arange(int(uo[-1])), np.diff(so[: uo[-1] + 1]))                 # sample index of each hadron row
    unit_of_sample = np.repeat(np.arange(n), nsamp)
    w_sample = np.array([wloc[pbin[u]] for u in unit_of_sample]) / np.maximum(nsamp[unit_of_sample], 1)
    g_sample = np.array([gloc[pbin[u]] for u in unit_of_sample], int)
    pt, eta, phi = SP.kin(np.where(ok[:, None], P, 0.0))
    charged = np.isin(np.abs(PID), SP.CHARGED)
    out = {"full_eta0": np.zeros((nw, len(EF) - 1)), "full_eta1": np.zeros((nw, len(EF) - 1))}
    for R in RS:
        out[f"ch_R{R}_nocut"] = np.zeros((nw, len(EC[R]) - 1))
        out[f"ch_R{R}_lead5"] = np.zeros((nw, len(EC[R]) - 1))

    def fill(key, x, edges, smp):
        for g in range(nw):
            m = g_sample[smp] == g
            if m.any():
                out[key][g] += np.histogram(x[m], edges, weights=w_sample[smp][m])[0]
    ns = int(uo[-1])                                   # samples in the file

    def cluster(keep, R, min_pt):
        idx = np.where(keep)[0]
        smp = k_of[idx]
        cnt = np.bincount(smp, minlength=ns)
        parts = ak.zip({"px": ak.unflatten(P[idx, 1], cnt), "py": ak.unflatten(P[idx, 2], cnt),
                        "pz": ak.unflatten(P[idx, 3], cnt), "E": ak.unflatten(P[idx, 0], cnt)})
        cs = fastjet.ClusterSequence(parts, fastjet.JetDefinition(fastjet.antikt_algorithm, R))
        jets = cs.inclusive_jets(min_pt=min_pt)
        cons = cs.constituent_index(min_pt=min_pt)
        return idx, cnt, jets, cons

    # full jets (hard_tune definition)
    keepF = ok & ~np.isin(np.abs(PID), INVISIBLE) & (pt > 0.2) & (np.abs(eta) < 1.5)
    idx, cnt, jets, cons = cluster(keepF, 0.5, 4.0)
    off = np.concatenate([[0], np.cumsum(cnt)])
    nj = ak.to_numpy(ak.num(jets))
    if nj.sum():
        jpx, jpy, jpz = (ak.to_numpy(ak.flatten(jets[k])) for k in ("px", "py", "pz"))
        js = np.repeat(np.arange(ns), nj)
        jpt = np.hypot(jpx, jpy)
        jp = np.sqrt(jpx ** 2 + jpy ** 2 + jpz ** 2)
        jeta = 0.5 * np.log(np.clip(jp + jpz, 1e-12, None) / np.clip(jp - jpz, 1e-12, None))
        jphi = np.arctan2(jpy, jpx)
        J = len(jpt)
        ncon = ak.to_numpy(ak.flatten(ak.num(cons, axis=2)))
        cidx = ak.to_numpy(ak.flatten(cons, axis=None)).astype(np.int64)
        cjet = np.repeat(np.arange(J), ncon)
        has_ch = np.bincount(cjet, weights=charged[idx[off[js[cjet]] + cidx]], minlength=J) > 0
        npart = cnt[js]
        pj = np.repeat(np.arange(J), npart)
        pidx = idx[off[js[pj]] + (np.arange(npart.sum()) - np.repeat(np.cumsum(npart) - npart, npart))]
        deta2 = (eta[pidx] - jeta[pj]) ** 2
        rho = np.zeros(J)
        area = np.pi * 0.25
        for sgn in (1.0, -1.0):
            dphi = np.mod(phi[pidx] - jphi[pj] - sgn * np.pi / 2 + np.pi, 2 * np.pi) - np.pi
            inc = (deta2 + dphi ** 2) < 0.25
            rho += np.bincount(pj[inc], weights=pt[pidx[inc]], minlength=J) / area / 2.0
        ptc = jpt - area * rho
        for name, lo, hi in (("full_eta0", 0.0, 0.5), ("full_eta1", 0.5, 0.9)):
            sel = has_ch & (np.abs(jeta) >= lo) & (np.abs(jeta) < hi)
            fill(name, ptc[sel], EF, js[sel])
    # charged jets (STAR)
    keepC = ok & charged & (pt > 0.2) & (np.abs(eta) < 1)
    for R in RS:
        idx, cnt, jets, cons = cluster(keepC, R, 3.0)
        off = np.concatenate([[0], np.cumsum(cnt)])
        nj = ak.to_numpy(ak.num(jets))
        if not nj.sum():
            continue
        jpx, jpy, jpz = (ak.to_numpy(ak.flatten(jets[k])) for k in ("px", "py", "pz"))
        js = np.repeat(np.arange(ns), nj)
        jpt = np.hypot(jpx, jpy)
        jp = np.sqrt(jpx ** 2 + jpy ** 2 + jpz ** 2)
        jeta = 0.5 * np.log(np.clip(jp + jpz, 1e-12, None) / np.clip(jp - jpz, 1e-12, None))
        J = len(jpt)
        ncon = ak.to_numpy(ak.flatten(ak.num(cons, axis=2)))
        cidx = ak.to_numpy(ak.flatten(cons, axis=None)).astype(np.int64)
        cjet = np.repeat(np.arange(J), ncon)
        lead = np.zeros(J)
        np.maximum.at(lead, cjet, pt[idx[off[js[cjet]] + cidx]])
        sel = np.abs(jeta) < 1 - R
        fill(f"ch_R{R}_nocut", jpt[sel], EC[R], js[sel])
        s5 = sel & (lead > 5.0)
        fill(f"ch_R{R}_lead5", jpt[s5], EC[R], js[s5])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="one or more globs (windows matched by their edges, ppwin.py)")
    ap.add_argument("--name", required=True)
    ap.add_argument("-j", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    files = ppwin.expand(a.files)
    windows, wgt, lmap = ppwin.table(files)
    nw = len(windows)
    with Pool(a.j) as pool:
        parts = pool.map(one, [(f, wgt[lmap[f]], lmap[f], nw) for f in files])
    EF, EC = edges_full(), edges_ch()
    nf = len(parts)
    res = {"name": a.name, "files": len(files), "windows": windows, "window_weight": wgt.tolist(), "obs": {}}
    for k in parts[0]:
        XW = np.array([q[k] for q in parts])                      # files x windows x bins
        X = XW.sum(1)
        tot = X.sum(0)
        tw = XW.sum(0)
        jk = np.array([tot - X[i] for i in range(nf)])
        if k.startswith("full"):
            e = EF; deta = 1.0 if k == "full_eta0" else 0.8; conv = 1e9 / (np.diff(e) * deta)      # mb -> pb, per GeV per unit eta
        else:
            R = float(k.split("_")[1][1:]); e = EC[R]; conv = 1.0 / (np.diff(e) * 2 * (1 - R))     # mb/GeV per unit eta
        val = tot * conv
        err = np.sqrt((nf - 1) / nf * ((jk - jk.mean(0)) ** 2).sum(0)) * conv
        sh = tw / np.maximum(tot, 1e-300)
        res["obs"][k] = {"edges": e.tolist(), "value": val.tolist(), "err": err.tolist(), "share_lowest": sh[0].tolist(),
                         "share_highest": sh[-1].tolist(), "share_per_window": sh.tolist()}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"pp_jets.py {a.name}: {len(files)} files; full eta0 " + " ".join(f"{x:.3g}" for x in res["obs"]["full_eta0"]["value"][:6]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(argv=None))
