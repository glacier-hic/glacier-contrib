#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/stageB_jet.py

Stage B (3): charged-jet R_AA after STAR (PRC 102, 054913; refs/star_auau200_chjet), one Au+Au module against one p+p
reference, as auau_raa.py: anti-kT R = 0.2, 0.3, 0.4 on the charged jet hadrons (pT > 0.2 GeV, |eta| < 1),
|eta_jet| < 1 - R, STAR's jet-pT bins; "star" = Au+Au jets with a charged hadron above 5 GeV within dR < R of the axis
over p+p jets without that cut (STAR's R_AA^Pythia), "lead5" = the cut in both, "nocut" = none.

The medium part (--returns): the returned hadrons (charged, |eta| < 1) never enter the jet finding; their signed,
weighted four-momenta (partner and hole -1, soft +1, 1/n_return each) within dR < R of the jet axis are added to the
jet's four-momentum, and the jet is binned by the corrected pT (the leading-track cut stays on the jet hadrons). With
--n-return N > 1 in the return file the correction is the mean over N return samples. Without --returns: jet hadrons
alone. Weights sigma_window / N_window, 1/n_samples; --exclude / --seeds as stageB_raa.py; jackknife errors over files.

    python stageB_jet.py --aa PATTERN --pp PATTERN [--returns '{stem}_return.npz' --return-sources ...] --out OUT.json
Model code, not vetted.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import star_ppi as SP  # noqa: E402

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "refs", "star_auau200_chjet", "star_chjet_raa.json")
RS = (0.2, 0.3, 0.4)


def edges():
    j = json.load(open(REF))["centrality"]["0-10"]
    return {R: np.array([p["lo"] for p in j[f"R{R}"]] + [j[f"R{R}"][-1]["hi"]]) for R in RS}, j


def cluster(pt, eta, phi, R):
    import fastjet as fj
    parts = []
    for i in range(len(pt)):
        v = fj.PseudoJet(0.0, 0.0, 0.0, 0.0)
        v.reset_PtYPhiM(float(pt[i]), float(eta[i]), float(phi[i]), 0.0)
        v.set_user_index(i)
        parts.append(v)
    if not parts:
        return []
    cs = fj.ClusterSequence(parts, fj.JetDefinition(fj.antikt_algorithm, R))
    out = []
    for j in cs.inclusive_jets(3.0):
        if abs(j.eta()) < 1 - R:
            lead = max(c.pt() for c in j.constituents())
            out.append((j.px(), j.py(), j.pz(), j.E(), j.eta(), j.phi_std(), lead))
    return out


def one_file(args):
    path, wmap, ret, srcs, excl = args
    import h5py
    import hdf5plugin  # noqa: F401
    E, _ = edges()
    m = re.search(r"seed(\d+)", os.path.basename(path))
    fseed = int(m.group(1)) if m else -1
    skip = excl.get(fseed, set())
    with h5py.File(path) as f:
        n = int(f.attrs["nunits_written"])
        uo, so = f["hadrons/unit_offsets"][: n + 1], f["hadrons/sample_offsets"][:]
        mm = int(so[uo[-1]])
        PID, P = f["hadrons/pid"][:mm].copy(), f["hadrons/p"][:mm].astype(np.float64)
        sig, pbin = f["units/sigma_gen"][:n], f["units/pthat_bin"][:n].astype(int)
    bad = ~np.isfinite(P).all(1)
    P[bad] = 0.0
    PID[bad] = 0
    rets = None
    if ret:
        stem = os.path.join(os.path.dirname(path), os.path.basename(path).replace("_hadrons_jet_frag.h5", ""))
        rp = ret.format(stem=stem, s=fseed)
        if not os.path.exists(rp):
            return {"error": f"no return file {rp}"}
        rets = SP.load_returns(rp, n, srcs)
    acc = {f"R{R}_{c}": np.zeros(len(E[R]) - 1) for R in RS for c in ("nocut", "lead5")}
    for u in range(n):
        if u in skip:
            continue
        ew = sig[u] / wmap[pbin[u]]
        k0, k1 = uo[u], uo[u + 1]
        ns = max(int(k1 - k0), 1)
        for k in range(k0, k1):
            a0, a1 = so[k], so[k + 1]
            pid, p = PID[a0:a1], P[a0:a1]
            pt, eta, phi = SP.kin(p)
            sel = np.isin(np.abs(pid), SP.CHARGED) & (np.abs(eta) < 1) & (pt > 0.2)
            rr = None
            if rets is not None and u in rets:
                rr = rets[u][rets[u][:, 1] == (k - k0)]
                if len(rr):
                    rpt, reta, rphi = SP.kin(rr[:, 3:7])
                    rch = np.isin(np.abs(rr[:, 2]).astype(int), SP.CHARGED) & (np.abs(reta) < 1)
                    rr, rpt, reta, rphi = rr[rch], rpt[rch], reta[rch], rphi[rch]
                else:
                    rr = None
            for R in RS:
                for (px, py, pz, e, je, jp, lead) in cluster(pt[sel], eta[sel], phi[sel], R):
                    if rr is not None and len(rr):
                        inc = SP.dr(reta, rphi, je, jp) < R
                        d = (rr[inc, 4:7] * rr[inc, 7:8]).sum(0)        # px py pz weighted (signed, 1/n_return)
                        px, py = px + d[0], py + d[1]
                    jpt = np.hypot(px, py)
                    b = np.searchsorted(E[R], jpt, side="right") - 1
                    if 0 <= b < len(E[R]) - 1:
                        acc[f"R{R}_nocut"][b] += ew / ns
                        if lead > 5.0:
                            acc[f"R{R}_lead5"][b] += ew / ns
    return {"acc": acc}


def run(files, ret, srcs, excl, j):
    import h5py
    import hdf5plugin  # noqa: F401
    wmap = {}
    for f in files:
        sd = int(re.search(r"seed(\d+)", os.path.basename(f)).group(1))
        with h5py.File(f) as h:
            n = int(h.attrs["nunits_written"])
            pb = h["units/pthat_bin"][:n].astype(int)
            keep = np.array([u not in excl.get(sd, set()) for u in range(n)], bool)
            for b, c in zip(*np.unique(pb[keep], return_counts=True)):
                wmap[b] = wmap.get(b, 0) + c
    with Pool(j) as pool:
        parts = pool.map(one_file, [(f, wmap, ret, srcs, excl) for f in files])
    errs = [q["error"] for q in parts if "error" in q]
    if errs:
        sys.exit("stageB_jet.py: " + "; ".join(errs[:5]))
    return parts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aa", required=True)
    ap.add_argument("--pp", required=True)
    ap.add_argument("--returns", default=None)
    ap.add_argument("--return-sources", default="partner,hole,soft")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--exclude", default=None)
    ap.add_argument("--pp-cache", default=None, help="json of a previous run: reuse its p+p sums (same --pp)")
    ap.add_argument("-j", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    fa = sorted(glob.glob(a.aa))
    if a.seeds:
        keep = {int(x) for x in open(a.seeds).read().split()}
        fa = [f for f in fa if int(re.search(r"seed(\d+)", os.path.basename(f)).group(1)) in keep]
    excl = {}
    if a.exclude:
        for line in open(a.exclude):
            if line.strip() and not line.startswith("#"):
                sd, un = map(int, line.split()[:2])
                excl.setdefault(sd, set()).add(un)
    PA = run(fa, a.returns, tuple(a.return_sources.split(",")), excl, a.j)
    if a.pp_cache and os.path.exists(a.pp_cache):
        c = json.load(open(a.pp_cache))
        if c.get("pp") != a.pp:
            sys.exit("stageB_jet.py: --pp-cache made with another --pp")
        PPtot = {k: np.array(v) for k, v in c["pp_tot"].items()}
        PPjk = {k: np.array(v) for k, v in c["pp_jk"].items()}
    else:
        PP = run(sorted(glob.glob(a.pp)), None, (), {}, a.j)
        PPtot = {k: sum(q["acc"][k] for q in PP) for k in PP[0]["acc"]}
        PPjk = {k: np.array([PPtot[k] - q["acc"][k] for q in PP]) for k in PP[0]["acc"]}
    E, ref = edges()
    out = {"aa": a.aa, "pp": a.pp, "returns": a.returns, "return_sources": a.return_sources, "aa_files": len(fa),
           "excluded_events": sum(len(v) for v in excl.values()), "edges": {f"R{R}": E[R].tolist() for R in RS},
           "obs": {}, "star": ref, "pp_tot": {k: v.tolist() for k, v in PPtot.items()},
           "pp_jk": {k: v.tolist() for k, v in PPjk.items()}}
    na, npp = len(PA), len(next(iter(PPjk.values())))
    for R in RS:
        for name, ka, kp in (("star", f"R{R}_lead5", f"R{R}_nocut"), ("lead5", f"R{R}_lead5", f"R{R}_lead5"),
                             ("nocut", f"R{R}_nocut", f"R{R}_nocut")):
            ta = sum(q["acc"][ka] for q in PA)
            ja = np.array([ta - q["acc"][ka] for q in PA])
            tp, jp = PPtot[kp], PPjk[kp]
            with np.errstate(invalid="ignore", divide="ignore"):
                r = ta / tp
                ea = np.sqrt((na - 1) / na * ((ja / tp - (ja / tp).mean(0)) ** 2).sum(0))
                ep = np.sqrt((npp - 1) / npp * ((ta / jp - (ta / jp).mean(0)) ** 2).sum(0))
            out["obs"][f"R{R}_{name}"] = {"raa": r.tolist(), "err": np.hypot(ea, ep).tolist()}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    for R in RS:
        o = out["obs"][f"R{R}_star"]
        print(f"stageB_jet.py R={R} star: " + " ".join(f"{E[R][i]:.0f}:{o['raa'][i]:.3f}+-{o['err'][i]:.3f}" for i in range(len(E[R]) - 1)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
