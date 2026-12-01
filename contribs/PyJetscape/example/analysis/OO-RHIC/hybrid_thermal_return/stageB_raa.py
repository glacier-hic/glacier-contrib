#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/stageB_raa.py

Stage B (2): hard-event hadron R_AA against STAR and identified spectra, for one Au+Au module against one p+p
reference, with the definitions of auau_calibration/auau_raa.py:

  R_AA(pT) = sum_AA w dN/dpT / sum_pp w dN/dpT,  w = sigma_window / N_window (one hard scattering per event; the
             jet_frag hadrons, no bulk), every fragmentation sample one realisation (1/n_samples)
  had_star (h+ + h-)/2, |eta| < 0.5, STAR nucl-ex/0305015's bins (0-5 %)
  pion_star (pi+ + pi-)/2, |y| < 0.5, STAR 1110.0579's bins
  spectra pi, K, p (+ antiparticles), |y| < 0.5, bins 0.5-10 GeV: yields per weighted event in Au+Au and p+p,
          their R_AA and the ratios p/pi, K/pi (hard event + medium part)
  feed-down variant "_fd": Lambda, Sigma+, Xi, K0S decayed at analysis level (star_ppi.feed_down)

Au+Au medium part: --returns PATTERN ({stem} or {s}) and --return-sources: return hadrons with their signed weights
(partner, hole -1; soft +1; 1/n_return). Events in --exclude ('SEED UNIT' lines) are left out whole; --seeds keeps
the listed seeds. Errors: jackknife over files (seeds) in each sample, combined in quadrature for the ratio.

    python stageB_raa.py --aa 'DIR/OO_isr_seed*_hadrons_jet_frag.h5' --pp 'PPDIR/pp_isr_vacuum_seed*_hadrons_jet_frag.h5' \
        [--returns '{stem}_return.npz' --return-sources partner,hole,soft] [--seeds F] [--exclude F] --out OUT.json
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

REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "refs", "star_auau200_hadrons", "star_hadron_raa.json")
SPEC = np.array([0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0])
CH = SP.CHARGED
MASS = {211: 0.13957, 321: 0.493677, 2212: 0.938272}


def star_bins():
    j = json.load(open(REF))
    h = j["hadron"]["centrality"]["0-5%"]
    hb = np.array([p["lo"] for p in h] + [h[-1]["hi"]])
    pb = np.array([p["lo"] for p in j["pion"]["points"]] + [j["pion"]["points"][-1]["hi"]])
    return hb, pb, j


def rap(p, m):
    pt2 = p[:, 1] ** 2 + p[:, 2] ** 2
    E = np.sqrt(pt2 + p[:, 3] ** 2 + m * m)
    return 0.5 * np.log(np.maximum(E + p[:, 3], 1e-12) / np.maximum(E - p[:, 3], 1e-12))


def hists(pid, p, w, hb, pb):
    pt, eta, _ = SP.kin(p)
    ap = np.abs(pid)
    out = {}
    m = np.isin(ap, CH) & (np.abs(eta) < 0.5)
    out["had_star"] = np.histogram(pt[m], hb, weights=w[m])[0] / 2
    for k, nm in ((211, "pi"), (321, "K"), (2212, "p")):
        mk = (ap == k) & (np.abs(rap(p, MASS[k])) < 0.5)
        out["spec_" + nm] = np.histogram(pt[mk], SPEC, weights=w[mk])[0]
        if k == 211:
            out["pion_star"] = np.histogram(pt[mk], pb, weights=w[mk])[0] / 2
    return out


def one_file(args):
    path, wmap, ret_pattern, ret_sources, excl = args
    import h5py
    import hdf5plugin  # noqa: F401
    hb, pb, _ = star_bins()
    rng = np.random.default_rng(abs(hash(os.path.basename(path))) % (2 ** 32))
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
    if ret_pattern:
        stem = os.path.join(os.path.dirname(path), os.path.basename(path).replace("_hadrons_jet_frag.h5", ""))
        rp = ret_pattern.format(stem=stem, s=fseed)
        if not os.path.exists(rp):
            return {"error": f"no return file {rp}"}
        rets = SP.load_returns(rp, n, ret_sources)
    acc, acc_fd = {}, {}
    for u in range(n):
        if u in skip:
            continue
        ew = sig[u] / wmap[pbin[u]]
        k0, k1 = uo[u], uo[u + 1]
        ns = max(int(k1 - k0), 1)
        for k in range(k0, k1):
            a0, a1 = so[k], so[k + 1]
            pid, p, w = PID[a0:a1], P[a0:a1], np.ones(a1 - a0) / ns
            if rets is not None and u in rets:
                rr = rets[u][rets[u][:, 1] == (k - k0)]
                if len(rr):
                    pid = np.concatenate([pid, rr[:, 2].astype(pid.dtype)])
                    p = np.concatenate([p, rr[:, 3:7]])
                    w = np.concatenate([w, rr[:, 7] / ns])
            for tgt, (pp_, qq, ww) in ((acc, (pid, p, w)), (acc_fd, SP.feed_down(pid, p, w, rng))):
                for key, h in hists(pp_, qq, ww, hb, pb).items():
                    tgt[key] = tgt.get(key, 0) + ew * h
    return {"acc": acc, "acc_fd": acc_fd}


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
        sys.exit("stageB_raa.py: " + "; ".join(errs[:5]))
    return parts


def jk_tot(parts, key, which="acc"):
    X = np.array([q[which][key] for q in parts])
    tot = X.sum(0)
    nf = len(X)
    jk = np.array([tot - X[i] for i in range(nf)])
    return tot, jk, nf


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aa", required=True)
    ap.add_argument("--pp", required=True)
    ap.add_argument("--returns", default=None)
    ap.add_argument("--return-sources", default="partner,hole,soft")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--exclude", default=None)
    ap.add_argument("-j", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    fa = sorted(glob.glob(a.aa))
    fp = sorted(glob.glob(a.pp))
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
    PP = run(fp, None, (), {}, a.j)
    hb, pb, ref = star_bins()
    out = {"aa_files": len(fa), "pp_files": len(fp), "aa": a.aa, "pp": a.pp, "returns": a.returns,
           "return_sources": a.return_sources, "excluded_events": sum(len(v) for v in excl.values()),
           "bins": {"had_star": hb.tolist(), "pion_star": pb.tolist(), "spec": SPEC.tolist()}, "obs": {}}
    for which in ("acc", "acc_fd"):
        sfx = "" if which == "acc" else "_fd"
        for key in PA[0][which]:
            ta, ja, na = jk_tot(PA, key, which)
            tp, jp, npp = jk_tot(PP, key, which)
            with np.errstate(invalid="ignore", divide="ignore"):
                r = ta / tp
                ra = ja / tp
                rp = ta / jp
                ea = np.sqrt((na - 1) / na * ((ra - ra.mean(0)) ** 2).sum(0))
                ep = np.sqrt((npp - 1) / npp * ((rp - rp.mean(0)) ** 2).sum(0))
            o = {"raa": r.tolist(), "err": np.hypot(ea, ep).tolist(), "aa": ta.tolist(), "pp": tp.tolist()}
            out["obs"][key + sfx] = o
        # identified ratios in each system
        for sysn, parts in (("aa", PA), ("pp", PP)):
            for num, den in (("p", "pi"), ("K", "pi")):
                tn, jn, nn = jk_tot(parts, "spec_" + num, which)
                td, jd, _ = jk_tot(parts, "spec_" + den, which)
                with np.errstate(invalid="ignore", divide="ignore"):
                    r = tn / td
                    jr = jn / jd
                    e = np.sqrt((nn - 1) / nn * ((jr - jr.mean(0)) ** 2).sum(0))
                out["obs"][f"{sysn}_{num}_over_{den}{sfx}"] = {"ratio": r.tolist(), "err": e.tolist()}
    out["star"] = {"had_star_0-5": ref["hadron"]["centrality"]["0-5%"], "pion_star_0-12": ref["pion"]["points"]}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    h = out["obs"]["had_star"]
    sel = [i for i, lo in enumerate(hb[:-1]) if lo >= 4.0]
    print(f"stageB_raa.py: {len(fa)} Au+Au / {len(fp)} p+p files; had_star R_AA (pT >= 4): "
          + " ".join(f"{hb[i]:.1f}:{h['raa'][i]:.3f}+-{h['err'][i]:.3f}" for i in sel))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
