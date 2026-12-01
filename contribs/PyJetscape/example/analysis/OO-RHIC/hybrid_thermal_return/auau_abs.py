#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/auau_abs.py

Absolute Au+Au spectra of one model set against measured central Au+Au at 200 GeV.

  run      the model's hard-event cross sections per bin (mb; jet_frag hadrons + the medium part from --returns, as
           stageB_raa.py / stageB_jet.py; per-window weights sigma_w / N_w, 1/n_samples; --exclude / --seeds), per
           pTHat window (for the completeness shares) and per file (jackknife):
             h      (h+ + h-)/2, |eta| < 0.5, STAR nucl-ex/0305015 bins (ins619063 Table 1)
             pi     (pi+ + pi-)/2, |y| < 0.5, STAR 1110.0579 bins
             pi0    (pi+ + pi-)/2, |y| < 0.35 (pi0 proxy, the pi0 are decayed in the files), PHENIX ins778168 bins
             jetR_lead5 / jetR_lead7   charged jets anti-kT R = 0.2, 0.3, 0.4 (charged hadrons pT > 0.2, |eta| < 1,
                    |eta_jet| < 1 - R), leading charged constituent above 5 / 7 GeV; the returned hadrons within dR < R
                    corrected into the jet pT (stageB_jet.py); ins1798665 Table 1 / Table 3 bins
  compare  model per-event yield in central Au+Au = T_AA * sigma_bin / (2 pi pT dpT deta), T_AA = <Ncoll> / sigma_NN
           (<Ncoll> of the model's own Glauber sample, sigma_NN 42 mb), against the data; the ratio model/data, the
           shape (ratio / its weighted mean over the complete range) and "R_AA with measured p+p" = model Au+Au /
           (T_AA * measured p+p) where a measured p+p spectrum exists (hadrons, pions, pi0; none for charged jets).

    python auau_abs.py run --aa 'DIR/*_hadrons_jet_frag.h5' --returns '{stem}_return.npz' --name NAME --out OUT.json
    python auau_abs.py compare OUT1.json [OUT2.json ...] --out CMP.json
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
import stageB_raa as SR  # noqa: E402
import stageB_jet as SJ  # noqa: E402

DATA = "/data/AuAu-RHIC_phys/hybrid_thermal_return/from_gb10_data"
PHENIX_PP = "/home/putschke/prod_test/js-contrib/contribs/PyJetscape/example/analysis/OO-RHIC/data/data.json"
RS = (0.2, 0.3, 0.4)
NCOLL_MODEL = 933.4          # <Ncoll> of the Au+Au sample (b < 4.7 fm, 55,720 events), sd 138
SIGMA_NN = 42.0              # mb
SIGMA_NSD = 30.0             # mb, STAR p+p NSD


def yml(name):
    import yaml
    return yaml.safe_load(open(os.path.join(DATA, name)))


def ycol(y, i):
    """(lo, hi, value, total error) of dependent variable i of a HEPData table; asymmetric errors averaged."""
    xs = y["independent_variables"][0]["values"]
    out = []
    for x, v in zip(xs, y["dependent_variables"][i]["values"]):
        e2 = 0.0
        try:
            val = float(v["value"])
            for e in v.get("errors", []):
                if "symerror" in e:
                    s = float(str(e["symerror"]).rstrip("%"))
                else:
                    s = 0.5 * (abs(float(e["asymerror"]["plus"])) + abs(float(e["asymerror"]["minus"])))
                e2 += s * s
        except ValueError:                 # '--': no measurement in this bin
            val, e2 = float("nan"), float("nan")
        out.append((float(x["low"]), float(x["high"]), val, float(np.sqrt(e2))))
    return out


def edges(rows):
    return np.array([r[0] for r in rows] + [rows[-1][1]])


def binning():
    h = ycol(yml("ins619063_Table_1.yaml"), 0)
    ref = json.load(open(SR.REF))
    pi = [(p["lo"], p["hi"]) for p in ref["pion"]["points"]]
    pi0 = ycol(yml("ins778168_Figure_1a.yaml"), 0)
    j5, j7 = yml("ins1798665_Table_1.yaml"), yml("ins1798665_Table_3.yaml")
    b = {"h": edges(h), "pi": np.array([x[0] for x in pi] + [pi[-1][1]]), "pi0": edges(pi0)}
    for i, R in enumerate(RS):
        b[f"jet{R}_lead5"] = edges(ycol(j5, i))
        b[f"jet{R}_lead7"] = edges(ycol(j7, i))
    return b


def one_file(args):
    path, wmap, ret, srcs, excl, nwin = args
    import h5py
    import hdf5plugin  # noqa: F401
    B = binning()
    m = re.search(r"seed(\d+)", os.path.basename(path))
    fseed = int(m.group(1)) if m else -1
    skip = excl.get(fseed, set())
    with h5py.File(path) as f:
        n = int(f.attrs["nunits_written"])
        uo, so = f["hadrons/unit_offsets"][: n + 1], f["hadrons/sample_offsets"][:]
        mm = int(so[uo[-1]])
        PID, P = f["hadrons/pid"][:mm].copy(), f["hadrons/p"][:mm].astype(np.float64)
        pbin = f["units/pthat_bin"][:n].astype(int)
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
    acc = {k: np.zeros((nwin, len(e) - 1)) for k, e in B.items()}
    for u in range(n):
        if u in skip:
            continue
        wb = pbin[u]
        ew = wmap[wb]
        k0, k1 = uo[u], uo[u + 1]
        ns = max(int(k1 - k0), 1)
        for k in range(k0, k1):
            a0, a1 = so[k], so[k + 1]
            pid, p = PID[a0:a1], P[a0:a1]
            w = np.ones(a1 - a0)
            rr = np.zeros((0, 8))
            if rets is not None and u in rets:
                rr = rets[u][rets[u][:, 1] == (k - k0)]
            # hadrons (module + returns, signed weights)
            hp = np.concatenate([p, rr[:, 3:7]]) if len(rr) else p
            hid = np.concatenate([pid, rr[:, 2].astype(pid.dtype)]) if len(rr) else pid
            hw = np.concatenate([w, rr[:, 7]]) if len(rr) else w
            pt, eta, _ = SP.kin(hp)
            ap = np.abs(hid)
            ch = np.isin(ap, SP.CHARGED) & (np.abs(eta) < 0.5)
            ypi = np.abs(SR.rap(hp, 0.13957))
            for key, sel in (("h", ch), ("pi", (ap == 211) & (ypi < 0.5)), ("pi0", (ap == 211) & (ypi < 0.35))):
                acc[key][wb] += ew / ns * np.histogram(pt[sel], B[key], weights=hw[sel])[0] / 2
            # charged jets on the module hadrons; returns corrected into the jet pT
            pt, eta, phi = SP.kin(p)
            sel = np.isin(np.abs(pid), SP.CHARGED) & (np.abs(eta) < 1) & (pt > 0.2)
            if len(rr):
                rpt, reta, rphi = SP.kin(rr[:, 3:7])
                rch = np.isin(np.abs(rr[:, 2]).astype(int), SP.CHARGED) & (np.abs(reta) < 1)
                rr, reta, rphi = rr[rch], reta[rch], rphi[rch]
            for R in RS:
                for (px, py, pz, e, je, jp, lead) in SJ.cluster(pt[sel], eta[sel], phi[sel], R):
                    if len(rr):
                        inc = SP.dr(reta, rphi, je, jp) < R
                        d = (rr[inc, 4:7] * rr[inc, 7:8]).sum(0)
                        px, py = px + d[0], py + d[1]
                    jpt = np.hypot(px, py)
                    for cut in (5, 7):
                        if lead > cut:
                            e_ = B[f"jet{R}_lead{cut}"]
                            b = np.searchsorted(e_, jpt, side="right") - 1
                            if 0 <= b < len(e_) - 1:
                                acc[f"jet{R}_lead{cut}"][wb, b] += ew / ns
    return {"acc": acc}


def cmd_run(a):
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
    wmap = SP.window_weights(fa, excl)
    nwin = max(wmap) + 1
    with Pool(a.j) as pool:
        parts = pool.map(one_file, [(f, wmap, a.returns, tuple(a.return_sources.split(",")), excl, nwin) for f in fa])
    errs = [q["error"] for q in parts if "error" in q]
    if errs:
        sys.exit("auau_abs.py: " + "; ".join(errs[:5]))
    B = binning()
    out = {"name": a.name, "aa": a.aa, "returns": a.returns, "return_sources": a.return_sources, "files": len(fa),
           "excluded_events": sum(len(v) for v in excl.values()), "windows": nwin, "obs": {}}
    nf = len(parts)
    for k, e in B.items():
        X = np.array([q["acc"][k] for q in parts])              # files x windows x bins (mb per bin)
        tot = X.sum((0, 1))
        jk = np.array([tot - X[i].sum(0) for i in range(nf)])
        err = np.sqrt((nf - 1) / nf * ((jk - jk.mean(0)) ** 2).sum(0))
        out["obs"][k] = {"edges": e.tolist(), "sigma_mb": tot.tolist(), "sigma_err": err.tolist(),
                         "by_window": X.sum(0).tolist()}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"auau_abs.py run {a.name}: {nf} files, {out['excluded_events']} events excluded -> {a.out}")
    return 0


def data_sets(nbin_pi):
    """Measured central Au+Au per-event invariant yields (lo, hi, value, error) and measured p+p (same bins)."""
    ref = json.load(open(SR.REF))
    t = yml("ins619063_Table_1.yaml")
    c05, c510, pp_nsd = ycol(t, 0), ycol(t, 1), ycol(t, 7)
    h = [(a[0], a[1], 0.5 * (a[2] + b[2]), 0.5 * (a[3] + b[3])) for a, b in zip(c05, c510)]  # 0-10 % = mean of the two
    hpp = [(r[0], r[1], r[2] * SIGMA_NSD, r[3] * SIGMA_NSD) for r in pp_nsd]                    # mb GeV^-2
    pipp = [(p["lo"], p["hi"], p["value"] * SIGMA_NSD, np.hypot(p["stat"], p["syst"]) * SIGMA_NSD) for p in ref["pp_pion"]["points"]]
    pi = []
    for p, q in zip(ref["pion"]["points"], ref["pp_pion"]["points"]):
        v = p["value"] * nbin_pi * q["value"]
        e = v * np.hypot(np.hypot(p["stat"], p["syst"]) / p["value"], np.hypot(q["stat"], q["syst"]) / q["value"])
        pi.append((p["lo"], p["hi"], v, e))
    pi0 = ycol(yml("ins778168_Figure_1a.yaml"), 0)
    d = json.load(open(PHENIX_PP))["phenix_pi0"]
    ppx = {(round(a, 3), round(b, 3)): (v, np.hypot(s, y)) for (a, b), v, s, y in zip(d["edges"], d["value"], d["stat"], d["sys"])}
    pi0pp = [(r[0], r[1]) + ppx.get((round(r[0], 3), round(r[1], 3)), (np.nan, np.nan)) for r in pi0]
    D = {"h": (h, hpp), "pi": (pi, pipp), "pi0": (pi0, pi0pp)}
    j5, j7, t10 = yml("ins1798665_Table_1.yaml"), yml("ins1798665_Table_3.yaml"), yml("ins1798665_Table_10.yaml")
    for i, R in enumerate(RS):
        D[f"jet{R}_lead5"] = (ycol(j5, i), None)
        D[f"jet{R}_lead7"] = (ycol(j7, i), None)
        D[f"raa_jet{R}"] = ycol(t10, i)
    return D


COMPLETE = {"h": 8.5, "pi": 9.0, "pi0": 8.5}          # hadrons complete with pTHat 7-40 (p+p completeness study)


def cmd_compare(a):
    D = data_sets(a.nbin_pi)
    taa = a.ncoll / SIGMA_NN
    res = {"t_aa_model": taa, "ncoll_model": a.ncoll, "sigma_nn": SIGMA_NN, "nbin_pi_data": a.nbin_pi,
           "data_notes": {
               "h": "STAR ins619063 Table 1, (h+ + h-)/2, |eta| < 0.5: mean of 0-5 % and 5-10 %; 0-5 % <N_bin> 1051 +- 71",
               "pi": "STAR 1110.0579 Fig. 3 R_AA(0-12 %) x <N_bin> x measured NSD p+p (Fig. 1); <N_bin> = --nbin-pi",
               "pi0": "PHENIX ins778168 Fig. 1a, 0-10 %, 1/(2 pi pT) d2N/dpT dy (2 pi included: yield/(R_AA pp) = 22.5 = T_AA)",
               "jet": "STAR ins1798665 Table 1 (pT,lead > 5) / Table 3 (> 7), 0-10 %, corrected, (1/Nevt) d2N/(2 pi pT dpT deta)"},
           "sets": {}}
    for path in a.files:
        M = json.load(open(path))
        o = {}
        for key, ob in M["obs"].items():
            e = np.array(ob["edges"])
            c, dpt = 0.5 * (e[1:] + e[:-1]), np.diff(e)
            deta = 1.0 if key in ("h", "pi") else (0.7 if key == "pi0" else 2 * (1 - float(key[3:6])))
            conv = taa / (2 * np.pi * c * dpt * deta)
            y, ye = np.array(ob["sigma_mb"]) * conv, np.array(ob["sigma_err"]) * conv
            bw = np.array(ob["by_window"])
            tot = np.maximum(np.abs(bw.sum(0)), 1e-300)
            share_lo, share_hi = bw[0] / tot, bw[-1] / tot
            dat, pp = D[key]
            rows = []
            for i in range(len(c)):
                d = next((r for r in dat if abs(r[0] - e[i]) < 1e-6 and abs(r[1] - e[i + 1]) < 1e-6), None)
                if d is None:
                    continue
                complete = (e[i] >= COMPLETE[key]) if key in COMPLETE else bool(share_lo[i] < 0.1 and share_hi[i] < 0.1)
                r = y[i] / d[2]
                row = {"lo": e[i], "hi": e[i + 1], "model": y[i], "model_err": ye[i], "data": d[2], "data_err": d[3],
                       "ratio": r, "ratio_err": abs(r) * float(np.hypot(ye[i] / y[i] if y[i] else 0, d[3] / d[2])),
                       "share_lowest_window": share_lo[i], "share_highest_window": share_hi[i], "complete": complete}
                if pp is not None:
                    q = next((r_ for r_ in pp if abs(r_[0] - e[i]) < 1e-6), None)
                    if q is not None and np.isfinite(q[2]):
                        sig = ob["sigma_mb"][i] / (2 * np.pi * c[i] * dpt[i] * deta)
                        row["raa_measured_pp"] = sig / q[2]
                        row["raa_measured_pp_err"] = abs(sig / q[2]) * float(np.hypot(ob["sigma_err"][i] / ob["sigma_mb"][i] if ob["sigma_mb"][i] else 0, q[3] / q[2]))
                rows.append(row)
            sel = [r_ for r_ in rows if r_["complete"] and r_["ratio_err"] > 0]
            if sel:
                w = np.array([1 / r_["ratio_err"] ** 2 for r_ in sel])
                norm = float((np.array([r_["ratio"] for r_ in sel]) * w).sum() / w.sum())
                for r_ in rows:
                    r_["shape"] = r_["ratio"] / norm
            else:
                norm = float("nan")
            o[key] = {"rows": rows, "norm_complete": norm}
        res["sets"][M["name"]] = o
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, default=float)
    for name, o in res["sets"].items():
        print(f"{name:10s} " + " ".join(f"{k}:{v['norm_complete']:.2f}" for k, v in o.items()))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--aa", required=True)
    r.add_argument("--returns", default=None)
    r.add_argument("--return-sources", default="partner,hole,soft")
    r.add_argument("--seeds", default=None)
    r.add_argument("--exclude", default=None)
    r.add_argument("--name", required=True)
    r.add_argument("-j", type=int, default=4)
    r.add_argument("--out", required=True)
    c = sp.add_parser("compare")
    c.add_argument("files", nargs="+")
    c.add_argument("--ncoll", type=float, default=NCOLL_MODEL)
    c.add_argument("--nbin-pi", type=float, required=True, help="<N_bin> of STAR's 0-12 % Au+Au (1110.0579)")
    c.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return cmd_run(a) if a.cmd == "run" else cmd_compare(a)


if __name__ == "__main__":
    raise SystemExit(main())
