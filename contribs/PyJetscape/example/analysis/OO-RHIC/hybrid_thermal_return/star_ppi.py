#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/star_ppi.py

In-jet p/pi after STAR, arXiv:2606.06551 (Au+Au and p+p at 200 GeV), on hadron files (jet_frag) of one module:

  jets    charged anti-kT, R = 0.2, 0.3, 0.4 with constituents pT > 2 GeV, and R = 0.3 with constituents > 3 GeV;
          tracks |eta| < 1; jet pT > 9 GeV (STAR: uncorrected, detector level; here particle level); |eta_jet| < 1 - R
  ratio   (p + pbar) / (pi+ + pi-) of all charged hadrons within dr < R of the jet axis (E-scheme), per jet,
          in pT bins over 2-5 GeV (bin edges inferred from the paper's figures: 2.0 2.2 2.6 3.0 3.5 4.0 4.5 5.0),
          and the average over 2-5 GeV (yield ratio of the summed counts, and the mean of the bin ratios)
  dr      R = 0.3, constituents > 2 GeV, 2 < pT < 3 GeV, axis = the hardest constituent, dr < 0.1, 0.2, 0.3 (integral,
          as STAR) and the differential rings
  beyond  prediction: 0.5-2 GeV in the same jets, and rings out to dr = 1.0 (axis = hardest constituent)
  decays  as is (the files: weak decays off, Lambda, Sigma, Xi, Omega, K0S final), and "fd": Lambda/Sigma+/Xi/K0S
          decayed here (two-body, isotropic; Lambda -> p pi- 0.639, Sigma+ -> p pi0 0.516, Xi -> Lambda pi 1.0,
          K0S -> pi+ pi- 0.692) -> every feed-down proton/pion counted. STAR has no feed-down correction but a DCA < 1 cm
          cut: the truth for STAR lies between the two.
  weights event weight = sigma_gen of the event's pTHat window / number of events of that window over all files;
          every fragmentation sample of an event is one realisation with weight 1/n_samples.
  returns (Au+Au) --returns: return_job npz next to each file (or a pattern): partner/hole hadrons with weight -1,
          soft +1, per return sample 1/n_return; they count as tracks around the jets, never in the jet finding.
Not in STAR's selection here: the BEMC high-tower trigger (E_T > 3.4 GeV in one tower), detector effects.

    python star_ppi.py FILES... --out OUT.json [--returns {stem}_return.npz] [-j 8]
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

PT_BINS = np.array([2.0, 2.2, 2.6, 3.0, 3.5, 4.0, 4.5, 5.0])
PT_LOW = np.array([0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
DR_RINGS = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0])
JET_PT = np.array([9.0, 11.0, 14.0, 18.0, 23.0, 30.0, 40.0, 60.0])
CONFIGS = [(0.2, 2.0), (0.3, 2.0), (0.4, 2.0), (0.3, 3.0)]
CHARGED = np.array([211, 321, 2212, 3222, 3112, 3312, 3334, 11, 13])
M = {3122: 1.115683, 3222: 1.18937, 3312: 1.32171, 310: 0.497611, 2212: 0.938272, 211: 0.13957, 111: 0.134977}


def two_body(P, m0, m1, m2, rng):
    """Isotropic two-body decay of four-momenta P (n,4: E px py pz) -> daughters (n,4), (n,4)."""
    n = len(P)
    ps = np.sqrt(max((m0 ** 2 - (m1 + m2) ** 2) * (m0 ** 2 - (m1 - m2) ** 2), 0)) / (2 * m0)
    c = rng.uniform(-1, 1, n); ph = rng.uniform(0, 2 * np.pi, n); s = np.sqrt(1 - c * c)
    k = np.column_stack([s * np.cos(ph), s * np.sin(ph), c]) * ps
    d1 = np.column_stack([np.sqrt(ps ** 2 + m1 ** 2) * np.ones(n), k])
    d2 = np.column_stack([np.sqrt(ps ** 2 + m2 ** 2) * np.ones(n), -k])
    mass = np.sqrt(np.maximum(P[:, 0] ** 2 - (P[:, 1:] ** 2).sum(1), 1e-12))
    b = P[:, 1:] / P[:, :1]
    g = P[:, 0] / mass
    def boost(d):
        bp = (b * d[:, 1:]).sum(1)
        b2 = np.maximum((b * b).sum(1), 1e-30)
        f = (g - 1) * bp / b2 + g * d[:, 0]
        return np.column_stack([g * (d[:, 0] + bp), d[:, 1:] + f[:, None] * b])
    return boost(d1), boost(d2)


def feed_down(pid, p, w, rng):
    """Decay Xi -> Lambda pi, then Lambda -> p pi-, Sigma+ -> p pi0, K0S -> pi+ pi- (branching by weight)."""
    pid, p, w = pid.copy(), p.copy(), w.copy()
    for mother, br, d1, d2 in ((3312, 1.0, 3122, -211), (3122, 0.639, 2212, -211), (3222, 0.516, 2212, 111),
                               (310, 0.692, 211, -211)):
        m = np.abs(pid) == mother
        if not m.any():
            continue
        sg = np.sign(pid[m]) if mother != 310 else np.ones(m.sum())
        a, b = two_body(p[m], M[mother], M[abs(d1)], M[abs(d2)], rng)
        pid = np.concatenate([pid, (sg * d1).astype(pid.dtype), (sg * d2 if d2 != 111 else np.full(m.sum(), 111)).astype(pid.dtype)])
        p = np.concatenate([p, a, b])
        w = np.concatenate([w, w[m] * br, w[m] * br])
        w[np.where(m)[0]] *= (1 - br)          # the undecayed rest keeps the mother (not a p or pi)
    return pid, p, w



def window_weights(files, excl=None):
    """Per-window event weight sigma_w / N_w. sigma_w: the mean over the files of each file's final generated cross
    section of window w (the last event's units/sigma_gen in that window = Pythia's sigmaGen at the end of the job =
    the job json's pthat_bin_sigma_gen; the per-event units/sigma_gen is Pythia's running estimate and must not be
    used as a weight). N_w: the events of window w in all files, the excluded ones (excl: seed -> units) left out."""
    import h5py
    import hdf5plugin  # noqa: F401
    excl = excl or {}
    sig, cnt = {}, {}
    for f in files:
        m = re.search(r"seed(\d+)", os.path.basename(f))
        sd = int(m.group(1)) if m else -1
        with h5py.File(f) as h:
            n = int(h.attrs["nunits_written"])
            pb = h["units/pthat_bin"][:n].astype(int)
            sg = h["units/sigma_gen"][:n]
        for b in np.unique(pb):
            sig.setdefault(int(b), []).append(float(sg[pb == b][-1]))
        keep = np.array([u not in excl.get(sd, set()) for u in range(n)], bool)
        for b, c in zip(*np.unique(pb[keep], return_counts=True)):
            cnt[int(b)] = cnt.get(int(b), 0) + int(c)
    return {b: float(np.mean(sig[b])) / cnt[b] for b in cnt}


def kin(p):
    pt = np.hypot(p[:, 1], p[:, 2])
    eta = np.arcsinh(p[:, 3] / np.maximum(pt, 1e-12))
    phi = np.arctan2(p[:, 2], p[:, 1])
    return pt, eta, phi


def jets_of(pt, eta, phi, R, pcons):
    import fastjet as fj
    sel = np.where((pt > pcons) & (np.abs(eta) < 1))[0]
    if len(sel) == 0:
        return []
    parts = []
    for i in sel:
        v = fj.PseudoJet(0.0, 0.0, 0.0, 0.0)
        v.reset_PtYPhiM(float(pt[i]), float(eta[i]), float(phi[i]), 0.0)   # massless tracks: y = eta
        v.set_user_index(int(i))
        parts.append(v)
    cs = fj.ClusterSequence(parts, fj.JetDefinition(fj.antikt_algorithm, R))
    out = []
    for j in cs.inclusive_jets(9.0):
        if abs(j.eta()) < 1 - R:
            cons = j.constituents()
            hard = max(cons, key=lambda c: c.pt())
            out.append((j.pt(), j.eta(), j.phi_std(), eta[hard.user_index()], phi[hard.user_index()]))
    return out


def dr(eta, phi, je, jp):
    return np.hypot(eta - je, (phi - jp + np.pi) % (2 * np.pi) - np.pi)


def empty():
    z = lambda n: np.zeros(n)   # noqa: E731
    acc = {"jets": {}, "njets_w": {}}
    for R, pc in CONFIGS:
        k = f"R{R}_c{pc}"
        acc["jets"][k] = 0
        acc["njets_w"][k] = 0.0
        for v in ("", "_fd"):
            acc[k + "_p" + v] = z(len(PT_BINS) - 1); acc[k + "_pi" + v] = z(len(PT_BINS) - 1)
            acc[k + "_plow" + v] = z(len(PT_LOW) - 1); acc[k + "_pilow" + v] = z(len(PT_LOW) - 1)
            acc[k + "_pring" + v] = z(len(DR_RINGS) - 1); acc[k + "_piring" + v] = z(len(DR_RINGS) - 1)
            acc[k + "_pringlow" + v] = z(len(DR_RINGS) - 1); acc[k + "_piringlow" + v] = z(len(DR_RINGS) - 1)
            acc[k + "_pjpt" + v] = z(len(JET_PT) - 1); acc[k + "_pijpt" + v] = z(len(JET_PT) - 1)
    return acc


def add_tracks(acc, k, R, pid, pt, eta, phi, w, jet, ew, v):
    je, jp, he, hp = jet[1], jet[2], jet[3], jet[4]
    mid = np.abs(eta) < 1
    isp, ispi = (np.abs(pid) == 2212) & mid, (np.abs(pid) == 211) & mid
    d_e = dr(eta, phi, je, jp)
    d_h = dr(eta, phi, he, hp)
    inc = d_e < R
    for nm, m in (("_p", isp), ("_pi", ispi)):
        acc[k + nm + v] += ew * np.histogram(pt[m & inc], PT_BINS, weights=w[m & inc])[0]
    acc[k + "_plow" + v] += ew * np.histogram(pt[isp & inc], PT_LOW, weights=w[isp & inc])[0]
    acc[k + "_pilow" + v] += ew * np.histogram(pt[ispi & inc], PT_LOW, weights=w[ispi & inc])[0]
    b25 = (pt > 2) & (pt < 5)
    jb = np.searchsorted(JET_PT, jet[0], side="right") - 1
    if 0 <= jb < len(JET_PT) - 1:
        acc[k + "_pjpt" + v][jb] += ew * w[isp & inc & b25].sum()
        acc[k + "_pijpt" + v][jb] += ew * w[ispi & inc & b25].sum()
    b23 = (pt > 2) & (pt < 3)
    b052 = (pt > 0.5) & (pt < 2)
    acc[k + "_pring" + v] += ew * np.histogram(d_h[isp & b23], DR_RINGS, weights=w[isp & b23])[0]
    acc[k + "_piring" + v] += ew * np.histogram(d_h[ispi & b23], DR_RINGS, weights=w[ispi & b23])[0]
    acc[k + "_pringlow" + v] += ew * np.histogram(d_h[isp & b052], DR_RINGS, weights=w[isp & b052])[0]
    acc[k + "_piringlow" + v] += ew * np.histogram(d_h[ispi & b052], DR_RINGS, weights=w[ispi & b052])[0]


def load_returns(path, n_units, sources=("partner", "hole", "soft")):
    r = np.load(path)
    nret = int(r["n_return"])
    rows = []
    for src, sgn in (("partner", -1.0), ("hole", -1.0), ("soft", 1.0)):
        if src not in sources:
            continue
        h = r[src]
        if len(h):
            rows.append(np.column_stack([h[:, 0], h[:, 1], h[:, 3], h[:, 4:8], np.full(len(h), sgn / nret)]))
    a = np.concatenate(rows) if rows else np.zeros((0, 8))
    return {u: a[a[:, 0] == u] for u in np.unique(a[:, 0]).astype(int)} if len(a) else {}


def one_file(args):
    path, wmap, ret_pattern, seed, excl, ret_sources = args
    import re
    mseed = re.search(r"seed(\d+)", os.path.basename(path))
    fseed = int(mseed.group(1)) if mseed else -1
    skip_units = excl.get(fseed, set())
    import h5py
    import hdf5plugin  # noqa: F401
    rng = np.random.default_rng(seed)
    acc = empty()
    with h5py.File(path) as f:
        n = int(f.attrs["nunits_written"])
        uo, so = f["hadrons/unit_offsets"][: n + 1], f["hadrons/sample_offsets"][:]
        m = int(so[uo[-1]])
        PID, P = f["hadrons/pid"][:m], f["hadrons/p"][:m].astype(np.float64)
        sig, pbin = f["units/sigma_gen"][:n], f["units/pthat_bin"][:n].astype(int)
    bad = ~np.isfinite(P).all(1)
    P[bad] = 0.0
    PID = PID.copy(); PID[bad] = 0
    rets = {}
    if ret_pattern:
        stem = os.path.basename(path).replace("_hadrons_jet_frag.h5", "")
        rp = ret_pattern.format(stem=os.path.join(os.path.dirname(path), stem), s=fseed)
        rets = load_returns(rp, n, ret_sources) if os.path.exists(rp) else None
        if rets is None:
            return {"error": f"no return file {rp}"}
    for u in range(n):
        if u in skip_units:
            continue
        ew = wmap[pbin[u]]
        k0, k1 = uo[u], uo[u + 1]
        ns = max(int(k1 - k0), 1)
        for k in range(k0, k1):
            a0, a1 = so[k], so[k + 1]
            pid, p = PID[a0:a1], P[a0:a1]
            w = np.ones(len(pid)) / ns
            pt, eta, phi = kin(p)
            ch = np.isin(np.abs(pid), CHARGED)
            # returned hadrons of this unit and sample (correlated tracks, weights; not in the jet finding)
            if rets:
                rr = rets.get(u)
                if rr is not None:
                    rr = rr[rr[:, 1] == (k - k0)]
                    if len(rr):
                        pid_t = np.concatenate([pid, rr[:, 2].astype(pid.dtype)])
                        p_t = np.concatenate([p, rr[:, 3:7]])
                        w_t = np.concatenate([w, rr[:, 7] / ns])
                    else:
                        pid_t, p_t, w_t = pid, p, w
                else:
                    pid_t, p_t, w_t = pid, p, w
            else:
                pid_t, p_t, w_t = pid, p, w
            fd = feed_down(pid_t, p_t, w_t, rng)
            kin_t = kin(p_t)
            kin_fd = kin(fd[1])
            for R, pc in CONFIGS:
                key = f"R{R}_c{pc}"
                for jet in jets_of(pt[ch], eta[ch], phi[ch], R, pc):
                    acc["jets"][key] += 1
                    acc["njets_w"][key] += ew / ns
                    add_tracks(acc, key, R, pid_t, *kin_t, w_t, jet, ew, "")
                    add_tracks(acc, key, R, fd[0], *kin_fd, fd[2], jet, ew, "_fd")
    return acc


def merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                a[k][kk] += vv
        else:
            a[k] = a[k] + v
    return a


def summarize(acc):
    out = {"jets": acc["jets"], "configs": {}}
    for R, pc in CONFIGS:
        k = f"R{R}_c{pc}"
        c = {}
        for v in ("", "_fd"):
            p, pi = acc[k + "_p" + v], acc[k + "_pi" + v]
            with np.errstate(invalid="ignore", divide="ignore"):
                r = p / pi
                c["ratio" + v] = r.tolist()
                c["avg_yield" + v] = float(p.sum() / pi.sum()) if pi.sum() > 0 else float("nan")
                c["avg_bins" + v] = float(np.nanmean(r))
                c["ratio_low" + v] = (acc[k + "_plow" + v] / acc[k + "_pilow" + v]).tolist()
                c["ring_2_3" + v] = (acc[k + "_pring" + v] / acc[k + "_piring" + v]).tolist()
                cp, cpi = np.cumsum(acc[k + "_pring" + v]), np.cumsum(acc[k + "_piring" + v])
                c["cum_2_3" + v] = (cp / cpi).tolist()
                c["ring_05_2" + v] = (acc[k + "_pringlow" + v] / acc[k + "_piringlow" + v]).tolist()
                c["ratio_jetpt" + v] = (acc[k + "_pjpt" + v] / acc[k + "_pijpt" + v]).tolist()
            c["p" + v], c["pi" + v] = p.tolist(), pi.tolist()
        out["configs"][k] = c
    out["pt_bins"], out["pt_low"], out["dr_rings"] = PT_BINS.tolist(), PT_LOW.tolist(), DR_RINGS.tolist()
    out["jet_pt_bins"] = JET_PT.tolist()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--returns", default=None, help="return file pattern, e.g. '{stem}_return.npz' or '/dir/OO_isr_seed{s}_return.npz'")
    ap.add_argument("--return-sources", default="partner,hole,soft", help="sources taken from the return file")
    ap.add_argument("-j", type=int, default=8)
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--exclude", default=None, help="text file: lines 'SEED UNIT' of events to leave out (whole event)")
    ap.add_argument("--seeds", default=None, help="text file of seeds to use (one per line); files of other seeds dropped")
    a = ap.parse_args(argv)
    files = sorted(sum((glob.glob(f) for f in a.files), []))
    import re
    if a.seeds:
        keep = {int(x) for x in open(a.seeds).read().split()}
        files = [f for f in files if int(re.search(r"seed(\d+)", os.path.basename(f)).group(1)) in keep]
    if a.max_files:
        files = files[: a.max_files]
    excl = {}
    if a.exclude:
        for line in open(a.exclude):
            if line.strip() and not line.startswith("#"):
                sd, un = map(int, line.split()[:2])
                excl.setdefault(sd, set()).add(un)
    import h5py
    import hdf5plugin  # noqa: F401
    wmap = window_weights(files, excl)          # per-window sigma_w / N_w
    # every file's sigma_gen per window is its own estimate; averaged implicitly (sum of sigma_i / N_total)
    with Pool(a.j) as pool:
        rs = tuple(a.return_sources.split(","))
        parts = pool.map(one_file, [(f, wmap, a.returns, 1000 + i, excl, rs) for i, f in enumerate(files)])
    errs = [p["error"] for p in parts if "error" in p]
    if errs:
        sys.exit("star_ppi.py: " + "; ".join(errs[:5]))
    import copy
    acc = copy.deepcopy(parts[0])
    for p in parts[1:]:
        acc = merge(acc, p)
    res = summarize(acc)
    # statistical errors: jackknife over files (independent seeds), for the 2-5 GeV averages and the bin ratios
    nf = len(parts)
    if nf > 2:
        for R, pc in CONFIGS:
            k = f"R{R}_c{pc}"
            c = res["configs"][k]
            for v in ("", "_fd"):
                P = np.array([q[k + "_p" + v] for q in parts]); Pi = np.array([q[k + "_pi" + v] for q in parts])
                Pl = np.array([q[k + "_plow" + v] for q in parts]); Pil = np.array([q[k + "_pilow" + v] for q in parts])
                Pr = np.array([q[k + "_pring" + v] for q in parts]); Pir = np.array([q[k + "_piring" + v] for q in parts])
                with np.errstate(invalid="ignore", divide="ignore"):
                    jy = np.array([(P.sum() - P[i].sum()) / (Pi.sum() - Pi[i].sum()) for i in range(nf)])
                    jb = np.array([np.nanmean((P.sum(0) - P[i]) / (Pi.sum(0) - Pi[i])) for i in range(nf)])
                    jr = np.array([(P.sum(0) - P[i]) / (Pi.sum(0) - Pi[i]) for i in range(nf)])
                    jl = np.array([(Pl.sum(0) - Pl[i]) / (Pil.sum(0) - Pil[i]) for i in range(nf)])
                    jc = np.array([np.cumsum(Pr.sum(0) - Pr[i]) / np.cumsum(Pir.sum(0) - Pir[i]) for i in range(nf)])
                    Pj = np.array([q[k + "_pjpt" + v] for q in parts]); Pij = np.array([q[k + "_pijpt" + v] for q in parts])
                    jj = np.array([(Pj.sum(0) - Pj[i]) / (Pij.sum(0) - Pij[i]) for i in range(nf)])
                jk = lambda x: np.sqrt((nf - 1) / nf * ((x - np.nanmean(x, 0)) ** 2).sum(0))   # noqa: E731
                c["avg_yield_err" + v] = float(jk(jy)); c["avg_bins_err" + v] = float(jk(jb))
                c["ratio_err" + v] = jk(jr).tolist(); c["ratio_low_err" + v] = jk(jl).tolist()
                c["cum_2_3_err" + v] = jk(jc).tolist(); c["ratio_jetpt_err" + v] = jk(jj).tolist()
    res["files"] = len(files)
    res["events_per_window"] = {int(k): int(v) for k, v in wmap.items()}
    res["returns"], res["return_sources"] = a.returns, a.return_sources
    res["excluded_events"] = sum(len(v) for v in excl.values())
    res["exclude_file"], res["seeds_file"] = a.exclude, a.seeds
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"star_ppi.py: {len(files)} files, jets {res['jets']}")
    for k, c in res["configs"].items():
        e = lambda s: f"+-{c[s]:.4f}" if s in c else ""   # noqa: E731
        print(f"  {k}: <p/pi> 2-5 GeV yield {c['avg_yield']:.4f}{e('avg_yield_err')} (bins {c['avg_bins']:.4f}"
              f"{e('avg_bins_err')}); with all feed-down {c['avg_yield_fd']:.4f}{e('avg_yield_err_fd')} "
              f"(bins {c['avg_bins_fd']:.4f}{e('avg_bins_err_fd')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
