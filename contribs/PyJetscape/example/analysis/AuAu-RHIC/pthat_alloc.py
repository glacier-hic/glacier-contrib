#!/usr/bin/env python3
"""
analysis/AuAu-RHIC/pthat_alloc.py -- stage 2: how many events each pTHat window needs, from a pilot sample
(pthat_pilot.py's rows), so that the model's R_AA error stays below a fraction kappa of the data's error in
every bin compared with data.  Model results, not vetted.

    python pthat_alloc.py --smooth                                   # data/pthat_pilot_run1.npz, kappa 0.4
    python pthat_alloc.py --smooth --kappa 0.5 --skip pion           # without PHENIX's pi0 bins as targets
    python pthat_alloc.py --smooth --skip pion_star,had_star --pt-min pion=8   # pi0 above 8 GeV and the jets
    python pthat_alloc.py data/pthat_pilot_run1_2d.npz --smooth --json data/alloc_2d.json

The stitched spectrum of a bin b, windows k (cross section sigma_k, N_k events, per-event entry x_ib):
    Y_b = sum_k sigma_k m_kb,   Var(Y_b) = f_b sum_k sigma_k^2 v_kb / N_k
with m_kb, v_kb the per-event mean and variance of x in window k and f_b the hydro-reuse inflation (the
squared error per error group over the squared error per event, as auau_raa.py's two errors).  The relative
variance of R_AA is the Au+Au part plus the p+p part; both fall as 1/N_k.

Targets: sigma_model,b <= kappa sigma_data,b for every model bin with data points (their centre in the bin;
several points combined), with sigma_data = stat (+) point-to-point syst, global normalisations left out:
PHENIX pi0 0-10 % (stat (+) type B) -> "pion"; STAR pi+- 0-12 % -> "pion_star"; STAR h+- 0-5 % -> "had_star";
STAR charged jets R = 0.2, 0.3, 0.4, 0-10 % (stat (+) correlated (+) shape) -> "chjet_R*_star".

Printed: per window sigma_k, the step to the next window and N_k; per bin the model R_AA and its error, the
data and its error, their ratio, the Au+Au / p+p shares of the variance, n_eff, the window carrying most of
the Au+Au variance and the lowest window's share of the yield (the lower-edge check); then three
allocations with sigma_model / (kappa sigma_data) for each (max, median, the worst bins):
  pilot    the pilot's own N_k
  Neyman   N_k ~ sigma_k sqrt(sum_b v_kb / (Y_b^2 T_b)) / sqrt(c_k), Au+Au only, the pilot's cost
  target   the cheapest Au+Au and p+p N_k meeting every target: min sum_k c_k N_k + c_pp N_pp,k under
           sum_k a_kb / N_k + sum_k p_kb / N_pp,k <= T_b, a geometric program (convex in log N), solved
           with scipy's SLSQP; --nmin is the floor per window

--smooth: the Au+Au contribution of a low window to a high bin rests on a few events (in run 1, 0-4 events
of the 5-7 GeV window for the pions at 6.5-10 GeV, one of them 31 % of a bin), so its pilot variance is
noise, and a bin without such an event shows none.  With --smooth the Au+Au moments of every window come
from p+p's (hundreds of entries per bin) times the bin's R_AA: m_A = R m_pp, <x^2>_A = R <x^2>_pp, i.e.
the window's pT shape and the size of one entry from p+p, the suppression independent of the window.

The p+p reference is shared by all design points: its cost per point is small (--pp-cost, default 0.05 of
an Au+Au event, about the ratio of run_prod_vacuum.py's CPU time to run_prod_jet_single.py's per event).
One pilot is one design point: the variances depend on the quenching, so allocate with pilots at the
strongest and the weakest coupling and take the larger N_k.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _auau_paths as P  # noqa: E402
from auau_raa import CHJ_EDGES, PI_EDGES, STAR_H_EDGES, STAR_PI_EDGES  # noqa: E402

#: observable -> (Au+Au row key, p+p row key, edges); the jets as STAR's R_AA^Pythia: the leading-track
#: cut on Au+Au only (auau_raa.py's chjet_R*_star)
OBS = {"pion": ("pion", "pion", PI_EDGES), "pion_star": ("pion_star", "pion_star", STAR_PI_EDGES),
       "had_star": ("had_star", "had_star", STAR_H_EDGES)}
for _R in ("0.2", "0.3", "0.4"):
    OBS[f"chjet_R{_R}_star"] = (f"chjet_R{_R}_lead5", f"chjet_R{_R}", CHJ_EDGES)


def data_points():
    """observable -> [(lo, hi, value, error)], error = stat (+) point-to-point syst."""
    def load(p):
        return json.loads((P.REFS / p).read_text())
    ph = load("phenix_auau200_pi0/phenix_pi0_raa_0_10.json")
    st = load("star_auau200_hadrons/star_hadron_raa.json")
    sj = load("star_auau200_chjet/star_chjet_raa.json")
    d = {"pion": [(p["lo"], p["hi"], p["value"], np.hypot(p["stat"], p["syst_B"])) for p in ph["points"]],
         "pion_star": [(p["lo"], p["hi"], p["value"], np.hypot(p["stat"], p["syst"])) for p in st["pion"]["points"]],
         "had_star": [(p["lo"], p["hi"], p["value"], p["stat_syst"]) for p in st["hadron"]["centrality"]["0-5%"]]}
    for R in ("0.2", "0.3", "0.4"):
        d[f"chjet_R{R}_star"] = [
            (p["lo"], p["hi"], p["value"],
             np.sqrt(max(p["stat_hi"], p["stat_lo"]) ** 2 + max(p["sys_corr_hi"], p["sys_corr_lo"]) ** 2
                     + max(p["sys_shape_hi"], p["sys_shape_lo"]) ** 2))
            for p in sj["centrality"]["0-10"][f"R{R}"]]
    return d


def window_moments(z, s, key):
    """Per window of sample s (aa, pp): N_k, sigma_k, mean m_kb and variance v_kb of the per-event entries,
    the hydro-reuse inflation f_b, n_eff_b and the stitched spectrum Y_b."""
    w, keep, gwin, gidx = z[f"{s}_w"], z[f"{s}_keep"], z[f"{s}_gwin"], z[f"{s}_gidx"]
    x = z[f"{s}_rows_{key}"] * keep[:, None]
    K = len(z[f"{s}_wl"])
    N = np.bincount(gwin, minlength=K).astype(float)
    sig = np.array([w[gwin == k][0] * N[k] if N[k] else 0.0 for k in range(K)])
    m = np.zeros((K, x.shape[1])); v = np.zeros_like(m)
    for k in range(K):
        xk = x[gwin == k]
        if len(xk):
            m[k] = xk.mean(0); v[k] = xk.var(0)
    wx = w[:, None] * x
    ev = (wx ** 2).sum(0)
    g = np.zeros((gidx.max() + 1, x.shape[1])); np.add.at(g, gidx, wx)
    f = np.divide((g ** 2).sum(0), ev, out=np.ones(x.shape[1]), where=ev > 0)
    neff = np.divide(wx.sum(0) ** 2, ev, out=np.zeros(x.shape[1]), where=ev > 0)
    return dict(N=N, sig=sig, m=m, v=v, f=f, neff=neff, Y=(sig[:, None] * m).sum(0), wl=z[f"{s}_wl"].reshape(-1, 2))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", nargs="?", default=str(P.DATA_DIR / "pthat_pilot_run1.npz"),
                    help="pthat_pilot.py's output (default data/pthat_pilot_run1.npz)")
    ap.add_argument("--kappa", type=float, default=0.4, help="target: sigma_model <= kappa sigma_data (default 0.4)")
    ap.add_argument("--smooth", action="store_true", help="Au+Au window moments from p+p's x R_AA (see above)")
    ap.add_argument("--skip", default="", help="observables without targets, comma list (e.g. pion)")
    ap.add_argument("--pt-min", action="append", default=[], dest="pt_min", metavar="OBS=PT",
                    help="targets of OBS only in bins starting at PT or above (e.g. pion=8); repeatable")
    ap.add_argument("--nmin", type=float, default=400, help="floor per window, Au+Au and p+p (default 400)")
    ap.add_argument("--cost", default=None, help="relative cost per Au+Au event per window, comma list (default flat)")
    ap.add_argument("--pp-cost", type=float, default=0.05, dest="pp_cost",
                    help="cost of a p+p event relative to an Au+Au event (default 0.05)")
    ap.add_argument("--pp-scale", type=float, default=1.0, dest="pp_scale",
                    help="the p+p sample of the pilot status = the pilot's x this (default 1)")
    ap.add_argument("--json", default=None, help="write the allocations to this file")
    a = ap.parse_args(argv)
    z = np.load(a.npz)
    data = data_points()
    skip = set(filter(None, a.skip.split(",")))
    ptmin = {o: float(v) for o, v in (x.split("=") for x in a.pt_min)}
    targets = []        # per bin with data: (observable, bin, Au+Au coefficients a_kb, p+p coefficients p_kb, T_b)
    report = {}
    for name, (ka, kp, edges) in OBS.items():
        A = window_moments(z, "aa", ka); Pp = window_moments(z, "pp", kp)
        Raa = np.divide(A["Y"], Pp["Y"], out=np.full(len(A["Y"]), np.nan), where=Pp["Y"] > 0)
        if a.smooth:
            x2 = Pp["v"] + Pp["m"] ** 2
            A["m"] = Pp["m"] * Raa[None, :]
            A["v"] = np.maximum(x2 * Raa[None, :] - A["m"] ** 2, 0)
        # relative variance of Y_b per 1/N_k
        aco = A["f"] * A["sig"][:, None] ** 2 * A["v"] / np.maximum(A["Y"] ** 2, 1e-300)
        pco = Pp["f"] * Pp["sig"][:, None] ** 2 * Pp["v"] / np.maximum(Pp["Y"] ** 2, 1e-300)
        relA = (aco / A["N"][:, None]).sum(0)
        relP = (pco / (Pp["N"][:, None] * a.pp_scale)).sum(0)
        sd = np.full(len(Raa), np.nan); dv = np.full(len(Raa), np.nan)
        for b in range(len(Raa)):
            pts = [(val, e) for lo, hi, val, e in data[name] if edges[b] <= 0.5 * (lo + hi) < edges[b + 1]]
            if pts:
                sd[b] = 1 / np.sqrt(sum(1 / e ** 2 for _, e in pts)); dv[b] = np.mean([p for p, _ in pts])
        share = aco / A["N"][:, None] / np.maximum(relA, 1e-300)
        ysh = A["sig"][:, None] * A["m"] / np.where(A["Y"] != 0, A["Y"], np.nan)
        report[name] = dict(edges=edges, raa=Raa, sR=Raa * np.sqrt(relA + relP), sd=sd, dv=dv, relA=relA,
                            relP=relP, neff=A["neff"], dom=share.argmax(0), domshare=share.max(0), ysh=ysh)
        if name not in skip:
            for b in range(len(Raa)):
                if np.isfinite(sd[b]) and np.isfinite(Raa[b]) and Raa[b] > 0 and edges[b] >= ptmin.get(name, -1):
                    targets.append((name, b, aco[:, b], pco[:, b], (a.kappa * sd[b] / Raa[b]) ** 2))
    wl, sig, NA0, NP0 = A["wl"], A["sig"], A["N"], Pp["N"] * a.pp_scale
    K = len(wl)
    cost = np.ones(K) if a.cost is None else np.array([float(c) for c in a.cost.split(",")])

    print(f"pilot {a.npz}: Au+Au {int(NA0.sum())} events, p+p {int(NP0.sum())}; kappa {a.kappa}"
          f"{', smoothed' if a.smooth else ''}\n")
    print(" window      sigma_k [mb]  step to next   N_k Au+Au   N_k p+p")
    for k in range(K):
        r = sig[k] / sig[k + 1] if k + 1 < K and sig[k + 1] > 0 else np.nan
        print(f" {wl[k][0]:4.0f}-{wl[k][1]:<4.0f}   {sig[k]:11.4g}   {r:8.2f}     {NA0[k]:9.0f}  {NP0[k]:9.0f}")
    print("\nper bin with data: model R_AA, data, sigma_model / sigma_data, Au+Au and p+p shares of the variance, "
          "n_eff (Au+Au), the window with most of the Au+Au variance, the lowest window's yield share")
    for name, r in report.items():
        print(f" {name}{'  (no targets: --skip)' if name in skip else ''}")
        for b in range(len(r["raa"])):
            if not np.isfinite(r["sd"][b]):
                continue
            tot = r["relA"][b] + r["relP"][b]; k = r["dom"][b]
            print(f"   {r['edges'][b]:5.1f}-{r['edges'][b + 1]:<5.1f} R {r['raa'][b]:.3f}±{r['sR'][b]:.3f}  data "
                  f"{r['dv'][b]:.3f}±{r['sd'][b]:.3f}  ratio {r['sR'][b] / r['sd'][b]:5.2f}  AA {r['relA'][b] / tot:4.0%}"
                  f" pp {r['relP'][b] / tot:4.0%}  n_eff {r['neff'][b]:7.1f}  dom {wl[k][0]:.0f}-{wl[k][1]:.0f}"
                  f" ({r['domshare'][b]:.0%})  lowest window {r['ysh'][0][b]:6.1%}")
    if not targets:
        sys.exit("pthat_alloc.py: no bins with targets")

    Aa = np.array([t[2] for t in targets]); Ap = np.array([t[3] for t in targets]); T = np.array([t[4] for t in targets])

    def achieved(NA, NP):                    # sigma_model / (kappa sigma_data) per target bin
        return np.sqrt(((Aa / NA).sum(1) + (Ap / NP).sum(1)) / T)

    # Neyman, one combined goal (weights 1/T_b), Au+Au only, at the pilot's cost
    s = np.maximum(np.sqrt((Aa / T[:, None]).sum(0) / cost), 1e-12)
    NAn = s / (s * cost).sum() * (cost * NA0).sum()
    # target: joint Au+Au and p+p, convex in u = log N
    An = np.hstack([Aa, Ap]) / T[:, None]
    cc = np.concatenate([cost, np.full(K, a.pp_cost)])
    u0 = np.log(np.concatenate([np.maximum(NA0, a.nmin), np.maximum(NP0, a.nmin)])) + 3
    sc = 1.0 / (cc * np.exp(u0)).sum()
    res = minimize(lambda u: sc * (cc * np.exp(u)).sum(), u0, jac=lambda u: sc * cc * np.exp(u), method="SLSQP",
                   bounds=[(np.log(a.nmin), 40)] * (2 * K),
                   constraints=[{"type": "ineq", "fun": lambda u: 1 - An @ np.exp(-u),
                                 "jac": lambda u: An * np.exp(-u)[None, :]}],
                   options=dict(maxiter=5000, ftol=1e-14))
    NAt, NPt = np.exp(res.x[:K]), np.exp(res.x[K:])
    print(f"\noptimiser: {res.message} ({len(T)} bins with targets{'; skipped: ' + ','.join(sorted(skip)) if skip else ''};"
          f" p+p cost {a.pp_cost:g} x Au+Au)")
    print("\n window      pilot AA   Neyman AA   target AA  |   pilot pp   target pp")
    for k in range(K):
        print(f" {wl[k][0]:4.0f}-{wl[k][1]:<4.0f} {NA0[k]:9.0f}  {NAn[k]:10.0f}  {NAt[k]:10.0f}  | {NP0[k]:10.0f}  {NPt[k]:10.0f}")
    print(f" total     {NA0.sum():9.0f}  {NAn.sum():10.0f}  {NAt.sum():10.0f}  | {NP0.sum():10.0f}  {NPt.sum():10.0f}")
    for lab, NA, NP in (("pilot", NA0, NP0), ("Neyman", NAn, NP0), ("target", NAt, NPt)):
        r = achieved(NA, NP)
        worst = np.argsort(r)[::-1][:4]
        print(f" {lab:7s} sigma_model/(kappa sigma_data): max {r.max():.2f}, median {np.median(r):.2f}; worst "
              + ", ".join(f"{targets[i][0]}[{OBS[targets[i][0]][2][targets[i][1]]:g}-"
                          f"{OBS[targets[i][0]][2][targets[i][1] + 1]:g}] {r[i]:.2f}" for i in worst))
    if a.json:
        Path(a.json).write_text(json.dumps({
            "pilot": a.npz, "kappa": a.kappa, "smooth": a.smooth, "skip": sorted(skip), "pt_min": ptmin, "nmin": a.nmin,
            "pp_cost": a.pp_cost, "windows": wl.tolist(), "sigma_mb": sig.tolist(),
            "auau": {"pilot": NA0.tolist(), "neyman": NAn.tolist(), "target": NAt.tolist()},
            "pp": {"pilot": NP0.tolist(), "target": NPt.tolist()},
            "yield_share": {n: np.nan_to_num(r["ysh"]).tolist() for n, r in report.items()}}, indent=1))
        print(f"-> {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
