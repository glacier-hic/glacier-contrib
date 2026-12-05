#!/usr/bin/env python3
"""
diag_width_plot.py -- the figure and numbers of diag_width.py (D1-D3) for one case, with D4 from
the case's stored smooth spectra.

    python diag_width_plot.py OUT/gluon40_y0/wake_2d_seed0002 [-o OUT/figs/diag_width.png]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import results as R  # noqa: E402

PT_BINS = ((0.5, 1.0), (1.0, 2.0), (2.0, 4.0))


def rms(x, w):
    s = np.sum(w)
    return float(np.sqrt(np.sum(w * x * x) / s)) if s > 0 else np.nan


def analyse(stem, sigma_r=None):
    from jetscape import wake2d
    sigma_r = wake2d.SIGMA_R_DEFAULT if sigma_r is None else sigma_r
    z = np.load(stem + "_diag_width.npz")
    d = R.load_case([stem], sigma_r)
    n = len(z["eta_c"])
    taus, etas = z["taus"], z["etas"]
    ug = np.arange(-2.0, 2.0 + 1e-9, 0.05)
    out = {"taus": taus, "u": ug, "n": n}
    # D1: 3D profile per unit eta_s against the 2D Gram-Charlier rebuild (both routes)
    p3 = np.zeros((len(taus), len(ug)))
    p2 = {r: np.zeros((len(taus), len(ug))) for r in ("calibrated", "solver")}
    for i in range(n):
        u = etas - z["eta_c"][i]
        s2 = sigma_r ** 2 + max(float(z["eta_var"][i]), 0.0)
        w = wake2d.gram_charlier_weights(ug + z["eta_c"][i], z["eta_c"][i], s2, 2)
        for k in range(len(taus)):
            p3[k] += np.interp(ug, u, z["profile"][i, k]) / n     # already per unit eta_s
            m0, m1 = d["S2"]["M0"][i, k], d["S2"]["M1"][i, k]
            for r, key in (("calibrated", "M2c"), ("solver", "M2s")):
                if key in d["S2"]:
                    p2[r][k] += (m0 * w[0] + m1 * w[1] + d["S2"][key][i, k] * w[2]) / n
    out["p3"], out["p2"] = p3, p2
    out["rms_fluid"] = {"3D": [rms(ug, p3[k]) for k in range(len(taus))],
                        **{f"2D {r}": [rms(ug, v[k]) for k in range(len(taus))]
                           for r, v in p2.items()}}
    # D2: the wake's longitudinal rapidity y_L = Pi / H per slice, and its slope in u
    yl = np.zeros((len(taus), len(ug)))
    hw = np.zeros((len(taus), len(ug)))
    kap = []
    for k in range(len(taus)):
        num = den = 0.0
        for i in range(n):
            u = etas - z["eta_c"][i]
            pi_, h_ = z["Pi"][i, k], z["H"][i, k]
            yl[k] += np.interp(ug, u, pi_) / n
            hw[k] += np.interp(ug, u, h_) / n
            sel = np.abs(u) < 1.0
            num += np.sum(u[sel] * pi_[sel])
            den += np.sum(u[sel] ** 2 * h_[sel])
        kap.append(num / den if den else np.nan)
    out["yL"] = np.where(np.abs(hw) > 1e-3 * np.abs(hw).max(), yl / np.where(hw != 0, hw, 1), np.nan)
    out["kappa"] = kap
    # D3: direct hadrons, phi integrated, per pT bin: 3D, 3D without longitudinal flow, 2D
    pts, dyg = z["pt"], z["dy"]
    dpt = pts[1] - pts[0]
    sp3 = z["spec"].sum(axis=2)            # (events, dy, pT): pi+ + K+ + p
    spn = z["spec_noflow"].sum(axis=2)
    out["dNdy"] = {}
    y0 = np.array([x["gun_y"] for x in d["info"]])[:n]
    for lo, hi in PT_BINS:
        m = (pts >= lo) & (pts < hi)
        v3 = (sp3[:, :, m] * pts[m]).sum(-1).mean(0) * dpt * 2
        vn = (spn[:, :, m] * pts[m]).sum(-1).mean(0) * dpt * 2
        # 2D: the stored fold (phi summed), its own pT grid, on the same Delta y grid
        w2 = {}
        for r in ("2D calibrated", "2D solver"):
            if r not in d["W"]:
                continue
            W = d["W"][r][:n]
            mm = (d["pts"] >= lo) & (d["pts"] < hi)
            dp2 = d["pts"][1] - d["pts"][0]
            vals = []
            for i in range(n):
                f = (2 * W[i].sum(1)[:, mm, :].sum(-1) * (d["dphi"][1] - d["dphi"][0])
                     * d["pts"][mm]).sum(-1) * dp2
                vals.append(np.interp(dyg, d["ys"] - y0[i], f))
            w2[r] = np.mean(vals, 0)
        out["dNdy"][(lo, hi)] = {"3D": v3, "3D no long. flow": vn, **w2}
    out["dy"] = dyg
    return out


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("stem")
    p.add_argument("-o", "--out", default=None)
    a = p.parse_args(argv)
    o = analyse(a.stem)
    out = a.out or a.stem + "_diag_width.png"
    taus = o["taus"]
    ks = [int(np.argmin(np.abs(taus - t))) for t in (4.0, 8.0)]
    fig, ax = plt.subplots(2, 4, figsize=(17, 7.5))
    for row, k in enumerate(ks):
        a_ = ax[row, 0]
        a_.plot(o["u"], o["p3"][k], color="k", label="3D")
        for r, c in (("calibrated", "#1f77b4"), ("solver", "#d62728")):
            a_.plot(o["u"], o["p2"][r][k], color=c, label=f"2D {r} (Gram-Charlier)")
        a_.set_title(f"D1: wake energy per eta_s, tau = {taus[k]:.0f} fm/c", fontsize=8)
        a_.set_xlabel("u = eta_s - eta_c"); a_.legend(fontsize=6)
        a_ = ax[row, 1]
        a_.plot(o["u"], o["yL"][k], color="k")
        a_.plot(o["u"], o["kappa"][k] * o["u"], ls="--", color="#888",
                label=f"slope kappa = {o['kappa'][k]:.3f}")
        a_.set_ylim(-0.5, 0.5)
        a_.set_title(f"D2: the wake's longitudinal rapidity y_L = Pi / H, tau = {taus[k]:.0f}", fontsize=8)
        a_.set_xlabel("u = eta_s - eta_c"); a_.legend(fontsize=6)
    pos = [(0, 2), (0, 3), (1, 2)]
    for (r_, c_), key in zip(pos, o["dNdy"]):
        a_ = ax[r_, c_]
        for lab, v in o["dNdy"][key].items():
            col = {"3D": "k", "3D no long. flow": "#2ca02c", "2D calibrated": "#1f77b4",
                   "2D solver": "#d62728"}[lab]
            a_.plot(o["dy"], v, color=col, label=f"{lab}: rms {rms(o['dy'], np.clip(v, 0, None)):.3f}")
        a_.set_title(f"D3: direct charged dN/dy (all dphi), {key[0]:g} < pT < {key[1]:g} GeV", fontsize=8)
        a_.set_xlabel("Delta y"); a_.legend(fontsize=6); a_.axhline(0, color="#999", lw=0.6)
    a_ = ax[1, 3]
    a_.axis("off")
    txt = ["fluid rms in u (D1):"] + [f"  {k}: " + ", ".join(f"{x:.3f}" for x in v) + "  (tau = "
                                       + ", ".join(f"{t:.0f}" for t in taus) + ")"
                                       for k, v in o["rms_fluid"].items()]
    txt += ["", "kappa (D2): " + ", ".join(f"{x:.3f}" for x in o["kappa"])]
    a_.text(0, 1, "\n".join(txt), va="top", fontsize=7, family="monospace")
    fig.suptitle(f"Why the 2D hadron wake is narrower: {os.path.basename(os.path.dirname(a.stem))}, "
                 f"{o['n']} events", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"-> {out}")
    for k, v in o["rms_fluid"].items():
        print("fluid rms", k, np.round(v, 3))
    print("kappa", np.round(o["kappa"], 3))
    for key, dd in o["dNdy"].items():
        print("D3", key, {lab: round(rms(o["dy"], np.clip(v, 0, None)), 3) for lab, v in dd.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
