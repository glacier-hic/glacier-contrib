"""
hybrid_cluster_had/summary_star.py -- one summary figure of the jet hadronizations in central Au+Au at 200 GeV
against STAR: charged-hadron and pion R_AA and charged-jet R_AA^Pythia (R = 0.2, 0.3, 0.4).

    python summary_star.py [--out ../results/hybrid_cluster_had/summary_star]

Inputs (all made with auau_calibration/auau_raa.py, --min-entries 10 on the p+p side, the same p+p reference
pp_ref_w* of /prod/OO-RHIC_phys):
- absolute R_AA, GB10, run 1' parts b + c (about 58 000 events each): iColored with the real remnants and its
  holes + partner copies as negative hadrons (icolR_neghad), Colorless with the close-pair shift (clcps),
  HybridHadronization original-like (hyb_orig): ../results/gb10_raa/auau_raa_run1p_bc_*_min10.json;
- Hybrid + cluster variants, Mac, run 1' part b, seeds 967001-967008 (2240 events, n_frag 2): too few events
  for an R_AA of their own, so each is shown as GB10's Hybrid R_AA times its ratio to the Mac Hybrid baseline
  on the same events (sum of weighted Au+Au yields per bin, variant / baseline; the events, showers and media
  are identical, only the hadronization differs). The ratio's error is a leave-one-seed-out jackknife over
  the 8 seeds (../results/auau_raa_jk_<variant>_<k>_min10.json), combined with GB10's error.
STAR: charged hadrons (h+ + h-)/2 |eta| < 0.5, 0-5 % (nucl-ex/0305015); pi+ + pi- |y| < 0.5, 0-12 %
(1110.0579); charged jets anti-kT, p_T,lead > 5 GeV, PYTHIA p+p reference, 0-10 % (2006.00582). The models
are 0-10 % (b < 4.7 fm); the jet R_AA uses STAR's convention (lead cut on Au+Au only). Model results.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OOR = HERE.parent
RES = OOR / "results"
GB = RES / "gb10_raa"

ABS = [("iColored (holes as hadrons)", "icolR_neghad", "tab:blue"),
       ("Colorless + close-pair shift", "clcps", "tab:green"),
       ("Hybrid (original-like)", "hyb_orig", "black")]
SCALED = [("Hybrid + cluster, m < 2.0 GeV", "cl20", "tab:red", "o"),
          ("Hybrid + cluster, m < 3.8 GeV", "cl38", "tab:orange", "s"),
          ("Hybrid + cluster 3.8 + hole clusters", "cl38_holes", "tab:purple", "D"),
          ("Hybrid, LBT colour tags on", "tags", "tab:brown", "^"),
          ("Hybrid tags on + cluster 2.0", "tags_cl20", "tab:pink", "v")]
EXTRA = [("Hybrid + cluster 2.0, tuned weights (closure test)", "cl20_tuned")]
PANELS = [("had_star", "charged hadrons, |η| < 0.5"), ("pion_star", "π±, |y| < 0.5"),
          ("chjet_R0.2_star", "charged jets R = 0.2"), ("chjet_R0.3_star", "charged jets R = 0.3"),
          ("chjet_R0.4_star", "charged jets R = 0.4")]


def load(p):
    return json.load(open(p))["raa"]


def star_points(key):
    if key == "had_star":
        h = json.load(open(OOR / "refs/star_auau200_hadrons/star_hadron_raa.json"))["hadron"]["centrality"]
        pts = h["0-5%"]
        return [(p["lo"], p["hi"], p["value"], p.get("stat_syst", 0.), 0.) for p in pts], "STAR 0-5 %"
    if key == "pion_star":
        pts = json.load(open(OOR / "refs/star_auau200_hadrons/star_hadron_raa.json"))["pion"]["points"]
        return [(p["lo"], p["hi"], p["value"], p["stat"], p["syst"]) for p in pts], "STAR 0-12 %"
    r = key.split("_")[1]
    pts = json.load(open(OOR / "refs/star_auau200_chjet/star_chjet_raa.json"))["centrality"]["0-10"][r.replace("R", "R")]
    out = []
    for p in pts:
        st = max(p.get("stat_hi", 0.), p.get("stat_lo", 0.))
        sy = np.hypot(max(p.get("sys_corr_hi", 0.), p.get("sys_corr_lo", 0.)),
                      max(p.get("sys_shape_hi", 0.), p.get("sys_shape_lo", 0.)))
        out.append((p["lo"], p["hi"], p["value"], st, sy))
    return out, "STAR 0-10 %"


def scaled(var, key, hyb):
    """GB10 Hybrid R_AA x (variant / Mac baseline) with the jackknife error of the ratio"""
    full_v, full_b = load(RES / f"auau_raa_mac_b_{var}_min10.json"), load(RES / "auau_raa_mac_b_hyb_B1_min10.json")
    yv, yb = np.array(full_v[key]["auau"]), np.array(full_b[key]["auau"])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = yv / yb
        rk = []
        for k in range(1, 9):
            fv, fb = RES / f"auau_raa_jk_{var}_{k}_min10.json", RES / f"auau_raa_jk_B1_{k}_min10.json"
            if fv.exists() and fb.exists():
                rk.append(np.array(load(fv)[key]["auau"]) / np.array(load(fb)[key]["auau"]))
        rk = np.array(rk)
        n = len(rk)
        sr = np.sqrt((n - 1) / n * np.sum((rk - rk.mean(0)) ** 2, axis=0)) if n > 1 else np.full_like(r, np.nan)
        R = np.array(hyb[key]["raa"]) * r
        E = np.abs(R) * np.hypot(np.array(hyb[key]["err"]) / np.array(hyb[key]["raa"]), sr / np.abs(r))
    return np.array(hyb[key]["edges"]), R, E, r, sr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(RES / "hybrid_cluster_had" / "summary_star"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    hyb = load(GB / "auau_raa_run1p_bc_hyb_orig_min10.json")
    fig, axs = plt.subplots(2, 3, figsize=(17, 10))
    axs = axs.ravel()
    txt = ["R_AA per bin: GB10 models (absolute) and Mac Hybrid + cluster variants (GB10 Hybrid x paired ratio)"]
    for ip, (key, title) in enumerate(PANELS):
        ax = axs[ip]
        pts, slab = star_points(key)
        for lo, hi, v, st, sy in pts:
            ax.add_patch(Rectangle((lo, v - sy), hi - lo, 2 * sy, color="0.8", lw=0, zorder=1))
        x = np.array([0.5 * (p[0] + p[1]) for p in pts])
        hs = ax.errorbar(x, [p[2] for p in pts], [p[3] for p in pts], fmt="ko", ms=5, zorder=5, label="STAR")
        ax.legend([hs], [slab + (" (grey boxes: syst.)" if "jet" in key else "")], loc="upper left", fontsize=9,
                  frameon=False)
        txt.append(f"\n== {key} ({title})")
        for lab, f, c in ABS:
            r = load(GB / f"auau_raa_run1p_bc_{f}_min10.json")[key]
            e = np.array(r["edges"])
            xc = 0.5 * (e[1:] + e[:-1])
            y, er = np.array(r["raa"]), np.array(r["err"])
            ax.fill_between(xc, y - er, y + er, color=c, alpha=0.18, lw=0, zorder=2)
            ax.plot(xc, y, "-", color=c, lw=2, zorder=3, label=lab + " [GB10]")
            txt.append(f"  {lab:46s} " + " ".join(f"{v:.3f}+-{s:.3f}" for v, s in zip(y, er)))
        txt.append("  bins " + " ".join(f"{v:g}" for v in hyb[key]["edges"]))
        for j, (lab, var, c, m) in enumerate(SCALED + [(l, v, "gray", "x") for l, v in EXTRA]):
            e, R, E, r, sr = scaled(var, key, hyb)
            xc = 0.5 * (e[1:] + e[:-1])
            txt.append(f"  {lab:46s} " + " ".join(f"{v:.3f}+-{s:.3f}" for v, s in zip(R, E))
                       + "   ratio to baseline " + " ".join(f"{v:.2f}+-{s:.2f}" for v, s in zip(r, sr)))
            if (lab, var) in EXTRA or "jet" not in key:
                continue  # hadrons: too few high-pT hadrons in the Mac sample (table only)
            dx = (j - 2) * 0.12 * np.diff(e).min()
            ok = np.isfinite(R) & np.isfinite(E) & (E < 1.0)
            ax.errorbar(xc[ok] + dx, R[ok], E[ok], fmt=m, color=c, ms=5, mfc="white", zorder=4,
                        label=lab + " [Mac, scaled]")
        if "jet" not in key:
            ax.text(0.98, 0.97, "Mac cluster variants not shown:\n2240 events too few above 5 GeV\n(values in summary_star.txt)",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8, color="0.3")
        ax.set_title(title)
        ax.set_xlabel("p_T [GeV]" if "jet" not in key else "p_T,jet^ch [GeV]")
        ax.set_ylabel("R_AA" if "jet" not in key else "R_AA^Pythia")
        ax.set_ylim(0, 1.0 if "jet" not in key else 0.8)
        ax.set_xlim(min(e[0], x.min() - 0.5), max(e[-1], x.max() + 0.5))
        ax.grid(alpha=0.25)
    axs[5].axis("off")
    h, l = axs[2].get_legend_handles_labels()
    axs[5].legend(h, l, loc="center", fontsize=10, frameon=False)
    axs[5].text(0.0, 0.02, "Au+Au 200 GeV, models 0-10 % (b < 4.7 fm), run 1' (XS-ISR T3, LBT without colour tags\n"
                "unless stated). Mac variants: GB10 Hybrid R_AA x ratio to the Mac Hybrid baseline on the same\n"
                "2240 events (jackknife errors). Model results, not vetted.", fontsize=8.5,
                transform=axs[5].transAxes)
    fig.suptitle("Jet hadronization in central Au+Au against STAR: hadron and charged-jet R_AA", fontsize=14)
    fig.tight_layout()
    fig.savefig(out / "summary_star.png", dpi=130)
    fig.savefig(out / "summary_star.pdf")
    (out / "summary_star.txt").write_text("\n".join(txt) + "\n")
    print("\n".join(txt))
    print(f"\nwrote {out}/summary_star.png, .pdf, .txt")


if __name__ == "__main__":
    main()
