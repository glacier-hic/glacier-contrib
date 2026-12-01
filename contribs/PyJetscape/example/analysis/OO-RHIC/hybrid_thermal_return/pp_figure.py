#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/pp_figure.py

The p+p reference figure set: every hadronization against p+p data at 200 GeV (hadrons, full jets) and against each other
(charged jets, no measured p+p spectrum in refs/), with the old tuned reference (pp_ref) and PYTHIA 8 (detroit, iColored
chain) from the hard tune's pp_ref_check.json where the observable exists. Reads results/pp_vs_data/*.json
(pp_vs_data.py), results/pp_jets/*.json (pp_jets.py), results/pp_vs_data/old_refs.json (pp_old_vs_data.py).

    python pp_figure.py --res /data/AuAu-RHIC_phys/hybrid_thermal_return/results --out DIR
Writes DIR/pp_A_hadrons.png, pp_B_fulljets.png, pp_C_chjets_all.png, pp_C_chjets_lead5.png, pp_D_summary.png (200 dpi),
DIR/pp_summary.json and DIR/pp_reference.html (self-contained). Model results, not vetted.
"""

from __future__ import annotations

import argparse
import base64
import json
import os

import numpy as np

SETS = [  # (set, plain name, family, style)  solid: 200 GeV / with remnants; dashed: eCM 0 / without remnants
    ("PPHSC200", "Colorless 200 GeV", "Colorless", "-"),
    ("PPHSC", "Colorless eCM 0", "Colorless", "--"),
    ("PPHS200R", "Hybrid 200 GeV + remnants", "Hybrid", "-"),
    ("PPHS", "Hybrid eCM 0", "Hybrid", "--"),
    ("PPHS200RNR", "Hybrid no reco, 200 GeV + rem.", "Hybrid no reco", "-"),
    ("PPHSNR", "Hybrid no reco, eCM 0", "Hybrid no reco", "--"),
    ("PPHSER", "iColored tuned (real remnants)", "iColored", "-"),
    ("PPHSE", "iColored, no remnants", "iColored", "--"),
]
COL = {"Colorless": "#1f77b4", "Hybrid": "#ff7f0e", "Hybrid no reco": "#2ca02c", "iColored": "#9467bd"}
OLD = {"pp_ref": ("old tuned ref. [pp_ref]", "s", "#555555"),
       "pythia8_detroit_ic": ("PYTHIA 8 detroit [pythia8_detroit_ic]", "D", "#bbbbbb")}
COMPLETE = {"h": (8.5, 1e9), "pi": (9.0, 1e9), "pi0": (8.5, 1e9), "full_eta0": (9.7, 31.4), "full_eta1": (9.7, 31.4)}
TITLE = {"h": "STAR charged (h+ + h-)/2, |eta| < 0.5", "pi": "STAR (pi+ + pi-)/2, |y| < 0.5",
         "pi0": "PHENIX pi0, |eta| < 0.35 [(pi+ + pi-)/2 proxy]",
         "full_eta0": "STAR full jets R = 0.5, |eta| < 0.5", "full_eta1": "STAR full jets R = 0.5, 0.5 < |eta| < 0.9"}
NORM = {"h": "NSD yield, sigma_NSD = 30 mb (+-12 %)", "pi": "NSD yield, sigma_NSD = 30 mb (+-12 %)",
        "pi0": "E d3sigma/dp3 [mb GeV^-2]; PHENIX norm. 9.7 %", "full_eta0": "d2sigma/dpT deta [pb/GeV]; STAR norm. 5.6 %",
        "full_eta1": "d2sigma/dpT deta [pb/GeV]; STAR norm. 5.6 %"}
OLDKEY = {"h": "h_star", "pi": "pi_star", "pi0": "pi_phenix"}


def wmean(r, e, m):
    r, e = np.asarray(r)[m], np.asarray(e)[m]
    ok = np.isfinite(r) & (e > 0)
    if not ok.any():
        return float("nan"), float("nan")
    w = 1 / e[ok] ** 2
    return float((r[ok] * w).sum() / w.sum()), float(1 / np.sqrt(w.sum()))


def first_run(c, ok):
    """(lo, hi) edges of the longest contiguous run of bins with ok (bin centres c)."""
    best, cur = None, None
    for i, k in enumerate(ok):
        if k:
            cur = (cur[0], i) if cur else (i, i)
            if best is None or cur[1] - cur[0] > best[1] - best[0]:
                best = cur
        else:
            cur = None
    return best


def missing_est(sw):  # superseded by the calibrated edge-share criterion; kept for ppx_check.py
    """estimated share of the windows not generated, per bin, from the per-window shares sw (windows x bins): below the
    lowest window s0^2 / s1, above the highest s_-1^2 / s_-2 (geometric continuation of the step between the two outermost
    windows on each side; s0 itself where s1 = 0)."""
    sw = np.asarray(sw, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lo = np.where(sw[1] > 0, sw[0] ** 2 / sw[1], sw[0])
        hi = np.where(sw[-2] > 0, sw[-1] ** 2 / sw[-2], sw[-1])
    return np.minimum(lo, 1.0), np.minimum(hi, 1.0)


def complete_ranges(PV, PJ, crit_lo, crit_hi, top):
    """complete pT range per observable: bins where, in every set, the lowest generated window gives less than crit_lo and
    the highest less than crit_hi of the yield, and the bin lies below the highest pTHat edge (top). Calibrated on the 7-40
    sets against their 5-80 extension (ppx_check.py): with 0.15 / 0.5 the windows actually missing gave at most 2.6 %
    (below) and 4.1 % (above) in any set and observable. The longest contiguous run, as bin edges (upper edge 1e9 when it
    reaches the last bin of a hadron spectrum). Also returns missing_est (kept for reference)."""
    out, est = {}, {}
    for key in ("h", "pi", "pi0"):
        o0 = PV[SETS[0][0]]["obs"][key]
        lo_ = np.array(o0["pt_lo"]); hi_ = np.array(o0["pt_hi"])
        sw = [np.array(PV[s]["obs"][key]["share_per_window"]) for s, *_ in SETS]
        sl = np.max([w[0] for w in sw], 0); sh = np.max([w[-1] for w in sw], 0)
        ok = (sl < crit_lo) & (sh < crit_hi) & (hi_ <= top) & (lo_ >= 2.0) & (np.array(o0["model"]) > 0)
        r = first_run(0.5 * (lo_ + hi_), ok)
        out[key] = (float(lo_[r[0]]), float(hi_[r[1]]) if r[1] < len(lo_) - 1 else 1e9)
        est[key] = {"share_lowest_max": sl.tolist(), "share_highest_max": sh.tolist()}
    for key in PJ[SETS[0][0]]["obs"]:
        o0 = PJ[SETS[0][0]]["obs"][key]
        e = np.array(o0["edges"])
        sw = [np.array(PJ[s]["obs"][key]["share_per_window"]) for s, *_ in SETS]
        sl = np.max([w[0] for w in sw], 0); sh = np.max([w[-1] for w in sw], 0)
        r = first_run(0.5 * (e[1:] + e[:-1]), (sl < crit_lo) & (sh < crit_hi) & (e[1:] <= top) & (np.array(o0["value"]) > 0))
        out[key] = (float(e[r[0]]), float(e[r[1] + 1]))
        est[key] = {"share_lowest_max": sl.tolist(), "share_highest_max": sh.tolist()}
    return out, est


def main(argv=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vd", default="pp_vs_data", help="results subdirectory of the pp_vs_data.py outputs")
    ap.add_argument("--jd", default="pp_jets", help="results subdirectory of the pp_jets.py outputs")
    ap.add_argument("--old-summary", default=None, help="pp_summary.json of the 7-40 run: a second row per set in the table")
    ap.add_argument("--notes", default=None, help="HTML file inserted as the page's notes (replaces the default paragraph)")
    ap.add_argument("--crit-lo", type=float, default=0.15, help="complete where the lowest window gives less than this")
    ap.add_argument("--crit-hi", type=float, default=0.5, help="... and the highest window less than this (every set)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "legend.fontsize": 9})
    PV = {s: json.load(open(f"{a.res}/{a.vd}/{s}.json")) for s, *_ in SETS}
    PJ = {s: json.load(open(f"{a.res}/{a.jd}/{s}.json")) for s, *_ in SETS}
    WIN = PV[SETS[0][0]].get("windows", [[7, 9], [9, 11], [11, 14], [14, 18], [18, 23], [23, 30], [30, 40]])
    WLAB = f"{WIN[0][0]:g}-{WIN[-1][1]:g}"
    cr, MISS = complete_ranges(PV, PJ, a.crit_lo, a.crit_hi, WIN[-1][1])
    COMPLETE.update(cr)
    print("pp_figure.py: windows", WLAB, "complete ranges", {k: v for k, v in COMPLETE.items()})
    OLDR = json.load(open(f"{a.res}/pp_vs_data/old_refs.json"))["samples"]
    data_jet = json.load(open("/home/putschke/prod_test/js-contrib/contribs/PyJetscape/example/analysis/OO-RHIC/data/data.json"))
    CHK = json.load(open("/home/putschke/prod_test/js-contrib/contribs/PyJetscape/example/analysis/OO-RHIC/results/pp_ref_check.json"))["samples"]
    summary = {}
    legend_handles = [Line2D([], [], color=COL[f], ls=st, lw=2, label=f"{name} [{s}]") for s, name, f, st in SETS]
    legend_handles += [Line2D([], [], color=c, marker=mk, ls="", label=lab) for lab, mk, c in OLD.values()]
    legend_handles += [Line2D([], [], color="k", marker="*", ls="", ms=9, label="data")]

    def panel(fig, gs, key, x, xlo, xhi, data, derr, models, olds, ylab):
        """spectrum on top, model/data in two rows (with remnants / 200 GeV; without / eCM 0)."""
        ax0 = fig.add_subplot(gs[0]); ax1 = fig.add_subplot(gs[1], sharex=ax0); ax2 = fig.add_subplot(gs[2], sharex=ax0)
        ax0.errorbar(x, data, derr, fmt="*", color="k", ms=8, zorder=5)
        for s, name, fam, st in SETS:
            v, e = models[s]
            ax0.plot(x, v, st, color=COL[fam], lw=1.6)
            axr = ax1 if st == "-" else ax2
            r = np.asarray(v) / np.asarray(data); re = np.asarray(e) / np.asarray(data)
            axr.plot(x, r, st, color=COL[fam], lw=1.6)
            axr.fill_between(x, r - re, r + re, color=COL[fam], alpha=0.2, lw=0)
        for o, (xo, ro) in olds.items():
            lab, mk, c = OLD[o]
            for axr in (ax1, ax2):
                axr.plot(xo, ro, mk, color=c, ms=5, mfc="none" if o == "pythia8_detroit_ic" else c)
        for axr, t in ((ax1, "with remnants / 200 GeV"), (ax2, "without remnants / eCM 0")):
            axr.fill_between(x, 1 - np.asarray(derr) / np.asarray(data), 1 + np.asarray(derr) / np.asarray(data), color="k", alpha=0.12, lw=0)
            axr.axhline(1, color="k", lw=0.6)
            axr.set_ylim(0, 3.2 if key in ("h", "pi", "pi0") else 2.0)
            axr.text(0.02, 0.88, t, transform=axr.transAxes, fontsize=9)
            axr.set_ylabel("model / data")
        for axx in (ax0, ax1, ax2):
            lo, hi = COMPLETE[key]
            axx.axvspan(xlo, lo, color="0.85", lw=0, zorder=0)
            if hi < xhi:
                axx.axvspan(hi, xhi, color="0.85", lw=0, zorder=0)
            axx.set_xlim(xlo, xhi)
        ax0.set_yscale("log"); ax0.set_ylabel(ylab); ax0.set_title(TITLE[key])
        ax0.text(0.98, 0.95, NORM[key] + f"\nshaded: incomplete (pTHat windows {WLAB} GeV)", transform=ax0.transAxes, ha="right", va="top", fontsize=8)
        ax2.set_xlabel("pT (GeV)" if key in ("h", "pi", "pi0") else "jet pT (GeV)")
        plt.setp(ax0.get_xticklabels(), visible=False); plt.setp(ax1.get_xticklabels(), visible=False)

    # A. hadrons
    fig = plt.figure(figsize=(18, 9.5))
    outer = fig.add_gridspec(1, 3, wspace=0.28, left=0.05, right=0.80, top=0.95, bottom=0.07)
    for i, key in enumerate(("h", "pi", "pi0")):
        o0 = PV["PPHSC200"]["obs"][key]
        c = 0.5 * (np.array(o0["pt_lo"]) + np.array(o0["pt_hi"])); m = c >= 2.0
        gs = outer[i].subgridspec(3, 1, height_ratios=[2.2, 1, 1], hspace=0.05)
        models = {s: (np.array(PV[s]["obs"][key]["model"])[m], np.array(PV[s]["obs"][key]["model_err"])[m]) for s, *_ in SETS}
        olds = {}
        for o in OLD:
            rows = OLDR[o]["obs"][OLDKEY[key]]
            olds[o] = (np.array([(r["lo"] + r["hi"]) / 2 for r in rows]), np.array([r["ratio"] for r in rows]))
        panel(fig, gs, key, c[m], 2.0, max(c[m]) + 1, np.array(o0["data"])[m], np.array(o0["data_err"])[m], models, olds,
              "1/(2 pi pT) d2N/dpT dy (NSD) [GeV^-2]" if key != "pi0" else "E d3sigma/dp3 [mb GeV^-2]")
        for s, *_ in SETS:
            o = PV[s]["obs"][key]; cc = 0.5 * (np.array(o["pt_lo"]) + np.array(o["pt_hi"]))
            summary.setdefault(s, {})[key] = wmean(o["ratio"], o["ratio_err"], (cc >= COMPLETE[key][0]) & (cc < COMPLETE[key][1]))
    fig.legend(handles=legend_handles, loc="center left", bbox_to_anchor=(0.81, 0.5), frameon=False)
    fig.savefig(f"{a.out}/pp_A_hadrons.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # B. full jets
    fig = plt.figure(figsize=(13.5, 9.5))
    outer = fig.add_gridspec(1, 2, wspace=0.25, left=0.07, right=0.74, top=0.95, bottom=0.07)
    for i, (key, dk) in enumerate((("full_eta0", "star_jets_eta0"), ("full_eta1", "star_jets_eta1"))):
        d = data_jet[dk]; e = np.asarray(d["edges"], float); c = 0.5 * (e[:, 0] + e[:, 1])
        val = np.asarray(d["value"]); err = np.hypot(np.asarray(d["stat"]), np.asarray(d["sys"]))
        gs = outer[i].subgridspec(3, 1, height_ratios=[2.2, 1, 1], hspace=0.05)
        models = {s: (np.array(PJ[s]["obs"][key]["value"]), np.array(PJ[s]["obs"][key]["err"])) for s, *_ in SETS}
        panel(fig, gs, key, c, 6.0, float(e[-1, 1]), val, err, models, {}, "d2sigma/dpT deta [pb/GeV]")
        cm = (c >= COMPLETE[key][0]) & (c < COMPLETE[key][1])
        for s, *_ in SETS:
            v, ee = models[s]
            r = v / val; re = r * np.hypot(ee / np.maximum(v, 1e-300), err / val)
            summary[s][key] = wmean(r, re, cm)
    fig.legend(handles=legend_handles[:-3] + [legend_handles[-1]], loc="center left", bbox_to_anchor=(0.75, 0.5), frameon=False)
    fig.savefig(f"{a.out}/pp_B_fulljets.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # C. charged jets: model-to-model, ratio to PYTHIA 8 detroit (pp_ref_check), all jets and lead > 5 GeV
    for cut, tag in (("nocut", "all"), ("lead5", "lead5")):
        fig = plt.figure(figsize=(18, 9.5))
        outer = fig.add_gridspec(1, 3, wspace=0.28, left=0.05, right=0.80, top=0.95, bottom=0.07)
        for i, R in enumerate((0.2, 0.3, 0.4)):
            k = f"ch_R{R}_{cut}"
            e = np.array(PJ["PPHSC200"]["obs"][k]["edges"]); c = 0.5 * (e[1:] + e[:-1])
            ck = f"chjet_R{R}" if cut == "nocut" else f"chjet_R{R}_lead5"
            ref = np.array(CHK["pythia8_detroit_ic"]["spectra"][ck]["value"]); refe = np.array(CHK["pythia8_detroit_ic"]["spectra"][ck]["err"])
            gs = outer[i].subgridspec(3, 1, height_ratios=[2.2, 1, 1], hspace=0.05)
            ax0 = fig.add_subplot(gs[0]); ax1 = fig.add_subplot(gs[1], sharex=ax0); ax2 = fig.add_subplot(gs[2], sharex=ax0)
            for o, (lab, mk, col) in OLD.items():
                v = np.array(CHK[o]["spectra"][ck]["value"])
                ax0.plot(c, v, mk, color=col, mfc="none" if o == "pythia8_detroit_ic" else col)
                if o == "pp_ref":
                    for axr in (ax1, ax2):
                        axr.plot(c, v / ref, mk, color=col, ms=5)
            for s, name, fam, st in SETS:
                v = np.array(PJ[s]["obs"][k]["value"]); ee = np.array(PJ[s]["obs"][k]["err"])
                ax0.plot(c, v, st, color=COL[fam], lw=1.6)
                axr = ax1 if st == "-" else ax2
                axr.plot(c, v / ref, st, color=COL[fam], lw=1.6)
                axr.fill_between(c, (v - ee) / ref, (v + ee) / ref, color=COL[fam], alpha=0.2, lw=0)
            for axr, t in ((ax1, "with remnants / 200 GeV"), (ax2, "without remnants / eCM 0")):
                axr.fill_between(c, 1 - refe / ref, 1 + refe / ref, color="k", alpha=0.12, lw=0)
                axr.axhline(1, color="k", lw=0.6); axr.set_ylim(0, 2.5); axr.set_ylabel("model / PYTHIA 8")
                axr.text(0.02, 0.88, t, transform=axr.transAxes, fontsize=9)
            ax0.set_yscale("log"); ax0.set_ylabel("d2sigma/dpT deta [mb/GeV]")
            ax0.set_title(f"charged jets anti-kT R = {R}, |eta_jet| < {1 - R:.1f}" + (", leading track > 5 GeV" if cut == "lead5" else ""))
            ax0.text(0.98, 0.95, "model-to-model: no measured p+p\ncharged-jet spectrum in refs/", transform=ax0.transAxes, ha="right", va="top", fontsize=8)
            ax2.set_xlabel("charged-jet pT (GeV)")
            plt.setp(ax0.get_xticklabels(), visible=False); plt.setp(ax1.get_xticklabels(), visible=False)
            for s, *_ in SETS:
                v = np.array(PJ[s]["obs"][k]["value"]); ee = np.array(PJ[s]["obs"][k]["err"])
                ck_ = COMPLETE[f"ch_R{R}_{cut}"]
                summary[s][f"chjet_R{R}_{tag}_over_pythia8"] = wmean(v / ref, np.hypot(ee / ref, v * refe / ref ** 2),
                                                                     (c >= max(10, ck_[0])) & (c < ck_[1]))
            for axx in (ax0, ax1, ax2):
                lo, hi = COMPLETE[f"ch_R{R}_{cut}"]
                axx.axvspan(e[0], lo, color="0.85", lw=0, zorder=0)
                if hi < e[-1]:
                    axx.axvspan(hi, e[-1], color="0.85", lw=0, zorder=0)
                axx.set_xlim(e[0], e[-1])
        fig.legend(handles=legend_handles[:-1], loc="center left", bbox_to_anchor=(0.81, 0.5), frameon=False)
        fig.savefig(f"{a.out}/pp_C_chjets_{tag}.png", dpi=200, bbox_inches="tight"); plt.close(fig)

    # D. summary: model/data averaged over the complete range
    keys = [("h", "STAR charged\nhadrons"), ("pi", "STAR pions"), ("pi0", "PHENIX pi0"), ("full_eta0", "STAR full jets\n|eta| < 0.5"), ("full_eta1", "STAR full jets\n0.5 < |eta| < 0.9")]
    fig, ax = plt.subplots(figsize=(14, 6))
    for j, (k, lab) in enumerate(keys):
        for i, (s, name, fam, st) in enumerate(SETS):
            v, e = summary[s][k]
            ax.errorbar(j + (i - 4.5) * 0.075, v, e, fmt="o" if st == "-" else "s", color=COL[fam], mfc=COL[fam] if st == "-" else "none", ms=7)
        for o, (olab, mk, col) in OLD.items():
            if k in OLDKEY:
                rows = OLDR[o]["obs"][OLDKEY[k]]
                cc = np.array([(r["lo"] + r["hi"]) / 2 for r in rows])
                v, e = wmean([r["ratio"] for r in rows], [r["ratio_err"] for r in rows], (cc >= COMPLETE[k][0]) & (cc < COMPLETE[k][1]))
                summary.setdefault(o, {})[k] = (v, e)
                ax.errorbar(j + (3.7 if o == "pp_ref" else 4.5) * 0.075, v, e, fmt=mk, color=col, ms=7, mfc="none" if o == "pythia8_detroit_ic" else col)
    ax.axhline(1, color="k", lw=0.6); ax.axhspan(0.88, 1.12, color="k", alpha=0.07)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels([l for _, l in keys]); ax.set_xlim(-0.5, len(keys) - 0.5); ax.set_ylabel("model / data, complete range (weighted mean)")
    ax.set_ylim(0, 3.5)
    hs = [Line2D([], [], color=COL[f], marker="o" if st == "-" else "s", mfc=COL[f] if st == "-" else "none", ls="", label=f"{n} [{s}]") for s, n, f, st in SETS]
    hs += [Line2D([], [], color=c, marker=mk, ls="", label=lab) for lab, mk, c in OLD.values()]
    ax.legend(handles=hs, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    ax.set_title("p+p 200 GeV: which hadronization describes the data (grey band: +-12 %)")
    fig.tight_layout(); fig.savefig(f"{a.out}/pp_D_summary.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    summary["_complete"] = {k: list(v) for k, v in COMPLETE.items()}
    summary["_edge_shares_max_over_sets"] = MISS
    summary["_windows"] = WIN
    json.dump(summary, open(f"{a.out}/pp_summary.json", "w"), indent=1)

    # HTML
    names = {s: n for s, n, *_ in SETS}
    names.update({o: v[0] for o, v in OLD.items()})
    cols = [k for k, _ in keys] + ["chjet_R0.3_all_over_pythia8", "chjet_R0.3_lead5_over_pythia8"]
    heads = [l.replace("\n", " ") for _, l in keys] + ["ch. jets R=0.3 / PYTHIA 8", "ch. jets R=0.3 lead>5 / PYTHIA 8"]
    rows = ""
    OS = json.load(open(a.old_summary)) if a.old_summary else {}

    def cells(sm):
        return "".join(f"<td>{sm[k][0]:.2f} &plusmn; {sm[k][1]:.2f}</td>" if k in sm else "<td>&ndash;</td>" for k in cols)
    for s in [x[0] for x in SETS] + list(OLD):
        rows += f"<tr><th>{names[s]} <span class=s>[{s}]</span></th>{cells(summary.get(s, {}))}</tr>\n"
        if s in OS and s not in OLD:
            rows += f"<tr class=o><th>&nbsp;&nbsp;7-40 GeV windows (before)</th>{cells(OS[s])}</tr>\n"
    img = lambda f: base64.b64encode(open(f"{a.out}/{f}", "rb").read()).decode()  # noqa: E731
    def rng(k):
        lo, hi = COMPLETE[k]
        return f"from {lo:g} GeV" if hi > 1e8 else f"{lo:g}-{hi:g} GeV"
    rng_txt = (f"charged hadrons {rng('h')}, pions {rng('pi')}, PHENIX pi0 {rng('pi0')}, full jets |eta| < 0.5 {rng('full_eta0')}, "
               f"0.5-0.9 {rng('full_eta1')}" + "".join(f", charged jets R = {R} {rng(f'ch_R{R}_nocut')} (lead > 5: "
                                                         f"{rng(f'ch_R{R}_lead5')})" for R in (0.2, 0.3, 0.4) if f"ch_R{R}_nocut" in COMPLETE))
    nwin = len(WIN)
    intro = (f"Same partons for all sets (PythiaIsrGun, pp200_isr_rhictune.xml, {nwin} pTHat windows {WLAB} GeV: "
             + ", ".join(f"{w[0]:g}-{w[1]:g}" for w in WIN) + "; iColored tuned = the same events with the real 3dMCGlauber "
             "beam remnants). Fixed per-window weights (sigma_w / N_w, windows matched by their edges), jackknife errors over "
             f"the files ({PV[SETS[0][0]]['files']} per set) as bands. Solid: 200 GeV / with remnants; dashed: eCM 0 / without "
             "remnants. Grey: old tuned reference (pp_ref, 70k events, windows 5-80) and PYTHIA 8 (detroit, iColored chain) from "
             f"the hard tune. Shaded x-ranges: incomplete, i.e. in some set the lowest window ({WIN[0][0]:g}-{WIN[0][1]:g} GeV) "
             f"gives {a.crit_lo:g} or more of the bin, or the highest ({WIN[-1][0]:g}-{WIN[-1][1]:g} GeV) {a.crit_hi:g} or more, "
             f"or the bin reaches beyond {WIN[-1][1]:g} GeV. Calibrated on the 7-40 sets against this extension: with these "
             "thresholds the windows actually missing gave at most 2.6 % (below) and 4.1 % (above) in any set and observable. "
             "Model results, not vetted.")
    notes = open(a.notes).read() if a.notes else ""
    old_txt = (" Rows '7-40 GeV windows (before)': the same sets with the seven windows 7-40 GeV only, averaged over that "
               "run's own complete range.") if a.old_summary else ""
    html = f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>p+p reference vs data</title><style>
:root{{--bg:#fff;--fg:#111;--mut:#666;--line:#ddd}}
@media (prefers-color-scheme:dark){{:root{{--bg:#fff;--fg:#111;--mut:#666;--line:#ddd}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;margin:0 auto;max-width:1400px;padding:16px}}
img{{width:100%;height:auto;border:1px solid var(--line);margin:8px 0 20px}} table{{border-collapse:collapse;font-size:14px;width:100%;overflow-x:auto;display:block}}
td,th{{border:1px solid var(--line);padding:4px 8px;text-align:right;white-space:nowrap}} th{{text-align:left}} .s{{color:var(--mut);font-weight:normal}}
p.n{{color:var(--mut);font-size:13px}} tr.o th,tr.o td{{color:var(--mut);font-size:12px}} div.notes{{border-left:3px solid var(--line);padding:2px 12px;margin:12px 0}}</style></head><body>
<h1>p+p 200 GeV reference: every hadronization against data</h1>
<p class=n>{intro}</p>
{notes}
<h2>Summary: model / data in the complete range</h2><table><tr><th>set</th>{"".join(f"<th>{h}</th>" for h in heads)}</tr>
{rows}</table>
<p class=n>Weighted means over the complete range ({rng_txt}). Charged
jets: model / PYTHIA 8 detroit from 10 GeV inside the complete range (no measured p+p spectrum; STAR's charged-jet R_AA uses
PYTHIA 6 as reference). Normalisations not in the errors: sigma_NSD 30 mb (+-12 %), PHENIX 9.7 %, STAR jets 5.6 %.{old_txt}</p>
<img alt="summary" src="data:image/png;base64,{img('pp_D_summary.png')}">
<h2>A. Hadrons</h2><img alt="hadrons" src="data:image/png;base64,{img('pp_A_hadrons.png')}">
<h2>B. Full jets (STAR, R = 0.5)</h2><p class=n>Hard-tune definition: all visible final particles (pi0 decayed, its photons
included; n, K0L, Lambda, K0S as final particles), pT > 0.2 GeV, |eta| < 1.5; at least one charged constituent; UE subtracted with two
off-axis cones. Old references: no full-jet spectrum in pp_ref_check.json.</p><img alt="full jets" src="data:image/png;base64,{img('pp_B_fulljets.png')}">
<h2>C. Charged jets (model-to-model)</h2><img alt="charged jets" src="data:image/png;base64,{img('pp_C_chjets_all.png')}">
<img alt="charged jets lead5" src="data:image/png;base64,{img('pp_C_chjets_lead5.png')}">
</body></html>"""
    open(f"{a.out}/pp_reference.html", "w").write(html)
    print(f"pp_figure.py: wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
