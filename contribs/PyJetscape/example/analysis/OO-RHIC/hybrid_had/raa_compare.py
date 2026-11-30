"""
analysis/OO-RHIC/hybrid_had/raa_compare.py -- the hard-hadron and charged-jet R_AA of run 1' parts (b) + (c) against Au+Au
data, for hybrid_had_raa.ipynb.  It reads auau_calibration/auau_raa.py's results (results/auau_raa_<tag>_min10.json, made by
~/prod/AuAu-RHIC_runs/hybrid/raa_bc.sh on the GB10):

  - iCol-R: iColored with the real remnants, closure reconnect, offline n_frag 10; holes + partner copies
    subtracted as negative hadrons (negative_hadrons.py --pairing random, the temporary default);
  - CL+CPS: Colorless with the close-pair shift, offline n_frag 10, its own negative hadrons;
  - Hybrid original-like as is (no remnants, LBT without colour tags, eCMforHadronization 0; n_frag 5 in part c,
    2 in part b), its own negative hadrons including their hard tail (positive - negative), and positive only;
  - all against pp_ref (iColored, tuned to p+p data), Hybrid also against its own vacuum p+p (R4d:
    eCMforHadronization 200, <thermal_partons>0);
  - Hybrid with its negative hadrons above 4 GeV dropped (auau_raa.py --neg-ptmax 4, made by
    ~/prod/AuAu-RHIC_runs/hybrid/raa_negpt.sh): the hard negative tail removed, the soft negatives kept;
  - Hybrid with both fixes, X-SCAPE hybrid_hadronization's defaults (hybrid/run1p_{b,c}_fix2, run1p_bc_fix2.sh): the
    local negative pass (no hard tail by construction) and the thermal-parton sampler corrected on the 3+1D surface
    (lab flow velocity, rest-frame volume, surface element times tau); its own negative hadrons subtracted.
  - the same with heavy junctions as strings (hybrid/run1p_{b,c}_fix3, run1p_bc_fix3.sh, <junction_baryon_mmax>2):
    junctions cut out of a junction network go to Pythia as a Y-shaped string above 2 GeV instead of one baryon.
Every result file also carries R_AA without the stitching rule (raa_norule, all windows): rule_table().

Data: PHENIX pi0 0-10 % (PRC 87 034911, 1208.2254), STAR pi+- 0-12 % (PRL 108 072302, 1110.0579), STAR (h+ + h-)/2
0-5 % and 10-20 % (PRL 91 172302, nucl-ex/0305015), STAR charged jets 0-10 %, R = 0.2, 0.3, 0.4 (R_AA^Pythia,
PRC 102 054913, 2006.00582 Fig. 17), from ../refs.  The model is in each measurement's bins (jets: STAR's definition,
auau_raa.py's chjet_R*_star).
Model results, not vetted.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OO = HERE.parent
RES = OO / "results"
REFS = OO / "refs"
MIN_ENTRIES = 10

#: key: (auau_raa.py output tag, label, colour, marker, line style)
MODELS = {
    "icol": ("run1p_bc_icolR_neghad", "iCol-R, random-pairing negatives", "C0", "D", "-"),
    "clcps": ("run1p_bc_clcps", "CL+CPS", "C3", "o", ":"),
    "hyb": ("run1p_bc_hyb_orig", "Hybrid original-like as is (positive − negative)", "C2", "^", "-"),
    "hyb_pos": ("run1p_bc_hyb_orig_posonly", "Hybrid original-like, positive hadrons only", "C2", "v", "--"),
    "hyb_vac": ("run1p_bc_hyb_orig_ppvac", "Hybrid as is over Hybrid's vacuum p+p (R4d)", "C8", "^", "-."),
    "hyb_vac_pos": ("run1p_bc_hyb_orig_ppvac_posonly", "Hybrid positive only over Hybrid's vacuum p+p (R4d)",
                    "C8", "v", ":"),
    "hyb_cut4": ("run1p_bc_hyb_orig_negpt4", "Hybrid as is, negative hadrons above 4 GeV dropped", "C1", "s", "-."),
    "hyb_fix2": ("run1p_bc_hyb_fix2", "Hybrid, both fixes (positive − negative)", "C6", "P", "-"),
    "hyb_fix3": ("run1p_bc_hyb_fix3", "Hybrid, both fixes, heavy junctions as strings (positive − negative)", "C9", "d", "-"),
}
#: observable: (auau_raa.py key, panel title)
OBS = {"pion": ("pion", "π: model (π⁺+π⁻)/2, |η| < 0.35"),
       "pion_star": ("pion_star", "π±: model |y| < 0.5 (STAR's acceptance)"),
       "had_star": ("had_star", "(h⁺+h⁻)/2, |η| < 0.5")}


def load(models=MODELS):
    """{model key: auau_raa.py result} for the models whose result file exists."""
    out = {}
    for k, (tag, *_) in models.items():
        f = RES / f"auau_raa_{tag}_min{MIN_ENTRIES}.json"
        if f.exists():
            out[k] = json.loads(f.read_text())
    return out


def data():
    phx = json.loads((REFS / "phenix_auau200_pi0/phenix_pi0_raa_0_10.json").read_text())
    star = json.loads((REFS / "star_auau200_hadrons/star_hadron_raa.json").read_text())
    return phx, star


def model(res, key):
    r = res["raa"][key]
    e = np.asarray(r["edges"], float)
    return 0.5 * (e[1:] + e[:-1]), 0.5 * np.diff(e), np.asarray(r["raa"], float), np.asarray(r["err"], float)


def summary(res):
    """Events, files and the hole subtraction per model."""
    import pandas as pd
    rows = []
    for k, r in res.items():
        rows.append({"model": MODELS[k][1], "Au+Au events": r["auau_events"], "Au+Au files": r["auau_files"],
                     "p+p events (|y| < 1)": r["pp_events_in_cut"], "p+p": Path(r["pp_glob"]).parent.name,
                     "hole subtraction": r["hole_subtraction"], "negatives": r.get("negatives", "use")})
    return pd.DataFrame(rows).set_index("model")


def _global_box(ax, x0, width, frac, label):
    ax.add_patch(plt.Rectangle((x0, 1 - frac), width, 2 * frac, color="0.3", alpha=0.25, lw=0, label=label))


def figure(res, models, title, pt_max=(16.5, 12.5)):
    """Two panels: pions (PHENIX pi0 0-10 %, STAR pi+- 0-12 %) and (h+ + h-)/2 (STAR 0-5 %, 10-20 %), with the models."""
    phx, star = data()
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for q in phx["points"]:
        ax[0].add_patch(plt.Rectangle((q["lo"], q["value"] - q["syst_B"]), q["hi"] - q["lo"], 2 * q["syst_B"],
                                      color="0.6", alpha=0.35, lw=0))
    ax[0].errorbar([q["pt"] for q in phx["points"]], [q["value"] for q in phx["points"]],
                   [q["stat"] for q in phx["points"]], fmt="o", ms=4, color="k",
                   label="PHENIX π⁰ 0–10 % (bars stat., boxes syst. type B)")
    sp = [q for q in star["pion"]["points"] if q["hi"] > 4.9]
    ax[0].errorbar([0.5 * (q["lo"] + q["hi"]) for q in sp], [q["value"] for q in sp],
                   np.hypot([q["stat"] for q in sp], [q["syst"] for q in sp]), fmt="*", ms=9, color="navy",
                   label="STAR π± 0–12 % (stat. ⊕ syst.)")
    _global_box(ax[0], pt_max[0] - 0.45, 0.4, (0.097 ** 2 + 0.015 ** 2) ** 0.5, "PHENIX global 9.8 %")
    for c_, mfc in (("0-5%", "navy"), ("10-20%", "white")):
        pts = [q for q in star["hadron"]["centrality"][c_] if q["hi"] > 4.9]
        ax[1].errorbar([0.5 * (q["lo"] + q["hi"]) for q in pts], [q["value"] for q in pts],
                       [q["stat_syst"] for q in pts], fmt="D", ms=5, color="navy", mfc=mfc,
                       label=f"STAR (h⁺+h⁻)/2 {c_} (stat. ⊕ syst.)")
    _global_box(ax[1], pt_max[1] - 0.35, 0.3, 0.16, "STAR N_bin 0–5 % ±16 %")
    for k in models:
        if k not in res:
            continue
        _, lab, c, mk, ls = MODELS[k]
        for j, key in ((0, "pion"), (1, "had_star")):
            x, xe, r, e = model(res[k], key)
            ok = np.isfinite(r) & (x < pt_max[j])
            ax[j].errorbar(x[ok], r[ok], e[ok], xe[ok], fmt=mk + ls, ms=4, color=c, lw=1.2, capsize=0, label=lab)
    for a_, (t, xm) in zip(ax, (("π (model: (π⁺+π⁻)/2, |η| < 0.35, PHENIX's bins)", pt_max[0]),
                                 ("(h⁺+h⁻)/2, |η| < 0.5, STAR's bins", pt_max[1]))):
        a_.set_title(t, fontsize=10)
        a_.set_xlim(4.8, xm)
        a_.set_ylim(0, 1.3)
        a_.axhline(1, color="k", lw=0.8)
        a_.set_xlabel(r"$p_T$ [GeV]")
        a_.set_ylabel(r"$R_{AA}$, Au+Au 200 GeV central")
        a_.legend(fontsize=7, loc="upper left")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


#: the jet subtraction behind each model's charged jets (auau_raa.py: hadron level if the files have negative hadrons
#: and they are used, else parton holes + partner copies x 2/3); the positive-only Hybrid falls back to the latter
JET_LABEL = {"hyb_pos": "Hybrid positive hadrons − parton holes × 2/3",
             "hyb_vac_pos": "Hybrid positive hadrons − parton holes × 2/3, over R4d"}


def star_jets():
    """STAR charged-jet R_AA^Pythia, 0-10 % (PRC 102 054913, 2006.00582, Fig. 17): {"R0.2": [points], ...}."""
    return json.loads((REFS / "star_auau200_chjet/star_chjet_raa.json").read_text())["centrality"]["0-10"]


def jet_figure(res, models, title, radii=(0.2, 0.3, 0.4)):
    """One panel per R: charged jets with STAR's definition (|eta_jet| < 1 - R, leading track > 5 GeV in Au+Au only;
    auau_raa.py key chjet_R*_star) against STAR 0-10 %. Filled stars: unbiased bins, open: biased by the leading-track
    cut. Boxes: STAR's correlated syst., bars: shape syst. (stat. not given separately in the figure the values come
    from)."""
    star = star_jets()
    fig, ax = plt.subplots(1, len(radii), figsize=(5.6 * len(radii), 5), sharey=True)
    for a_, R in zip(np.atleast_1d(ax), radii):
        for q in star[f"R{R}"]:
            a_.add_patch(plt.Rectangle((q["lo"], q["value"] - q["sys_corr_lo"]), q["hi"] - q["lo"],
                                       q["sys_corr_lo"] + q["sys_corr_hi"], color="0.6", alpha=0.35, lw=0))
            a_.errorbar(0.5 * (q["lo"] + q["hi"]), q["value"], [[q["sys_shape_lo"]], [q["sys_shape_hi"]]], fmt="*",
                        ms=10, color="navy", mfc="navy" if q["kind"] == "unbiased" else "white", capsize=0)
        a_.plot([], [], "*", ms=10, color="navy", label="STAR 0–10 %, unbiased (bars shape syst.)")
        a_.plot([], [], "*", ms=10, color="navy", mfc="white", label="STAR 0–10 %, biased by the leading-track cut")
        a_.add_patch(plt.Rectangle((0, 0), 0, 0, color="0.6", alpha=0.35, lw=0, label="STAR correlated syst."))
        for k in models:
            if k not in res:
                continue
            _, lab, c, mk, ls = MODELS[k]
            x, xe, r, e = model(res[k], f"chjet_R{R}_star")
            ok = np.isfinite(r)
            a_.errorbar(x[ok], r[ok], e[ok], xe[ok], fmt=mk + ls, ms=4, color=c, lw=1.2, capsize=0,
                        label=JET_LABEL.get(k, lab))
        a_.set_title(f"charged jets, anti-kT R = {R}, |η_jet| < {1 - R:.1f}, leading track > 5 GeV (Au+Au)",
                     fontsize=9)
        a_.set_xlim(7, 31)
        a_.set_ylim(0, 1.0)
        a_.axhline(1, color="k", lw=0.8)
        a_.set_xlabel(r"$p_{T,\mathrm{jet}}^{\mathrm{ch}}$ [GeV]")
    np.atleast_1d(ax)[0].set_ylabel(r"$R_{AA}$, Au+Au 200 GeV 0–10 %")
    np.atleast_1d(ax)[0].legend(fontsize=7, loc="upper left")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def jet_table(res, models, R=0.2):
    """Model charged-jet R_AA (STAR's definition) and STAR 0-10 % per bin: model ± stat / data (+shape ⊕ corr,
    -shape ⊕ corr), model / data, n_eff; 'b' marks a bin STAR calls biased."""
    import pandas as pd
    pts = star_jets()[f"R{R}"]
    rows = []
    for k in models:
        if k not in res:
            continue
        r = res[k]["raa"][f"chjet_R{R}_star"]
        e = r["edges"]
        for i in range(len(e) - 1):
            q = next((q for q in pts if abs(q["lo"] - e[i]) < 1e-6 and abs(q["hi"] - e[i + 1]) < 1e-6), None)
            if q is None or not np.isfinite(r["raa"][i]):
                continue
            hi = float(np.hypot(q["sys_shape_hi"], q["sys_corr_hi"]))
            lo = float(np.hypot(q["sys_shape_lo"], q["sys_corr_lo"]))
            rows.append({"model": JET_LABEL.get(k, MODELS[k][1]),
                         "pT": f"{e[i]:g}-{e[i + 1]:g}" + (" b" if q["kind"] == "biased" else ""),
                         "value": f"{r['raa'][i]:.3f} ± {r['err'][i]:.3f} / {q['value']:.3f} +{hi:.3f}-{lo:.3f}"
                                  f"  ({r['raa'][i] / q['value']:.2f}; n_eff {r['neff_auau'][i]:.0f})"})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.pivot_table(index="model", columns="pT", values="value", aggfunc="first", sort=False)


def rule_table(res, models, key="had_star"):
    """R_AA per bin with the stitching rule (min-entries 10 on p+p) / with all windows (raa_norule), and the share
    of the Au+Au yield in the windows the rule leaves out. Hybrid's hard negative tail comes with every event, so
    it weighs most in the low pTHat windows (large cross sections), which the rule drops at 5-10 GeV."""
    import pandas as pd
    rows = []
    for k in models:
        if k not in res:
            continue
        r = res[k]["raa"][key]
        e = r["edges"]
        for i in range(len(e) - 1):
            if not np.isfinite(r["raa"][i]):
                continue
            rows.append({"model": JET_LABEL.get(k, MODELS[k][1]) if key.startswith("chjet") else MODELS[k][1],
                         "pT": f"{e[i]:g}-{e[i + 1]:g}",
                         "value": f"{r['raa'][i]:.2f} / {r['raa_norule'][i]:.2f}  (dropped {r['dropped_share_auau'][i]:+.2f})"})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.pivot_table(index="model", columns="pT", values="value", aggfunc="first", sort=False)


def _rule_curve(ax, res, k, key, all_windows, label, color, marker, ls, mfc=None, dx=0.0):
    r = res[k]["raa"][key]
    e = np.asarray(r["edges"], float)
    x, xe = 0.5 * (e[1:] + e[:-1]), 0.5 * np.diff(e)
    if all_windows:                       # raa_norule: auau_raa.py stores no error for it
        y = np.asarray(r["raa_norule"], float)
        ok = np.isfinite(y)
        ax.plot(x[ok] + dx, y[ok], marker=marker, ls=ls, color=color, mfc=mfc or "white", ms=5, lw=1.2, label=label)
    else:
        y, err = np.asarray(r["raa"], float), np.asarray(r["err"], float)
        ok = np.isfinite(y)
        ax.errorbar(x[ok] + dx, y[ok], err[ok], xe[ok], fmt=marker + ls, color=color, mfc=mfc or color, ms=5, lw=1.2,
                    capsize=0, label=label)
    return x, y


def rule_figure(res, title, models=("hyb", "hyb_cut4", "hyb_fix2", "hyb_fix3", "icol", "clcps")):
    """Hard hadrons in STAR's h+- (0-5 %) and pi+- (0-12 %) bins: each model with the stitching rule (filled markers,
    solid, stat. errors) and with all windows (open markers, dotted; no errors stored), against the data."""
    _, star = data()
    fig, ax = plt.subplots(1, 2, figsize=(13, 6.4))
    h_pts = [q for q in star["hadron"]["centrality"]["0-5%"] if q["hi"] > 4.9]
    ax[0].errorbar([0.5 * (q["lo"] + q["hi"]) for q in h_pts], [q["value"] for q in h_pts],
                   [q["stat_syst"] for q in h_pts], fmt="D", ms=6, color="k", label="STAR (h⁺+h⁻)/2 0–5 % (stat. ⊕ syst.)")
    p_pts = [q for q in star["pion"]["points"] if q["hi"] > 4.9]
    ax[1].errorbar([0.5 * (q["lo"] + q["hi"]) for q in p_pts], [q["value"] for q in p_pts],
                   np.hypot([q["stat"] for q in p_pts], [q["syst"] for q in p_pts]), fmt="*", ms=9, color="k",
                   label="STAR π± 0–12 % (stat. ⊕ syst.)")
    for j, key in enumerate(("had_star", "pion_star")):
        for i, k in enumerate(models):
            if k not in res:
                continue
            _, lab, c, mk, _ = MODELS[k]
            dx = 0.06 * (i - 1.5)
            _rule_curve(ax[j], res, k, key, False, f"{lab}, with the rule", c, mk, "-", dx=dx)
            _rule_curve(ax[j], res, k, key, True, f"{lab}, all windows (no error stored)", c, mk, ":", dx=dx)
        ax[j].axhline(0, color="0.5", lw=0.8)
        ax[j].set_xlim(4.8, 12.5 if key == "had_star" else 15.5)
        ax[j].set_ylim(-0.5, 1.3)
        ax[j].set_xlabel(r"$p_T$ [GeV]")
        ax[j].set_ylabel(r"$R_{AA}$, Au+Au 200 GeV central")
    ax[0].set_title("(h⁺+h⁻)/2, |η| < 0.5, STAR's bins", fontsize=10)
    ax[1].set_title("π±, |y| < 0.5, STAR's bins", fontsize=10)
    h0, l0 = ax[0].get_legend_handles_labels()       # the models (both panels alike) and the two data sets
    h1, l1 = ax[1].get_legend_handles_labels()
    k0, k1 = l0.index(next(x for x in l0 if x.startswith("STAR"))), l1.index(next(x for x in l1 if x.startswith("STAR")))
    hs = [h for i, h in enumerate(h0) if i != k0] + [h0[k0], h1[k1]]
    ls_ = [x for i, x in enumerate(l0) if i != k0] + [l0[k0], l1[k1]]
    fig.legend(hs, ls_, loc="lower center", ncol=2, fontsize=7.5, frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    return fig


def tail_jet_figure(res, title, radii=(0.2, 0.3, 0.4)):
    """Hybrid's charged jets (STAR's definition) with its own negative hadrons (net), with only those up to 4 GeV
    (tail removed) and with the parton holes x 2/3 instead (positive only); with the rule (solid) and all windows
    (dotted), against STAR 0-10 %. Lower row: tail removed / net, with the rule and with all windows."""
    star = star_jets()
    fig, ax = plt.subplots(2, len(radii), figsize=(5.6 * len(radii), 6.6), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1.3]})
    for j, R in enumerate(radii):
        a_, b_ = ax[0, j], ax[1, j]
        key = f"chjet_R{R}_star"
        for q in star[f"R{R}"]:
            a_.plot(0.5 * (q["lo"] + q["hi"]), q["value"], "*", ms=10, color="k",
                    mfc="k" if q["kind"] == "unbiased" else "white")
        a_.plot([], [], "*", ms=10, color="k", label="STAR 0–10 %, unbiased")
        a_.plot([], [], "*", ms=10, color="k", mfc="white", label="STAR 0–10 %, biased by the leading-track cut")
        curves = {}
        for i, k in enumerate(("hyb", "hyb_cut4", "hyb_pos", "hyb_fix2", "hyb_fix3")):
            if k not in res:
                continue
            _, lab, c, mk, _ = MODELS[k]
            lab = JET_LABEL.get(k, lab)
            dx = 0.25 * (i - 1)
            curves[(k, False)] = _rule_curve(a_, res, k, key, False, f"{lab}, with the rule", c, mk, "-", dx=dx)
            curves[(k, True)] = _rule_curve(a_, res, k, key, True, f"{lab}, all windows (no error stored)", c, mk, ":",
                                            dx=dx)
        for aw, ls, mfc, lab in ((False, "-", None, "with the rule"), (True, ":", "white", "all windows")):
            if ("hyb", aw) in curves and ("hyb_cut4", aw) in curves:
                x, yn = curves[("hyb", aw)]; _, yc = curves[("hyb_cut4", aw)]
                b_.plot(x, yc / yn, marker="s", ls=ls, color=MODELS["hyb_cut4"][2], mfc=mfc or MODELS["hyb_cut4"][2],
                        ms=4, label=f"tail removed / net, {lab}")
        a_.set_title(f"charged jets R = {R}, |η_jet| < {1 - R:.1f}, leading track > 5 GeV (Au+Au)", fontsize=9)
        a_.set_ylim(0, 0.8)
        b_.axhline(1, color="k", lw=0.8)
        b_.set_ylim(0.9, 1.1)
        b_.set_xlim(7, 31)
        b_.set_xlabel(r"$p_{T,\mathrm{jet}}^{\mathrm{ch}}$ [GeV]")
    ax[0, 0].set_ylabel(r"$R_{AA}$, Au+Au 200 GeV 0–10 %")
    ax[1, 0].set_ylabel("tail removed / net")
    ax[0, 0].legend(fontsize=6.5, loc="upper left")
    ax[1, 0].legend(fontsize=6.5, loc="lower left")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def table(res, models, which="had_star"):
    """Model R_AA and the data per bin: PHENIX pi0 ('pion'), STAR pi+- ('pion_star') or STAR h+- 0-5 % ('had_star');
    model / data with the data's total error; n_eff of the Au+Au model events in the bin."""
    import pandas as pd
    phx, star = data()
    pts = {"pion": phx["points"], "pion_star": star["pion"]["points"],
           "had_star": star["hadron"]["centrality"]["0-5%"]}[which]

    def derr(q):
        if "stat_syst" in q:
            return q["stat_syst"]
        return float(np.hypot(q["stat"], q.get("syst", q.get("syst_B", 0.0))))
    rows = []
    for k in models:
        if k not in res:
            continue
        r = res[k]["raa"][which]
        e = r["edges"]
        for i in range(len(e) - 1):
            q = next((q for q in pts if abs(q["lo"] - e[i]) < 1e-6 and abs(q["hi"] - e[i + 1]) < 1e-6), None)
            if q is None or not np.isfinite(r["raa"][i]):
                continue
            rows.append({"model": MODELS[k][1], "pT": f"{e[i]:g}-{e[i + 1]:g}",
                         "value": f"{r['raa'][i]:.3f} ± {r['err'][i]:.3f} / {q['value']:.3f} ± {derr(q):.3f}"
                                  f"  ({r['raa'][i] / q['value']:.2f}; n_eff {r['neff_auau'][i]:.0f})"})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.pivot_table(index="model", columns="pT", values="value", aggfunc="first", sort=False)
