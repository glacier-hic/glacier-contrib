"""
analysis/OO-RHIC/hybrid_had/had_plots.py -- figures and tables of the paired hadronization comparison
(had_compare.py rows): spectra per pTHat window with a ratio panel to a reference model, species ratios,
coarse-bin tables.  Errors: bootstrap over the error groups (events sharing a reused medium), paired for
model ratios (the models see the same events).  Model results, not vetted.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

import had_compare as H

COLORS = {"icol": "#1f77b4", "icol_job": "#17becf", "icol_reco": "#1f77b4", "icol_rglobal": "#9467bd",
          "icol_thermal": "#8c564b", "icol_fake": "#7f7f7f", "cl_shift": "#2ca02c", "cl_noshift": "#98df8a",
          "hyb_orig": "#d62728", "hyb_remn": "#ff7f0e", "hyb_fix": "#e377c2", "hyb_fix2": "#9467bd",
          "hyb_fix3": "#bcbd22"}
MARKERS = {"icol": "o", "icol_job": "v", "icol_reco": "o", "icol_rglobal": "^", "icol_thermal": "s",
           "icol_fake": "D", "cl_shift": "s", "cl_noshift": "D", "hyb_orig": "^", "hyb_remn": "v", "hyb_fix": "P", "hyb_fix2": "X",
           "hyb_fix3": "d"}
EDGES = {"pt": H.PT_EDGES, "z": H.Z_EDGES, "jet": H.JET_EDGES, "jetz": H.JZ_EDGES}
COARSE_PT = np.array([1.0, 2.0, 3.0, 4.0, 6.0, 9.0])
WIN_LABEL = {0: "pTHat 5-7 GeV", 1: "pTHat 7-9 GeV"}


def label(data, m):
    return str(data[m]["label"])


def window(data, w, models):
    """The aligned events of window w for the models present: (aligned rows, groups, number of events)."""
    have = {m: data[m] for m in models if m in data}
    keys, ad = H.align(have, w)
    g = next(iter(ad.values()))["group"] if ad else np.zeros(0)
    return ad, g, len(keys)


def rows(r, obs, mode):
    """net: positive - negative; pos / neg: one of them; as_is: the rows as stored (jets: already final)."""
    if mode == "net":
        return r[f"{obs}_pos"] - r[f"{obs}_neg"]
    if mode == "as_is":
        return r[obs]
    return r[f"{obs}_{mode}"]


def spectra(ad, g, obs, models, ref, kind, title, ylabel, ax_top, ax_bot, mode="net", deta=2.0, data=None,
            logy=True, bottom="ratio"):
    """Top: (1/N_ev) dN/dx (/deta) of obs per model with stat errors (positive - negative can be negative:
    symmetric-log axis); bottom: model / ref where ref is positive by more than 3 sigma (elsewhere a ratio
    means nothing), or with bottom="diff" model - ref; both with paired errors."""
    e = EDGES[kind]
    c, wdt = 0.5 * (e[1:] + e[:-1]), np.diff(e)
    den = rows(ad[ref], obs, mode) if ref in ad else None
    ok = None
    if den is not None:
        dmu, derr = H.boot(g, den)
        ok = dmu > 3.0 * np.maximum(derr, 1e-300)
    top_abs = []
    for i, m in enumerate([m for m in models if m in ad]):
        y = rows(ad[m], obs, mode)
        mu, err = H.boot(g, y)
        top_abs.append(np.abs(mu / wdt / deta).max(initial=0.0))
        off = (i - len(models) / 2) * 0.012 * wdt
        lab = label(data, m) if data is not None else m
        ax_top.errorbar(c + off, mu / wdt / deta, err / wdt / deta, fmt=MARKERS.get(m, "o"), ms=3.5,
                        color=COLORS.get(m), label=lab, capsize=0, lw=1)
        if den is None or m == ref:
            continue
        if bottom == "diff":
            d, de = H.boot(g, y - den)
            ax_bot.errorbar(c + off, d / wdt / deta, de / wdt / deta, fmt=MARKERS.get(m, "o"), ms=3.5,
                            color=COLORS.get(m), lw=1)
        else:
            r, re = H.boot(g, y, den)
            r, re = np.where(ok, r, np.nan), np.where(ok, re, np.nan)
            ax_bot.errorbar(c + off, r, re, fmt=MARKERS.get(m, "o"), ms=3.5, color=COLORS.get(m), lw=1)
    if logy and mode == "net":                   # positive - negative may be negative
        top = max(top_abs, default=1.0) or 1.0
        ax_top.set_yscale("symlog", linthresh=10.0 ** np.floor(np.log10(top * 1e-4)))
        ax_top.axhline(0.0, color="grey", lw=0.6, label="zero")
    elif logy:
        ax_top.set_yscale("log")
    ax_top.set_ylabel(ylabel)
    ax_top.set_title(title, fontsize=10)
    if bottom == "diff":
        ax_bot.axhline(0.0, color="k", lw=0.8, ls=":", label="no difference")
        ax_bot.set_ylabel(f"model - {ref}")
    else:
        ax_bot.axhline(1.0, color="k", lw=0.8, ls=":", label="ratio 1")
        ax_bot.set_ylabel(f"model / {ref}")                    # linear, as every ratio panel
    return ax_top, ax_bot


def spectra_figure(data, models, ref, obs, kind, xlabel, ylabel, mode="net", deta=2.0, suptitle="",
                   ratio_ylim=(0.0, 2.0), logy=True, bottom="ratio"):
    """Both windows side by side, spectra on top, ratio to ref (or with bottom="diff" the difference) below."""
    fig, axs = plt.subplots(2, 2, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for w in (0, 1):
        ad, g, n = window(data, w, models + [ref])
        spectra(ad, g, obs, models, ref, kind, f"{WIN_LABEL[w]}, {n} events in common", ylabel,
                axs[0, w], axs[1, w], mode=mode, deta=deta, data=data, logy=logy, bottom=bottom)
        axs[1, w].set_xlabel(xlabel)
        if bottom != "diff":
            axs[1, w].set_ylim(*ratio_ylim)
    axs[0, 0].legend(fontsize=7.5, loc="best")
    axs[1, 0].legend(fontsize=7.5, loc="lower right")
    what = "model - reference" if bottom == "diff" else "model / reference (bins with reference > 3 sigma)"
    axs[1, 0].text(0.02, 0.95, f"{what}; reference: {label(data, ref)}" if ref in data else "",
                   transform=axs[1, 0].transAxes, fontsize=7.5, va="top")
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    return fig


def z_scaling_figure(data, models, ref, obs="z_ch", suptitle="", mode="net"):
    """Ratio to ref against z = pT / pTHat, both windows in one panel per model: a fragmentation-like
    difference lines up in z."""
    ms = [m for m in models if m in data and m != ref]
    if not ms or ref not in data:
        print("z_scaling_figure: no model results yet")
        return None
    fig, axs = plt.subplots(1, len(ms), figsize=(4.2 * len(ms), 3.6), sharey=True, squeeze=False)
    e = EDGES["z"]
    c = 0.5 * (e[1:] + e[:-1])
    for ax, m in zip(axs[0], ms):
        for w, fmt in ((0, "o"), (1, "s")):
            ad, g, n = window(data, w, [m, ref])
            den = rows(ad[ref], obs, mode)
            dmu, derr = H.boot(g, den)
            r, re = H.boot(g, rows(ad[m], obs, mode), den)
            ok = dmu > 3.0 * np.maximum(derr, 1e-300)
            r, re = np.where(ok, r, np.nan), np.where(ok, re, np.nan)
            ax.errorbar(c + 0.004 * (w - 0.5), r, re, fmt=fmt, ms=3.5, color=COLORS.get(m), mfc="none" if w else None,
                        label=f"{WIN_LABEL[w]} ({n} events)")
        ax.axhline(1.0, color="k", lw=0.8, ls=":")
        ax.set_title(label(data, m), fontsize=8.5)
        ax.set_xlabel("z = pT / pTHat")
        ax.legend(fontsize=7.5)
    what = {"net": "positive - negative", "pos": "positive", "neg": "negative"}[mode]
    axs[0, 0].set_ylabel(f"{obs} ({what}): model / {ref}\n(bins with {ref} > 3 sigma)")
    axs[0, 0].set_ylim(0.0, 2.5)
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    return fig


def species_ratio_figure(data, models, pairs, suptitle="", mode="net"):
    """Particle ratios (num / den, pos - neg) against pT per window, each model with its stat error."""
    fig, axs = plt.subplots(len(pairs), 2, figsize=(12, 3.3 * len(pairs)), sharex=True, squeeze=False)
    e = EDGES["pt"]
    c = 0.5 * (e[1:] + e[:-1])
    for i, (num, den, ylab, ylim) in enumerate(pairs):
        for w in (0, 1):
            ad, g, n = window(data, w, models)
            ax = axs[i, w]
            for k, m in enumerate([m for m in models if m in ad]):
                r, re = H.boot(g, rows(ad[m], num, mode), rows(ad[m], den, mode))
                ax.errorbar(c + (k - 2) * 0.03, r, re, fmt=MARKERS.get(m, "o"), ms=3.5, color=COLORS.get(m),
                            label=label(data, m))
            ax.set_ylabel(ylab)
            ax.set_ylim(*ylim)
            ax.set_title(f"{WIN_LABEL[w]}, {n} events in common", fontsize=10)
            if i == len(pairs) - 1:
                ax.set_xlabel("pT [GeV]")
    axs[0, 0].legend(fontsize=7.5)
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    return fig


def composition_figure(data, models, suptitle=""):
    """HybridHadronization: share of each class among its positive charged hadrons against pT."""
    names = {811: "recombination shower-shower (+811)", 812: "recombination shower-thermal (+812)",
             821: "strings without thermal parton (+821)", 822: "strings with a thermal parton (+822)"}
    ms = [m for m in models if m in data]
    if not ms:
        print("composition_figure: no Hybrid results yet")
        return None
    fig, axs = plt.subplots(len(ms), 2, figsize=(12, 3.3 * len(ms)), sharex=True, squeeze=False)
    e = EDGES["pt"]
    c = 0.5 * (e[1:] + e[:-1])
    for i, m in enumerate(ms):
        for w in (0, 1):
            ad, g, n = window(data, w, [m])
            tot = sum(ad[m][f"pt_ch_{k}"] for k in H.HYB_CLASSES)
            ax = axs[i, w]
            for k, ls in zip(H.HYB_CLASSES, ("-", "--", "-.", ":")):
                r, re = H.boot(g, ad[m][f"pt_ch_{k}"], tot)
                ax.errorbar(c, r, re, ls=ls, marker=".", label=names[k])
            ax.set_ylim(0, 1)
            ax.set_ylabel("share of h+-")
            ax.set_title(f"{label(data, m)}: {WIN_LABEL[w]}", fontsize=9)
            if i == len(ms) - 1:
                ax.set_xlabel("pT [GeV]")
    axs[0, 0].legend(fontsize=7.5)
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    return fig


PSUB_LABEL = "2/3 x parton-level negatives (holes; iColored + partner copies)"
HSUB_LABEL = "negative charged hadrons"
COARSE_JET = np.array([2.0, 4.0, 6.0, 8.0, 10.0])


def subtraction_figure(data, models, Rs=(0.2, 0.4), suptitle=""):
    """Charged jets subtracted in two ways, per model and window: the yield with 2/3 of the parton-level
    negatives in the cone subtracted (jet{R}_psub) over the yield with the negative charged hadrons in the
    cone subtracted (jet{R}_sub), in bins of the subtracted jet pT; paired errors."""
    fig, axs = plt.subplots(len(Rs), 2, figsize=(12, 3.5 * len(Rs)), sharex=True, squeeze=False)
    e = EDGES["jet"]
    c, wdt = 0.5 * (e[1:] + e[:-1]), np.diff(e)
    for i, R in enumerate(Rs):
        for w in (0, 1):
            ad, g, n = window(data, w, models)
            ax = axs[i, w]
            ms = [m for m in models if m in ad]
            for k, m in enumerate(ms):
                den = ad[m][f"jet{R}_sub"]
                dmu, derr = H.boot(g, den)
                r, re = H.boot(g, ad[m][f"jet{R}_psub"], den)
                ok = dmu > 3.0 * np.maximum(derr, 1e-300)
                ax.errorbar(c + (k - len(ms) / 2) * 0.03 * wdt, np.where(ok, r, np.nan), np.where(ok, re, np.nan),
                            fmt=MARKERS.get(m, "o"), ms=3.5, color=COLORS.get(m), lw=1, label=label(data, m))
            ax.axhline(1.0, color="k", lw=0.8, ls=":", label="ratio 1 (the two subtractions agree)")
            ax.set_ylim(0.0, 2.5)
            ax.set_title(f"R = {R}, {WIN_LABEL[w]}, {n} events in common", fontsize=10)
            ax.set_ylabel(f"jets, {PSUB_LABEL.split(' (')[0]}\n/ jets, {HSUB_LABEL} subtracted", fontsize=8)
    for w in (0, 1):
        axs[-1, w].set_xlabel("pT,jet after subtraction [GeV]")
    axs[0, 0].legend(fontsize=7.5, loc="upper left")
    axs[0, 1].text(0.02, 0.95, "bins where the hadron-subtracted yield is > 3 sigma", transform=axs[0, 1].transAxes,
                   fontsize=7.5, va="top")
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    return fig


def subtracted_pt_figure(data, models, Rs=(0.2, 0.4), suptitle=""):
    """Mean pT subtracted per jet against the raw jet pT, per model: the negative charged hadrons in the cone
    (filled markers, solid) and 2/3 of the parton-level negatives in the cone (open markers, dashed)."""
    from matplotlib.lines import Line2D
    fig, axs = plt.subplots(len(Rs), 2, figsize=(12, 3.5 * len(Rs)), sharex=True, squeeze=False)
    e = EDGES["jet"]
    c, wdt = 0.5 * (e[1:] + e[:-1]), np.diff(e)
    for i, R in enumerate(Rs):
        for w in (0, 1):
            ad, g, n = window(data, w, models)
            ax = axs[i, w]
            ms = [m for m in models if m in ad]
            for k, m in enumerate(ms):
                raw = ad[m][f"jet{R}_raw"]
                rmu, rerr = H.boot(g, raw)
                ok = rmu > 3.0 * np.maximum(rerr, 1e-300)
                off = (k - len(ms) / 2) * 0.03 * wdt
                for key, mfc, ls in (("dsub", None, "-"), ("dpsub", "none", "--")):
                    v, ve = H.boot(g, ad[m][f"jet{R}_{key}"], raw)
                    ax.errorbar(c + off, np.where(ok, v, np.nan), np.where(ok, ve, np.nan), fmt=MARKERS.get(m, "o"),
                                ms=3.5, color=COLORS.get(m), mfc=mfc, ls=ls, lw=1,
                                label=label(data, m) if key == "dsub" else None)
            ax.axhline(0.0, color="grey", lw=0.6)
            ax.set_title(f"R = {R}, {WIN_LABEL[w]}, {n} events in common", fontsize=10)
            ax.set_ylabel("mean pT subtracted per jet [GeV]")
    for w in (0, 1):
        axs[-1, w].set_xlabel("raw pT,jet (positive charged hadrons) [GeV]")
    axs[0, 0].legend(fontsize=7.5, loc="upper left")
    style = [Line2D([], [], color="k", marker="o", ls="-", label=f"filled, solid: {HSUB_LABEL} in the cone"),
             Line2D([], [], color="k", marker="o", mfc="none", ls="--", label=f"open, dashed: {PSUB_LABEL} in the cone")]
    axs[0, 1].legend(handles=style, fontsize=7.5, loc="upper left")
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    return fig


def subtraction_table(data, models, Rs=(0.2, 0.4), cedges=COARSE_JET):
    """Per window, R and model, in coarse bins of the raw jet pT: the mean pT subtracted per jet, negative
    charged hadrons / 2/3 x parton-level negatives (GeV, stat errors)."""
    import pandas as pd
    recs = []
    for w in (0, 1):
        ad, g, n = window(data, w, models)
        for R in Rs:
            for m in [m for m in models if m in ad]:
                raw = coarse(ad[m][f"jet{R}_raw"], EDGES["jet"], cedges)
                hs, hse = H.boot(g, coarse(ad[m][f"jet{R}_dsub"], EDGES["jet"], cedges), raw)
                ps, pse = H.boot(g, coarse(ad[m][f"jet{R}_dpsub"], EDGES["jet"], cedges), raw)
                for j in range(len(cedges) - 1):
                    recs.append({"window": WIN_LABEL[w], "R": R, "model": m,
                                 "raw pT,jet": f"{cedges[j]:g}-{cedges[j + 1]:g}",
                                 "hadrons / partons x 2/3": f"{hs[j]:.2f}+-{hse[j]:.2f} / {ps[j]:.2f}+-{pse[j]:.2f}"})
    df = pd.DataFrame(recs)
    return df.pivot_table(index=["window", "R", "model"], columns="raw pT,jet", values="hadrons / partons x 2/3",
                          aggfunc="first", sort=False)


def coarse(rows_, edges, cedges):
    out = np.zeros((rows_.shape[0], len(cedges) - 1))
    for j in range(len(cedges) - 1):
        k = (edges[:-1] >= cedges[j] - 1e-9) & (edges[1:] <= cedges[j + 1] + 1e-9)
        out[:, j] = rows_[:, k].sum(1)
    return out


def ratio_table(data, models, ref, obs="pt_ch", cedges=COARSE_PT, mode="net"):
    """Per window and coarse pT bin: model / ref (paired stat error), as a pandas DataFrame."""
    import pandas as pd
    recs = []
    for w in (0, 1):
        ad, g, n = window(data, w, models + [ref])
        den = coarse(rows(ad[ref], obs, mode), EDGES["pt"], cedges)
        dmu, derr = H.boot(g, den)
        for m in [m for m in models if m in ad]:
            r, re = H.boot(g, coarse(rows(ad[m], obs, mode), EDGES["pt"], cedges), den)
            for j in range(len(cedges) - 1):
                txt = (f"{r[j]:.3f} +- {re[j]:.3f}" if dmu[j] > 3.0 * derr[j]
                       else f"(ref {dmu[j]:.2g} +- {derr[j]:.1g})")
                recs.append({"window": WIN_LABEL[w], "model": m, "pT bin": f"{cedges[j]:g}-{cedges[j + 1]:g}",
                             "ratio": txt})
    df = pd.DataFrame(recs)
    return df.pivot_table(index=["window", "model"], columns="pT bin", values="ratio", aggfunc="first",
                          sort=False)


def bookkeeping_table(data, models):
    """Per window and model, mean per event at |eta| < 1: charged multiplicity (pT > 0.2 GeV) and energy,
    positive, negative and positive - negative, with stat errors."""
    import pandas as pd
    recs = []
    for w in (0, 1):
        ad, g, n = window(data, w, models)
        for m in [m for m in models if m in ad]:
            r = ad[m]
            rec = {"window": WIN_LABEL[w], "model": m, "events": n}
            for q, lab in (("nch", "N_ch"), ("emid", "E [GeV]")):
                for mode in ("pos", "neg", "net"):
                    mu, er = H.boot(g, rows(r, q, mode))
                    rec[f"{lab} {mode}"] = f"{mu[0]:.2f} +- {er[0]:.2f}"
            recs.append(rec)
    return pd.DataFrame(recs).set_index(["window", "model"])
