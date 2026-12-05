#!/usr/bin/env python3
"""
scan_hists.py -- the liquefier scan's figures as `hist` histograms: a pickle for Python and a
ROOT file that plot_scan_hists.C draws.  Model results, not vetted.

    python scan_hists.py [OUT/summary/scan_summary.npz] [-o OUT/summary/hists]
    root -l -b -q 'plot_scan_hists.C("OUT/summary/hists/liquefier_scan_hists.root")'

The values are those of scan_figures.py's figures, computed with its own functions (event
selection, pairing, bootstrap over whole jobs).  Errors are bootstrap errors: 400 resamples, so
they agree with the figures' to a few %.  They are not Poisson errors.  In both files a histogram
holds the per-event mean and its error: Weight storage, value = mean and variance = error².

liquefier_scan_hists.pkl  {name: hist.Hist}.  Settings, y groups, species and similar are
                          category axes, for example
                              H["dphi"][{"setting": "frame_fluid"}]      # (p_T bin, Δφ)
                          The full arrays, without the figures' masks.  Each histogram's
                          y label is in h.label (Unicode) and h.metadata["ylabel"] (TLatex).
liquefier_scan_hists.root one directory per figure, one subdirectory per panel:
                              figN/<panel>/top/<series>      TH1D or TH2D
                              figN/<panel>/bottom/<series>   the ratio or difference to the baseline
                              figN/<panel>/opts              TObjString: drawing options
                              figN/title, figN/opts          TObjString: caption, layout
                          A ROOT histogram has no category axes, so the series names carry
                          them.  The figures' masks apply (bins where a ratio is not resolved
                          are left empty: content and error 0).  Axis titles are TLatex.
                          `legend` (TObjString) maps series names to legend labels.
"""
from __future__ import annotations

import argparse
import os
import pickle
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scan_figures as F  # noqa: E402
from scan_figures import (QG, _binned_ratio, _centroid, _ratio_of_sums,  # noqa: E402
                          boot_sets, dphi_coarse, mean_err, observables, paired, paired_band,
                          rebin_cells)

# ── labels: written in TLatex (ROOT), converted to Unicode for the pickle ──────────────────
_UNI = [("#varepsilon", "ε"), ("#Delta", "Δ"), ("#Sigma", "Σ"), ("#Psi", "Ψ"), ("#phi", "φ"),
        ("#eta", "η"), ("#tau", "τ"), ("#pi^{#pm}", "π±"), ("#pi^{+}", "π⁺"), ("#pi", "π"),
        ("#LT", "⟨"), ("#GT", "⟩"), ("#minus", "−"), ("#pm", "±"), ("#bar{p}", "p̄"),
        ("^{-1}", "⁻¹"), ("^{-3}", "⁻³"), ("K^{#pm}", "K±"), ("K^{+}", "K⁺")]


def uni(s):
    for a, b in _UNI:
        s = s.replace(a, b)
    s = re.sub(r"_\{([^}]*)\}", r"_\1", s)
    return re.sub(r"\^\{([^}]*)\}", r"^\1", s)


SET_TEX = {"baseline": "baseline", "frame_lab": "frame lab", "frame_fluid": "frame fluid",
           "tau_delay_0p5": "#tau_{delay} 0.5", "tau_delay_2p0": "#tau_{delay} 2.0",
           "d_diff_0p04": "d_{diff} 0.04", "e_threshold_1p0": "e_{thr} 1.0",
           "e_threshold_3p0": "e_{thr} 3.0"}
YG = {"y0": "0", "y1p5": "1.5"}
SPEC_TEX = {"pi": "#pi^{#pm}", "K": "K^{#pm}", "p": "p + #bar{p}"}
CF_TEX = {"pi": "#pi^{+}", "K": "K^{+}", "p": "p"}
PER_EV = "(1/N_{ev}) "

X_DPHI = "#Delta#phi to the parton [rad]"
X_DETA = "#Delta#eta = #eta #minus y_{gun}"
X_PT = "p_{T} [GeV]"
X_TAU = "#tau [fm/c]"
Y_RATIO = "setting / baseline"
Y_DIFF = "setting #minus baseline"


# ── hist helpers ─────────────────────────────────────────────────────────────────────────
def _hist():
    import hist
    return hist


def cat(name, cats, label=None):
    return _hist().axis.StrCategory([str(c) for c in cats], name=name, label=label or name,
                                    flow=False)


def var(name, edges, label):
    return _hist().axis.Variable(np.asarray(edges, float), name=name, label=uni(label),
                                 metadata=label)


def edges_from_centres(c):
    c = np.asarray(c, float)
    m = 0.5 * (c[1:] + c[:-1])
    return np.concatenate([[c[0] - (m[0] - c[0])], m, [c[-1] + (c[-1] - m[-1])]])


def make(name, axes, ylabel, value, err, title=""):
    """A Weight hist with the given axes, values and errors (arrays shaped like the axes)."""
    hist = _hist()
    h = hist.Hist(*axes, storage=hist.storage.Weight(), name=name, label=uni(ylabel),
                  metadata={"ylabel": ylabel, "title": title})
    v = h.view()
    v.value = np.asarray(value, float)
    v.variance = np.asarray(err, float) ** 2
    return h


# ── the ROOT layout ──────────────────────────────────────────────────────────────────────
class Layout:
    """Collects figN/<panel>/{top,bottom}/<series> objects and writes them with uproot."""

    def __init__(self):
        self.items = {}
        self.legend = dict(SET_TEX)

    def fig(self, fig, title, opts=""):
        self.items[f"{fig}/title"] = title
        self.items[f"{fig}/opts"] = opts

    def panel(self, fig, panel, opts=""):
        self.items[f"{fig}/{panel}/opts"] = opts

    def put(self, fig, panel, where, series, edges, m, e, xlabel, ylabel, title="",
            mask=None, labels=None, edges_y=None, ylabel2=None):
        """One series: a TH1D over edges (or bin labels) or a TH2D (edges, edges_y)."""
        m = np.array(m, float)
        e = np.array(e, float)
        bad = ~np.isfinite(m) | ~np.isfinite(e)
        if mask is not None:
            bad |= ~np.asarray(mask, bool)
        m[bad] = 0.0
        e[bad] = 0.0
        hist = _hist()
        if labels is not None:
            axes = [hist.axis.StrCategory(list(labels), name="x", label=uni(xlabel), flow=False)]
        elif edges_y is not None:
            axes = [hist.axis.Variable(edges, name="x", label=uni(xlabel)),
                    hist.axis.Variable(edges_y, name="y", label=uni(ylabel))]
        else:
            axes = [hist.axis.Variable(edges, name="x", label=uni(xlabel))]
        h = hist.Hist(*axes, storage=hist.storage.Weight(), name=series)
        h.view().value = m
        h.view().variance = e ** 2
        self.items[f"{fig}/{panel}/{where}/{series}"] = (h, title, xlabel,
                                                          ylabel2 if edges_y is not None else ylabel,
                                                          ylabel if edges_y is not None else None)

    def write(self, path):
        import uproot
        with uproot.recreate(path) as f:
            f["legend"] = "|".join(f"{k}={v}" for k, v in self.legend.items())
            for key, obj in self.items.items():
                if isinstance(obj, str):
                    f[key] = obj
                    continue
                h, title, xlabel, zlabel, ylabel2d = obj
                w = uproot.to_writable(h)
                _set_title(w, title)
                _set_title(w.member("fXaxis"), xlabel)
                if ylabel2d is not None:                         # TH2: y axis, z = the value
                    _set_title(w.member("fYaxis"), ylabel2d)
                    _set_title(w.member("fZaxis"), zlabel)
                else:
                    _set_title(w.member("fYaxis"), zlabel)
                f[key] = w


def _set_title(obj, text):
    """Set fTitle of a written ROOT object (in its TNamed base)."""
    if "fTitle" in getattr(obj, "_members", {}):
        obj._members["fTitle"] = text
        return True
    return any(_set_title(b, text) for b in getattr(obj, "_bases", []))


# ── the figures' quantities ──────────────────────────────────────────────────────────────
def h_energy(S, rng, H, L):
    """fig1: where the gun's energy goes, fractions of E_gun per setting, parton and p_T."""
    sets = S.settings()
    pts = sorted(set(S.d["gun_pt"]))
    d = S.d
    k_end = np.array([np.flatnonzero(np.isfinite(r))[-1] for r in d["dE"]])
    qs = (("surv", "surviving partons", d["bal_E_surv"]), ("drop", "droplets, net", d["bal_E_drop"]),
          ("fluid_tau8", "fluid #DeltaE, #tau = 8", d["dE"][:, S.it8]),
          ("fluid_end", "fluid #DeltaE, last frame", d["dE"][np.arange(S.n), k_end]),
          ("hadrons", "wake hadrons' energy", d["w_tot"][:, 0, S.tot["E_all"]]))
    val = np.zeros((2, len(pts), len(sets), len(qs)))
    err = np.zeros_like(val)
    for a, sp in enumerate(("q", "g")):
        for b, pt in enumerate(pts):
            for c, s in enumerate(sets):
                idx = S.sel(s, species=sp, pt=pt)
                ini = d["bal_E_ini"][idx].mean()
                for k, (_, _, v) in enumerate(qs):
                    m, e = mean_err(S, v, idx, rng)
                    val[a, b, c, k], err[a, b, c, k] = m / ini, e / ini
    H["energy"] = make("energy", [cat("parton", ("q", "g")), cat("gun_pt", [f"{p:g}" for p in pts]),
                                  cat("setting", sets), cat("quantity", [q[0] for q in qs])],
                       "fraction of E_{gun}", val, err, "where the gun's energy goes, y = 0")
    L.fig("fig1", "Fig. 1  Where the parton's energy goes (y = 0, 80 events per point)",
          "ncol=4;w=1600;h=520")
    labels = [SET_TEX[s] for s in sets]
    for a, sp in enumerate(("q", "g")):
        for b, pt in enumerate(pts):
            p = f"p{2 * a + b}_{QG[sp][0]}_{pt:g}GeV"
            L.panel("fig1", p, "labels;hline=1;ymin=0;ymax=1.6" + (";legend;legx=0.3" if a + b == 0 else ""))
            su = val[a, b, :, 0]
            for k, (name, m, e) in enumerate((
                    ("surviving", su, 0 * su),
                    ("surv_plus_droplets", su + val[a, b, :, 1], 0 * su),
                    ("surv_plus_hadrons", su + val[a, b, :, 4], err[a, b, :, 4]),
                    ("surv_plus_fluid_end", su + val[a, b, :, 3], err[a, b, :, 3]))):
                L.put("fig1", p, "top", name, None, m, e, "", "fraction of E_{gun}",
                      f"{QG[sp][0]}, p_{{T}} {pt:g} GeV", labels=labels)
    L.legend.update(surviving="surviving partons", surv_plus_droplets="+ droplets (net) = E_{gun}",
                    surv_plus_hadrons="+ wake hadrons' energy", surv_plus_fluid_end="+ fluid, last frame")


def h_dE_tau(S, rng, H, L):
    """fig2: the fluid's energy gain and the droplets deposited against tau, / E_gun."""
    sets = S.settings()
    tau = S.d["tau"]
    te = edges_from_centres(tau)
    out = {}
    for key, arr in (("fluid", S.d["dE"]), ("droplets", S.d["drop_cum"])):
        val = np.zeros((2, len(sets), len(tau)))
        err = np.zeros_like(val)
        for a, sp in enumerate(("q", "g")):
            for c, s in enumerate(sets):
                idx = S.sel(s, species=sp)
                ini = S.d["bal_E_ini"][idx].mean()
                m, e = mean_err(S, arr, idx, rng)
                val[a, c], err[a, c] = m / ini, e / ini
        out[key] = (val, err)
        H[f"dE_tau_{key}"] = make(f"dE_tau_{key}", [cat("parton", ("q", "g")), cat("setting", sets),
                                                    var("tau", te, X_TAU)],
                                  "#DeltaE / E_{gun}", val, err,
                                  "the fluid's energy gain" if key == "fluid" else "droplets deposited")
    L.fig("fig2", "Fig. 2  The fluid's energy gain against #tau (y = 0; dashed: the droplets deposited)",
          "ncol=2;w=1300;h=520")
    for a, sp in enumerate(("q", "g")):
        p = f"p{a}_{QG[sp][0]}"
        L.panel("fig2", p, "style=line;xmin=0.5;xmax=10;hline=0" + (";legend" if a == 1 else ""))
        for c, s in enumerate(sets):
            for key, suffix in (("fluid", ""), ("droplets", "__dashed")):
                v, e = out[key]
                L.put("fig2", p, "top", s + suffix, te, v[a, c], e[a, c], X_TAU,
                      "#DeltaE / E_{gun}", f"{QG[sp][0]}, y = 0, 20 and 40 GeV")


def h_maps(S, rng, H, L, pt=40.0):
    """fig3a/b: the wake's energy density maps (|eta_s| < 0.5), and setting - baseline."""
    sets = S.settings()
    taus = S.d["map_taus"]
    x = S.d["x"]
    xe = edges_from_centres(x)
    ye = edges_from_centres(S.d["y"])
    arr = S.d["map"].astype(float)
    val = np.zeros((len(sets), len(taus), len(x), len(x)))
    err = np.zeros_like(val)
    dval = np.zeros_like(val)
    derr = np.zeros_like(val)
    for i, s in enumerate(sets):
        idx = S.sel(s, pt=pt)
        val[i], err[i] = mean_err(S, arr, idx, rng)
        if s != "baseline":
            dval[i], derr[i] = paired_band(S, arr, idx, rng)
    zl = "#Delta#varepsilon #Delta#eta_{s} [GeV/fm^{3}]"
    axes = [cat("setting", sets), cat("tau", [f"{t:g}" for t in taus]),
            var("x", xe, "x' [fm]"), var("y", ye, "y' [fm]")]
    H["map"] = make("map", axes, zl, val, err, f"wake energy density, |eta_s| < 0.5, p_T {pt:g} GeV")
    H["map_diff"] = make("map_diff", axes, zl, dval, derr, "setting - baseline (paired)")
    for fig, diff in (("fig3a", False), ("fig3b", True)):
        what = " minus the baseline (scale 1/2 of the baseline's)" if diff else ""
        L.fig(fig, f"Fig. 3{'b' if diff else 'a'}  The wake's energy density, |#eta_{{s}}| < 0.5, "
                   f"p_{{T}} {pt:g} GeV, parton along +x'{what}", f"ncol={len(sets)};w=2000;h=820")
        for j, t in enumerate(taus):
            vm = np.max(np.abs(val[0, j])) * (0.5 if diff else 1.0)
            for i, s in enumerate(sets):
                p = f"p{j}{i}_tau{t:g}_{s}"
                L.panel(fig, p, f"colz;zsym={vm:.6g};xmin=-6;xmax=10;ymin=-8;ymax=8")
                m, e = (dval[i, j], derr[i, j]) if diff else (val[i, j], err[i, j])
                L.put(fig, p, "top", s, xe, m, e, "x' [fm]", "y' [fm]",
                      f"{SET_TEX[s]}{' #minus base' if diff and s != 'baseline' else ''}, #tau = {t:g}",
                      edges_y=ye, ylabel2=zl)


def h_eta(S, rng, H, L):
    """fig3c: the wake's energy per unit eta_s at tau = 8, and setting / baseline."""
    etas_cell = S.d["etas"]
    de = etas_cell[1] - etas_cell[0]
    k = list(S.d["prof_taus"]).index(8.0)
    yl = "d#DeltaE/d#eta_{s} at #tau = 8 fm/c [GeV]"
    L.fig("fig3c", "Fig. 3c  The wake's energy per unit #eta_{s} at #tau = 8 fm/c", "ncol=2;w=1300;h=650")
    for j, y in enumerate(y for y in ("y0", "y1p5") if (S.d["ygroup"] == y).any()):
        if y == "y0":
            edges = de * (2 * np.arange(-8, 9) - 1)
            v = rebin_cells(S.d["dE_eta"][:, k], etas_cell, edges)
        else:
            edges = edges_from_centres(etas_cell)
            v = S.d["dE_eta"][:, k] / de
        sets = S.settings(y)
        base = v[S.sel("baseline", y=y)].mean(0)
        show = base > 0.05 * base.max()
        val, err, rv, re_ = [], [], [], []
        for s in sets:
            idx = S.sel(s, y=y)
            m, e = mean_err(S, v, idx, rng)
            r, er = paired_band(S, v, idx, rng, ratio=True) if s != "baseline" else (m * np.nan, m * np.nan)
            val.append(m); err.append(e); rv.append(r); re_.append(er)
        ax = [cat("setting", sets), var("eta_s", edges, "#eta_{s}")]
        H[f"dE_eta_{y}"] = make(f"dE_eta_{y}", ax, yl, val, err, f"y_gun = {YG[y]}")
        H[f"dE_eta_ratio_{y}"] = make(f"dE_eta_ratio_{y}", ax, Y_RATIO, rv, re_, f"y_gun = {YG[y]}")
        lo, hi = F.ETA_VIEW[y]
        p = f"p{j}_{y}"
        L.panel("fig3c", p, f"xmin={lo};xmax={hi};hline=0;rline=1;legend;"
                + ("rmin=0.4;rmax=1.6" if y == "y0" else "rlog;rmin=0.25;rmax=4"))
        for s, m, e, r, er in zip(sets, val, err, rv, re_):
            L.put("fig3c", p, "top", s, edges, m, e, "#eta_{s}", yl, f"y_{{gun}} = {YG[y]}")
            if s != "baseline":
                L.put("fig3c", p, "bottom", s, edges, r, er, "#eta_{s}", Y_RATIO, mask=show)


def h_rapidity(S, rng, H, L, y="y1p5"):
    """fig3d: the wake's energy centroid in eta_s and its momentum rapidity against tau, and the
    charged hadrons' eta centroid, per frame at y = 1.5; frame - bjorken (paired)."""
    if "eta_cen" not in S.d or len(S.settings(y)) < 2:
        return
    yg = 1.5
    tau = S.d["tau"]
    te = edges_from_centres(tau)
    sets = S.settings(y)
    ee = S.d["eta_edges"]
    ce = 0.5 * (ee[1:] + ee[:-1])
    hw = np.abs(ce) < 2.5
    Hh = S.d["w_deta"][:, 0][:, hw]
    xh = ce[hw]

    def series(idx):
        cen = S.d["eta_cen"][idx]
        E, P = S.d["dE_wide"][idx], S.d["dPz_wide"][idx]
        ok = np.isfinite(cen).mean(0) > 0.5
        with np.errstate(all="ignore"):
            yr = np.arctanh(np.nansum(P, 0) / np.nansum(E, 0))
        return np.where(ok, np.nanmean(cen, 0), np.nan), np.where(ok, yr, np.nan)

    res = {k: [] for k in ("cen", "cen_e", "yr", "yr_e", "dc", "dc_e", "dy", "dy_e")}
    had, had_e, dh, dh_e = [], [], [], []
    for s in sets:
        idx = S.sel(s, y=y)
        cen, yr = series(idx)
        bs = [series(idx[ii]) for ii in boot_sets(S, idx, rng)]
        res["cen"].append(cen - yg); res["cen_e"].append(np.nanstd([b[0] for b in bs], 0))
        res["yr"].append(yr - yg); res["yr_e"].append(np.nanstd([b[1] for b in bs], 0))
        had.append(_centroid(Hh, xh, idx))
        had_e.append(float(np.std([_centroid(Hh, xh, idx[ii]) for ii in boot_sets(S, idx, rng)])))
        if s == "baseline":
            for k in ("dc", "dc_e", "dy", "dy_e"):
                res[k].append(np.full(len(tau), np.nan))
            dh.append(np.nan); dh_e.append(np.nan)
            continue
        b = S.base_of[idx]

        def pdiff(ii):
            a1, b1 = series(idx[ii]), series(b[ii])
            return a1[0] - b1[0], a1[1] - b1[1], _centroid(Hh, xh, idx[ii]) - _centroid(Hh, xh, b[ii])
        dc, dy, d_h = pdiff(np.arange(len(idx)))
        bs = [pdiff(ii) for ii in boot_sets(S, idx, rng)]
        res["dc"].append(dc); res["dc_e"].append(np.nanstd([q[0] for q in bs], 0))
        res["dy"].append(dy); res["dy_e"].append(np.nanstd([q[1] for q in bs], 0))
        dh.append(d_h); dh_e.append(float(np.std([q[2] for q in bs])))
    ax = [cat("setting", sets), var("tau", te, X_TAU)]
    yc, yr_l = "#LT#eta_{s}#GT_{E} #minus y_{gun}", "atanh(#SigmaP_{z}/#SigmaE) #minus y_{gun}"
    H["wake_eta_centroid"] = make("wake_eta_centroid", ax, yc, res["cen"], res["cen_e"],
                                  "energy centroid in eta_s, |eta_s - y_gun| < 2.5, y_gun = 1.5")
    H["wake_momentum_rapidity"] = make("wake_momentum_rapidity", ax, yr_l, res["yr"], res["yr_e"],
                                       "momentum rapidity, |eta_s - y_gun| < 2.5, y_gun = 1.5")
    H["wake_eta_centroid_diff"] = make("wake_eta_centroid_diff", ax, "frame #minus bjorken",
                                       res["dc"], res["dc_e"])
    H["wake_momentum_rapidity_diff"] = make("wake_momentum_rapidity_diff", ax, "frame #minus bjorken",
                                            res["dy"], res["dy_e"])
    hl = "hadrons' #LT#eta#GT #minus y_{gun} (|#Delta#eta| < 2.5)"
    H["hadron_eta_centroid"] = make("hadron_eta_centroid", [cat("setting", sets)], hl, had, had_e)
    H["hadron_eta_centroid_diff"] = make("hadron_eta_centroid_diff", [cat("setting", sets)],
                                         "frame #minus bjorken", dh, dh_e)
    L.fig("fig3d", "Fig. 3d  The wake in #eta_{s} and in rapidity against #tau, y_{gun} = 1.5",
          "ncol=3;w=1700;h=700")
    for j, (key, ylab, title) in enumerate((("cen", yc, "where the wake is"),
                                            ("yr", yr_l, "where it goes"))):
        p = f"p{j}_{'centroid' if key == 'cen' else 'rapidity'}"
        L.panel("fig3d", p, "style=band;hline=0;rline=0" + (";legend" if j == 0 else ""))
        dk = "dc" if key == "cen" else "dy"
        for i, s in enumerate(sets):
            L.put("fig3d", p, "top", s, te, res[key][i], res[key + "_e"][i], X_TAU, ylab, title)
            if s != "baseline":
                L.put("fig3d", p, "bottom", s, te, res[dk][i], res[dk + "_e"][i], X_TAU,
                      "frame #minus bjorken")
    labels = [SET_TEX[s] for s in sets]
    L.panel("fig3d", "p2_hadrons", "labels;hline=0;rline=0")
    L.put("fig3d", "p2_hadrons", "top", "hadrons", None, had, had_e, "", hl, "charged wake hadrons",
          labels=labels)
    L.put("fig3d", "p2_hadrons", "bottom", "hadrons", None, np.nan_to_num(dh), np.nan_to_num(dh_e), "",
          "frame #minus bjorken", labels=labels)
    L.legend["hadrons"] = "charged wake hadrons"


def h_dphi(S, rng, H, L):
    """fig4: charged wake hadrons against dphi per p_T bin, dSum pT/dphi, dN/deta (y = 0)."""
    sets = S.settings()
    ed = S.d["dphi_edges"]
    wd, c, w = dphi_coarse(S.d["w_dphi"][:, 0], ed)
    wpt, _, _ = dphi_coarse(S.d["w_dphi_pt"][:, 0], ed)
    pe = edges_from_centres(c)
    pte = S.d["ptw_edges"]
    npt = len(pte) - 1
    ee = S.d["eta_edges"]
    vdn = wd / w                                               # (ev, npt, ndphi)
    vpt = wpt / w
    vde = S.d["w_deta"][:, 0] / np.diff(ee)
    out = {}
    for key, v in (("dphi", vdn), ("dphi_sumpt", vpt), ("deta_all", vde)):
        val, err, dv, de_ = [], [], [], []
        for s in sets:
            idx = S.sel(s)
            m, e = mean_err(S, v, idx, rng)
            d_, e2 = paired_band(S, v, idx, rng) if s != "baseline" else (m * np.nan, m * np.nan)
            val.append(m); err.append(e); dv.append(d_); de_.append(e2)
        out[key] = (np.array(val), np.array(err), np.array(dv), np.array(de_))
    yl_n = PER_EV + "dN_{ch}/d#Delta#phi [rad^{-1}]"
    yl_pt = PER_EV + "d#Sigmap_{T}/d#Delta#phi [GeV rad^{-1}]"
    yl_e = PER_EV + "dN_{ch}/d#Delta#eta"
    axp = var("pt", pte, "p_{T} [GeV]")
    axf = var("dphi", pe, X_DPHI)
    axe = var("deta", ee, X_DETA)
    s_ax = cat("setting", sets)
    for key, axes, yl in (("dphi", [s_ax, axp, axf], yl_n), ("dphi_sumpt", [s_ax, axf], yl_pt),
                          ("deta_all", [s_ax, axe], yl_e)):
        val, err, dv, de_ = out[key]
        tt = "charged wake hadrons, |eta - y| < 1, y = 0" if key != "deta_all" else \
            "charged wake hadrons, all eta and phi, y = 0"
        H[f"wake_{key}"] = make(f"wake_{key}", axes, yl, val, err, tt)
        H[f"wake_{key}_diff"] = make(f"wake_{key}_diff", axes, Y_DIFF, dv, de_, tt)
    L.fig("fig4", "Fig. 4  Charged wake hadrons (jet #minus bg) against #Delta#phi (|#eta #minus y| < 1) "
                  "and #Delta#eta, y = 0, all partons", f"ncol={npt + 2};w=2400;h=700")
    for j in range(npt + 2):
        if j < npt:
            hi = f"{pte[j + 1]:g}" if pte[j + 1] < 19 else ""
            tt = f"{pte[j]:g} < p_{{T}} < {hi} GeV" if hi else f"p_{{T}} > {pte[j]:g} GeV"
            val, err, dv, de_ = (a[:, j] for a in out["dphi"])
            edges, xl, yl = pe, X_DPHI, yl_n
        elif j == npt:
            tt, (val, err, dv, de_), edges, xl, yl = "all p_{T}", out["dphi_sumpt"], pe, X_DPHI, yl_pt
        else:
            tt, (val, err, dv, de_), edges, xl, yl = "all p_{T}, all #Delta#phi", out["deta_all"], ee, \
                X_DETA, yl_e
        p = f"p{j}"
        L.panel("fig4", p, "hline=0;rline=0;rstyle=band" + (";xmin=-4;xmax=4" if j == npt + 1 else "")
                + (";legend" if j == npt else ""))
        for i, s in enumerate(sets):
            L.put("fig4", p, "top", s, edges, val[i], err[i], xl, yl, tt)
            if s != "baseline":
                L.put("fig4", p, "bottom", s, edges, dv[i], de_[i], xl, Y_DIFF)


def h_spectra(S, rng, H, L):
    """fig4b/c: identified wake spectra dN/(dy dpT) at |y - y_gun| < 1, and setting / baseline;
    fig4d: p/pi and K/pi of the wake and of the bulk."""
    e = S.d["pt_edges"]
    c = 0.5 * (e[1:] + e[:-1])
    names = list(S.d["species_names"])
    yl = PER_EV + "dN/(dy dp_{T}) [GeV^{-1}]"
    for y, tag in (("y0", "b"), ("y1p5", "c")):
        sets = S.settings(y)
        if len(sets) < 2:
            continue
        val = np.zeros((len(sets), len(names), len(c)))
        err, rv, re_ = np.zeros_like(val), np.full_like(val, np.nan), np.full_like(val, np.nan)
        bulk = np.zeros((len(names), len(c)))
        bulk_e = np.zeros_like(bulk)
        fig = f"fig4{tag}"
        L.fig(fig, f"Fig. 4{tag}  Identified wake hadrons (jet #minus bg, sampled, after decays), "
                   f"|y #minus y_{{gun}}| < 1, y_{{gun}} = {YG[y]}; dashed: the bulk alone, scaled",
              f"ncol={len(names)};w=1600;h=760")
        for k, n in enumerate(names):
            v = S.d["w_spec"][:, 0, k] / np.diff(e) / 2.0
            bidx = S.sel("baseline", y=y)
            base, base_e = mean_err(S, v, bidx, rng)
            show = base > 2 * base_e
            floor = 3e-5 * base.max()
            vb = S.d["b_spec"][:, 0, k] / np.diff(e) / 2.0
            bulk[k], bulk_e[k] = mean_err(S, vb, bidx, rng)
            scale = (base * np.diff(e)).sum() / (bulk[k] * np.diff(e)).sum()
            p = f"p{k}_{n}"
            L.panel(fig, p, f"logy;ymin={floor:.4g};ymax={3 * base.max():.4g};rline=1;rmin=0.5;rmax=1.5"
                    + (";legend" if k == len(names) - 1 else ""))
            L.put(fig, p, "top", "bulk__dashed", e, bulk[k] * scale, 0 * bulk[k], X_PT, yl,
                  f"{SPEC_TEX[n]}")
            for i, s in enumerate(sets):
                idx = S.sel(s, y=y)
                val[i, k], err[i, k] = mean_err(S, v, idx, rng)
                L.put(fig, p, "top", s, e, val[i, k], err[i, k], X_PT, yl, SPEC_TEX[n],
                      mask=val[i, k] > floor)
                if s == "baseline":
                    continue
                rv[i, k], re_[i, k] = paired_band(S, v, idx, rng, ratio=True)
                L.put(fig, p, "bottom", s, e, rv[i, k], re_[i, k], X_PT, Y_RATIO,
                      mask=show & (re_[i, k] < 0.25))
        ax = [cat("setting", sets), cat("species", names), var("pt", e, X_PT)]
        H[f"wake_spectra_{y}"] = make(f"wake_spectra_{y}", ax, yl, val, err,
                                      f"identified wake hadrons, |y - y_gun| < 1, y_gun = {YG[y]}")
        H[f"wake_spectra_ratio_{y}"] = make(f"wake_spectra_ratio_{y}", ax, Y_RATIO, rv, re_)
        H[f"bulk_spectra_{y}"] = make(f"bulk_spectra_{y}", ax[1:], yl, bulk, bulk_e,
                                      "the bulk alone (no jet, no deposit), same events")
    L.legend["bulk"] = "bulk, no jet (scaled)"
    L.legend["bulk_ratio"] = "bulk, no jet"
    # fig4d
    ipi = names.index("pi")
    pairs = (("p", names.index("p"), "p/#pi"), ("K", names.index("K"), "K/#pi"))
    ys = [y for y in ("y0", "y1p5") if len(S.settings(y)) > 1]
    L.fig("fig4d", "Fig. 4d  p/#pi and K/#pi against p_{T}, |y #minus y_{gun}| < 1: the wake against "
                   "the bulk alone (dashed)", f"ncol=2;w=1300;h={520 * len(ys)}")
    for r, y in enumerate(ys):
        sets = ["bulk"] + S.settings(y)
        val = np.zeros((len(sets), 2, len(c)))
        err = np.zeros_like(val)
        for j, (pn, k, tt) in enumerate(pairs):
            p = f"p{r}{j}_{y}_{pn}"
            top = np.nan
            for i, s in enumerate(sets):
                src = "b_spec" if s == "bulk" else "w_spec"
                idx = S.sel("baseline" if s == "bulk" else s, y=y)
                val[i, j], err[i, j] = _binned_ratio(S, S.d[src][:, 0, k], S.d[src][:, 0, ipi], idx, rng)
                m, er = val[i, j], err[i, j]
                if s == "bulk":
                    L.put("fig4d", p, "top", "bulk_ratio__dashed", e, m, er, X_PT, tt,
                          f"{tt}, y_{{gun}} = {YG[y]}")
                    continue
                ok = (m > 0) & (er < 0.3 * m) & (c < 4.0)
                if ok.any():
                    top = np.nanmax([top, float(np.max((m + er)[ok]))])
                L.put("fig4d", p, "top", s, e, m, er, X_PT, tt, f"{tt}, y_{{gun}} = {YG[y]}", mask=ok)
            lim = [q for q in (top, *val[0, j][c < 3.0]) if np.isfinite(q)]
            L.panel("fig4d", p, f"xmin=0;xmax=4;ymin=0;ymax={1.25 * max(lim):.4g}"
                    + (";legend;legpos=tl" if j == 1 else ""))
        H[f"pid_ratio_{y}"] = make(f"pid_ratio_{y}", [cat("setting", sets), cat("ratio", ("p/pi", "K/pi")),
                                                      var("pt", e, X_PT)],
                                   "ratio", val, err, f"p/pi, K/pi, |y - y_gun| < 1, y_gun = {YG[y]}")


def h_deta(S, rng, H, L):
    """fig4e: the wake's charged dN/d(eta - y_gun) at y = 0 and 1.5, and setting / baseline."""
    ee = S.d["eta_edges"]
    v = S.d["w_deta"][:, 0] / np.diff(ee)
    ys = [y for y in ("y0", "y1p5") if len(S.settings(y)) > 1]
    yl = PER_EV + "dN_{ch}/d#Delta#eta"
    L.fig("fig4e", "Fig. 4e  Charged wake hadrons against #Delta#eta = #eta #minus y_{gun}, all p_{T} "
                   "and #Delta#phi", f"ncol={len(ys)};w=1400;h=700")
    b0, b0e = mean_err(S, v, S.sel("baseline", y="y0"), rng)
    for j, y in enumerate(ys):
        sets = S.settings(y)
        base = v[S.sel("baseline", y=y)].mean(0)
        show = base > 0.05 * base.max()
        val, err, rv, re_ = [], [], [], []
        p = f"p{j}_{y}"
        L.panel("fig4e", p, "xmin=-3;xmax=3;hline=0;rline=1;rmin=0.5;rmax=1.5;legend")
        if y != "y0":
            L.put("fig4e", p, "top", "baseline_y0__dashed", ee, b0, 0 * b0, X_DETA, yl,
                  f"y_{{gun}} = {YG[y]}")
        for s in sets:
            idx = S.sel(s, y=y)
            m, e = mean_err(S, v, idx, rng)
            r, er = paired_band(S, v, idx, rng, ratio=True) if s != "baseline" else (m * np.nan, m * np.nan)
            val.append(m); err.append(e); rv.append(r); re_.append(er)
            L.put("fig4e", p, "top", s, ee, m, e, X_DETA, yl, f"y_{{gun}} = {YG[y]}")
            if s != "baseline":
                L.put("fig4e", p, "bottom", s, ee, r, er, X_DETA, Y_RATIO, mask=show & (er < 0.25))
        ax = [cat("setting", sets), var("deta", ee, X_DETA)]
        H[f"wake_deta_{y}"] = make(f"wake_deta_{y}", ax, yl, val, err, f"y_gun = {YG[y]}")
        H[f"wake_deta_ratio_{y}"] = make(f"wake_deta_ratio_{y}", ax, Y_RATIO, rv, re_)
    L.legend["baseline_y0"] = "baseline, y = 0"


def _rows_change(S, rng, obs_dict, keys, rows):
    val = np.zeros((len(rows), len(keys)))
    err = np.zeros_like(val)
    for j, o in enumerate(keys):
        for i, (s, y, kw) in enumerate(rows):
            r = paired(S, obs_dict[o], S.sel(s, y=y, **kw), rng)
            val[i, j], err[i, j] = r["rel"], r["rel_err"]
    return val, err


def h_summary(S, rng, H, L):
    """fig5 (each setting against the baseline per observable) and fig6 (splits), in %."""
    O = observables(S)
    rows = [(s, "y0", {}) for s in S.settings("y0") if s != "baseline"]
    rows += [(s, "y1p5", {}) for s in S.settings("y1p5") if s != "baseline"]
    names = [f"{s}|{y}" for s, y, _ in rows]
    labels = [SET_TEX[s] + (" (y=1.5)" if y == "y1p5" else "") for s, y, _ in rows]
    val, err = _rows_change(S, rng, O, F.FIG5_OBS, rows)
    H["change"] = make("change", [cat("setting_y", names), cat("observable", F.FIG5_OBS)],
                       "#Delta to the baseline [%]", val, err, "paired change to the baseline")
    L.fig("fig5", "Fig. 5  Each setting against the baseline, paired event by event [%]",
          "ncol=5;w=2000;h=1200")
    for j, o in enumerate(F.FIG5_OBS):
        p = f"p{j:02d}_{o.replace('.', 'p')}"
        L.panel("fig5", p, "labels;hline=0")
        L.put("fig5", p, "top", "change", None, val[:, j], err[:, j], "", "#Delta to the baseline [%]",
              _tex_obs(O[o][0]), labels=labels)
    L.legend["change"] = "paired change"
    # fig6
    pts = sorted(set(S.d["gun_pt"]))
    splits = [("quark", dict(species="q")), ("gluon", dict(species="g")),
              (f"{pts[0]:g} GeV", dict(pt=pts[0])), (f"{pts[-1]:g} GeV", dict(pt=pts[-1])),
              ("in plane", dict(in_plane=True)), ("out of plane", dict(in_plane=False))]
    sets = [s for s in S.settings() if s != "baseline"]
    val = np.zeros((len(sets), len(splits), len(F.FIG6_OBS)))
    err = np.zeros_like(val)
    for k, (_, kw) in enumerate(splits):
        v, e = _rows_change(S, rng, O, F.FIG6_OBS, [(s, "y0", kw) for s in sets])
        val[:, k], err[:, k] = v, e
    H["change_splits"] = make("change_splits", [cat("setting", sets), cat("split", [n for n, _ in splits]),
                                                cat("observable", F.FIG6_OBS)],
                              "#Delta to the baseline [%]", val, err, "paired change, y = 0, by split")
    L.fig("fig6", "Fig. 6  Splits: quark / gluon, 20 / 40 GeV, in / out of plane (y = 0) [%]",
          f"ncol={len(F.FIG6_OBS)};w=2000;h=650")
    for j, o in enumerate(F.FIG6_OBS):
        p = f"p{j}_{o.replace('.', 'p')}"
        L.panel("fig6", p, "labels;hline=0" + (";legend" if j == 0 else ""))
        for k, (n, _) in enumerate(splits):
            key = "split_" + n.replace(" ", "_")
            L.legend[key] = n
            L.put("fig6", p, "top", key, None, val[:, k, j], err[:, k, j], "",
                  "#Delta to the baseline [%]", _tex_obs(O[o][0]), labels=[SET_TEX[s] for s in sets])


def _tex_obs(label):
    """A scan_figures observable label (Unicode) in TLatex."""
    for a, b in (("Δ", "#Delta"), ("Σ", "#Sigma"), ("η_s", "#eta_{s}"), ("η", "#eta"), ("τ", "#tau"),
                 ("φ", "#phi"), ("π", "#pi"), ("⟨", "#LT"), ("⟩", "#GT"), ("p_T", "p_{T}"),
                 ("N_ch", "N_{ch}"), ("−", "#minus")):
        label = label.replace(a, b)
    return label


def h_eth_jet(S, rng, H, L):
    """fig7: e_threshold: the fragments' pT spectrum in R < 0.4, the charged pT within R."""
    sets = [s for s in ("baseline", "e_threshold_1p0", "e_threshold_3p0") if s in S.settings()]
    ed = S.d["ptf_edges"]
    cones = S.d["cones"]
    re_ = edges_from_centres(cones)
    parts = (("fragments", S.d["f_tot"][:, 0]), ("wake", S.d["w_tot"][:, 0]),
             ("fragments_wake", S.d["f_tot"][:, 0] + S.d["w_tot"][:, 0]))
    fs, fe = [], []
    cv = np.zeros((len(sets), len(parts), len(cones)))
    ce = np.zeros_like(cv)
    for i, s in enumerate(sets):
        idx = S.sel(s, pt=40.0)
        m, e = mean_err(S, S.d["f_spec"][:, 0] / np.diff(ed), idx, rng)
        fs.append(m); fe.append(e)
        for k, (_, arr) in enumerate(parts):
            v = np.stack([arr[:, S.tot[f"cone{r:g}"]] for r in cones], axis=1)
            cv[i, k], ce[i, k] = mean_err(S, v, idx, rng)
    yl_f = PER_EV + "dN_{ch}/dp_{T} [GeV^{-1}]"
    yl_c = PER_EV + "#Sigmap_{T}^{ch}(< R) [GeV]"
    H["frag_spectrum"] = make("frag_spectrum", [cat("setting", sets), var("pt", ed, X_PT)], yl_f,
                              fs, fe, "charged fragments in R < 0.4, 40 GeV partons, y = 0")
    H["cone_sumpt"] = make("cone_sumpt", [cat("setting", sets), cat("part", [p for p, _ in parts]),
                                          var("R", re_, "R")], yl_c, cv, ce,
                           "charged p_T within R of the parton, 40 GeV partons, y = 0")
    L.fig("fig7", "Fig. 7  e_{threshold}: the jet (40 GeV partons, y = 0)", "ncol=4;w=2000;h=560")
    L.panel("fig7", "p0_fragments", "logy;legend")
    for i, s in enumerate(sets):
        L.put("fig7", "p0_fragments", "top", s, ed, fs[i], fe[i], X_PT, yl_f, "charged fragments, R < 0.4")
    for k, (pn, _) in enumerate(parts):
        p = f"p{k + 1}_cone_{pn}"
        L.panel("fig7", p, "")
        for i, s in enumerate(sets):
            L.put("fig7", p, "top", s, re_, cv[i, k], ce[i, k], "R", yl_c,
                  f"charged p_{{T}} within R: {pn.replace('_', ' + ')}")


def h_cf(S, rng, H, L):
    """fig8: the wake's direct pi+, K+, p from the smooth Cooper-Frye integral, and setting /
    baseline."""
    if "cf_spec" not in S.d:
        return
    pt = S.d["pt_cf"]
    pe = edges_from_centres(pt)
    names = list(S.d["species_names"])
    yl = PER_EV + "dN/(dy dp_{T}) [GeV^{-1}]"
    for y, tag in (("y0", ""), ("y1p5", "b")):
        sets = S.settings(y)
        if len(sets) < 2:
            continue
        fig = f"fig8{tag}"
        L.fig(fig, f"Fig. 8{tag}  The wake without sampling noise: smooth Cooper#minusFrye, direct hadrons, "
                   f"|y #minus y_{{gun}}| < 1, y_{{gun}} = {YG[y]}", f"ncol={len(names)};w=1600;h=760")
        val = np.zeros((len(sets), len(names), len(pt)))
        err, rv, re_ = np.zeros_like(val), np.full_like(val, np.nan), np.full_like(val, np.nan)
        for k, n in enumerate(names):
            v = S.d["cf_spec"][:, k] * pt
            base = v[S.sel("baseline", y=y)].mean(0)
            show = base > 0.05 * base.max()
            p = f"p{k}_{n}"
            L.panel(fig, p, f"logy;style=band;ymin={3e-4 * base.max():.4g};ymax={3 * base.max():.4g};"
                            f"rline=1;rmin=0.5;rmax=1.5;rstyle=band" + (";legend" if k == len(names) - 1 else ""))
            for i, s in enumerate(sets):
                idx = S.sel(s, y=y)
                val[i, k], err[i, k] = mean_err(S, v, idx, rng)
                L.put(fig, p, "top", s, pe, val[i, k], err[i, k], X_PT, yl, f"direct {CF_TEX[n]}")
                if s == "baseline":
                    continue
                rv[i, k], re_[i, k] = paired_band(S, v, idx, rng, ratio=True)
                L.put(fig, p, "bottom", s, pe, rv[i, k], re_[i, k], X_PT, Y_RATIO, mask=show)
        ax = [cat("setting", sets), cat("species", names), var("pt", pe, X_PT)]
        H[f"cf_spectra_{y}"] = make(f"cf_spectra_{y}", ax, yl, val, err,
                                    f"direct pi+, K+, p (smooth Cooper-Frye), y_gun = {YG[y]}")
        H[f"cf_spectra_ratio_{y}"] = make(f"cf_spectra_ratio_{y}", ax, Y_RATIO, rv, re_)


def h_qg(S, rng, H, L, setting="baseline", tag=""):
    """fig9/9b: quark against gluon wakes per event and per GeV deposited."""
    pts = sorted(set(S.d["gun_pt"]))
    wpt, cphi, w = dphi_coarse(S.d["w_dphi_pt"][:, 0], S.d["dphi_edges"])
    phe = edges_from_centres(cphi)
    ee = S.d["eta_edges"]
    pe = S.d["pt_edges"]
    dists = (("dsumpt_dphi", phe, wpt / w, X_DPHI, "d#Sigmap_{T}/d#Delta#phi [GeV rad^{-1}]",
              "d#Sigmap_{T}/d#Delta#phi [rad^{-1}]", ""),
             ("dn_deta", ee, S.d["w_deta"][:, 0] / np.diff(ee), X_DETA, "dN_{ch}/d#Delta#eta",
              "dN_{ch}/d#Delta#eta [GeV^{-1}]", "xmin=-4;xmax=4"),
             ("pi_spectrum", pe, S.d["w_spec"][:, 0, 0] / np.diff(pe) / 2.0, X_PT,
              "dN_{#pi^{#pm}}/(dy dp_{T}) [GeV^{-1}]", "dN_{#pi^{#pm}}/(dy dp_{T}) [GeV^{-2}]", "logy"))
    Ed = S.d["bal_E_drop"]
    bars = (("droplets", Ed), ("fluid_dE_tau8", S.d["dE"][:, S.it8]),
            ("wake_sumpt_ch", S.d["w_tot"][:, 0, S.tot["sumpt_ch"]]),
            ("wake_pt_R1", S.d["w_tot"][:, 0, S.tot["cone1"]]))
    bar_tex = ["droplets", "fluid #DeltaE, #tau=8", "wake #Sigmap_{T}^{ch}, |#eta#minusy|<1",
               "wake p_{T}, R<1"]
    fig = f"fig9{tag}"
    L.fig(fig, f"Fig. 9{tag}  Quark against gluon wakes ({SET_TEX[setting]}, y = 0; dashed 20 GeV, "
               "solid 40 GeV): per event (top) and per GeV deposited (bottom)", "ncol=4;w=2000;h=1000")
    series = [(sp, pt) for sp in ("q", "g") for pt in pts]
    for j, (key, edges, v, xl, yl, yln, opt) in enumerate(dists):
        val = np.zeros((2, len(series), len(edges) - 1))
        err = np.zeros_like(val)
        for i, (sp, pt) in enumerate(series):
            idx = S.sel(setting, species=sp, pt=pt)
            val[0, i], err[0, i] = mean_err(S, v, idx, rng)
            val[1, i], err[1, i] = _ratio_of_sums(S, v, Ed, idx, rng)
        H[f"qg{tag}_{key}"] = make(f"qg{tag}_{key}", [cat("norm", ("per_event", "per_GeV_deposited")),
                                                      cat("parton_pt", [f"{QG[sp][0]}_{pt:g}GeV"
                                                                        for sp, pt in series]),
                                                      var("x", edges, xl)],
                                   yl, val, err, f"{setting}, y = 0")
        for r, (norm, ylab) in enumerate((("per event", PER_EV + yl), ("per GeV deposited",
                                                                     "(1/E_{drop}) " + yln))):
            p = f"p{r}{j}_{key}"
            L.panel(fig, p, ";".join(q for q in (opt, "hline=0", "legend" if r + j == 0 else "") if q))
            for i, (sp, pt) in enumerate(series):
                nm = f"{QG[sp][0]}_{pt:g}GeV" + ("__dashed" if pt == pts[0] else "")
                mask = val[r, i] > 0 if "logy" in opt else None
                L.put(fig, p, "top", nm, edges, val[r, i], err[r, i], xl, ylab, norm, mask=mask)
    val = np.zeros((2, len(series), len(bars)))
    err = np.zeros_like(val)
    for i, (sp, pt) in enumerate(series):
        idx = S.sel(setting, species=sp, pt=pt)
        for k, (_, v) in enumerate(bars):
            m, e = mean_err(S, v, idx, rng)
            mn, en = _ratio_of_sums(S, v, Ed, idx, rng)
            val[:, i, k], err[:, i, k] = (m, mn), (e, en)
    H[f"qg{tag}_totals"] = make(f"qg{tag}_totals", [cat("norm", ("per_event", "per_GeV_deposited")),
                                                    cat("parton_pt", [f"{QG[sp][0]}_{pt:g}GeV"
                                                                      for sp, pt in series]),
                                                    cat("quantity", [b for b, _ in bars])],
                                "[GeV] or per GeV deposited", val, err, f"{setting}, y = 0")
    for r, ylab in enumerate((PER_EV + "E or #Sigmap_{T} [GeV]", "per GeV deposited (droplets #equiv 1)")):
        p = f"p{r}3_totals"
        L.panel(fig, p, "labels;hline=0")
        for i, (sp, pt) in enumerate(series):
            nm = f"{QG[sp][0]}_{pt:g}GeV" + ("__dashed" if pt == pts[0] else "")
            L.put(fig, p, "top", nm, None, val[r, i], err[r, i], "", ylab,
                  "per event" if r == 0 else "per GeV deposited", labels=bar_tex)
    for sp, pt in series:
        L.legend[f"{QG[sp][0]}_{pt:g}GeV"] = f"{QG[sp][0]}, {pt:g} GeV"


def h_angle(S, rng, H, L):
    """fig10: the wake against the parton's angle to Psi_2 (y = 0)."""
    if "angle_psi2" not in S.d:
        return
    d = S.d
    AE = F.ANGLE_EDGES
    ib = np.clip(np.searchsorted(AE, d["angle_psi2"], side="right") - 1, 0, len(AE) - 2)
    nb = len(AE) - 1
    O = observables(S)
    obs = ("E_drop", "dE8", "N_ch", "sumpt_near")
    base = S.sel("baseline")
    val = np.full((len(obs), nb), np.nan)
    err = np.full_like(val, np.nan)
    for k, o in enumerate(obs):
        v = O[o][1]
        allm = v[base].mean()
        for b in range(nb):
            idx = base[ib[base] == b]
            if len(idx):
                m, e = mean_err(S, v, idx, rng)
                val[k, b], err[k, b] = m / allm, e / allm
    xl = "angle of the parton to #Psi_{2} [rad]"
    H["angle_baseline"] = make("angle_baseline", [cat("observable", obs), var("angle", AE, xl)],
                               "per event / mean over all angles", val, err, "baseline, y = 0")
    sets = [s for s in S.settings() if s != "baseline"]
    rv = np.full((len(sets), nb), np.nan)
    re_ = np.full_like(rv, np.nan)
    v = O["sumpt_near"][1]
    for i, s in enumerate(sets):
        idx = S.sel(s)
        for b in range(nb):
            ii = idx[ib[idx] == b]
            if len(ii):
                p = paired(S, ("", v, None), ii, rng)
                rv[i, b], re_[i, b] = 1 + p["rel"] / 100, p["rel_err"] / 100
    H["angle_sumpt_near_ratio"] = make("angle_sumpt_near_ratio", [cat("setting", sets), var("angle", AE, xl)],
                                       "wake #Sigmap_{T} near side: setting / baseline", rv, re_,
                                       "paired, y = 0")
    L.fig("fig10", "Fig. 10  The wake against the parton's angle to #Psi_{2} (y = 0; 0: in plane, "
                   "#pi/2: out of plane)", "ncol=2;w=1400;h=560")
    L.panel("fig10", "p0_baseline", "hline=1;legend")
    obs_tex = {"E_drop": "droplet energy", "dE8": "fluid #DeltaE, #tau = 8", "N_ch": "wake N_{ch}",
               "sumpt_near": "wake #Sigmap_{T} near side"}
    for k, o in enumerate(obs):
        L.put("fig10", "p0_baseline", "top", f"obs_{o}", AE, val[k], err[k], xl,
              "per event / mean over all angles", "baseline")
        L.legend[f"obs_{o}"] = obs_tex[o]
    L.panel("fig10", "p1_settings", "hline=1;legend")
    for i, s in enumerate(sets):
        L.put("fig10", "p1_settings", "top", s, AE, rv[i], re_[i], xl,
              "wake #Sigmap_{T} near side: setting / baseline", "paired")


def build(S, rng):
    H, L = {}, Layout()
    for f in (h_energy, h_dE_tau, h_maps, h_eta, h_rapidity, h_dphi, h_spectra, h_deta, h_summary,
              h_eth_jet, h_cf, h_angle):
        f(S, rng, H, L)
    h_qg(S, rng, H, L)
    if "frame_fluid" in S.settings():
        h_qg(S, rng, H, L, setting="frame_fluid", tag="b")
    return H, L


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("summary", nargs="?", default=F.default_summary())
    ap.add_argument("-o", "--outdir", default=None, help="default: next to the summary, hists/")
    a = ap.parse_args(argv)
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)       # empty bins, ratios at zero
    outdir = a.outdir or os.path.join(os.path.dirname(a.summary), "hists")
    os.makedirs(outdir, exist_ok=True)
    S = F.Scan(a.summary)
    H, L = build(S, np.random.default_rng(7))
    with open(os.path.join(outdir, "liquefier_scan_hists.pkl"), "wb") as f:
        pickle.dump(H, f)
    L.write(os.path.join(outdir, "liquefier_scan_hists.root"))
    print(f"{len(H)} hists -> {outdir}/liquefier_scan_hists.pkl; "
          f"{sum(1 for v in L.items.values() if not isinstance(v, str))} ROOT histograms -> "
          f"{outdir}/liquefier_scan_hists.root")


if __name__ == "__main__":
    main()
