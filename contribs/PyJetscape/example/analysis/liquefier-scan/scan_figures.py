#!/usr/bin/env python3
"""
scan_figures.py -- figures and numbers of the liquefier scan, from scan_summary.npz
(scan_summary.py).  Model results, not vetted.

    python scan_figures.py [OUT/summary/scan_summary.npz] [-o OUT/summary/figs]

Every comparison is paired: event k of a job against event k of the same job (same gun
point, background, and, except for e_threshold, the same showers and droplets) in the
baseline.  Errors: bootstrap over jobs (16 per setting at y = 0, whole jobs drawn with
replacement, each with its baseline partner): the 20 events of a job share their background's
hadron samples (common seeds), whose noise does not average down within the job, so the job,
not the event, is the independent unit.  They include the sampling noise and the event-to-event
spread.

fig1_energy        where the gun's energy goes: surviving partons + droplets = the gun; the wake
                   hadrons' energy and the fluid's against the droplets ("energy_check" in the json:
                   also the deposit MUSIC cannot take, dep part)
fig2_dE_tau        the fluid's energy gain against tau, with the droplets deposited by then
fig3_maps          the wake's energy density at tau = 2, 4, 8 fm/c (parton along +x'), and
                   each setting minus the baseline
fig3c_eta          the wake's energy per eta_s slice at tau = 8 (y = 1.5: the three frames), and
                   each setting / baseline
fig3d_rapidity     the wake's energy centroid in eta_s and its momentum rapidity atanh(Pz/E)
                   against tau at y = 1.5 (the frames), and the hadrons' eta centroid
fig4_dphi          charged wake hadrons against dphi to the parton, per pT bin, and the
                   difference to the baseline
fig4b/c_spectra    the wake's identified hadrons (sampled, after decays) against pT at y = 0
                   (all settings) and y = 1.5 (the frames), and each setting / baseline
fig4d_ratios       p/pi and K/pi against pT, the wake (every setting) against the bulk alone
fig4e_deta         the wake's charged dN/d(eta - y_gun) at y = 0 and y = 1.5, and each setting /
                   baseline
fig5_summary       each setting against the baseline, per observable (paired difference in
                   % of the baseline's mean, sigma marked)
fig6_splits        the same for a few observables, split by quark / gluon, 20 / 40 GeV, in /
                   out of plane
fig7_eth_jet       e_threshold: the fragments' pT spectrum in R < 0.4 and the charged pT in a
                   cone against R (fragments, wake, both)
fig9_qg            quark against gluon wakes (baseline): per event and per GeV deposited
fig9b_qg           the same in the fluid frame
fig10_angle        the wake against the parton's angle to Psi_2 (random phi: a continuous angle)
fig8_cf            (needs scan_summary.py --parts cf) the wake's direct pi+, K+, p without
                   sampling noise (smooth Cooper-Frye, jet minus background surface), and each
                   setting relative to the baseline against pT; with the sampled hadrons'
                   yield change (pi+-, K+-, p pbar after decays) for comparison
summary.json       the numbers of fig1, fig4 (spectra, ratios), fig5, fig6, fig8, fig9 and the wake's
                   charged multiplicity ("multiplicity") and <pT> of wake and bulk ("mean_pt"), by
                   parton and by setting
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

SETTINGS = ("baseline", "frame_lab", "frame_fluid", "tau_delay_0p5", "tau_delay_2p0",
            "d_diff_0p04", "e_threshold_1p0", "e_threshold_3p0")
LABELS = {"baseline": "baseline", "frame_lab": "frame lab", "frame_fluid": "frame fluid",
          "tau_delay_0p5": "τ_delay 0.5", "tau_delay_2p0": "τ_delay 2.0",
          "d_diff_0p04": "d_diff 0.04", "e_threshold_1p0": "e_thr 1.0",
          "e_threshold_3p0": "e_thr 3.0"}
# fixed categorical order (dataviz reference palette); the baseline in the text ink
COLORS = {"baseline": "#222222", "frame_lab": "#257de0", "frame_fluid": "#f47230",
          "tau_delay_0p5": "#00b894", "tau_delay_2p0": "#f2a600", "d_diff_0p04": "#ee7fac",
          "e_threshold_1p0": "#008a17", "e_threshold_3p0": "#6a4ce2"}
DIV = "RdBu_r"
NBOOT = 400


def default_summary():
    out = os.environ.get("OUT") or os.path.expanduser("~/liquefier_scan")
    return os.path.join(out, "summary", "scan_summary.npz")


class Scan:
    """The merged summary with event selections and baseline pairing."""

    def __init__(self, path):
        self.d = dict(np.load(path, allow_pickle=False))
        d = self.d
        self.n = len(d["setting"])
        self.key = np.array([f"{d['ygroup'][i]}|{d['species'][i]}|{d['phi_deg'][i]}|"
                             f"{d['bg_seed'][i]}|{d['event'][i]}" for i in range(self.n)])
        # the job of each event without its setting: the 20 events of a job share a background
        # and its hadron samples (common seeds), so they are not independent: errors resample jobs
        self.job = np.array([f"{d['ygroup'][i]}|{d['species'][i]}|{d['phi_deg'][i]}|"
                             f"{d['bg_seed'][i]}" for i in range(self.n)])
        base = np.flatnonzero(d["setting"] == "baseline")
        idx = {k: i for k, i in zip(self.key[base], base)}
        self.base_of = np.array([idx.get(k, -1) for k in self.key])
        self.tot = {k: i for i, k in enumerate(d["tot_keys"])}
        self.it8 = int(np.argmin(np.abs(d["tau"] - 8.0)))

    def sel(self, setting=None, y="y0", **kw):
        m = np.ones(self.n, bool)
        if setting is not None:
            m &= self.d["setting"] == setting
        if y is not None:
            m &= self.d["ygroup"] == y
        for k, v in kw.items():
            if v is None:
                continue
            if k == "pt":
                m &= np.isclose(self.d["gun_pt"], v)
            elif k == "in_plane":
                m &= self.d["in_plane"] == v
            else:
                m &= self.d[k] == v
        return np.flatnonzero(m)

    def settings(self, y="y0"):
        have = set(self.d["setting"][self.d["ygroup"] == y])
        return [s for s in SETTINGS if s in have]


# ── observables (per event) and paired statistics ────────────────────────────────────────
def observables(S):
    """{name: (label, per-event value array, 'ratio' or None)}.  A ratio observable is
    (num, den) arrays: its mean is sum(num) / sum(den) over the selected events."""
    d, t = S.d, S.tot
    k8 = S.it8
    wt = d["w_tot"][:, 0]
    sp = d["w_spec"][:, 0]                                       # (ev, 3, npt)
    O = {
        "E_drop": ("droplet energy [GeV]", d["bal_E_drop"], None),
        "E_surv": ("surviving partons [GeV]", d["bal_E_surv"], None),
        "dE8": ("fluid ΔE, τ=8 [GeV]", d["dE"][:, k8], None),
        "dEwin8": ("fluid ΔE |η_s−y|<1, τ=8", d["dE_win"][:, k8], None),
        "dPpar8": ("fluid ΔP along parton, τ=8", d["dPpar"][:, k8], None),
        "N_ch": ("wake N_ch |η−y|<1", wt[:, t["N_ch"]], None),
        "sumpt_ch": ("wake Σp_T ch", wt[:, t["sumpt_ch"]], None),
        "sumpt_near": ("wake Σp_T near side", wt[:, t["sumpt_near"]], None),
        "sumpt_away": ("wake Σp_T away side", wt[:, t["sumpt_away"]], None),
        "ppar_ch": ("wake Σp_T cos Δφ", wt[:, t["ppar_ch"]], None),
        "cone0.4": ("wake p_T in R<0.4", wt[:, t["cone0.4"]], None),
        "cone1": ("wake p_T in R<1", wt[:, t["cone1"]], None),
        "mean_pt": ("wake ⟨p_T⟩ ch", (wt[:, t["sumpt_ch"]], wt[:, t["N_ch"]]), "ratio"),
        "p_over_pi": ("wake p/π", (sp[:, 2].sum(-1), sp[:, 0].sum(-1)), "ratio"),
        "frag_cone0.4": ("fragments p_T in R<0.4", d["f_tot"][:, 0, t["cone0.4"]], None),
    }
    return O


def _value(v, kind, idx):
    if kind == "ratio":
        num, den = v
        return num[idx].sum() / den[idx].sum()
    return v[idx].mean()


def boot_sets(S, idx, rng):
    """Bootstrap position sets into idx: whole jobs drawn with replacement.  The events of a
    job share their background's hadron samples (the same seeds), whose noise does not average
    down over the job's events; jobs are independent.  Settings share the job keys, so a
    setting's events and their baseline partners are resampled together."""
    u, inv = np.unique(S.job[idx], return_inverse=True)
    groups = [np.flatnonzero(inv == k) for k in range(len(u))]
    for _ in range(NBOOT):
        pick = rng.integers(0, len(u), len(u))
        yield np.concatenate([groups[p] for p in pick])


def paired(S, obs, idx, rng):
    """(baseline mean, setting - baseline, its error, relative %, its error) over events idx
    of one setting, paired with their baseline events."""
    label, v, kind = obs
    b = S.base_of[idx]
    ok = b >= 0
    idx, b = idx[ok], b[ok]
    mb = _value(v, kind, b)
    diff = _value(v, kind, idx) - mb
    bs, rel = [], []
    for ii in boot_sets(S, idx, rng):
        x = _value(v, kind, idx[ii]) - _value(v, kind, b[ii])
        bs.append(x)
        rel.append(x / _value(v, kind, b[ii]))
    err = float(np.std(bs))
    return dict(base=float(mb), diff=float(diff), err=err, rel=100 * float(diff / mb),
                rel_err=100 * float(np.std(rel)), n=int(len(idx)))


def mean_err(S, v, idx, rng, axis_kind=None):
    """Mean over events idx of per-event arrays v (ev, ...), bootstrap error."""
    m = np.nanmean(v[idx], axis=0)
    bs = [np.nanmean(v[idx[ii]], axis=0) for ii in boot_sets(S, idx, rng)]
    return m, np.nanstd(bs, axis=0)


# ── figures ─────────────────────────────────────────────────────────────────────────────
def _suptitle(fig, text, **kw):
    """The figure's title, wrapped to the figure's width (a title wider than the panels makes
    savefig(bbox_inches="tight") widen the image with white space); the constrained layout
    (_style) makes room for it, the panels' titles and the colour bars."""
    import textwrap
    width = max(40, int(fig.get_figwidth() * 11))           # characters at the title's size
    fig.suptitle("\n".join(textwrap.fill(t, width) for t in text.split("\n")), **kw)


def _style(plt):
    plt.rcParams.update({"figure.constrained_layout.use": True,"axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                         "axes.axisbelow": True, "font.size": 9, "axes.titlesize": 9,
                         "legend.frameon": False, "lines.linewidth": 1.6,
                         "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight"})


def energy_check(S, rng):
    """Per setting and y: where the energy goes and whether the wake keeps it, as fractions of the
    net droplet energy: the fluid at tau = 8 and at its last stored frame (ideal part of T^{mu nu}
    on the stored grid), the wake hadrons' energy (all hadrons, all eta), the energy landing in
    cells MUSIC cannot invert (dep part), and the droplets by sign."""
    d = S.d
    k_end = np.array([np.flatnonzero(np.isfinite(r))[-1] for r in d["dE"]])
    Eend = d["dE"][np.arange(S.n), k_end]
    Eh = d["w_tot"][:, 0, S.tot["E_all"]]
    Ed = d["bal_E_drop"]
    D, ev = d["drops"], d["drop_event"]
    rows = []
    for y in ("y0", "y1p5"):
        for s in S.settings(y):
            idx = S.sel(s, y=y)
            n = len(idx)
            m = np.isin(ev, idx)
            E = D[m, 4]
            r = dict(setting=s, y=y, events=n, E_gun=float(d["bal_E_ini"][idx].mean()),
                     E_surv=float(d["bal_E_surv"][idx].mean()), drop_pos=float(E[E > 0].sum() / n),
                     drop_neg=float(E[E < 0].sum() / n), drop_net=float(Ed[idx].mean()))
            for key, v in (("fluid_tau8", d["dE"][:, S.it8]), ("fluid_end", Eend), ("hadrons", Eh)):
                mm, ee = _ratio_of_sums(S, v, Ed, idx, rng)
                r[key], r[key + "_err"] = float(mm), float(ee)
            if "dep_bad_E" in d:
                r["lost_absE"] = float(d["dep_bad_absE"][idx].sum() / d["dep_absE"][idx].sum())
                r["lost_net"] = float(d["dep_bad_E"][idx].sum() / Ed[idx].sum())
            if s != "baseline":
                p = paired(S, ("", Eh, None), idx, rng)
                r["hadrons_rel"], r["hadrons_rel_err"] = p["rel"], p["rel_err"]
            rows.append(r)
    return rows


def fig1_energy(S, plt, outdir, rng):
    """Where the gun's energy goes: surviving partons + droplets (holes negative) = E_gun, stacked;
    markers: the wake hadrons' energy and the fluid's at its last stored frame."""
    sets = S.settings()
    pts = sorted(set(S.d["gun_pt"]))
    k_end = np.array([np.flatnonzero(np.isfinite(r))[-1] for r in S.d["dE"]])
    Eend = S.d["dE"][np.arange(S.n), k_end]
    Eh = S.d["w_tot"][:, 0, S.tot["E_all"]]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2), sharey=True)
    rows = []
    for ax, (sp, pt) in zip(axes, [(s_, p_) for s_ in ("q", "g") for p_ in pts]):
        x = np.arange(len(sets))
        for i, s in enumerate(sets):
            idx = S.sel(s, species=sp, pt=pt)
            ini = S.d["bal_E_ini"][idx].mean()
            vals = {}
            for key, v in (("bal_E_surv", S.d["bal_E_surv"]), ("bal_E_drop", S.d["bal_E_drop"]),
                           ("dE8", S.d["dE"][:, S.it8]), ("fluid_end", Eend), ("hadrons", Eh)):
                m, e = mean_err(S, v, idx, rng)
                vals[key] = (m / ini, e / ini)
                rows.append(dict(setting=s, species=sp, pt=float(pt), quantity=key, mean=float(m),
                                 err=float(e), E_ini=float(ini)))
            su, dr = vals["bal_E_surv"][0], vals["bal_E_drop"][0]
            ax.bar(i, su, 0.7, color="#9c9c9c", label="surviving partons (hadronize)" if i == 0 else None)
            ax.bar(i, dr, 0.7, bottom=su, color="#9dc8f7",
                   label="droplets, net (holes −): into the fluid" if i == 0 else None)
            ax.errorbar(i - 0.15, su + vals["hadrons"][0], yerr=vals["hadrons"][1], fmt="o", ms=4.5,
                        color="#257de0", capsize=0, label="+ the wake hadrons' energy" if i == 0 else None)
            ax.errorbar(i + 0.15, su + vals["fluid_end"][0], yerr=vals["fluid_end"][1], fmt="D", ms=4,
                        color="#f47230", capsize=0,
                        label="+ the fluid at its last frame (stored grid, ideal T^μν)" if i == 0 else None)
        ax.set_xticks(x, [LABELS[s] for s in sets], rotation=60, ha="right")
        ax.set_title(f"{'quark' if sp == 'q' else 'gluon'}, p_T {pt:g} GeV, y = 0")
        ax.axhline(1, color="#222222", lw=0.8, ls=":")
        ax.set_ylim(0, 1.12)
    axes[0].set_ylabel("fraction of the gun's energy")
    axes[0].legend(loc="lower left", fontsize=7, framealpha=0.9, frameon=True)
    clos = S.d["bal_E_surv"] + S.d["bal_E_drop"] - S.d["bal_E_double"] - S.d["bal_E_ini"]
    _suptitle(fig, "Fig. 1  Where the parton's energy goes (80 events per bar). Surviving partons + "
              "droplets (net, holes negative) = E_gun, closed to "
              f"{np.abs(clos).max():.0e} GeV in every event. Markers: surviving partons + the wake "
              "hadrons' energy (all hadrons, all η; ● should reach 1 if the fluid keeps the deposit), "
              "and + the fluid's energy at its last stored frame (◆; ideal part of T^μν on the stored "
              "grid, a few % low)", x=0.01, ha="left")
    fig.savefig(os.path.join(outdir, "fig1_energy.png"))
    plt.close(fig)
    return rows, float(np.abs(clos).max())


def fig2_dE_tau(S, plt, outdir, rng):
    sets = S.settings()
    tau = S.d["tau"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, sp in zip(axes, ("q", "g")):
        for s in sets:
            idx = S.sel(s, species=sp)
            ini = S.d["bal_E_ini"][idx].mean()
            m = np.nanmean(S.d["dE"][idx], axis=0) / ini
            c = np.nanmean(S.d["drop_cum"][idx], axis=0) / ini
            ax.plot(tau, m, color=COLORS[s], label=LABELS[s])
            ax.plot(tau, c, color=COLORS[s], ls="--", lw=1.0)
        ax.set_xlabel("τ [fm/c]")
        ax.set_title(f"{'quark' if sp == 'q' else 'gluon'}, y = 0, 20 and 40 GeV")
        ax.set_xlim(0.5, 10)
    axes[0].set_ylabel("ΔE / E_gun   (solid: fluid, dashed: droplets deposited)")
    axes[1].legend(fontsize=8, ncol=2)
    _suptitle(fig, "Fig. 2  The fluid's energy gain against τ (jet leg − background, whole grid)",
                 x=0.01, ha="left")
    fig.savefig(os.path.join(outdir, "fig2_dE_tau.png"))
    plt.close(fig)


def fig3_maps(S, plt, outdir, pt=40.0):
    sets = S.settings()
    taus = S.d["map_taus"]
    x = S.d["x"]
    ext = [x[0], x[-1], x[0], x[-1]]
    base = {}
    for s in sets:
        idx = S.sel(s, pt=pt)
        base[s] = np.nanmean(S.d["map"][idx], axis=0)            # (ntau, x', y')
    for diff in (False, True):
        fig, axes = plt.subplots(len(taus), len(sets), figsize=(2.0 * len(sets), 2.1 * len(taus)),
                                 sharex=True, sharey=True, squeeze=False)
        for j, t in enumerate(taus):
            ref = base["baseline"][j]
            vm = np.nanmax(np.abs(ref)) * (0.5 if diff else 1.0)
            for i, s in enumerate(sets):
                m = base[s][j] - (ref if diff else 0)
                ax = axes[j, i]
                im = ax.imshow(m.T, origin="lower", extent=ext, cmap=DIV, vmin=-vm, vmax=vm)
                ax.set_xlim(-6, 10)
                ax.set_ylim(-8, 8)
                ax.grid(False)
                if j == 0:
                    ax.set_title(LABELS[s] + (" − base" if diff and s != "baseline" else ""))
                if i == 0:
                    ax.set_ylabel(f"τ = {t:g}\ny′ [fm]")
                if j == len(taus) - 1:
                    ax.set_xlabel("x′ [fm]")
            fig.colorbar(im, ax=axes[j, :].tolist(), shrink=0.9, pad=0.01,
                         label="Δε·Δη [GeV/fm³]")
        what = "minus the baseline (scale ½ of the baseline's)" if diff else ""
        _suptitle(fig, f"Fig. 3{'b' if diff else 'a'}  The wake's energy density, |η_s|<0.5, "
                     f"p_T {pt:g} GeV, quarks and gluons, parton along +x′ {what}",
                     x=0.01, ha="left")
        fig.savefig(os.path.join(outdir, f"fig3{'b' if diff else 'a'}_maps.png"))
        plt.close(fig)


def paired_band(S, v, idx, rng, ratio=False):
    """Over events idx of one setting and their baseline partners: the mean of v (ev, ...)
    minus (or over) the baseline's, and its bootstrap error (whole jobs resampled, the pairs
    kept together)."""
    b = S.base_of[idx]
    ok = b >= 0
    idx, b = idx[ok], b[ok]

    def stat(i, j):
        return v[i].mean(0) / v[j].mean(0) if ratio else (v[i] - v[j]).mean(0)
    m = stat(idx, b)
    bs = [stat(idx[ii], b[ii]) for ii in boot_sets(S, idx, rng)]
    return m, np.std(bs, axis=0)


def _band(ax, x, m, e, color, step=False, **kw):
    ax.plot(x, m, color=color, drawstyle="steps-mid" if step else "default", **kw)
    ax.fill_between(x, m - e, m + e, color=color, alpha=0.25, lw=0, step="mid" if step else None)


ETA_VIEW = {"y0": (-2.0, 2.0), "y1p5": (-0.5, 3.5)}


def rebin_cells(v, centers, edges):
    """Sum per-cell values v (ev, ncell) into bins with the given edges (on cell boundaries),
    divided by the bin width: -> (ev, nbins)."""
    ib = np.searchsorted(edges, centers, side="right") - 1
    out = np.zeros(v.shape[:-1] + (len(edges) - 1,))
    for b in range(len(edges) - 1):
        out[..., b] = v[..., ib == b].sum(-1)
    return out / np.diff(edges)


def fig3_eta(S, plt, outdir, rng):
    ys = [y for y in ("y0", "y1p5") if (S.d["ygroup"] == y).any()]
    fig, axes = plt.subplots(2, len(ys), figsize=(5.8 * len(ys), 5.6), squeeze=False, sharex="col",
                             gridspec_kw=dict(height_ratios=(2, 1.2)))
    etas_cell = S.d["etas"]
    de = etas_cell[1] - etas_cell[0]
    k = list(S.d["prof_taus"]).index(8.0)
    for j, y in enumerate(ys):
        lo, hi = ETA_VIEW[y]
        if y == "y0":
            # two cells per bin, a bin centred on eta_s = 0 (the cells' centres are at +-de/2)
            edges = de * (2 * np.arange(-8, 9) - 1)
            etas = 0.5 * (edges[1:] + edges[:-1])
            v = rebin_cells(S.d["dE_eta"][:, k], etas_cell, edges)
        else:
            # no cell centre or edge at 1.5 on this grid (centres 1.406, 1.719): native cells
            etas, v = etas_cell, S.d["dE_eta"][:, k] / de
        base = v[S.sel("baseline", y=y)].mean(0)
        show = base > 0.05 * base.max()                    # the ratio where the wake is
        for s in S.settings(y):
            idx = S.sel(s, y=y)
            m, e = mean_err(S, v, idx, rng)
            axes[0, j].errorbar(etas, m, yerr=e, color=COLORS[s], label=LABELS[s], fmt="o-",
                                ms=2.5, lw=1.2, capsize=0, elinewidth=1.0)
            if s == "baseline":
                continue
            r, re = paired_band(S, v, idx, rng, ratio=True)
            r, re = np.where(show, r, np.nan), np.where(show, re, np.nan)
            _band(axes[1, j], etas, r, re, COLORS[s], marker="o", ms=2.5, lw=1.2)
        axes[0, j].set_title(f"y_gun = {0 if y == 'y0' else 1.5}")
        axes[0, j].axhline(0, color="#9c9c9c", lw=0.8)
        axes[1, j].axhline(1, color="#9c9c9c", lw=0.8)
        for ax in axes[:, j]:
            ax.axvline(0 if y == "y0" else 1.5, color="#9c9c9c", lw=0.8, ls=":")
            ax.set_xlim(lo, hi)
        axes[1, j].set_xlabel("η_s")
        if y == "y0":
            axes[1, j].set_ylim(0.4, 1.6)
        else:                                               # the lab frame moves the wake
            axes[1, j].set_yscale("log")
            axes[1, j].set_ylim(0.25, 4.0)
            axes[1, j].set_yticks([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
            axes[1, j].minorticks_off()
    axes[0, 0].set_ylabel("dΔE/dη_s at τ = 8 fm/c [GeV]")
    axes[1, 0].set_ylabel("setting / baseline (paired)")
    for ax in axes[0]:
        ax.legend(fontsize=7, loc="upper right")
    _suptitle(fig, "Fig. 3c  The wake's energy per unit η_s at τ = 8 fm/c (all events of each y group; "
                 "errors: bootstrap over jobs; ratio where the baseline > 5 % of its peak; y = 0 in bins of two cells, "
                 "one centred on η_s = 0; y = 1.5 in the grid's cells, none centred on 1.5)",
                 x=0.01, ha="left")
    fig.savefig(os.path.join(outdir, "fig3c_eta.png"))
    plt.close(fig)


def _centroid(v, x, idx):
    """Centroid in x of the mean over events idx of v (ev, nx), its positive part."""
    w = np.clip(np.nanmean(v[idx], axis=0), 0, None)
    return float((w * x).sum() / w.sum())


def fig3d_rapidity(S, plt, outdir, rng, y="y1p5"):
    """Where the wake is in eta_s (energy centroid) and where it goes (momentum rapidity
    atanh(sum P_z / sum E)) against tau, and the hadrons' eta centroid, per frame."""
    if "eta_cen" not in S.d or len(S.settings(y)) < 2:
        print("fig3d: no eta_cen (rerun scan_summary.py --parts hydro) or no frames: skipped")
        return None
    yg = 1.5 if y == "y1p5" else 0.0
    tau = S.d["tau"]
    sets = S.settings(y)
    ee = S.d["eta_edges"]
    ce = 0.5 * (ee[1:] + ee[:-1])
    hw = np.abs(ce) < 2.5
    H = S.d["w_deta"][:, 0][:, hw]
    xh = ce[hw]
    tau_h = float(np.nanmax(tau[np.isfinite(np.nanmean(S.d["eta_cen"][S.sel("baseline", y=y)],
                                                       axis=0))])) + 0.6
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True,
                             gridspec_kw=dict(height_ratios=(1.6, 1.2)))
    out = {}

    def series(idx):
        cen = S.d["eta_cen"][idx]
        E, P = S.d["dE_wide"][idx], S.d["dPz_wide"][idx]
        ok = np.isfinite(cen).mean(0) > 0.5          # at least half the events have a wake by then
        with np.errstate(all="ignore"):
            yr = np.arctanh(np.nansum(P, 0) / np.nansum(E, 0))
        return np.where(ok, np.nanmean(cen, 0), np.nan), np.where(ok, yr, np.nan), ok

    for s in sets:
        idx = S.sel(s, y=y)
        cen, yr, ok = series(idx)
        bs = [series(idx[ii])[:2] for ii in boot_sets(S, idx, rng)]
        ec = np.nanstd([b[0] for b in bs], 0)
        ey = np.nanstd([b[1] for b in bs], 0)
        hc = _centroid(H, xh, idx)
        he = float(np.std([_centroid(H, xh, idx[ii]) for ii in boot_sets(S, idx, rng)]))
        for j, (m, e) in enumerate(((cen - yg, ec), (yr - yg, ey))):
            _band(axes[0, j], tau, m, e, COLORS[s], label=LABELS[s])
            axes[0, j].errorbar([tau_h], [hc], yerr=[he], color=COLORS[s], fmt="D", ms=5, capsize=0)
        out[s] = dict(tau=tau.tolist(), eta_centroid=(cen - yg).tolist(),
                      momentum_rapidity=(yr - yg).tolist(), hadron_centroid=hc, hadron_err=he)
        if s == "baseline":
            continue
        b = S.base_of[idx]

        def pdiff(ii):
            a1, b1 = series(idx[ii]), series(b[ii])
            return a1[0] - b1[0], a1[1] - b1[1], _centroid(H, xh, idx[ii]) - _centroid(H, xh, b[ii])
        allidx = np.arange(len(idx))
        dc, dy, dh = pdiff(allidx)
        bs = [pdiff(ii) for ii in boot_sets(S, idx, rng)]
        for j, (m, k) in enumerate(((dc, 0), (dy, 1))):
            _band(axes[1, j], tau, m, np.nanstd([q[k] for q in bs], 0), COLORS[s])
            axes[1, j].errorbar([tau_h], [dh], yerr=[np.std([q[2] for q in bs])], color=COLORS[s],
                                fmt="D", ms=5, capsize=0)
        out[s].update(d_eta_centroid=dc.tolist(), d_momentum_rapidity=dy.tolist(),
                      d_hadron_centroid=float(dh), d_hadron_err=float(np.std([q[2] for q in bs])))
    for j, t in enumerate(("energy centroid in η_s − y_gun (where the wake is)",
                           "momentum rapidity atanh(ΣP_z/ΣE) − y_gun (where it goes)")):
        axes[0, j].set_title(t, fontsize=9)
        axes[1, j].set_xlabel("τ [fm/c]   (◆ at the right: the hadrons' η centroid − y_gun)")
        for r in (0, 1):
            axes[r, j].axhline(0, color="#9c9c9c", lw=0.8)
            axes[r, j].axvline(tau_h - 0.6, color="#9c9c9c", lw=0.8, ls=":")
    axes[0, 0].set_ylabel("⟨η_s⟩_E − y_gun  (wake, |η_s − y_gun| < 2.5)")
    axes[0, 1].set_ylabel("atanh(ΣP_z / ΣE) − y_gun")
    axes[1, 0].set_ylabel("frame − bjorken (paired)")
    axes[1, 1].set_ylabel("frame − bjorken (paired)")
    axes[0, 0].legend(fontsize=8)
    _suptitle(fig, f"Fig. 3d  The wake in η_s and in rapidity against τ, y_gun = {yg:g}, all partons: "
              "its energy centroid and its momentum rapidity in the hydro (jet leg − background, "
              "|η_s − y_gun| < 2.5), and (◆) the charged wake hadrons' η centroid (|Δη| < 2.5); "
              "errors: bootstrap over jobs", x=0.01, ha="left")
    fig.savefig(os.path.join(outdir, "fig3d_rapidity.png"))
    plt.close(fig)
    return out


def dphi_coarse(v, edges):
    """Merge pairs of the stored dphi bins (48 of pi/24 from -pi/2) into 24 of pi/12, shifted by one
    fine bin (dphi is periodic) so that a bin is centred on 0 and one on pi: -> (v (.., n // 2) as
    sums, centres, widths)."""
    n = v.shape[-1]
    if n % 2:
        raise ValueError("dphi_coarse needs an even number of bins")
    r = np.roll(v, 1, axis=-1)                                 # r[k] = v[k - 1]
    c = r.reshape(v.shape[:-1] + (n // 2, 2)).sum(-1)
    w = 2 * (edges[1] - edges[0])
    centres = edges[0] + w * np.arange(n // 2)
    return c, centres, np.full(n // 2, w)


def fig4_dphi(S, plt, outdir, rng):
    sets = S.settings()
    ed = S.d["dphi_edges"]
    wdphi, c, w = dphi_coarse(S.d["w_dphi"][:, 0], ed)          # 24 bins of pi/12, one at 0
    wdphi_pt, _, _ = dphi_coarse(S.d["w_dphi_pt"][:, 0], ed)
    pte = S.d["ptw_edges"]
    npt = len(pte) - 1
    ee = S.d["eta_edges"]
    ce = 0.5 * (ee[1:] + ee[:-1])
    fig, axes = plt.subplots(2, npt + 2, figsize=(3.1 * (npt + 2), 5.6), sharex="col",
                             gridspec_kw=dict(height_ratios=(2, 1.2)))
    for j in range(npt + 2):
        x = c
        if j < npt:
            v = wdphi[:, j] / w
            ylab, ylab_d = "(1/N_ev) dN_ch/dΔφ [rad⁻¹]", "setting − baseline [rad⁻¹]"
            title = (f"{pte[j]:g} < p_T < {pte[j + 1]:g} GeV: dN/dΔφ" if pte[j + 1] < 19
                     else f"p_T > {pte[j]:g} GeV: dN/dΔφ")
        elif j == npt:
            v = wdphi_pt / w
            ylab, ylab_d = "(1/N_ev) dΣp_T/dΔφ [GeV rad⁻¹]", "setting − baseline [GeV rad⁻¹]"
            title = "all p_T: dΣp_T/dΔφ"
        else:
            v = S.d["w_deta"][:, 0] / np.diff(ee)
            x = ce
            ylab, ylab_d = "(1/N_ev) dN_ch/dΔη", "setting − baseline"
            title = "all p_T, all Δφ, all η: dN/dΔη"
        for s in sets:
            idx = S.sel(s)
            m, e = mean_err(S, v, idx, rng)
            axes[0, j].errorbar(x, m, yerr=e, color=COLORS[s], label=LABELS[s], fmt="o-", ms=2.5,
                                lw=1.1, capsize=0, elinewidth=0.9)
            if s == "baseline":
                continue
            dm, de = paired_band(S, v, idx, rng)
            _band(axes[1, j], x, dm, de, COLORS[s], step=True)
        axes[0, j].set_title(title, fontsize=8.5)
        axes[0, j].set_ylabel(ylab, fontsize=8)
        axes[1, j].set_ylabel(ylab_d, fontsize=8)
        axes[0, j].axhline(0, color="#9c9c9c", lw=0.8)
        axes[1, j].axhline(0, color="#9c9c9c", lw=0.8)
        axes[1, j].set_xlabel("Δη = η − y_gun" if j == npt + 1 else "Δφ to the parton")
    axes[0, -1].set_xlim(-4, 4)
    axes[0, npt].legend(fontsize=7)
    _suptitle(fig, "Fig. 4  Charged wake hadrons at |η − y| < 1 against Δφ, and against Δη (last "
                 "column), y = 0, all partons (320 events per setting; Δφ bins of π/12, one centred on the parton; "
                 "errors: bootstrap over jobs)",
                 x=0.01, ha="left")
    fig.savefig(os.path.join(outdir, "fig4_dphi.png"))
    plt.close(fig)


SPEC_TITLES = {"pi": "π⁺ + π⁻", "K": "K⁺ + K⁻", "p": "p + p̄"}


def fig4_spectra(S, plt, outdir, rng):
    """The wake's identified spectra (sampled, after decays) at |y - y_gun| < 1, per y group."""
    e = S.d["pt_edges"]
    c = 0.5 * (e[1:] + e[:-1])
    names = list(S.d["species_names"])
    out = {}
    for y, tag in (("y0", "b"), ("y1p5", "c")):
        sets = S.settings(y)
        if len(sets) < 2:
            continue
        fig, axes = plt.subplots(2, len(names), figsize=(4.3 * len(names), 6.0), sharex=True,
                                 gridspec_kw=dict(height_ratios=(1.7, 1.2)))
        for k, n in enumerate(names):
            v = S.d["w_spec"][:, 0, k] / np.diff(e) / 2.0          # dN/(dy dpT), |y - y_gun| < 1
            bidx = S.sel("baseline", y=y)
            base, base_e = mean_err(S, v, bidx, rng)
            show = base > 2 * base_e                                # the wake is resolved there
            floor = 3e-5 * base.max()
            # the bulk alone (bulk_bg: no jet, no deposit) of the same events, scaled to the
            # baseline wake's yield: a shape to compare with
            bulk = (S.d["b_spec"][:, 0, k] / np.diff(e) / 2.0)[bidx].mean(0)
            scale = (base * np.diff(e)).sum() / (bulk * np.diff(e)).sum()
            axes[0, k].plot(c, bulk * scale, color="#9c9c9c", ls="--", lw=1.2, zorder=0,
                            label=f"bulk, no jet (×{scale:.1e})")
            for i, s in enumerate(sets):
                idx = S.sel(s, y=y)
                m, er = mean_err(S, v, idx, rng)
                dx = (i - (len(sets) - 1) / 2) * 0.012 * c           # a small offset per setting
                pos = m > floor                                      # the wake is ~0 there
                axes[0, k].errorbar((c + dx)[pos], m[pos], yerr=er[pos], color=COLORS[s],
                                    label=LABELS[s], fmt="o-", ms=3, lw=1.1, capsize=0,
                                    elinewidth=0.9)
                if s == "baseline":
                    continue
                r, re = paired_band(S, v, idx, rng, ratio=True)
                out[f"{s}|{y}|{n}"] = dict(ratio=r.tolist(), err=re.tolist())
                ok = show & (re < 0.25)                            # and the ratio itself resolved
                r, re = np.where(ok, r, np.nan), np.where(ok, re, np.nan)
                _band(axes[1, k], c, r, re, COLORS[s], marker="o", ms=3, lw=1.1)
            axes[0, k].set_yscale("log")
            axes[0, k].set_ylim(floor, 3 * base.max())
            axes[0, k].set_title(f"{SPEC_TITLES.get(n, n)}: wake")
            axes[0, k].set_ylabel("(1/N_ev) dN/(dy dp_T) [GeV⁻¹]")
            axes[1, k].axhline(1, color="#9c9c9c", lw=0.8)
            axes[1, k].set_ylim(0.5, 1.5)
            axes[1, k].set_xlabel("p_T [GeV]")
        axes[1, 0].set_ylabel("setting / baseline (paired)")
        axes[0, -1].legend(fontsize=7)
        yl = "0" if y == "y0" else "1.5"
        _suptitle(fig, f"Fig. 4{tag}  Identified wake hadrons (jet − bg, sampled, after decays) at "
                     f"|y − y_gun| < 1, y_gun = {yl}, all partons; dashed: the bulk alone (no jet, "
                     f"no deposit) scaled to the baseline wake's yield; errors: bootstrap over jobs;"
                     f"\nratio where the baseline wake is > 2σ and the ratio's error < 0.25",
                     x=0.01, ha="left")
        fig.savefig(os.path.join(outdir, f"fig4{tag}_spectra.png"))
        plt.close(fig)
    out["pt_edges"] = e.tolist()
    return out


def _binned_ratio(S, num, den, idx, rng):
    """sum(num[idx]) / sum(den[idx]) per bin (num, den (ev, bins)) and its bootstrap error."""
    with np.errstate(all="ignore"):
        m = num[idx].sum(0) / den[idx].sum(0)
        bs = [num[idx[ii]].sum(0) / den[idx[ii]].sum(0) for ii in boot_sets(S, idx, rng)]
    return m, np.std(bs, axis=0)


def fig4_ratios(S, plt, outdir, rng):
    """p/pi and K/pi against pT: the wake (jet - bg, every setting) against the bulk alone."""
    e = S.d["pt_edges"]
    c = 0.5 * (e[1:] + e[:-1])
    names = list(S.d["species_names"])
    ipi = names.index("pi")
    pairs = [(names.index("p"), "p/π  (p + p̄)/(π⁺ + π⁻)"), (names.index("K"), "K/π  (K⁺ + K⁻)/(π⁺ + π⁻)")]
    ys = [y for y in ("y0", "y1p5") if len(S.settings(y)) > 1]
    if not ys:
        return {}
    fig, axes = plt.subplots(len(ys), 2, figsize=(11, 4.0 * len(ys)), squeeze=False)
    out = {}
    for r, y in enumerate(ys):
        sets = S.settings(y)
        for j, (k, title) in enumerate(pairs):
            ax = axes[r, j]
            bm, be = _binned_ratio(S, S.d["b_spec"][:, 0, k], S.d["b_spec"][:, 0, ipi],
                                   S.sel("baseline", y=y), rng)
            ax.plot(c, bm, color="#9c9c9c", ls="--", lw=1.6, label="bulk, no jet", zorder=0)
            ax.fill_between(c, bm - be, bm + be, color="#9c9c9c", alpha=0.25, lw=0)
            out[f"bulk|{y}|{names[k]}/pi"] = dict(ratio=bm.tolist(), err=be.tolist())
            top = np.nan
            for i, s in enumerate(sets):
                idx = S.sel(s, y=y)
                m, er = _binned_ratio(S, S.d["w_spec"][:, 0, k], S.d["w_spec"][:, 0, ipi], idx, rng)
                out[f"{s}|{y}|{names[k]}/pi"] = dict(ratio=m.tolist(), err=er.tolist())
                ok = (m > 0) & (er < 0.3 * m) & (c < 4.0)           # resolved: the wake is positive
                dx = (i - (len(sets) - 1) / 2) * 0.03
                ax.errorbar((c + dx)[ok], m[ok], yerr=er[ok], color=COLORS[s], fmt="o-", ms=3,
                            lw=1.1 if s != "baseline" else 1.8, capsize=0, elinewidth=0.9,
                            label=LABELS[s])
                if ok.any():
                    top = np.nanmax([top, float(np.max((m + er)[ok]))])
            ax.set_title(f"{title}, y_gun = {0 if y == 'y0' else 1.5}", fontsize=9)
            ax.set_xlim(0, 4.0)                    # the bulk above 3 GeV may run off the top
            lim = [v for v in (top, *bm[c < 3.0]) if np.isfinite(v)]
            if lim:
                ax.set_ylim(0, 1.25 * max(lim))
            ax.set_xlabel("p_T [GeV]")
        axes[r, 0].set_ylabel("p/π")
        axes[r, 1].set_ylabel("K/π")
    axes[0, 1].legend(fontsize=7, ncol=2)
    if len(ys) > 1:
        axes[1, 1].legend(fontsize=7)
    _suptitle(fig, "Fig. 4d  p/π and K/π against p_T at |y − y_gun| < 1: the wake (jet − bg, sampled, "
              "after decays; every setting) against the bulk alone (no jet, no deposit; dashed: pure hydro, "
              "no hard component, so its pion tail is steep and p/π exceeds 1 above ~1.8 GeV); "
              "ratio of sums over events per bin; errors: bootstrap over jobs; points where the "
              "ratio is positive and its error < 30 %", x=0.01, ha="left")
    fig.savefig(os.path.join(outdir, "fig4d_ratios.png"))
    plt.close(fig)
    return out


def multiplicity(S, rng):
    """The wake's charged multiplicity per event (jet - bg) at |eta - y| < 1 and over all eta
    (|eta - y| < 5), and the fragments' at |eta - y| < 1: by parton (every setting and y group)
    and by setting (all partons), with the paired change to the baseline.  For tables."""
    d = S.d
    n1 = d["w_tot"][:, 0, S.tot["N_ch"]]
    nall = d["w_deta"][:, 0].sum(-1)
    nf = d["f_tot"][:, 0, S.tot["N_ch"]]
    pts = sorted(set(d["gun_pt"]))
    rows_parton, rows_setting = [], []
    for y in ("y0", "y1p5"):
        for s in S.settings(y):
            for sp in ("q", "g"):
                for pt in pts:
                    idx = S.sel(s, y=y, species=sp, pt=pt)
                    r = dict(setting=s, y=y, parton=QG[sp][0], pt=float(pt), events=int(len(idx)))
                    for key, v in (("wake_eta1", n1), ("wake_all", nall), ("frag_eta1", nf)):
                        m, e = mean_err(S, v[:, None], idx, rng)
                        r[key], r[key + "_err"] = float(m[0]), float(e[0])
                    rows_parton.append(r)
            idx = S.sel(s, y=y)
            r = dict(setting=s, y=y, events=int(len(idx)))
            for key, v in (("wake_eta1", n1), ("wake_all", nall)):
                m, e = mean_err(S, v[:, None], idx, rng)
                r[key], r[key + "_err"] = float(m[0]), float(e[0])
                if s != "baseline":
                    p = paired(S, ("", v, None), idx, rng)
                    r[key + "_rel"], r[key + "_rel_err"] = p["rel"], p["rel_err"]
            rows_setting.append(r)
    return {"by_parton": rows_parton, "by_setting": rows_setting}


def mean_pt(S, rng):
    """<pT> = sum pT / N over the selected events (exact sums, not bins): the wake's charged
    hadrons at |eta - y| < 1 and pi, K, p at |y - y_gun| < 1 (sampled, after decays), its direct
    pi+, K+, p (smooth Cooper-Frye, if there), and the bulk alone (no jet, no deposit) of the same
    events; by setting (all partons, with the paired change of the wake's <pT>) and by parton."""
    d = S.d
    names = list(d["species_names"])
    wt, bt = d["w_tot"][:, 0], d["b_tot"][:, 0]
    cols = {"wake ch": (wt[:, S.tot["sumpt_ch"]], wt[:, S.tot["N_ch"]]),
            "bulk ch": (bt[:, S.tot["sumpt_ch"]], bt[:, S.tot["N_ch"]])}
    for k, n in enumerate(names):
        cols[f"wake {n}"] = (d["w_sp"][:, 0, k, 1], d["w_sp"][:, 0, k, 0])
        cols[f"bulk {n}"] = (d["b_sp"][:, 0, k, 1], d["b_sp"][:, 0, k, 0])
    if "cf_spec" in d:
        pt = d["pt_cf"]
        N = np.trapezoid(d["cf_spec"] * pt, pt, axis=-1)
        P = np.trapezoid(d["cf_spec"] * pt * pt, pt, axis=-1)
        for k, n in enumerate(names):
            cols[f"direct {n} (CF)"] = (P[:, k], N[:, k])

    def row(idx, base=False, **meta):
        r = dict(meta, events=int(len(idx)))
        for c, (num, den) in cols.items():
            m, e = _ratio_of_sums(S, num, den, idx, rng)
            r[c], r[c + "_err"] = float(m), float(e)
            if not base and c.startswith(("wake", "direct")):
                p = paired(S, ("", (num, den), "ratio"), idx, rng)
                r[c + "_rel"], r[c + "_rel_err"] = p["rel"], p["rel_err"]
        return r

    by_setting = [row(S.sel(s, y=y), base=(s == "baseline"), setting=s, y=y)
                  for y in ("y0", "y1p5") for s in S.settings(y)]
    pts = sorted(set(d["gun_pt"]))
    by_parton = [row(S.sel("baseline", y=y, species=sp, pt=pt), base=True, setting="baseline", y=y,
                     parton=QG[sp][0], pt=float(pt))
                 for y in ("y0", "y1p5") if len(S.settings(y)) for sp in ("q", "g") for pt in pts]
    return {"columns": list(cols), "by_setting": by_setting, "by_parton": by_parton}


def fig4_deta(S, plt, outdir, rng):
    """The wake's charged dN/d(eta - y_gun) at y = 0 (every setting) and y = 1.5 (the frames)."""
    ee = S.d["eta_edges"]
    ce = 0.5 * (ee[1:] + ee[:-1])
    v = S.d["w_deta"][:, 0] / np.diff(ee)
    ys = [y for y in ("y0", "y1p5") if len(S.settings(y)) > 1]
    if not ys:
        return
    fig, axes = plt.subplots(2, len(ys), figsize=(5.8 * len(ys), 5.8), squeeze=False, sharex=True,
                             gridspec_kw=dict(height_ratios=(2, 1.2)))
    b0, b0e = mean_err(S, v, S.sel("baseline", y="y0"), rng)
    for j, y in enumerate(ys):
        base = v[S.sel("baseline", y=y)].mean(0)
        show = base > 0.05 * base.max()
        if y != "y0":
            axes[0, j].plot(ce, b0, color="#9c9c9c", ls="--", lw=1.4, label="baseline, y = 0", zorder=0)
        for s in S.settings(y):
            idx = S.sel(s, y=y)
            m, e = mean_err(S, v, idx, rng)
            axes[0, j].errorbar(ce, m, yerr=e, color=COLORS[s], label=LABELS[s], fmt="o-", ms=3,
                                lw=1.2, capsize=0, elinewidth=0.9)
            if s == "baseline":
                continue
            r, re = paired_band(S, v, idx, rng, ratio=True)
            ok = show & (re < 0.25)
            _band(axes[1, j], ce, np.where(ok, r, np.nan), np.where(ok, re, np.nan), COLORS[s],
                  marker="o", ms=3, lw=1.2)
        axes[0, j].set_title(f"y_gun = {0 if y == 'y0' else 1.5}", fontsize=9)
        axes[0, j].axhline(0, color="#9c9c9c", lw=0.8)
        axes[1, j].axhline(1, color="#9c9c9c", lw=0.8)
        axes[1, j].set_ylim(0.5, 1.5)
        axes[1, j].set_xlabel("Δη = η − y_gun")
        axes[0, j].set_xlim(-3, 3)
        axes[0, j].legend(fontsize=7, loc="upper left")
    axes[0, 0].set_ylabel("(1/N_ev) dN_ch/dΔη  (wake)")
    axes[1, 0].set_ylabel("setting / baseline (paired)")
    _suptitle(fig, "Fig. 4e  Charged wake hadrons (jet − bg, sampled, after decays) against Δη = η − "
              "y_gun, all p_T and Δφ, all partons; bins of 0.25, one centred on the parton; errors: "
              "bootstrap over jobs; ratio where the baseline > 5 % of its peak and the ratio's error < 0.25",
              x=0.01, ha="left")
    fig.savefig(os.path.join(outdir, "fig4e_deta.png"))
    plt.close(fig)


FIG5_OBS = ("E_drop", "dE8", "dEwin8", "dPpar8", "N_ch", "sumpt_ch", "sumpt_near",
            "sumpt_away", "cone0.4", "cone1", "mean_pt", "p_over_pi", "frag_cone0.4")


def fig5_summary(S, plt, outdir, rng):
    O = observables(S)
    rows = [(s, "y0") for s in S.settings("y0") if s != "baseline"]
    rows += [(s, "y1p5") for s in S.settings("y1p5") if s != "baseline"]
    res = {}
    fig, axes = plt.subplots(1, len(FIG5_OBS), figsize=(1.55 * len(FIG5_OBS), 0.42 * len(rows) + 1.4),
                             sharey=True)
    for j, o in enumerate(FIG5_OBS):
        ax = axes[j]
        for i, (s, y) in enumerate(rows):
            r = paired(S, O[o], S.sel(s, y=y), rng)
            res[f"{s}|{y}|{o}"] = r
            z = abs(r["diff"]) / r["err"] if r["err"] > 0 else 0.0
            ax.errorbar(r["rel"], i, xerr=r["rel_err"], fmt="o", ms=4.5, color=COLORS[s],
                        mfc=COLORS[s] if z >= 3 else "white", lw=1.0, capsize=0)
        ax.axvline(0, color="#9c9c9c", lw=0.8)
        ax.set_title(O[o][0], fontsize=7.5, rotation=30, ha="left", loc="left")
        ax.set_xlabel("Δ [%]", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_yticks(range(len(rows)), [f"{LABELS[s]}  ({'y=0' if y == 'y0' else 'y=1.5'})"
                                          for s, y in rows])
    axes[0].invert_yaxis()
    _suptitle(fig, "Fig. 5  Each setting against the baseline, paired event by event "
                 "(filled: ≥ 3σ; errors: bootstrap over jobs)", x=0.01, ha="left")
    fig.savefig(os.path.join(outdir, "fig5_summary.png"))
    plt.close(fig)
    return res


FIG6_OBS = ("dE8", "sumpt_near", "sumpt_away", "cone0.4")


def fig6_splits(S, plt, outdir, rng):
    O = observables(S)
    pts = sorted(set(S.d["gun_pt"]))
    splits = [("quark", dict(species="q")), ("gluon", dict(species="g")),
              (f"{pts[0]:g} GeV", dict(pt=pts[0])), (f"{pts[-1]:g} GeV", dict(pt=pts[-1])),
              ("in plane", dict(in_plane=True)), ("out of plane", dict(in_plane=False))]
    sets = [s for s in S.settings() if s != "baseline"]
    res = {}
    fig, axes = plt.subplots(1, len(FIG6_OBS), figsize=(3.3 * len(FIG6_OBS), 0.36 * len(sets) * 2 + 2.5),
                             sharey=True)
    ylab = []
    for j, o in enumerate(FIG6_OBS):
        ax = axes[j]
        pos = 0
        for s in sets:
            for k, (name, kw) in enumerate(splits):
                r = paired(S, O[o], S.sel(s, **kw), rng)
                res[f"{s}|{name}|{o}"] = r
                z = abs(r["diff"]) / r["err"] if r["err"] > 0 else 0.0
                ax.errorbar(r["rel"], pos, xerr=r["rel_err"], fmt="os^vDd"[k], ms=4,
                            color=COLORS[s], mfc=COLORS[s] if z >= 3 else "white", lw=0.9)
                if j == 0:
                    ylab.append(f"{LABELS[s]}: {name}")
                pos += 1
            pos += 0.6
            if j == 0:
                ylab.append(None)
        ax.axvline(0, color="#9c9c9c", lw=0.8)
        ax.set_title(O[o][0])
        ax.set_xlabel("Δ to baseline [%]")
    ticks, labels, pos = [], [], 0
    for lab in ylab:
        if lab is None:
            pos += 0.6
            continue
        ticks.append(pos)
        labels.append(lab)
        pos += 1
    axes[0].set_yticks(ticks, labels, fontsize=6.5)
    axes[0].invert_yaxis()
    _suptitle(fig, "Fig. 6  Splits: quark / gluon, 20 / 40 GeV, in / out of plane (y = 0; "
                 "filled ≥ 3σ)", x=0.01, ha="left")
    fig.savefig(os.path.join(outdir, "fig6_splits.png"))
    plt.close(fig)
    return res


def fig7_eth_jet(S, plt, outdir, rng):
    sets = [s for s in ("baseline", "e_threshold_1p0", "e_threshold_3p0") if s in S.settings()]
    ed = S.d["ptf_edges"]
    c = 0.5 * (ed[1:] + ed[:-1])
    cones = S.d["cones"]
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.9))
    parts = (("fragments", S.d["f_tot"][:, 0]), ("wake", S.d["w_tot"][:, 0]),
             ("fragments + wake", S.d["f_tot"][:, 0] + S.d["w_tot"][:, 0]))
    for s in sets:
        idx = S.sel(s, pt=40.0)
        m, e = mean_err(S, S.d["f_spec"][:, 0] / np.diff(ed), idx, rng)
        axes[0].errorbar(c, m, yerr=e, color=COLORS[s], label=LABELS[s], fmt="o-", ms=3)
        for k, (what, arr) in enumerate(parts):
            v = np.stack([arr[:, S.tot[f"cone{r:g}"]] for r in cones], axis=1)
            m, e = mean_err(S, v, idx, rng)
            axes[1 + k].errorbar(cones, m, yerr=e, color=COLORS[s], fmt="o-", ms=3,
                                 label=LABELS[s])
            axes[1 + k].set_title(f"charged p_T within R of the parton: {what}", fontsize=8.5)
            axes[1 + k].set_xlabel("R")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("p_T [GeV]")
    axes[0].set_title("charged fragments in R < 0.4", fontsize=8.5)
    axes[0].set_ylabel("(1/N_ev) dN_ch/dp_T [GeV⁻¹]")
    for ax in axes[1:]:
        ax.set_ylabel("(1/N_ev) Σp_T^ch (< R) [GeV]")
    axes[0].legend(fontsize=8)
    _suptitle(fig, "Fig. 7  e_threshold: the jet (40 GeV partons, y = 0, quarks and gluons; the wake: "
                 "jet − bg, sampled; errors: bootstrap over jobs)", x=0.01, ha="left")
    fig.savefig(os.path.join(outdir, "fig7_eth_jet.png"))
    plt.close(fig)


def _ratio_of_sums(S, num, den, idx, rng):
    """sum(num[idx]) / sum(den[idx]) (num (ev, ...), den (ev,)) and its bootstrap error."""
    m = num[idx].sum(0) / den[idx].sum()
    bs = [num[idx[ii]].sum(0) / den[idx[ii]].sum() for ii in boot_sets(S, idx, rng)]
    return m, np.std(bs, axis=0)


QG = {"q": ("quark", "#257de0"), "g": ("gluon", "#f47230")}
# fig9's y labels: per event and per GeV deposited, for dSum pT/dphi, dN/deta, the pion spectrum
YL9 = (("dΣp_T/dΔφ [GeV rad⁻¹]", "dΣp_T/dΔφ [rad⁻¹]"), ("dN_ch/dΔη", "dN_ch/dΔη [GeV⁻¹]"),
       ("dN_π±/(dy dp_T) [GeV⁻¹]", "dN_π±/(dy dp_T) [GeV⁻²]"))


def fig9_qg(S, plt, outdir, rng, setting="baseline", tag=""):
    """Quark against gluon wakes (one setting, y = 0), per event and per GeV deposited."""
    pts = sorted(set(S.d["gun_pt"]))
    ls = {pts[0]: "--", pts[-1]: "-"}
    wdphi_pt, cphi, w = dphi_coarse(S.d["w_dphi_pt"][:, 0], S.d["dphi_edges"])
    ee = S.d["eta_edges"]
    ceta = 0.5 * (ee[1:] + ee[:-1])
    pe = S.d["pt_edges"]
    cpt = 0.5 * (pe[1:] + pe[:-1])
    dists = (("wake dΣp_T/dΔφ [GeV]", cphi, wdphi_pt / w, "Δφ to the parton", False),
             ("wake dN/dΔη (charged)", ceta, S.d["w_deta"][:, 0] / np.diff(ee), "Δη = η − y_gun",
              False),
             ("wake π± dN/(dy dp_T) [GeV⁻¹]", cpt, S.d["w_spec"][:, 0, 0] / np.diff(pe) / 2.0,
              "p_T [GeV]", True))
    Ed = S.d["bal_E_drop"]
    bars = (("droplets", Ed), ("fluid ΔE, τ=8", S.d["dE"][:, S.it8]),
            ("wake Σp_T ch, |η−y|<1", S.d["w_tot"][:, 0, S.tot["sumpt_ch"]]),
            ("wake p_T, R<1", S.d["w_tot"][:, 0, S.tot["cone1"]]))
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.4))
    res = {}
    for sp, (name, col) in QG.items():
        for pt in pts:
            idx = S.sel(setting, species=sp, pt=pt)
            lab = f"{name}, {pt:g} GeV"
            for j, (title, x, v, xl, logy) in enumerate(dists):
                m, e = mean_err(S, v, idx, rng)
                mn, en = _ratio_of_sums(S, v, Ed, idx, rng)
                for row, (mm, ee_) in enumerate(((m, e), (mn, en))):
                    ax = axes[row, j]
                    pos = (mm > 0) if logy else np.ones(len(mm), bool)
                    ax.errorbar(x[pos], mm[pos], yerr=ee_[pos], color=col, ls=ls[pt], fmt="o",
                                ms=2.5, lw=1.2, capsize=0, elinewidth=0.9, label=lab)
                    ax.plot(x[pos], mm[pos], color=col, ls=ls[pt], lw=1.2)
                    if logy:
                        ax.set_yscale("log")
                    ax.set_xlabel(xl)
                axes[0, j].set_title(title.split(" [")[0] + ", per event", fontsize=8.5)
                axes[1, j].set_title(title.split(" [")[0] + ", per GeV deposited", fontsize=8.5)
                axes[0, j].set_ylabel("(1/N_ev) " + YL9[j][0], fontsize=8)
                axes[1, j].set_ylabel("(1/E_drop) " + YL9[j][1], fontsize=8)
            vals = []
            for k, (bn, v) in enumerate(bars):
                m, e = mean_err(S, v, idx, rng)
                mn, en = _ratio_of_sums(S, v, Ed, idx, rng)
                vals.append((m, e, mn, en))
                res[f"{sp}|{pt:g}|{bn}"] = dict(mean=float(m), err=float(e), per_GeV=float(mn),
                                               per_GeV_err=float(en))
            off = (0 if sp == "q" else 2) + (0 if pt == pts[0] else 1)
            xb = np.arange(len(bars)) + (off - 1.5) * 0.2
            for row in (0, 1):
                axes[row, 3].bar(xb, [v[2 * row] for v in vals], 0.18,
                                 yerr=[v[2 * row + 1] for v in vals], color=col,
                                 alpha=1.0 if pt == pts[-1] else 0.45, label=lab,
                                 error_kw=dict(lw=0.8))
    for row in (0, 1):
        axes[row, 3].set_xticks(range(len(bars)), [b for b, _ in bars], rotation=20, ha="right",
                                fontsize=7.5)
        for j in range(3):
            axes[row, j].axhline(0, color="#9c9c9c", lw=0.8)
    axes[0, 3].set_title("per event", fontsize=8.5)
    axes[1, 3].set_title("per GeV deposited (droplets ≡ 1)", fontsize=8.5)
    axes[0, 3].set_ylabel("(1/N_ev) E or Σp_T [GeV]", fontsize=8)
    axes[1, 3].set_ylabel("per GeV of droplet energy", fontsize=8)
    for row in (0, 1):
        axes[row, 1].set_xlim(-4, 4)
    axes[0, 0].legend(fontsize=7)
    axes[0, 3].legend(fontsize=7)
    _suptitle(fig, f"Fig. 9{tag}  Quark against gluon wakes ({LABELS[setting]}, y = 0, 80 events per curve; dashed "
                 "20 GeV, solid 40 GeV; per GeV deposited = sum over events / sum of droplet "
                 "energy; errors: bootstrap over jobs)", x=0.01, ha="left")
    fig.savefig(os.path.join(outdir, f"fig9{tag}_qg.png"))
    plt.close(fig)
    return res


def _cf_obs(S):
    """Per-event wake yields and <pT> of the smooth Cooper-Frye spectra, and the sampled
    hadrons' yields at |y - y_gun| < 1."""
    pt = S.d["pt_cf"]
    spec = S.d["cf_spec"]                                   # (ev, 3, npt) dN/(dy pT dpT)
    N = np.trapezoid(spec * pt, pt, axis=-1)
    P = np.trapezoid(spec * pt * pt, pt, axis=-1)
    O = {}
    for k, name in enumerate(S.d["species_names"]):
        O[f"cf_N_{name}"] = (f"CF {name} dN/dy", N[:, k], None)
        O[f"cf_mpt_{name}"] = (f"CF {name} <pT>", (P[:, k], N[:, k]), "ratio")
        O[f"had_N_{name}"] = (f"sampled {name} yield", S.d["w_spec"][:, 0, k].sum(-1), None)
    O["cf_p_over_pi"] = ("CF p/pi", (N[:, 2], N[:, 0]), "ratio")
    return O


def fig8_cf(S, plt, outdir, rng):
    if "cf_spec" not in S.d:
        print("fig8: no cf_spec (scan_summary.py --parts cf): skipped")
        return None
    pt = S.d["pt_cf"]
    names = list(S.d["species_names"])
    for y, tag in (("y0", ""), ("y1p5", "b")):
        sets = S.settings(y)
        if len(sets) < 2:
            continue
        fig, axes = plt.subplots(2, len(names), figsize=(4.3 * len(names), 6.0), sharex=True,
                                 gridspec_kw=dict(height_ratios=(1.7, 1.2)))
        for k, name in enumerate(names):
            v = S.d["cf_spec"][:, k] * pt                       # dN/(dy dpT)
            base = v[S.sel("baseline", y=y)].mean(0)
            # the ratio where the wake is well above zero: at low pT it crosses zero (the wake
            # moves hadrons from low to high pT), and a ratio there means nothing
            show = base > 0.05 * base.max()
            for s in sets:
                idx = S.sel(s, y=y)
                m, e = mean_err(S, v, idx, rng)
                _band(axes[0, k], pt, m, e, COLORS[s], label=LABELS[s])
                if s == "baseline":
                    continue
                r, re = paired_band(S, v, idx, rng, ratio=True)
                r, re = np.where(show, r, np.nan), np.where(show, re, np.nan)
                _band(axes[1, k], pt, r, re, COLORS[s])
            axes[0, k].set_yscale("log")
            axes[0, k].set_ylim(3e-4 * base.max(), 3 * base.max())
            axes[0, k].set_title(f"direct {SPEC_TITLES.get(name, name).split(' ')[0]}: wake")
            axes[0, k].set_ylabel("(1/N_ev) dN/(dy dp_T) [GeV⁻¹]")
            axes[1, k].axhline(1, color="#9c9c9c", lw=0.8)
            axes[1, k].set_ylim(0.5, 1.5)
            axes[1, k].set_xlabel("p_T [GeV]")
        axes[1, 0].set_ylabel("setting / baseline (paired)")
        axes[0, -1].legend(fontsize=7)
        yl = "0" if y == "y0" else "1.5"
        _suptitle(fig, f"Fig. 8{tag}  The wake without sampling noise: smooth Cooper–Frye (ideal, "
                     f"Boltzmann, direct hadrons), |y − y_gun| < 1, y_gun = {yl}, all partons; "
                     f"errors: bootstrap over jobs; ratio where the baseline > 5 % of its peak", x=0.01,
                     ha="left")
        fig.savefig(os.path.join(outdir, f"fig8{tag}_cf.png"))
        plt.close(fig)
    O = _cf_obs(S)
    res = {}
    for y in ("y0", "y1p5"):
        for s in S.settings(y):
            if s == "baseline":
                continue
            for o in O:
                res[f"{s}|{y}|{o}"] = paired(S, O[o], S.sel(s, y=y), rng)
    return res


ANGLE_EDGES = np.linspace(0, np.pi / 2, 5)


def fig10_angle(S, plt, outdir, rng):
    """The wake against the parton's angle to its background's participant plane (|phi - Psi_2|
    folded into 0 .. pi/2; continuous with random phi), y = 0: the baseline relative to its mean,
    and each setting / baseline (paired)."""
    if "angle_psi2" not in S.d:
        return None
    d = S.d
    ang = d["angle_psi2"]
    ib = np.clip(np.searchsorted(ANGLE_EDGES, ang, side="right") - 1, 0, len(ANGLE_EDGES) - 2)
    c = 0.5 * (ANGLE_EDGES[1:] + ANGLE_EDGES[:-1])
    O = observables(S)
    obs = ("E_drop", "dE8", "N_ch", "sumpt_near")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    base = S.sel("baseline")
    out = {"angle_edges": ANGLE_EDGES.tolist()}
    for k, o in enumerate(obs):
        v = O[o][1]
        allm = v[base].mean()
        m, e = [], []
        for b in range(len(c)):
            idx = base[ib[base] == b]
            mm, ee = mean_err(S, v, idx, rng) if len(idx) else (np.nan, np.nan)
            m.append(mm / allm)
            e.append(ee / allm)
        x = c + (k - 1.5) * 0.02
        axes[0].errorbar(x, m, yerr=e, fmt="o-", ms=4, capsize=0, color=list(COLORS.values())[k + 1],
                         label=O[o][0])
        out[f"baseline|{o}"] = dict(rel=[float(q) for q in m], err=[float(q) for q in e],
                                    n=[int(np.sum(ib[base] == b)) for b in range(len(c))])
    axes[0].axhline(1, color="#9c9c9c", lw=0.8)
    axes[0].set_title("baseline, relative to its mean over all angles", fontsize=9)
    axes[0].set_ylabel("per event / mean")
    axes[0].legend(fontsize=7)
    v = O["sumpt_near"][1]
    for s in S.settings():
        if s == "baseline":
            continue
        idx = S.sel(s)
        r, er = [], []
        for b in range(len(c)):
            ii = idx[ib[idx] == b]
            if not len(ii):
                r.append(np.nan); er.append(np.nan); continue
            p = paired(S, ("", v, None), ii, rng)
            r.append(1 + p["rel"] / 100); er.append(p["rel_err"] / 100)
        axes[1].errorbar(c, r, yerr=er, fmt="o-", ms=4, capsize=0, color=COLORS[s], label=LABELS[s])
        out[f"{s}|sumpt_near_ratio"] = dict(ratio=[float(q) for q in r], err=[float(q) for q in er])
    axes[1].axhline(1, color="#9c9c9c", lw=0.8)
    axes[1].set_title("wake Σp_T near side: setting / baseline (paired)", fontsize=9)
    axes[1].set_ylabel("setting / baseline")
    for ax in axes:
        ax.set_xlabel("angle of the parton to Ψ₂ [rad]  (0: in plane, π/2: out of plane)")
        ax.set_xticks(ANGLE_EDGES, ["0", "π/8", "π/4", "3π/8", "π/2"])
    axes[1].legend(fontsize=7, ncol=2)
    _suptitle(fig, "Fig. 10  The wake against the parton's angle to its background's participant plane "
              "Ψ₂ (y = 0, all partons, 4 bins of π/8; errors: bootstrap over jobs)", x=0.01, ha="left")
    fig.savefig(os.path.join(outdir, "fig10_angle.png"))
    plt.close(fig)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("summary", nargs="?", default=default_summary())
    ap.add_argument("-o", "--outdir", default=None)
    ap.add_argument("--only", nargs="*", default=None, help="fig1 fig2 ... (default all)")
    a = ap.parse_args(argv)
    import warnings
    warnings.filterwarnings("ignore", category=RuntimeWarning)   # empty bins, ratios at zero (masked)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    outdir = a.outdir or os.path.join(os.path.dirname(a.summary), "figs")
    os.makedirs(outdir, exist_ok=True)
    S = Scan(a.summary)
    rng = np.random.default_rng(7)
    want = set(a.only or ["fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "fig7", "fig8", "fig9", "fig10"])
    out = {"events": S.n, "events_paired": int((S.base_of >= 0).sum()),
           "counts": {f"{s}|{y}": int(len(S.sel(s, y=y))) for y in ("y0", "y1p5")
                      for s in S.settings(y)},
           "hit_edge": int(np.sum(S.d["hit_edge"])) if "hit_edge" in S.d else None,
           "parts": [str(x) for x in S.d.get("parts", [])]}
    if "fig1" in want:
        out["energy"], out["closure_max_abs_GeV"] = fig1_energy(S, plt, outdir, rng)
        out["energy_check"] = energy_check(S, rng)
    if "fig2" in want:
        fig2_dE_tau(S, plt, outdir, rng)
    if "fig3" in want:
        fig3_maps(S, plt, outdir)
        fig3_eta(S, plt, outdir, rng)
        r = fig3d_rapidity(S, plt, outdir, rng)
        if r is not None:
            out["fig3d"] = r
    if "fig4" in want:
        fig4_dphi(S, plt, outdir, rng)
        out["fig4_spectra"] = fig4_spectra(S, plt, outdir, rng)
        out["fig4_ratios"] = fig4_ratios(S, plt, outdir, rng)
        fig4_deta(S, plt, outdir, rng)
        out["multiplicity"] = multiplicity(S, rng)
        out["mean_pt"] = mean_pt(S, rng)
    if "fig5" in want:
        out["fig5"] = fig5_summary(S, plt, outdir, rng)
    if "fig6" in want:
        out["fig6"] = fig6_splits(S, plt, outdir, rng)
    if "fig7" in want:
        fig7_eth_jet(S, plt, outdir, rng)
    if "fig9" in want:
        out["fig9"] = fig9_qg(S, plt, outdir, rng)
        if "frame_fluid" in S.settings():
            out["fig9b"] = fig9_qg(S, plt, outdir, rng, setting="frame_fluid", tag="b")
    if "fig10" in want:
        r = fig10_angle(S, plt, outdir, rng)
        if r is not None:
            out["fig10"] = r
    if "fig8" in want:
        r = fig8_cf(S, plt, outdir, rng)
        if r is not None:
            out["fig8"] = r
    p = os.path.join(outdir, "summary.json")
    old = json.load(open(p)) if os.path.exists(p) else {}
    old.update(out)
    with open(p, "w") as f:
        json.dump(old, f, indent=1)
    print("->", outdir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
