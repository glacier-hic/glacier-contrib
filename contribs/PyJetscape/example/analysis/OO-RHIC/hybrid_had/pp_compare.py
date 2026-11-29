#!/usr/bin/env python3
"""
analysis/OO-RHIC/hybrid_had/pp_compare.py -- the p+p 200 GeV reference hadronized by every model on the same
partons (R4): iColored (pp_ref itself, in the job; and offline with the real remnants), Colorless with and without
its close-pair shift, and HybridHadronization "as is" (original-like), for hybrid_had_pp.ipynb.

    python pp_compare.py -j 8                  # every model whose files exist -> results/hybrid_had/pp_<model>.npz
    python pp_compare.py -j 8 hyb_orig --force

Why: auau_raa.py divides every model's Au+Au spectrum by pp_ref (iColored's p+p, tuned to data).  R4 asks
whether Hybrid "as is" gives the same p+p hard spectrum, i.e. how much of a Hybrid R_AA is its p+p.

Samples (pp_ref's chain: oo_bias.py phase 3, pp200_isr_rhictune.xml, soft MPI, b < 3 fm, vacuum jets, MUSIC and
iSS in the job; 8 pTHat windows 5-40 GeV, seeds 880000 + 1000 k + 0..9, 500 events per job):
  icol_job   pp_ref, iColored in the job (real remnants, closure reconnect, n_frag 1): auau_raa.py's reference
  icol       iCol-R offline from pp_ref's stored input (rehadronize_jets.py, n_frag 10)
  cl_shift   Colorless with the close-pair shift (CL+CPS), offline, n_frag 10
  cl_noshift Colorless without the shift, offline, n_frag 10
  hyb_orig   Hybrid in the job (R4: --jet-hadronization hybrid --n-frag 5 --hybrid-remnants 0,
             eCMforHadronization 0: the fake partons that close its strings at rest); its stored partons are
             identical to pp_ref's, event by event (hybrid_pp/scripts/verify_partons.py)
  hyb_ecm200 the same with eCMforHadronization 200 (R4b): the fakes along the beam, pz = +-sqrt(s)/6, as
             JETSCAPE runs Hybrid in p+p
The vacuum jets have no holes.  Hybrid samples thermal partons on MUSIC's surface in the ~35 % of events with a
fluid (units/has_medium) and hadronizes the used ones' holes as negative hadrons (pstat < 0); every observable is
kept positive / negative and per event with its has_medium flag, so the notebook shows all events, the events
without a fluid (Hybrid = jet partons only) and the events with one.

Observables per event (averaged over its fragmentation samples), positive and negative hadrons apart:
h+- |eta| < 1, pi+- |eta| < 1 and |eta| < 0.35 (auau_raa.py's pions), K+-, p+pbar, Lambda+Lambdabar, K0S
(|eta| < 1; Lambda and K0S are not decayed); z = pT / pTHat of h+-; charged anti-kT jets R = 0.2, 0.4
(constituents pT > 0.2 GeV, |eta_jet| < 1 - R), raw and with the negative charged hadrons in the cone subtracted;
pT,jet / pTHat; h+- per HybridHadronization class (811, 812, 821, 822); charged multiplicity (pT > 0.2) and energy
at |eta| < 1; the hard partons' |y| < 1 "any" flag (auau_raa.py's p+p cut).
Spectra are stitched over the windows with w = sigma_k / N_k (the common events of window k), the same weights for
every model; errors from a bootstrap over the events of each window, the same draws for every model (paired ratios).
Model results, not vetted.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _paths  # noqa: E402,F401
import oo_analysis_rhic as A  # noqa: E402
import oo_bias as B  # noqa: E402

OUT = _paths.RESULTS / "hybrid_had"
HOME = Path.home()


def _first(*cands):
    """The first existing directory (GB10 layout first, then the RTX's /data); env overrides come first."""
    for c in cands:
        if c and Path(c).expanduser().is_dir():
            return Path(c).expanduser()
    return Path(cands[-1]).expanduser()


#: pp_ref (oo_bias.py phase 3); the offline re-hadronizations of it (GB10); the Hybrid jobs (R4)
PP_ROOT = _first(os.environ.get("PP_REF_ROOT"), HOME / "prod/OO-RHIC_phys", "/data/OO-RHIC_phys")
REHAD_ROOT = _first(os.environ.get("PP_REHAD_ROOT"), HOME / "prod/AuAu-RHIC_runs/rehad/pp_ref",
                    "/data/OO-RHIC_phys/rehad_pp_ref")
HYB_ROOT = _first(os.environ.get("PP_HYB_ROOT"), HOME / "prod/OO-RHIC_phys/hybrid_pp", "/data/OO-RHIC_phys/hybrid_pp")

#: name: (label, directory of window w (format with w="w05_07"))
MODELS = {
    "icol_job": ("iColored in the job = pp_ref (real remnants, reconnect; n_frag 1)", str(PP_ROOT / "pp_ref_{w}")),
    "icol": ("iCol-R offline (n_frag 10)", str(REHAD_ROOT / "icol_remn/pp_ref_{w}")),
    "cl_shift": ("Colorless with close-pair shift (CL+CPS; n_frag 10)", str(REHAD_ROOT / "cl_shift/pp_ref_{w}")),
    "cl_noshift": ("Colorless without shift (n_frag 10)", str(REHAD_ROOT / "cl_noshift/pp_ref_{w}")),
    "hyb_orig": ("Hybrid original-like (no remnants, eCM 0; n_frag 5)", str(HYB_ROOT / "hyb_orig_{w}")),
    "hyb_ecm200": ("Hybrid, fakes along the beam (no remnants, eCM 200; n_frag 5)", str(HYB_ROOT / "hyb_ecm200_{w}")),
}
#: R4's windows and seeds (the first 10 jobs of each pp_ref window)
WINDOWS = ((5, 7), (7, 9), (9, 11), (11, 14), (14, 18), (18, 23), (23, 30), (30, 40))
SEED0 = {w: 880000 + 1000 * k for k, w in enumerate(WINDOWS)}
JOBS_PER_WINDOW = 10

PT_EDGES = np.concatenate([np.arange(0.5, 4.0, 0.5), np.arange(4.0, 10.0, 1.0), [10.0, 12.0, 14.0, 17.0, 20.0,
                                                                                  25.0, 30.0]])
Z_EDGES = np.concatenate([np.arange(0.05, 0.6, 0.05), np.arange(0.6, 1.3, 0.1)])
JET_EDGES = np.array([3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 14.0, 17.0, 20.0, 24.0, 30.0, 36.0, 45.0])
JZ_EDGES = np.arange(0.0, 1.45, 0.1)
SPECIES = {"ch": (None, 1.0), "pi": ((211,), 1.0), "pi035": ((211,), 0.35), "K": ((321,), 1.0),
           "p": ((2212,), 1.0), "Lam": ((3122,), 1.0), "K0S": ((310,), 1.0)}
HYB_CLASSES = (811, 812, 821, 822)
JET_R = (0.2, 0.4)
YMAX = 1.0
ROWS_VERSION = 1


def wname(w):
    return f"w{w[0]:02d}_{w[1]:02d}"


def files(model):
    """(window index, path) of the model's jet_frag files among R4's seeds, finished jobs only (.json)."""
    out = []
    for k, w in enumerate(WINDOWS):
        d = Path(MODELS[model][1].format(w=wname(w)))
        for s in range(SEED0[w], SEED0[w] + JOBS_PER_WINDOW):
            f = d / f"OO_isr_seed{s}_hadrons_jet_frag.h5"
            if f.exists() and (d / f"OO_isr_seed{s}.json").exists():
                out.append((k, str(f)))
    return out


def file_rows(args):
    """One jet_frag file -> per-event rows (dict of arrays), averaged over its fragmentation samples."""
    k, path = args
    import h5py
    import hdf5plugin  # noqa: F401
    seed = int(re.search(r"seed(\d+)", os.path.basename(path)).group(1))
    with h5py.File(path, "r") as h:
        n = int(h.attrs["nunits_written"])
        ev_id = h["units/event"][:n].astype(np.int64)
        pthat = h["units/pthat"][:n].astype(float)
        med = (h["units/has_medium"][:n].astype(bool) if "units/has_medium" in h else np.zeros(n, bool))
        yl = h["units/parton_y_lead"][:n] if "units/parton_y_lead" in h else np.zeros(n)
        ys = h["units/parton_y_sub"][:n] if "units/parton_y_sub" in h else np.zeros(n)
        sig = float(np.asarray(h.attrs["pthat_bin_sigma_gen"], float)[0])
        so, uo = h["hadrons/sample_offsets"][:], h["hadrons/unit_offsets"][: n + 1]
        pa, _, pid = B._units(h, n, charged=False, with_pid=True)
        pst = h["hadrons/pstat"][: len(pa)].astype(int)
    nsu, ns, unit_of, cs, samp, _ = A.samples_of(so, uo, n)
    pt, eta, phi = A._kin(pa)
    neg = pst < 0
    apid = np.abs(pid)
    ch = np.isin(apid, B.charged_ids())
    z = pt / pthat[unit_of[samp]]
    out = {}

    def put(name, sel, x, edges):
        for tag, s in (("pos", sel & ~neg), ("neg", sel & neg)):
            out[f"{name}_{tag}"] = A._hist(samp[s], x[s], edges, ns)

    for sp, (ids, emax) in SPECIES.items():
        sel = (np.abs(eta) < emax) & (ch if ids is None else np.isin(apid, ids))
        put(f"pt_{sp}", sel, pt, PT_EDGES)
    mid = np.abs(eta) < 1.0
    put("z_ch", mid & ch, z, Z_EDGES)
    for c in HYB_CLASSES:                        # Hybrid's classes (positive hadrons; zero for the other models)
        s = mid & ch & (pst == c)
        out[f"pt_ch_{c}"] = A._hist(samp[s], pt[s], PT_EDGES, ns)
    mc = ch & (pt > A.CONST_PTMIN) & (np.abs(eta) < 1.0)
    negrows = np.column_stack([samp[mc & neg], pa[mc & neg]]) if (mc & neg).any() else np.zeros((0, 5))
    for R in JET_R:
        if (mc & ~neg).any():
            je, jpt, jeta, jphi, jx, jy = A._jets(pa[mc & ~neg], samp[mc & ~neg], ns, R, None, ptmin=1.0, full=True)
        else:
            je, jpt, jeta, jphi, jx, jy = (np.zeros(0, int),) + (np.zeros(0),) * 5
        jsub = A.subtract_negatives(je, jeta, jphi, jx, jy, negrows, R) if len(negrows) and len(je) else jpt
        kk = np.abs(jeta) < 1.0 - R
        out[f"jet{R}_raw"] = A._hist(je[kk], jpt[kk], JET_EDGES, ns)
        out[f"jet{R}_sub"] = A._hist(je[kk], jsub[kk], JET_EDGES, ns)
        out[f"jetz{R}_sub"] = A._hist(je[kk], jsub[kk] / pthat[unit_of[je[kk]]], JZ_EDGES, ns)
    for tag, s in (("pos", ~neg), ("neg", neg)):
        sel = mid & ch & (pt > 0.2) & s
        out[f"nch_{tag}"] = np.bincount(samp[sel], minlength=ns).astype(float)[:, None]
        out[f"emid_{tag}"] = np.bincount(samp[mid & s], weights=pa[mid & s, 0], minlength=ns)[:, None]
    rows = {key: A.samples_to_units(v, unit_of, cs, n) for key, v in out.items()}
    rows.update(key=seed * 10000 + ev_id, seed=np.full(n, seed), event=ev_id, window=np.full(n, k), pthat=pthat,
                has_medium=med, ycut=(np.abs(yl) < YMAX) | (np.abs(ys) < YMAX), sigma=np.full(n, sig),
                n_samples=nsu.astype(float))
    return rows


def run_model(model, j=8, force=False):
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"pp_{model}.npz"
    fs = files(model)
    if not fs:
        print(f"pp_compare.py: {model}: no files yet ({MODELS[model][1].format(w='w*')})")
        return None
    if out.exists() and not force:
        with np.load(out) as z:
            if int(z["n_files"]) == len(fs) and int(z["rows_version"]) == ROWS_VERSION:
                print(f"pp_compare.py: {model}: up to date ({len(fs)} files)")
                return out
    with ProcessPoolExecutor(max_workers=j) as ex:
        res = list(ex.map(file_rows, fs))
    cat = {key: np.concatenate([r[key] for r in res]) for key in res[0]}
    np.savez_compressed(out, **cat, n_files=len(fs), rows_version=ROWS_VERSION, label=MODELS[model][0],
                        pt_edges=PT_EDGES, z_edges=Z_EDGES, jet_edges=JET_EDGES, jz_edges=JZ_EDGES)
    print(f"pp_compare.py: {model}: {len(fs)} files, {len(cat['key'])} events -> {out}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", default=list(MODELS), help=f"default: all ({', '.join(MODELS)})")
    ap.add_argument("-j", type=int, default=8)
    ap.add_argument("--force", action="store_true", help="redo even if the file count did not change")
    a = ap.parse_args(argv)
    print(f"pp_compare.py: pp_ref {PP_ROOT}, offline {REHAD_ROOT}, Hybrid {HYB_ROOT}")
    for m in a.models:
        run_model(m, a.j, a.force)
    return 0


# ---------------------------------------------------------------------------- notebook helpers

def load(models):
    """{model: dict of arrays} for the models with results (pp_compare.py run)."""
    d = {}
    for m in models:
        f = OUT / f"pp_{m}.npz"
        if f.exists():
            with np.load(f, allow_pickle=False) as z:
                d[m] = {key: z[key] for key in z.files}
    return d


def align(data, sel="all", ycut=False):
    """The events every model has, in common key order: {model: rows}, plus the event weights
    w = sigma_k / N_k (window k; sigma from the first model) and the window index per event.
    sel: "all", "nomed" (no fluid in the event) or "med"; ycut: auau_raa.py's |y| < 1 "any" on the hard
    partons.  The weights use N_k of the selected events, so each selection is a stitched spectrum of its own."""
    keys = None
    for r in data.values():
        keys = set(r["key"].tolist()) if keys is None else keys & set(r["key"].tolist())
    keys = np.array(sorted(keys), dtype=np.int64)
    out = {}
    for m, r in data.items():
        order = {key: i for i, key in enumerate(r["key"].tolist())}
        idx = np.array([order[key] for key in keys], int)
        out[m] = {key: (v[idx] if getattr(v, "ndim", 0) >= 1 and len(v) == len(r["key"]) else v)
                  for key, v in r.items()}
    first = next(iter(out.values()))
    keep = np.ones(len(keys), bool)
    if sel == "nomed":
        keep &= ~first["has_medium"]
    elif sel == "med":
        keep &= first["has_medium"]
    if ycut:
        keep &= first["ycut"]
    for m in out:
        out[m] = {key: (v[keep] if getattr(v, "ndim", 0) >= 1 and len(v) == len(keep) else v)
                  for key, v in out[m].items()}
    win = first["window"][keep].astype(int)
    sig = first["sigma"][keep]
    nk = np.bincount(win, minlength=len(WINDOWS)).astype(float)
    sk = np.array([sig[win == k].mean() if nk[k] else 0.0 for k in range(len(WINDOWS))])
    w = np.where(nk[win] > 0, sk[win] / np.maximum(nk[win], 1.0), 0.0)
    return out, w, win


def rows(r, obs, mode):
    """net: positive - negative; pos / neg: one of them; as_is: the rows as stored (jets: already final)."""
    if mode == "as_is":
        return r[obs]
    if mode == "net":
        return r[f"{obs}_pos"] - r[f"{obs}_neg"]
    return r[f"{obs}_{mode}"]


def boot_stitched(win, w, arrs, n_boot=300, seed=1, den_arrs=None):
    """Stitched sums sum_i w_i x_i per model (arrs: list of (n_events, nbins)) and bootstrap errors: events
    resampled within each window, the same draws for every array, so differences and ratios are paired.
    With den_arrs (one per array) the ratio sum w x / sum w y.  Returns (central list, std list, replicas list)."""
    rng = np.random.default_rng(seed)
    idx_k = [np.flatnonzero(win == k) for k in range(len(WINDOWS))]

    def stat(c):
        res = []
        for i, x in enumerate(arrs):
            num = np.tensordot(c * w, x, 1)
            if den_arrs is not None:
                d = np.tensordot(c * w, den_arrs[i], 1)
                num = np.divide(num, d, out=np.full_like(d, np.nan), where=d != 0)
            res.append(num)
        return res

    central = stat(np.ones(len(w)))
    reps = [[] for _ in arrs]
    for _ in range(n_boot):
        c = np.zeros(len(w))
        for ik in idx_k:
            if len(ik):
                np.add.at(c, rng.choice(ik, size=len(ik)), 1.0)
        for i, s in enumerate(stat(c)):
            reps[i].append(s)
    reps = [np.array(r) for r in reps]
    return central, [_nanstd(r, axis=0) for r in reps], reps


def _nanstd(a, axis=0):
    """np.nanstd without the warning for bins that are NaN in every replica (empty bins)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanstd(a, axis=axis)


def _ratio_ylim(ax, ylim, vals):
    """ylim as given, or (None) from the plotted ratios with a margin, within [0, 5]."""
    if ylim is not None:
        ax.set_ylim(*ylim)
        return
    v = np.concatenate([np.ravel(x) for x in vals]) if vals else np.array([])
    v = v[np.isfinite(v)]
    if not len(v):
        ax.set_ylim(0.5, 1.5)
        return
    lo, hi = min(v.min(), 1.0), max(v.max(), 1.0)
    pad = 0.1 * (hi - lo) + 0.05
    ax.set_ylim(max(0.0, lo - pad), min(5.0, hi + pad))


def label(data, m):
    return str(data[m]["label"]) if m in data else m


def _edges(data, kind):
    r = next(iter(data.values()))
    return r[{"pt": "pt_edges", "z": "z_edges", "jet": "jet_edges", "jetz": "jz_edges"}[kind]]


def spectra_figure(data, models, ref, obs, kind="pt", mode="net", sel="all", ycut=False, deta=2.0,
                   xlabel="pT [GeV]", ylabel=r"$d^2\sigma/(dp_T\,d\eta)$ [mb/GeV]", logy=True, suptitle="",
                   ratio_ylim=None, bottom="ratio"):
    """Stitched cross section per model with stat errors (top) and the ratio to ref, paired (bottom; or with
    bottom="diff" the difference).  Ratio points only where ref is positive by more than 3 sigma."""
    import matplotlib.pyplot as plt
    models = [m for m in models if m in data]
    if ref not in models:
        print(f"spectra_figure: reference {ref} has no results")
        return None
    ad, w, win = align({m: data[m] for m in models}, sel, ycut)
    e = _edges(data, kind)
    c, x = 0.5 * (e[1:] + e[:-1]), np.diff(e)
    arrs = [rows(ad[m], obs, mode) for m in models]
    central, err, reps = boot_stitched(win, w, arrs)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.5, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    iref = models.index(ref)
    shown = []
    for i, m in enumerate(models):
        y, dy = central[i] / x / deta, err[i] / x / deta
        a1.errorbar(c, y, dy, xerr=x / 2, fmt="o", ms=3, capsize=0, label=label(data, m))
        if bottom == "diff":
            d = reps[i] - reps[iref]
            a2.errorbar(c, (central[i] - central[iref]) / x / deta, _nanstd(d, 0) / x / deta, xerr=x / 2,
                        fmt="o", ms=3, capsize=0)
        elif i != iref:
            ok = central[iref] > 3 * err[iref]
            rr = np.divide(reps[i], reps[iref], out=np.full_like(reps[i], np.nan), where=reps[iref] > 0)
            r = np.where(ok, central[i] / np.where(ok, central[iref], 1.0), np.nan)
            a2.errorbar(c[ok], r[ok], _nanstd(rr, 0)[ok], xerr=x[ok] / 2, fmt="o", ms=3, capsize=0,
                        color=f"C{i}")
            shown.append(r[ok])
    if logy:
        a1.set_yscale("log")
    a1.set_ylabel(ylabel)
    a1.legend(fontsize=7)
    a1.set_title(f"{suptitle}  [{sel}{', |y_parton|<1 any' if ycut else ''}; {len(w)} events]", fontsize=9)
    if bottom == "diff":
        a2.axhline(0, color="k", lw=0.8)
        a2.set_ylabel("model - ref")
    else:
        a2.axhline(1, color="k", lw=0.8)
        _ratio_ylim(a2, ratio_ylim, shown)
        a2.set_ylabel(f"model / {ref}")
    a2.set_xlabel(xlabel)
    if kind in ("pt", "jet"):
        a1.set_xscale("log")
    fig.tight_layout()
    return fig


def split_figure(data, model, ref, obs="pt_ch", kind="pt", mode="net", xlabel="pT [GeV]", suptitle="",
                 ratio_ylim=None):
    """model / ref for all events, the events without a fluid and those with one (each its own stitching)."""
    import matplotlib.pyplot as plt
    if model not in data or ref not in data:
        print(f"split_figure: {model} or {ref} has no results")
        return None
    e = _edges(data, kind)
    c, x = 0.5 * (e[1:] + e[:-1]), np.diff(e)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    shown = []
    for j, (sel, name) in enumerate((("all", "all events"), ("nomed", "no fluid"), ("med", "with fluid"))):
        ad, w, win = align({m: data[m] for m in (model, ref)}, sel)
        if not len(w):
            continue
        central, err, reps = boot_stitched(win, w, [rows(ad[model], obs, mode), rows(ad[ref], obs, mode)])
        ok = central[1] > 3 * err[1]
        rr = np.divide(reps[0], reps[1], out=np.full_like(reps[0], np.nan), where=reps[1] > 0)
        r = np.where(ok, central[0] / np.where(ok, central[1], 1.0), np.nan)
        ax.errorbar(c[ok] * (1 + 0.02 * (j - 1)), r[ok], _nanstd(rr, 0)[ok], fmt="o", ms=3, capsize=0,
                    label=f"{name} ({len(w)} events)")
        shown.append(r[ok])
    ax.axhline(1, color="k", lw=0.8)
    _ratio_ylim(ax, ratio_ylim, shown)
    if kind in ("pt", "jet"):
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(f"{model} / {ref}")
    ax.set_title(suptitle, fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def z_figure(data, models, ref, obs="z_ch", mode="net", sel="all", suptitle="", ratio_ylim=None):
    """model / ref against z = pT / pTHat, window by window (no stitching): a difference that lines up in z
    over the windows is fragmentation-like, one that lines up in pT is not."""
    import matplotlib.pyplot as plt
    models = [m for m in models if m in data and m != ref]
    if ref not in data or not models:
        print("z_figure: missing results")
        return None
    e = _edges(data, "z")
    c = 0.5 * (e[1:] + e[:-1])
    fig, axs = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.6), squeeze=False, sharey=True)
    shown = []
    for a, m in zip(axs[0], models):
        ad, w, win = align({mm: data[mm] for mm in (m, ref)}, sel)
        for k, wk in enumerate(WINDOWS):
            s = win == k
            if not s.any():
                continue
            central, err, reps = boot_stitched(win[s], np.ones(s.sum()),
                                               [rows(ad[m], obs, mode)[s], rows(ad[ref], obs, mode)[s]], n_boot=200)
            ok = central[1] > 3 * err[1]
            rr = np.divide(reps[0], reps[1], out=np.full_like(reps[0], np.nan), where=reps[1] > 0)
            r = np.where(ok, central[0] / np.where(ok, central[1], 1.0), np.nan)
            a.errorbar(c[ok], r[ok], _nanstd(rr, 0)[ok], fmt="o-", ms=2, lw=0.8, capsize=0,
                       color=plt.cm.viridis(k / max(len(WINDOWS) - 1, 1)), label=f"{wk[0]}-{wk[1]} GeV")
            shown.append(r[ok])
        a.axhline(1, color="k", lw=0.8)
        a.set_xlabel("z = pT / pTHat")
        a.set_title(f"{m} / {ref}", fontsize=9)
    _ratio_ylim(axs[0][0], ratio_ylim, shown)
    axs[0][0].set_ylabel("ratio")
    axs[0][-1].legend(fontsize=6, ncol=2)
    fig.suptitle(f"{suptitle} [{sel}]", fontsize=9)
    fig.tight_layout()
    return fig


def species_ratio_figure(data, models, pairs, mode="net", sel="all", suptitle=""):
    """Stitched particle ratios num / den against pT per model (paired bootstrap errors)."""
    import matplotlib.pyplot as plt
    models = [m for m in models if m in data]
    ad, w, win = align({m: data[m] for m in models}, sel)
    e = _edges(data, "pt")
    c = 0.5 * (e[1:] + e[:-1])
    fig, axs = plt.subplots(1, len(pairs), figsize=(4.3 * len(pairs), 3.6), squeeze=False)
    for a, (num, den, lab, ylim) in zip(axs[0], pairs):
        central, err, _ = boot_stitched(win, w, [rows(ad[m], num, mode) for m in models],
                                        den_arrs=[rows(ad[m], den, mode) for m in models])
        for i, m in enumerate(models):
            a.errorbar(c * (1 + 0.015 * (i - len(models) / 2)), central[i], err[i], fmt="o", ms=3, capsize=0,
                       label=m)
        a.set_xscale("log")
        a.set_ylim(*ylim)
        a.set_xlabel("pT [GeV]")
        a.set_title(lab, fontsize=9)
    axs[0][0].legend(fontsize=7)
    fig.suptitle(f"{suptitle} [{sel}]", fontsize=9)
    fig.tight_layout()
    return fig


def composition_figure(data, model="hyb_orig", sel="all", suptitle=""):
    """HybridHadronization: share of each class among its positive charged hadrons (|eta| < 1) against pT."""
    import matplotlib.pyplot as plt
    if model not in data:
        print(f"composition_figure: {model} has no results")
        return None
    ad, w, win = align({model: data[model]}, sel)
    r = ad[model]
    e = _edges(data, "pt")
    c = 0.5 * (e[1:] + e[:-1])
    names = {811: "reco sh-sh", 812: "reco sh-th", 821: "strings", 822: "strings with thermal"}
    central, err, _ = boot_stitched(win, w, [r[f"pt_ch_{k}"] for k in HYB_CLASSES],
                                    den_arrs=[r["pt_ch_pos"]] * len(HYB_CLASSES))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, k in enumerate(HYB_CLASSES):
        ax.errorbar(c, central[i], err[i], fmt="o-", ms=3, lw=0.8, capsize=0, label=f"{k} {names[k]}")
    ax.set_xscale("log")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("pT [GeV]")
    ax.set_ylabel("share of positive h+-")
    ax.set_title(f"{suptitle} [{sel}; {len(w)} events]", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


COARSE_PT = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 14.0, 20.0, 30.0)
COARSE_JET = (5.0, 7.0, 10.0, 14.0, 20.0, 30.0, 45.0)


def ratio_table(data, models, ref, obs="pt_ch", kind="pt", mode="net", sel="all", ycut=False, cedges=None):
    """Stitched model / ref in coarse bins (paired stat error), as a pandas DataFrame."""
    import pandas as pd
    models = [m for m in models if m in data]
    if ref not in models:
        return None
    cedges = np.asarray(cedges or (COARSE_JET if kind == "jet" else COARSE_PT), float)
    e = _edges(data, kind)
    ad, w, win = align({m: data[m] for m in models}, sel, ycut)
    cmap = np.digitize(0.5 * (e[1:] + e[:-1]), cedges) - 1
    def coarse(x):
        out = np.zeros((x.shape[0], len(cedges) - 1))
        for b in range(len(cedges) - 1):
            out[:, b] = x[:, cmap == b].sum(1)
        return out
    arrs = [coarse(rows(ad[m], obs, mode)) for m in models]
    central, err, reps = boot_stitched(win, w, arrs)
    iref = models.index(ref)
    recs = []
    for i, m in enumerate(models):
        if i == iref:
            continue
        rr = np.divide(reps[i], reps[iref], out=np.full_like(reps[i], np.nan), where=reps[iref] > 0)
        for b in range(len(cedges) - 1):
            if central[iref][b] > 0:
                recs.append({"model": m, "bin": f"{cedges[b]:g}-{cedges[b + 1]:g}",
                             "ratio": central[i][b] / central[iref][b], "err": float(_nanstd(rr[:, b]))})
    if not recs:
        return None
    df = pd.DataFrame(recs)
    return df.pivot(index="bin", columns="model", values="ratio").reindex(
        [f"{cedges[b]:g}-{cedges[b + 1]:g}" for b in range(len(cedges) - 1)]).round(3).join(
        df.pivot(index="bin", columns="model", values="err").round(3), rsuffix=" err")


def bookkeeping_table(data, models):
    """Per window and model: events, share with a fluid, and per event at |eta| < 1 the charged multiplicity
    (pT > 0.2 GeV) and energy of the positive and negative hadrons."""
    import pandas as pd
    models = [m for m in models if m in data]
    ad, w, win = align({m: data[m] for m in models})
    recs = []
    for k, wk in enumerate(WINDOWS):
        s = win == k
        if not s.any():
            continue
        for m in models:
            r = ad[m]
            recs.append({"window": f"{wk[0]}-{wk[1]}", "model": m, "events": int(s.sum()),
                         "with fluid": float(r["has_medium"][s].mean()),
                         "nch+": float(r["nch_pos"][s].mean()), "nch-": float(r["nch_neg"][s].mean()),
                         "E+ [GeV]": float(r["emid_pos"][s].mean()), "E- [GeV]": float(r["emid_neg"][s].mean())})
    return pd.DataFrame(recs).set_index(["window", "model"]).round(3) if recs else None


if __name__ == "__main__":
    sys.exit(main())
