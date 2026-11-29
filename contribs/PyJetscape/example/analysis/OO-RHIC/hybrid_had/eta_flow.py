#!/usr/bin/env python3
"""
analysis/OO-RHIC/hybrid_had/eta_flow.py -- where the jet hadronization puts the jet's hadrons in pseudorapidity:
dN/deta and dE/deta of the jet hadrons per model, and the hadrons around the leading parton jet in delta-eta, in
Au+Au (run 1' part c, 0-10 %) and in p+p (pp_ref's chain, R4), pTHat windows 5-7 and 7-9 GeV in both systems.

    python eta_flow.py -j 8                   # every model of both systems -> results/hybrid_had/eta_<sys>_<model>.npz
    python eta_flow.py -j 8 --system auau cl_shift --force

The models hadronize the same partons (event by event), so the events are the same for all models of a system.
Per event, averaged over its fragmentation samples; the negative hadrons (Colorless's and Hybrid's own, iColored's
holes + partner copies from negative_hadrons.py) are kept apart (_neg) and subtracted for the net:
  - dN_ch/deta (pT > 0.2 GeV), dN_ch/deta (pT > 2 GeV) and dE/deta of all hadrons, in |eta| (folded, per unit eta);
  - the partons' dE/deta (final partons, pstat >= 0, and the holes, pstat -1): the same for every model;
  - around the leading parton jet (anti-kT R = 0.4 of the final partons, holes left out, |eta_jet| < 0.6): the
    charged hadrons above 0.5 GeV in delta-eta = eta - eta_jet, near side (|delta-phi| < pi/2) and away side,
    counted and pT-weighted.  The axis is the same for every model (the partons are), so the selection is too.
The shift of Colorless (close-pair shift) moves the larger-|pz| parton of each close pair along the beam: it changes
eta, not phi, so it shows up as a near-side deficit at small delta-eta and an excess at large |delta-eta|.
Events are weighted equally within and across the two windows (shapes, not cross sections).  Errors from the spread
of the events that share a medium (Au+Au: hydro reuse groups; p+p: per event).  Model results, not vetted.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import _paths  # noqa: E402,F401
import oo_analysis_rhic as A  # noqa: E402
import oo_bias as B  # noqa: E402

OUT = _paths.RESULTS / "hybrid_had"
ETA_EDGES = np.arange(0.0, 5.0001, 0.25)          # |eta|
DETA_EDGES = np.arange(-4.0, 4.0001, 0.25)        # eta - eta_jet
AXIS_R, AXIS_ETA, ASSOC_PT = 0.4, 0.6, 0.5
#: system: {model: label}; the files come from had_compare.py (Au+Au) and pp_compare.py (p+p)
SYSTEMS = {
    "auau": {"icol": "iCol-R (iColored, real remnants; n_frag 10)",
             "cl_shift": "Colorless with close-pair shift (CL+CPS; n_frag 10)",
             "cl_noshift": "Colorless without shift (n_frag 10)",
             "hyb_orig": "Hybrid original-like (n_frag 5)"},
    "pp": {"icol_job": "pp_ref (iColored in the job)",
           "cl_shift": "Colorless with close-pair shift (CL+CPS; n_frag 10)",
           "cl_noshift": "Colorless without shift (n_frag 10; on top of CL+CPS in p+p)",
           "hyb_vac200": "Hybrid in vacuum (R4d; n_frag 5)"},
}


def files(system, model):
    """[(path, iColored negative-hadron directory or None)] of the model, windows 5-7 and 7-9 GeV."""
    if system == "auau":
        import had_compare as HC
        return [(f, HC.MODELS[model][2]) for f in HC.files(model)]
    import pp_compare as PC
    return [(f, None) for k, f in PC.files(model) if k in (0, 1)]


def file_rows(args):
    path, neg_dir = args
    import h5py
    import hdf5plugin  # noqa: F401
    with h5py.File(path) as h:
        n = int(h.attrs["nunits_written"])
        win = h["units/pthat_bin"][:n].astype(int)
        ev_id = h["units/event"][:n].astype(np.int64)
        grp = (h["units/hydro_event"][:n].astype(np.int64) if "units/hydro_event" in h else np.arange(n))
        so, uo = h["hadrons/sample_offsets"][:], h["hadrons/unit_offsets"][: n + 1]
        pa, _, pid = B._units(h, n, charged=False, with_pid=True)
        pst = h["hadrons/pstat"][: len(pa)].astype(int)
        po = h["partons/offsets"][: n + 1]
        pdat = h["partons/data"][: po[-1]]
    seed = int(re.search(r"seed(\d+)", os.path.basename(path)).group(1))     # the job's seed (units/seed is per event)
    nsu, ns, unit_of, cs, samp, _ = A.samples_of(so, uo, n)
    if neg_dir is not None:                       # iColored: holes + partner copies hadronized (pstat -1)
        nf = Path(neg_dir) / os.path.basename(path).replace("_hadrons_jet_frag.h5", "_hadrons_jet_neg.h5")
        with h5py.File(nf) as hn:
            nn = int(hn.attrs["nunits_written"])
            nev = hn["units/event"][:nn]
            nso, nuo = hn["hadrons/sample_offsets"][:], hn["hadrons/unit_offsets"][: nn + 1]
            m = int(nso[nuo[-1]])
            npa = hn["hadrons/p"][:m].astype(np.float64)
            npid, npst = hn["hadrons/pid"][:m], hn["hadrons/pstat"][:m].astype(int)
        row = {e: i for i, e in enumerate(ev_id)}
        nunit = np.repeat(np.arange(nn), np.diff(nso[nuo]))
        u = np.array([row.get(e, -1) for e in nev[nunit]], int)
        k = (u >= 0) & (npst < 0)
        idx, s_of = A.rows_to_samples(u[k], nsu, uo)
        pa = np.concatenate([pa, npa[k][idx]])
        pid = np.concatenate([pid, npid[k][idx]])
        pst = np.concatenate([pst, npst[k][idx]])
        samp = np.concatenate([samp, s_of])
    pt, eta, phi = A._kin(pa)
    aeta = np.abs(eta)
    neg = pst < 0
    ch = np.isin(np.abs(pid), B.charged_ids())
    out = {}

    def put(name, sel, x, edges, w=None):
        for tag, s in (("pos", sel & ~neg), ("neg", sel & neg)):
            out[f"{name}_{tag}"] = A._hist(samp[s], x[s], edges, ns, None if w is None else w[s])

    put("nch", ch & (pt > 0.2), aeta, ETA_EDGES)
    put("nhard", ch & (pt > 2.0), aeta, ETA_EDGES)
    put("e", np.ones(len(pa), bool), aeta, ETA_EDGES, pa[:, 0])
    # the leading parton jet per unit: the axis for delta-eta (the same for every model)
    pev = np.repeat(np.arange(n), np.diff(po))
    pp_ = pdat[:, 3:7]
    keep = pdat[:, 2] >= 0
    je, jpt, jeta, jphi = A._jets(pp_[keep], pev[keep], n, AXIS_R, None, ptmin=1.0)
    ax_eta, ax_phi, ax_pt = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n)
    for e_, p_, h_, f_ in zip(je, jpt, jeta, jphi):
        if p_ > ax_pt[e_]:
            ax_pt[e_], ax_eta[e_], ax_phi[e_] = p_, h_, f_
    has_axis = np.isfinite(ax_eta) & (np.abs(ax_eta) < AXIS_ETA)
    u_p = unit_of[samp]
    ok = has_axis[u_p] & ch & (pt > ASSOC_PT)
    deta = eta - ax_eta[u_p]
    near = A._dphi(phi, np.nan_to_num(ax_phi[u_p])) < 0.5 * np.pi
    put("dn_near", ok & near, deta, DETA_EDGES)
    put("dn_away", ok & ~near, deta, DETA_EDGES)
    put("dpt_near", ok & near, deta, DETA_EDGES, pt)
    rows = {k: A.samples_to_units(v, unit_of, cs, n) for k, v in out.items()}
    # partons (per unit): final partons and holes, energy per |eta|
    _, peta, _ = A._kin(pp_)
    for tag, s in (("pos", pdat[:, 2] >= 0), ("neg", pdat[:, 2] == -1)):
        rows[f"pe_{tag}"] = A._hist(pev[s], np.abs(peta[s]), ETA_EDGES, n, pp_[s, 0])
    rows.update(key=seed * 10000 + ev_id, window=win, group=seed * 1000 + grp, has_axis=has_axis.astype(float),
                axis_pt=ax_pt)
    return rows


def run(system, model, j=8, force=False):
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"eta_{system}_{model}.npz"
    fs = files(system, model)
    if not fs:
        print(f"eta_flow.py: {system} {model}: no files")
        return None
    if out.exists() and not force:
        with np.load(out) as z:
            if int(z["n_files"]) == len(fs):
                print(f"eta_flow.py: {system} {model}: up to date ({len(fs)} files)")
                return out
    with ProcessPoolExecutor(max_workers=j) as ex:
        res = list(ex.map(file_rows, fs))
    cat = {k: np.concatenate([r[k] for r in res]) for k in res[0]}
    np.savez_compressed(out, **cat, n_files=len(fs), label=SYSTEMS[system][model], eta_edges=ETA_EDGES,
                        deta_edges=DETA_EDGES)
    print(f"eta_flow.py: {system} {model}: {len(fs)} files, {len(cat['key'])} events -> {out}")
    return out


def load(system):
    """{model: dict of arrays} for the models of the system with results, restricted to their common events."""
    d = {}
    for m in SYSTEMS[system]:
        f = OUT / f"eta_{system}_{m}.npz"
        if f.exists():
            with np.load(f) as z:
                d[m] = {k: z[k] for k in z.files}
    if not d:
        return d
    common = set.intersection(*(set(v["key"].tolist()) for v in d.values()))
    for m, v in d.items():
        sel = np.isin(v["key"], list(common))
        order = np.argsort(v["key"][sel])
        d[m] = {k: (a[sel][order] if isinstance(a, np.ndarray) and a.ndim and len(a) == len(sel) else a)
                for k, a in v.items()}
    return d


def mean_err(x, group, sel=None):
    """Mean over the events (rows of x) and its error from the spread of the groups' sums (events sharing a
    medium are one group)."""
    if sel is not None:
        x, group = x[sel], group[sel]
    nev = len(x)
    mu = x.mean(0)
    _, gi = np.unique(group, return_inverse=True)
    gs = np.zeros((gi.max() + 1,) + x.shape[1:])
    np.add.at(gs, gi, x - mu)
    return mu, np.sqrt((gs ** 2).sum(0)) / nev


#: plotting style per model (both systems)
STYLE = {"icol": ("C0", "D", "-"), "icol_job": ("C0", "D", "-"), "cl_noshift": ("C6", "s", "--"),
         "cl_shift": ("C3", "o", "-"), "hyb_orig": ("C2", "^", "-"), "hyb_vac200": ("C8", "^", "-"),
         "partons": ("0.35", "", ":")}


def eta_figure(title):
    """Rows: Au+Au, p+p. Columns: dN_ch/deta (pT > 0.2 GeV), dN_ch/deta (pT > 2 GeV), dE/deta (net, positive -
    negative), per event, folded in |eta|; the partons' net energy in the dE/deta panel."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
    c = 0.5 * (ETA_EDGES[1:] + ETA_EDGES[:-1])
    w = 2.0 * np.diff(ETA_EDGES)                     # folded |eta|: per unit eta
    for i, (system, sname) in enumerate((("auau", "Au+Au 0–10 %"), ("pp", "p+p"))):
        d = load(system)
        if not d:
            continue
        for j, (obs, ylab) in enumerate((("nch", r"$dN_{ch}/d\eta$, $p_T$ > 0.2 GeV"),
                                         ("nhard", r"$dN_{ch}/d\eta$, $p_T$ > 2 GeV"),
                                         ("e", r"$dE/d\eta$ [GeV], all hadrons"))):
            a_ = ax[i, j]
            for m, v in d.items():
                col, mk, ls = STYLE[m]
                mu, er = mean_err(v[f"{obs}_pos"] - v[f"{obs}_neg"], v["group"])
                a_.errorbar(c, mu / w, er / w, fmt=mk + ls, color=col, ms=3.5, lw=1.2, capsize=0,
                            label=f"{SYSTEMS[system][m]}, net")
            if obs == "e":
                v = next(iter(d.values()))
                mu, er = mean_err(v["pe_pos"] - v["pe_neg"], v["group"])
                a_.errorbar(c, mu / w, er / w, fmt=":", color="0.35", lw=1.5, capsize=0,
                            label="partons (final − holes), the same for every model")
            a_.axhline(0, color="0.6", lw=0.8)
            a_.set_xlim(0, 5)
            a_.set_xlabel(r"$|\eta|$")
            a_.set_ylabel(ylab)
            a_.set_title(f"{sname}, jet hadrons only, pTHat 5–9 GeV, {len(v['key'])} events", fontsize=9)
        ax[i, 2].legend(fontsize=7, loc="upper left")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def deta_figure(title):
    """Rows: Au+Au, p+p. Columns: near-side charged hadrons (pT > 0.5 GeV) per leading parton jet in delta-eta,
    the same pT-weighted, and the away side; net (positive - negative)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
    c = 0.5 * (DETA_EDGES[1:] + DETA_EDGES[:-1])
    w = np.diff(DETA_EDGES)
    for i, (system, sname) in enumerate((("auau", "Au+Au 0–10 %"), ("pp", "p+p"))):
        d = load(system)
        if not d:
            continue
        for j, (obs, ylab) in enumerate((("dn_near", r"near side: $dN_{ch}/d\Delta\eta$ per jet, $p_T$ > 0.5 GeV"),
                                         ("dpt_near", r"near side: $d\Sigma p_T/d\Delta\eta$ per jet [GeV]"),
                                         ("dn_away", r"away side: $dN_{ch}/d\Delta\eta$ per jet, $p_T$ > 0.5 GeV"))):
            a_ = ax[i, j]
            for m, v in d.items():
                col, mk, ls = STYLE[m]
                sel = v["has_axis"] > 0
                mu, er = mean_err(v[f"{obs}_pos"] - v[f"{obs}_neg"], v["group"], sel)
                a_.errorbar(c, mu / w, er / w, fmt=mk + ls, color=col, ms=3.5, lw=1.2, capsize=0,
                            label=f"{SYSTEMS[system][m]}, net")
            a_.axhline(0, color="0.6", lw=0.8)
            a_.set_xlim(-4, 4)
            a_.set_xlabel(r"$\Delta\eta = \eta - \eta_{\mathrm{jet}}$ (leading parton jet, R = 0.4, $|\eta_{\mathrm{jet}}|$ < 0.6)")
            a_.set_ylabel(ylab)
            nj = int((next(iter(d.values()))["has_axis"] > 0).sum())
            a_.set_title(f"{sname}, jet hadrons only, pTHat 5–9 GeV, {nj} jets", fontsize=9)
        ax[i, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", help="models (default: all of the system(s))")
    ap.add_argument("--system", choices=("auau", "pp", "both"), default="both")
    ap.add_argument("-j", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    for system in (("auau", "pp") if a.system == "both" else (a.system,)):
        for m in (a.models or SYSTEMS[system]):
            if m in SYSTEMS[system]:
                run(system, m, a.j, a.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
