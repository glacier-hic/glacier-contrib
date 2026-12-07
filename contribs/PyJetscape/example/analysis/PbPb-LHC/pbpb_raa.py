#!/usr/bin/env python3
"""
analysis/PbPb-LHC/pbpb_raa.py -- R_AA of central Pb+Pb 5.02 TeV (0-10 %) in the LHC observables, for the test of
Colorless's close-pair shift at the LHC (arXiv:2204.01163's 2+1D chain).  Model results, not vetted.

    python pbpb_raa.py --aa-glob 'AA/*_hadrons_jet_frag.h5' --pp-glob 'PP/*_hadrons_jet_frag.h5' --tag shift1 -j 16
        -> results/pbpb_raa_<tag>.json

Inputs: jet_frag files of prod_AuAu_0_10_jet/run_prod_jet_single.py (Pb+Pb, hard partons |y| < 1 "any", applied
in the jobs) and run_prod_vacuum.py (p+p, the same cut applied here through parton_y_lead / parton_y_sub), as
produced or re-hadronized from their stored partons (prod_OO_isr/rehadronize_colorless.py, --n-frag N: every
fragmentation is a sub-event, averaged into its event with weight 1/N as in ../AuAu-RHIC/auau_raa.py).  A file
counts when it is finished (its job's .json, or the file says complete / holds events).
One hard scattering per Pb+Pb event, so R_AA(pT) = sum_AA w dN/dpT / sum_pp w dN/dpT with w = sigma_window /
N_window; errors from the summed squared weights per error group (the events sharing a reused hydro event).

Observables (the hard event's hadrons only, no bulk, so no background subtraction):
- had:        charged hadrons |eta| < 1, CMS's bins (1611.01664) from 4.8 GeV;
- chjet_R0.2, chjet_R0.4: charged jets anti-kT, constituents pT > 0.2 GeV, |eta_jet| < 0.9 - R (ALICE,
  2303.00592; no leading-track cut);
- fjet_R0.4:  full jets anti-kT R = 0.4, visible hadrons pT > 0.2 GeV, |eta_jet| < FJ_ETA (ATLAS, 1805.05635,
  measures |y| < 2.8; the stored hadrons reach |eta| < 1.5, so the model's jets stop at |eta| < 1.0);
- ALICE's leading-track cut (a positive charged hadron above pT,lead within dR < R of the jet axis, on the Pb+Pb
  and the p+p jets alike): full jets fjet_R0.2_lead5 (|eta_jet| < 0.5) and fjet_R0.4_lead7 (|eta_jet| < 0.3), as
  ALICE 1909.09718 and 2204.01163 Fig. 6; charged jets chjet_R0.2_lead5 and chjet_R0.4_lead7 (|eta_jet| < 0.9 - R),
  as ALICE 2303.00592's area-based results.
The medium's holes: Colorless's negative pass (hadrons with pstat -1), subtracted at hadron level as JETSCAPE does
(2204.01163 eq. 28): spectra positive - negative, jets of the positive hadrons minus the negative hadrons in the
cone.  Every observable also without the subtraction (suffix _raw).
Per p-hat window also the mean number and summed pT of the positive and the negative (hole) hadrons per
fragmentation (|eta| < 1.5, the stored range): how much the close-pair shift adds.
Per bin the effective number of events n_eff = (sum w)^2 / sum w^2 (neff_aa, neff_pp): below ~20 a few
events from the low windows carry the bin and its error is unreliable.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _pbpb_paths as P  # noqa: E402
import auau_raa as AR  # noqa: E402            (files, spectrum, symbolic: the Au+Au analysis)
import oo_analysis_rhic as A  # noqa: E402     (jets, stitching, histograms)
import oo_bias as B  # noqa: E402              (hadron reading, charged species)

# CMS h+- bins (1611.01664) from 4.8 GeV to 250 GeV
HAD_EDGES = np.array([4.8, 5.6, 6.4, 7.2, 9.6, 12.0, 14.4, 19.2, 24.0, 28.8, 35.2, 41.6, 48.0, 60.8, 73.6, 86.4,
                      103.6, 120.8, 140.0, 165.0, 250.0])
# ALICE charged jets (2303.00592: 20-140 GeV), extended down and up
CHJ_EDGES = np.array([10, 15, 20, 30, 40, 50, 60, 70, 85, 100, 120, 140, 170, 200, 250.0])
# ATLAS R = 0.4 (1805.05635: from 100 GeV), extended down to 20 GeV
FJ_EDGES = np.array([20, 30, 40, 50, 63, 79, 100, 112, 125, 141, 158, 177, 199, 223, 251, 281, 316.0])
CH_RADII = (0.2, 0.4)
CH_ETA = 0.9            # charged jets |eta_jet| < CH_ETA - R (ALICE)
FJ_ETA = 1.0            # full jets |eta_jet| < FJ_ETA
STORE_ETA = 1.5         # the jobs' --eta-max
YMAX = 1.0
# ALICE full jets with a leading track (1909.09718: 40-140 GeV), extended up
FJA_EDGES = np.array([20, 30, 40, 50, 60, 70, 80, 100, 120, 140, 170, 200, 250.0])
EDGES = {"had": HAD_EDGES, "fjet_R0.4": FJ_EDGES, "fjet_R0.2_lead5": FJA_EDGES, "fjet_R0.4_lead7": FJA_EDGES}


def has_lead(je, jeta, jphi, ev_c, pt_c, eta_c, phi_c, R, lead):
    """Whether a charged hadron above lead GeV of the same sample lies within dR < R of each jet axis."""
    hi = pt_c > lead
    ok = np.zeros(len(je), bool)
    if not hi.any() or not len(je):
        return ok
    ev, eta, phi = ev_c[hi].astype(np.int64), eta_c[hi], phi_c[hi]
    o = np.argsort(ev, kind="stable"); ev, eta, phi = ev[o], eta[o], phi[o]
    first = np.searchsorted(ev, je, "left"); cnt = np.searchsorted(ev, je, "right") - first
    jj = np.repeat(np.arange(len(je)), cnt)
    kk = np.repeat(first - np.cumsum(cnt) + cnt, cnt) + np.arange(cnt.sum())
    inside = np.hypot(eta[kk] - jeta[jj], A._dphi(phi[kk], jphi[jj])) < R
    ok[np.unique(jj[inside])] = True
    return ok


def one_file(path):
    import h5py
    import hdf5plugin  # noqa: F401
    with h5py.File(path) as h:
        n = int(h.attrs["nunits_written"])
        sig = np.asarray(h.attrs["pthat_bin_sigma_gen"], float)
        nacc = np.asarray(h.attrs["pthat_bin_n_accepted"], float)
        bins = [tuple(map(float, w)) for w in np.asarray(h.attrs["pthat_bins"]).reshape(-1, 2)]
        win = h["units/pthat_bin"][:n].astype(int)
        pthat = h["units/pthat"][:n].astype(float)
        yl, ys = h["units/parton_y_lead"][:n], h["units/parton_y_sub"][:n]
        ycut = "parton_ymax" in h.attrs
        hole_partons = bool((h["partons/data"][:, 2] == -1).any()) if "partons/data" in h else False
        r = B.read_hadrons(h, n)                        # at the decay level of --decay-to (B.DECAY_TO)
        pa, pid, pst = r["p"], r["pid"], r["pstat"]
        so, uo = r["sample_offsets"], r["unit_offsets"]
        reuse = int(h.attrs.get("reuse", 1))
    grp = np.arange(n) // reuse if reuse > 1 else np.arange(n)
    keep = np.ones(n, bool) if ycut else (np.abs(yl) < YMAX) | (np.abs(ys) < YMAX)
    nsu = np.diff(uo).astype(int)                       # fragmentations per event
    ns = int(uo[n])
    unit_of = np.repeat(np.arange(n), nsu)
    ca = np.diff(so[: ns + 1]).astype(int)              # hadrons per fragmentation
    n_units, n = n, ns                                  # below, "events" are fragmentations
    ev = np.repeat(np.arange(n), ca)
    pt, eta, phi = A._kin(pa)
    ch = np.isin(np.abs(pid), B.charged_ids())
    hneg = pst < 0
    if hole_partons and not hneg.any():
        raise RuntimeError(f"pbpb_raa.py: {path} has hole partons but no hole hadrons (pstat -1)")
    sgn = np.where(hneg, -1.0, 1.0)
    pos = ~hneg

    def neg_rows(sel):
        return np.column_stack([ev[sel], pa[sel]]) if sel.any() else np.zeros((0, 5))

    out = {}
    m = ch & (np.abs(eta) < 1.0)
    out["had"] = A._hist(ev[m], pt[m], HAD_EDGES, n, sgn[m])
    out["had_raw"] = A._hist(ev[m & pos], pt[m & pos], HAD_EDGES, n)
    mc = ch & (pt > A.CONST_PTMIN) & (np.abs(eta) < STORE_ETA)
    mneg_c, mc = mc & hneg, mc & pos
    for R in CH_RADII:
        je, jpt, jeta, jphi, jx, jy = A._jets(pa[mc], ev[mc], n, R, None, ptmin=CHJ_EDGES[0] * 0.5, full=True)
        k = np.abs(jeta) < CH_ETA - R
        je, jpt, jeta, jphi, jx, jy = (x[k] for x in (je, jpt, jeta, jphi, jx, jy))
        jsub = A.subtract_negatives(je, jeta, jphi, jx, jy, neg_rows(mneg_c), R)
        out[f"chjet_R{R}"] = A._hist(je, jsub, CHJ_EDGES, n)
        out[f"chjet_R{R}_raw"] = A._hist(je, jpt, CHJ_EDGES, n)
        lead = 5.0 if R == 0.2 else 7.0
        lk = has_lead(je, jeta, jphi, ev[mc], pt[mc], eta[mc], phi[mc], R, lead)
        out[f"chjet_R{R}_lead{lead:g}"] = A._hist(je[lk], jsub[lk], CHJ_EDGES, n)
    vis = ~np.isin(np.abs(pid), A.INVISIBLE) & (pt > A.CONST_PTMIN) & (np.abs(eta) < STORE_ETA)
    vneg, vis = vis & hneg, vis & pos
    for R in (0.2, 0.4):
        je, jpt, jeta, jphi, jx, jy = A._jets(pa[vis], ev[vis], n, R, None, ptmin=FJ_EDGES[0] * 0.5, full=True)
        k = np.abs(jeta) < (FJ_ETA if R == 0.4 else 0.5)
        je, jpt, jeta, jphi, jx, jy = (x[k] for x in (je, jpt, jeta, jphi, jx, jy))
        jsub = A.subtract_negatives(je, jeta, jphi, jx, jy, neg_rows(vneg), R)
        if R == 0.4:
            out["fjet_R0.4"] = A._hist(je, jsub, FJ_EDGES, n)
            out["fjet_R0.4_raw"] = A._hist(je, jpt, FJ_EDGES, n)
        # ALICE 1909.09718: |eta_jet| < 0.7 - R, leading charged track > 5 (R = 0.2) / 7 GeV (R = 0.4)
        lead = 5.0 if R == 0.2 else 7.0
        a = (np.abs(jeta) < 0.7 - R) & has_lead(je, jeta, jphi, ev[mc], pt[mc], eta[mc], phi[mc], R, lead)
        out[f"fjet_R{R}_lead{lead:g}"] = A._hist(je[a], jsub[a], FJA_EDGES, n)
    # per window: fragmentations, positive / negative hadrons and their summed pT (all stored hadrons)
    nwin = len(bins)
    wsample = win[unit_of]
    mult = np.zeros((nwin, 5))
    np.add.at(mult[:, 0], wsample, 1.0)
    for col, sel in ((1, pos), (3, hneg)):
        np.add.at(mult[:, col], wsample[ev[sel]], 1.0)
        np.add.at(mult[:, col + 1], wsample[ev[sel]], pt[sel])
    if ns != n_units:                                   # fragmentations -> events, weight 1/N
        for key, v in out.items():
            out[key] = A.samples_to_units(v, unit_of, ca, n_units)
    return bins, sig, nacc, win, pthat, keep, out, grp, mult, nsu.mean()


def collect(fs, j):
    """As auau_raa.collect, with this file's observables: -> raw rows and weights, events, events in the cut,
    windows, per-window multiplicities, fragmentations per event."""
    with ProcessPoolExecutor(max_workers=j, **B.pool_kwargs(fs)) as ex:
        res = list(ex.map(one_file, fs))
    wl = sorted({w for r in res for w in r[0]})
    sig_n, nacc = np.zeros(len(wl)), np.zeros(len(wl))
    win, pth, keep, H, grp = [], [], [], {}, []
    mult = np.zeros((len(wl), 5))
    for fi, (bins, sig, na, w, p, kp, o, gr, mu, _) in enumerate(res):
        g = np.array([wl.index(x) for x in bins])
        sig_n[g] += sig * na; nacc[g] += na
        win.append(g[w]); pth.append(p); keep.append(kp)
        grp.append(np.stack([np.full(len(gr), fi), gr], 1))
        mult[g] += mu
        for k, v in o.items():
            H.setdefault(k, []).append(v)
    win, pth, keep = np.concatenate(win), np.concatenate(pth), np.concatenate(keep)
    w, _, _, gwin, _, _ = A.stitch_pieces(wl, win, pth, sig_n / np.maximum(nacc, 1))
    w = w * keep
    _, gidx = np.unique(np.concatenate(grp), axis=0, return_inverse=True)
    gidx = gidx.ravel()
    raw = {"w": w, "keep": keep, "gwin": np.asarray(gwin, int), "wl": wl, "gidx": gidx,
           "ng": int(gidx.max()) + 1 if len(gidx) else 0, "rows": {k: np.concatenate(v) for k, v in H.items()}}
    nfrag = float(np.mean([r[9] for r in res]))
    return raw, len(win), int(keep.sum()), wl, mult, nfrag


def mult_table(wl, mult):
    return [{"window": list(w), "fragmentations": int(m[0]),
             "pos_per_frag": m[1] / max(m[0], 1), "pos_pt_per_frag": m[2] / max(m[0], 1),
             "neg_per_frag": m[3] / max(m[0], 1), "neg_pt_per_frag": m[4] / max(m[0], 1)} for w, m in zip(wl, mult)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aa-glob", required=True, dest="aa_glob", help="glob of the Pb+Pb jet_frag files")
    ap.add_argument("--pp-glob", required=True, dest="pp_glob", help="glob of the p+p jet_frag files")
    ap.add_argument("--tag", required=True, help="output tag: results/pbpb_raa_<tag>.json")
    ap.add_argument("-j", type=int, default=8)
    B.add_decay_to_option(ap)
    a = ap.parse_args(argv)
    B.set_decay_to(a)
    fa, fp = AR.files(a.aa_glob), AR.files(a.pp_glob)
    if not fa or not fp:
        sys.exit(f"pbpb_raa.py: no finished files ({len(fa)} Pb+Pb in {a.aa_glob}, {len(fp)} p+p in {a.pp_glob})")
    RA, na, _, wla, ma, nfa = collect(fa, a.j)
    RP, npp, npk, wlp, mp, nfp = collect(fp, a.j)
    out = {"tag": a.tag, "aa_events": na, "aa_files": len(fa), "aa_windows": wla, "aa_nfrag": nfa,
           "pp_events": npp, "pp_events_in_cut": npk, "pp_nfrag": nfp,
           "aa_glob": AR.symbolic(a.aa_glob, a.aa_glob, ""), "pp_glob": AR.symbolic(a.pp_glob, a.pp_glob, ""),
           "decay_to": repr(B.DECAY_TO), "hole_subtraction": "hadron level (pstat < 0 hadrons)",
           "acceptance": {"had": "|eta| < 1", "chjet": f"|eta_jet| < {CH_ETA} - R", "fjet": f"|eta_jet| < {FJ_ETA}",
                          "fjet_lead": "|eta_jet| < 0.7 - R, leading charged > 5 (R 0.2) / 7 GeV (R 0.4), Pb+Pb and p+p",
                          "chjet_lead": f"|eta_jet| < {CH_ETA} - R, leading charged > 5 (R 0.2) / 7 GeV (R 0.4), Pb+Pb and p+p"},
           "mult_aa": mult_table(wla, ma), "mult_pp": mult_table(wlp, mp), "raa": {}}
    for key in RA["rows"]:
        e = EDGES.get(key.replace("_raw", ""), CHJ_EDGES)
        a_, ea, ea_ev = AR.spectrum(RA, key); p_, ep, ep_ev = AR.spectrum(RP, key)
        r = np.divide(a_, p_, out=np.full_like(a_, np.nan), where=p_ > 0)
        er, er_ev = (r * np.sqrt(np.divide(x, a_, out=np.zeros_like(a_), where=a_ > 0) ** 2
                                 + np.divide(y, p_, out=np.zeros_like(p_), where=p_ > 0) ** 2)
                     for x, y in ((ea, ep), (ea_ev, ep_ev)))
        res = {"edges": e.tolist(), "raa": r.tolist(), "err": er.tolist(), "err_event": er_ev.tolist(),
               "aa": a_.tolist(), "aa_err": ea.tolist(), "pp": p_.tolist(), "pp_err": ep.tolist()}
        for t, s_, e_ in (("aa", a_, ea_ev), ("pp", p_, ep_ev)):
            res[f"neff_{t}"] = np.round(np.divide(s_ ** 2, e_ ** 2, out=np.zeros_like(s_), where=e_ > 0), 1).tolist()
        out["raa"][key] = res
    P.RESULTS.mkdir(exist_ok=True)
    fn = P.RESULTS / f"pbpb_raa_{a.tag}.json"
    fn.write_text(json.dumps(out, indent=1))
    print(f"{a.tag}: {na} Pb+Pb events ({len(fa)} files, n_frag {nfa:g}); p+p {npp} events ({npk} in |y| < {YMAX:g}, "
          f"n_frag {nfp:g}) -> {fn}")
    for k, v in out["raa"].items():
        print(f"  {k:16s} " + " ".join(f"{x:.2f}" if np.isfinite(x) else "  - " for x in v["raa"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
