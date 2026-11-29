#!/usr/bin/env python3
"""
analysis/OO-RHIC/auau_calibration/parton_raa.py -- the parton-level R_AA of the Au+Au chain, from the partons stored in
the jet_frag files (partons/: the final quarks and gluons, holes with pstat -1), against pp_ref's partons, with
auau_raa.py's stitching, weights, stitching rule and errors.  It separates the energy loss from the hadronization:
if the parton level is as high as iColored's hadron level, the excess over the data is the energy loss's.

    python parton_raa.py -j 18 --min-entries 10 --family run1p_bc \\
        --auau-glob '~/prod/AuAu-RHIC_runs/run1p/[bc]/*_hadrons_jet_frag.h5' \\
        --pp-glob '~/prod/OO-RHIC_phys/pp_ref_w*/*_hadrons_jet_frag.h5'    # -> results/parton_raa_<family>_min10.json

Observables (quarks and gluons with pstat >= 0; the holes subtracted with their full momentum):
  - pjet_R{0.2,0.3,0.4}: anti-kT jets of the partons, |eta_jet| < 1 - R, the holes' pT in the cone subtracted; binned
    in 2/3 of the jet pT ("charged-equivalent", auau_raa.py's CHARGED_FRAC) in the charged-jet bins, so that they sit
    next to the hadron-level charged jets without the leading-track cut (auau_raa.py's chjet_R*); _raw without the
    hole subtraction;
  - ppart: the partons' pT spectrum at |eta| < 1, positive minus holes, in auau_raa.py's hadron bins (parton pT; a
    hadron at pT comes from partons at about pT / 0.5-0.7).
No leading-track cut and no hadronization: these are the energy loss's R_AA.
--deposit E: the Au+Au partons as the two-stage hydro's liquefier would leave them (cf. rehadronize_icolored.py
--deposit-soft): in events with units/has_medium, no shower partons (pstat 0, 1) below E GeV lab energy and no hole
subtraction (the holes go to the fluid); p+p unchanged.  Output tag _dep<E>.  Model results, not vetted.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import auau_raa as R  # noqa: E402

A = R.A
PARTON_IDS = (1, 2, 3, 4, 5, 6, 21)
RADII = (0.2, 0.3, 0.4)
DEPOSIT = None                  # --deposit E, set for the Au+Au collect only (forked workers inherit it)


def one_file_partons(path, **_):
    """auau_raa.one_file's return layout, with parton-level observables (one row per event)."""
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
        med = h["units/has_medium"][:n].astype(bool) if "units/has_medium" in h else np.zeros(n, bool)
        po = h["partons/offsets"][: n + 1]
        pdat = h["partons/data"][: po[-1]]
        if "units/hydro_event" in h:
            grp = h["units/hydro_event"][:n].astype(np.int64)
        elif int(h.attrs.get("reuse", 1)) > 1:
            grp = np.arange(n) // int(h.attrs["reuse"])
        else:
            grp = np.arange(n)
    keep = np.ones(n, bool) if ycut else (np.abs(yl) < R.YMAX) | (np.abs(ys) < R.YMAX)
    pev = np.repeat(np.arange(n), np.diff(po))
    qg = np.isin(np.abs(pdat[:, 1]).astype(int), PARTON_IDS)
    pos = qg & (pdat[:, 2] >= 0)
    hole = qg & (pdat[:, 2] == -1)
    p4 = pdat[:, 3:7]
    if DEPOSIT is not None:                     # the liquefier's share goes to the fluid: soft shower partons, holes
        inmed = med[pev]
        pos &= ~(inmed & np.isin(pdat[:, 2], (0, 1)) & (p4[:, 0] < DEPOSIT))
        hole &= ~inmed
    pt, eta, _ = A._kin(p4)
    neg = np.column_stack([pev[hole], p4[hole]]) if hole.any() else np.zeros((0, 5))
    out = {"_hole_mode": np.zeros((n, 1))}
    for R_ in RADII:
        je, jpt, jeta, jphi, jx, jy = A._jets(p4[pos], pev[pos], n, R_, None, ptmin=1.0, full=True)
        jsub = A.subtract_negatives(je, jeta, jphi, jx, jy, neg, R_)
        k = np.abs(jeta) < 1.0 - R_
        out[f"pjet_R{R_}"] = A._hist(je[k], A.CHARGED_FRAC * jsub[k], R.CHJ_EDGES, n)
        out[f"pjet_R{R_}_raw"] = A._hist(je[k], A.CHARGED_FRAC * jpt[k], R.CHJ_EDGES, n)
    mid = np.abs(eta) < 1.0
    sgn = np.where(hole, -1.0, 1.0)
    s = mid & (pos | hole)
    out["ppart"] = A._hist(pev[s], pt[s], R.HAD_EDGES, n, sgn[s])
    return bins, sig, nacc, win, pthat, keep, out, None, grp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True, help="output tag")
    ap.add_argument("--auau-glob", required=True, dest="auau_glob")
    ap.add_argument("--pp-glob", required=True, dest="pp_glob")
    ap.add_argument("--min-entries", type=int, default=10, dest="min_entries")
    ap.add_argument("-j", type=int, default=8)
    ap.add_argument("--deposit", type=float, default=None, metavar="E",
                    help="Au+Au only: drop the shower partons below E GeV and the holes in medium events (two-stage stand-in)")
    a = ap.parse_args(argv)
    global DEPOSIT
    R.one_file = one_file_partons                   # collect() maps the module's one_file (forked workers inherit it)
    fa, fp = R.files(None, None, str(Path(a.auau_glob).expanduser())), R.files(None, None, str(Path(a.pp_glob).expanduser()))
    if not fa or not fp:
        sys.exit("parton_raa.py: no Au+Au or p+p files")
    DEPOSIT = a.deposit
    RA, na, _, wla, _ = R.collect(fa, a.j)
    DEPOSIT = None
    RP, npp, npk, _, _ = R.collect(fp, a.j)
    out = {"family": a.family, "auau_events": na, "auau_files": len(fa), "auau_windows": wla, "pp_events": npp,
           "pp_events_in_cut": npk, "auau_glob": a.auau_glob, "pp_glob": a.pp_glob, "min_entries": a.min_entries,
           "level": "partons (quarks and gluons, pstat >= 0; holes subtracted)", "deposit": a.deposit, "raa": {}}
    for key in [k for k in RA["rows"] if k != "_hole_mode"]:
        e = R.HAD_EDGES if key == "ppart" else R.CHJ_EDGES
        use = R.window_use(R.entries(RA, key), R.entries(RP, key), a.min_entries) if a.min_entries > 0 else None
        a_, ea, _ = R.spectrum(RA, key, use)
        p_, ep, _ = R.spectrum(RP, key, use)
        r = np.divide(a_, p_, out=np.full_like(a_, np.nan), where=p_ > 0)
        er = r * np.sqrt(np.divide(ea, a_, out=np.zeros_like(a_), where=a_ != 0) ** 2
                         + np.divide(ep, p_, out=np.zeros_like(p_), where=p_ > 0) ** 2)
        ta, tp = R.spectrum(RA, key)[0], R.spectrum(RP, key)[0]
        out["raa"][key] = {"edges": e.tolist(), "raa": r.tolist(), "err": np.abs(er).tolist(),
                           "raa_norule": np.divide(ta, tp, out=np.full_like(ta, np.nan), where=tp > 0).tolist(),
                           "auau": a_.tolist(), "pp": p_.tolist(), "auau_err": ea.tolist(), "pp_err": ep.tolist()}
    tag = a.family + (f"_dep{a.deposit:g}" if a.deposit is not None else "")
    fn = R.ROOT / "results" / f"parton_raa_{tag}_min{a.min_entries}.json"
    fn.write_text(json.dumps(out, indent=1))
    print(f"parton_raa.py: {a.family}: {na} Au+Au events ({len(fa)} files), pp_ref {npp} ({npk} in the cut) -> {fn}")
    for k, v in out["raa"].items():
        print(f"  {k:14s} " + " ".join(f"{x:.2f}" if np.isfinite(x) else "  - " for x in v["raa"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
