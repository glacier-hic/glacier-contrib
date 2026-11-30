#!/usr/bin/env python3
"""
analysis/OO-RHIC/hybrid_had/had_compare.py -- jet hadronization models on the same partons: per-event
observables of run 1' part (c) (Au+Au 200 GeV 0-10 %, XS-ISR Type 3, pTHat windows 5-7 and 7-9 GeV), one
row per event and model, for hybrid_had_models_c.ipynb and hybrid_vs_icol_closures_c.ipynb.

    python had_compare.py -j 6                 # every model whose files exist -> results/hybrid_had/<model>.npz
    python had_compare.py -j 6 hyb_orig hyb_remn --force

The models share the events (partons identical event by event: the same seeds and windows), so they are
compared per window, paired on (seed, event): within a window every event has the same weight.  Per event
the observables are averaged over its fragmentation samples (n_frag; Hybrid: in the job, its thermal partons
sampled again per sample), with the negative hadrons counted with weight -1 (rows _neg kept apart):
  - Colorless and Hybrid hadronize the holes themselves (pstat < 0);
  - iColored drops them: its holes + partner copies, hadronized by prod_OO_isr/negative_hadrons.py, come
    from <stem>_hadrons_jet_neg.h5 (each closure has its own partners) and are added to every sample.
Observables (|eta| < 1): pT spectra of h+-, pi+-, K+-, p+pbar, Lambda+Lambdabar, K0S; z = pT / pTHat spectra
of h+- and pi+-; charged anti-kT jets R = 0.2, 0.4 (constituents pT > 0.2 GeV, |eta_jet| < 1 - R) with and
without the negative charged hadrons in the cone subtracted, and pT_jet / pTHat; the same jets with 2/3 of
the parton-level negatives in the cone subtracted instead (the holes, for iColored plus its partner copies;
jet{R}_psub, and the mean subtracted pT per jet: jet{R}_dsub, jet{R}_dpsub); h+- spectra per
HybridHadronization class (+811 reco sh-sh, +812 reco sh-th, +821 strings, +822 strings with a thermal
parton); per event the charged multiplicity and energy at mid-rapidity.  Model results, not vetted.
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

PROD = Path("/home/putschke/prod/AuAu-RHIC_runs")
RH, HY = PROD / "rehad/run1p", PROD / "hybrid"
OUT = _paths.RESULTS / "hybrid_had"

#: iColored's negative hadrons (negative_hadrons.py --pairing random, the 2026-11-28 fix) per closure
NEG = HY / "neg_random"
#: name: (label, jet_frag glob, directory of the negative hadrons for iColored or None)
MODELS = {
    "icol": ("iCol-R (iColored, real remnants, reconnect; n_frag 10)", RH / "icol_remn/c", NEG / "reconnect/c"),
    "icol_job": ("iCol-R in the job (n_frag 1)", PROD / "run1p/c", NEG / "reconnect/c"),
    "icol_reco": ("iColored closure reconnect (rehadronize_icolored.py)", RH / "icol_remn_reco/c", NEG / "reconnect/c"),
    "icol_rglobal": ("iColored closure reconnect_global", RH / "icol_remn_rglobal/c", NEG / "reconnect_global/c"),
    "icol_thermal": ("iColored closure thermal", RH / "icol_remn_thermal/c", NEG / "thermal/c"),
    "icol_fake": ("iColored closure fake", RH / "icol_remn_fake/c", NEG / "fake/c"),
    "icol_negnear": ("iCol-R, negatives paired by the smallest angle (before the fix)", RH / "icol_remn/c",
                     HY / "icol_neg/c"),
    "icol_negfar": ("iCol-R, negatives paired by the largest angle (20 files)", RH / "icol_remn/c",
                    HY / "diag_pairing/farthest/c"),
    "cl_shift": ("Colorless with close-pair shift (CL+CPS)", RH / "cl_shift/c", None),
    "cl_noshift": ("Colorless without shift", RH / "cl_noshift/c", None),
    "hyb_orig": ("Hybrid original-like (no remnants, LBT untagged; n_frag 5)", HY / "run1p_c_orig", None),
    "hyb_fix": ("Hybrid original-like, local negative pass (n_frag 5)", HY / "run1p_c_fix", None),
    "hyb_fix2": ("Hybrid original-like, local negative pass, thermal sampler fixed (n_frag 5)", HY / "run1p_c_fix2", None),
    "hyb_fix3": ("Hybrid original-like, both fixes, heavy junctions as strings (n_frag 5)", HY / "run1p_c_fix3", None),
    "hyb_remn": ("Hybrid with real remnants and LBT tags (n_frag 5)", HY / "run1p_c_remn", None),
}
WINDOWS = ((5.0, 7.0), (7.0, 9.0))
PT_EDGES = np.concatenate([np.arange(0.5, 4.0, 0.5), np.arange(4.0, 10.0, 1.0), [10.0, 12.0]])
Z_EDGES = np.concatenate([np.arange(0.05, 0.6, 0.05), np.arange(0.6, 1.3, 0.1)])
JET_EDGES = np.arange(2.0, 13.0, 1.0)
JZ_EDGES = np.arange(0.0, 1.45, 0.1)
SPECIES = {"ch": None, "pi": (211,), "K": (321,), "p": (2212,), "Lam": (3122,), "K0S": (310,)}
HYB_CLASSES = (811, 812, 821, 822)
JET_R = (0.2, 0.4)


#: the observables a results file holds (2: + jet{R}_psub, jet{R}_dsub, jet{R}_dpsub); an older file is redone
ROWS_VERSION = 2

#: parton-level negatives for the jet subtraction with the charged fraction (jet{R}_psub): the directory whose
#: file of the same name holds partons/ (the holes, the same for every model: identical partons) and, for
#: iColored, hadronization_input/ (its partners, closure by closure), and whether the partner copies are
#: subtracted too (iColored hadronized the partners with the positive hadrons; Colorless and Hybrid: holes only)
CLOSURE_IN = HY / "icol_closure_in"
PSUB = {"icol_rglobal": (CLOSURE_IN / "reconnect_global/c", True),
        "icol_thermal": (CLOSURE_IN / "thermal/c", True),
        "icol_fake": (CLOSURE_IN / "fake/c", True)}
for _m in ("icol", "icol_job", "icol_reco", "icol_negnear", "icol_negfar"):     # closure reconnect: run 1''s input
    PSUB[_m] = (PROD / "run1p/c", True)


def psub_source(model):
    return PSUB.get(model, (PROD / "run1p/c", False))


def parton_negatives(path, psub_dir, partners, ev_id):
    """The holes (+ partner copies) of a file's events from psub_dir's file of the same name: rows
    (unit, E, px, py, pz) with unit the index into ev_id; |eta| < 1.5 only (a jet axis at |eta| < 1 reaches
    1.4 with R = 0.4)."""
    import h5py
    import hdf5plugin  # noqa: F401
    f = Path(psub_dir) / os.path.basename(path)
    with h5py.File(f) as h:
        n2 = int(h.attrs["nunits_written"])
        ev2 = h["units/event"][:n2].astype(np.int64)
        if partners:
            rows = A.negative_partons(h, n2)
        else:
            po = h["partons/offsets"][: n2 + 1]
            d = h["partons/data"][: po[-1]]
            hole = d[:, 2] == -1
            rows = np.column_stack([np.repeat(np.arange(n2), np.diff(po))[hole], d[hole][:, 3:7]])
    if not len(rows):
        return np.zeros((0, 5))
    row = {e: i for i, e in enumerate(ev_id.tolist())}
    u = np.array([row.get(int(e), -1) for e in ev2[rows[:, 0].astype(int)]], int)
    rows = rows[u >= 0].astype(np.float64)
    rows[:, 0] = u[u >= 0]
    _, eta, _ = A._kin(rows[:, 1:5])
    return rows[np.abs(eta) < 1.5]


def subtract_unit_partons(junit, jeta, jphi, jx, jy, rows, R, frac):
    """pT of each jet after subtracting frac x the transverse momenta of its event's parton-level negatives
    inside dR < R of the jet axis (rows per unit, as parton_negatives; jets tagged with their unit)."""
    sx, sy = np.zeros(len(junit)), np.zeros(len(junit))
    if len(rows) and len(junit):
        r = rows[np.argsort(rows[:, 0], kind="stable")]
        u = r[:, 0].astype(int)
        _, eta, phi = A._kin(r[:, 1:5])
        lo, hi = np.searchsorted(u, junit, "left"), np.searchsorted(u, junit, "right")
        for i in np.flatnonzero(hi > lo):
            a, b = lo[i], hi[i]
            inside = np.hypot(eta[a:b] - jeta[i], A._dphi(phi[a:b], jphi[i])) < R
            sx[i] = r[a:b, 2][inside].sum()
            sy[i] = r[a:b, 3][inside].sum()
    return np.hypot(jx - frac * sx, jy - frac * sy)


def neg_file(path, neg_dir):
    if neg_dir is None:
        return None
    f = Path(neg_dir) / os.path.basename(path).replace("_hadrons_jet_frag.h5", "_hadrons_jet_neg.h5")
    return f if f.exists() else None


def files(model):
    _, d, neg_dir = MODELS[model]
    fs = [f for f in sorted(glob.glob(str(d / "*_hadrons_jet_frag.h5")))
          if os.path.exists(f.replace("_hadrons_jet_frag.h5", ".json"))]
    if neg_dir is not None:                      # iColored: only files with their negative hadrons
        fs = [f for f in fs if neg_file(f, neg_dir) is not None]
    return fs


def file_rows(args):
    """One jet_frag file -> per-unit rows (dict of arrays)."""
    path, neg_dir, psub_dir, partners = args
    import h5py
    import hdf5plugin  # noqa: F401
    seed = int(re.search(r"seed(\d+)", os.path.basename(path)).group(1))
    with h5py.File(path) as h:
        n = int(h.attrs["nunits_written"])
        ev_id = h["units/event"][:n].astype(np.int64)
        win = h["units/pthat_bin"][:n].astype(int)
        pthat = h["units/pthat"][:n].astype(float)
        grp = h["units/hydro_event"][:n].astype(np.int64) if "units/hydro_event" in h else np.arange(n) // 20
        sig = np.asarray(h.attrs["pthat_bin_sigma_gen"], float)
        so, uo = h["hadrons/sample_offsets"][:], h["hadrons/unit_offsets"][: n + 1]
        pa, _, pid = B._units(h, n, charged=False, with_pid=True)
        pst = h["hadrons/pstat"][: len(pa)].astype(int)
    nsu, ns, unit_of, cs, samp, _ = A.samples_of(so, uo, n)
    nf = neg_file(path, neg_dir)
    if nf is not None:                           # iColored: holes + partner copies as negative hadrons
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
    mid = np.abs(eta) < 1.0
    neg = pst < 0
    apid = np.abs(pid)
    ch = np.isin(apid, B.charged_ids())
    z = pt / pthat[unit_of[samp]]
    out = {}

    def put(name, sel, x, edges):
        for tag, s in (("pos", sel & ~neg), ("neg", sel & neg)):
            out[f"{name}_{tag}"] = A._hist(samp[s], x[s], edges, ns)

    for sp, ids in SPECIES.items():
        sel = mid & (ch if ids is None else np.isin(apid, ids))
        put(f"pt_{sp}", sel, pt, PT_EDGES)
    put("z_ch", mid & ch, z, Z_EDGES)
    put("z_pi", mid & (apid == 211), z, Z_EDGES)
    for c in HYB_CLASSES:                        # Hybrid's classes (positive hadrons; zero for other models)
        s = mid & ch & (pst == c)
        out[f"pt_ch_{c}"] = A._hist(samp[s], pt[s], PT_EDGES, ns)
    # charged jets: positive charged constituents; the negative charged hadrons in the cone subtracted
    mc = ch & (pt > A.CONST_PTMIN) & (np.abs(eta) < 1.0)
    negrows = np.column_stack([samp[mc & neg], pa[mc & neg]]) if (mc & neg).any() else np.zeros((0, 5))
    prows = parton_negatives(path, psub_dir, partners, ev_id)       # holes (+ partner copies), per unit
    for R in JET_R:
        je, jpt, jeta, jphi, jx, jy = A._jets(pa[mc & ~neg], samp[mc & ~neg], ns, R, None, ptmin=1.0, full=True)
        jsub = A.subtract_negatives(je, jeta, jphi, jx, jy, negrows, R) if len(negrows) else jpt
        jpsub = subtract_unit_partons(unit_of[je], jeta, jphi, jx, jy, prows, R, A.CHARGED_FRAC)
        k = np.abs(jeta) < 1.0 - R
        out[f"jet{R}_raw"] = A._hist(je[k], jpt[k], JET_EDGES, ns)
        out[f"jet{R}_sub"] = A._hist(je[k], jsub[k], JET_EDGES, ns)
        out[f"jet{R}_psub"] = A._hist(je[k], jpsub[k], JET_EDGES, ns)
        # pT subtracted per jet, summed in bins of the raw jet pT (/ jet{R}_raw = the mean per jet)
        out[f"jet{R}_dsub"] = A._hist(je[k], jpt[k], JET_EDGES, ns, (jpt - jsub)[k])
        out[f"jet{R}_dpsub"] = A._hist(je[k], jpt[k], JET_EDGES, ns, (jpt - jpsub)[k])
        jz = jsub[k] / pthat[unit_of[je[k]]]
        out[f"jetz{R}_sub"] = A._hist(je[k], jz, JZ_EDGES, ns)
    # per event at mid-rapidity: charged multiplicity (pT > 0.2) and energy, positive and negative
    for tag, s in (("pos", ~neg), ("neg", neg)):
        sel = mid & ch & (pt > 0.2) & s
        out[f"nch_{tag}"] = np.bincount(samp[sel], minlength=ns).astype(float)[:, None]
        out[f"emid_{tag}"] = np.bincount(samp[mid & s], weights=pa[mid & s, 0], minlength=ns)[:, None]
    rows = {k: A.samples_to_units(v, unit_of, cs, n) for k, v in out.items()}
    rows.update(key=seed * 10000 + ev_id, seed=np.full(n, seed), event=ev_id, window=win, pthat=pthat,
                group=seed * 1000 + grp, sigma=sig[win], n_samples=nsu.astype(float))
    return rows


def run_model(model, j=6, force=False):
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{model}.npz"
    fs = files(model)
    if not fs:
        print(f"had_compare.py: {model}: no files yet")
        return None
    if out.exists() and not force:
        with np.load(out) as z:
            if int(z["n_files"]) == len(fs) and \
                    int(z["rows_version"] if "rows_version" in z.files else 1) == ROWS_VERSION:
                print(f"had_compare.py: {model}: up to date ({len(fs)} files)")
                return out
    neg_dir = MODELS[model][2]
    psub_dir, partners = psub_source(model)
    with ProcessPoolExecutor(max_workers=j) as ex:
        res = list(ex.map(file_rows, [(f, neg_dir, psub_dir, partners) for f in fs]))
    cat = {k: np.concatenate([r[k] for r in res]) for k in res[0]}
    np.savez_compressed(out, **cat, n_files=len(fs), rows_version=ROWS_VERSION, label=MODELS[model][0],
                        pt_edges=PT_EDGES, z_edges=Z_EDGES, jet_edges=JET_EDGES, jz_edges=JZ_EDGES)
    print(f"had_compare.py: {model}: {len(fs)} files, {len(cat['key'])} events -> {out}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", default=list(MODELS), help=f"default: all ({', '.join(MODELS)})")
    ap.add_argument("-j", type=int, default=6)
    ap.add_argument("--force", action="store_true", help="redo even if the file count did not change")
    a = ap.parse_args(argv)
    for m in a.models:
        run_model(m, a.j, a.force)
    return 0


# ---------------------------------------------------------------------------- notebook helpers

def load(models):
    """{model: dict of arrays} for the models with results (had_compare.py run)."""
    d = {}
    for m in models:
        f = OUT / f"{m}.npz"
        if f.exists():
            with np.load(f, allow_pickle=False) as z:
                d[m] = {k: z[k] for k in z.files}
    return d


def align(data, window):
    """The events of one window that every given model has: {model: {key: rows}} in common key order."""
    keys = None
    for r in data.values():
        k = r["key"][r["window"] == window]
        keys = set(k.tolist()) if keys is None else keys & set(k.tolist())
    keys = np.array(sorted(keys), dtype=np.int64)
    out = {}
    for m, r in data.items():
        order = {k: i for i, k in enumerate(r["key"].tolist())}
        idx = np.array([order[k] for k in keys], int)
        out[m] = {k: (v[idx] if getattr(v, "ndim", 0) >= 1 and len(v) == len(r["key"]) else v) for k, v in r.items()}
    return keys, out


def net(r, name):
    """positive - negative rows of observable name (pt_ch, z_pi, ...)."""
    return r[f"{name}_pos"] - r[f"{name}_neg"]


def boot(groups, num, den=None, n_boot=400, seed=1):
    """Per bin: mean of num per event (or, with den, the ratio sum num / sum den) and its stat error from a
    bootstrap over the error groups (the events sharing a reused medium), the same draws for num and den
    (paired: the models see the same events)."""
    _, g = np.unique(groups, return_inverse=True)
    ng = g.max() + 1
    Gn = np.zeros((ng,) + num.shape[1:]); np.add.at(Gn, g, num)
    Gd = None
    if den is not None:
        Gd = np.zeros((ng,) + den.shape[1:]); np.add.at(Gd, g, den)
    cnt = np.bincount(g, minlength=ng).astype(float)
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        c = rng.multinomial(ng, np.full(ng, 1.0 / ng)).astype(float)
        if den is None:
            reps.append(np.tensordot(c, Gn, 1) / max((c * cnt).sum(), 1.0))
        else:
            d_ = np.tensordot(c, Gd, 1)
            reps.append(np.divide(np.tensordot(c, Gn, 1), d_, out=np.full_like(d_, np.nan), where=d_ != 0))
    reps = np.array(reps)
    if den is None:
        central = Gn.sum(0) / cnt.sum()
    else:
        d_ = Gd.sum(0)
        central = np.divide(Gn.sum(0), d_, out=np.full_like(d_, np.nan), where=d_ != 0)
    return central, np.nanstd(reps, axis=0)


if __name__ == "__main__":
    sys.exit(main())
