#!/usr/bin/env python3
"""
analysis/AuAu-RHIC/bulk_2d_vs_3d/dndeta.py -- charged dN/deta of central Au+Au 200 GeV from the two
media of the one-leg jet driver, against PHOBOS 0-10 %.

    python dndeta.py --data DIR          # DIR from run_samples.sh: DIR/b2d/, DIR/b3d/bulk/
    -> results/bulk_2d_vs_3d.json
    python dndeta.py --add-2d KEY DIR    # one more 2D sample (DIR/b2d/ or DIR), e.g. another TRENTo
                                         # setting, added as KEY to the existing JSON (the rest kept)

* 3D (3dMCGlauber + 3+1D MUSIC, config/AuAu_JS_tune_AA22_3d.xml, b < 4.7 fm): the charged hadrons
  of each event in eta bins (-5.4 .. 5.4, 0.2 wide), and at |eta| < 1 and |eta| < 0.5.  As a check
  of the 2D method below, also sum(pT/mT) of the hadrons at |y| < 0.5 (= dN/deta(0) for a source
  that is flat in y near 0).
* 2D (TRENTo + free streaming + 2+1D MUSIC, config/AuAu_SIMS_2d_AA22.xml, TRENTo 0-10 %): the medium
  is boost-invariant: MUSIC's 2+1D surface elements carry one unit of eta_s (DETA = 1 in its
  boost-invariant Cornelius), and iSS (hydro_mode 2) emits every hadron at its cell's eta_s = 0, with
  y - eta_s up to +-3 (sample_y_minus_eta_s_range).  So a sample is the yield of one unit of eta_s
  (W = 1), not an event in eta (iSS's eta_s_LB / eta_s_RB are not used).  dN/dy = N / W, and dN/deta at eta = 0
  = (1/W) sum over the charged hadrons of pT/mT (each hadron boosted to y = 0, where
  dy/deta = pT/mT).  Counting a 2D file at |eta| < 1 directly is wrong (printed for reference).
* PHOBOS, PRC 83, 024913 (2011): Table V (tracklets, |eta| < 1, 90 % C.L. systematic) and Fig. 18
  (refs/phobos_auau200/phobos_auau200_dndeta.json), 0-10 % as the average of the 0-3, 3-6 and
  6-10 % bins weighted by their widths (3, 3, 4).

Charged: jetscape.hadrons_h5.CHARGED, the stable charged species after iSS's decays (the SMASH list,
decay_smash_list 1 in config/hadronize.xml), the same in both media.  No hadronic afterburner.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

HERE = Path(__file__).resolve().parent
AUAU = HERE.parent
sys.path.insert(0, str(AUAU.parents[2] / "python"))        # contribs/PyJetscape/python
from jetscape.hadrons_h5 import CHARGED  # noqa: E402

CH = np.asarray(sorted({abs(int(x)) for x in CHARGED}))
EDGES = np.linspace(-5.4, 5.4, 55)                          # 0.2 wide
PHOBOS_JSON = AUAU / "refs" / "phobos_auau200" / "phobos_auau200_dndeta.json"
PHOBOS_BINS = (("0-3", 3), ("3-6", 3), ("6-10", 4))         # 0-10 %, weighted by width


def phobos_0_10() -> dict:
    """PHOBOS 0-10 %: Table V mid-rapidity, N_part, and Fig. 18's points (eta, value, sys band)."""
    b = json.loads(PHOBOS_JSON.read_text())["bins"]
    wsum = sum(w for _, w in PHOBOS_BINS)
    avg = lambda f: sum(w * f(b[k]) for k, w in PHOBOS_BINS) / wsum      # noqa: E731
    pts = [b[k]["points"] for k, _ in PHOBOS_BINS]
    out = {"mid_eta1": avg(lambda x: x["table_mid"]), "mid_eta1_sys": avg(lambda x: x["table_mid_err"]),
           "npart": avg(lambda x: x["npart"]), "nch_5p4": avg(lambda x: x["table_nch_5p4"]),
           "fig18": {"eta": [], "value": [], "sys_lo": [], "sys_hi": []}}
    for i in range(len(pts[0])):
        out["fig18"]["eta"].append(sum(w * p[i]["eta"] for p, (_, w) in zip(pts, PHOBOS_BINS)) / wsum)
        for k in ("value", "sys_lo", "sys_hi"):
            out["fig18"][k].append(sum(w * p[i][k] for p, (_, w) in zip(pts, PHOBOS_BINS)) / wsum)
    out["source"] = ("PHOBOS, PRC 83, 024913 (2011), arXiv:1011.1940: Table V and Fig. 18, 0-10 % as the "
                     "width-weighted average of 0-3, 3-6, 6-10 %")
    return out


def _kinematics(p):
    pt = np.hypot(p[:, 1], p[:, 2])
    pabs = np.sqrt(pt ** 2 + p[:, 3] ** 2)
    eta = 0.5 * np.log(np.maximum(pabs + p[:, 3], 1e-12) / np.maximum(pabs - p[:, 3], 1e-12))
    y = 0.5 * np.log(np.maximum(p[:, 0] + p[:, 3], 1e-12) / np.maximum(p[:, 0] - p[:, 3], 1e-12))
    mt = np.sqrt(pt ** 2 + np.maximum(p[:, 0] ** 2 - pabs ** 2, 0.0))
    return pt, eta, y, pt / np.maximum(mt, 1e-12)


def samples(files):
    """Per sample (event): charged eta histogram, |eta|<1 and <0.5 densities, sum pT/mT (all and |y|<0.5),
    the number of charged hadrons; and the hadronization XMLs of the files."""
    rows = {"hist": [], "eta1": [], "eta05": [], "jac_all": [], "jac_y05": [], "n": [], "mean_pt": [],
            "ywin": []}
    window = set()
    for fn in files:
        with h5py.File(fn, "r") as f:
            p = f["hadrons/p"][:].astype(np.float64)
            ch = np.isin(np.abs(f["hadrons/pid"][:]), CH)
            so, uo = f["hadrons/sample_offsets"][:], f["hadrons/unit_offsets"][:]
            xml = f.attrs.get("hadronize_xml", "")
            # run_prod_jet_single.py --bulk-2d-ymax: a complete boost-invariant event at |eta| < ywin
            # (0 or absent: the yield of one unit of eta_s, emitted at eta_s = 0)
            ywin = float(f.attrs.get("bulk_y_window", 0.0))
        xml = xml.decode() if isinstance(xml, bytes) else str(xml)
        window.add(xml)
        pt, eta, y, jac = _kinematics(p)
        for s in range(uo[-1]):
            sl = slice(so[s], so[s + 1])
            c = ch[sl]
            e = eta[sl][c]
            rows["hist"].append(np.histogram(e, EDGES)[0])
            rows["eta1"].append(np.count_nonzero(np.abs(e) < 1) / 2.0)
            rows["eta05"].append(np.count_nonzero(np.abs(e) < 0.5) / 1.0)
            rows["jac_all"].append(jac[sl][c].sum())
            rows["jac_y05"].append(jac[sl][c & (np.abs(y[sl]) < 0.5)].sum())
            rows["n"].append(np.count_nonzero(c))
            rows["mean_pt"].append(pt[sl][c].mean() if c.any() else np.nan)
            rows["ywin"].append(ywin)
    return {k: np.asarray(v, dtype=float) for k, v in rows.items()}


def mean_err(x):
    x = np.asarray(x, dtype=float)
    return float(np.nanmean(x)), float(np.nanstd(x, ddof=1) / np.sqrt(np.count_nonzero(~np.isnan(x))))


def trento_inputs(files) -> dict:
    """TRENTo's <TransInputs> attributes of the job XMLs next to the files (bulk_seedN.xml): the
    setting the sample was made with, e.g. {'fluctuation': '0.907029', 'nucleon-min-dist': '1.437426'}."""
    import xml.etree.ElementTree as ET
    seen = set()
    for fn in files:
        x = Path(fn).with_name(Path(fn).name.split("_hadrons")[0] + ".xml")
        if x.exists():
            t = ET.parse(x).getroot().find("IS/Trento/TransInputs")
            if t is not None:
                seen.add(tuple(sorted(t.attrib.items())))
    if len(seen) > 1:
        sys.exit(f"dndeta.py: the files mix TRENTo settings {sorted(seen)}")
    return dict(seen.pop()) if seen else {}


def file_attrs(files, *keys) -> dict:
    """The values of the files' attributes (prod_user_xml, prod_platform, ...), joined when they differ."""
    out = {}
    for k in keys:
        vals = set()
        for fn in files:
            with h5py.File(fn, "r") as f:
                v = f.attrs.get(k, "")
            vals.add(v.decode() if isinstance(v, bytes) else str(v))
        out[k] = ", ".join(sorted(vals))
    return out


def entry_2d(files, ph, config) -> dict:
    """A 2D sample of complete boost-invariant events at |eta| < 1 (--bulk-2d-ymax >= 1), counted as the 3D
    ones: dN/deta in eta bins, at |eta| < 1 and < 0.5, and dN/deta(0) from sum pT/mT at |y| < 0.5."""
    d = samples(files)
    ywins = set(d["ywin"].tolist())
    if len(ywins) > 1:
        sys.exit(f"dndeta.py: the 2D files mix bulk windows {sorted(ywins)}: one kind per sample")
    if min(ywins) < 1.0:
        sys.exit(f"dndeta.py: the 2D files are complete only at |eta| < {min(ywins):g}; PHOBOS's is |eta| < 1")
    e1, e1e = mean_err(d["eta1"])
    e05, e05e = mean_err(d["eta05"])
    jy, jye = mean_err(d["jac_y05"])
    h = d["hist"] / np.diff(EDGES)
    return {"events": int(len(d["n"])), "files": len(files), "bulk_y_window": min(ywins),
            "dndeta": h.mean(0).tolist(), "dndeta_err": (h.std(0, ddof=1) / np.sqrt(len(h))).tolist(),
            "eta1": e1, "eta1_err": e1e, "eta05": e05, "eta05_err": e05e,
            "dndeta0": jy, "dndeta0_err": jye, "mean_pt": mean_err(d["mean_pt"])[0],
            "ratio_phobos": e1 / ph["mid_eta1"], "config": config,
            # per event, for paired differences between samples of the same seeds
            "eta1_per_event": d["eta1"].tolist()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ.get("BULK_2D3D_DATA"),
                    help="run_samples.sh's --out (default $BULK_2D3D_DATA)")
    ap.add_argument("--eta-s-width", type=float, default=1.0, dest="width",
                    help="the eta_s width W a 2D sample stands for (default 1: MUSIC's 2+1D surface elements "
                         "carry one unit of eta_s)")
    ap.add_argument("--out", default=str(HERE / "results" / "bulk_2d_vs_3d.json"))
    ap.add_argument("--add-2d", nargs=2, action="append", default=[], metavar=("KEY", "DIR"),
                    help="add the 2D sample in DIR/b2d/ (or DIR) as KEY to the existing --out JSON, keeping "
                         "the rest (repeatable; e.g. 2d_v2 for config/AuAu_SIMS_2d_AA22_v2.xml)")
    a = ap.parse_args(argv)
    if a.add_2d and not a.data:
        res = json.loads(Path(a.out).read_text())
        for key, dd in a.add_2d:
            files = sorted(glob.glob(str(Path(dd) / "b2d" / "*_bulk_bg.h5"))) or \
                    sorted(glob.glob(str(Path(dd) / "*_bulk_bg.h5")))
            if not files:
                sys.exit(f"dndeta.py: no *_bulk_bg.h5 in {dd}/b2d or {dd}")
            at = file_attrs(files, "prod_user_xml", "prod_platform")
            e = entry_2d(files, res["phobos_0_10"],
                         f"{Path(at['prod_user_xml']).name} --bulk-only --fs-gpu --bulk-2d-ymax 1")
            e["trento"] = trento_inputs(files)
            e["platform"] = at["prod_platform"]
            res[key] = e
            res["inputs"][key] = len(files)
            print(f"{key}: {e['events']} events, TRENTo {e['trento']}, dN_ch/deta |eta|<1 = {e['eta1']:.1f} +- "
                  f"{e['eta1_err']:.1f} ({e['ratio_phobos']:.3f} x PHOBOS), |eta|<0.5 = {e['eta05']:.1f}, "
                  f"dN/deta(0) = {e['dndeta0']:.1f}")
        Path(a.out).write_text(json.dumps(res, indent=1))
        print("->", a.out)
        return 0
    if not a.data:
        sys.exit("dndeta.py: give --data DIR (run_samples.sh's --out) or set BULK_2D3D_DATA")
    data = Path(a.data)
    f2d = sorted(glob.glob(str(data / "b2d" / "*_bulk_bg.h5")))
    f3d = sorted(glob.glob(str(data / "b3d" / "bulk" / "*_bulk_bg.h5")))
    ph = phobos_0_10()
    res = {"phobos_0_10": ph, "eta_edges": EDGES.tolist(), "inputs": {"b2d": len(f2d), "b3d": len(f3d)},
           "data_pattern": {"b2d": "$BULK_2D3D_DATA/b2d/*_bulk_bg.h5",
                            "b3d": "$BULK_2D3D_DATA/b3d/bulk/*_bulk_bg.h5"}}
    print(f"PHOBOS 0-10 %: dN_ch/deta(|eta| < 1) = {ph['mid_eta1']:.1f} +- {ph['mid_eta1_sys']:.1f} "
          f"(90 % C.L.), N_part {ph['npart']:.0f}")
    if f2d:
        d = samples(f2d)
        ywins = set(d["ywin"].tolist())
        if len(ywins) > 1:
            sys.exit(f"dndeta.py: the 2D files mix bulk windows {sorted(ywins)}: one kind per sample")
    if f2d and 0 < min(ywins) < 1.0:
        sys.exit(f"dndeta.py: the 2D files are complete only at |eta| < {min(ywins):g}; PHOBOS's is |eta| < 1")
    if f2d and min(ywins) >= 1.0:
        # complete boost-invariant events at |eta| < ywin (--bulk-2d-ymax): counted as the 3D ones
        res["2d"] = e = entry_2d(f2d, ph, "config/AuAu_SIMS_2d_AA22.xml (TRENTo SIMS, 0-10 %), --bulk-only "
                                          "--fs-gpu (--bulk-2d-ymax: complete events at |eta| < 1)")
        print(f"2D: {e['events']} events (complete at |eta| < {e['bulk_y_window']:g}), dN_ch/deta |eta|<1 = "
              f"{e['eta1']:.1f} +- {e['eta1_err']:.1f} ({e['ratio_phobos']:.3f} x PHOBOS), |eta|<0.5 = "
              f"{e['eta05']:.1f}, dN/deta(0) from sum pT/mT at |y|<0.5 = {e['dndeta0']:.1f}")
    elif f2d:
        mid, err = mean_err(d["jac_all"] / a.width)
        dndy, dndy_e = mean_err(d["n"] / a.width)
        res["2d"] = {"events": int(len(d["n"])), "files": len(f2d), "eta_s_width": a.width,
                     "dndeta0": mid, "dndeta0_err": err, "dndy": dndy, "dndy_err": dndy_e,
                     "mean_pt": mean_err(d["mean_pt"])[0], "ratio_phobos": mid / ph["mid_eta1"],
                     "slice_counts_not_dndeta": {"eta1": float(d["eta1"].mean()), "eta05": float(d["eta05"].mean())},
                     "config": "config/AuAu_SIMS_2d_AA22.xml (TRENTo SIMS, 0-10 %), --bulk-only --fs-gpu"}
        print(f"2D: {len(d['n'])} events, dN_ch/deta(0) = {mid:.1f} +- {err:.1f} "
              f"({mid / ph['mid_eta1']:.3f} x PHOBOS), dN_ch/dy = {dndy:.1f}")
    if f3d:
        d = samples(f3d)
        h = d["hist"] / np.diff(EDGES)
        e1, e1e = mean_err(d["eta1"])
        e05, e05e = mean_err(d["eta05"])
        jy, jye = mean_err(d["jac_y05"])
        res["3d"] = {"events": int(len(d["n"])), "files": len(f3d), "dndeta": h.mean(0).tolist(),
                     "dndeta_err": (h.std(0, ddof=1) / np.sqrt(len(h))).tolist(),
                     "eta1": e1, "eta1_err": e1e, "eta05": e05, "eta05_err": e05e,
                     "jacobian_check_y05": jy, "jacobian_check_y05_err": jye,
                     "nch_5p4": float(d["hist"][:, :].sum(1).mean()),
                     "mean_pt": mean_err(d["mean_pt"])[0], "ratio_phobos": e1 / ph["mid_eta1"],
                     "config": "config/AuAu_JS_tune_AA22_3d.xml (b < 4.7 fm), run_bulk.sh"}
        print(f"3D: {len(d['n'])} events, dN_ch/deta |eta|<1 = {e1:.1f} +- {e1e:.1f} "
              f"({e1 / ph['mid_eta1']:.3f} x PHOBOS), |eta|<0.5 = {e05:.1f}; check sum pT/mT at "
              f"|y|<0.5 = {jy:.1f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("->", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
