#!/usr/bin/env python3
"""
analysis/PbPb-LHC/fetch_data.py -- download the HEPData tables of the LHC Pb+Pb 5.02 TeV R_AA that
pbpb_shift_lhc.ipynb compares with, and parse them.

    python fetch_data.py            # data/hepdata/*.yaml (raw, git-ignored) and refs/lhc_raa.json (parsed)
    python fetch_data.py --offline  # parse the stored YAML only

refs/lhc_raa.json: per data set the pT bins (lo, hi; ALICE's charged jets give bin centres only, the edges
are rebuilt from them), R_AA, the statistical error, the point-to-point systematic error (symmetrised:
the mean of plus and minus where asymmetric; several systematic components added in quadrature) and the
normalisation uncertainty (T_AA, luminosity: correlated over pT), with the acceptance and centrality.
    cms_h_0_10      CMS charged hadrons, |eta| < 1, 0-10 %                 (1611.01664, ins1496050, Table 14)
    alice_h_0_5     ALICE charged hadrons, |eta| < 0.8, 0-5 %              (1802.09145, ins1657384, Table 8)
    alice_h_5_10    the same, 5-10 %
    alice_chjet_R0.2, alice_chjet_R0.4   ALICE charged jets, ML background, |eta_jet| < 0.9 - R, 0-10 %
                                                                           (2303.00592, ins2637686, Fig. 4a/4b top ML)
    atlas_jet_R0.4  ATLAS jets R = 0.4, |y| < 2.8, 0-10 %                  (1805.05635, ins1673184, Table 19)
    alice_fjet_R0.2_lead5, alice_fjet_R0.4_lead7   ALICE full jets, |eta_jet| < 0.7 - R, leading charged track > 5 / 7 GeV
                    in Pb+Pb and p+p, 0-10 % (1909.09718, ins1755387, Tables 30, 31; 2204.01163 Fig. 6 compares R = 0.4)
    alice_chjet_R0.2_ab_lead5, alice_chjet_R0.4_ab_lead7   ALICE charged jets, area-based subtraction with a leading
                    track > 5 / 7 GeV, 0-10 % (2303.00592, Fig. 4a/4b top AB)
The p+p references (spectra, for the check of the PP19 reference; "units" and "quantity" as HEPData gives them):
    cms_h_pp        CMS charged hadrons p+p, |eta| < 1: (1/N) E d3N/dp3 [GeV^-2], from the cross section / 70 mb
                                                                           (1611.01664, ins1496050, Table 7)
    atlas_jet_pp_y0_03, _y03_08, _y08_12   ATLAS jets R = 0.4 p+p, d2sigma/dpT dy [nb/GeV] at |y| < 0.3, 0.3-0.8, 0.8-1.2
                                                                           (1805.05635, ins1673184, Tables 5, 6, 7)
    alice_fjet_pp_R0.2_lead5, alice_fjet_pp_R0.4_lead7   ALICE full jets p+p, d2sigma/dpT deta [mb/GeV], |eta_jet| < 0.5 / 0.3,
                    leading charged track > 5 / 7 GeV (1909.09718, ins1755387, Tables 22, 24)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import urllib.parse
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "hepdata"
OUT = HERE / "refs" / "lhc_raa.json"
#: name: (record, table, column, label, reference)
SETS = {
    "cms_h_0_10": ("ins1496050", "Table 14", 0, "CMS h± 0–10 %, |η|<1", "1611.01664"),
    "alice_h_0_5": ("ins1657384", "Table 8", 0, "ALICE h± 0–5 %, |η|<0.8", "1802.09145"),
    "alice_h_5_10": ("ins1657384", "Table 8", 1, "ALICE h± 5–10 %, |η|<0.8", "1802.09145"),
    "alice_chjet_R0.2": ("ins2637686", "Figure 4a top ML", 0, "ALICE charged jets R=0.2, 0–10 %, |η|<0.7", "2303.00592"),
    "alice_chjet_R0.4": ("ins2637686", "Figure 4b top ML", 0, "ALICE charged jets R=0.4, 0–10 %, |η|<0.5", "2303.00592"),
    "atlas_jet_R0.4": ("ins1673184", "Table 19", 0, "ATLAS jets R=0.4, 0–10 %, |y|<2.8", "1805.05635"),
    "alice_fjet_R0.2_lead5": ("ins1755387", "Table 30", 0, "ALICE full jets R=0.2, 0–10 %, |η|<0.5, lead > 5 GeV", "1909.09718"),
    "alice_fjet_R0.4_lead7": ("ins1755387", "Table 31", 0, "ALICE full jets R=0.4, 0–10 %, |η|<0.3, lead > 7 GeV", "1909.09718"),
    "alice_chjet_R0.2_ab_lead5": ("ins2637686", "Figure 4a top AB", 0, "ALICE charged jets R=0.2, 0–10 %, AB, lead > 5 GeV", "2303.00592"),
    "alice_chjet_R0.4_ab_lead7": ("ins2637686", "Figure 4b top AB", 0, "ALICE charged jets R=0.4, 0–10 %, AB, lead > 7 GeV", "2303.00592"),
    # p+p references
    "cms_h_pp": ("ins1496050", "Table 7", 0, "CMS h± p+p, |η|<1", "1611.01664"),
    "atlas_jet_pp_y0_03": ("ins1673184", "Table 5", 0, "ATLAS jets R=0.4 p+p, |y|<0.3", "1805.05635"),
    "atlas_jet_pp_y03_08": ("ins1673184", "Table 6", 0, "ATLAS jets R=0.4 p+p, 0.3<|y|<0.8", "1805.05635"),
    "atlas_jet_pp_y08_12": ("ins1673184", "Table 7", 0, "ATLAS jets R=0.4 p+p, 0.8<|y|<1.2", "1805.05635"),
    "alice_fjet_pp_R0.2_lead5": ("ins1755387", "Table 22", 0, "ALICE full jets R=0.2 p+p, |η|<0.5, lead > 5 GeV", "1909.09718"),
    "alice_fjet_pp_R0.4_lead7": ("ins1755387", "Table 24", 0, "ALICE full jets R=0.4 p+p, |η|<0.3, lead > 7 GeV", "1909.09718"),
}
#: labels of the normalisation uncertainties (correlated over pT), lower case
NORM = ("sys,taa", "sys,lumi", "sys taa uncertainty", "sys luminosity uncertainty", "sys,lumi+taa")


def raw_path(rec, table):
    return RAW / f"{rec}_{table.replace(' ', '_')}.yaml"


def download(rec, table):
    """HEPData's table download (curl: HEPData refuses Python's urllib clients)."""
    url = f"https://www.hepdata.net/download/table/{rec}/{urllib.parse.quote(table)}/yaml"
    text = subprocess.run(["curl", "-sfL", url], check=True, capture_output=True, text=True, timeout=120).stdout
    raw_path(rec, table).write_text(text)
    return text


def _err(e, value):
    """(size, kind) of one HEPData error entry: kind stat / norm / sys."""
    lab = e.get("label", "").lower()
    if "symerror" in e:
        s = e["symerror"]
        x = float(str(s).rstrip("%")) / 100 * value if isinstance(s, str) and s.endswith("%") else float(s)
    else:
        x = 0.5 * (abs(float(e["asymerror"]["plus"])) + abs(float(e["asymerror"]["minus"])))
    kind = "stat" if "stat" in lab else "norm" if lab in NORM or "taa" in lab or "lumi" in lab else "sys"
    return abs(x), kind


def parse(text, col):
    d = yaml.safe_load(text)
    xs = d["independent_variables"][0]["values"]
    if "low" in xs[0]:
        lo = np.array([float(x["low"]) for x in xs]); hi = np.array([float(x["high"]) for x in xs])
    else:                                       # bin centres only (ALICE charged jets): edges chained back from the
        c = np.array([float(x["value"]) for x in xs])    # last bin, lo = 2 c - hi (exact for ..., 70, 85, 100, 120, 140 and
        lo, hi = np.zeros(len(c)), np.zeros(len(c))      # the area-based tables' first bin 40-60)
        hi[-1] = c[-1] + 0.5 * (c[-1] - c[-2])
        for i in range(len(c) - 1, -1, -1):
            lo[i] = 2 * c[i] - hi[i]
            if i > 0:
                hi[i - 1] = lo[i]
    dv = d["dependent_variables"][col]
    q = {x["name"]: x["value"] for x in dv.get("qualifiers", [])}
    pts = []
    for a, b, v in zip(lo, hi, dv["values"]):
        if v["value"] in ("-", None):
            continue
        val = float(v["value"])
        parts = {"stat": [], "sys": [], "norm": []}
        for e in v.get("errors", []):
            x, k = _err(e, val)
            parts[k].append(x)
        pts.append({"lo": float(a), "hi": float(b), "value": val,
                    **{k: float(np.sqrt(np.sum(np.square(x)))) for k, x in parts.items()}})
    hd = dv.get("header", {})
    q = {**q, "quantity": str(hd.get("name", "")), "units": str(hd.get("units", ""))}
    return pts, q


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="parse the stored YAML only")
    a = ap.parse_args(argv)
    RAW.mkdir(parents=True, exist_ok=True)
    out = {"_doc": "LHC Pb+Pb 5.02 TeV R_AA and the p+p references from HEPData (fetch_data.py): lo, hi, value, stat, "
                   "sys (point-to-point), norm (T_AA and luminosity, correlated over pT); qualifiers incl. quantity "
                   "and units", "sets": {}}
    for name, (rec, table, col, label, ref) in SETS.items():
        p = raw_path(rec, table)
        text = p.read_text() if (a.offline or p.exists()) else download(rec, table)
        pts, q = parse(text, col)
        out["sets"][name] = {"label": label, "arxiv": ref, "hepdata": f"{rec}, {table}", "qualifiers": q, "points": pts}
        print(f"{name:18s} {len(pts):3d} points, {pts[0]['lo']:g}-{pts[-1]['hi']:g} GeV  {q}")
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print("->", OUT)


if __name__ == "__main__":
    raise SystemExit(main())
