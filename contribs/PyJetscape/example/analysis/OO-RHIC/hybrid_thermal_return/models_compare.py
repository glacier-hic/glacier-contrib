#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/models_compare.py

Hadronization models on the same events (pTHat 20-22 GeV, Au+Au 0-10 %, RTX): Hybrid, Colorless and iColored, each
without and with the deposition of near-thermal partons (T3's list, <deposit_soft_ecut>, returned as +843 with the
holes' rule), and their null tests (LBT's holes and a positive copy of each: truth zero). A variant is a sum of
components: the hadrons of a jet_frag file (all, or the positive ones) and rows of a return file (-841 partners,
-842 holes, +843 deposited partons). Fragmentation samples and return samples are averaged per event; every mean has
the standard error over events. The variants of a group share their events (paired); per-event arrays are written
for paired differences.

    python models_compare.py BASE --group real --seeds 967001-967004 --out results/models_real
    python models_compare.py BASE --group null --seeds 967001-967004 --exclude 967001:248 --out results/models_null

Groups (directories below BASE; MOD/ holds the re-hadronized files of models_prestep.py + rehadronize_*.py):
  real    A1 Hybrid original negative pass (R1F); A Hybrid local pass (R2F); A2 Hybrid partners and holes returned
          (T2F); B Hybrid + deposition 1 GeV (T3M1_e1), B2 / B05 the cuts 2 / 0.5 GeV; C Colorless (its hole hadrons,
          pstat -1); D Colorless + deposition (holes -842); E iColored (reconnect; holes not hadronized, by design);
          E2 iColored + holes -842; F iColored + deposition (holes -842)
  real24  A1, A, A2, C, E, E2 on more seeds
  null    the same rules on the null events: A, A2, B (cut 2: T3M1_null_e2), C, D, E2, F (cut 2)
  e100    B with cut 100 GeV on the null events (exact cancellation; seed 967001)
  pp      p+p 200 GeV in vacuum, the same window (run_prod_oo_isr.py --vacuum): GH Hybrid (no thermal partons),
          GC Colorless, GE iColored, on the same partons
Writes OUT.json (means, errors, settings) and OUT.npz (per-event arrays per variant). Model results, not vetted.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CHARGED = np.array([211, 321, 2212, 3222, 3112, 3312, 3334, 11, 13])
PT = np.array([0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 20])
PT_BANDS = np.array([0, 0.5, 1.5, 1e9])
DETA = np.linspace(-4, 4, 33)
DPHI = np.linspace(0, np.pi, 17)
SPECIES = {"pi": 211, "K": 321, "p": 2212}
STATUS = {"partner": -841, "hole": -842, "soft": 843, "dipole_pos": 844, "dipole_neg": -844}

S = "{d}/OO_isr_seed{s}_hadrons_jet_frag.h5"
RET = "{d}/OO_isr_seed{s}_return.npz"
RETT = "{d}/OO_isr_seed{s}_return{t}.npz"
BULK = "{d}/OO_isr_seed{s}_hadrons_bulk_{leg}.h5"
PST_OVERRIDE = {}        # path -> class code of a "plus"/"minus" component (default 851: medium response)
MOD = "MOD/{v}_seed{s}_hadrons_jet_frag.h5"
#: the file whose stored partons give the leading parton jet (the axis), per group (default R2F, PPH for pp)
AXIS = {"remnants_fast": S.format(d="H", s="{s}"), "remnants_fast_null2": S.format(d="H", s="{s}"),
        "remnants_fast_null1": S.format(d="H", s="{s}"),
        "pp_tuned": "/home/putschke/prod/remnants/PPI/pp_isr_vacuum_seed{s}_hadrons_jet_frag.h5",
        "heavyend_fast": S.format(d="H", s="{s}"), "heavyend_fast_null2": S.format(d="H", s="{s}"),
        "heavyend_fast_null1": S.format(d="H", s="{s}"), "heavyend": S.format(d="H", s="{s}"), "heavyend_null2": S.format(d="H", s="{s}"),
        "heavyend_null1": S.format(d="H", s="{s}"),
        "stageD": S.format(d="H", s="{s}"), "stageD_null": S.format(d="H", s="{s}"),
        "stageD_pp": "PH/pp_isr_vacuum_seed{s}_hadrons_jet_frag.h5"}


def groups():
    """variant -> list of components: ("frag", path template, "all" | "pos") or ("ret", template, sources)."""
    real = {
        "A1": [("frag", S.format(d="R1F", s="{s}"), "all")],
        "A": [("frag", S.format(d="R2F", s="{s}"), "all")],
        "A2": [("frag", S.format(d="R2F", s="{s}"), "pos"), ("ret", RET.format(d="R2F", s="{s}"), ("partner", "hole"))],
        "B": [("frag", S.format(d="T3M1_e1", s="{s}"), "all"),
              ("ret", RET.format(d="T3M1_e1", s="{s}"), ("partner", "hole", "soft"))],
        "B2": [("frag", S.format(d="T3M1_e2", s="{s}"), "all"),
               ("ret", RET.format(d="T3M1_e2", s="{s}"), ("partner", "hole", "soft"))],
        "B05": [("frag", S.format(d="T3M1_e05", s="{s}"), "all"),
                ("ret", RET.format(d="T3M1_e05", s="{s}"), ("partner", "hole", "soft"))],
        "C": [("frag", MOD.format(v="C", s="{s}"), "all")],
        "D": [("frag", MOD.format(v="D", s="{s}"), "all"), ("ret", RET.format(d="T3M1_e1", s="{s}"), ("hole", "soft"))],
        "Cshift": [("frag", MOD.format(v="Cshift", s="{s}"), "all")],
        "Dshift": [("frag", MOD.format(v="Dshift", s="{s}"), "all"),
                 ("ret", RET.format(d="T3M1_e1", s="{s}"), ("hole", "soft"))],
        "E": [("frag", MOD.format(v="E", s="{s}"), "all")],
        "E2": [("frag", MOD.format(v="E", s="{s}"), "all"), ("ret", RET.format(d="R2F", s="{s}"), ("hole",))],
        "F": [("frag", MOD.format(v="F", s="{s}"), "all"), ("ret", RET.format(d="T3M1_e1", s="{s}"), ("hole", "soft"))],
    }
    null = {
        "A": [("frag", S.format(d="R2FN", s="{s}"), "all")],
        "A2": [("frag", S.format(d="R2FN", s="{s}"), "pos"),
               ("ret", RET.format(d="R2FN", s="{s}"), ("partner", "hole"))],
        "B": [("frag", S.format(d="T3M1_null_e2", s="{s}"), "all"),
              ("ret", RET.format(d="T3M1_null_e2", s="{s}"), ("partner", "hole", "soft"))],
        "C": [("frag", MOD.format(v="Cn", s="{s}"), "all")],
        "D": [("frag", MOD.format(v="Dn", s="{s}"), "all"),
              ("ret", RET.format(d="T3M1_null_e2", s="{s}"), ("hole", "soft"))],
        "Cshift": [("frag", MOD.format(v="Cnshift", s="{s}"), "all")],
        "E2": [("frag", MOD.format(v="En", s="{s}"), "all"), ("ret", RET.format(d="R2FN", s="{s}"), ("hole",))],
        "F": [("frag", MOD.format(v="Fn", s="{s}"), "all"),
              ("ret", RET.format(d="T3M1_null_e2", s="{s}"), ("hole", "soft"))],
    }
    T3 = ("partner", "hole", "soft")
    run1null = {"B05n": [("frag", S.format(d="T3FN_e05", s="{s}"), "all"), ("ret", RET.format(d="T3FN_e05", s="{s}"), T3)],
                "B1n": [("frag", S.format(d="T3FN_e1", s="{s}"), "all"), ("ret", RET.format(d="T3FN_e1", s="{s}"), T3)],
                "B2n": [("frag", S.format(d="T3M1_null_e2", s="{s}"), "all"),
                        ("ret", RET.format(d="T3M1_null_e2", s="{s}"), T3)],
                "B05": real["B05"], "B": real["B"], "B2": real["B2"]}
    kvar = {}
    for c in ("e1", "e05", "e2"):
        for t in ("", "_cap015", "_cap05", "_w2", "_w05"):
            kvar[f"{c}{t or '_std'}"] = [("frag", S.format(d=f"T3M1_{c}", s="{s}"), "all"),
                                         ("ret", RETT.format(d=f"T3M1_{c}", s="{s}", t=t), T3)]
    dip = {}
    for c in ("e1", "e2"):
        dip[f"{c}_plain"] = [("frag", S.format(d=f"T3M1_{c}", s="{s}"), "all"),
                             ("ret", RETT.format(d=f"T3M1_{c}", s="{s}", t=""), T3)]
        dip[f"{c}_dipole"] = [("frag", S.format(d=f"T3M1_{c}", s="{s}"), "all"),
                              ("ret", RETT.format(d=f"T3M1_{c}", s="{s}", t="_dip"), T3 + ("dipole_pos", "dipole_neg"))]
    cut2 = {"B2": real["B2"],
            "D2": [("frag", MOD.format(v="D2", s="{s}"), "all"), ("ret", RET.format(d="T3M1_e2", s="{s}"), ("hole", "soft"))],
            "F2": [("frag", MOD.format(v="F2", s="{s}"), "all"), ("ret", RET.format(d="T3M1_e2", s="{s}"), ("hole", "soft"))],
            "D2_200": [("frag", MOD.format(v="D2_200", s="{s}"), "all"),
                       ("ret", RET.format(d="T3M1_e2", s="{s}"), ("hole", "soft"))],
            "A2": real["A2"]}
    P5 = {"P5H": [("frag", S.format(d="P5_e2.0", s="{s}"), "all"), ("ret", RET.format(d="P5_e2.0", s="{s}"), ("partner",)),
                  ("frag", BULK.format(d="P5_e2.0", s="{s}", leg="jet"), "plus"),
                  ("frag", BULK.format(d="P5_e2.0", s="{s}", leg="bg"), "minus")],
          "P5C_200": [("frag", MOD.format(v="P5C_200", s="{s}"), "all"),
                      ("frag", BULK.format(d="P5_e2.0", s="{s}", leg="jet"), "plus"),
                      ("frag", BULK.format(d="P5_e2.0", s="{s}", leg="bg"), "minus")],
          "P5C": [("frag", MOD.format(v="P5C", s="{s}"), "all"),
                  ("frag", BULK.format(d="P5_e2.0", s="{s}", leg="jet"), "plus"),
                  ("frag", BULK.format(d="P5_e2.0", s="{s}", leg="bg"), "minus")]}
    # stage D (GB10, BASE = ~/prod/stageD): H Hybrid + deposition 2 GeV, HR without recombination, D Colorless + dep.,
    # F iColored as is + dep., IB / IA / IC the iColored surface closure B (surface), A (surface_bridge),
    # C (reconnect_surface); nulls from HN; p+p in vacuum: PH, PHR (Hybrid), PPC (Colorless), PPE (iColored)
    T3 = ("partner", "hole", "soft")
    sd = {"H": [("frag", S.format(d="H", s="{s}"), "all"), ("ret", RET.format(d="H", s="{s}"), T3)],
          "HR": [("frag", S.format(d="HR", s="{s}"), "all"), ("ret", RET.format(d="HR", s="{s}"), T3)],
          "D": [("frag", MOD.format(v="D", s="{s}"), "all"), ("ret", RET.format(d="H", s="{s}"), ("hole", "soft"))],
          "F": [("frag", MOD.format(v="F", s="{s}"), "all"), ("ret", RET.format(d="H", s="{s}"), ("hole", "soft"))]}
    for v in ("IB", "IA", "IC"):
        sd[v] = [("frag", MOD.format(v=v, s="{s}"), "all"), ("ret", f"MOD/{v}_seed{{s}}_return.npz", T3)]
    sdn = {"H": [("frag", S.format(d="HN", s="{s}"), "all"), ("ret", RET.format(d="HN", s="{s}"), T3)],
           "D": [("frag", MOD.format(v="Dn", s="{s}"), "all"), ("ret", RET.format(d="HN", s="{s}"), ("hole", "soft"))],
           "F": [("frag", MOD.format(v="Fn", s="{s}"), "all"), ("ret", RET.format(d="HN", s="{s}"), ("hole", "soft"))],
           "IB": [("frag", MOD.format(v="IBn", s="{s}"), "all"), ("ret", "MOD/IBn_seed{s}_return.npz", T3)]}
    PP = "{d}/pp_isr_vacuum_seed{s}_hadrons_jet_frag.h5"
    sdp = {"PH": [("frag", PP.format(d="PH", s="{s}"), "all")], "PHR": [("frag", PP.format(d="PHR", s="{s}"), "all")],
           "PPC": [("frag", MOD.format(v="PPC", s="{s}"), "all")], "PPE": [("frag", MOD.format(v="PPE", s="{s}"), "all")]}
    # heavy far end (GB10, BASE = ~/prod/heavyend, its H/ HN/ ICT/ linked to ~/prod/stageD): A<E> spectator ends
    # borrowed and returned, B beam-like ends, AS<E> anchored string (files MOD/D<E>); references IB and Colorless D
    he = {"IB": [("frag", "../stageD/MOD/IB_seed{s}_hadrons_jet_frag.h5", "all"),
                 ("ret", "../stageD/MOD/IB_seed{s}_return.npz", T3)],
          "D": [("frag", "../stageD/MOD/D_seed{s}_hadrons_jet_frag.h5", "all"),
                ("ret", RET.format(d="H", s="{s}"), ("hole", "soft"))]}
    for v in ("A1", "A2", "A3", "A4", "A5", "A10", "A20", "AM2", "AM3"):
        he[v] = [("frag", MOD.format(v=v, s="{s}"), "all"), ("ret", f"MOD/{v}_seed{{s}}_return.npz", T3)]
    he["B"] = [("frag", MOD.format(v="B", s="{s}"), "all"), ("ret", RET.format(d="H", s="{s}"), ("hole", "soft"))]
    for e in (20, 40):
        he[f"AS{e}"] = [("frag", MOD.format(v=f"D{e}", s="{s}"), "all"),
                        ("ret", RET.format(d="H", s="{s}"), ("hole", "soft"))]
    hen = {}
    for tag, src in (("null2", "../../stageD/MOD"), ("null1", "../../stageD_null1/MOD")):
        hen[tag] = {"IB": [("frag", src + "/IBn_seed{s}_hadrons_jet_frag.h5", "all"),
                           ("ret", src + "/IBn_seed{s}_return.npz", T3)],
                    "D": [("frag", src + "/Dn_seed{s}_hadrons_jet_frag.h5", "all"),
                          ("ret", RET.format(d="HN", s="{s}"), ("hole", "soft"))],
                    **{v: [("frag", MOD.format(v=v, s="{s}"), "all"), ("ret", f"MOD/{v}_seed{{s}}_return.npz", T3)]
                       for v in ("A2", "A3")},
                    "B": [("frag", MOD.format(v="B", s="{s}"), "all"),
                          ("ret", RET.format(d="HN", s="{s}"), ("hole", "soft"))]}
    # the same with the fast-code returns (return_job.py --fast) on both sides: ~/prod/heavyend/fast/<tag>_seed<s>
    FR = "/home/putschke/prod/heavyend/fast/{t}_seed{{s}}_return.npz"
    hef = {"IB": [he["IB"][0], ("ret", FR.format(t="IB"), T3)],
           "D": [he["D"][0], ("ret", FR.format(t="H"), ("hole", "soft"))],
           "B": [he["B"][0], ("ret", FR.format(t="H"), ("hole", "soft"))]}
    for v in ("A1", "A2", "A3", "A4", "A5", "A10", "A20", "AM2", "AM3"):
        hef[v] = [he[v][0], ("ret", FR.format(t=v), T3)]
    for v in ("A2D1", "A2D2", "A2D3", "A2S1", "A2S2", "AM1"):      # drag (A2 + Delta, size rule) and AM1
        hef[v] = [("frag", MOD.format(v=v, s="{s}"), "all"), ("ret", FR.format(t=v), T3)]
    for e in (20, 40):
        hef[f"AS{e}"] = [he[f"AS{e}"][0], ("ret", FR.format(t="H"), ("hole", "soft"))]
    henf = {}
    for tag, k in (("null2", "2"), ("null1", "1")):
        g = hen[tag]
        henf[tag] = {"IB": [g["IB"][0], ("ret", FR.format(t=f"IBn{k}"), T3)],
                     "D": [g["D"][0], ("ret", FR.format(t=f"HN{k}"), ("hole", "soft"))],
                     "B": [g["B"][0], ("ret", FR.format(t=f"HN{k}"), ("hole", "soft"))],
                     **{v: [g[v][0], ("ret", FR.format(t=f"{v}n{k}"), T3)] for v in ("A2", "A3")},
                     **{v: [("frag", MOD.format(v=v, s="{s}"), "all"), ("ret", FR.format(t=f"{v}n{k}"), T3)]
                        for v in ("A2S2", "A2D2")}}
    # remnants (GB10, BASE ~/prod/remnants, H/ ICT/ linked to stageD): R, RA2, RA2S2 with the stored beam remnants,
    # C200 Colorless eCM 200; references from heavyend; fast returns everywhere
    HE, RF = "/home/putschke/prod/heavyend", "/home/putschke/prod/remnants/fast/{t}_seed{{s}}_return.npz"
    rf = {"IB": hef["IB"], "D": hef["D"], "A2": [(("frag", HE + "/MOD/A2_seed{s}_hadrons_jet_frag.h5", "all")),
                                                 hef["A2"][1]],
          "A2S2": [("frag", HE + "/MOD/A2S2_seed{s}_hadrons_jet_frag.h5", "all"), hef["A2S2"][1]],
          "C200": [("frag", MOD.format(v="C200", s="{s}"), "all"), ("ret", FR.format(t="H"), ("hole", "soft"))]}
    for v in ("R", "RA2", "RA2S2", "RA2S2j"):
        rf[v] = [("frag", MOD.format(v=v, s="{s}"), "all"), ("ret", RF.format(t=v), T3)]
    rfn = {}
    for tag, k in (("null2", "2"), ("null1", "1")):
        g = henf[tag]
        rfn[tag] = {"IB": g["IB"], "D": g["D"],
                    "A2": [("frag", f"{HE}/{tag}/MOD/A2_seed{{s}}_hadrons_jet_frag.h5", "all"), g["A2"][1]],
                    "A2S2": [("frag", f"{HE}/{tag}/MOD/A2S2_seed{{s}}_hadrons_jet_frag.h5", "all"), g["A2S2"][1]],
                    **{v: [("frag", MOD.format(v=v, s="{s}"), "all"), ("ret", RF.format(t=f"{v}n{k}"), T3)]
                       for v in ("RA2", "RA2S2")}}
    ppt = {"T": [("frag", "/home/putschke/prod/remnants/ppcheck/T_seed{s}_hadrons_jet_frag.h5", "all")],
           "PPE": [("frag", "/home/putschke/prod/stageD/MOD/PPE_seed{s}_hadrons_jet_frag.h5", "all")]}
    return {"remnants_fast": rf, "remnants_fast_null2": rfn["null2"], "remnants_fast_null1": rfn["null1"],
            "pp_tuned": ppt, "heavyend_fast": hef, "heavyend_fast_null2": henf["null2"], "heavyend_fast_null1": henf["null1"],
            "heavyend": he, "heavyend_null2": hen["null2"], "heavyend_null1": hen["null1"],
            "stageD": sd, "stageD_null": sdn, "stageD_pp": sdp, "run1null": run1null, "p5": P5, "cut2": cut2, "p5vsB2": {**P5, "B2": real["B2"], "B": real["B"], "D": real["D"],
                                                      "F": real["F"], "A2": real["A2"]}, "kvar": kvar, "dipole": dip,
            "dipole_null": {"e100_plain": [("frag", S.format(d="T3M1_null_e100", s="{s}"), "all"),
                                           ("ret", RET.format(d="T3M1_null_e100", s="{s}"), T3)],
                            "e100_dipole": [("frag", S.format(d="T3M1_null_e100", s="{s}"), "all"),
                                            ("ret", RETT.format(d="T3M1_null_e100", s="{s}", t="_dip"),
                                             T3 + ("dipole_pos", "dipole_neg"))]},
            "real": real, "real24": {k: real[k] for k in ("A1", "A", "A2", "C", "E", "E2")}, "null": null,
            "pp": {"GH": [("frag", S.format(d="PPH", s="{s}"), "all")],
                   "GC": [("frag", MOD.format(v="PPC", s="{s}"), "all")],
                   "GE": [("frag", MOD.format(v="PPE", s="{s}"), "all")],
                   # eCMforHadronization 200 (beam ends at +-sqrt(s)/6): Hybrid with fake partons (GH200) and with
                   # the real beam remnants (GH200R), Colorless (GC200)
                   "GH200": [("frag", S.format(d="PPH200", s="{s}"), "all")],
                   "GH200R": [("frag", S.format(d="PPH200R", s="{s}"), "all")],
                   "GC200": [("frag", MOD.format(v="PPC200", s="{s}"), "all")]},
            "e100": {"B": [("frag", S.format(d="T3M1_null_e100", s="{s}"), "all"),
                           ("ret", RET.format(d="T3M1_null_e100", s="{s}"), ("partner", "hole", "soft"))]}}


def read_frag(path):
    import h5py
    import hdf5plugin  # noqa: F401
    with h5py.File(path) as f:
        n = int(f.attrs["nunits_written"])
        so, uo = f["hadrons/sample_offsets"][:], f["hadrons/unit_offsets"][: n + 1]
        m = int(so[uo[-1]])
        d = {"n": n, "so": so, "uo": uo, "pid": f["hadrons/pid"][:m], "pst": f["hadrons/pstat"][:m],
             "p": f["hadrons/p"][:m].astype(np.float64)}
        if "partons/offsets" in f:
            d["po"] = f["partons/offsets"][: n + 1]
            d["par"] = f["partons/data"][: d["po"][-1]].astype(np.float64)
        d["audit"] = {k[7:]: f[f"units/{k}"][:n].astype(float) for k in f["units"] if k.startswith("colour_")}
    return d


class Acc:
    """Per-event sums; mean and standard error over events; optional per-event arrays."""

    def __init__(self, keep=()):
        self.s, self.s2, self.n, self.keep, self.rows = {}, {}, 0, keep, {k: [] for k in keep}

    def add(self, ev):
        self.n += 1
        for k, v in ev.items():
            v = np.asarray(v, float)
            self.s[k] = self.s.get(k, 0) + v
            self.s2[k] = self.s2.get(k, 0) + v * v
        for k in self.keep:
            self.rows[k].append(np.asarray(ev.get(k, 0.0), float))

    def get(self, k):
        m = self.s[k] / self.n
        e = np.sqrt(np.maximum(self.s2[k] / self.n - m * m, 0) / max(self.n - 1, 1))
        return m, e


def event_stats(pid, pst, p, w, axis):
    """One event's quantities; w carries the sign (negative hadrons -1) and the sample weights."""
    pt = np.hypot(p[:, 1], p[:, 2])
    pabs = np.linalg.norm(p[:, 1:], axis=1)
    eta = np.arcsinh(p[:, 3] / np.maximum(pt, 1e-12))
    phi = np.arctan2(p[:, 2], p[:, 1])
    ch = np.isin(np.abs(pid), CHARGED)
    mid = np.abs(eta) < 1
    pos, neg = w > 0, w < 0
    aw = np.abs(w)
    sel = ch & mid
    ev = {"pos": aw[pos].sum(), "neg": aw[neg].sum(), "net": w.sum(), "net_ch": w[ch].sum(),
          "pos_mid": aw[pos & mid].sum(), "neg_mid": aw[neg & mid].sum(), "net_mid": w[mid].sum(),
          "net_ch_mid": w[sel].sum(), "posch_mid": aw[pos & sel].sum(), "negch_mid": aw[neg & sel].sum(),
          "netE": (w * p[:, 0]).sum(), "netET": (w * p[:, 0] * pt / np.maximum(pabs, 1e-12)).sum(),
          "neg_gt4_mid": aw[neg & sel & (pt > 4)].sum()}
    ev["spec"] = np.histogram(pt[sel], PT, weights=w[sel])[0]
    ev["spec_pos"] = np.histogram(pt[sel & pos], PT, weights=aw[sel & pos])[0]
    ev["spec_neg"] = np.histogram(pt[sel & neg], PT, weights=aw[sel & neg])[0]
    for nm, k in SPECIES.items():
        m = mid & (np.abs(pid) == k)
        ev[f"spec_{nm}"] = np.histogram(pt[m], PT, weights=w[m])[0]
    for c in np.unique(pst):
        m = sel & (pst == c)
        ev[f"cls{int(c)}"] = np.histogram(pt[m], PT, weights=w[m])[0]
    if axis is not None:
        jeta, jphi = axis
        dphi = np.abs((phi - jphi + np.pi) % (2 * np.pi) - np.pi)
        ev["dphi"] = np.histogram2d(pt[sel], dphi[sel], [PT_BANDS, DPHI], weights=w[sel])[0]
        ev["deta"] = np.histogram2d(pt[ch], (eta - jeta)[ch], [PT_BANDS, DETA], weights=w[ch])[0]
    else:
        ev["dphi"] = np.zeros((len(PT_BANDS) - 1, len(DPHI) - 1))
        ev["deta"] = np.zeros((len(PT_BANDS) - 1, len(DETA) - 1))
    return ev


def unit_rows(F, u):
    """Hadrons of unit u of a frag file: pid, pstat, p and the weight 1/n_samples."""
    k0, k1 = F["uo"][u], F["uo"][u + 1]
    a0, a1 = F["so"][k0], F["so"][k1]
    ns = max(int(k1 - k0), 1)
    return F["pid"][a0:a1], F["pst"][a0:a1], F["p"][a0:a1], np.full(a1 - a0, 1.0 / ns)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("--group", required=True, choices=("remnants_fast", "remnants_fast_null2", "remnants_fast_null1", "pp_tuned", "heavyend_fast", "heavyend_fast_null2", "heavyend_fast_null1", "heavyend", "heavyend_null2", "heavyend_null1", "stageD", "stageD_null", "stageD_pp", "real", "real24", "null", "e100", "pp", "run1null", "kvar", "dipole", "dipole_null", "p5", "p5vsB2", "cut2"))
    ap.add_argument("--seeds", default="967001-967004")
    ap.add_argument("--exclude", default="", help="SEED:UNIT[,...] left out in every variant")
    ap.add_argument("--variants", default=None, help="comma list (default: the group's)")
    ap.add_argument("--out", required=True, help="output stem (.json, .npz)")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(HERE.parent / "hadronization"))
    from string_cone_diag import jets_of
    G = groups()[a.group]
    names = a.variants.split(",") if a.variants else list(G)
    excl = {tuple(int(v) for v in x.split(":")) for x in a.exclude.split(",") if x}
    lo, hi = (int(x) for x in a.seeds.split("-"))
    keep = ("net_ch_mid", "spec", "spec_pos", "spec_neg", "netE", "netET", "neg_gt4_mid")
    acc = {v: Acc(keep) for v in names}
    extra = {v: {"left_E": [], "partners_n": [], "partners_E": [], "audit": {}, "dep_n": [], "dep_E": []} for v in names}
    seeds, ev_ids = [], []
    n_axis = {v: 0 for v in names}
    for seed in range(lo, hi + 1):
        paths = {v: [(c[0], os.path.join(a.base, c[1].format(s=seed)), c[2]) for c in G[v]] for v in names}
        missing = [p for v in names for _, p, _ in paths[v] if not os.path.exists(p)]
        if missing:
            print(f"models_compare.py: seed {seed} skipped, missing {missing[:3]}", file=sys.stderr)
            continue
        seeds.append(seed)
        cache = {}
        for v in names:
            for kind, p, _ in paths[v]:
                if p not in cache:
                    cache[p] = read_frag(p) if kind == "frag" else dict(np.load(p))
        axis_path = AXIS.get(a.group, S.format(d="PPH" if a.group == "pp" else "R2F", s="{s}")).format(s=seed)
        axis_src = read_frag(os.path.join(a.base, axis_path))   # stored partons
        n_units = min(min(F["n"] for p, F in cache.items() if p.endswith(".h5")), axis_src["n"])
        for u in range(n_units):
            if (seed, u) in excl:
                continue
            ev_ids.append((seed, u))
            axes = {}
            for v in names:
                # the leading parton jet of the event's full shower: R2F's partons for the stand-in and offline variants
                # (their own files hold the partons after deposition); for the two-stage variants (P5*) their own
                # partons including the liquefier's absorbed ones (pstat -11); p+p: PPH
                two_stage = any("P5_" in p or "/P5C_" in p for _, p, _ in paths[v])
                if two_stage:
                    src_f = next(cache[p] for kind, p, _ in paths[v] if kind == "frag" and "par" in cache[p])
                else:
                    src_f = axis_src
                key = id(src_f)
                if key not in axes:
                    par = src_f["par"][src_f["po"][u]: src_f["po"][u + 1]]
                    keep = (par[:, 2] >= 0) | (par[:, 2] == -11) if len(par) else np.zeros(0, bool)
                    pk = par[keep].copy()
                    pk[pk[:, 2] == -11, 2] = 0             # jets_of takes pstat >= 0
                    jets = jets_of(pk) if keep.any() else np.zeros((0, 3))
                    axes[key] = ((float(jets[np.argmax(jets[:, 0])][1]), float(jets[np.argmax(jets[:, 0])][2]))
                                 if len(jets) else None)
                axis = axes[key]
                n_axis[v] += axis is not None
                L = []
                for kind, p, sel in paths[v]:
                    X = cache[p]
                    if kind == "frag":
                        pid, pst, pp, w = unit_rows(X, u)
                        if sel == "pos":
                            m = pst > 0
                            pid, pst, pp, w = pid[m], pst[m], pp[m], w[m]
                        if sel in ("plus", "minus"):      # every hadron with this sign (bulk_jet +, bulk_bg -)
                            code = PST_OVERRIDE.get(p, 851) * (1 if sel == "plus" else -1)
                            L.append((pid, np.full(len(pid), code), pp, w if sel == "plus" else -w))
                        else:
                            L.append((pid, pst, pp, np.where(pst < 0, -w, w)))
                        aud = X["audit"]
                        for k_, arr in aud.items():
                            extra[v]["audit"].setdefault(k_, []).append(float(arr[u]))
                    else:
                        st = X["stats"]
                        nsamp = max(int((st[:, 0] == u).sum()), 1)
                        nret = int(X["n_return"])
                        for src in sel:
                            r = X[src]
                            m = r[:, 0] == u
                            sgn = 1.0 if STATUS[src] > 0 else -1.0
                            L.append((r[m, 3].astype(np.int64), np.full(m.sum(), STATUS[src]), r[m, 4:8],
                                      np.full(m.sum(), sgn / (nsamp * nret))))
                        su = st[st[:, 0] == u]
                        extra[v]["left_E"].extend(su[:, 10].tolist())
                        if "soft_stats" in X and "soft" in sel:
                            ss = X["soft_stats"]
                            ss = ss[ss[:, 0] == u]
                            extra[v]["dep_E"].append(float(ss[:, 2].mean()) if len(ss) else 0.0)
                pid = np.concatenate([x[0] for x in L])
                pst = np.concatenate([x[1] for x in L])
                pp = np.concatenate([x[2] for x in L]).reshape(-1, 4)
                w = np.concatenate([x[3] for x in L])
                acc[v].add(event_stats(pid, pst, pp, w, axis))
        # borrowed thermal partners of Hybrid (medium export) per (event, sample)
        for v in names:
            for kind, p, sel in paths[v]:
                med = p.replace("_hadrons_jet_frag.h5", "_hybrid_medium.h5")
                if kind == "frag" and os.path.exists(med) and (sel == "all" or v in ("A2",)):
                    import h5py
                    import hdf5plugin  # noqa: F401
                    with h5py.File(med) as f:
                        th = f["thermal"][:]
                    for u in range(n_units):
                        if (seed, u) in excl:
                            continue
                        tu = th[th[:, 0] == u]
                        ns = max(len(np.unique(tu[:, 1])), 1) if len(tu) else 1
                        extra[v]["partners_n"].append(len(tu) / ns)
                        extra[v]["partners_E"].append(float(tu[:, 4].sum()) / ns)
    if not seeds:
        sys.exit("models_compare.py: no seed with every file")
    out = {"group": a.group, "seeds": seeds, "excluded": sorted(excl), "events": acc[names[0]].n, "pt_edges": PT.tolist(),
           "pt_bands": PT_BANDS.tolist(), "deta_edges": DETA.tolist(), "dphi_edges": DPHI.tolist(),
           "components": {v: [list(map(str, c)) for c in G[v]] for v in names}, "variants": {}}
    npz = {"events": np.array(ev_ids)}
    for v in names:
        A = acc[v]
        o = {k: [A.get(k)[0].tolist(), A.get(k)[1].tolist()] for k in A.s}
        E = extra[v]
        if E["left_E"]:
            le = np.array(E["left_E"])
            o["left_E_mean_rms"] = [float(le.mean()), float(le.std())]
            o["left_E_hist"] = np.histogram(le, np.linspace(-300, 300, 61))[0].tolist()
        if E["partners_n"]:
            o["partners_n"] = [float(np.mean(E["partners_n"])), float(np.std(E["partners_n"]) / np.sqrt(len(E["partners_n"])))]
            o["partners_E"] = [float(np.mean(E["partners_E"])), float(np.std(E["partners_E"]) / np.sqrt(len(E["partners_E"])))]
        if E["dep_E"]:
            o["deposited_E"] = float(np.mean(E["dep_E"]))
        if E["audit"]:
            o["colour_audit_per_event"] = {k: float(np.mean(x)) for k, x in E["audit"].items()}
            o["colour_audit_total"] = {k: float(np.sum(x)) for k, x in E["audit"].items()}
            o["colour_audit_events_nonzero"] = {k: int(np.count_nonzero(x)) for k, x in E["audit"].items()}
        o["events_with_axis"] = n_axis[v]
        out["variants"][v] = o
        for k in A.keep:
            npz[f"{v}/{k}"] = np.array(A.rows[k])
    with open(a.out + ".json", "w") as f:
        json.dump(out, f, indent=1)
    np.savez_compressed(a.out + ".npz", **npz)
    print(f"group {a.group}, seeds {seeds[0]}-{seeds[-1]} ({len(seeds)}), events {out['events']}"
          + (f", excluded {sorted(excl)}" if excl else ""))
    print(f"{'':6s}{'pos':>9s}{'neg':>9s}{'net ch|eta|<1':>16s}{'net E':>9s}{'net E_T':>9s}  net charged |eta|<1 in pT "
          f"{PT[:9].tolist()}+")
    for v in names:
        A = acc[v]
        m, e = A.get("net_ch_mid")
        sp, se = A.get("spec")
        spc = np.append(sp[:8], sp[8:].sum())
        print(f"{v:6s}{A.get('pos')[0]:9.1f}{A.get('neg')[0]:9.1f}{m:9.2f} +-{e:5.2f}{A.get('netE')[0]:9.1f}"
              f"{A.get('netET')[0]:9.1f}  " + " ".join(f"{x:6.2f}" for x in spc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
