"""
analysis/OO-RHIC/hybrid_had/raa_compare.py -- the hard-hadron R_AA of run 1' parts (b) + (c) against Au+Au data, for
hybrid_had_raa.ipynb.  It reads auau_calibration/auau_raa.py's results (results/auau_raa_<tag>_min10.json, made by
~/prod/AuAu-RHIC_runs/hybrid/raa_bc.sh on the GB10):

  - iCol-R: iColored with the real remnants, closure reconnect, offline n_frag 10; holes + partner copies
    subtracted as negative hadrons (negative_hadrons.py --pairing random, the temporary default);
  - CL+CPS: Colorless with the close-pair shift, offline n_frag 10, its own negative hadrons;
  - Hybrid original-like as is (no remnants, LBT without colour tags, eCMforHadronization 0; n_frag 5 in part c,
    2 in part b), its own negative hadrons including their hard tail (positive - negative), and positive only;
  - all against pp_ref (iColored, tuned to p+p data), Hybrid also against its own vacuum p+p (R4d:
    eCMforHadronization 200, <thermal_partons>0).

Data: PHENIX pi0 0-10 % (PRC 87 034911, 1208.2254), STAR pi+- 0-12 % (PRL 108 072302, 1110.0579), STAR (h+ + h-)/2
0-5 % and 10-20 % (PRL 91 172302, nucl-ex/0305015), from ../refs.  The model is in each measurement's bins.
Model results, not vetted.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OO = HERE.parent
RES = OO / "results"
REFS = OO / "refs"
MIN_ENTRIES = 10

#: key: (auau_raa.py output tag, label, colour, marker, line style)
MODELS = {
    "icol": ("run1p_bc_icolR_neghad", "iCol-R, random-pairing negatives", "C0", "D", "-"),
    "clcps": ("run1p_bc_clcps", "CL+CPS", "C3", "o", ":"),
    "hyb": ("run1p_bc_hyb_orig", "Hybrid original-like as is (positive − negative)", "C2", "^", "-"),
    "hyb_pos": ("run1p_bc_hyb_orig_posonly", "Hybrid original-like, positive hadrons only", "C2", "v", "--"),
    "hyb_vac": ("run1p_bc_hyb_orig_ppvac", "Hybrid as is over Hybrid's vacuum p+p (R4d)", "C8", "^", "-."),
    "hyb_vac_pos": ("run1p_bc_hyb_orig_ppvac_posonly", "Hybrid positive only over Hybrid's vacuum p+p (R4d)",
                    "C8", "v", ":"),
}
#: observable: (auau_raa.py key, panel title)
OBS = {"pion": ("pion", "π: model (π⁺+π⁻)/2, |η| < 0.35"),
       "pion_star": ("pion_star", "π±: model |y| < 0.5 (STAR's acceptance)"),
       "had_star": ("had_star", "(h⁺+h⁻)/2, |η| < 0.5")}


def load(models=MODELS):
    """{model key: auau_raa.py result} for the models whose result file exists."""
    out = {}
    for k, (tag, *_) in models.items():
        f = RES / f"auau_raa_{tag}_min{MIN_ENTRIES}.json"
        if f.exists():
            out[k] = json.loads(f.read_text())
    return out


def data():
    phx = json.loads((REFS / "phenix_auau200_pi0/phenix_pi0_raa_0_10.json").read_text())
    star = json.loads((REFS / "star_auau200_hadrons/star_hadron_raa.json").read_text())
    return phx, star


def model(res, key):
    r = res["raa"][key]
    e = np.asarray(r["edges"], float)
    return 0.5 * (e[1:] + e[:-1]), 0.5 * np.diff(e), np.asarray(r["raa"], float), np.asarray(r["err"], float)


def summary(res):
    """Events, files and the hole subtraction per model."""
    import pandas as pd
    rows = []
    for k, r in res.items():
        rows.append({"model": MODELS[k][1], "Au+Au events": r["auau_events"], "Au+Au files": r["auau_files"],
                     "p+p events (|y| < 1)": r["pp_events_in_cut"], "p+p": Path(r["pp_glob"]).parent.name,
                     "hole subtraction": r["hole_subtraction"], "negatives": r.get("negatives", "use")})
    return pd.DataFrame(rows).set_index("model")


def _global_box(ax, x0, width, frac, label):
    ax.add_patch(plt.Rectangle((x0, 1 - frac), width, 2 * frac, color="0.3", alpha=0.25, lw=0, label=label))


def figure(res, models, title, pt_max=(16.5, 12.5)):
    """Two panels: pions (PHENIX pi0 0-10 %, STAR pi+- 0-12 %) and (h+ + h-)/2 (STAR 0-5 %, 10-20 %), with the models."""
    phx, star = data()
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for q in phx["points"]:
        ax[0].add_patch(plt.Rectangle((q["lo"], q["value"] - q["syst_B"]), q["hi"] - q["lo"], 2 * q["syst_B"],
                                      color="0.6", alpha=0.35, lw=0))
    ax[0].errorbar([q["pt"] for q in phx["points"]], [q["value"] for q in phx["points"]],
                   [q["stat"] for q in phx["points"]], fmt="o", ms=4, color="k",
                   label="PHENIX π⁰ 0–10 % (bars stat., boxes syst. type B)")
    sp = [q for q in star["pion"]["points"] if q["hi"] > 4.9]
    ax[0].errorbar([0.5 * (q["lo"] + q["hi"]) for q in sp], [q["value"] for q in sp],
                   np.hypot([q["stat"] for q in sp], [q["syst"] for q in sp]), fmt="*", ms=9, color="navy",
                   label="STAR π± 0–12 % (stat. ⊕ syst.)")
    _global_box(ax[0], pt_max[0] - 0.45, 0.4, (0.097 ** 2 + 0.015 ** 2) ** 0.5, "PHENIX global 9.8 %")
    for c_, mfc in (("0-5%", "navy"), ("10-20%", "white")):
        pts = [q for q in star["hadron"]["centrality"][c_] if q["hi"] > 4.9]
        ax[1].errorbar([0.5 * (q["lo"] + q["hi"]) for q in pts], [q["value"] for q in pts],
                       [q["stat_syst"] for q in pts], fmt="D", ms=5, color="navy", mfc=mfc,
                       label=f"STAR (h⁺+h⁻)/2 {c_} (stat. ⊕ syst.)")
    _global_box(ax[1], pt_max[1] - 0.35, 0.3, 0.16, "STAR N_bin 0–5 % ±16 %")
    for k in models:
        if k not in res:
            continue
        _, lab, c, mk, ls = MODELS[k]
        for j, key in ((0, "pion"), (1, "had_star")):
            x, xe, r, e = model(res[k], key)
            ok = np.isfinite(r) & (x < pt_max[j])
            ax[j].errorbar(x[ok], r[ok], e[ok], xe[ok], fmt=mk + ls, ms=4, color=c, lw=1.2, capsize=0, label=lab)
    for a_, (t, xm) in zip(ax, (("π (model: (π⁺+π⁻)/2, |η| < 0.35, PHENIX's bins)", pt_max[0]),
                                 ("(h⁺+h⁻)/2, |η| < 0.5, STAR's bins", pt_max[1]))):
        a_.set_title(t, fontsize=10)
        a_.set_xlim(4.8, xm)
        a_.set_ylim(0, 1.3)
        a_.axhline(1, color="k", lw=0.8)
        a_.set_xlabel(r"$p_T$ [GeV]")
        a_.set_ylabel(r"$R_{AA}$, Au+Au 200 GeV central")
        a_.legend(fontsize=7, loc="upper left")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def table(res, models, which="had_star"):
    """Model R_AA and the data per bin: PHENIX pi0 ('pion'), STAR pi+- ('pion_star') or STAR h+- 0-5 % ('had_star');
    model / data with the data's total error; n_eff of the Au+Au model events in the bin."""
    import pandas as pd
    phx, star = data()
    pts = {"pion": phx["points"], "pion_star": star["pion"]["points"],
           "had_star": star["hadron"]["centrality"]["0-5%"]}[which]

    def derr(q):
        if "stat_syst" in q:
            return q["stat_syst"]
        return float(np.hypot(q["stat"], q.get("syst", q.get("syst_B", 0.0))))
    rows = []
    for k in models:
        if k not in res:
            continue
        r = res[k]["raa"][which]
        e = r["edges"]
        for i in range(len(e) - 1):
            q = next((q for q in pts if abs(q["lo"] - e[i]) < 1e-6 and abs(q["hi"] - e[i + 1]) < 1e-6), None)
            if q is None or not np.isfinite(r["raa"][i]):
                continue
            rows.append({"model": MODELS[k][1], "pT": f"{e[i]:g}-{e[i + 1]:g}",
                         "value": f"{r['raa'][i]:.3f} ± {r['err'][i]:.3f} / {q['value']:.3f} ± {derr(q):.3f}"
                                  f"  ({r['raa'][i] / q['value']:.2f}; n_eff {r['neff_auau'][i]:.0f})"})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.pivot_table(index="model", columns="pT", values="value", aggfunc="first", sort=False)
