#!/usr/bin/env python3
"""
analysis/OO-RHIC/hybrid_had/make_hybrid_had_nbs.py -- writes the two notebooks of this directory (committed
without outputs; run them, or `--execute`, which also writes executed copies with outputs and HTML to the
git-ignored results/hybrid_had/):

    hybrid_had_models_c.ipynb          iCol-R, Colorless with / without close-pair shift, Hybrid (both settings)
    hybrid_vs_icol_closures_c.ipynb    Hybrid against iColored with its four colour closures

    python make_hybrid_had_nbs.py [--execute]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent

SETUP = r'''import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
import _paths  # noqa: F401
import numpy as np
import matplotlib.pyplot as plt
import had_compare as H
import had_plots as P
plt.rcParams["figure.dpi"] = 110
RECOMPUTE = False      # True: rerun had_compare.py for these models (new or more files)
if RECOMPUTE:
    for m in MODELS + CHECKS:
        H.run_model(m, j=6)
data = H.load(MODELS + CHECKS)
print({m: (int(d["n_files"]), len(d["key"])) for m, d in data.items()}, "(files, events)")
missing = [m for m in MODELS + CHECKS if m not in data]
print("missing (no results yet):", missing)'''

METHOD = """**Method.** Run 1' part (c): Au+Au 200 GeV, b < 4.7 fm (0-10 %), XS-ISR with Type 3 energy loss (Matter
+ LBT), MUSIC reused for 20 events, pTHat windows 5-7 and 7-9 GeV (seeds 969001-969080, 200 events each).
Every model hadronizes **the same partons** (identical event by event), so the models are compared
**per window, paired on the event**: within a window every event has the same weight, no window stitching.
Per event the observables are averaged over its fragmentation samples (iColored and Colorless: n_frag 10
offline; Hybrid: n_frag 5 in the job, thermal partons sampled again per sample).

**Negative hadrons.** Colorless and Hybrid hadronize the medium's holes themselves (pstat < 0); iColored
drops them, and its holes + partner copies are hadronized by `prod_OO_isr/negative_hadrons.py` (each
closure its own partners). All spectra below are **positive - negative** unless marked otherwise; jets
have the negative charged hadrons in the cone subtracted.

**Errors** are statistical, from a bootstrap over the error groups (the 20 events sharing a reused
medium); model ratios are paired (same events, same draws), so the parton-level fluctuations cancel.

**The two windows** are two jet scales (pTHat ~ 6 and ~ 8 GeV). A difference that lines up in
z = pT / pTHat between them is fragmentation-like; one that lines up in pT is medium-like (e.g.
recombination with thermal partons). Hadrons above ~ 5 GeV are not complete here (higher windows missing):
this is not an R_AA.

Model results, not vetted."""


def nb_models():
    c = [nbf.v4.new_markdown_cell(
        "# Jet hadronization models on the same partons: iCol-R, Colorless, Hybrid (run 1' part c)\n\n"
        "`hybrid_had/` — HybridHadronization in the Au+Au ISR chain. Models:\n"
        "- **iCol-R**: iColoredHadronization with the real 3dMCGlauber remnants, closure reconnect (n_frag 10)\n"
        "- **CL+CPS**: ColorlessHadronization with its close-pair shift; **CL**: without it (n_frag 10)\n"
        "- **Hybrid original-like**: HybridHadronization without remnants, LBT's partons untagged, "
        "eCMforHadronization 0 (n_frag 5)\n"
        "- **Hybrid remnants**: with the real remnants and LBT's colour tags (n_frag 5)\n\n"
        "Both Hybrid settings sample their thermal partons on MUSIC's freeze-out surface (Tc = MUSIC's "
        "0.15 GeV; Matter and LBT stop at 0.16).\n\n" + METHOD),
        nbf.v4.new_code_cell('MODELS = ["icol", "cl_shift", "cl_noshift", "hyb_orig", "hyb_remn"]\n'
                             'CHECKS = ["icol_job", "icol_reco"]\nREF = "icol"\n' + SETUP),
        nbf.v4.new_markdown_cell("## 1. Bookkeeping at mid-rapidity\nPer event, |eta| < 1: charged "
                                 "multiplicity (pT > 0.2 GeV) and energy of the positive and negative "
                                 "hadrons and their difference."),
        nbf.v4.new_code_cell("P.bookkeeping_table(data, MODELS)"),
        nbf.v4.new_markdown_cell("## 2. Charged-hadron pT spectra (positive - negative)\n"
                                 "(1/N_ev) d²N/(dpT deta), |eta| < 1; ratio panels to iCol-R."),
        nbf.v4.new_code_cell('P.spectra_figure(data, MODELS, REF, "pt_ch", "pt", "pT [GeV]", '
                             'r"$(1/N_{ev})\\,d^2N/(dp_T\\,d\\eta)$ [1/GeV]", suptitle="h+- (positive - negative)");\n'
                             'P.spectra_figure(data, MODELS, REF, "pt_ch", "pt", "pT [GeV]", '
                             'r"$(1/N_{ev})\\,d^2N/(dp_T\\,d\\eta)$ [1/GeV]", bottom="diff", '
                             'suptitle="h+- (positive - negative): difference to the reference");'),
        nbf.v4.new_markdown_cell("### Positive and negative hadrons separately\nThe size of the subtraction "
                                 "per model (negative: the hadronized holes; for iColored also the partner "
                                 "copies, for Hybrid also the holes of the thermal partons it used)."),
        nbf.v4.new_code_cell('P.spectra_figure(data, MODELS, REF, "pt_ch", "pt", "pT [GeV]", '
                             'r"$(1/N_{ev})\\,d^2N/(dp_T\\,d\\eta)$ [1/GeV]", mode="pos", suptitle="h+-, positive hadrons");\n'
                             'P.spectra_figure(data, MODELS, REF, "pt_ch", "pt", "pT [GeV]", '
                             'r"$(1/N_{ev})\\,d^2N/(dp_T\\,d\\eta)$ [1/GeV]", mode="neg", suptitle="h+-, negative hadrons");'),
        nbf.v4.new_markdown_cell("### Ratios in coarse bins (h+-, positive - negative)"),
        nbf.v4.new_code_cell('P.ratio_table(data, MODELS, REF, "pt_ch")'),
        nbf.v4.new_markdown_cell("## 3. pT or z? The two windows against z = pT / pTHat\n"
                                 "Ratio to iCol-R of the h+- z spectra, both windows per model."),
        nbf.v4.new_code_cell('P.z_scaling_figure(data, MODELS, REF, "z_ch", suptitle="h+- against z: model / iCol-R");\n'
                             'P.spectra_figure(data, MODELS, REF, "z_ch", "z", "z = pT / pTHat", '
                             'r"$(1/N_{ev})\\,d^2N/(dz\\,d\\eta)$", suptitle="h+- z spectra (positive - negative)");'),
        nbf.v4.new_markdown_cell("## 4. Identified hadrons and hadrochemistry\npi+-, then p/pi, K/pi and "
                                 "Lambda/K0S against pT (positive - negative; Lambda and K0S are not decayed: "
                                 "tau0 < 10 mm/c)."),
        nbf.v4.new_code_cell('P.spectra_figure(data, MODELS, REF, "pt_pi", "pt", "pT [GeV]", '
                             'r"$(1/N_{ev})\\,d^2N/(dp_T\\,d\\eta)$ [1/GeV]", suptitle="pi+- (positive - negative)");\n'
                             'P.species_ratio_figure(data, MODELS, [("pt_p", "pt_pi", "(p + pbar) / (pi+ + pi-)", (0, 0.8)),\n'
                             '    ("pt_K", "pt_pi", "(K+ + K-) / (pi+ + pi-)", (0, 1.0)),\n'
                             '    ("pt_Lam", "pt_K0S", "(Lambda + Lambdabar) / K0S", (0, 2.0))], suptitle="particle ratios");'),
        nbf.v4.new_markdown_cell("## 5. Charged jets\nanti-kT, constituents pT > 0.2 GeV, |eta_jet| < 1 - R; "
                                 "the negative charged hadrons in the cone subtracted (raw: without). "
                                 "Then pT_jet / pTHat (how much of the hard energy the cone holds)."),
        nbf.v4.new_code_cell('for R in H.JET_R:\n'
                             '    P.spectra_figure(data, MODELS, REF, f"jet{R}_sub", "jet", "pT,jet [GeV]", '
                             'r"$(1/N_{ev})\\,dN/dp_{T,jet}$ [1/GeV]", mode="as_is", '
                             'deta=1.0, suptitle=f"charged jets R = {R}, negatives subtracted");\n'
                             '    P.spectra_figure(data, MODELS, REF, f"jet{R}_raw", "jet", "pT,jet [GeV]", '
                             'r"$(1/N_{ev})\\,dN/dp_{T,jet}$ [1/GeV]", mode="as_is", deta=1.0, '
                             'suptitle=f"charged jets R = {R}, raw (no subtraction)");\n'
                             '    P.spectra_figure(data, MODELS, REF, f"jetz{R}_sub", "jetz", "pT,jet / pTHat", '
                             'r"$(1/N_{ev})\\,dN/d(p_{T,jet}/\\hat{p}_T)$", mode="as_is", deta=1.0, logy=False, '
                             'suptitle=f"charged jets R = {R}: pT,jet / pTHat");'),
        nbf.v4.new_markdown_cell("## 6. Hybrid: where its hadrons come from\nShare of each class among the "
                                 "positive charged hadrons (|eta| < 1)."),
        nbf.v4.new_code_cell('P.composition_figure(data, ["hyb_orig", "hyb_remn"], suptitle="HybridHadronization classes");'),
        nbf.v4.new_markdown_cell("## 7. Checks\niCol-R three ways: offline n_frag 10 (rehadronize_jets.py, "
                                 "from the stored input), in the job (n_frag 1) and rehadronize_icolored.py "
                                 "(closure reconnect, from the stored partons): the same model, ratios "
                                 "should be 1 within errors."),
        nbf.v4.new_code_cell('P.spectra_figure(data, ["icol", "icol_job", "icol_reco"], REF, "pt_ch", "pt", '
                             '"pT [GeV]", r"$(1/N_{ev})\\,d^2N/(dp_T\\,d\\eta)$ [1/GeV]", suptitle="iCol-R three ways", '
                             'ratio_ylim=(0.7, 1.3));\nP.ratio_table(data, ["icol_job", "icol_reco"], REF, "pt_ch")'),
    ]
    nb = nbf.v4.new_notebook()
    nb["cells"] = c
    return nb


def nb_closures():
    c = [nbf.v4.new_markdown_cell(
        "# Hybrid against iColored's colour closures (run 1' part c)\n\n"
        "`hybrid_had/` — how much of the Hybrid / iColored difference is the closing of the colour lines "
        "that end in the medium. iColored (real remnants, n_frag 10) with:\n"
        "- **reconnect** (default): open ends joined within a shower by the shortest string, the holes' "
        "medium partners for the rest\n"
        "- **reconnect_global**: joined across showers too (fewer partners)\n"
        "- **thermal**: every hole gets its medium partner\n"
        "- **fake**: soft (anti)quarks along the beam, no partners\n\n"
        "against Hybrid original-like and Hybrid with remnants (n_frag 5). Each closure's negative hadrons "
        "are its holes + its own partner copies (`rehadronize_icolored.py --store-input`, then "
        "`negative_hadrons.py`; fake: holes only).\n\n" + METHOD),
        nbf.v4.new_code_cell('MODELS = ["icol_reco", "icol_rglobal", "icol_thermal", "icol_fake", "hyb_orig", "hyb_remn"]\n'
                             'CHECKS = []\nREF = "icol_reco"\n' + SETUP),
        nbf.v4.new_markdown_cell("## 1. The closures' partners\nPer event (from the negative-hadron files): "
                                 "holes, partners and their energies."),
        nbf.v4.new_code_cell(r'''import glob, h5py, hdf5plugin, pandas as pd
NEG = {"icol_reco": H.HY / "icol_neg/c", "icol_rglobal": H.HY / "icol_closure_in/reconnect_global/c",
       "icol_thermal": H.HY / "icol_closure_in/thermal/c", "icol_fake": H.HY / "icol_closure_in/fake/c"}
recs = []
for m, d in NEG.items():
    acc = {k: [] for k in ("neg_n_holes", "neg_hole_E", "neg_n_partners", "neg_partner_E", "neg_in_E")}
    for f in sorted(glob.glob(str(d / "*_hadrons_jet_neg.h5"))):
        try:                                     # a file still being written is skipped
            with h5py.File(f, "r", locking=False) as h:
                n = int(h.attrs["nunits_written"])
                vals = {k: h[f"units/{k}"][:n] for k in acc}
        except (OSError, KeyError):
            continue
        for k in acc:
            acc[k].append(vals[k])
    if acc["neg_in_E"]:
        recs.append({"closure": m, "files": len(acc["neg_in_E"]), **{k: float(np.concatenate(v).mean()) for k, v in acc.items()}})
pd.DataFrame(recs).set_index("closure").round(2)'''),
        nbf.v4.new_markdown_cell("## 2. Bookkeeping at mid-rapidity"),
        nbf.v4.new_code_cell("P.bookkeeping_table(data, MODELS)"),
        nbf.v4.new_markdown_cell("## 3. Charged-hadron spectra (positive - negative), ratio to closure reconnect"),
        nbf.v4.new_code_cell('P.spectra_figure(data, MODELS, REF, "pt_ch", "pt", "pT [GeV]", '
                             'r"$(1/N_{ev})\\,d^2N/(dp_T\\,d\\eta)$ [1/GeV]", suptitle="h+- (positive - negative)");\n'
                             'P.spectra_figure(data, MODELS, REF, "pt_ch", "pt", "pT [GeV]", '
                             'r"$(1/N_{ev})\\,d^2N/(dp_T\\,d\\eta)$ [1/GeV]", bottom="diff", '
                             'suptitle="h+- (positive - negative): difference to the reference");\n'
                             'P.ratio_table(data, MODELS, REF, "pt_ch")'),
        nbf.v4.new_markdown_cell("### Positive and negative hadrons separately"),
        nbf.v4.new_code_cell('P.spectra_figure(data, MODELS, REF, "pt_ch", "pt", "pT [GeV]", '
                             'r"$(1/N_{ev})\\,d^2N/(dp_T\\,d\\eta)$ [1/GeV]", mode="pos", suptitle="h+-, positive hadrons");\n'
                             'P.spectra_figure(data, MODELS, REF, "pt_ch", "pt", "pT [GeV]", '
                             'r"$(1/N_{ev})\\,d^2N/(dp_T\\,d\\eta)$ [1/GeV]", mode="neg", suptitle="h+-, negative hadrons");'),
        nbf.v4.new_markdown_cell("## 4. Against z = pT / pTHat"),
        nbf.v4.new_code_cell('P.z_scaling_figure(data, MODELS, REF, "z_ch", suptitle="h+- against z: model / closure reconnect");'),
        nbf.v4.new_markdown_cell("## 5. p/pi and Lambda/K0S"),
        nbf.v4.new_code_cell('P.species_ratio_figure(data, MODELS, [("pt_p", "pt_pi", "(p + pbar) / (pi+ + pi-)", (0, 0.8)),\n'
                             '    ("pt_Lam", "pt_K0S", "(Lambda + Lambdabar) / K0S", (0, 2.0))], suptitle="particle ratios");'),
        nbf.v4.new_markdown_cell("## 6. Charged jets R = 0.4"),
        nbf.v4.new_code_cell('P.spectra_figure(data, MODELS, REF, "jet0.4_sub", "jet", "pT,jet [GeV]", '
                             'r"$(1/N_{ev})\\,dN/dp_{T,jet}$ [1/GeV]", mode="as_is", deta=1.0, suptitle="charged jets R = 0.4, negatives subtracted");\n'
                             'P.spectra_figure(data, MODELS, REF, "jetz0.4_sub", "jetz", "pT,jet / pTHat", '
                             'r"$(1/N_{ev})\\,dN/d(p_{T,jet}/\\hat{p}_T)$", mode="as_is", deta=1.0, logy=False, '
                             'suptitle="charged jets R = 0.4: pT,jet / pTHat");'),
    ]
    nb = nbf.v4.new_notebook()
    nb["cells"] = c
    return nb


NOTEBOOKS = {"hybrid_had_models_c.ipynb": nb_models, "hybrid_vs_icol_closures_c.ipynb": nb_closures}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--execute", action="store_true",
                    help="also run them: executed copies (with outputs) and HTML in results/hybrid_had/")
    ap.add_argument("--only", choices=list(NOTEBOOKS), default=None, help="just this notebook")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(HERE.parent))
    import _paths  # noqa: F401
    out = _paths.RESULTS / "hybrid_had"
    out.mkdir(parents=True, exist_ok=True)
    for name, make in NOTEBOOKS.items():
        if a.only and name != a.only:
            continue
        nbf.write(make(), HERE / name)
        print(f"make_hybrid_had_nbs.py: wrote {HERE / name}")
        if a.execute:
            ex = out / name
            subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                            "--ExecutePreprocessor.timeout=1800", "--output", str(ex), str(HERE / name)],
                           check=True, cwd=HERE)
            subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", str(ex)], check=True,
                           cwd=HERE)
            print(f"make_hybrid_had_nbs.py: executed -> {ex} (+ .html)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
