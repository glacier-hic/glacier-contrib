#!/usr/bin/env python3
"""
analysis/OO-RHIC/hybrid_had/make_hybrid_had_nbs.py -- writes the two notebooks of this directory (committed
without outputs; run them, or `--execute`, which also writes executed copies with outputs and HTML to the
git-ignored results/hybrid_had/):

    hybrid_had_models_c.ipynb          iCol-R, Colorless with / without close-pair shift, Hybrid (both settings)
    hybrid_vs_icol_closures_c.ipynb    Hybrid against iColored with its four colour closures

    python make_hybrid_had_nbs.py [--execute] [--only NAME]

Order of every notebook: the positive hadrons (the jet hadronization proper, same partons for every
model), the negative hadrons (the holes; for iColored also the partner copies, for Hybrid also the holes
of the thermal partons it used), then positive - negative.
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
import pandas as pd
import matplotlib.pyplot as plt
import had_compare as H
import had_plots as P
plt.rcParams["figure.dpi"] = 110
pd.set_option("display.width", 220)
YPT = r"$(1/N_{ev})\,d^2N/(dp_T\,d\eta)$ [1/GeV]"
YZ = r"$(1/N_{ev})\,d^2N/(dz\,d\eta)$"
YJ = r"$(1/N_{ev})\,dN/dp_{T,jet}$ [1/GeV]"
YJZ = r"$(1/N_{ev})\,dN/d(p_{T,jet}/\hat{p}_T)$"
RECOMPUTE = False      # True: rerun had_compare.py for these models (new or more files)
if RECOMPUTE:
    for m in MODELS + CHECKS:
        H.run_model(m, j=6)
data = H.load(MODELS + CHECKS)
print({m: (int(d["n_files"]), len(d["key"])) for m, d in data.items()}, "(files, events)")
print("missing (no results yet):", [m for m in MODELS + CHECKS if m not in data])'''

METHOD = """**Method.** Run 1' part (c): Au+Au 200 GeV, b < 4.7 fm (0-10 %), XS-ISR with Type 3 energy loss (Matter
+ LBT), MUSIC reused for 20 events, pTHat windows 5-7 and 7-9 GeV (seeds 969001-969080, 200 events each).
Every model hadronizes **the same partons** (identical event by event), so the models are compared
**per window, paired on the event**: within a window every event has the same weight, no window stitching.
Per event the observables are averaged over its fragmentation samples (iColored and Colorless: n_frag 10
offline; Hybrid: n_frag 5 in the job, thermal partons sampled again per sample).

**Positive and negative hadrons.** The positive hadrons are the jet hadronization proper (each model also
adds medium partons of its own: iColored the holes' colour partners, Hybrid the thermal partons it
recombines or strings with). The negative hadrons subtract what the medium lost: the holes (and the
borrowed partons). Colorless and Hybrid hadronize them themselves (pstat < 0); for iColored
`prod_OO_isr/negative_hadrons.py` hadronizes holes + partner copies, **since 2026-11-28 with random string
pairing**: the nearest-angle pairing used before put nearby holes on low-mass strings that collapsed into
one hadron with both momenta, 4-16x more negative h+- at 2-4 GeV than there are holes (section 3).

**Errors** are statistical, from a bootstrap over the error groups (the 20 events sharing a reused
medium); model ratios are paired (same events, same draws), so the parton-level fluctuations cancel. Ratio
panels show only bins where the reference is positive by more than 3 sigma.

**The two windows** are two jet scales (pTHat ~ 6 and ~ 8 GeV). A difference that lines up in
z = pT / pTHat between them is fragmentation-like; one that lines up in pT is medium-like. Hadrons above
~ 5 GeV are not complete here (higher windows missing): this is not an R_AA.

Model results, not vetted."""


def code(s):
    return nbf.v4.new_code_cell(s)


def md(s):
    return nbf.v4.new_markdown_cell(s)


def positive_cells(ref_name):
    return [
        md("## 2. Positive hadrons\nThe jet hadronization of the same partons; ratio panels to " + ref_name + "."),
        code('P.spectra_figure(data, MODELS, REF, "pt_ch", "pt", "pT [GeV]", YPT, mode="pos", suptitle="h+-, positive hadrons");\n'
             'P.ratio_table(data, MODELS, REF, "pt_ch", mode="pos")'),
        md("### Against z = pT / pTHat (positive)"),
        code('P.z_scaling_figure(data, MODELS, REF, "z_ch", suptitle="h+- against z, positive hadrons: model / reference", mode="pos");'),
        md("### Identified hadrons (positive)\npi+-, then p/pi, K/pi and Lambda/K0S (Lambda and K0S are not decayed: "
           "tau0 < 10 mm/c)."),
        code('P.spectra_figure(data, MODELS, REF, "pt_pi", "pt", "pT [GeV]", YPT, mode="pos", suptitle="pi+-, positive hadrons");\n'
             'P.species_ratio_figure(data, MODELS, [("pt_p", "pt_pi", "(p + pbar) / (pi+ + pi-)", (0, 0.8)),\n'
             '    ("pt_K", "pt_pi", "(K+ + K-) / (pi+ + pi-)", (0, 1.0)),\n'
             '    ("pt_Lam", "pt_K0S", "(Lambda + Lambdabar) / K0S", (0, 2.0))], suptitle="particle ratios, positive hadrons", mode="pos");'),
    ]


def net_cells(ref_name):
    return [
        md("## 4. Positive - negative\nThe jet's hadrons with the medium's loss subtracted. Ratios to " + ref_name +
           " only where it is significantly positive; the second figure shows the difference to it."),
        code('P.spectra_figure(data, MODELS, REF, "pt_ch", "pt", "pT [GeV]", YPT, suptitle="h+- (positive - negative)");\n'
             'P.spectra_figure(data, MODELS, REF, "pt_ch", "pt", "pT [GeV]", YPT, bottom="diff", '
             'suptitle="h+- (positive - negative): difference to the reference");\n'
             'P.ratio_table(data, MODELS, REF, "pt_ch")'),
        code('P.z_scaling_figure(data, MODELS, REF, "z_ch", suptitle="h+- against z, positive - negative: model / reference");'),
    ]


def jet_subtraction_cells(Rs, closures=False):
    rs = ", ".join(f"{R}" for R in Rs)
    extra = (" The closures differ exactly in their partners, so (b) subtracts each closure's own partner copies."
             if closures else
             " (b) does not subtract what a model adds of its own beyond the partners, such as Hybrid's thermal "
             "partons; the difference to (a) shows how much of that its negative pass removes.")
    return [
        md(f"## 6. Jet subtraction: negative hadrons or 2/3 of the parton-level negatives (R = {rs})\n"
           "The same jets (positive charged constituents), subtracted in two ways: (a) the negative charged hadrons "
           "inside dR < R of the jet axis, as in section 5; (b) 2/3 of the transverse momentum of the parton-level "
           "negatives inside dR < R: the holes for every model, for iColored also the copies of its partners (it "
           "hadronized the partners with its positive hadrons). 2/3 is the charged fraction of an isospin-symmetric "
           "hadronization (`oo_analysis_rhic.CHARGED_FRAC`, as in `auau_raa.py` and `closure_bias/validate_holes.py`). "
           "The holes are the same for every model (identical partons) and carry no constituent cut." + extra +
           "\n\nFirst the jet yield with (b) over the yield with (a), then the mean pT subtracted per jet against the "
           "raw jet pT, then the models compared with (b)."),
        code(f'Rs = {tuple(Rs)!r}\n'
             'P.subtraction_figure(data, MODELS, Rs, suptitle="charged jets: parton-level (2/3) against negative-hadron subtraction");\n'
             'P.subtracted_pt_figure(data, MODELS, Rs, suptitle="pT subtracted per jet");\n'
             'P.subtraction_table(data, MODELS, Rs)'),
        code('for R in Rs:\n'
             '    P.spectra_figure(data, MODELS, REF, f"jet{R}_psub", "jet", "pT,jet [GeV]", YJ, mode="as_is", deta=1.0, '
             'suptitle=f"charged jets R = {R}, 2/3 of the parton-level negatives in the cone subtracted");'),
    ]


def nb_models():
    c = [md("# Jet hadronization models on the same partons: iCol-R, Colorless, Hybrid (run 1' part c)\n\n"
            "`hybrid_had/` — HybridHadronization in the Au+Au ISR chain. Models:\n"
            "- **iCol-R**: iColoredHadronization with the real 3dMCGlauber remnants, closure reconnect (n_frag 10)\n"
            "- **CL+CPS**: ColorlessHadronization with its close-pair shift; **CL**: without it (n_frag 10)\n"
            "- **Hybrid original-like**: HybridHadronization without remnants, LBT's partons untagged, "
            "eCMforHadronization 0 (n_frag 5)\n"
            "- **Hybrid remnants**: with the real remnants and LBT's colour tags (n_frag 5)\n\n"
            "Both Hybrid settings sample their thermal partons on MUSIC's freeze-out surface (Tc = MUSIC's "
            "0.15 GeV; Matter and LBT stop at 0.16). Only Colorless has the close-pair shift.\n\n" + METHOD),
         code('MODELS = ["icol", "cl_shift", "cl_noshift", "hyb_orig", "hyb_remn"]\n'
              'CHECKS = ["icol_job", "icol_reco", "icol_negnear", "icol_negfar"]\nREF = "icol"\n' + SETUP),
         md("## 1. Bookkeeping at mid-rapidity\nPer event, |eta| < 1: charged multiplicity (pT > 0.2 GeV) and "
            "energy of the positive and negative hadrons and their difference."),
         code("P.bookkeeping_table(data, MODELS)"),
         *positive_cells("iCol-R"),
         md("## 3. Negative hadrons\nPer model (iColored: random pairing). Then iCol-R's negative pass with the "
            "three pairings, nearest (before the fix), random (now) and farthest (20 files): the nearest pairing "
            "made hadrons harder than the holes (central Au+Au, |eta| < 1, window 5-7 GeV, per event at 2-3 GeV: "
            "0.19 holes + partner copies, 0.71 negative h+- nearest, 0.10 random, 0.07 farthest)."),
         code('P.spectra_figure(data, MODELS, REF, "pt_ch", "pt", "pT [GeV]", YPT, mode="neg", suptitle="h+-, negative hadrons");\n'
              'P.spectra_figure(data, ["icol", "icol_negnear", "icol_negfar"], REF, "pt_ch", "pt", "pT [GeV]", YPT, '
              'mode="neg", ratio_ylim=(0, 6), suptitle="iCol-R negative hadrons: pairing random / nearest (old) / farthest");'),
         *net_cells("iCol-R"),
         code('P.spectra_figure(data, ["icol", "icol_negnear"], REF, "pt_ch", "pt", "pT [GeV]", YPT, bottom="diff", '
              'suptitle="iCol-R positive - negative: random pairing against the old nearest pairing");'),
         md("## 5. Charged jets\nanti-kT, constituents pT > 0.2 GeV, |eta_jet| < 1 - R; the negative charged hadrons in "
            "the cone subtracted (raw: without). Then pT_jet / pTHat (how much of the hard energy the cone holds)."),
         code('for R in H.JET_R:\n'
              '    P.spectra_figure(data, MODELS, REF, f"jet{R}_raw", "jet", "pT,jet [GeV]", YJ, mode="as_is", deta=1.0, '
              'suptitle=f"charged jets R = {R}, positive hadrons only (raw)");\n'
              '    P.spectra_figure(data, MODELS, REF, f"jet{R}_sub", "jet", "pT,jet [GeV]", YJ, mode="as_is", deta=1.0, '
              'suptitle=f"charged jets R = {R}, negatives in the cone subtracted");\n'
              '    P.spectra_figure(data, MODELS, REF, f"jetz{R}_sub", "jetz", "pT,jet / pTHat", YJZ, mode="as_is", deta=1.0, '
              'logy=False, suptitle=f"charged jets R = {R}: pT,jet / pTHat (subtracted)");'),
         *jet_subtraction_cells((0.2, 0.4)),
         md("## 7. Hybrid: where its hadrons come from\nShare of each class among the positive charged hadrons (|eta| < 1)."),
         code('P.composition_figure(data, ["hyb_orig", "hyb_remn"], suptitle="HybridHadronization classes");'),
         md("## 8. Checks\niCol-R three ways: offline n_frag 10 (rehadronize_jets.py, from the stored input), in the job "
            "(n_frag 1) and rehadronize_icolored.py (closure reconnect, from the stored partons): the same model, "
            "ratios of the positive hadrons should be 1 within errors."),
         code('P.spectra_figure(data, ["icol", "icol_job", "icol_reco"], REF, "pt_ch", "pt", "pT [GeV]", YPT, mode="pos", '
              'suptitle="iCol-R three ways, positive hadrons", ratio_ylim=(0.7, 1.3));\n'
              'P.ratio_table(data, ["icol_job", "icol_reco"], REF, "pt_ch", mode="pos")'),
         ]
    nb = nbf.v4.new_notebook()
    nb["cells"] = c
    return nb


def nb_closures():
    c = [md("# Hybrid against iColored's colour closures (run 1' part c)\n\n"
            "`hybrid_had/` — how much of the Hybrid / iColored difference is the closing of the colour lines "
            "that end in the medium. iColored (real remnants, n_frag 10) with:\n"
            "- **reconnect** (default): open ends joined within a shower by the shortest string, the holes' "
            "medium partners for the rest\n"
            "- **reconnect_global**: joined across showers too (fewer partners)\n"
            "- **thermal**: every hole gets its medium partner\n"
            "- **fake**: soft (anti)quarks along the beam, no partners\n\n"
            "against Hybrid original-like and Hybrid with remnants (n_frag 5). Each closure's negative hadrons "
            "are its holes + its own partner copies (`rehadronize_icolored.py --store-input`, then "
            "`negative_hadrons.py --pairing random`; fake: holes only).\n\n" + METHOD),
         code('MODELS = ["icol_reco", "icol_rglobal", "icol_thermal", "icol_fake", "hyb_orig", "hyb_remn"]\n'
              'CHECKS = []\nREF = "icol_reco"\n' + SETUP),
         md("## 1. The closures' partners and the bookkeeping\nPer event (from the negative-hadron files): holes, "
            "partners and their energies; then multiplicity and energy at mid-rapidity."),
         code(r'''import glob, h5py, hdf5plugin
recs = []
for m, cl in (("icol_reco", "reconnect"), ("icol_rglobal", "reconnect_global"), ("icol_thermal", "thermal"), ("icol_fake", "fake")):
    acc = {k: [] for k in ("neg_n_holes", "neg_hole_E", "neg_n_partners", "neg_partner_E", "neg_in_E")}
    for f in sorted(glob.glob(str(H.NEG / cl / "c" / "*_hadrons_jet_neg.h5"))):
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
display(pd.DataFrame(recs).set_index("closure").round(2))
P.bookkeeping_table(data, MODELS)'''),
         *positive_cells("closure reconnect"),
         md("## 3. Negative hadrons"),
         code('P.spectra_figure(data, MODELS, REF, "pt_ch", "pt", "pT [GeV]", YPT, mode="neg", suptitle="h+-, negative hadrons");'),
         *net_cells("closure reconnect"),
         md("## 5. Charged jets R = 0.4"),
         code('P.spectra_figure(data, MODELS, REF, "jet0.4_raw", "jet", "pT,jet [GeV]", YJ, mode="as_is", deta=1.0, '
              'suptitle="charged jets R = 0.4, positive hadrons only (raw)");\n'
              'P.spectra_figure(data, MODELS, REF, "jet0.4_sub", "jet", "pT,jet [GeV]", YJ, mode="as_is", deta=1.0, '
              'suptitle="charged jets R = 0.4, negatives in the cone subtracted");\n'
              'P.spectra_figure(data, MODELS, REF, "jetz0.4_sub", "jetz", "pT,jet / pTHat", YJZ, mode="as_is", deta=1.0, '
              'logy=False, suptitle="charged jets R = 0.4: pT,jet / pTHat (subtracted)");'),
         *jet_subtraction_cells((0.4,), closures=True),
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
