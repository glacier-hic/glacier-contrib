#!/usr/bin/env python3
"""
analysis/OO-RHIC/hybrid_had/make_pp_had_nb.py -- writes hybrid_had_pp.ipynb, the p+p 200 GeV reference hadronized
by every model on the same partons (R4; committed without outputs).  `--execute` also writes an executed copy with
outputs and HTML to the git-ignored results/hybrid_had/.

    python pp_compare.py -j 8                 # the per-event rows (or RECOMPUTE = True in the notebook)
    python make_pp_had_nb.py [--execute]

Order: bookkeeping, positive hadrons (all events, then without / with a fluid), Hybrid's negative hadrons,
positive - negative, z, identified hadrons, charged jets, Hybrid's classes, checks.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
NAME = "hybrid_had_pp.ipynb"

SETUP = r'''import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
import _paths  # noqa: F401
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pp_compare as Q
plt.rcParams["figure.dpi"] = 110
pd.set_option("display.width", 220)
YPT = r"$d^2\sigma/(dp_T\,d\eta)$ [mb/GeV]"
YJ = r"$d\sigma/dp_{T,jet}$ [mb/GeV]  ($|\eta_{jet}| < 1 - R$)"
RECOMPUTE = False      # True: rerun pp_compare.py for these models (new or more files)
if RECOMPUTE:
    for m in MODELS + CHECKS:
        Q.run_model(m, j=8)
data = Q.load(MODELS + CHECKS)
PY8 = Q.load(list(Q.REFS))                 # standalone Pythia 8 references (own events: unpaired)
if RECOMPUTE:
    for m in Q.REFS:
        Q.run_model(m, j=8)
    PY8 = Q.load(list(Q.REFS))
print("pp_ref:", Q.PP_ROOT, "| offline:", Q.REHAD_ROOT, "| Hybrid:", Q.HYB_ROOT, "| Pythia:", Q.PY8_ROOT)
print("Pythia references:", {m: len(d["key"]) for m, d in PY8.items()}, "| data tables:", list(Q.load_pp_data()))
print({m: (int(d["n_files"]), len(d["key"])) for m, d in data.items()}, "(files, events)")
print("missing (no results yet):", [m for m in MODELS + CHECKS if m not in data])
if data:
    _ad, _w, _win = Q.align(data)
    print(f"common events: {len(_w)}; per window:", dict(zip([Q.wname(w) for w in Q.WINDOWS],
          np.bincount(_win, minlength=len(Q.WINDOWS)).tolist())))'''

METHOD = """**Samples.** pp_ref's chain (oo_bias.py phase 3: `pp200_isr_rhictune.xml`, soft MPI, b < 3 fm, vacuum jets,
MUSIC and iSS in the job), 8 pTHat windows 5-40 GeV, the first 10 jobs of each pp_ref window (seeds 880000 +
1000 k + 0..9, 500 events each, 40k events). Every model hadronizes **the same partons**: the offline models
from pp_ref's stored input, Hybrid in its own job (R4), whose stored partons are identical to pp_ref's event by
event (`hybrid_pp/scripts/verify_partons.py`). Per event the observables are averaged over its fragmentation
samples (pp_ref: n_frag 1 in the job; iCol-R, CL: 10 offline; Hybrid: 5 in the job).

**Stitching.** Spectra are cross sections, d sigma = sum over windows of sigma_k / N_k x the events' counts,
with the same weights for every model (the common events). Each selection (all, no fluid, with fluid) is
stitched on its own events.

**The fluid.** In about 35 % of the p+p events the strings make a fluid and MUSIC runs. Hybrid then samples
thermal partons on its surface, recombines or strings jet partons with them, and hadronizes the holes of the
thermal partons it used as negative hadrons. The vacuum jets have no holes, so the other models have no
negative hadrons. "No fluid" events show Hybrid on the jet partons alone.

**Errors** are statistical: a bootstrap over the events within each window, the same draws for every model,
so the ratios are paired (the parton-level fluctuations cancel). Ratio points only where the reference is
positive by more than 3 sigma.

**Data and Pythia.** The models are judged against the p+p data of the hard tune (`../data/data.json`,
`hard_tune/fetch_data.py`): PHENIX pi0 |y| < 0.35, STAR pi0 0 < y < 1 (E d3sigma/dp3) and STAR full jets R = 0.5
at |eta| < 0.5 and 0.5-0.9 (`hard_tune/observables.py`: visible particles above 0.2 GeV, the underlying event from
two cones at +-pi/2 subtracted; the jets' charged-constituent requirement is not applied here). The pi0 are decayed
in these files, so (pi+ + pi-)/2 stands in (as in auau_raa.py); STAR's eta/pi0 cannot be formed (eta decayed). The
standalone **Pythia 8.312** references, Monash (default) and STAR's Detroit tune, come from `refs/pythia_ref.py`
over the same 8 windows with X-SCAPE's decays (tau0 < 10 mm/c, pi0 and eta decayed): other events, so stitched
and bootstrapped on their own, their ratios to the models unpaired. The windows start at pTHat 5 GeV (hadrons below
~5 GeV and jets below ~7 GeV are incomplete, grey) and end at 40 GeV.

**Reference** is pp_ref (iColored in the job), the denominator of `../auau_calibration/auau_raa.py`. A Hybrid /
pp_ref ratio that is not 1 enters a Hybrid R_AA divided by pp_ref directly.

Model results, not vetted."""


def code(s):
    return nbf.v4.new_code_cell(s)


def md(s):
    return nbf.v4.new_markdown_cell(s)


def notebook():
    c = [md("# p+p 200 GeV: the jet hadronization models on the same partons (R4)\n\n"
            "`hybrid_had/` — does HybridHadronization \"as is\" give the same p+p hard spectrum as pp_ref "
            "(iColored), the reference of every Au+Au R_AA? Models:\n"
            "- **pp_ref** (`icol_job`): iColoredHadronization in the job, real 3dMCGlauber remnants, closure "
            "reconnect (n_frag 1); tuned to data\n"
            "- **iCol-R** (`icol`): the same model offline from the stored input (n_frag 10)\n"
            "- **CL+CPS** (`cl_shift`), **CL** (`cl_noshift`): ColorlessHadronization with / without its "
            "close-pair shift (n_frag 10)\n"
            "- **Hybrid original-like** (`hyb_orig`): HybridHadronization without remnants, "
            "eCMforHadronization 0 (the fake partons closing its strings at rest), thermal partons from MUSIC's "
            "surface where there is a fluid (n_frag 5)\n"
            "- **Hybrid eCM 200** (`hyb_ecm200`, R4b): the same with eCMforHadronization 200, the fakes along the beam "
            "(pz = +-sqrt(s)/6), as JETSCAPE runs Hybrid in p+p\n"
            "- **Hybrid with remnants** (`hyb_remn200`, R4c): R4b with 3dMCGlauber's real beam remnants "
            "(`--hybrid-remnants 1`), as the Au+Au `hyb_remn`: do its strings end on the remnants instead of thermal "
            "partons?\n"
            "- **Hybrid in vacuum** (`hyb_vac200`, R4d): R4b with `<thermal_partons>0` (X-SCAPE e148de14), no thermal "
            "partons even where a fluid exists; in the events without a fluid the same model as R4b (checked in section 10)\n\n"
            + METHOD),
         code('MODELS = ["icol_job", "icol", "cl_shift", "cl_noshift", "hyb_orig", "hyb_ecm200", "hyb_remn200", "hyb_vac200"]\n'
              'HYB = ["hyb_orig", "hyb_ecm200", "hyb_remn200", "hyb_vac200"]\n'
              'CHECKS = []\nREF = "icol_job"\n' + SETUP),
         md("## 1. Bookkeeping\nPer window: events, share with a fluid, and per event at |eta| < 1 the charged "
            "multiplicity (pT > 0.2 GeV) and energy of the positive and negative hadrons (the soft part includes "
            "the beam remnants' strings for the models with remnants)."),
         code("Q.bookkeeping_table(data, MODELS)"),
         md("## 2. Against p+p data\nThe pi0 stand-in and STAR's jets, every model (positive - negative) and the "
            "Pythia 8 references against the data; below, model / data with the data's stat (+) sys band. The "
            "normalization uncertainty of each data set (title) is not in the band."),
         code('for obs, key in (("inv_phenix_pi0", "phenix_pi0"), ("inv_star_pi0", "star_pi0")):\n'
              '    Q.data_figure(data, MODELS, PY8, obs, key, suptitle="pi0 stand-in (pi+ + pi-)/2");\n'
              '    display(Q.data_table(data, MODELS, PY8, obs, key))'),
         code('for obs, key in (("fjet_eta0", "star_jets_eta0"), ("fjet_eta1", "star_jets_eta1")):\n'
              '    Q.data_figure(data, MODELS, PY8, obs, key, suptitle="STAR full jets R = 0.5");\n'
              '    display(Q.data_table(data, MODELS, PY8, obs, key))'),
         md("## 3. Positive hadrons\n### All events\nh+- at |eta| < 1, stitched over the windows; ratio to pp_ref. "
            "Below ~3 GeV the soft hadrons of all windows mix; the hard spectrum (above ~5 GeV) is what the "
            "R_AA uses."),
         code('Q.spectra_figure(data, MODELS, REF, "pt_ch", mode="pos", suptitle="h+-, positive hadrons", refs=PY8);\n'
              'Q.ratio_table(data, MODELS, REF, "pt_ch", mode="pos")'),
         md("### Without and with a fluid\nHybrid / pp_ref per selection: without a fluid Hybrid has the jet partons "
            "only; with one it also recombines with thermal partons."),
         code('for m in HYB:\n'
              '    Q.split_figure(data, m, REF, "pt_ch", mode="pos", suptitle=f"h+- (positive): {m} / pp_ref");\n'
              'Q.split_figure(data, "cl_shift", REF, "pt_ch", mode="pos", suptitle="h+- (positive): CL+CPS / pp_ref");\n'
              'for sel in ("nomed", "med"):\n'
              '    Q.spectra_figure(data, MODELS, REF, "pt_ch", mode="pos", sel=sel, suptitle="h+-, positive hadrons");'),
         md("## 4. Negative hadrons (Hybrid)\nThe holes of the thermal partons Hybrid used, in the events with a "
            "fluid. Shown against Hybrid's own positive hadrons: the share it subtracts."),
         code('fig = Q.spectra_figure(data, ["hyb_orig"], "hyb_orig", "pt_ch", mode="neg", sel="med", '
              'suptitle="Hybrid negative h+- (events with a fluid)")\n'
              'ad, w, win = Q.align({"hyb_orig": data["hyb_orig"]}, "med") if "hyb_orig" in data else (None, [], None)\n'
              'if len(w):\n'
              '    c, e, _ = Q.boot_stitched(win, w, [ad["hyb_orig"]["pt_ch_neg"]], den_arrs=[ad["hyb_orig"]["pt_ch_pos"]])\n'
              '    edges = data["hyb_orig"]["pt_edges"]\n'
              '    display(pd.DataFrame({"pT": [f"{a:g}-{b:g}" for a, b in zip(edges[:-1], edges[1:])], '
              '"negative / positive": c[0].round(4), "err": e[0].round(4)}).set_index("pT").T)'),
         md("## 5. Positive - negative\nh+- with Hybrid's negative hadrons subtracted (the other models have none): "
            "the spectrum a Hybrid R_AA would put in its denominator if Hybrid's own p+p were used."),
         code('Q.spectra_figure(data, MODELS, REF, "pt_ch", suptitle="h+- (positive - negative)", refs=PY8);\n'
              'Q.split_figure(data, "hyb_orig", REF, "pt_ch", suptitle="h+- (positive - negative): Hybrid / pp_ref");\n'
              'Q.ratio_table(data, MODELS, REF, "pt_ch")'),
         md("### auau_raa.py's acceptances\nPions at |eta| < 0.35 (PHENIX's pi0 stand-in) and the hard partons' "
            "|y| < 1 \"any\" cut auau_raa.py applies to pp_ref."),
         code('Q.spectra_figure(data, MODELS, REF, "pt_pi035", ycut=True, suptitle="pi+- |eta| < 0.35 (positive - negative)");\n'
              'Q.ratio_table(data, MODELS, REF, "pt_pi035", ycut=True)'),
         md("## 6. Against z = pT / pTHat\nWindow by window (no stitching): a difference that lines up in z over "
            "the eight jet scales is fragmentation-like; one that lines up in pT comes from the soft side "
            "(remnants, thermal partons)."),
         code('Q.z_figure(data, MODELS, REF, "z_ch", mode="pos", suptitle="h+- against z, positive hadrons: model / pp_ref");\n'
              'Q.z_figure(data, MODELS, REF, "z_ch", mode="pos", sel="nomed", suptitle="h+- against z, positive hadrons: model / pp_ref");'),
         md("## 7. Identified hadrons\npi+-, then p/pi, K/pi and Lambda/K0S (Lambda and K0S are not decayed: "
            "tau0 < 10 mm/c), stitched, positive - negative."),
         code('Q.spectra_figure(data, MODELS, REF, "pt_pi", suptitle="pi+- |eta| < 1 (positive - negative)", refs=PY8);\n'
              'Q.species_ratio_figure(data, MODELS, [("pt_p", "pt_pi", "(p + pbar) / (pi+ + pi-)", (0, 0.8)),\n'
              '    ("pt_K", "pt_pi", "(K+ + K-) / (pi+ + pi-)", (0, 1.0)),\n'
              '    ("pt_Lam", "pt_K0S", "(Lambda + Lambdabar) / K0S", (0, 2.0))], suptitle="particle ratios");\n'
              'Q.species_ratio_figure(data, MODELS, [("pt_p", "pt_pi", "(p + pbar) / (pi+ + pi-)", (0, 0.8)),\n'
              '    ("pt_K", "pt_pi", "(K+ + K-) / (pi+ + pi-)", (0, 1.0)),\n'
              '    ("pt_Lam", "pt_K0S", "(Lambda + Lambdabar) / K0S", (0, 2.0))], sel="nomed", suptitle="particle ratios");'),
         md("## 8. Charged jets\nanti-kT, constituents pT > 0.2 GeV, |eta_jet| < 1 - R; raw, and with the negative "
            "charged hadrons in the cone subtracted (Hybrid only). Then pT,jet / pTHat per window."),
         code('for R in Q.JET_R:\n'
              '    Q.spectra_figure(data, MODELS, REF, f"jet{R}_raw", kind="jet", mode="as_is", deta=1.0, xlabel="pT,jet [GeV]", '
              'ylabel=YJ, suptitle=f"charged jets R = {R}, raw");\n'
              '    Q.spectra_figure(data, MODELS, REF, f"jet{R}_sub", kind="jet", mode="as_is", deta=1.0, xlabel="pT,jet [GeV]", '
              'ylabel=YJ, suptitle=f"charged jets R = {R}, negatives in the cone subtracted");\n'
              '    Q.split_figure(data, "hyb_orig", REF, f"jet{R}_sub", kind="jet", mode="as_is", xlabel="pT,jet [GeV]", '
              'suptitle=f"charged jets R = {R} (subtracted): Hybrid / pp_ref");\n'
              '    display(Q.ratio_table(data, MODELS, REF, f"jet{R}_sub", kind="jet", mode="as_is"))'),
         md("## 9. Hybrid: where its hadrons come from\nFirst each class relative to pp_ref's positive h+- (all, no fluid, "
            "with fluid; the excess over pp_ref by class), then the share of each class among the positive charged hadrons "
            "(|eta| < 1): recombination shower-shower (811) and shower-thermal (812), strings (821) and strings "
            "with a thermal parton (822)."),
         code('for sel in ("all", "nomed", "med"):\n'
              '    print(f"--- {sel}: class / pp_ref positive h+- (|eta| < 1)")\n'
              '    display(Q.class_table(data, HYB, sel=sel))\n'
              'for m in HYB:\n'
              '    for sel in ("all", "nomed", "med"):\n'
              '        Q.composition_figure(data, m, sel=sel, suptitle=f"HybridHadronization classes ({m})");'),
         md("## 10. Checks\nHybrid in vacuum (R4d) against R4b in the events without a fluid (they should be identical), the "
            "Hybrid variants per selection, then pp_ref (in the job, n_frag 1) against iCol-R offline (n_frag 10): the same model on the "
            "same input; the positive hadrons should agree within errors. Then the parton identity of the Hybrid "
            "jobs with pp_ref (from `verify_partons.py --json`, if it was run)."),
         code('print("Hybrid in vacuum (R4d) against R4b in the events without a fluid: the same model, so R4d / R4b = 1 within errors")\n'
              'display(Q.ratio_table(data, ["hyb_ecm200", "hyb_vac200"], "hyb_ecm200", "pt_ch", mode="pos", sel="nomed"))\n'
              'print("event by event (not expected: Hybrid\'s Pythia draws extra random numbers in every fluid event of R4b)")\n'
              'display(Q.identical_rows(data, "hyb_vac200", "hyb_ecm200", sel="nomed"))\n'
              'for sel in ("all", "nomed", "med"):\n'
              '    print(f"--- positive h+- / pp_ref, {sel}")\n'
              '    display(Q.ratio_table(data, ["icol_job"] + HYB, REF, "pt_ch", mode="pos", sel=sel))'),
         code('Q.spectra_figure(data, ["icol_job", "icol"], REF, "pt_ch", mode="pos", ratio_ylim=(0.8, 1.2), '
              'suptitle="iColored in the job against offline");\n'
              'import json\n'
              'vj = Q.HYB_ROOT / "verify_partons.json"\n'
              'if vj.exists():\n'
              '    v = json.loads(vj.read_text())\n'
              '    print("parton identity Hybrid vs pp_ref:", v["total"])\n'
              '    bad = [j for j in v["jobs"] if j.get("differ") or j.get("missing_in_ref") or j.get("missing_in_hyb") or j.get("error")]\n'
              '    print("jobs with differences:", [(j["window"], j["file"]) for j in bad] or "none")\n'
              'else:\n'
              '    print(f"no {vj}: python {Q.HYB_ROOT}/scripts/verify_partons.py --json {vj}")'),
         ]
    for i, cell in enumerate(c):                  # stable ids: the committed file only changes with its content
        cell["id"] = f"pp-{i:02d}"
    nb = nbf.v4.new_notebook()
    nb["cells"] = c
    return nb


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--execute", action="store_true",
                    help="also run it: executed copy (with outputs) and HTML in results/hybrid_had/")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(HERE.parent))
    import _paths  # noqa: F401
    out = _paths.RESULTS / "hybrid_had"
    out.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook(), HERE / NAME)
    print(f"make_pp_had_nb.py: wrote {HERE / NAME}")
    if a.execute:
        ex = out / NAME
        # --Exporter.preprocessors=[]: a machine-wide jupyter_nbconvert_config.json may list preprocessors of
        # packages this environment lacks (rhicML: jupyter_contrib_nbextensions); the command line wins
        nbc = [sys.executable, "-m", "jupyter", "nbconvert", "--Exporter.preprocessors=[]"]
        subprocess.run(nbc + ["--to", "notebook", "--execute", "--ExecutePreprocessor.timeout=1800",
                              "--output", str(ex), str(HERE / NAME)], check=True, cwd=HERE)
        subprocess.run(nbc + ["--to", "html", str(ex)], check=True, cwd=HERE)
        print(f"make_pp_had_nb.py: executed -> {ex} (+ .html)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
