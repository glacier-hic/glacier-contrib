#!/usr/bin/env python3
"""
analysis/OO-RHIC/hybrid_had/make_hybrid_had_raa_nb.py -- writes hybrid_had_raa.ipynb (committed without outputs): the
hard-hadron and charged-jet R_AA of run 1' parts (b) + (c) for iCol-R, CL+CPS and HybridHadronization original-like
as is, against PHENIX and STAR Au+Au data (raa_compare.py), and the dependence of Hybrid's net hadrons on its hard
negative tail and on the stitching rule.  --execute runs it into ../results/hybrid_had/ (with outputs, + HTML).

The inputs are auau_calibration/auau_raa.py's results, made by ~/prod/AuAu-RHIC_runs/hybrid/raa_bc.sh.
Model results, not vetted.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
NAME = "hybrid_had_raa.ipynb"


def md(s):
    return nbf.v4.new_markdown_cell(s)


def code(s):
    return nbf.v4.new_code_cell(s)


INTRO = """# Hard-hadron and charged-jet R<sub>AA</sub>: iCol-R, CL+CPS and Hybrid as is, against Au+Au data (run 1' parts b + c)

`hybrid_had/` — the first comparison with data, on the hard charged-hadron and pion spectra (5–15 GeV), where the jet
hadronization dominates and the bulk hardly matters, then on STAR's charged jets (8–30 GeV).

- **Events.** Run 1' parts (b) and (c) of the Au+Au calibration: 0–10 % (b < 4.7 fm), XS-ISR with Type 3 energy loss
  (Matter + LBT), MUSIC reused for 20 jet events, pTHat windows 5–40 GeV. Part (b) has 150 jobs of 280 events
  (7 windows, 7–40 GeV), part (c) 80 jobs of 200 events (5–7 and 7–9 GeV): about 6,000–14,000 events per window.
  The windows above 40 GeV (part a) feed less than 0.5 % of the hadrons below 15 GeV and are left out. All models
  hadronize the same partons.
- **Models.**
  - iCol-R: iColored with the real remnants, closure reconnect, offline n<sub>frag</sub> 10. Its holes + partner
    copies are subtracted as negative hadrons with random pairing (the temporary default).
  - CL+CPS: Colorless with the close-pair shift, offline n<sub>frag</sub> 10, its own negative hadrons.
  - Hybrid original-like **as is**: no remnants, LBT without colour tags, `eCMforHadronization` 0, n<sub>frag</sub> 5
    (part c) and 2 (part b). Its own negative hadrons are subtracted, including their hard tail (the Pythia
    ministring cascade of its negative pass). The positive-only version shows what that tail does: real holes give
    almost nothing above 5 GeV.
- **p+p reference.** pp_ref, iColored in the same chain, tuned to p+p data, for all models. Hybrid also against its
  own vacuum p+p (R4d: `eCMforHadronization` 200, `<thermal_partons>0`), which is 1.1–1.3 of pp_ref.
- **Data.** PHENIX π<sup>0</sup> 0–10 % (1208.2254), STAR π<sup>±</sup> 0–12 % (1110.0579), STAR (h<sup>+</sup> + h<sup>−</sup>)/2
  0–5 % and 10–20 % (nucl-ex/0305015), STAR charged jets 0–10 %, R = 0.2, 0.3, 0.4 (R<sub>AA</sub><sup>Pythia</sup>,
  2006.00582 Fig. 17). The model is in each measurement's bins and acceptance. Global normalization uncertainties are
  shown as grey boxes at R<sub>AA</sub> = 1.
- **Charged jets.** STAR's definition: anti-k<sub>T</sub>, |η<sub>jet</sub>| < 1 − R, a leading track above 5 GeV in
  Au+Au only (STAR's p+p reference is PYTHIA without the cut; here it is pp_ref without the cut). The hole subtraction
  is at hadron level where the model has negative hadrons (iCol-R, CL+CPS, Hybrid as is), otherwise parton holes +
  partner copies × 2/3 (Hybrid positive only).
- **Stitching.** σ-weighted over the windows; a window enters a bin only where the p+p reference has at least 10
  events with entries (auau_raa.py `--min-entries 10`). Every result also carries R<sub>AA</sub> with all windows;
  section 4 shows that Hybrid's net hadrons depend on the rule.

Model results, not vetted."""


def nb():
    c = [md(INTRO),
         code("import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent))\nimport _paths  # noqa: F401\n"
              "import pandas as pd\nimport matplotlib.pyplot as plt\nimport raa_compare as RC\n"
              "plt.rcParams['figure.dpi'] = 110\npd.set_option('display.width', 250)\npd.set_option('display.max_colwidth', 80)\n"
              "res = RC.load()\nprint('models with results:', list(res))\nRC.summary(res)"),
         md("## 1. Hard hadrons against data, with pp_ref as the p+p reference\nThe common denominator, which describes STAR's p+p "
            "π<sup>0</sup> and jets (`hybrid_had_pp.ipynb`)."),
         code('RC.figure(res, ["icol", "clcps", "hyb", "hyb_pos"], '
              '"Hard-hadron R_AA, run 1\' (b)+(c), all models over pp_ref (model results, not vetted)");'),
         md("Per bin: model R<sub>AA</sub> ± stat / data ± (stat ⊕ syst), then model / data and the effective number of "
            "Au+Au events in the bin."),
         code('print("STAR (h+ + h-)/2, 0-5 %"); display(RC.table(res, ["icol", "clcps", "hyb", "hyb_pos"], "had_star"))\n'
              'print("PHENIX pi0, 0-10 %"); display(RC.table(res, ["icol", "clcps", "hyb", "hyb_pos"], "pion"))\n'
              'print("STAR pi+-, 0-12 %"); display(RC.table(res, ["icol", "clcps", "hyb", "hyb_pos"], "pion_star"))'),
         md("## 2. Charged jets against STAR, with pp_ref as the p+p reference\nSTAR's 0–10 % R<sub>AA</sub><sup>Pythia</sup>: "
            "filled stars are the bins STAR calls unbiased, open stars the ones still biased by the leading-track cut "
            "(the model has the same cut, so both compare). Bars: STAR's shape syst., boxes: correlated syst. Hybrid's "
            "positive-only jets subtract the parton holes × 2/3 instead of its negative hadrons."),
         code('RC.jet_figure(res, ["icol", "clcps", "hyb", "hyb_pos"], '
              '"Charged-jet R_AA (STAR\'s definition), run 1\' (b)+(c), all models over pp_ref (model results, not vetted)");'),
         md("Per bin: model R<sub>AA</sub> ± stat / STAR (+ and − shape ⊕ correlated syst.), then model / data and "
            "n<sub>eff</sub>; \"b\" marks the biased bins."),
         code('for R in (0.2, 0.3, 0.4):\n'
              '    print(f"STAR charged jets R = {R}, 0-10 %")\n'
              '    display(RC.jet_table(res, ["icol", "clcps", "hyb", "hyb_pos"], R))'),
         md("## 3. Hybrid against its own vacuum p+p\nHybrid's Au+Au over Hybrid's vacuum p+p (R4d), next to Hybrid over "
            "pp_ref. R4d is 1.1–1.3 of pp_ref for hadrons, so this R<sub>AA</sub> is lower by that factor: the size of "
            "Hybrid's vacuum difference. The same for the charged jets."),
         code('RC.figure(res, ["hyb", "hyb_pos", "hyb_vac", "hyb_vac_pos"], '
              '"Hybrid as is: R_AA over pp_ref and over Hybrid\'s vacuum p+p (R4d) (model results, not vetted)");\n'
              'print("STAR (h+ + h-)/2, 0-5 %"); display(RC.table(res, ["hyb", "hyb_pos", "hyb_vac", "hyb_vac_pos"], "had_star"))'),
         code('RC.jet_figure(res, ["hyb", "hyb_pos", "hyb_vac", "hyb_vac_pos"], '
              '"Hybrid as is, charged jets: over pp_ref and over Hybrid\'s vacuum p+p (R4d) (model results, not vetted)");\n'
              'print("STAR charged jets R = 0.2, 0-10 %"); display(RC.jet_table(res, ["hyb", "hyb_pos", "hyb_vac", "hyb_vac_pos"], 0.2))'),
         md("## 4. Hybrid's hard negative tail and the stitching rule\n"
            "Hybrid's negative pass makes hard negative hadrons that its holes cannot account for (Pythia's ministring "
            "collapses hand their energy to one recoiling string). They come with every event, whatever the jet, so "
            "with σ-weighting they weigh most in the low p<sub>T</sub>Hat windows. Those are the windows the "
            "min-entries rule drops at 5–10 GeV, because pp_ref has few events with entries there. Two checks:\n"
            "- the same R<sub>AA</sub> with all windows (no rule);\n"
            "- Hybrid with its negative hadrons above 4 GeV dropped (`auau_raa.py --neg-ptmax 4`): the tail removed, the "
            "soft negatives kept. Above 4 GeV this equals the positive-only hadrons by construction; cuts at 2 and "
            "3 GeV (`raa_negpt.sh`) give the same hadron bins.\n\n"
            "Per bin: with the rule / all windows, and the share of the all-windows Au+Au yield that the rule leaves "
            "out. Where Hybrid's net yield with all windows is near zero or negative, that share is large and can "
            "change sign."),
         code('HM = ["icol", "clcps", "hyb", "hyb_cut4", "hyb_pos"]\n'
              'print("STAR (h+ + h-)/2 bins, 0-5 %"); display(RC.rule_table(res, HM, "had_star"))\n'
              'print("STAR pi+- bins, 0-12 %"); display(RC.rule_table(res, HM, "pion_star"))'),
         md("The charged jets (STAR's definition): Hybrid net against the tail cut. The hard negatives are rare in a "
            "cone, and the leading-track cut keeps the low windows' jets out."),
         code('import numpy as np\n'
              'for R in (0.2, 0.3, 0.4):\n'
              '    a, b = (np.array(res[k]["raa"][f"chjet_R{R}_star"]["raa"]) for k in ("hyb", "hyb_cut4"))\n'
              '    an, bn = (np.array(res[k]["raa"][f"chjet_R{R}_star"]["raa_norule"]) for k in ("hyb", "hyb_cut4"))\n'
              '    print(f"R = {R}: tail cut / net - 1, largest over the bins: {np.nanmax(np.abs(b / a - 1)):.3f} "\n'
              '          f"(rule), {np.nanmax(np.abs(bn / an - 1)):.3f} (all windows)")\n'
              'display(RC.rule_table(res, ["hyb", "hyb_cut4", "hyb_pos"], "chjet_R0.4_star"))'),
         md("## 5. Reading\n- The data's centralities differ slightly: PHENIX 0–10 % and STAR's jets match the events, STAR "
            "h<sup>±</sup> is 0–5 % (more suppressed), STAR π<sup>±</sup> 0–12 %.\n"
            "- Below about 5–6 GeV the bulk adds to the measured spectra; these model R<sub>AA</sub> are jet hadrons only.\n"
            "- Hybrid's net hadron R<sub>AA</sub> includes the hard negative tail of its negative pass and depends on "
            "the stitching rule (section 4); with all windows it is negative at 5–10 GeV. With the tail removed it "
            "equals the positive-only R<sub>AA</sub>, close to what a fixed negative pass would give above 5 GeV.\n"
            "- Hybrid's charged jets (STAR's definition) hardly depend on the tail or on the rule.\n"
            "- For the jets, the hole subtraction differs between the models (hadron level vs parton holes × 2/3); "
            "STAR's p+p reference is PYTHIA, the model's is pp_ref, which describes STAR's p+p jets "
            "(`hybrid_had_pp.ipynb`).\n"
            "- Hybrid over pp_ref includes Hybrid's vacuum difference (1.1–1.3); over its own vacuum p+p it does not.\n"
            "- Bins with a small n<sub>eff</sub> are dominated by a few events with large weights; their errors are "
            "less reliable.")]
    n = nbf.v4.new_notebook()
    n["cells"] = c
    for i, cell in enumerate(n["cells"]):     # deterministic ids: regenerating does not change the committed file
        cell["id"] = f"raa-{i:02d}"
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--execute", action="store_true", help="also run it into ../results/hybrid_had/ (+ HTML)")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(HERE.parent))
    import _paths  # noqa: F401
    out = _paths.RESULTS / "hybrid_had"
    out.mkdir(parents=True, exist_ok=True)
    nbf.write(nb(), HERE / NAME)
    print(f"make_hybrid_had_raa_nb.py: wrote {HERE / NAME}")
    if a.execute:
        ex = out / NAME
        subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                        "--ExecutePreprocessor.timeout=1800", "--output", str(ex), str(HERE / NAME)], check=True, cwd=HERE)
        subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", str(ex)], check=True, cwd=HERE)
        print(f"make_hybrid_had_raa_nb.py: executed -> {ex} (+ .html)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
