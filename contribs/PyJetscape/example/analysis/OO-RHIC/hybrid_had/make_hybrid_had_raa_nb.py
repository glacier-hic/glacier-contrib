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
- **Hybrid with both fixes** (X-SCAPE hybrid_hadronization's defaults): the same settings and partons, (1) the local
  negative pass (`<negative_pass_local>1`: the holes and thermal holes strung among themselves local in rapidity,
  without recombination and without fake partons at rest, every thermal hole hadronized; no hard tail by
  construction) and (2) the thermal-parton sampler corrected on MUSIC's 3+1D surface: the flow velocity converted
  from Milne to the lab frame with the cell's η<sub>s</sub>, a cell's parton number from its rest-frame volume u·dσ,
  and the surface element times τ (`<thermal_lab_flow>1`, `<thermal_surface_tau>1`; before, forward cells emitted
  mid-rapidity thermal partons, mid-rapidity got far too few and the forward surface too many);
  n<sub>frag</sub> 5 (part c) and 2 (part b). Its own negative hadrons are subtracted.
- **Hybrid with both fixes and heavy junctions as strings** (the branch's defaults since X-SCAPE 1c61608e): as both
  fixes, plus `<junction_baryon_mmax>2.0`: a junction that stringprep() cuts out of a junction network becomes one
  baryon only up to an invariant mass of 2 GeV, a heavier one goes to Pythia as a Y-shaped string. Same partons and
  n<sub>frag</sub>; its own negative hadrons are subtracted.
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
         code('RC.figure(res, ["icol", "clcps", "hyb", "hyb_pos", "hyb_fix2", "hyb_fix3"], '
              '"Hard-hadron R_AA, run 1\' (b)+(c), all models over pp_ref (model results, not vetted)");'),
         md("Per bin: model R<sub>AA</sub> ± stat / data ± (stat ⊕ syst), then model / data and the effective number of "
            "Au+Au events in the bin."),
         code('print("STAR (h+ + h-)/2, 0-5 %"); display(RC.table(res, ["icol", "clcps", "hyb", "hyb_pos", "hyb_fix2", "hyb_fix3"], "had_star"))\n'
              'print("PHENIX pi0, 0-10 %"); display(RC.table(res, ["icol", "clcps", "hyb", "hyb_pos", "hyb_fix2", "hyb_fix3"], "pion"))\n'
              'print("STAR pi+-, 0-12 %"); display(RC.table(res, ["icol", "clcps", "hyb", "hyb_pos", "hyb_fix2", "hyb_fix3"], "pion_star"))'),
         md("## 2. Charged jets against STAR, with pp_ref as the p+p reference\nSTAR's 0–10 % R<sub>AA</sub><sup>Pythia</sup>: "
            "filled stars are the bins STAR calls unbiased, open stars the ones still biased by the leading-track cut "
            "(the model has the same cut, so both compare). Bars: STAR's shape syst., boxes: correlated syst. Hybrid's "
            "positive-only jets subtract the parton holes × 2/3 instead of its negative hadrons."),
         code('RC.jet_figure(res, ["icol", "clcps", "hyb", "hyb_pos", "hyb_fix2", "hyb_fix3"], '
              '"Charged-jet R_AA (STAR\'s definition), run 1\' (b)+(c), all models over pp_ref (model results, not vetted)");'),
         md("Per bin: model R<sub>AA</sub> ± stat / STAR (+ and − shape ⊕ correlated syst.), then model / data and "
            "n<sub>eff</sub>; \"b\" marks the biased bins."),
         code('for R in (0.2, 0.3, 0.4):\n'
              '    print(f"STAR charged jets R = {R}, 0-10 %")\n'
              '    display(RC.jet_table(res, ["icol", "clcps", "hyb", "hyb_pos", "hyb_fix2", "hyb_fix3"], R))'),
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
            "In the figures, filled markers and solid lines are with the rule (stat. errors), open markers and dotted "
            "lines with all windows (`auau_raa.py` stores no error for those).\n\n"
            "Hybrid with both fixes has no hard negative tail but a hard positive one: shower-thermal (812) hadrons far "
            "above their event's p<sub>T</sub>Hat, mostly in the 5–7 GeV window (`hybrid_had_models_c.ipynb`, "
            "`hybrid_hard_tail.py`): decay products of junction baryons up to 20–26 GeV that Hybrid's stringprep() forms "
            "without a kinematic check. With the rule its R<sub>AA</sub> stays near the positive-only original-like; with "
            "all windows it rises at 10–16 GeV (STAR h<sup>±</sup> 12–15 GeV: 1.79 against 0.33; PHENIX π<sup>0</sup> "
            "14–16 GeV: 6.1 against 0.47; charged jets R = 0.2, 14–16 GeV: 0.73 against 0.24).\n\n"
            "With heavy junctions as strings (`hyb_fix3`) that rise is gone: with all windows STAR h<sup>±</sup> "
            "12–15 GeV 0.35 (0.32 with the rule), PHENIX π<sup>0</sup> 14–16 GeV 0.41 (0.39), charged jets R = 0.2, "
            "14–16 GeV 0.26 (0.26). Single PHENIX π<sup>0</sup> bins (9.5–10 and 18–20 GeV) still differ with all "
            "windows, as they do for iCol-R."),
         code('RC.rule_figure(res, "Hard hadrons with the stitching rule and with all windows; Hybrid net and with its '
              'tail removed (model results, not vetted)");'),
         md("The charged jets (STAR's definition): Hybrid net, with the tail removed, and with the parton holes × 2/3 "
            "instead of its negative hadrons. The hard negatives are rare in a cone, and the leading-track cut keeps "
            "the low windows' jets out. Lower row: tail removed over net."),
         code('RC.tail_jet_figure(res, "Hybrid\'s charged jets: its hard negative tail and the stitching rule '
              '(model results, not vetted)");'),
         md("## 5. Reading\n- The data's centralities differ slightly: PHENIX 0–10 % and STAR's jets match the events, STAR "
            "h<sup>±</sup> is 0–5 % (more suppressed), STAR π<sup>±</sup> 0–12 %.\n"
            "- Below about 5–6 GeV the bulk adds to the measured spectra; these model R<sub>AA</sub> are jet hadrons only.\n"
            "- Hybrid's net hadron R<sub>AA</sub> includes the hard negative tail of its negative pass and depends on "
            "the stitching rule (section 4); with all windows it is negative at 5–10 GeV. With the tail removed it "
            "equals the positive-only R<sub>AA</sub>.\n"
            "- Hybrid with both fixes, with the rule: hard hadrons close to the positive-only original-like (STAR "
            "h<sup>±</sup> 0.9–1.7 × data at 5–9 GeV, PHENIX π<sup>0</sup> 1.3–2.5 × at 5–12 GeV, STAR π<sup>±</sup> 0.95–1.3 ×); "
            "charged jets 0.55–1.05 × STAR for R = 0.2–0.4, below the original-like (0.75–1.3 ×). With all windows its "
            "hadrons and jets rise at 10–16 GeV: the junction baryons' hard positive tail (section 4).\n"
            "- Hybrid with heavy junctions as strings, with the rule: the same as both fixes within errors (STAR "
            "h<sup>±</sup> 0.85–1.8 × data at 5–9 GeV, PHENIX π<sup>0</sup> 1.2–3.2 × at 5–12 GeV, STAR π<sup>±</sup> 0.9–1.3 ×; "
            "charged jets 0.53–1.04 × STAR). With all windows it now stays at these values above 10 GeV (section 4).\n"
            "- Hybrid original-like's charged jets (STAR's definition) hardly depend on its negative tail or on the rule.\n"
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
