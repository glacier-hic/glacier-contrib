#!/usr/bin/env python3
"""
analysis/OO-RHIC/hybrid_had/make_hybrid_had_raa_nb.py -- writes hybrid_had_raa.ipynb (committed without outputs): the
hard-hadron R_AA of run 1' parts (b) + (c) for iCol-R, CL+CPS and HybridHadronization original-like as is, against
PHENIX and STAR Au+Au data (raa_compare.py).  --execute runs it into ../results/hybrid_had/ (with outputs, + HTML).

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


INTRO = """# Hard-hadron R<sub>AA</sub>: iCol-R, CL+CPS and Hybrid as is, against Au+Au data (run 1' parts b + c)

`hybrid_had/` — the first comparison with data, on the hard charged-hadron and pion spectra (5–15 GeV), where the jet
hadronization dominates and the bulk hardly matters.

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
  0–5 % and 10–20 % (nucl-ex/0305015). The model is in each measurement's bins and acceptance. Global
  normalization uncertainties are shown as grey boxes at R<sub>AA</sub> = 1.
- **Stitching.** σ-weighted over the windows; a window enters a bin only where the p+p reference has at least 10
  events with entries (auau_raa.py `--min-entries 10`).

Model results, not vetted."""


def nb():
    c = [md(INTRO),
         code("import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent))\nimport _paths  # noqa: F401\n"
              "import pandas as pd\nimport matplotlib.pyplot as plt\nimport raa_compare as RC\n"
              "plt.rcParams['figure.dpi'] = 110\npd.set_option('display.width', 250)\npd.set_option('display.max_colwidth', 80)\n"
              "res = RC.load()\nprint('models with results:', list(res))\nRC.summary(res)"),
         md("## 1. Against data, with pp_ref as the p+p reference\nThe common denominator, which describes STAR's p+p "
            "π<sup>0</sup> and jets (`hybrid_had_pp.ipynb`)."),
         code('RC.figure(res, ["icol", "clcps", "hyb", "hyb_pos"], '
              '"Hard-hadron R_AA, run 1\' (b)+(c), all models over pp_ref (model results, not vetted)");'),
         md("Per bin: model R<sub>AA</sub> ± stat / data ± (stat ⊕ syst), then model / data and the effective number of "
            "Au+Au events in the bin."),
         code('print("STAR (h+ + h-)/2, 0-5 %"); display(RC.table(res, ["icol", "clcps", "hyb", "hyb_pos"], "had_star"))\n'
              'print("PHENIX pi0, 0-10 %"); display(RC.table(res, ["icol", "clcps", "hyb", "hyb_pos"], "pion"))\n'
              'print("STAR pi+-, 0-12 %"); display(RC.table(res, ["icol", "clcps", "hyb", "hyb_pos"], "pion_star"))'),
         md("## 2. Hybrid against its own vacuum p+p\nHybrid's Au+Au over Hybrid's vacuum p+p (R4d), next to Hybrid over "
            "pp_ref. R4d is 1.1–1.3 of pp_ref, so this R<sub>AA</sub> is lower by that factor: the size of Hybrid's "
            "vacuum difference."),
         code('RC.figure(res, ["hyb", "hyb_pos", "hyb_vac", "hyb_vac_pos"], '
              '"Hybrid as is: R_AA over pp_ref and over Hybrid\'s vacuum p+p (R4d) (model results, not vetted)");\n'
              'print("STAR (h+ + h-)/2, 0-5 %"); display(RC.table(res, ["hyb", "hyb_pos", "hyb_vac", "hyb_vac_pos"], "had_star"))'),
         md("## 3. Reading\n- The data's centralities differ slightly: PHENIX 0–10 % matches the events, STAR h<sup>±</sup> is "
            "0–5 % (more suppressed), STAR π<sup>±</sup> 0–12 %.\n"
            "- Below about 5–6 GeV the bulk adds to the measured spectra; these model R<sub>AA</sub> are jet hadrons only.\n"
            "- Hybrid's net R<sub>AA</sub> includes the hard negative tail of its negative pass; its positive-only "
            "R<sub>AA</sub> is close to what a fixed negative pass would give above 5 GeV.\n"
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
