#!/usr/bin/env python3
"""
analysis/OO-RHIC/hybrid_had/make_hybrid_had_eta_nb.py -- writes hybrid_had_eta.ipynb (committed without outputs): where
the jet hadronization puts the jet's hadrons in pseudorapidity, Au+Au (run 1' part c) and p+p (pp_ref's chain, R4), from
eta_flow.py's results.  --execute runs eta_flow.py if needed and the notebook into ../results/hybrid_had/ (+ HTML).
Model results, not vetted.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
NAME = "hybrid_had_eta.ipynb"


def md(s):
    return nbf.v4.new_markdown_cell(s)


def code(s):
    return nbf.v4.new_code_cell(s)


INTRO = """# Where the jet's hadrons go in η: the close-pair shift, Au+Au and p+p

`hybrid_had/` — does Colorless's close-pair shift push the jet's hadrons out of the mid-rapidity acceptance, and where to?

- **Events.** Au+Au: run 1' part (c), 0–10 %, XS-ISR Type 3, p<sub>T</sub>Hat 5–7 and 7–9 GeV, 16,000 events. p+p:
  pp_ref's chain, the same two windows, the R4 seeds, 10,000 events. Within a system every model hadronizes the same
  partons, event by event. Events weigh equally (shapes, not cross sections).
- **Models.** iCol-R (Au+Au; pp_ref, iColored in the job, in p+p), Colorless with the close-pair shift (CL+CPS) and
  without it (CL), Hybrid original-like (Au+Au) and Hybrid in vacuum (R4d, p+p). Jet hadrons only, no bulk.
- **Net.** The negative hadrons are subtracted: Colorless's and Hybrid's own, iColored's holes + partner copies
  (`negative_hadrons.py`, random pairing).
- **The shift** (`ColorlessHadronization.cc`) moves the larger-|p<sub>z</sub>| parton of each pair closer than 4Λ<sub>QCD</sub>
  by another 4Λ<sub>QCD</sub> along the beam: it changes η, not φ, and adds energy.
- **Around the jet.** The axis is the leading parton jet (anti-k<sub>T</sub> R = 0.4 of the final partons,
  |η<sub>jet</sub>| < 0.6): the same for every model, so the jet selection is too. Charged hadrons above 0.5 GeV,
  near side |Δφ| < π/2.

Model results, not vetted."""


def nb():
    c = [md(INTRO),
         code("import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path.cwd().parent))\nimport _paths  # noqa: F401\n"
              "import matplotlib.pyplot as plt\nimport eta_flow as E\nplt.rcParams['figure.dpi'] = 110"),
         md("## 1. dN/dη and dE/dη of the jet hadrons\nPer event, folded in |η|; net (positive − negative). The partons' "
            "net energy (final partons − holes) in the right-hand panels is the same for every model of a system."),
         code('E.eta_figure("Jet hadrons in η: Au+Au (top) and p+p (bottom), pTHat 5–9 GeV (model results, not vetted)");'),
         md("## 2. Around the leading jet in Δη\nNear side: charged hadrons above 0.5 GeV per jet, counted and "
            "p<sub>T</sub>-weighted; away side counted."),
         code('E.deta_figure("Charged hadrons around the leading parton jet: Au+Au (top) and p+p (bottom) '
              '(model results, not vetted)");'),
         md("## 3. Reading\n"
            "- In p+p the shift does almost nothing: CL+CPS and CL agree in every panel. The shift acts on close parton "
            "pairs; vacuum showers apparently rarely have them, while in Au+Au the medium's recoils and holes most "
            "likely supply them (not checked directly).\n"
            "- In Au+Au the shift removes about four fifths of CL's hadrons above 2 GeV at |η| < 1 and puts them at "
            "|η| ≈ 2–3.5; its jet hadrons carry far more energy there than the partons have.\n"
            "- Around the jet it lowers the near-side core and builds up yield at |Δη| ≈ 2.5–3.5; on the away side the "
            "recoiling jet's hadrons peak near |Δη| ≈ 2.7 instead of around 0.\n"
            "- An analysis that subtracts a large-Δη sideband would count that yield as background, i.e. as energy lost.\n"
            "- In measured dN/dη the effect is invisible: the bulk of central Au+Au has about 600–650 charged particles "
            "per unit η; the jet hadrons of one hard scattering are a few.\n"
            "- iCol-R's net is near zero at mid-rapidity for p<sub>T</sub> > 0.2 GeV and dips at |Δη| ≈ 1: its "
            "random-pairing negatives fill mid-rapidity (the known pairing problem). Hybrid's net is negative at "
            "|η| < 0.5 and peaks at |η| ≈ 1.4: its negative hadrons sit at smaller |η| than its positive ones.")]
    n = nbf.v4.new_notebook()
    n["cells"] = c
    for i, cell in enumerate(n["cells"]):     # deterministic ids: regenerating does not change the committed file
        cell["id"] = f"eta-{i:02d}"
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
    print(f"make_hybrid_had_eta_nb.py: wrote {HERE / NAME}")
    if a.execute:
        subprocess.run([sys.executable, str(HERE / "eta_flow.py"), "-j", "12"], check=True, cwd=HERE)
        ex = out / NAME
        subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                        "--ExecutePreprocessor.timeout=1800", "--output", str(ex), str(HERE / NAME)], check=True, cwd=HERE)
        subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", str(ex)], check=True, cwd=HERE)
        print(f"make_hybrid_had_eta_nb.py: executed -> {ex} (+ .html)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
