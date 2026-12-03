"""
analysis/AuAu-RHIC/_auau_paths.py -- puts this directory and ../OO-RHIC on sys.path: the Au+Au analysis
reuses the O+O analysis's jet, stitching and histogram code (oo_analysis_rhic.py, oo_bias.py, hstat.py).

    sys.path.insert(0, str(Path(__file__).resolve().parent))   # in this directory
    import _auau_paths as P                                     # noqa: E402

Outputs stay here: results/ (tracked: what the notebook draws), data/ (generated, git-ignored), refs/ (the reference data).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent                 # analysis/AuAu-RHIC
OO = ROOT.parent / "OO-RHIC"                            # analysis/OO-RHIC
EXAMPLE = ROOT.parents[1]                               # contribs/PyJetscape/example
RESULTS = ROOT / "results"
DATA_DIR = ROOT / "data"
REFS = ROOT / "refs"

for _d in (OO, ROOT):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import _paths  # noqa: E402,F401  (analysis/OO-RHIC's own paths)
