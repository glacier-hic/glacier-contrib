"""
analysis/PbPb-LHC/_pbpb_paths.py -- puts this directory, ../AuAu-RHIC and ../OO-RHIC on sys.path: the Pb+Pb
analysis reuses the Au+Au analysis's reading, stitching and error code (auau_raa.py) and the O+O analysis's jet
and histogram code (oo_analysis_rhic.py, oo_bias.py).

    sys.path.insert(0, str(Path(__file__).resolve().parent))   # in this directory
    import _pbpb_paths as P                                     # noqa: E402

Outputs stay here: results/ (git-ignored: model results, not public), refs/ (the LHC data, from fetch_data.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent                 # analysis/PbPb-LHC
AUAU = ROOT.parent / "AuAu-RHIC"                        # analysis/AuAu-RHIC
OO = ROOT.parent / "OO-RHIC"                            # analysis/OO-RHIC
RESULTS = ROOT / "results"
REFS = ROOT / "refs"

for _d in (OO, AUAU, ROOT):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
import _auau_paths  # noqa: E402,F401  (analysis/AuAu-RHIC's and analysis/OO-RHIC's own paths)
