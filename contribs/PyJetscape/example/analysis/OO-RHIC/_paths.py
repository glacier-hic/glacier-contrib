"""
analysis/OO-RHIC/_paths.py -- puts analysis/OO-RHIC on sys.path, so that its modules import each other by
name wherever they are run from (python X.py in any directory, the notebook, imports from elsewhere, e.g.
analysis/AuAu-RHIC).

    import _paths  # noqa: E402,F401

The shared outputs stay here: results/ and data/ (generated, git-ignored) and refs/.  The test directories
of the tune and the studies (hard_tune, bulk_tune, closure_bias, g2_mpi_check, oo_followup, hadronization,
auau_calibration) are on branch oo_rhic_run.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
