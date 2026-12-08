#!/usr/bin/env python3
"""
example/prod_AuAu_0_10_jet/run_h5toROOT.py -- convert a hadronized campaign to ROOT.

The converter is jetscape.h5_to_root in js-contrib's PyJetscape package (GLACIER step 4(b));
this script keeps its path, its options and its names (`python run_h5toROOT.py --help`).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "python"))
from jetscape import h5_to_root as _impl  # noqa: E402

globals().update({k: v for k, v in vars(_impl).items() if not k.startswith("__")})

if __name__ == "__main__":
    raise SystemExit(_impl.main())
