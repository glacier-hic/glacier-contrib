#!/usr/bin/env python3
"""
example/prod_AuAu_0_10_jet/root_export/hadrons_to_root.py -- one hadron file -> a ROOT file.

The converter and its C++ writers (root_writers.h) are jetscape.root_out in js-contrib's
PyJetscape package (GLACIER step 4(b)); this script keeps its path, its options and its names
(`python hadrons_to_root.py --help`).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                                "python"))
from jetscape import root_out as _impl  # noqa: E402

globals().update({k: v for k, v in vars(_impl).items() if not k.startswith("__")})

if __name__ == "__main__":
    raise SystemExit(_impl.main())
