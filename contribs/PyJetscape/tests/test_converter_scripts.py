"""
tests/test_converter_scripts.py

The converters' code is in the package (GLACIER step 4(b)): jetscape.hadronize, jetscape.root_out
and jetscape.h5_to_root.  The scripts at the old paths -- example/prod_AuAu_0_10_jet/hadronize.py,
run_h5toROOT.py, root_export/hadrons_to_root.py -- are thin wrappers with the same names and
options, and hadronize.py keeps its default hadronization XML (../config/hadronize.xml);
run_hadronize.py imports jetscape.hadronize instead of loading hadronize.py by its path.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
JET = ROOT / "example" / "prod_AuAu_0_10_jet"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hadronize_script_is_the_package_code():
    from jetscape import hadronize
    hz = _load(JET / "hadronize.py", "_t_hadronize")
    for name in ("TAGS", "background_samples", "_complete", "open_input", "production_key",
                 "check_settings", "JetFileInput"):
        assert getattr(hz, name) is getattr(hadronize, name), name
    a = hz.parse_args(["x_particlize.h5"])
    assert a.hadronize_xml == os.path.join(os.path.dirname(str(JET)), "config", "hadronize.xml")
    assert os.path.exists(a.hadronize_xml)
    assert a.build == hadronize.BUILD and a.main_xml == hadronize.MAIN_XML


def test_run_hadronize_imports_the_module():
    from jetscape import hadronize
    rh = _load(JET / "run_hadronize.py", "_t_run_hadronize")
    assert rh.hz is hadronize and rh.HADRONIZE == str(JET / "hadronize.py")
    plan = rh.Plan(["--oversample", "3"])
    assert plan.h.hadronize_xml == os.path.join(rh.CONFIG, "hadronize.xml")


def test_root_scripts_are_the_package_code():
    from jetscape import h5_to_root, root_out
    r2r = _load(JET / "run_h5toROOT.py", "_t_run_h5toROOT")
    h2r = _load(JET / "root_export" / "hadrons_to_root.py", "_t_hadrons_to_root")
    for name in ("main", "find_stems", "convert_stem", "write_campaign", "TAGS", "DEFAULT_TAGS"):
        assert getattr(r2r, name) is getattr(h5_to_root, name), name
    for name in ("main", "load_columns", "write_uproot", "have_pyroot"):
        assert getattr(h2r, name) is getattr(root_out, name), name


def test_scripts_answer_help():
    for script in (JET / "hadronize.py", JET / "run_h5toROOT.py",
                   JET / "root_export" / "hadrons_to_root.py", JET / "run_hadronize.py"):
        r = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True)
        assert r.returncode == 0 and "usage" in r.stdout, (script, r.stderr[-500:])
