"""
tests/test_prod_package.py

What the production drivers share is the package jetscape.prod (GLACIER step 4(c)): no driver loads
another by its file path, the drivers' old names are the package's, and the job-XML editing
(jetscape.prod.xmledit) and the hard-process checks behave as they did in the drivers.  The
drivers' job XMLs were compared before and after the move with their --dry-run (every driver,
17 option sets: identical); the gate's level 2 runs them.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
EX = ROOT / "example"
DRIVER_DIRS = ("prod_AuAu_0_10", "prod_AuAu_0_10_jet", "prod_OO_isr")


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, EX / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_no_production_script_loads_another_by_its_path():
    offenders = [str(p.relative_to(EX)) for d in DRIVER_DIRS for p in sorted((EX / d).rglob("*.py"))
                 if re.search(r"spec_from_file_location|SourceFileLoader|runpy\.run_path",
                              p.read_text())]
    assert not offenders, offenders
    pkg = ROOT / "python" / "jetscape"
    assert not [p.name for p in pkg.rglob("*.py") if "spec_from_file_location" in p.read_text()
                and p.name not in ("copy_examples.py",)]


def test_importing_the_package_needs_no_tree():
    from jetscape import prod
    from jetscape.prod import bulk, hadronization, hard, options, xmledit  # noqa: F401
    assert set(prod._PATHS) == {"XSCAPE", "BUILD", "MAIN_XML"}
    assert hard.JET_USER_XML_NAME == "AuAu_MCGlauber_MUSIC_0_10_jet.xml"
    assert hadronization.HADRONIZE_XML_NAME == "hadronize.xml"
    assert (EX / "config" / hard.JET_USER_XML_NAME).exists()


def test_the_drivers_names_are_the_package_code():
    pytest.importorskip("yaml")
    try:
        rp = _load("prod_AuAu_0_10/run_prod.py", "_t_rp")
        rj = _load("prod_AuAu_0_10_jet/run_prod_jet.py", "_t_rj")
        rv = _load("prod_AuAu_0_10_jet/run_prod_vacuum.py", "_t_rv")
        rs = _load("prod_AuAu_0_10_jet/run_prod_jet_single.py", "_t_rs")
        rh = _load("prod_OO_isr/rehadronize_jets.py", "_t_rh")
    except FileNotFoundError as exc:          # jetscape.paths: no X-SCAPE tree around
        pytest.skip(str(exc))
    from jetscape.prod import bulk, hadronization, hard, options, xmledit
    for name in ("add_h5_args", "check_env", "apply_hydro_fixes", "eloss_start_rule"):
        assert getattr(rp, name) is getattr(options, name), name
    for name in ("music_box", "load_grid_yaml", "collision_system", "_TOL"):
        assert getattr(rp, name) is getattr(bulk, name), name
    assert rj._set is xmledit.set_value and rj._text is xmledit.text
    assert rj._set_text is xmledit.set_text and rj._xml_path is xmledit.xml_path
    assert rj.apply_xml_set is xmledit.apply_xml_set and rj.check_xml_set is xmledit.check_xml_set
    for name in ("parse_pthat_bins", "open_pthat_bins", "configure_pythia_gun", "TRIGGER_CUTS",
                 "pthat_windows_final", "check_trigger", "open_pgun"):
        assert getattr(rj, name) is getattr(hard, name), name
    assert rj._phi_arg is hard.phi_arg and rj._recoil_id is hard.recoil_id
    assert rv.check_args is hard.check_hard_job_args
    assert rv.hadronize_blocks is hadronization.hadronize_blocks
    assert rs.medium_desc is bulk.medium_desc and rs.BULK_2D_Y_MARGIN == bulk.BULK_2D_Y_MARGIN
    assert rs.apply_xml_set is xmledit.apply_xml_set
    assert rh.user_xml is hadronization.user_xml
    for mod in (rj, rv, rs):                   # the drivers' defaults: the examples' config/
        assert mod.CONFIG == str(EX / "config") or Path(mod.CONFIG) == EX / "config"


def _doc():
    return ET.fromstring("<jetscape><Eloss><Matter><Q0>1</Q0></Matter><tStart>0.5</tStart></Eloss>"
                         "<Hydro><MUSIC><a>1</a></MUSIC><MUSIC><a>2</a></MUSIC></Hydro></jetscape>")


def test_xmledit_values_and_paths():
    from jetscape.prod import xmledit as X
    root = _doc()
    assert X.text(root, "Eloss/tStart") == "0.5"
    eloss = root.find("Eloss")
    X.set_value(eloss, "deltaT", 0.1)                      # a missing child is created, padded
    assert eloss.find("deltaT").text == " 0.1 " and X.text(root, "Eloss/deltaT") == "0.1"
    X.set_value(eloss, "tStart", 0.6)                      # an existing one is replaced
    assert X.text(root, "Eloss/tStart") == "0.6" and len(eloss.findall("tStart")) == 1
    node, why = X.xml_path(root, "Hydro/MUSIC[2]/a", create=False)
    assert why is None and node.text == "2"
    node, why = X.xml_path(root, "Hydro/MUSIC/a", create=False)
    assert node is None and "occurs 2 times" in why


def test_apply_xml_set_checks_and_reports():
    from jetscape.prod import xmledit as X
    root = _doc()
    problems, applied = X.apply_xml_set(root, ["Eloss/tStart=0.6", "Hydro/MUSIC[1]/a=5",
                                               "Eloss/Matter=3", "Hydro/MUSIC/a=7", "nonsense"])
    assert applied == ["Eloss/tStart=0.6", "Hydro/MUSIC[1]/a=5"]
    assert X.text(root, "Eloss/tStart") == "0.6"
    assert len(problems) == 3                              # children, ambiguous, no '='
    assert any("child elements" in p for p in problems) and any("occurs 2 times" in p for p in problems)
    # the driver's own setting afterwards: check_xml_set reports the lost --xml-set value
    X.set_value(root, "Eloss/tStart", "0.4")
    assert X.check_xml_set(root, applied) and "the driver sets this element" in X.check_xml_set(root, applied)[0]


def test_pthat_windows_parse_and_text():
    from jetscape.prod import hard
    bins = hard.parse_pthat_bins("10-20,20-30")
    assert [tuple(map(float, b)) for b in bins] == [(10.0, 20.0), (20.0, 30.0)]
    assert hard.pthat_bins_text(bins) == "10 20 20 30"     # PythiaGun's <pTHatBin> list


def test_one_xml_set_for_every_driver():
    """apply_xml_set is every driver's --xml-set (the one-stage, 2+1D wake and O+O drivers'
    unchecked variants are gone): a path names one element, not one with children; the O+O
    driver's exact text and existing parent as options; check_xml_set refuses what the
    driver overwrites or removes."""
    from jetscape.prod import xmledit as X
    root = _doc()
    problems, applied = X.apply_xml_set(root, ["Hydro/MUSIC/a=9"])          # ambiguous
    assert applied == [] and "give its index" in problems[0]
    oo = ET.fromstring("<jetscape><IS><MCGlauber><projectile>O</projectile></MCGlauber></IS></jetscape>")
    problems, applied = X.apply_xml_set(oo, ["IS/MCGlauber/projectile=p", "IS/MCGlauber/target=p",
                                             "Foo/bar=1"], pad=False, create="leaf")
    assert oo.find("IS/MCGlauber/projectile").text == "p"                    # exact, no padding
    assert oo.find("IS/MCGlauber/target").text == "p"                        # a new leaf
    assert applied == ["IS/MCGlauber/projectile=p", "IS/MCGlauber/target=p"]
    assert problems == ["--xml-set Foo/bar: no <Foo> in the user XML"]
    root = _doc()
    _, applied = X.apply_xml_set(root, ["Eloss/tStart=0.6", "Eloss/Matter/Q0=2"])
    root.find("Eloss").remove(root.find("Eloss/Matter"))                      # the driver drops it
    bad = X.check_xml_set(root, applied)
    assert len(bad) == 1 and "removes this element" in bad[0]
    assert not hasattr(X, "set_xml_paths")
