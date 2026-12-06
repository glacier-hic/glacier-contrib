"""
tests/test_decay_level.py

--decay-level (decay-history plan, Phase A step 3; branch decay_hist_hepmc3): the base
level in production.  jetscape.hadronizer's set_base_level / decay_level_attrs / tag_attrs,
and the options of hadronize.py and run_prod_jet.py --hadrons-only.  No compiled extension
needed beyond what the example scripts import.
"""

from __future__ import annotations

import importlib.util
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from jetscape import hadronizer as hz  # noqa: E402

EXAMPLE = ROOT / "example" / "prod_AuAu_0_10_jet"
HADRONIZE_XML = ROOT / "example" / "config" / "hadronize.xml"


def _load(name):
    spec = importlib.util.spec_from_file_location(name[:-3], EXAMPLE / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Core:
    PYTHIA_VERSION = 8312


SMASH = {"hadron_list": "SMASH", "iss_decays": "smash_list", "iss_commit": "c",
         "decayed": True}
URQMD = {"hadron_list": "UrQMD", "iss_decays": "urqmd_list", "iss_commit": "c",
         "decayed": True}
UNDECAYED = dict(SMASH, decayed=False, iss_decays="none")


def _lines(root):
    t = root.find("JetHadronization").findtext("LinesToRead") or ""
    return [ln.strip() for ln in t.splitlines() if ln.strip()]


def test_set_base_level_adds_the_four_lines_once():
    root = ET.parse(HADRONIZE_XML).getroot()
    assert root.find("JetHadronization").find("LinesToRead") is None
    assert hz.set_base_level(root) == list(hz.BASE_LEVEL_LINES)
    assert _lines(root) == list(hz.BASE_LEVEL_LINES)
    assert hz.set_base_level(root) == []                    # idempotent
    assert _lines(root) == list(hz.BASE_LEVEL_LINES)
    # survives a round trip through the XML text (the hadron files record it)
    again = ET.fromstring(ET.tostring(root, encoding="unicode"))
    assert _lines(again) == list(hz.BASE_LEVEL_LINES)


def test_set_base_level_keeps_existing_lines():
    root = ET.parse(HADRONIZE_XML).getroot()
    had = root.find("JetHadronization")
    ET.SubElement(had, "LinesToRead").text = "\n  HadronLevel:BoseEinstein = off\n  111:mayDecay=off\n"
    added = hz.set_base_level(root)
    assert "111:mayDecay = off" not in added                 # already there (spacing aside)
    assert _lines(root)[0] == "HadronLevel:BoseEinstein = off"
    assert len(_lines(root)) == 5


def test_set_base_level_refusals():
    root = ET.parse(HADRONIZE_XML).getroot()
    root.find("JetHadronization/pythia_decays").text = "off"
    with pytest.raises(ValueError, match="pythia_decays"):
        hz.set_base_level(root)
    with pytest.raises(ValueError, match="JetHadronization"):
        hz.set_base_level(ET.fromstring("<jetscape/>"))


def test_decay_level_attrs():
    assert hz.decay_level_attrs("jet_frag", "legacy") == {}
    assert hz.decay_level_attrs("bulk_jet", None, SMASH) == {}
    jet = hz.decay_level_attrs("jet_frag", "base")
    assert jet == {"decay_level": "base", "may_decay_off": list(hz.BASE_LEVEL_LINES)}
    assert hz.decay_level_attrs("extra_frag", "base")["decay_level"] == "base"
    assert hz.decay_level_attrs("bulk_bg", "base", SMASH) == {"decay_level": "base"}
    for bad in (URQMD, UNDECAYED):                         # EOS 9 decays eta, Sigma0
        with pytest.raises(ValueError, match="SMASH hadron list"):
            hz.decay_level_attrs("bulk_jet", "base", bad)
    with pytest.raises(ValueError, match="unknown decay level"):
        hz.decay_level_attrs("jet_frag", "standard")


def test_tag_attrs_legacy_unchanged_base_adds_level():
    legacy_jet = hz.tag_attrs("jet_frag", _Core(), {})
    assert legacy_jet == {"generator": "ColorlessHadronization (X-SCAPE)", "decayed": True,
                          "pythia_version": 8312}
    legacy_bulk = hz.tag_attrs("bulk_jet", _Core(), SMASH)
    assert "decay_level" not in legacy_bulk
    base_jet = hz.tag_attrs("jet_frag", _Core(), {}, decay_level="base")
    assert base_jet["decay_level"] == "base" and base_jet["pythia_version"] == 8312
    assert hz.tag_attrs("bulk_bg", _Core(), SMASH, decay_level="base")["decay_level"] == "base"
    with pytest.raises(ValueError):
        hz.tag_attrs("bulk_bg", _Core(), URQMD, decay_level="base")


def test_hadronize_py_option_and_guards(capsys):
    hd = _load("hadronize.py")
    a = hd.parse_args(["x_particlize.h5"])
    assert a.decay_level == "base"                          # the default since 2026-12
    a = hd.parse_args(["x_particlize.h5", "--decay-level", "base"])
    assert a.decay_level == "base"
    hd.check_decay_level(a)                                 # all hadrons: fine
    with pytest.raises(SystemExit, match="drop --charged"):
        hd.check_decay_level(hd.parse_args(["x_particlize.h5", "--decay-level", "base",
                                            "--charged"]))
    hd.check_decay_level(hd.parse_args(["x_particlize.h5", "--decay-level", "base",
                                        "--eta-max", "2"]))
    assert "margin" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="--decay-level legacy"):      # default base
        hd.check_decay_level(hd.parse_args(["x_particlize.h5", "--charged"]))
    hd.check_decay_level(hd.parse_args(["x_particlize.h5", "--charged", "--decay-level",
                                        "legacy"]))                     # legacy: as before


def test_hadronize_py_job_xml(tmp_path):
    hd = _load("hadronize.py")
    for level, expect in (("legacy", []), ("base", list(hz.BASE_LEVEL_LINES))):
        a = hd.parse_args(["x_particlize.h5", "--decay-level", level])
        text = hd.write_job_xml(a, str(tmp_path / f"{level}.xml"), 2, 1)
        assert _lines(ET.fromstring(text)) == expect
        assert _lines(ET.parse(tmp_path / f"{level}.xml").getroot()) == expect


def _rpj_args(**kw):
    a = dict(hadrons_only=True, validate_inline=False, particlize_only=False,
             write_particlize="none", pthat_windows=None, jets_per_bin=1, reuse=3, events=10,
             hadronize_seed=None, oversample=None, oversample_bg=None, oversample_bg_max=None,
             n_frag=None, keep_primaries=None, hadron_keep_bits_p=None,
             hadron_keep_bits_x=None, eta_max=None, charged=False, no_x=False,
             correlated=False, correlated_block=None, decay_level=None)
    a.update(kw)
    return SimpleNamespace(**a)


def test_run_prod_jet_decay_level(capsys):
    rpj = _load("run_prod_jet.py")
    a = _rpj_args()
    rpj.check_hadrons_only(a)
    assert a.decay_level == "base"                          # the default since 2026-12
    a = _rpj_args(decay_level="legacy", charged=True)
    rpj.check_hadrons_only(a)                               # legacy: --charged as before
    a = _rpj_args(decay_level="base")
    rpj.check_hadrons_only(a)
    assert a.decay_level == "base"
    with pytest.raises(SystemExit, match="drop --charged"):
        rpj.check_hadrons_only(_rpj_args(decay_level="base", charged=True))
    rpj.check_hadrons_only(_rpj_args(decay_level="base", eta_max=2.0))
    assert "margin" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="--decay-level needs --hadrons-only"):
        rpj.check_hadrons_only(_rpj_args(hadrons_only=False, decay_level="base"))


def test_primary_files_carry_no_decay_level(tmp_path):
    import h5py

    h = hz.Hadronizer(_Core(), base_seed=1)
    attrs = dict(hz.tag_attrs("bulk_jet", _Core(), SMASH, decay_level="base"), source="x")
    h.open("bulk_jet", str(tmp_path / "b.h5"), n_samples=1, attrs=attrs,
           primary_tag="bulk_jet_primary", primary_path=str(tmp_path / "bp.h5"),
           keep_primaries=1)
    h.close(complete=True)
    with h5py.File(tmp_path / "b.h5") as f:
        assert f.attrs["decay_level"] == "base"
    with h5py.File(tmp_path / "bp.h5") as f:
        assert "decay_level" not in f.attrs and not f.attrs["decayed"]


def test_readers_decay_base_level_files_by_default(tmp_path):
    import numpy as np

    from jetscape.hadrons_h5 import HadronFile, HadronH5Writer, Hadrons

    for name, level in (("base.h5", "base"), ("legacy.h5", None)):
        attrs = {"source": "x", **({"decay_level": level} if level else {})}
        w = HadronH5Writer(str(tmp_path / name), tag="jet_frag", n_samples=1, attrs=attrs)
        w.append_unit([{"pid": np.array([111, 211], np.int32),
                        "pstat": np.zeros(2, np.int32),
                        "p": np.array([[1.0, 0, 0, 0.99], [1.0, 0, 0.99, 0]]),
                        "x": np.zeros((2, 4))}], unit=0, event=0, seed=1)
        w.close(complete=True)
    # default "auto": base -> standard (the pi0 decays), legacy as stored, as before
    assert 111 not in Hadrons.from_h5(str(tmp_path / "base.h5")).pid.tolist()
    with HadronFile(str(tmp_path / "base.h5")) as hf:
        assert hf.decay_to == "standard"
    assert Hadrons.from_h5(str(tmp_path / "legacy.h5")).pid.tolist() == [111, 211]
    with HadronFile(str(tmp_path / "legacy.h5")) as hf:
        assert hf.decay_to is None
    h = Hadrons.from_h5(str(tmp_path / "base.h5"), decay_to="base")
    assert h.pid.tolist() == [111, 211] and h.parent.tolist() == [-1, -1]
    with pytest.raises(ValueError, match="decay_to"):
        HadronFile(str(tmp_path / "base.h5"), decay_to="no_such_level")


# ── every production driver ─────────────────────────────────────────────────────────
OO = ROOT / "example" / "prod_OO_isr"


def _load_from(folder, name):
    spec = importlib.util.spec_from_file_location("_t_" + name[:-3], folder / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _had(xml):
    return ET.fromstring(xml)


def test_decays_on_as_xscape_reads_it():
    on = lambda x: hz._decays_on(_had(x))
    assert on("<JetHadronization><name>colorless</name><pythia_decays>on</pythia_decays>"
              "</JetHadronization>")
    assert not on("<JetHadronization><name>colorless</name><pythia_decays>off</pythia_decays>"
                  "</JetHadronization>")
    # the old <weak_decays> on/off overrides pythia_decays (Colorless, Colored, Hybrid)
    assert not on("<JetHadronization><name>colorless</name><pythia_decays>on</pythia_decays>"
                  "<weak_decays>off</weak_decays></JetHadronization>")
    # iColored decays unless <weak_decays> off (its pythia_decays is not read)
    assert on("<JetHadronization><name>iColored</name><weak_decays>deprecated</weak_decays>"
              "</JetHadronization>")
    assert not on("<JetHadronization><name>iColored</name><pythia_decays>on</pythia_decays>"
                  "<weak_decays>off</weak_decays></JetHadronization>")


def test_set_base_level_on_the_block_and_hybrid_guard():
    had = _had("<JetHadronization><name>iColored</name><LinesToRead>\n Init:showProcesses = off\n"
               "</LinesToRead></JetHadronization>")
    assert hz.apply_decay_level(had, "base") == list(hz.BASE_LEVEL_LINES)
    assert _lines(ET.fromstring(f"<jetscape>{ET.tostring(had, encoding='unicode')}</jetscape>"))[1:] \
        == list(hz.BASE_LEVEL_LINES)
    assert hz.apply_decay_level(_had("<JetHadronization/>"), "legacy") == []
    hyb = "<JetHadronization><name>hybrid</name><pythia_decays>on</pythia_decays>{}</JetHadronization>"
    hz.set_base_level(_had(hyb.format("<reco_hadrons_in_pythia>1</reco_hadrons_in_pythia>")))
    hz.set_base_level(_had(hyb.format("")))                 # main XML default 1
    with pytest.raises(ValueError, match="reco_hadrons_in_pythia"):
        hz.set_base_level(_had(hyb.format("<reco_hadrons_in_pythia>0</reco_hadrons_in_pythia>")))


def test_rehadronize_jets_levels():
    rj = _load_from(OO, "rehadronize_jets.py")
    a = lambda **kw: SimpleNamespace(**{"decays": None, "check": False, "decay_level": None,
                                        **kw})
    assert rj.resolve_decay_level(a(), None) == "base"                # new output: base
    assert rj.resolve_decay_level(a(decay_level="legacy"), None) == "legacy"
    assert rj.resolve_decay_level(a(check=True), None) == "legacy"   # replay a legacy job
    assert rj.resolve_decay_level(a(check=True), "base") == "base"
    with pytest.raises(SystemExit):
        rj.resolve_decay_level(a(check=True, decay_level="base"), None)
    assert rj.resolve_decay_level(a(decays="off"), None) is None     # primary hadrons
    with pytest.raises(SystemExit):
        rj.resolve_decay_level(a(decays="off", decay_level="base"), None)
    root = rj.user_xml("<JetHadronization><name>iColored</name></JetHadronization>", None,
                       decay_level="base")
    assert _lines(root) == list(hz.BASE_LEVEL_LINES)


@pytest.mark.parametrize("folder,name,argv", [
    (EXAMPLE, "run_prod_vacuum.py", None),
    (EXAMPLE, "run_prod_jet_single.py", None),
    (EXAMPLE, "run_prod_wake_2d.py", []),
    (OO, "run_prod_oo_isr.py", None),
    (OO, "rehadronize_colorless.py", ["x_hadrons_jet_frag.h5", "--out", "y.h5"]),
    (OO, "rehadronize_icolored.py", ["x_hadrons_jet_frag.h5", "--out", "y.h5"]),
])
def test_drivers_default_base(folder, name, argv, monkeypatch):
    mod = _load_from(folder, name)
    if argv is None:                                        # parse_args() reads sys.argv
        monkeypatch.setattr(sys, "argv", [name])
        a = mod.parse_args()
    else:
        a = mod.parse_args(argv)
    assert a.decay_level == "base"
