"""
tests/test_prod_single_2d.py

run_prod_jet_single.py with the 2+1D chain (TRENTo + free streaming + MUSIC,
config/AuAu_SIMS_2d_AA22.xml): --fs-gpu / --fs-dim-phip / --fs-ntau land in the job XML's
<Preequilibrium><FreestreamMilne>, a user XML without that block is refused, and the system
description names TRENTo.  --dry-run: no build or compiled extension needed.
"""

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parents[1] / "example"
DRIVER = EXAMPLE / "prod_AuAu_0_10_jet" / "run_prod_jet_single.py"
XML_2D = EXAMPLE / "config" / "AuAu_SIMS_2d_AA22.xml"
XML_3D = EXAMPLE / "config" / "AuAu_JS_tune_AA22_3d.xml"


def _dry(tmp_path, *extra, user_xml=XML_2D):
    cmd = [sys.executable, str(DRIVER), "--events", "20", "--seed", "3", "--reuse", "20",
           "--pthat-bins", "10-20,20-30", "--user-xml", str(user_xml), "--no-bulk-hadrons",
           "--seed-registry", "none", "--outdir", str(tmp_path), "--dry-run", *extra]
    return subprocess.run(cmd, cwd=DRIVER.parent, capture_output=True, text=True, timeout=300,
                          check=False)


def _job_xml(tmp_path):
    xmls = sorted(tmp_path.glob("single_jet*.xml"))
    assert len(xmls) == 1, list(tmp_path.iterdir())
    return ET.parse(xmls[0]).getroot()


def test_config_is_the_2d_chain():
    root = ET.parse(XML_2D).getroot()
    assert root.find("IS/Trento") is not None and root.find("IS/MCGlauber") is None
    assert root.findtext("IS/grid_max_z").strip() == "0"
    fs = root.find("Preequilibrium/FreestreamMilne")
    assert fs is not None and root.findtext("Preequilibrium/evolutionInMemory").strip() == "1"
    assert root.findtext("Hydro/MUSIC/InitialProfile").strip() == "42"
    # frames 0.1 fm/c apart: (taus - tauj) / ntau, a divisor of late_delta_tau's spacing
    taus = float(root.findtext("Preequilibrium/taus"))
    tauj = float(root.findtext("Preequilibrium/tauj"))
    spacing = (taus - tauj) / int(fs.findtext("ntau"))
    assert abs(spacing - 0.1) < 1e-9
    late = float(root.findtext("Hydro/MUSIC/late_delta_tau"))
    assert abs(spacing / late - round(spacing / late)) < 1e-9
    # the same hard part as the 3D validation config
    other = ET.parse(XML_3D).getroot()
    for path in ("Hard", "Eloss"):
        assert ET.tostring(root.find(path)) == ET.tostring(other.find(path)), path


def test_fs_options_go_into_the_job_xml(tmp_path):
    res = _dry(tmp_path, "--fs-gpu", "--fs-dim-phip", "200", "--fs-ntau", "7")
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    fs = _job_xml(tmp_path).find("Preequilibrium/FreestreamMilne")
    assert fs.findtext("gpu").strip() == "1"
    assert fs.findtext("dim_phip").strip() == "200"
    assert fs.findtext("ntau").strip() == "7"
    assert "TRENTo centrality 0-10 %" in res.stdout and "2+1D" in res.stdout


def test_without_fs_options_the_config_stays(tmp_path):
    res = _dry(tmp_path)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-2000:]
    fs = _job_xml(tmp_path).find("Preequilibrium/FreestreamMilne")
    assert fs.findtext("gpu").strip() == "0" and fs.findtext("ntau").strip() == "14"


def test_fs_options_need_free_streaming(tmp_path):
    res = _dry(tmp_path, "--fs-gpu", user_xml=XML_3D)
    assert res.returncode != 0
    assert "need <Preequilibrium><FreestreamMilne>" in (res.stdout + res.stderr)
