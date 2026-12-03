"""
tests/test_freestream_2d.py

The 2+1D chain, TRENTo + free streaming (freestream-milne) + MUSIC: the FreestreamMilneWrapper
bindings (HAS_FREESTREAM), MpiMusic.get_history_info, and one small event run in a job
directory (jetscape.workdir.JobDir), as the drivers run it:

* the free-streaming + MUSIC history ends at MUSIC's last stored frame (MUSIC steps with the
  free-streaming frame spacing / output_evolution_every_N_timesteps, and the frame at the
  hydro's start is kept once);
* the module reports what it used (directions, time steps, "CPU");
* with a GPU back-end (Metal or CUDA builds): <gpu>1 runs the streaming and the stress tensor
  there, and free streaming's output (e, u, pi at the hydro's start) agrees with the CPU's for
  the same event.

Needs the compiled extension; the runs need an X-SCAPE built with USE_FREESTREAM (the build is
$JETSCAPE_BUILD, else jetscape.paths' default) and are skipped otherwise.
"""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

PYTHON_DIR = Path(__file__).resolve().parents[1] / "python"
sys.path.insert(0, str(PYTHON_DIR))
# a pyjetscape_core that is there but does not load is an error, not a skip
core = pytest.importorskip("jetscape.pyjetscape_core", exc_type=ModuleNotFoundError)

XSCAPE = Path(__file__).resolve().parents[5]
MAIN_XML = XSCAPE / "config" / "jetscape_main.xml"

needs_fs = pytest.mark.skipif(not getattr(core, "HAS_FREESTREAM", False),
                              reason="X-SCAPE built without USE_FREESTREAM")


def test_has_freestream_flag():
    import jetscape
    assert isinstance(jetscape.HAS_FREESTREAM, bool)
    assert jetscape.HAS_FREESTREAM == bool(getattr(core, "HAS_FREESTREAM", False))
    assert hasattr(jetscape, "FreestreamMilneWrapper") == jetscape.HAS_FREESTREAM


@needs_fs
def test_module_before_init():
    m = core.create_module("FreestreamMilne")
    assert type(m).__name__ == "FreestreamMilneWrapper"
    assert m.get_directions() == 0 and m.get_time_steps() == 0
    assert m.get_streaming_backend() == "" and m.get_streaming_seconds() == 0.0
    assert m.get_gpu_requested() is False
    assert isinstance(core.FreestreamMilneWrapper.gpu_available(), bool)
    name = core.FreestreamMilneWrapper.gpu_backend()
    assert (name != "") == core.FreestreamMilneWrapper.gpu_available()


def test_music_history_info_is_empty_before_a_run():
    assert core.create_module("MUSIC").get_history_info() == {}


# A small 2+1D event: 60 x 60 cells of 0.4 fm, free streaming to 1 fm/c in 9 steps of 0.1 fm/c,
# MUSIC storing every 5th step (0.02 fm/c), 60 directions.  No hard process.  24 fm, not 16: on
# 16 fm some events reach the edge (seed 17 on Linux: TRENTo's random distributions differ between
# libstdc++ and libc++) and MUSIC's 2+1D freeze-out finder exits.
USER_XML = """<jetscape>
  <nEvents>1</nEvents>
  <vlevel>0</vlevel>
  <Random><seed>17</seed></Random>
  <JetScapeWriterAscii>off</JetScapeWriterAscii>
  <IS>
    <Trento>
      <PhysicsInputs projectile='Au' target='Au' sqrts='200' cross-section='4.2' normalization='5.73'>
      </PhysicsInputs>
      <CutInputs centrality-low='0' centrality-high='100'></CutInputs>
      <TransInputs reduced-thickness='0.063' fluctuation="1.05" nucleon-width="1.12" nucleon-min-dist="1.4">
      </TransInputs>
      <LongiInputs mean-coeff="1.0" std-coeff="3.0" skew-coeff="0.0" skew-type="1" jacobian="0.8">
      </LongiInputs>
    </Trento>
    <grid_max_x>12</grid_max_x>
    <grid_max_y>12</grid_max_y>
    <grid_max_z>0</grid_max_z>
    <grid_step_x>0.4</grid_step_x>
    <grid_step_y>0.4</grid_step_y>
    <grid_step_z>0.2</grid_step_z>
  </IS>
  <Preequilibrium>
    <tau0>0.0</tau0>
    <tauj>0.1</tauj>
    <taus>1.0</taus>
    <evolutionInMemory>1</evolutionInMemory>
    <FreestreamMilne>
      <name>FreestreamMilne</name>
      <freestream_input_file>freestream_input</freestream_input_file>
      <ntau>9</ntau>
      <dim_phip>60</dim_phip>
      <gpu>{gpu}</gpu>
    </FreestreamMilne>
  </Preequilibrium>
  <Hydro>
    <MUSIC>
      <name>MUSIC</name>
      <InitialProfile>42</InitialProfile>
      <beastMode>1</beastMode>
      <Initial_time_tau_0>1.0</Initial_time_tau_0>
      <output_evolution_to_memory>1</output_evolution_to_memory>
      <output_evolution_every_N_timesteps>5</output_evolution_every_N_timesteps>
      <surface_in_memory>1</surface_in_memory>
      <T_dependent_Shear_to_S_ratio>0</T_dependent_Shear_to_S_ratio>
      <shear_viscosity_eta_over_s>0.1</shear_viscosity_eta_over_s>
      <temperature_dependent_bulk_viscosity>0</temperature_dependent_bulk_viscosity>
      <freezeout_temperature>0.15</freezeout_temperature>
    </MUSIC>
  </Hydro>
</jetscape>
"""

RUN = """
import json, os, sys
import numpy as np
sys.path.insert(0, {python_dir!r})
from jetscape import pyjetscape_core as core
from jetscape.workdir import JobDir

# the arrays go next to run.py: the job directory is removed when the block ends
with JobDir({out!r}, {user!r}, build={build!r}, main_xml={main!r}) as job:
    js = core.JetScapePerEvent()
    js.SetXMLMainFileName(job.main_xml)
    js.SetXMLUserFileName(job.user_xml)
    js.Init()
    tasks = {{t.GetId(): t for t in js.GetTaskList()}}
    js.ExecInit()
    js.ExecPerEvent()
    fs = tasks["Freestream-Milne"]
    music = next(t for k, t in tasks.items() if k.startswith("MUSIC"))
    np.save(os.path.join({run_dir!r}, "e.npy"), np.asarray(fs.get_e_numpy()))
    np.save(os.path.join({run_dir!r}, "ux.npy"), np.asarray(fs.get_ux_numpy()))
    np.save(os.path.join({run_dir!r}, "pi11.npy"), np.asarray(fs.get_pi11_numpy()))
    out = {{"backend": fs.get_streaming_backend(), "directions": fs.get_directions(),
            "time_steps": fs.get_time_steps(), "gpu_requested": fs.get_gpu_requested(),
            "seconds": fs.get_streaming_seconds(), "history": music.get_history_info()}}
    js.Finish()
print("RESULT" + json.dumps(out))
"""


def _build():
    from jetscape import paths
    build = Path(os.environ.get("JETSCAPE_BUILD") or paths.build_dir())
    if not (build / "freestream_input").exists():
        pytest.skip(f"{build} has no freestream_input (not built with USE_FREESTREAM)")
    return build


def _run(tmp_path, gpu):
    build = _build()
    run_dir = tmp_path / f"gpu{gpu}"
    run_dir.mkdir()
    (run_dir / "user.xml").write_text(USER_XML.format(gpu=gpu))
    script = run_dir / "run.py"
    script.write_text(textwrap.dedent(RUN).format(
        python_dir=str(PYTHON_DIR), out=str(run_dir / "out"), user=str(run_dir / "user.xml"),
        run_dir=str(run_dir),
        build=str(build), main=str(MAIN_XML)))
    res = subprocess.run([sys.executable, str(script)], cwd=run_dir, capture_output=True,
                         text=True, timeout=900, check=False)
    assert res.returncode == 0, res.stdout[-3000:] + res.stderr[-3000:]
    line = next(x for x in res.stdout.splitlines() if x.startswith("RESULT"))
    import numpy as np
    fields = {k: np.load(run_dir / f"{k}.npy") for k in ("e", "ux", "pi11")}
    return json.loads(line[len("RESULT"):]), fields


@needs_fs
@pytest.mark.skipif(not MAIN_XML.exists(), reason="no X-SCAPE config next to js-contrib")
def test_cpu_run_reports_and_history_lines_up(tmp_path):
    out, fields = _run(tmp_path, gpu=0)
    assert out["backend"] == "CPU" and out["gpu_requested"] is False
    assert out["time_steps"] == 9
    assert out["directions"] >= 60               # raised to the arc-length minimum if larger
    h = out["history"]
    assert h["consistent"] == 1.0
    assert h["tau_last"] == pytest.approx(h["music_last"], abs=1e-4)
    assert h["dtau"] == pytest.approx(0.1, rel=1e-5)           # (taus - tauj) / ntau
    assert h["music_dtau"] == pytest.approx(h["dtau"], rel=1e-5)
    assert h["pre_eq_frames"] == 9                # 10 frames from tauj to taus, the last left out
    assert h["music_tau0"] == pytest.approx(1.0)
    assert fields["e"].size == 60 * 60 and fields["e"].max() > 0   # TRENTo: 2 * 12 / 0.4 cells


@needs_fs
@pytest.mark.skipif(not MAIN_XML.exists(), reason="no X-SCAPE config next to js-contrib")
@pytest.mark.skipif(not (getattr(core, "HAS_FREESTREAM", False)
                         and core.FreestreamMilneWrapper.gpu_available()),
                    reason="no GPU free streaming in this build")
def test_gpu_free_streaming_agrees_with_the_cpu(tmp_path):
    import numpy as np
    cpu, f_cpu = _run(tmp_path, gpu=0)
    gpu, f_gpu = _run(tmp_path, gpu=1)
    assert cpu["backend"] == "CPU"
    assert gpu["backend"] == core.FreestreamMilneWrapper.gpu_backend() and gpu["gpu_requested"]
    assert gpu["history"]["consistent"] == 1.0
    # the same event (seed): the GPU sums the same directions in float, the CPU interpolates
    # with GSL in double -- the fields at the hydro's start agree to float precision
    for k in ("e", "ux", "pi11"):
        scale = np.abs(f_cpu[k]).max()
        assert np.abs(f_gpu[k] - f_cpu[k]).max() <= 1e-4 * scale, k
