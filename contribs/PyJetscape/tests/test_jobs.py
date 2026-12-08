"""
tests/test_jobs.py

The campaign runner jetscape.jobs (GLACIER step 4(d)), which replaced the bash of
example/prod_AuAu_0_10/run_jobs.sh in v1.9:
- parity: v1.8's run_jobs.sh (frozen in fixtures/) and the new one, with a stub driver, over a
  matrix of options: the same driver calls, files, messages and exit codes (only the usage
  text differs, and is left out);
- run_commands: P at a time, in order, the stagger, Ctrl-C;
- --dry-run writes nothing; the wrappers keep what launchers check in an image;
- the launchers' --dry-run (launch_2gpu.sh, slurm_prod_array.sh) prints their commands and
  creates nothing.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
EXAMPLE = ROOT / "example"
UTILS = ROOT.parents[1] / "utils"
OLD = Path(__file__).parent / "fixtures" / "run_jobs_v1_8.sh"
NEW = EXAMPLE / "prod_AuAu_0_10" / "run_jobs.sh"
needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

STUB = r'''#!/usr/bin/env python3
"""Stands in for a production driver: records its arguments, writes a .json per its options."""
import argparse, json, os, sys, time
p = argparse.ArgumentParser()
p.add_argument("--events", type=int); p.add_argument("--seed", type=int)
p.add_argument("--campaign"); p.add_argument("--index", type=int, default=1)
p.add_argument("--outdir"); p.add_argument("--out")
p.add_argument("--fail-index", type=int); p.add_argument("--partial-index", type=int)
p.add_argument("--particlize", action="store_true"); p.add_argument("--cut", type=int, default=0)
p.add_argument("--sleep", type=float, default=0)
a, extra = p.parse_known_args()
name = a.out[:-3]
with open(os.path.join(a.outdir, "calls.txt"), "a") as fh:
    fh.write(json.dumps(sys.argv[1:]) + "\n")
print("stub job", name, "seed", a.seed)
time.sleep(a.sleep)
if a.fail_index == a.index:
    sys.exit(3)
d = {"events_written": a.events - (1 if a.partial_index == a.index else 0)}
if a.particlize:
    d["particlize_events_written"] = a.events
if a.cut:
    d["events_cut_at_max_ntau"] = a.cut
json.dump(d, open(os.path.join(a.outdir, name + ".json"), "w"))
'''

# (name, environment, runs); OUT is the run's output directory
CASES = [
    ("seeds_and_resume", {}, [["3", "5", "1", "OUT"], ["3", "5", "1", "OUT"]]),
    ("campaign_parallel", {}, [["-j", "2", "3", "5", "0", "OUT", "--campaign", "c1", "--grid", "g.yaml"]]),
    ("campaign_first_and_failure", {}, [["--campaign", "c2", "4", "5", "0", "OUT", "--fail-index", "2"]]),
    ("seed_campaign", {}, [["-j2", "2", "5", "7", "OUT", "--campaign", "x"],
                           ["2", "5", "7", "OUT", "--campaign=x"]]),
    ("default_campaign_resumed", {}, [["2", "5", "0", "OUT"], ["3", "5", "0", "OUT"]]),
    ("partial_and_particlize", {}, [["3", "5", "1", "OUT", "--partial-index", "2", "--particlize"],
                                    ["3", "5", "1", "OUT"]]),
    ("max_ntau_note", {}, [["2", "5", "1", "OUT", "--cut", "2"]]),
    ("tag_prefix", {"TAG_PREFIX": "PbPb_0_30_seed"}, [["-j", "2", "2", "4", "1", "OUT", "--campaign", "z"]]),
    ("default_outdir", {}, [["2", "5", "1", "--grid", "g.yaml"]]),
    ("registry", {}, [["1", "5", "0", "OUT", "--seed-registry", "none"],
                      ["1", "5", "0", "OUT2", "--seed-registry", "/proc/nope/x.tsv"]]),
    ("refusals", {}, [["--campaign", "a", "1", "5", "0", "OUT", "--campaign", "b"],
                      ["1", "5", "0", "OUT", "--seed", "3"], ["1", "5", "0", "OUT", "--index=2"],
                      ["1", "5", "0", "OUT", "--outdir", "x"], ["-j", "0", "1", "5", "1"],
                      ["--stagger", "1.5", "1", "5", "1"], ["--campaign", "a b", "1", "5", "0", "OUT"],
                      ["--campaign", "a", "1", "5", "0", "OUT"], ["--campaign", "b", "1", "5", "0", "OUT"]]),
    ("bad_prefix", {"TAG_PREFIX": "PbPb_0_30"}, [["1", "5", "1", "OUT"]]),
]
_TS = re.compile(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d|\d{8}-\d{6}")


def _runner(script, tmp, env, args):
    stub = tmp / "stub.py"
    if not stub.exists():
        stub.write_text(STUB)
    e = dict(os.environ, PROD_SCRIPT=str(stub), PROD_OUTDIR=str(tmp / "default_out"),
             PYTHIA8DATA="unused", PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"])
    e.update(env)
    args = [str(tmp / a) if a in ("OUT", "OUT2") else a for a in args]
    return subprocess.run(["bash", str(script), *args], capture_output=True, text=True, env=e, cwd=tmp)


def _state(tmp, r, ordered):
    norm = lambda s: _TS.sub("<T>", s.replace(str(tmp), "<TMP>"))
    files = {_TS.sub("<T>", str(p.relative_to(tmp))): norm(p.read_text())
             for p in sorted(tmp.rglob("*")) if p.is_file() and p.name not in ("calls.txt", "stub.py")}
    calls = sorted(norm(ln) for p in tmp.rglob("calls.txt") for ln in p.read_text().splitlines())
    out = norm(r.stdout).splitlines()
    return {"rc": r.returncode, "stdout": out if ordered else sorted(out),
            "stderr": norm(r.stderr).splitlines(), "files": files, "calls": calls}


@needs_bash
@pytest.mark.parametrize("name,env,runs", CASES, ids=[c[0] for c in CASES])
def test_runner_is_v1_8_run_jobs(tmp_path, name, env, runs):
    ordered = not any(a and (a[0].startswith("-j")) for a in runs)
    got = {}
    for which, script in (("old", OLD), ("new", NEW)):
        tmp = tmp_path / which
        tmp.mkdir()
        got[which] = [_state(tmp, _runner(script, tmp, env, list(a)), ordered) for a in runs]
    for i, (a, b) in enumerate(zip(got["old"], got["new"])):
        assert a == b, (name, i, {k: (a[k], b[k]) for k in a if a[k] != b[k]})


@needs_bash
def test_dry_run_writes_nothing(tmp_path):
    r = _runner(NEW, tmp_path, {}, ["--dry-run", "-j", "2", "2", "5", "0", "OUT", "--campaign", "c"])
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert [ln.split(":")[0] for ln in lines] == ["job 0001 (to run)", "job 0002 (to run)"]
    assert "--events 5 --seed 0 --campaign c --index 2 --outdir" in lines[1]
    assert lines[1].endswith(f"{tmp_path}/OUT/AuAu_0_10_c_0002.log 2>&1")
    assert not (tmp_path / "OUT").exists() and not (tmp_path / "calls.txt").exists()


def test_run_commands_parallel_order_and_stagger(tmp_path):
    from jetscape import jobs
    cmds = [jobs.Command([sys.executable, "-c", f"import time; time.sleep({d})"], str(tmp_path / f"{i}.log"))
            for i, d in enumerate((2.0, 0.1, 0.1, 0.1))]
    starts, ends = [], []
    t0 = time.time()
    codes = jobs.run_commands(cmds, 2, stagger=0.3, poll=0.05,
                              on_start=lambda i, c: starts.append((i, time.time() - t0)),
                              on_done=lambda i, c, rc: ends.append(i))
    assert codes == [0, 0, 0, 0] and [i for i, _ in starts] == [0, 1, 2, 3]
    assert starts[1][1] >= 0.3 and starts[2][1] < 1.5          # stagger in the first round only,
    assert starts[3][1] < 1.9                                    # then as slots free up (job 0 still runs)
    assert ends[0] == 1 and ends[-1] == 0                        # in the order they finish
    bad = jobs.Command([sys.executable, "-c", "import sys; print('x'); sys.exit(4)"], str(tmp_path / "b.log"))
    assert jobs.run_commands([bad], 1, poll=0.05) == [4] and (tmp_path / "b.log").read_text() == "x\n"


@pytest.mark.skipif(os.name != "posix", reason="POSIX signals")
def test_run_commands_interrupt_stops_the_jobs(tmp_path):
    from jetscape import jobs
    cmds = [jobs.Command([sys.executable, "-c", "import time; time.sleep(30)"], str(tmp_path / f"{i}.log"))
            for i in range(3)]
    noted = []
    before = signal.signal(signal.SIGINT, signal.default_int_handler)   # (the gate may ignore it)
    try:
        t0 = time.time()
        signal.signal(signal.SIGALRM, lambda *a: os.kill(os.getpid(), signal.SIGINT))
        signal.setitimer(signal.ITIMER_REAL, 0.5)
        with pytest.raises(jobs.Interrupted):
            jobs.run_commands(cmds, 2, poll=0.05, interrupted_note=noted.append)
        assert noted == [2] and time.time() - t0 < 10            # two were running, both stopped
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler   # restored
        # ignored at the start (nohup, a background job): stays ignored, as with bash's trap
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        quick = jobs.Command([sys.executable, "-c", "pass"], str(tmp_path / "q.log"))
        assert jobs.run_commands([quick], 1, poll=0.05) == [0]
        assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGINT, before)


def test_runner_is_standard_library_only():
    tree = ast.parse((ROOT / "python" / "jetscape" / "jobs.py").read_text())
    top = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)} | \
          {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.level == 0}
    assert top - {"__future__", "jetscape"} <= set(sys.stdlib_module_names)
    # jetscape (paths) only when imported as the package, never when run as a file
    assert "if __package__:\n        from jetscape import paths" in (ROOT / "python" / "jetscape" / "jobs.py").read_text()


def test_wrappers_keep_what_launchers_check():
    base = NEW.read_text()
    assert "jetscape/jobs.py" in base and "--stagger)" in base and "TAG_PREFIX:-" in base
    for d in ("prod_AuAu_0_10_jet", "prod_OO_isr"):
        w = (EXAMPLE / d / "run_jobs.sh").read_text()
        assert "TAG_PREFIX:-" in w and "../prod_AuAu_0_10/run_jobs.sh" in w


@pytest.mark.skipif(sys.platform != "linux" or shutil.which("bash") is None,
                    reason="the launchers run on Linux (docker, realpath -m, numfmt)")
def test_launch_2gpu_dry_run(tmp_path):
    env = dict(os.environ, WORKDIR=str(tmp_path / "work"), IMAGE="img:tag",
               PATH="/usr/bin:/bin")                             # no docker needed
    r = subprocess.run(["bash", str(UTILS / "launch_2gpu.sh"), "--dry-run", "--min-free", "0", "5", "3", "1",
                        "/work/t", "--campaign", "c"], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    runs = [ln for ln in r.stdout.splitlines() if ln.startswith("docker run -d")]
    assert len(runs) == 2 and "./run_jobs.sh -j 10 --mps --stagger 12 3 3 1 /work/t/gpu0 --campaign c" in runs[0]
    assert "2 3 4 /work/t/gpu1" in runs[1]                       # GPU1: the second half of the seeds
    assert "python run_prod_jet.py --events 1" in r.stdout        # the LBT cache job it would run
    assert not (tmp_path / "work").exists()
    r = subprocess.run(["bash", str(UTILS / "launch_2gpu_oo.sh"), "--dry-run", "--min-free", "0", "4", "60"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "prod_OO_isr" in r.stdout and "--stagger" not in r.stdout, r.stdout


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_slurm_dry_run(tmp_path):
    env = dict(os.environ, WORK=str(tmp_path / "w"), SIF=str(tmp_path / "missing.sif"), SLURM_CPUS_PER_TASK="20",
               SEED_MODE="ranges", SLURM_ARRAY_TASK_ID="2", PATH="/usr/bin:/bin")
    r = subprocess.run(["bash", str(UTILS / "slurm_prod_array.sh"), "--dry-run"], capture_output=True,
                       text=True, env=env)
    assert r.returncode == 0, r.stderr
    cmd = [ln for ln in r.stdout.splitlines() if " exec --nv " in ln]
    assert len(cmd) == 1 and "./run_jobs.sh -j 10 --stagger 12 --campaign AuAu_0_10_jet_t002 40 45 81" in cmd[0]
    assert not (tmp_path / "w").exists()
