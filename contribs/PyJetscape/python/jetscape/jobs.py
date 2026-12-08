"""
jetscape.jobs -- the campaign runner: N production jobs on one GPU, one seed (and one set of
files) per job, P at a time.

    xscape-run-jobs [-j P] [--mps] [--stagger S] [--campaign NAME] [--dry-run]
                    NJOBS EVENTS_PER_JOB FIRST_SEED [OUTDIR] [driver args...]

This is what the productions' run_jobs.sh did in bash up to js-contrib v1.8; the three
run_jobs.sh (prod_AuAu_0_10, prod_AuAu_0_10_jet, prod_OO_isr) are thin wrappers over it with
the same options, messages and files:

  -j P            P jobs at a time (default 1), each in its own working directory (the driver's)
  --mps           the jobs as clients of a CUDA MPS daemon started for this campaign, stopped at
                  the end, also on Ctrl-C; its socket directory $MPS_DIR, default
                  ${XDG_RUNTIME_DIR:-/tmp}/xscape-mps.<pid> (UNIX sockets: ~100 characters at most)
  --stagger S     the first P jobs start S seconds apart, so their memory peaks do not coincide
  --campaign NAME files <base>_<NAME>_NNNN (FIRST_SEED 0) or <base>_<NAME>_seed<seed>; taken out
                  of the driver arguments wherever it stands
  --dry-run       print each job's command and stop: no files written, nothing started

FIRST_SEED 0 (a campaign): every job draws its own seed (the driver's --seed 0, recorded in the
seed registry), and the files are numbered 1..NJOBS under the campaign name (--campaign, else
the start time), which OUTDIR/run_jobs.campaign keeps, so the same command resumes it.
FIRST_SEED > 0: seeds FIRST_SEED.. as given, files named by seed.  Jobs whose .json says they
are complete are skipped; a failed job is logged and the others go on.  OUTDIR/run_jobs.finished
is written at the end (not on Ctrl-C).

The driver and the file names come from the environment, as the wrappers set them:
PROD_SCRIPT (the per-job driver; default prod_AuAu_0_10/run_prod.py), TAG_PREFIX (files
<prefix><seed>.*, ending in _seed; default by the driver's name) and PROD_OUTDIR (the default
OUTDIR: the driver's folder's out/).

run_commands() and MpsDaemon are the part that runs any list of commands P at a time; other
launchers use them too (js-analysis's oo_bias.py).

Standard library only: the wrappers run this file directly (python .../jetscape/jobs.py), so
that the runner does not load pyjetscape_core.
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# the drivers' default file prefixes (TAG_PREFIX) when it is not set
DEFAULT_PREFIX = {"run_prod.py": "AuAu_0_10_seed", "run_prod_jet.py": "AuAu_0_10_jet_seed",
                  "run_prod_oo_isr.py": "OO_isr_seed"}
_SAFE = re.compile(r"[A-Za-z0-9._-]+")


def _python_dir() -> Path:
    """The folder that holds the jetscape package (js-contrib's contribs/PyJetscape/python)."""
    return Path(__file__).resolve().parents[1]


def examples_dir() -> Path:
    """js-contrib's contribs/PyJetscape/example: jetscape.paths' when imported as part of the
    package (the console script), else the one next to this file (run as a file from a tree)."""
    if __package__:
        from jetscape import paths
        return Path(paths.examples_dir())
    return _python_dir().parent / "example"


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def say(*a, err=False):
    print(*a, file=sys.stderr if err else sys.stdout, flush=True)


class Usage(SystemExit):
    """An error of the command line: message (if any) to stderr, exit 2."""


def _fail(msg: str, code: int = 2):
    say(msg, err=True)
    raise SystemExit(code)


# ────────────────────────────────────────────────────────────────────── running commands
@dataclass
class Command:
    """One job: argv, run with stdout and stderr into `log` (a path), in `cwd` with `env`
    (None: this process's)."""
    argv: list
    log: str
    cwd: str | None = None
    env: dict | None = None
    data: dict = field(default_factory=dict)      # the caller's (name, seed, ...)


_SIGNALS = {signal.SIGINT, signal.SIGTERM}


def _ignore_interrupts():
    # what bash does for a background job of a script: Ctrl-C reaches the runner only, which
    # stops the jobs itself (SIGTERM); the mask the start was made under is lifted
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGQUIT, signal.SIG_IGN)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, _SIGNALS)


class Interrupted(Exception):
    pass


def run_commands(commands, parallel: int = 1, *, stagger: float = 0, on_start=None,
                 on_done=None, poll: float = 0.5, interrupted_note=None):
    """Run `commands` (Command; any iterable, taken one at a time as a slot frees up) in
    order, at most `parallel` at a time.  on_start(i, cmd) is called just before command i
    starts; on_done(i, cmd, returncode) when it has finished (in the order they finish).
    `stagger`: the first `parallel` commands start that many seconds apart.  SIGINT/SIGTERM:
    the running commands get SIGTERM, then Interrupted is raised (interrupted_note(n_running)
    is called first).  Returns the return codes, in order."""
    codes, cmds = [], []
    running = []                                    # (index, Popen, log file), in start order
    nstarted = 0
    def handler(signum, frame):
        raise Interrupted

    # a signal ignored at the start (a campaign started in the background, or with nohup)
    # stays ignored, as bash's traps leave it
    old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)
           if signal.getsignal(s) is not signal.SIG_IGN}
    for s in old:
        signal.signal(s, handler)

    def reap_one(block: bool):
        while True:
            for j, (i, p, fh) in enumerate(running):
                rc = p.poll()
                if rc is not None:
                    fh.close()
                    del running[j]
                    codes[i] = rc
                    if on_done:
                        on_done(i, cmds[i], rc)
                    return True
            if not block:
                return False
            time.sleep(poll)

    try:
        it = iter(commands)
        while True:
            c = next(it, None)                       # as bash: the next job (its checks), then a slot
            if c is None:
                break
            while len(running) >= parallel:
                reap_one(block=True)
            i = len(cmds)
            cmds.append(c)
            codes.append(None)
            if stagger and 0 < nstarted < parallel:
                time.sleep(stagger)
            nstarted += 1
            if on_start:
                on_start(i, c)
            fh = open(c.log, "w")                    # noqa: SIM115 (open while the job runs)
            signal.pthread_sigmask(signal.SIG_BLOCK, _SIGNALS)    # started and recorded at once
            try:
                p = subprocess.Popen(c.argv, stdout=fh, stderr=subprocess.STDOUT, cwd=c.cwd,
                                     env=c.env, preexec_fn=_ignore_interrupts)  # noqa: PLW1509 (no threads)
                running.append((i, p, fh))
            finally:
                signal.pthread_sigmask(signal.SIG_UNBLOCK, _SIGNALS)
        while running:
            reap_one(block=True)
    except Interrupted:
        for s, h in old.items():                     # a second Ctrl-C: as without the runner
            signal.signal(s, h)
        if interrupted_note:
            interrupted_note(len(running))
        for _, p, _ in running:
            if p.poll() is None:
                p.terminate()
        for _, p, fh in running:
            p.wait()
            fh.close()
        raise
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    return codes


class MpsDaemon:
    """A CUDA MPS control daemon for one campaign: start() exports CUDA_MPS_PIPE_DIRECTORY and
    CUDA_MPS_LOG_DIRECTORY into `env` (default os.environ), so the jobs started afterwards are
    its clients; stop() quits it and removes the directories it made."""

    def __init__(self, mps_dir: str | None = None, env: dict | None = None, verbose: bool = True):
        self.env = os.environ if env is None else env
        self.dir = mps_dir or os.environ.get("MPS_DIR") or \
            os.path.join(os.environ.get("XDG_RUNTIME_DIR") or "/tmp", f"xscape-mps.{os.getpid()}")
        self.verbose, self.created, self.running = verbose, False, False

    def check(self):
        """None if a daemon can be started here, else the reason."""
        if shutil.which("nvidia-cuda-mps-control") is None:
            return "--mps: nvidia-cuda-mps-control not found"
        sock = f"{self.dir}/pipe/control"
        if len(sock) > 100:
            return (f"--mps: '{sock}' is {len(sock)} characters; MPS's UNIX sockets need ~100 or "
                    "fewer (it then fails silently). Set MPS_DIR to a shorter directory.")
        return None

    def start(self) -> str | None:
        """Start it; None on success, else the error message."""
        why = self.check()
        if why:
            return why
        self.created = not os.path.exists(self.dir)
        os.makedirs(f"{self.dir}/pipe", exist_ok=True)
        os.makedirs(f"{self.dir}/log", exist_ok=True)
        self.env["CUDA_MPS_PIPE_DIRECTORY"] = f"{self.dir}/pipe"
        self.env["CUDA_MPS_LOG_DIRECTORY"] = f"{self.dir}/log"
        env = self.env if self.env is not os.environ else None
        if subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env, check=False).returncode != 0:
            msg = f"--mps: could not start the MPS daemon in {self.dir} (another one running?):"
            try:
                tail = Path(self.dir, "log", "control.log").read_text().splitlines()[-5:]
                msg += "".join("\n" + ln for ln in tail)
            except OSError:
                pass
            return msg
        self.running = True
        if self.verbose:
            say(f"[{stamp()}] MPS: daemon started, pipe directory {self.env['CUDA_MPS_PIPE_DIRECTORY']}")
        return None

    def stop(self):
        if not self.running:
            return
        env = self.env if self.env is not os.environ else None
        subprocess.run(["nvidia-cuda-mps-control"], input=b"quit\n", env=env, check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.running = False
        if self.verbose:
            try:
                n = Path(self.dir, "log", "control.log").read_text().count("NEW CLIENT")
            except OSError:
                n = 0
            say(f"[{stamp()}] MPS: daemon stopped ({n} client connection(s))")
        if self.created:                           # only what this campaign made
            shutil.rmtree(f"{self.dir}/pipe", ignore_errors=True)
            shutil.rmtree(f"{self.dir}/log", ignore_errors=True)
            try:
                os.rmdir(self.dir)
            except OSError:
                pass


# ─────────────────────────────────────────────────────────────────────── the campaign
USAGE = """\
  run_jobs.sh [-j P] [--mps] [--stagger S] [--campaign NAME] [--dry-run] NJOBS EVENTS_PER_JOB FIRST_SEED [OUTDIR] [driver args...]
  run_jobs.sh 20 25 0                         # unique seeds -> ./out/<base>_<start time>_00NN.h5
  run_jobs.sh 20 25 0 --campaign mb_a         # the same, named ./out/<base>_mb_a_00NN.h5
  run_jobs.sh 20 25 1                         # seeds 1..20 -> ./out/<prefix>00NN.h5
  run_jobs.sh -j 4 --mps 20 25 0              # four at a time, sharing the GPU via CUDA MPS
  run_jobs.sh 20 25 0 out_eta2p5 --grid ../config/grid_x10_eta2p5.yaml
  (xscape-run-jobs, python -m jetscape.jobs: the same; the driver is $PROD_SCRIPT)"""


def usage():
    say(USAGE)
    raise SystemExit(2)


def _logical_abspath(p: str) -> str:
    """As bash's `cd p && pwd`: relative to $PWD (symbolic links kept), normalised."""
    if os.path.isabs(p):
        return os.path.normpath(p)
    base = os.environ.get("PWD")
    try:
        if not base or not os.path.samefile(base, "."):
            base = os.getcwd()
    except OSError:
        base = os.getcwd()
    return os.path.normpath(os.path.join(base, p))


def _complete(js: Path, events: int) -> bool:
    try:
        d = json.loads(js.read_text())
        s = d.get("events_skipped", 0)
        p = d.get("particlize_events_written")
        return d["events_written"] + s == events and (p is None or p + s == events)
    except Exception:                               # noqa: BLE001 (as the bash check: not complete)
        return False


@dataclass
class Campaign:
    """The jobs of one run_jobs command: names, seeds, commands."""
    script: str
    prefix: str
    njobs: int
    events: int
    seed0: int
    outdir: str
    campaign: str
    args: list
    python: str = "python"

    @property
    def base(self) -> str:
        return self.prefix[:-len("_seed")]

    def tag(self, k: int) -> str:
        """File stem of job k (0-based): by job number when the seed is drawn, else by seed."""
        if self.seed0 == 0:
            return f"{self.base}_{self.campaign}_{k + 1:04d}"
        if self.campaign:
            return f"{self.base}_{self.campaign}_seed{self.seed0 + k:04d}"
        return f"{self.prefix}{self.seed0 + k:04d}"

    def label(self, k: int) -> str:
        return f"job {k + 1:04d}" if self.seed0 == 0 else f"seed {self.seed0 + k}"

    def argv(self, k: int) -> list:
        seed = 0 if self.seed0 == 0 else self.seed0 + k
        naming = ["--campaign", self.campaign, "--index", str(k + 1)] if self.campaign else []
        return [self.python, self.script, "--events", str(self.events), "--seed", str(seed), *naming,
                "--outdir", self.outdir, "--out", f"{self.tag(k)}.h5", *self.args]

    def command(self, k: int) -> Command:
        return Command(self.argv(k), os.path.join(self.outdir, f"{self.tag(k)}.log"), data={"k": k})

    def complete(self, k: int) -> bool:
        return _complete(Path(self.outdir, f"{self.tag(k)}.json"), self.events)


def _registry_problem(outdir: str, args: list):
    registry = os.path.join(os.path.dirname(outdir), "seeds_used.tsv")
    for i, a in enumerate(args):
        if a == "--seed-registry" and i + 1 < len(args):
            registry = args[i + 1]
        elif a.startswith("--seed-registry="):
            registry = a.split("=", 1)[1]
    if registry.lower() == "none":
        return None
    d = os.path.dirname(registry) or "."
    while not os.path.exists(d):                     # the driver creates missing directories
        d = os.path.dirname(d)
    if (os.path.exists(registry) and not os.access(registry, os.W_OK)) or \
            (not os.path.exists(registry) and not os.access(d or ".", os.W_OK)):
        return (f"The seed registry {registry} can't be written (read-only, or no permission; in a "
                f"container, is it inside a bound directory?). Put OUTDIR one level deeper, e.g. "
                f"{outdir}/out, choose the file with --seed-registry PATH, or turn it off with "
                "--seed-registry none (explicit seeds only: seed 0 then has no protection against "
                "repeats).")
    return None


def _read(p: str) -> str:
    return Path(p).read_text().rstrip("\n")          # as $(cat p)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    par, mps, stagger, campaign, dry = "1", False, "0", "", False
    while argv:
        a = argv[0]
        if a == "-j":
            if len(argv) < 2:
                usage()
            par = argv[1]; argv = argv[2:]
        elif a.startswith("-j"):
            par = a[2:]; argv = argv[1:]
        elif a == "--mps":
            mps = True; argv = argv[1:]
        elif a == "--dry-run":
            dry = True; argv = argv[1:]
        elif a == "--stagger":
            if len(argv) < 2:
                usage()
            stagger = argv[1]; argv = argv[2:]
        elif a == "--campaign":
            if len(argv) < 2 or not argv[1]:
                usage()
            campaign = argv[1]; argv = argv[2:]
        elif a.startswith("--campaign="):
            campaign = a.split("=", 1)[1]
            if not campaign:
                usage()
            argv = argv[1:]
        elif a in ("-h", "--help"):
            say(USAGE)
            return 0
        else:
            break
    if not par.isdigit() or int(par) == 0:
        _fail(f"-j needs a positive integer, got '{par}'")
    if not stagger.isdigit():
        _fail(f"--stagger needs whole seconds, got '{stagger}'")
    par, stagger = int(par), int(stagger)
    if len(argv) < 3:
        usage()
    for name, v in zip(("NJOBS", "EVENTS_PER_JOB", "FIRST_SEED"), argv[:3]):
        if not v.isdigit():
            say(f"{name}={v}: needs a non-negative integer", err=True)
            usage()
    njobs, events, seed0 = (int(v) for v in argv[:3])

    ex = examples_dir()
    script = os.environ.get("PROD_SCRIPT") or str(ex / "prod_AuAu_0_10" / "run_prod.py")
    prefix = os.environ.get("TAG_PREFIX") or DEFAULT_PREFIX.get(Path(script).name, "AuAu_0_10_seed")
    if prefix.startswith((".", "-")) or not _SAFE.fullmatch(prefix):
        _fail(f"TAG_PREFIX '{prefix}': use letters, digits, '.', '_', '-'")
    if not (prefix.endswith("_seed") and len(prefix) > len("_seed")):
        _fail(f"TAG_PREFIX '{prefix}': must end in _seed (files <prefix><NNNN>, and "
              "<prefix without _seed>_<campaign>_... for a campaign), e.g. PbPb_0_30_seed")

    # the arguments after the numbers go to every job, except --campaign (this runner's,
    # wherever it stands) and the options it sets per job itself
    def set_campaign(c):
        nonlocal campaign
        if not c or (campaign and campaign != c):
            _fail(f"--campaign: given as '{campaign}' and '{c}'")
        campaign = c

    if campaign:
        set_campaign(campaign)
    rest, passed = argv[3:], []
    while rest:
        a = rest[0]
        if a == "--campaign":
            if len(rest) < 2:
                usage()
            set_campaign(rest[1]); rest = rest[2:]
        elif a.startswith("--campaign="):
            set_campaign(a.split("=", 1)[1]); rest = rest[1:]
        elif a == "--outdir" or a.startswith("--outdir="):
            _fail("--outdir: give OUTDIR as the argument after FIRST_SEED instead, e.g. "
                  f"run_jobs.sh {njobs} {events} {seed0} /work/out")
        elif a.split("=", 1)[0] in ("--seed", "--index", "--events", "--out"):
            _fail(f"{a.split('=', 1)[0]}: set by run_jobs.sh for every job (NJOBS EVENTS_PER_JOB "
                  "FIRST_SEED [OUTDIR]); don't pass it")
        else:
            passed.append(a); rest = rest[1:]
    outdir = os.environ.get("PROD_OUTDIR") or str(Path(script).resolve().parent / "out")
    if passed and not passed[0].startswith("-"):       # an optional OUTDIR before the options
        outdir = passed.pop(0)
    outdir = _logical_abspath(outdir)
    if not dry:
        try:
            os.makedirs(outdir, exist_ok=True)
        except OSError:
            _fail("OUTDIR: cannot create it", 1)
        why = _registry_problem(outdir, passed)
        if why:
            _fail(why, 1)

    # the file prefix: one per OUTDIR, so a re-run resumes the same files
    pfile = os.path.join(outdir, "run_jobs.prefix")
    if os.path.isfile(pfile) and _read(pfile) != prefix:
        _fail(f"{outdir} holds jobs with TAG_PREFIX '{_read(pfile)}' (run_jobs.prefix), not "
              f"'{prefix}': one prefix per OUTDIR, so a re-run resumes it. Use another OUTDIR, or "
              f"TAG_PREFIX={_read(pfile)}.")
    if not dry:
        Path(pfile).write_text(prefix + "\n")

    # campaign: FIRST_SEED 0 (unique seeds) or --campaign names the files <base>_<name>_NNNN
    if seed0 == 0 or campaign:
        cfile = os.path.join(outdir, "run_jobs.campaign")
        stored = _read(cfile) if os.path.isfile(cfile) else ""
        if not campaign:
            campaign = stored or time.strftime("%Y%m%d-%H%M%S")
        elif stored and stored != campaign:
            _fail(f"{outdir} holds campaign '{stored}' (run_jobs.campaign), not '{campaign}': one "
                  "campaign per OUTDIR, so a re-run resumes it. Use another OUTDIR.")
        if campaign.startswith((".", "-")) or not _SAFE.fullmatch(campaign):
            _fail(f"--campaign '{campaign}': use letters, digits, '.', '_', '-'")
        if not dry:
            Path(cfile).write_text(campaign + "\n")
    camp = Campaign(script, prefix, njobs, events, seed0, outdir, campaign, passed,
                    python=shutil.which("python") or sys.executable)

    if dry:
        for k in range(njobs):
            state = "complete, skipped" if camp.complete(k) else "to run"
            say(f"{camp.label(k)} ({state}): " + " ".join(_quote(x) for x in camp.argv(k))
                + f" > {camp.command(k).log} 2>&1")
        return 0

    # written when the campaign ends (not on Ctrl-C), so run_hadronize.py --follow knows no
    # more files are coming; a new campaign in this OUTDIR removes it
    finished = os.path.join(outdir, "run_jobs.finished")
    if os.path.exists(finished):
        os.remove(finished)

    # Pythia needs PYTHIA8DATA only where its compiled-in xmldoc path is invalid (a relocated
    # conda Pythia, e.g. js_fno); there importing pyjetscape_core aborts. Homebrew's is fine.
    if not os.environ.get("PYTHIA8DATA") and subprocess.run(
            [camp.python, "-c", f"import sys; sys.path.insert(0, {str(_python_dir())!r}); import jetscape"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False).returncode != 0:
        _fail("PYTHIA8DATA is not set and importing pyjetscape_core fails without it: point it to "
              "Pythia's xmldoc ('conda activate js_fno' sets it).", 1)

    daemon = MpsDaemon() if mps else None
    if daemon:
        why = daemon.start()
        if why:
            _fail(why, 1)
    failed = []
    try:
        def todo():                                  # checked when the runner gets to job k
            for k in range(njobs):
                if camp.complete(k):
                    say(f"[{stamp()}] {camp.label(k)}: already complete, skipping")
                else:
                    yield camp.command(k)

        def started(i, c):
            k = c.data["k"]
            say(f"[{stamp()}] {camp.label(k)}: job {k + 1}/{njobs}, {events} events -> "
                f"{outdir}/{camp.tag(k)}.h5")

        def done(i, c, rc):
            k = c.data["k"]
            if rc == 0:
                say(f"[{stamp()}] {camp.label(k)}: ok")
            else:
                say(f"[{stamp()}] {camp.label(k)}: FAILED (see {outdir}/{camp.tag(k)}.log)")
                failed.append(camp.label(k))

        try:
            run_commands(todo(), par, stagger=stagger, on_start=started, on_done=done,
                         interrupted_note=lambda n: say(f"interrupted: stopping {n} running job(s)",
                                                        err=True))
        except (Interrupted, KeyboardInterrupt):     # (a second Ctrl-C while stopping)
            return 130
    finally:
        if daemon:
            daemon.stop()

    seeds = ("seeds from OS entropy (each job's .json)" if seed0 == 0
             else f"seeds {seed0}..{seed0 + njobs - 1}")
    text = (f"finished {stamp()}: " + (f"campaign {campaign}, jobs 1..{njobs}, " if campaign else "")
            + f"{seeds}, {events} events each\n")
    if failed:
        text += f"failed: {' '.join(failed)}\n"
    Path(finished).write_text(text)

    # events longer than tau.max_ntau keep only their first max_ntau frames: that is the point
    # of setting it (e.g. early times only), so a count, not an error
    ncut = 0
    for p in glob.glob(os.path.join(outdir, glob.escape(re.sub(r"[0-9]*$", "", camp.tag(0))) + "*.json")):
        try:
            d = json.loads(Path(p).read_text())
            ncut += d.get("events_cut_at_max_ntau", 0) + d.get("legs_cut_at_max_ntau", 0)
        except (OSError, ValueError, TypeError):
            pass
    if ncut > 0:
        say(f"note: {ncut} event(s) ran past tau.max_ntau and kept only its first frames "
            "(set max_ntau: 0 to keep whole events).")
    if failed:
        say(f"failed: {' '.join(failed)}")
        return 1
    say(f"all {njobs} jobs done: {outdir}")
    return 0


def _quote(s: str) -> str:
    return s if re.fullmatch(r"[\w@%+=:,./-]+", s) else "'" + s.replace("'", "'\"'\"'") + "'"


if __name__ == "__main__":
    sys.exit(main())
