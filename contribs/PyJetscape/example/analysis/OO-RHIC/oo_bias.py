#!/usr/bin/env python3
"""
analysis/OO-RHIC/oo_bias.py -- the sample driver of the O+O physics run at RHIC (selection bias vs
quenching): O+O 200 GeV minimum bias, jets in vacuum and in the medium, and the p+p reference, one
sub-sample per pTHat window.  NOT VETTED, EXPERIMENTAL: the way to run it; the tune, the study folders
and the analyses of the earlier phases are on branch oo_rhic_run (analysis/OO-RHIC there).

    python oo_bias.py run phys1 -j 8 --mps --out /data/OO-RHIC_phys        # phys_mb: minimum bias
    python oo_bias.py run phys3 -j 8 --mps --out /data/OO-RHIC_phys        # oo_vac, oo_med, pp_ref
    python oo_bias.py run phys3 --list --out /data/OO-RHIC_phys            # the pending jobs and commands
    ./oo_bias_docker.sh --dev /data/OO-RHIC_phys phys3                       # one container per GPU
    python oo_bias.py run phys3 --eloss matter+lbt --out /data/OO-RHIC_phys_lbt   # EXPERIMENTAL energy loss

Samples (O+O 200 GeV, config/OO_MCGlauber_MUSIC_isr_rhictune.xml, b in [0, 10] fm as 3dMCGlauber samples
it; p+p config/pp200_isr_rhictune.xml, b < 3 fm; prod_OO_isr/run_prod_oo_isr.py with MUSIC and iSS in the
job: --bulk-hadrons 1 (one sample per event), all hadrons with |eta| < 5.2 stored, the final partons and
iColored's Pythia input stored for the holes):
  phys_mb       minimum bias: --no-subtraction --hard-pair-string-veto 0, only the bulk hadrons counted
                (with neither the hard-momentum subtraction nor the veto the ISR chain makes the strings of
                minimum-bias events); the classes and <N_coll> per class
  oo_vac_w*     O+O, the jet in vacuum (--vacuum-jet: Matter in vacuum, no LBT; the medium is made)
  oo_med_w*     O+O, the jet in the medium, with the driver's energy loss (default since 2026-12-02: Matter
                alone with iColored; --eloss matter+lbt: Matter + LBT with LBT's colour tags and iColored's
                colour closure, experimental)
  pp_ref_w*     p+p, the jet in vacuum: the R_AA reference
  pp_med_w*     p+p, the jet in p+p's own medium (where the event has a string and MUSIC ran)
one per pTHat window (PHYS_WINDOWS, continuous 5-80 GeV, plus the narrow 35-40 and 47-55 GeV windows),
stitched by the windows' cross sections in oo_analysis_rhic.py.  The samples of 24-25 November 2026 were
made with Matter + LBT (the driver's default then): to reproduce them, run with --eloss matter+lbt.

The output root (--out, default $OO_RHIC_OO_PROD/bias or ~/prod/OO-RHIC_OO/bias) holds one directory per
sample; the same command resumes (finished jobs are skipped).  One energy-loss setting per output root:
the job .json records it (eloss_mode).  Model results, not vetted.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _paths  # noqa: E402,F401  (analysis/OO-RHIC on sys.path)
import hstat as H  # noqa: E402,F401  (oo_bias_jets.py and oo_analysis_rhic.py use it through this module)

EXAMPLE = HERE.parents[1]                       # contribs/PyJetscape/example
DRIVER = EXAMPLE / "prod_OO_isr" / "run_prod_oo_isr.py"
OUT = Path(os.environ.get("OO_RHIC_OO_PROD", Path.home() / "prod" / "OO-RHIC_OO")) / "bias"
OO_XML = EXAMPLE / "config" / "OO_MCGlauber_MUSIC_isr_rhictune.xml"
PP_XML = EXAMPLE / "config" / "pp200_isr_rhictune.xml"
B_MAX = 10.0
#: name: (events, events per job, windows, extra driver options, count the hard event's hadrons)
SAMPLES = {}
SEED_BASE = {}
#: sample -> user XML when not OO_XML
XML_OF = {}
#: minimum-bias stand-in (no subtraction, veto off, bulk hadrons only)
MB_OPTS = ["--no-subtraction", "--hard-pair-string-veto", "0"]
STORE = ["--store-partons", "--store-hadronization-input"]      # the holes rule (prod_OO_isr/README.md)
PP_REF = ["--b-max", "3"]
EPD, MBD = (2.1, 5.1), (3.51, 4.61)
STAR_CLASSES = [(0, 10), (10, 20), (20, 40), (40, 60), (60, 80), (80, 100)]
SPH_CLASSES = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100)]
#: pTHat windows of the physics run and their events (O+O); p+p 5000 per window
PHYS_WINDOWS = {(5, 7): 15000, (7, 9): 20000, (9, 11): 20000, (11, 14): 20000, (14, 18): 15000,
                (18, 23): 12500, (23, 30): 10000, (30, 40): 10000, (40, 55): 10000, (55, 80): 10000}
#: the trigger windows of STAR's I_CP, extended by ICP_EXTRA events per window and arm (phys3_icp)
CENTRAL_WINDOWS = {(7, 9): 15000, (9, 11): 15000, (11, 14): 15000, (14, 18): 15000}
ICP_EXTRA = 15000
#: events added per window to pp_ref (phys3_ppref, optional)
PP_EXTRA = 10000
#: narrow windows at the upper ends of the wide high windows (overlapping them; oo_analysis_rhic.py
#: combines the pieces): the high-pT jets
HIJET_WINDOWS = {(35, 40): 10000, (47, 55): 10000}
PHYS_PER_JOB = 500


def _w(lo, hi):
    return f"w{lo:02d}_{hi:02d}"


_W = [_w(lo, hi) for lo, hi in PHYS_WINDOWS]
SAMPLES["phys_mb"] = (50000, PHYS_PER_JOB, [(9, 11)], MB_OPTS, False)    # bulk only
SEED_BASE["phys_mb"] = 860000
#: O+O vacuum and medium on the same seeds per window (870000 + 1000 k; not event-paired: LBT in the task
#: list shifts the random stream), p+p 880000 + 1000 k, the narrow windows 900000 / 910000 + 1000 i
for _k, ((_lo, _hi), _n) in enumerate(PHYS_WINDOWS.items()):
    for _name in (f"oo_vac_{_w(_lo, _hi)}", f"oo_med_{_w(_lo, _hi)}"):
        SAMPLES[_name] = (_n, PHYS_PER_JOB, [(_lo, _hi)], STORE, True)
        SEED_BASE[_name] = 870000 + 1000 * _k
    for _name in (f"pp_ref_{_w(_lo, _hi)}", f"pp_med_{_w(_lo, _hi)}"):
        SAMPLES[_name] = (5000, PHYS_PER_JOB, [(_lo, _hi)], PP_REF + STORE, True)
        SEED_BASE[_name] = 880000 + 1000 * _k
        XML_OF[_name] = PP_XML
for _i, ((_lo, _hi), _n) in enumerate(HIJET_WINDOWS.items()):
    for _name in (f"oo_vac_{_w(_lo, _hi)}", f"oo_med_{_w(_lo, _hi)}"):
        SAMPLES[_name] = (_n, PHYS_PER_JOB, [(_lo, _hi)], STORE, True)
        SEED_BASE[_name] = 900000 + 1000 * _i
    SAMPLES[f"pp_ref_{_w(_lo, _hi)}"] = (_n, PHYS_PER_JOB, [(_lo, _hi)], PP_REF + STORE, True)
    SEED_BASE[f"pp_ref_{_w(_lo, _hi)}"] = 910000 + 1000 * _i
    XML_OF[f"pp_ref_{_w(_lo, _hi)}"] = PP_XML
#: name groups on the command line (NAME:EVENTS takes the first jobs of NAME's seed list)
GROUPS = {
    "phys1": ["phys_mb"],
    # vacuum and medium interleaved job by job, then the p+p reference
    "phys3": [f"{s}_{w}" for w in _W for s in ("oo_vac", "oo_med")] + [f"pp_ref_{w}" for w in _W],
    # STAR's I_CP: the trigger windows 7-18 GeV extended by ICP_EXTRA (the jobs phase 3 ran are skipped)
    "phys3_icp": [f"{s}_{_w(lo, hi)}:{PHYS_WINDOWS[(lo, hi)] + ICP_EXTRA}" for lo, hi in CENTRAL_WINDOWS
                  for s in ("oo_vac", "oo_med")],
    # the p+p reference with the jet in p+p's medium
    "phys3_ppmed": [f"pp_med_{w}" for w in _W],
    # optional: pp_ref extended by PP_EXTRA per window
    "phys3_ppref": [f"pp_ref_{w}:{5000 + PP_EXTRA}" for w in _W],
    # the narrow high windows, O+O vacuum and medium and p+p
    "phys3_hijet": [f"{s}_{_w(lo, hi)}" for lo, hi in HIJET_WINDOWS for s in ("oo_vac", "oo_med", "pp_ref")],
}
#: samples whose jet sees the medium; all others run with --vacuum-jet
QUENCHED = {n for n in SAMPLES if n.startswith(("oo_med_", "pp_med_"))}
#: the energy loss for QUENCHED samples (--eloss; None: the driver's default for iColored, Matter alone)
ELOSS = None


def jobs(name, events=None):
    """The jobs of a sample: (name, seed, events, command).  The sample's extra options come
    last, so they win over the defaults here (--b-max for p+p).  events: another total for
    the sample (the first jobs of the same seed list, so a larger total extends a smaller)."""
    total, per_job, windows, extra, _ = SAMPLES[name]
    total = events or total
    per_job -= per_job % len(windows)
    eloss = ["--eloss", ELOSS] if ELOSS and name in QUENCHED else []
    out = []
    for j in range(total // per_job):
        seed = SEED_BASE[name] + j
        cmd = [sys.executable, str(DRIVER), "--user-xml", str(XML_OF.get(name, OO_XML)), "--events", str(per_job),
               "--seed", str(seed), "--pthat-bins", ",".join(f"{lo}-{hi}" for lo, hi in windows),
               "--b-min", "0", "--b-max", f"{B_MAX}", *([] if name in QUENCHED else ["--vacuum-jet"]), *eloss,
               "--bulk-hadrons", "1", "--no-particlize", "--no-hydro-file", "--eta-max", "5.2",
               "--outdir", str(OUT / name), "--max-skipped", "30", *extra]
        out.append((name, seed, per_job, cmd))
    return out


def done(name, seed, events):
    for js in (OUT / name).glob(f"*_seed{seed:04d}.json"):
        try:
            d = json.loads(js.read_text())
            return d.get("events_written", 0) + d.get("events_skipped", 0) == events
        except (OSError, ValueError):
            return False
    return False


def _split(n, events=None):
    """NAME or NAME:EVENTS (the first jobs of NAME's seed list); --events applies otherwise."""
    if ":" in n:
        name, ev = n.split(":")
        return name, int(ev)
    return n, events


def job_list(names, events=None, shard=(0, 1), limit=None, sequential=False):
    """The pending jobs, the samples interleaved (job 0 of every sample, then job 1, ...), so
    that a run stopped early has about the same number of events in each sample; with
    sequential, sample after sample in the given order (the first samples finish first).  Shard (i, n)
    takes job k of every sample with k % n == i: disjoint shards (one container per GPU, or
    per machine) that never run the same job twice, each with every sample."""
    if any(XML_OF.get(_split(n, events)[0]) == PP_XML for n in names):
        import rhictune_xml
        if rhictune_xml.check(quiet=True):
            sys.exit("oo_bias.py: config/pp200_isr_rhictune.xml is not the O+O XML with p+p nuclei")
    per = [jobs(*_split(n, events)) for n in names]
    i, n = shard
    if sequential:
        mine = [p[k] for p in per for k in range(i, len(p), n)]
    else:
        mine = [p[k] for k in range(i, max(map(len, per), default=0), n) for p in per if k < len(p)]
    todo = [t for t in mine if not done(*t[:3])]
    return todo[:limit] if limit else todo


def run(names, nproc, mps, omp, events=None, shard=(0, 1), limit=None, sequential=False, stagger=0):
    todo = job_list(names, events, shard, limit, sequential)
    print(f"oo_bias.py: {len(todo)} jobs" + (f" (shard {shard[0]}/{shard[1]})" if shard[1] > 1 else "")
          + f", {nproc} at a time, OMP_NUM_THREADS {omp}"
          + f", MUSIC_CUDA_SYNC {os.environ.get('MUSIC_CUDA_SYNC', 'unset')} -> {OUT}", flush=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(omp))
    mps_dir = None
    if mps:
        mps_dir = os.path.join(os.environ.get("XDG_RUNTIME_DIR", "/tmp"), f"xscape-mps.{os.getpid()}")
        os.makedirs(os.path.join(mps_dir, "pipe"), exist_ok=True)
        os.makedirs(os.path.join(mps_dir, "log"), exist_ok=True)
        env.update(CUDA_MPS_PIPE_DIRECTORY=os.path.join(mps_dir, "pipe"),
                   CUDA_MPS_LOG_DIRECTORY=os.path.join(mps_dir, "log"))
        if subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env).returncode != 0:
            sys.exit("oo_bias.py: could not start the CUDA MPS daemon")
    t0 = time.time()

    def one(it):
        idx, (name, seed, events, cmd) = it
        if idx < nproc and stagger:
            time.sleep(idx * stagger)           # the first round starts staggered
        (OUT / name).mkdir(parents=True, exist_ok=True)
        with open(OUT / name / f"run_seed{seed}.log", "w") as log:
            r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                               cwd=str(DRIVER.parent))
        return name, seed, r.returncode

    nfail = 0
    try:
        with ThreadPoolExecutor(max_workers=nproc) as ex:
            for k, (name, seed, rc) in enumerate(ex.map(one, enumerate(todo)), 1):
                nfail += rc != 0
                print(f"[{k}/{len(todo)}] {name} seed {seed}: {'ok' if rc == 0 else f'FAILED ({rc})'}"
                      f", {time.time() - t0:.0f} s", flush=True)
    finally:
        if mps_dir:
            subprocess.run(["nvidia-cuda-mps-control"], input=b"quit\n", env=env)
    return 1 if nfail else 0


# ── analysis ────────────────────────────────────────────────────────────────────────────────
_CHARGED = None


def charged_ids():
    """|PDG id| of the charged final-state particles (jetscape.hadrons_h5.CHARGED)."""
    global _CHARGED
    if _CHARGED is None:
        sys.path.insert(0, str(EXAMPLE.parent / "python"))
        from jetscape.hadrons_h5 import CHARGED
        _CHARGED = np.asarray(sorted({abs(int(x)) for x in CHARGED}))
    return _CHARGED


#: the decay level of the hadrons read here (after v1.7), as jetscape.hadrons_h5's readers: "auto"
#: (base-level files decayed to "standard", cτ > 10 mm stable; older files as stored), None (as
#: stored), a level, pids or a dict per file type.  The scripts set it from --decay-to
#: (add_decay_to_option); oo_bias, oo_bias_jets, oo_analysis_rhic and auau_raa share it.
DECAY_TO = "auto"
_MODULE = object()


def _hadrons_h5():
    """jetscape.hadrons_h5, the checkout's (as charged_ids) or the installed one."""
    py = str(EXAMPLE.parent / "python")
    if py not in sys.path:
        sys.path.insert(0, py)
    import jetscape.hadrons_h5 as H
    return H


def add_decay_to_option(parser):
    """--decay-to on a script's parser; the value goes to DECAY_TO with set_decay_to(args)."""
    parser.add_argument("--decay-to", default="auto", dest="decay_to",
                        type=lambda t: _hadrons_h5().parse_decay_to(t),
                        help="the hadrons' decay level (after v1.7): auto (default: base-level files "
                             "decayed to standard, older files as stored), stored, standard, "
                             "pi0_stable, alice_primary, pids (111,221) or per file type "
                             "(jet_frag=standard,bulk_bg=base)")
    return parser


def set_decay_to(args):
    global DECAY_TO
    DECAY_TO = getattr(args, "decay_to", "auto")


def _init_worker(decay_to):
    global DECAY_TO
    DECAY_TO = decay_to
    _hadrons_h5().quiet_auto_info()


def pool_kwargs(paths=()):
    """ProcessPoolExecutor keyword arguments: the workers get DECAY_TO (also where processes are
    spawned, macOS) and print no "auto" info line; it is printed here once, from the first file."""
    if len(paths):
        import h5py
        import hdf5plugin  # noqa: F401
        with h5py.File(paths[0]) as f:
            decay_level(f)
    return {"initializer": _init_worker, "initargs": (DECAY_TO,)}


def decay_level(f, decay_to=_MODULE):
    """The level read_hadrons applies to the open hadron file f (None: as stored)."""
    if decay_to is _MODULE:
        decay_to = DECAY_TO
    if decay_to is None or (decay_to == "auto" and str(f.attrs.get("decay_level", "")) != "base"):
        return None                       # without importing jetscape (old files, as stored)
    return _hadrons_h5().check_decay_to(f.filename, dict(f.attrs), decay_to)


def read_hadrons(f, n, decay_to=_MODULE):
    """The hadrons of the first n units of an open hadron file, at the readers' decay level
    (DECAY_TO, default "auto"): dict of p (float64, E px py pz), pid, pstat, sample_offsets
    (n_samples + 1, from 0), unit_offsets (n + 1, from 0), counts (hadrons per unit) and level
    (None: as stored).  Decayed with jetscape.hadrons_h5.decay_samples: the seeds and positions of
    every reader and of the HepMC3 converter, so the same hadrons."""
    g = f["hadrons"]
    so = g["sample_offsets"][:]
    uo = np.asarray(g["unit_offsets"][: n + 1], dtype=np.int64)
    ns = int(uo[-1])
    stop = int(so[ns])
    so = np.asarray(so[: ns + 1], dtype=np.int64)
    pid = g["pid"][:stop]
    pst = g["pstat"][:stop] if "pstat" in g else np.zeros(stop, np.int32)
    p = g["p"][:stop]
    level = decay_level(f, decay_to)
    if level is not None:
        H = _hadrons_h5()
        x = g["x"][:stop] if "x" in g else H._no_positions(stop)   # the readers' decays need them
        units = {k: f["units"][k][:n] for k in f["units"]} if "units" in f else {}
        r = H.decay_samples({"pid": pid, "pstat": pst, "p": p, "x": x}, so, uo, units,
                            str(f.attrs.get("tag", "")), level)
        pid, pst, p, so = r["pid"], r["pstat"], r["p"], r["sample_offsets"]
    return {"p": np.asarray(p, dtype=np.float64), "pid": pid, "pstat": pst, "sample_offsets": so,
            "unit_offsets": uo, "counts": np.diff(so[uo]), "level": level}


def _units(f, n, charged=True, with_pid=False, decay_to=_MODULE):
    """Momenta (E, px, py, pz) and particles per unit of the first n units, at the decay level of
    read_hadrons.  charged=True keeps the charged particles only (files written with --charged hold
    nothing else; files with all hadrons are filtered by species), so the estimator counts mean the
    same for both kinds of file."""
    r = read_hadrons(f, n, decay_to)
    p, pid, counts = r["p"], r["pid"], r["counts"]
    if charged and not bool(f.attrs.get("charged_only", False)):
        keep = np.isin(np.abs(pid), charged_ids())
        ev = np.repeat(np.arange(n), counts)
        p, pid, counts = p[keep], pid[keep], np.bincount(ev[keep], minlength=n)
    return (p, counts, pid) if with_pid else (p, counts)


def counts_of(p, counts):
    """Per event: charged particles in the estimator windows (the files hold charged hadrons)."""
    E, px, py, pz = p.T
    pt = np.hypot(px, py)
    pabs = np.sqrt(px * px + py * py + pz * pz)
    eta = 0.5 * np.log(np.clip(pabs + pz, 1e-12, None) / np.clip(pabs - pz, 1e-12, None))
    ev = np.repeat(np.arange(len(counts)), counts)
    n = len(counts)
    sel = {"epd": (np.abs(eta) > EPD[0]) & (np.abs(eta) < EPD[1]),
           "mbd_neg": (-eta > MBD[0]) & (-eta < MBD[1]),
           "mbd_pos": (eta > MBD[0]) & (eta < MBD[1]),
           "mid05": (np.abs(eta) < 0.5) & (pt > 0.2),
           "mid10": (np.abs(eta) < 1.0) & (pt > 0.2)}
    return {k: np.bincount(ev[m], minlength=n) for k, m in sel.items()}


def load(name):
    """Per event: N_coll, N_part, b, the pTHat window, has_medium, and the estimator counts
    (bulk, plus the hard event's hadrons where the sample counts them)."""
    import hdf5plugin  # noqa: F401
    import h5py
    with_jet = SAMPLES[name][4]
    rec = {}
    for jf in sorted(glob.glob(str(OUT / name / "*_hadrons_jet_frag.h5"))):
        bf = jf.replace("_hadrons_jet_frag.h5", "_hadrons_bulk_bg.h5")
        if not os.path.exists(jf.replace("_hadrons_jet_frag.h5", ".json")):
            continue  # job still running (the summary is written at the end)
        with h5py.File(jf) as h:
            n = int(h.attrs["nunits_written"])
            u = {k: h[f"units/{k}"][:n] for k in ("glauber_ncoll", "glauber_npart", "glauber_b",
                                                   "pthat_bin", "has_medium", "glauber_nstrings")}
            pj, cj = _units(h, n)
        tot = {k: np.zeros(n, dtype=np.int64) for k in ("epd", "mbd_neg", "mbd_pos", "mid05", "mid10")}
        if os.path.exists(bf):
            with h5py.File(bf) as h:
                if int(h.attrs["nunits_written"]) < n:
                    raise ValueError(f"{bf}: fewer units than {jf}")
                pb, cb = _units(h, n)
            for k, v in counts_of(pb, cb).items():
                tot[k] += v
        if with_jet:
            for k, v in counts_of(pj, cj).items():
                tot[k] += v
        for k, v in {**u, **{f"n_{k}": v for k, v in tot.items()}}.items():
            rec.setdefault(k, []).append(v)
    rec = {k: np.concatenate(v) for k, v in rec.items()}
    if rec:
        rec["n_mbd"] = rec["n_mbd_neg"] + rec["n_mbd_pos"]
    return rec


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("run",))
    p.add_argument("names", nargs="*", default=[])
    p.add_argument("-j", type=int, default=8)
    p.add_argument("--mps", action="store_true", help="share the GPU through a CUDA MPS daemon")
    p.add_argument("--omp", type=int, default=2, help="OMP_NUM_THREADS per job (default 2)")
    p.add_argument("--out", default=None, help="output root (default $OO_RHIC_OO_PROD/bias, ~/prod/OO-RHIC_OO/bias)")
    p.add_argument("--eloss", choices=("matter", "matter+lbt"), default=None,
                   help="the energy loss of the samples with the jet in the medium (oo_med, pp_med); default: "
                        "the driver's for iColored, Matter alone. matter+lbt is EXPERIMENTAL (LBT's colour tags "
                        "and iColored's colour closure) and is how the samples of 24-25 November 2026 were made; "
                        "use a separate output root")
    p.add_argument("--shard", default="0/1", metavar="I/N",
                   help="run every N-th job of the list, starting at I (0-based): one container "
                        "per GPU, e.g. --shard 0/2 on GPU 0 and --shard 1/2 on GPU 1")
    p.add_argument("--limit", type=int, default=None, metavar="K",
                   help="run at most K of the pending jobs (a timing test)")
    p.add_argument("--events", type=int, default=None, metavar="N",
                   help="events per sample instead of the sample's total (the first jobs of its "
                        "seed list; a larger N later adds the rest)")
    p.add_argument("--list", action="store_true", help="print the pending jobs and exit")
    p.add_argument("--sequential", action="store_true",
                   help="run the samples one after the other in the given order (default: interleaved)")
    p.add_argument("--stagger", type=float, default=0, metavar="S",
                   help="start the first round of jobs S seconds apart")
    a = p.parse_args(argv)
    global OUT, ELOSS
    if a.out:
        OUT = Path(a.out)
    ELOSS = a.eloss
    if not a.names:
        sys.exit(f"oo_bias.py: name the samples or groups to run ({', '.join(GROUPS)})")
    names = [x for n in a.names for x in GROUPS.get(n, [n])]
    bad = [n for n in names if _split(n)[0] not in SAMPLES]
    if bad:
        sys.exit(f"oo_bias.py: unknown samples {bad}; known: phys_mb, oo_vac_w*, oo_med_w*, pp_ref_w*, "
                 f"pp_med_w* and the groups {list(GROUPS)}")
    try:
        i, n = (int(x) for x in a.shard.split("/"))
        assert n >= 1 and 0 <= i < n
    except (ValueError, AssertionError):
        sys.exit(f"oo_bias.py: --shard wants I/N with 0 <= I < N, got {a.shard}")
    if a.list:
        for name, seed, ev, cmd in job_list(names, a.events, (i, n), a.limit, a.sequential):
            print(name, seed, ev, " ".join(cmd))
        return 0
    return run(names, a.j, a.mps, a.omp, a.events, (i, n), a.limit, a.sequential, a.stagger)


if __name__ == "__main__":
    sys.exit(main())
