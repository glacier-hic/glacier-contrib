"""jetscape.prod.options -- the production drivers' shared command-line options, their checks
and how they reach the job XML: the HDF5 output, the energy loss's threads and start, MUSIC's
active region and hydro fixes, the strings on the GPU, the environment check.  Until GLACIER
step 4(c) in example/prod_AuAu_0_10/run_prod.py, which the drivers loaded by its path."""

from __future__ import annotations

import argparse
import os
import sys
import xml.etree.ElementTree as ET

from .. import paths as _paths
from ..workdir import pythia_data_problem, seed_args_problems

def add_h5_args(p: argparse.ArgumentParser) -> None:
    """--compression / --keep-bits for the HDF5 writers; see ../../../../docs/README_h5_optim.md."""
    p.add_argument("--compression", default="blosc-zstd", metavar="SPEC",
                   help="HDF5 filter for the evolutions: blosc-zstd (default), blosc-lz4 "
                        "(fastest write), lzf (the old default), gzip[:N], none, or "
                        "blosc-<codec>[:level][+shuffle|+bitshuffle]")
    p.add_argument("--keep-bits", type=int, default=None, metavar="N", dest="keep_bits",
                   help="round the evolutions to N float32 mantissa bits before compressing "
                        "(lossy: relative error <= 2^-(N+1); 12 -> 1.2e-4 and ~2x smaller "
                        "files). Default: bit-exact")


def add_eloss_threads_arg(p: argparse.ArgumentParser, default: int | None = None) -> None:
    """--eloss-threads for the jet drivers (X-SCAPE <Eloss><nThreads>).  default: what the
    driver runs with when neither the option nor the user XML sets it (None: X-SCAPE's 0)."""
    dflt = ("the XML's (0)" if default is None else
            f"{default} in this driver, or the user XML's <nThreads> if it has one (serial, "
            "with a note, on an X-SCAPE without the setting)")
    p.add_argument("--eloss-threads", type=int, default=None, dest="eloss_threads",
                   metavar="N",
                   help="X-SCAPE <Eloss><nThreads>: run the showers of an event (one per "
                        "shower-initiating parton) in parallel with OpenMP. 0: serial; "
                        f"N > 0: N threads; -1: OMP_NUM_THREADS. Default: {dflt}. The "
                        "results do not depend on N, but differ from 0 (every shower has "
                        "its own random streams and colour tags): use one setting for all "
                        "jobs of a campaign. Needs X-SCAPE with <Eloss><nThreads> in its "
                        "main XML (branch eloss_omp)")


def add_active_region_arg(p: argparse.ArgumentParser) -> None:
    """--active-region for the drivers (MUSIC4GPU <Hydro><MUSIC><active_region_eps>)."""
    p.add_argument("--active-region", type=float, default=None, dest="active_region",
                   metavar="EPS",
                   help="MUSIC <active_region_eps> [GeV/fm^3]: the GPU evolves only the "
                        "blocks of 8 x 8 x 4 cells within 3 cells of matter (e > EPS, e.g. "
                        "1e-5) or of a source, and keeps the vacuum frozen (CUDA builds; "
                        "Metal too, not yet validated; the CPU evolves the whole grid). "
                        "0: the whole grid. "
                        "Default: the XML's (0). Differs from 0 at the vacuum level only, "
                        "but use one setting for all jobs of a campaign. Needs X-SCAPE with "
                        "<active_region_eps> in its main XML (branch active_region)")


def apply_active_region(a, music, main_xml: str) -> list:
    """Put --active-region into the job XML's first <Hydro><MUSIC> block (every MUSIC
    instance reads it there); returns problems."""
    if a.active_region is None:
        return []
    if a.active_region < 0:
        return ["--active-region must be >= 0"]
    if ET.parse(main_xml).getroot().find("Hydro/MUSIC/active_region_eps") is None:
        return [f"--active-region is set, but {main_xml} has no <Hydro><MUSIC>"
                "<active_region_eps> (X-SCAPE without the active region, branch "
                "active_region): drop it, or update X-SCAPE"]
    node = music.find("active_region_eps")
    if node is None:
        node = ET.SubElement(music, "active_region_eps")
    node.text = f" {a.active_region:g} "
    return []


def add_string_gpu_arg(p: argparse.ArgumentParser) -> None:
    """--string-gpu for the drivers (MUSIC4GPU <Hydro><MUSIC><string_source_gpu>)."""
    p.add_argument("--string-gpu", action="store_true", dest="string_gpu",
                   help="MUSIC <string_source_gpu> 1: the 3dMCGlauber strings' "
                        "energy-momentum source filled on the GPU (Metal or CUDA) instead "
                        "of the CPU's loop over all cells, the main CPU cost of a 3D medium. "
                        "Float, not bit-identical with the CPU fill (1e-6 of the source): use "
                        "one setting for all jobs of a campaign. Only without baryon source "
                        "(Include_Rhob 0) and pre-flow; otherwise MUSIC keeps the CPU fill "
                        "and says why. Needs X-SCAPE with <string_source_gpu> in its main "
                        "XML (X-SCAPE PR #200)")


def eloss_start_rule(user_xml, main_xml: str | None = None) -> tuple:
    """A job's energy-loss start rule, (<Eloss><tStart>, <Eloss><tStartFromHydro> on), each from
    the user XML (a path or an ElementTree root), else from the main XML, the order X-SCAPE reads
    them in.  tStartFromHydro 0 (the default after js-contrib v1.6): Matter, LBT and
    AdSCFT start at tStart; 1: at the hydro's start time (MUSIC's tau0), X-SCAPE's only rule up to
    v1.6."""
    if main_xml is None:                      # X-SCAPE's main XML (jetscape.paths)
        main_xml = str(_paths.main_xml())
    roots = [user_xml if not isinstance(user_xml, str) else ET.parse(user_xml).getroot()]
    try:
        roots.append(ET.parse(main_xml).getroot())
    except (OSError, ET.ParseError):
        pass

    def val(path, default):
        for r in roots:
            n = r.find(path) if r is not None else None
            if n is not None and n.text and n.text.strip():
                return n.text.strip()
        return default
    return float(val("Eloss/tStart", 0.0)), int(float(val("Eloss/tStartFromHydro", 0))) != 0


def apply_string_gpu(a, music, main_xml: str) -> list:
    """Put --string-gpu into the job XML's first <Hydro><MUSIC> block (every MUSIC
    instance reads it there); returns problems."""
    if not getattr(a, "string_gpu", False):
        return []
    if ET.parse(main_xml).getroot().find("Hydro/MUSIC/string_source_gpu") is None:
        return [f"--string-gpu is set, but {main_xml} has no <Hydro><MUSIC>"
                "<string_source_gpu> (X-SCAPE without the GPU string source, before "
                "PR #200): drop it, or update X-SCAPE"]
    node = music.find("string_source_gpu")
    if node is None:
        node = ET.SubElement(music, "string_source_gpu")
    node.text = " 1 "
    return []


#: MUSIC4GPU's conservation fixes, on by default in X-SCAPE since 2026-11-17 (contrib #194)
HYDRO_FIXES = ("symmetric_flux_fallback", "quest_revert_as_cpu")


def add_hydro_fixes_arg(p: argparse.ArgumentParser) -> None:
    """--no-hydro-fixes for the drivers (MUSIC4GPU's two conservation fixes off)."""
    p.add_argument("--no-hydro-fixes", action="store_true", dest="no_hydro_fixes",
                   help="MUSIC <symmetric_flux_fallback> and <quest_revert_as_cpu> 0: the "
                        "old KT flux fallback (not conserving) and the old GPU shear "
                        "regulator, the X-SCAPE defaults before 2026-11-17. Only to continue "
                        "a campaign begun with them; new campaigns keep the fixes (the "
                        "default). The job's .json records the setting (\"hydro\")")


def apply_hydro_fixes(a, music, main_xml: str) -> list:
    """--no-hydro-fixes into the job XML's first <Hydro><MUSIC> block, and the MUSIC
    settings a job runs with into a.hydro (for the .json): the job XML's value, else the
    main XML's; a switch neither has is 0 (an X-SCAPE from before the switch).  Returns
    problems."""
    main = ET.parse(main_xml).getroot().find("Hydro/MUSIC")
    if a.no_hydro_fixes:
        for tag in HYDRO_FIXES:
            node = music.find(tag)
            if node is None:
                node = ET.SubElement(music, tag)
            node.text = " 0 "
    hydro = {}
    for tag, cast in ((t, int) for t in HYDRO_FIXES):
        node = music.find(tag)
        if node is None and main is not None:
            node = main.find(tag)
        hydro[tag] = cast(node.text.strip()) if node is not None else 0
    node = music.find("active_region_eps")
    if node is None and main is not None:
        node = main.find("active_region_eps")
    hydro["active_region_eps"] = float(node.text.strip()) if node is not None else 0.0
    a.hydro = hydro
    return []


def apply_eloss_threads(a, root, main_xml: str, default: int | None = None) -> list:
    """Put --eloss-threads into the job XML's <Eloss><nThreads> and set a.eloss_threads to
    the value the job runs with; returns problems (an X-SCAPE without the setting).

    default: the driver's own default (see add_eloss_threads_arg), used when neither the
    option nor the user XML sets it.  It is not a request: on an X-SCAPE without the
    setting the job runs serially, with a note."""
    eloss = root.find("Eloss")
    node = None if eloss is None else eloss.find("nThreads")
    asked = a.eloss_threads
    if asked is None and node is None and default is not None and eloss is not None:
        if ET.parse(main_xml).getroot().find("Eloss/nThreads") is None:
            print(f"NOTE: the showers run serially: {main_xml} has no <Eloss><nThreads> "
                  "(X-SCAPE without parallel showers, branch eloss_omp)", file=sys.stderr)
            a.eloss_threads = 0
            return []
        asked = default
    if asked is not None and eloss is not None and (node is not None or asked != 0):
        if node is None:
            node = ET.Element("nThreads")
            node.tail = eloss.text          # the block's indentation
            eloss.insert(0, node)
        node.text = f" {asked} "
    value = int(node.text) if node is not None and (node.text or "").strip() else 0
    a.eloss_threads = value
    problems = []
    if node is not None:
        main = ET.parse(main_xml).getroot()
        if main.find("Eloss/nThreads") is None:
            problems.append(f"<Eloss><nThreads> is set, but {main_xml} has no default for it "
                            "(X-SCAPE without parallel showers, branch eloss_omp): drop it, "
                            "or update X-SCAPE")
    if value < 0 and not os.environ.get("OMP_NUM_THREADS"):
        print("WARNING: <Eloss><nThreads> -1 with OMP_NUM_THREADS unset: every job takes "
              "all cores for its showers; set OMP_NUM_THREADS (~ cores / jobs at a time)",
              file=sys.stderr)
    return problems


def check_env(a) -> None:
    problems = []
    pythia = pythia_data_problem()
    if pythia:
        problems.append(pythia)
    for f in ("music_input", "mcglauber.input"):
        if not os.path.exists(os.path.join(a.build, f)):
            problems.append(f"{f} not found in the build tree {a.build}")
    problems += seed_args_problems(a)
    problems += h5_args_problems(a)
    if problems:
        sys.exit("run_prod.py: cannot start:\n  " + "\n  ".join(problems))


def h5_args_problems(a) -> list:
    """Check --compression / --keep-bits before any event runs (the writer opens late)."""
    from jetscape.h5_compression import h5_filter_kwargs
    problems = []
    if a.keep_bits is not None and not 1 <= a.keep_bits <= 23:
        problems.append(f"--keep-bits must be in [1, 23] (got {a.keep_bits})")
    try:
        h5_filter_kwargs(a.compression, a.keep_bits)   # warns if Blosc falls back to lzf
    except ValueError as exc:
        problems.append(f"--compression: {exc}")
    return problems
