# Run events

Run X-SCAPE from Python and read each event's results while it is still in memory. The guide is [The Pythonic interface](https://jhputschke.github.io/js-contrib/python/pythonic/index.md); modules of your own are on [Writing modules in Python](https://jhputschke.github.io/js-contrib/python/modules/index.md).

## Examples

### One event, results in memory

`JobDir` gives the run a private working directory (MUSIC, 3dMCGlauber and iSS write side files into the current directory) and points the XML's relative paths at the build. `per_event` runs `Init()` on entry and `Finish()` on exit; inside the loop the event's data is still there.

```python
import numpy as np
import jetscape as js

with js.JobDir("out_first", "oo_workflow.xml") as job:          # the O+O example's XML
    with js.per_event(job.main_xml, job.user_xml, n_events=1) as driver:
        for i in driver.events():                                # after the event, before clearing
            partons = driver.energy_loss_manager.final_parton_array()   # numpy records
            jet = driver.hadronization_manager.hadron_array()          # HadronArray
            print(f"event {i}: {len(partons)} final partons,",
                  f"leading parton pT {np.hypot(partons['px'], partons['py']).max():.1f} GeV,",
                  f"{len(jet)} jet hadrons")
```

`final_parton_array()` has the fields `shower, pid, pstat, E, px, py, pz, t, x, y, z, mass, col, acol`; `hadron_array()` holds `pid`, `pstat`, `p` (E, px, py, pz) and `x` (t, x, y, z) per hadron. The other modules are driver properties too: `driver.hydro`, `driver.soft_particlization` (iSS), `driver.initial_state`.

### Skip events that fail

A rare module error (Matter's "minus log of sudakov negative") would stop the loop. With `on_error` the event is reported, cleared and skipped, as the productions do:

```python
skipped = []
for i in driver.events(on_error=lambda i, exc: skipped.append((i, str(exc)))):
    ...
```

### Run a whole XML without a Python loop

```python
from jetscape.run_jetscape import run_automatic

run_automatic(main_xml, user_xml)          # modules from the XML, the C++ event loop
```

### A module in Python

Subclass the C++ base class and register it; an XML can then name it, and `xml_parameters` become XML parameters (from [Writing modules in Python](https://jhputschke.github.io/js-contrib/python/modules/index.md)):

```python
import jetscape as js
from jetscape import pyjetscape_core as core

@js.module("CustomModuleToySplitV2", section="Eloss")
class ToySplitV2(core.JetEnergyLoss):
    """A parton above e_min splits into two halves at t >= t_split."""

    xml_parameters = {"t_split": 1.0, "e_min": 30.0}

    def DoEnergyLoss(self, deltaT, time, Q2, pIn, pOut):
        p = pIn[0]
        if time >= self.t_split and p.e() > self.e_min:
            E, px, py, pz = p.momentum
            return [js.make_parton(p.pid(), (E / 2, px / 2, s * 1.0, pz / 2),
                                   position=p.position) for s in (+1, -1)]
```

## Reference

### `jetscape.pythonic`

python/jetscape/pythonic.py

The Pythonic layer over the bound classes (docs/Plans/PLAN_pyjetscape_pythonic.md). Additive: install() puts new methods and properties onto the classes of pyjetscape_core and refuses any name a class already has, so no bound method can be shadowed and every existing script keeps working. jetscape/**init** calls install() once; importing jetscape.pyjetscape_core directly runs jetscape/**init** first, so the layer is always there.

Naming: a method ending in \_array() returns numpy data, filled once per event; a plain noun (showers, nodes, final_partons()) returns objects. Momentum (E, px, py, pz), position (t, x, y, z): the order of FourVector.comp(i).

Properties on the bound classes are non-data descriptors (\_Prop): an instance attribute of the same name, as a Python module may set (self.rng = ...), still wins.

#### `ShowerNode(shower, node_id: int)`

A vertex of a PartonShower by id, with its position, the partons in and out and the split variables (PartonShower's id-based methods).

##### `position: 'core.FourVector'`

FourVector (iterates as t, x, y, z).

##### `parents: list`

The partons that end here.

##### `children: list`

The partons that start here.

#### `installed_names() -> list[str]`

'Class.name' for everything the layer installed (for docs and tests).

#### `make_parton(pid: int, momentum, position=(0.0, 0.0, 0.0, 0.0), stat: int = 0, label: int = 0, *, color: int = 0, anti_color: int = 0, cls=None) -> 'core.Parton'`

A Parton by keywords: momentum (E, px, py, pz) and position (t, x, y, z) as any 4-sequence or a FourVector; colour tags optional. cls=Photon for a photon.

#### `make_photon(momentum, position=(0.0, 0.0, 0.0, 0.0), stat: int = 0, label: int = 0) -> 'core.Photon'`

A Photon (pid 22) by keywords, as make_parton.

#### `make_hadron(pid: int, momentum, position=(0.0, 0.0, 0.0, 0.0), stat: int = 0, label: int = 0, mass: float | None = None) -> 'core.Hadron'`

A Hadron by keywords: momentum (E, px, py, pz), position (t, x, y, z) as any 4-sequence or a FourVector; without a mass the PDG mass is used (C++ Hadron).

#### `module(name: str, section: str = '') -> 'Callable[[type], type]'`

Class decorator: register a Python module under `name` (register_module), with a main-XML default built from the class's `xml_parameters` ({key: default}, int, float, str or bool). The class's InitTask first sets self. from [section, name, key] in the XML; the defaults are also class attributes, so a module built by hand has them before Init. Use a CustomModule... name for modules the XML names ().

#### `per_event(main_xml: str | None = None, user_xml: str | None = None, tasks: Sequence | None = None, n_events: int | None = None) -> 'core.JetScapePerEvent'`

A JetScapePerEvent driver by keywords: the XML files, a by-hand pipeline (tasks added in order; else the XML's task list) and the number of events.

```text
with js.per_event(main_xml, user_xml) as driver:
    for _ in driver.events():
        fp = driver.energy_loss_manager.final_parton_array()
```

The bound constructor JetScapePerEvent() stays as it is.

#### `install() -> None`

Put the layer onto the bound classes and the core module (once).

### `jetscape.run_jetscape`

python/jetscape/run_jetscape.py

High-level simulation driver helpers.

Two modes are supported — matching the two values of in the JETSCAPE XML:

Mode A — automatic task list (enableAutomaticTaskListDetermination = true) run_automatic(main_xml, user_xml) All modules are instantiated from the XML by the C++ factory. No Python module injection is possible in this mode.

Mode B — manual task list (enableAutomaticTaskListDetermination = false) run_manual(main_xml, user_xml, modules) Modules are supplied explicitly as a Python list. Python trampoline modules (e.g. PyFNOHydro) are supported. The helper validates that the supplied list is in a legal pipeline order before calling js.Add().

Mode C — per-event external loop (either XML configuration) per_event_loop(main_xml, user_xml, ...) # generator, yields once per event run_per_event(main_xml, user_xml, on_event, ...) # callback per event Uses JetScapePerEvent so the event loop runs in Python. The per-event module results are accessible (e.g. via JetScapeSignalManager) *after* the event executes and *before* its memory is released. Works with the automatic (modules=None) or manual (modules=[...]) task list.

Usage example (Mode C): from jetscape import JetScapeSignalManager from jetscape.run_jetscape import per_event_loop

```text
for js in per_event_loop("config/jetscape_main.xml",
                         "config/jetscape_user.xml"):
    hydro = JetScapeSignalManager.Instance().GetHydroPointer()
    if hydro is not None:
        info = hydro.get_bulk_info()
```

Usage example (Mode A): from python.jetscape.run_jetscape import run_automatic js = run_automatic("config/jetscape_main.xml", "config/jetscape_user_MUSIC.xml")

Usage example (Mode B): from python.jetscape import create_module from python.jetscape.fno_hydro import PyFNOHydro from python.jetscape.run_jetscape import run_manual

```text
ini      = create_module("TrentoInitial")
preeq    = create_module("FreestreamMilne")
fno      = PyFNOHydro("models/traced.pt", config)
# JetEnergyLossManager / JetEnergyLoss are not in the module factory: for jet
# energy loss construct pyjetscape_core.JetEnergyLossManager() and JetEnergyLoss()
# directly and Add() a create_module("Matter") to them.

js = run_manual(
    "config/jetscape_main.xml",
    "jetscape_user_fno.xml",           # a user XML with a <Hydro><FNO> block
    [ini, preeq, fno],
)   # runs Init(), Exec() and Finish()
```

#### `run_automatic(main_xml: str, user_xml: str) -> JetScape`

Run a fully XML-driven JETSCAPE pipeline.

The XML must contain::

```text
<enableAutomaticTaskListDetermination>true</enableAutomaticTaskListDetermination>
```

All modules are instantiated from the XML by the C++ factory. No Python module injection is possible in this mode.

Parameters:

- **`main_xml`** (`str`) – Path to the main (default parameters) XML file.
- **`user_xml`** (`str`) – Path to the user (overrides) XML file.

Returns:

- `JetScape` – The framework object after Finish() has been called.

#### `run_manual(main_xml: str, user_xml: str, modules: Sequence, n_events: int | None = None) -> JetScape`

Run a JETSCAPE pipeline with an explicit module list.

The XML must contain::

```text
<enableAutomaticTaskListDetermination>false</enableAutomaticTaskListDetermination>
```

Modules are added in the order supplied. Python trampoline modules (e.g. PyFNOHydro) are supported alongside C++ modules obtained via create_module().

The helper validates that the supplied top-level modules are in a legal pipeline stage order before handing them to JetScape.Add().

Parameters:

- **`main_xml`** (`str`) – Path to the main (default parameters) XML file.
- **`user_xml`** (`str`) – Path to the user (overrides) XML file.
- **`modules`** (`sequence of JetScapeTask`) – Top-level modules added to JetScape in pipeline order, e.g.:: [ini, preeq, fno, jloss_manager, hadro_manager] Note: sub-modules (JetEnergyLoss, Hadronization, etc.) must already be nested inside their managers via manager.Add() before calling run_manual().
- **`n_events`** (`int`, default: `None` ) – Override the number of events from the XML.

Returns:

- `JetScape` – The framework object after Finish() has been called.

Raises:

- `ValueError` – If the module list is in an illegal pipeline order.

#### `per_event_loop(main_xml: str, user_xml: str, modules: Sequence | None = None, n_events: int | None = None, start_event: int = 0) -> Iterator[JetScapePerEvent]`

Iterate over a JETSCAPE run one event at a time.

Yields the JetScapePerEvent driver once per event, *after* the event has been executed but *before* its memory is released, so the caller can read the live module results for that event::

```text
from jetscape import JetScapeSignalManager
from jetscape.run_jetscape import per_event_loop

for js in per_event_loop(main_xml, user_xml):
    hydro = JetScapeSignalManager.Instance().GetHydroPointer()
    if hydro is not None:
        info = hydro.get_bulk_info()
    # ... analyse this event ...
# Finish() is called automatically when the loop ends.
```

The memory for each event is released (ClearPerEvent) immediately after the consumer resumes the generator, and Finish() is called when iteration ends or the generator is closed (e.g. on an early `break`).

Parameters:

- **`main_xml`** (`str`) – Path to the main (default parameters) XML file.
- **`user_xml`** (`str`) – Path to the user (overrides) XML file.
- **`modules`** (`sequence of JetScapeTask`, default: `None` ) – Manual (Mode B) pipeline. If omitted, the task list is taken from the XML (Mode A). When given, the same pipeline-order validation as run_manual() is applied.
- **`n_events`** (`int`, default: `None` ) – Override the number of events from the XML.
- **`start_event`** (`int`, default: `0` ) – Starting event number for the global event counter.

Yields:

- `JetScapePerEvent` – The driver object, with the current event's data available in memory.

#### `run_per_event(main_xml: str, user_xml: str, on_event: Callable[[JetScapePerEvent], None], modules: Sequence | None = None, n_events: int | None = None, start_event: int = 0) -> JetScapePerEvent`

Run a JETSCAPE simulation, invoking a callback once per event.

Callback-based counterpart to per_event_loop(). `on_event(js)` is called for each event after ExecPerEvent() and before ClearPerEvent(), i.e. while the event's module results are still in memory::

```text
def analyse(js):
    hydro = JetScapeSignalManager.Instance().GetHydroPointer()
    ...

run_per_event(main_xml, user_xml, analyse)
```

Parameters:

- **`main_xml`** (`str`) – XML configuration file paths.
- **`user_xml`** (`str`) – XML configuration file paths.
- **`on_event`** (`callable`) – Called as on_event(js) for each event, with the live data in memory.
- **`modules`** (`sequence of JetScapeTask`, default: `None` ) – Manual (Mode B) pipeline; if omitted the XML task list (Mode A) is used.
- **`n_events`** (`int`, default: `None` ) – Override the number of events from the XML.
- **`start_event`** (`int`, default: `0` ) – Starting event number for the global event counter.

Returns:

- `JetScapePerEvent` – The driver object after Finish() has been called.

## The production drivers' shared code

What the drivers of `prod_AuAu_0_10`, `prod_AuAu_0_10_jet` and `prod_OO_isr` share (from js-contrib v1.9): their common options, the medium, the hard process, the job-XML editing with `--xml-set`, and the hadronization blocks. A driver of your own imports them the same way.

### `jetscape.prod`

jetscape.prod -- what the production drivers of contribs/PyJetscape/example share (from js-contrib v1.9): options (their command-line options and checks), bulk (the hydro grid and medium), hard (pTHat windows, triggers, guns), xmledit (job-XML editing, --xml-set), hadronization (the in-job and re-hadronization blocks). The drivers import these modules; none loads another by its file path.

XSCAPE, BUILD and MAIN_XML are the drivers' defaults (jetscape.paths: $XSCAPE, $JETSCAPE_BUILD, else the tree this package is in), looked up when used, so that importing jetscape.prod needs no X-SCAPE tree.

### `jetscape.prod.options`

jetscape.prod.options -- the production drivers' shared command-line options, their checks and how they reach the job XML: the HDF5 output, the energy loss's threads and start, MUSIC's active region and hydro fixes, the strings on the GPU, the environment check. Until js-contrib v1.9 in example/prod_AuAu_0_10/run_prod.py, which the drivers loaded by its path.

#### `add_h5_args(p: argparse.ArgumentParser) -> None`

--compression / --keep-bits for the HDF5 writers; see ../../../../docs/README_h5_optim.md.

#### `add_eloss_threads_arg(p: argparse.ArgumentParser, default: int | None = None) -> None`

--eloss-threads for the jet drivers (X-SCAPE ). default: what the driver runs with when neither the option nor the user XML sets it (None: X-SCAPE's 0).

#### `add_active_region_arg(p: argparse.ArgumentParser) -> None`

--active-region for the drivers (MUSIC4GPU ).

#### `apply_active_region(a, music, main_xml: str) -> list`

Put --active-region into the job XML's first block (every MUSIC instance reads it there); returns problems.

#### `add_string_gpu_arg(p: argparse.ArgumentParser) -> None`

--string-gpu for the drivers (MUSIC4GPU ).

#### `eloss_start_rule(user_xml, main_xml: str | None = None) -> tuple`

A job's energy-loss start rule, (, on), each from the user XML (a path or an ElementTree root), else from the main XML, the order X-SCAPE reads them in. tStartFromHydro 0 (the default after js-contrib v1.6): Matter, LBT and AdSCFT start at tStart; 1: at the hydro's start time (MUSIC's tau0), X-SCAPE's only rule up to v1.6.

#### `apply_string_gpu(a, music, main_xml: str) -> list`

Put --string-gpu into the job XML's first block (every MUSIC instance reads it there); returns problems.

#### `add_hydro_fixes_arg(p: argparse.ArgumentParser) -> None`

--no-hydro-fixes for the drivers (MUSIC4GPU's two conservation fixes off).

#### `apply_hydro_fixes(a, music, main_xml: str) -> list`

--no-hydro-fixes into the job XML's first block, and the MUSIC settings a job runs with into a.hydro (for the .json): the job XML's value, else the main XML's; a switch neither has is 0 (an X-SCAPE from before the switch). Returns problems.

#### `apply_eloss_threads(a, root, main_xml: str, default: int | None = None) -> list`

Put --eloss-threads into the job XML's and set a.eloss_threads to the value the job runs with; returns problems (an X-SCAPE without the setting).

default: the driver's own default (see add_eloss_threads_arg), used when neither the option nor the user XML sets it. It is not a request: on an X-SCAPE without the setting the job runs serially, with a note.

#### `h5_args_problems(a) -> list`

Check --compression / --keep-bits before any event runs (the writer opens late).

### `jetscape.prod.bulk`

jetscape.prod.bulk -- the medium of the production drivers: the hydro grid (YAML, MUSIC's box, the checks), the collision system and MUSIC's freeze-out temperature from the job XML, and the one-stage drivers' medium description and 2+1D rapidity margin. Until js-contrib v1.9 in example/prod_AuAu_0_10/run_prod.py and prod_AuAu_0_10_jet/run_prod_jet_single.py.

#### `load_grid_yaml(path: str)`

Read the grid YAML -> (Grid with ntau = max_ntau, max_ntau, file text).

#### `music_box(user_root, main_xml: str) -> dict`

MUSIC's cell-centre range per axis, from the grid it inherits (Initial_profile 131 uses the initial-state lattice): n = 2\*max/step cells from -max, so the upper edge is max - step (x: -15 .. 14.7 for max 15, step 0.3).

#### `collision_system(user_root, main_xml: str) -> str`

'Au+Au 200 GeV, b in [0.0, 4.7] fm' from the job XML's (the main XML's defaults for tags it lacks): the `system` attribute of the output files, so a copy of the template for another system is labelled by what it runs.

#### `music_freezeout_temperature(user_root, main_xml: str) -> float`

of the first block [GeV] (the main XML's default if it has none).

#### `medium_desc(root, ecm) -> str`

The job's system: 3dMCGlauber (b range) or TRENTo (centrality, free streaming, MUSIC's dimension).

### `jetscape.prod.hard`

jetscape.prod.hard -- the hard process of the production drivers: PythiaGun's pTHat windows (parse, check, open, the final cross sections), the parton rapidity cut, the triggers (Z, photon), the particle guns (single, dijet), and the checks a hard-process job's options pass. Until js-contrib v1.9 in example/prod_AuAu_0_10_jet/run_prod_jet.py (check_hard_job_args: run_prod_vacuum.py's check_args).

#### `parse_pthat_bins(text: str) -> list`

'20-40,50-70' -> [(20.0, 40.0), (50.0, 70.0)].

PythiaGun hands the edges to Pythia with one decimal (as for pTHatMin/pTHatMax), so finer edges are refused rather than silently rounded.

#### `check_pthat_bins(a) -> None`

--pthat-bins: parse, check against the other options, set --reuse.

#### `phi_arg(v)`

--pgun-phi: a number, or 'random'.

#### `recoil_id(v)`

--pgun2-id: 'auto' (None) or a PDG id.

#### `check_pgun(a) -> None`

--pgun-\*: parse --pgun-grid, check against the other options, set --reuse. For pgun-dijet a.pgun_points holds (pT1, y1, pT2, dy).

#### `check_parton_ycut(a) -> None`

--parton-ymax / --parton-y-mode against the other options.

#### `check_trigger(a) -> None`

--trigger and its cuts against the other options (that a cut has trigger Z is checked in job_xml, where the template's is known).

#### `pthat_bins_text(windows) -> str`

The text: 'min max min max ...'.

#### `configure_pythia_gun(a, pg) -> list`

This job's settings in a block, in place: the pTHat range or windows, the parton rapidity cut, the trigger and its cuts (a template's windows and cuts only with the options). Sets `a.trigger_kind` and `a.min_partons` (the block's , ) -> the problems found. Also run_prod_vacuum.py's.

#### `open_pthat_bins(a, jetscape)`

--pthat-bins / --parton-ymax / trigger Z / : the PythiaGun task, after checking that it runs exactly these windows, cuts and trigger.

A PythiaGun without , or would refuse the XML (no default in its main XML) or, built otherwise, ignore it, so the build is checked here rather than trusted.

#### `trigger_desc(a) -> str`

'Z (|y_Z| < 2.4, lepton pT > 20 GeV, |eta| < 2.4)', or 'none'.

#### `pthat_diag(gun, trigger='none') -> dict`

The current event's window, pTHat and weight (and with trigger Z the Z), for diag/ (and events/).

#### `open_pgun(a, jetscape)`

--hard pgun / pgun-dijet: the gun's task, after checking that it runs the asked points (a PGun without / would ignore them) -> the task, or None.

#### `open_pgun_dijet(a, jetscape, core)`

--hard pgun-dijet: the PGunDiJet task, after checking that it runs what was asked.

#### `pgun_diag(gun) -> dict`

The current event's PGun point and parton (PGunDiJet: trigger and recoil; a Z's muons), for diag/ (and events/).

#### `pthat_windows_final(gun) -> dict`

Each window's final Pythia cross section etc., as file attributes.

#### `check_hard_job_args(a) -> None`

The options against each other (sys.exit), with run_prod_jet.py's checks.

### `jetscape.prod.xmledit`

jetscape.prod.xmledit -- editing the drivers' job XMLs: an element's text, set a value (creating missing elements), --xml-set PATH=VALUE with its checks. Until js-contrib v1.9 in example/prod_AuAu_0_10_jet/run_prod_jet.py (\_text, \_set, \_set_text, \_xml_path, apply_xml_set, check_xml_set); every driver's --xml-set goes through apply_xml_set and check_xml_set.

#### `xml_path(root, path, create)`

The element at PATH below root ('A/B[2]/C'): a tag without an index must be unique among its siblings; create: make missing plain steps (True), only a missing last step ("leaf"), or none (False). -> (element, None) or (None, problem).

#### `apply_xml_set(root, settings, *, pad=True, create=True)`

--xml-set PATH=VALUE on the user XML (before the driver's own settings) -> (problems, the settings applied, for check_xml_set). Every driver's --xml-set: a path must name one element (a tag that occurs more than once needs its index, A/B[2]/C), not one with child elements; missing steps are created (create True; "leaf": only the last, the parent must exist). The value is written as " VALUE " (pad), or exactly (pad False: names compared as written, the O+O driver's).

#### `check_xml_set(root, settings)`

After the driver's settings: every --xml-set value is still in the job XML (the driver sets some elements itself: those are refused) -> problems.

#### `set_text(parent, tag, value)`

As set_value, without the padding (for strings compared or used as paths verbatim).

### `jetscape.prod.hadronization`

jetscape.prod.hadronization -- the hadronization blocks of the production drivers: the in-job ColorlessHadronization of the vacuum and one-stage drivers (hadronize_blocks), and the re-hadronizers' minimal user XML (user_xml). Until js-contrib v1.9 in example/prod_AuAu_0_10_jet/run_prod_vacuum.py and prod_OO_isr/rehadronize_jets.py.

#### `hadronize_blocks(a, ecm: float)`

--hadronize-xml's with eCMforHadronization = `ecm` -> (the block as recorded, the document the module reads, the file's own value).

#### `user_xml(jet_hadronization_xml, decays, lines=(), decay_level=None)`

A user XML with only the job's effective , plus extra Pythia lines appended to its (and with decay_level "base" the base level's, jetscape.hadronizer.apply_decay_level).

## The campaign runner

What the productions' `run_jobs.sh` run (from js-contrib v1.9; also the command `xscape-run-jobs`), and `run_commands` for launchers of your own: P commands at a time, a CUDA MPS daemon, a staggered start and Ctrl-C handled as in `run_jobs.sh`.

### `jetscape.jobs`

jetscape.jobs -- the campaign runner: N production jobs on one GPU, one seed (and one set of files) per job, P at a time.

```text
xscape-run-jobs [-j P] [--mps] [--stagger S] [--campaign NAME] [--dry-run]
                NJOBS EVENTS_PER_JOB FIRST_SEED [OUTDIR] [driver args...]
```

This is what the productions' run_jobs.sh did in bash up to js-contrib v1.8; the three run_jobs.sh (prod_AuAu_0_10, prod_AuAu_0_10_jet, prod_OO_isr) are thin wrappers over it with the same options, messages and files:

-j P P jobs at a time (default 1), each in its own working directory (the driver's) --mps the jobs as clients of a CUDA MPS daemon started for this campaign, stopped at the end, also on Ctrl-C; its socket directory $MPS_DIR, default ${XDG_RUNTIME_DIR:-/tmp}/xscape-mps. (UNIX sockets: ~100 characters at most) --stagger S the first P jobs start S seconds apart, so their memory peaks do not coincide --campaign NAME files \_*NNNN (FIRST_SEED 0) or* \_seed; taken out of the driver arguments wherever it stands --dry-run print each job's command and stop: no files written, nothing started

FIRST_SEED 0 (a campaign): every job draws its own seed (the driver's --seed 0, recorded in the seed registry), and the files are numbered 1..NJOBS under the campaign name (--campaign, else the start time), which OUTDIR/run_jobs.campaign keeps, so the same command resumes it. FIRST_SEED > 0: seeds FIRST_SEED.. as given, files named by seed. Jobs whose .json says they are complete are skipped; a failed job is logged and the others go on. OUTDIR/run_jobs.finished is written at the end (not on Ctrl-C).

The driver and the file names come from the environment, as the wrappers set them: PROD_SCRIPT (the per-job driver; default prod_AuAu_0_10/run_prod.py), TAG_PREFIX (files .\*, ending in \_seed; default by the driver's name) and PROD_OUTDIR (the default OUTDIR: the driver's folder's out/).

run_commands() and MpsDaemon are the part that runs any list of commands P at a time; other launchers use them too (js-analysis's oo_bias.py).

Standard library only: the wrappers run this file directly (python .../jetscape/jobs.py), so that the runner does not load pyjetscape_core.

#### `Usage`

Bases: `SystemExit`

An error of the command line: message (if any) to stderr, exit 2.

#### `Command(argv: list, log: str, cwd: str | None = None, env: dict | None = None, data: dict = dict())`

One job: argv, run with stdout and stderr into `log` (a path), in `cwd` with `env` (None: this process's).

#### `MpsDaemon(mps_dir: str | None = None, env: dict | None = None, verbose: bool = True)`

A CUDA MPS control daemon for one campaign: start() exports CUDA_MPS_PIPE_DIRECTORY and CUDA_MPS_LOG_DIRECTORY into `env` (default os.environ), so the jobs started afterwards are its clients; stop() quits it and removes the directories it made.

##### `check()`

None if a daemon can be started here, else the reason.

##### `start() -> str | None`

Start it; None on success, else the error message.

#### `Campaign(script: str, prefix: str, njobs: int, events: int, seed0: int, outdir: str, campaign: str, args: list, python: str = 'python')`

The jobs of one run_jobs command: names, seeds, commands.

##### `tag(k: int) -> str`

File stem of job k (0-based): by job number when the seed is drawn, else by seed.

#### `examples_dir() -> Path`

js-contrib's contribs/PyJetscape/example: jetscape.paths' when imported as part of the package (the console script), else the one next to this file (run as a file from a tree).

#### `run_commands(commands, parallel: int = 1, *, stagger: float = 0, on_start=None, on_done=None, poll: float = 0.5, interrupted_note=None)`

Run `commands` (Command; any iterable, taken one at a time as a slot frees up) in order, at most `parallel` at a time. on_start(i, cmd) is called just before command i starts; on_done(i, cmd, returncode) when it has finished (in the order they finish). `stagger`: the first `parallel` commands start that many seconds apart. SIGINT/SIGTERM: the running commands get SIGTERM, then Interrupted is raised (interrupted_note(n_running) is called first). Returns the return codes, in order.

## Working directory, seeds and paths

### `jetscape.workdir`

python/jetscape/workdir.py

A job's private working directory and its seed, for the production scripts and for scripts and notebooks of one's own (docs/Plans/PLAN_container_user.md, step 1). Pure Python, no build needed to import.

The functions moved here unchanged from example/prod_AuAu_0_10/run_prod.py, which re-exports them under the same names, so every production script keeps calling `rp.enter_workdir(a, ...)` etc. They take the scripts' parsed arguments `a` (any object with the attributes they read: `build`, `main_xml`, `workdir`, `in_build`, `keep_workdir`, `seed`, ...).

For a script of one's own, JobDir does the same with plain arguments:

```text
import jetscape as js
from jetscape.workdir import JobDir

with JobDir("out", "my_job.xml") as job:            # -> out/my_job.xml, out/work/my_job
    with js.per_event(job.main_xml, job.user_xml) as driver:
        for i in driver.events():
            ...
```

#### `XMLProblem(problems)`

Bases: `FileNotFoundError`

The job's XMLs can't run with this X-SCAPE: a user XML tag the main XML lacks, or an input of the run with no file behind it. Raised before anything runs. `problems` lists them; the message says what to do.

#### `JobDir(out_dir, user_xml, *, name=None, main_xml=None, build=None, keep=False)`

A job's private working directory, as the production scripts make it, for a script or notebook of one's own -- runnable from any writable directory (a container's /work).

On entering: `user_xml` is copied to `<out_dir>/<name>.xml` (`job.user_xml`), the main XML to `<out_dir>/work/<name>/jetscape_main.xml` (`job.main_xml`), their '../' paths made absolute against the build, music_input copied and the build's tables linked (enter_workdir), and the current directory changed to `job.path`, where the modules write their side files (3dMCGlauber's events_summary.dat, ...).

On leaving: back to the directory it was entered from; `job.path` is removed unless `keep` or an exception left the block (then it is kept and printed).

`build`: default jetscape.paths.build_dir() ($JETSCAPE_BUILD, else /build_gpu); `main_xml`: default jetscape.paths.main_xml(); `name`: default the user XML's stem.

#### `add_seed_args(p: argparse.ArgumentParser, drives: str) -> None`

--seed, --campaign, --index and --seed-registry (run_prod.py and run_prod_jet.py).

#### `output_name(a, base: str) -> str`

The output file name: --out, else by seed when the seed is given -- [\*]*seed.h5 -- and by job number when it is drawn (--seed 0, with the start time as the campaign if none was given):*\* .h5.

#### `resolve_seed(a, out_h5: str, record: bool = True) -> None`

Make `a.seed` concrete and note where it came from (`a.seed_source`).

--seed 0 draws from OS entropy (`secrets`) a seed in 1..SEED_MAX that the registry does not hold yet. With `record` the seed is appended to the registry (under an exclusive lock, so jobs starting together cannot draw the same one); an explicit seed is recorded too, and reported when the registry has it for another file (the same collisions: fine for paired comparisons, not for more statistics).

#### `add_file_uuid_arg(group) -> None`

--file-uuid: the job's file identifier (every production driver that hadronizes).

#### `resolve_file_uuid(a, outputs, prog)`

--file-uuid -> (file uuid, attributes recording the reuse); a new uuid4 without it. Refuses an output that exists already, and a stored file made with another --hadronize-seed.

#### `resolve_parent_path(text: str, build: str) -> tuple`

A '../' path of an XML -> (absolute path, whether it exists).

The path relative to `build` (the working directory of an in-build run); if that's missing, `build` joined with each tail of its parts, longest first. An installed tree (the xscape wheel's share/xscape) has no ../external_packages or ../config, and keeps iSS_tables, iSS_parameters.dat and config/ directly in it. So ../external_packages/iSS/iSS_tables resolves to /iSS_tables and ../config/HH_LightExcitedMesons.xml to /config/HH_LightExcitedMesons.xml. The same rule as X-SCAPE's examples/run_xml.py, which run_in_workdir.sh uses.

#### `xml_problems(main_xml: str, user_xml: str, build: str) -> list`

What would stop the job: user XML tags the main XML lacks (X-SCAPE exits the process at the first one, Python included), and the run's '../' inputs with no file behind them, in the build or by their trailing parts in it. Nothing is written. The inputs are not checked when the XML turns automatic module setup off.

#### `enter_workdir(a, workdir: str, job_xml_path: str) -> str`

Make `workdir` this job's working directory -> the main XML to use.

The Python counterpart of X-SCAPE's examples/run_in_workdir.sh (which execs the runJetscape binary, so it cannot drive PyJetscape). In the build tree, concurrent jobs share music_input -- MusicWrapper truncates and rewrites it at every MUSIC init, and a job reading it in that window spins forever in MUSIC's StringFind4 -- as well as every file the modules write to the working directory (3dMCGlauber strings_event\_.dat and events_summary.dat, MUSIC's momentum_anisotropy / eccentricities / meanpT files, ...). Here each job has its own directory with a private music_input, and the read-only assets come from the build tree:

- `XSCAPE_DATA_DIR` -> mcglauber.input (MCGlauberWrapper), LBT-tables fallback
- `HYDROPROGRAMPATH` -> MUSIC's EOS tables
- `LBT_TABLES_PATH` -> LBT tables
- symlinks for the dirs still opened relative to the working directory (WORKDIR_LINKS)
- '../' paths in the main and job XML made absolute (see \_absolute_parent_paths)

Before any of it, the XMLs are checked (xml_problems): XMLProblem, a FileNotFoundError, names the user XML tags the main XML lacks and the inputs with no file behind them.

#### `job_workdir(a, out_h5: str) -> str`

This job's working directory: --workdir, else OUTDIR/work/.

#### `leave_workdir(a, workdir: str, ok: bool) -> None`

Remove the working directory after a successful job unless --keep-workdir.

#### `pythia_data_problem()`

None if pyjetscape_core can be imported, else the reason.

Pythia finds its xmldoc through PYTHIA8DATA or the path compiled into libpythia8. Homebrew's Pythia (macOS) has a working compiled-in path; a relocated conda Pythia (the js_fno env) may not, and then the import aborts the process -- so it is probed in a subprocess, and only when PYTHIA8DATA is unset.

#### `hydro_label(build: str) -> str`

The production files' `hydro` attribute: "MUSIC (music4gpu)" or "MUSIC".

From the compiled core's MUSIC_BACKEND (the MUSIC it was linked against: "music", "music4gpu-cuda", "music4gpu-metal"); a core without it (built before) falls back to the old test, "gpu" in the build folder's name (build_gpu).

#### `build_or_job_dir(out_dir, user_xml, main_xml=None, *, name=None, keep=False)`

Where an example script runs X-SCAPE -> an object with `main_xml`, `user_xml`, `path`.

In a build tree (`music_input` in the current directory: the old way, `cd X-SCAPE/build_gpu` and run the script from there) it runs right here with the XMLs as given, as these scripts always did. Anywhere else -- a copy of the examples (xscape-examples), the container's /work, the macOS wheel -- it runs in a JobDir under `out_dir` (`keep`: leave its working directory, e.g. for files the XML writes there). Give output paths absolute: a JobDir changes the current directory.

### `jetscape.paths`

python/jetscape/paths.py

Where the X-SCAPE tree, its build and the main XML are, for scripts and notebooks that live anywhere -- a copy in a container's /work, a user's own directory -- instead of inside the tree (docs/Plans/PLAN_container_user.md, step 1). Pure Python, no build needed. Paths are absolute but not resolved (symlinks kept), as the production scripts make them.

```text
XSCAPE          the X-SCAPE tree (the production image sets it to /opt/X-SCAPE);
                default: the checkout this package sits in (X-SCAPE/external_packages/
                js-contrib/contribs/PyJetscape/python/jetscape), else the installed
                tree of the xscape wheel (macOS: site-packages/xscape/share/xscape)
JETSCAPE_BUILD  the build tree to run; default: <XSCAPE>/build_gpu, or the installed
                tree itself, which holds music_input, EOS and the tables
```

The installed tree of the wheel (`cmake --install` of X-SCAPE) has config/ and the data of a build tree side by side, so it serves as both XSCAPE and the build.

#### `pyjetscape_dir() -> Path`

contribs/PyJetscape (this package is its python/jetscape) -- in a checkout.

#### `installed_package() -> Path | None`

The xscape wheel's package directory (site-packages/xscape: bin, lib, share, the compiled core), or None when that wheel is not installed. Found without importing it.

#### `installed_tree() -> Path | None`

The xscape wheel's X-SCAPE tree (/share/xscape), or None.

#### `examples_dir() -> Path`

contribs/PyJetscape/example: the production scripts, notebooks and their XMLs -- the checkout's, else the copy in the xscape wheel's installed tree.

#### `utils_dir() -> Path`

js-contrib's utils/ (jobmon.py, prodwizard.py, h5_inspect.py, remote_transfer/, ...): the checkout's, else the one in $XSCAPE's js-contrib (the production image), else the copy in the xscape wheel's installed tree (share/xscape/utils).

#### `xscape_root() -> Path`

The X-SCAPE tree: $XSCAPE, else the checkout this package sits in, else the xscape wheel's installed tree.

#### `build_dir() -> Path`

The build tree: $JETSCAPE_BUILD, else /build_gpu, else -- an installed tree, which has music_input but no build_gpu -- the X-SCAPE tree itself.

#### `main_xml() -> Path`

X-SCAPE's config/jetscape_main.xml.

### `jetscape.copy_examples`

python/jetscape/copy_examples.py

`xscape-examples [DEST]` -- copy PyJetscape's examples into a writable directory: the console script of the installed package (the xscape wheel), the Python twin of the production image's utils/container/xscape-examples.

`xscape-utils [DEST]` -- the same for js-contrib's utils/ (jobmon.py, prodwizard.py, h5_inspect.py, remote_transfer/, ...), to read or adapt; jetscape.paths.utils_dir().

The examples write next to themselves, and an installed or image tree is read-only, so they run from a copy:

```text
xscape-examples                 # -> /work/examples in the image, else ./examples
xscape-examples ~/xscape/examples
```

Copies jetscape.paths.examples_dir() (production scripts, notebooks, user XMLs, configs), without outputs (out/, out\_\*/, \*.h5, \*.root) and caches; in a git checkout, the tracked files only. Never overwrites: DEST must be new or empty. The copies find the X-SCAPE tree and its build through jetscape.paths ($XSCAPE, $JETSCAPE_BUILD, else the checkout or the installed tree).

#### `copy_tree(src: str, dest: str, prog: str = 'xscape-examples') -> str`

Copy `src` into `dest` (new or empty) -> `src`: in a git checkout the tracked files only, else everything but outputs and caches (\_EXCLUDE).

#### `copy_examples(dest: str) -> str`

Copy the examples into `dest` (new or empty) -> the source directory.

#### `copy_utils(dest: str) -> str`

Copy js-contrib's utils/ into `dest` (new or empty) -> the source directory.
