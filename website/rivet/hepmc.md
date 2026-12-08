# HepMC3 from the hadron files

`prod_AuAu_0_10_jet/hadrons_to_hepmc3.py` (the module `jetscape.hepmc3_out`) writes a
production's hadron files as HepMC3: one event per physical event, the hadrons decayed to a
chosen level with their decay vertices and mother links, the holes, the beams, the weights,
the cross sections and the heavy-ion record. It runs where the readers run: the production
container, the Mac wheel or the analysis venv (pyhepmc is part of their analysis packages;
wheels for Linux x86-64 and aarch64 and for macOS arm64). Requires js-contrib later than 1.7.

```bash
python hadrons_to_hepmc3.py OUT/campaign --out hepmc/auau.hepmc.gz -j 8 --centrality 5 --beams Au,Au,200   # Au+Au 0-10 %
python hadrons_to_hepmc3.py OUT/vacuum --out hepmc/pp.hepmc.gz --parton-ymax 1 --beams p,p,200   # p+p reference
python hadrons_to_hepmc3.py OUT/campaign --out test.hepmc --events 0:20 --one-file --beams Au,Au,200   # a quick look
python -m jetscape.hepmc3_check test.hepmc                                             # the graph checks
```

!!! note "The beams: give them with `--beams` (best practice)"
    Name the campaign's collision when you convert: `--beams PROJ,TARG,SQRTS`, e.g.
    `--beams Au,Au,200`, `--beams p,p,200` for the p+p reference, `--beams Pb,Pb,5020` for Pb+Pb
    at the LHC (√s<sub>NN</sub> in GeV). It takes the place of anything the files say, so the
    beams in the HepMC3 file are the ones you meant, whichever way the hadrons were made.
    Without it, the converter writes the two beams of every event from the collision system the
    files name.
    Files whose hadrons were made in the job name it: one-stage jobs, `--hadrons-only`, O+O,
    Z+jet, the 2+1D chain, the p+p vacuum reference, and the jet re-hadronizations
    (`rehadronize_*.py`), which copy it over. The hadron files of `hadronize.py` and
    `run_hadronize.py` (stage 2 of the two-stage production: the hadrons made afterwards from
    the stored surfaces and partons) don't; for them the converter takes the system from the
    particlize file or the pair file next to them, where `hadronize.py` writes by default.
    When it finds none (hadrons written elsewhere with `--out-dir`), it warns and writes no
    beams, and Rivet stops on the file with `Could not identify beam particles`. Up to
    js-contrib 1.8 the converter read the hadron files only: convert such files again, with
    `--beams`. `python -m jetscape.hepmc3_check FILE` shows the beams as status `4` (two per
    event).

## Options

| option | default | |
|---|---|---|
| `source` | | a production stem, a directory or a glob of hadron files (one window set: campaigns with different pT-hat window sets are converted one by one) |
| `--out FILE` | | the HepMC3 file; a name ending in `.gz` writes it gzipped (Rivet reads it as it is; Au+Au with bulk about 2.4 MB per event as text, 2.6 times less gzipped) |
| `--decay-to LEVEL` | `standard` | the decay level, one for every file type: `standard` (cτ > 10 mm stable), `base` (as stored, no history), `pi0_stable`, `alice_primary`, `weak` (also Λ, Σ±, Ξ, Ω, K⁰<sub>S</sub> decayed, with their decay vertices; not validated, see below), or pids kept stable |
| `--events a:b` | all | global events |
| `--no-bulk` | bulk on | the jet hadrons only (the hard event, as the validation analyses use it) |
| `--centrality PERCENT` | none | a centrality written into every event's heavy-ion record, the campaign's class (5 for 0–10 %), for Rivet's `cent=RAW` |
| `--parton-ymax Y`, `--parton-y-mode any\|leading\|both` | off | write only events whose hardest partons pass the drivers' cut, each window's cross section scaled by the acceptance (for files made without the cut, e.g. the p+p reference) |
| `--beams P,T,SQRTS` | from the files | the campaign's collision, e.g. `Au,Au,200` (recommended, above); takes the place of the files' collision system |
| `--one-file` | one file per window | all pT-hat windows in one file (Rivet then sees one cross section) |
| `-j N` | 1 | output files written in parallel |
| `--parts P` | 1 | every file split into P files of consecutive events (`_partK`), to spread one window over the workers |

## What an event holds

**One HepMC3 event per physical event: sample 0 only.** A hadron file can hold several samples
of one event (`--n-frag` fragmentations, `--bulk-oversample` bulk samples). The converter writes
sample 0 of the bulk and of the fragmentations, the pair that looks like one experimental event,
and never the other samples: Rivet would count them as events, and its errors would be too
small. Sample 0 is by construction the `--n-frag 1` / `--bulk-oversample 1` sample. Analyses that
use the oversamples stay with the h5 files and the readers, which average them per event.

| part | in HepMC3 |
|---|---|
| beams | status 4: the nuclei (pid 100ZZZAAA0, their mass) or protons; √s per nucleon pair from the files' `system` |
| vertices | beams → one collision vertex → one hadronization vertex per source (bulk, jet, extra hard scatterings, holes), each with an incoming status-0 placeholder |
| hadrons | status 1 final, 2 decayed; a decayed hadron has a decay vertex (at its decay point when the files store positions) with its daughters |
| holes | hole hadrons 120 final, 121 decayed, under the holes vertex; hole partons status 3, no end vertex, written when the event has no hole hadrons (iColored) |
| `js_status` | a particle attribute: the status stored in the h5 file, where it is not 0 or the HepMC3 status |
| bulk | the jet leg's bulk (`bulk_jet`); in a campaign without one (no medium response: `run_prod_jet_single.py`), the background the event used (`bulk_bg`) |
| weight | the event's `units/event_weight`, else 1 |
| cross section | the event's pT-hat window, in pb (the jobs' Pythia estimates averaged by events; with `--parton-ymax` times the acceptance) |
| heavy-ion record | impact parameter [fm] and N<sub>coll</sub> where the jobs stored them (`glauber_b`, `glauber_ncoll`, or the event record's `n_coll`), the total N<sub>part</sub> as the event attribute `js_npart`, the centrality from `--centrality`; −1 where unknown |
| units | GeV and mm (positions converted from fm) |
| run information | the decay level asked for and the decayer that ran, as attributes `js_decay_to`, `js_decay_backend` (`core`: the compiled decayer; `pythia8`: Pythia's Python module), `js_decay_pythia_version`: decays of different Pythia versions are equally good but differ hadron for hadron |

**The decay level.** The hadrons are decayed exactly as the readers decay them (the same seeds),
so a converted event equals the reader's event: the same final particles and mother links.
Because the productions store the base level, the level of the HepMC3 files is chosen at
conversion: converting again with another `--decay-to` takes minutes on a CPU, where a decay
fixed in the production would mean rerunning it on GPU nodes. One
level applies to every file type; a per-type level, which the readers allow, is refused here,
since a HepMC3 event is one final state. Files from releases up to v1.7 convert too; their jets
were decayed in Pythia, so their photons have no mothers.

**`--decay-to weak`** (implemented, not validated) also decays Λ, Σ±, Ξ, Ω and K⁰<sub>S</sub>: each
is written with status 2 and its decay vertex centimetres from its production point, its
daughters with status 1, the chains complete (Ξ⁻ → Λπ⁻ → pπ⁻π⁻). Rivet's primary-particle
projections, which decide by ancestry, then count the daughters as secondaries, as ALICE's
definition asks; with `standard` the weakly decaying hadrons stay final and primary. The
conversion needs no special code for this: decays of any level are written the same way, and
a test runs a `weak` conversion through the graph checks (statuses, chains, four-momentum at
every vertex, flight lengths). Whether an analysis gives the right feed-down with it has not
been checked.

**pT-hat windows.** With several windows, one file per window, named by it
(`auau_pthat7-9.hepmc.gz`), each with its window's cross section. Campaigns with different
window sets give the same name to a shared window, which
[`merge_pthat_windows.py`](rivet.md#pt-hat-windows-and-several-campaigns) uses.

**The graph checks**, `python -m jetscape.hepmc3_check FILE`: allowed statuses, final particles
without children and decayed ones with, every particle traced back to a hadronization vertex,
four-momentum conserved in every decay, holes never status 1 or 2, massive attached beams.

## Not supported

- **HepMC3 ROOT files:** pyhepmc writes ASCII only (plain or compressed), and conda-forge's
  HepMC3 has no ROOT I/O; use `.gz`.
- **The decay history from the C++ writers:** X-SCAPE's own HepMC writers (`JetScapeWriterHepMC`,
  switched on in a `runJetscape` XML) follow the same statuses but write no decay history yet;
  only the files converted from the hadron files carry it.
