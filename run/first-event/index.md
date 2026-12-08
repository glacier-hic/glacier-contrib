# Your first event

Before a campaign, run one event through the whole chain and look at what comes out. This page does that twice: first one O+O event at 200 GeV with the Pythonic example `oo_workflow.py` (3D MC-Glauber, Pythia with initial-state radiation, MUSIC on the GPU, Matter, iColored and iSS: under a minute), then two Au+Au jet events with the production driver of the [two-stage production](https://jhputschke.github.io/js-contrib/run/auau-jet/index.md). You need the [production container](https://jhputschke.github.io/js-contrib/install/container/index.md), the [xscape wheel](https://jhputschke.github.io/js-contrib/install/mac/index.md) on a Mac, or a [source build](https://jhputschke.github.io/js-contrib/install/source/index.md).

## 1. One O+O event

`oo_workflow.py` reads a user XML (default: `oo_workflow.xml` next to it, made from the O+O production's template), runs the events and writes the bulk and jet hadrons of each event to two hadron files. The examples can't run inside the read-only image or the installed wheel (they write next to themselves), so `xscape-examples` first copies them into a directory of yours. Each block goes on to analyse the event with [js-analysis](https://github.com/jhputschke/js-analysis)'s `analysis/tutorials/first_event.py`, from a clone of it (the analyses are not part of the image or the wheel).

**Docker:**

```bash
mkdir -p work
git clone https://github.com/jhputschke/js-analysis.git work/js-analysis   # the analyses (once)
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD/work:/work" -w /work \
  jhputschke/xscape-prod:cu126 bash -c \
  'test -d /work/examples || xscape-examples /work/examples; cd /work/examples/pythonic &&
   python oo_workflow.py --events 1 --outdir /work/out_oo'
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/work:/work" -w /work/js-analysis \
  jhputschke/xscape-prod:cu126 python analysis/tutorials/first_event.py /work/out_oo
```

The hadron files land in `./work/out_oo/`, next to the js-analysis clone. `--gpus all` gives the container the GPU and `--user` makes the files yours. Other CUDA versions (`cu130` for Blackwell and GH200, `cu124` for older drivers): [Production container](https://jhputschke.github.io/js-contrib/install/container/index.md).

**Apptainer:**

```bash
apptainer pull xscape_prod.sif docker://jhputschke/xscape-prod:cu126
W=$SCRATCH/xscape; mkdir -p $W
git clone https://github.com/jhputschke/js-analysis.git $W/js-analysis     # the analyses (once)
apptainer exec --bind $W:/work xscape_prod.sif xscape-examples /work/examples
apptainer exec --nv --pwd /work/examples/pythonic --bind $W:/work xscape_prod.sif \
  python oo_workflow.py --events 1 --outdir /work/out_oo
apptainer exec --pwd /work/js-analysis --bind $W:/work xscape_prod.sif \
  python analysis/tutorials/first_event.py /work/out_oo
```

Apptainer needs `--nv` for the GPU and `--pwd` for the working directory: it ignores the image's own and starts where you launched it. On a cluster run this on a GPU node (in a batch script, or after `salloc`).

**Mac:**

```bash
source ~/.venvs/xscape-1.9/bin/activate
git clone https://github.com/jhputschke/js-analysis.git ~/xscape/js-analysis
xscape-examples ~/xscape/examples
cd ~/xscape/examples/pythonic && python oo_workflow.py --events 1 --outdir ~/xscape/out_oo
cd ~/xscape/js-analysis && python analysis/tutorials/first_event.py ~/xscape/out_oo
```

The first line activates the environment of the [installation](https://jhputschke.github.io/js-contrib/install/mac/index.md); the clone is needed once. No comments in these lines: zsh, the Mac's shell, hands a pasted `# ...` on to the command ([pasting commands](https://jhputschke.github.io/js-contrib/install/mac/#pasting-commands-into-the-terminal-zsh)). MUSIC runs on the Mac's GPU (Metal) without any setting; the event takes under a minute (27 s on an M3 Max with Matter + LBT, the example's setting before 2026-12-02). The LBT tables (`xscape-fetch-data lbt`, part of the [installation](https://jhputschke.github.io/js-contrib/install/mac/index.md)) are needed for the Au+Au events below and for Matter + LBT in O+O, not for this event.

**Source build:**

```bash
cd X-SCAPE
git clone https://github.com/jhputschke/js-analysis.git ~/js-analysis
(cd external_packages/js-contrib/contribs/PyJetscape/example/pythonic &&
 python oo_workflow.py --events 1 --outdir ~/out_oo)
source ~/js-analysis/env/use_tree.sh "$PWD"
cd ~/js-analysis && python analysis/tutorials/first_event.py ~/out_oo
```

In your built X-SCAPE tree; the clone is needed once, and `use_tree.sh` points js-analysis at this tree. In the environment PyJetscape was built in, with the `jetscape` package importable ([Source build](https://jhputschke.github.io/js-contrib/install/source/index.md)). The script finds the X-SCAPE tree it sits in and runs the build `X-SCAPE/build_gpu`, or the one `$JETSCAPE_BUILD` names (`--build DIR` overrides both).

The options of `oo_workflow.py`:

| option           | default                                     |                                                                                    |
| ---------------- | ------------------------------------------- | ---------------------------------------------------------------------------------- |
| `--xml FILE`     | `oo_workflow.xml`                           | the user XML: O+O 200 GeV, b < 3 fm, pT̂ 20–40 GeV, 20 iSS oversamples per event    |
| `--events N`     | the XML's (3)                               | events                                                                             |
| `--seed S`       | the XML's (7)                               | the framework seed                                                                 |
| `--outdir DIR`   | `./out_oo`                                  | output directory                                                                   |
| `--name NAME`    | the XML's file name (`oo_workflow`)         | the file stem                                                                      |
| `--build DIR`    | `$JETSCAPE_BUILD`, else `$XSCAPE/build_gpu` | the X-SCAPE build (leave it alone in the container and the wheel)                  |
| `--keep-workdir` | off                                         | keep the job's working directory `OUTDIR/work/<name>` with the modules' side files |

### What it prints and writes

Between the modules' own log lines (MUSIC, iSS, Matter), the script prints one line per event and a summary. One event on the GB10 (source build, 2026-12-02) gave:

```text
oo_workflow: /…/out_oo/oo_workflow.xml
event 0: 8 final partons, 135184 surface cells, 7819 bulk hadrons, 87 jet hadrons, 2.2 s
oo_workflow: 1 event(s) written, skipped none
  /…/out_oo/oo_workflow_hadrons_jet_frag.h5
  /…/out_oo/oo_workflow_hadrons_bulk_bg.h5
```

**The energy loss is Matter alone** (no LBT, no recoils, so no holes), the O+O default since 2026-12-02. Matter + LBT is experimental with iColored (LBT's colour tags and iColored's colour closure): set Matter's `recoil_on` to 1 and put back the `<Lbt>` block that `oo_workflow.xml` keeps as a comment in `<Eloss>`.

The bulk-hadron count is summed over the event's 20 oversamples. In `out_oo/`:

| file                              | content                                                                                                                                 |
| --------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| `oo_workflow.xml`                 | the job's XML as run, with `--events` and `--seed` applied                                                                              |
| `oo_workflow_hadrons_bulk_bg.h5`  | the bulk: iSS on MUSIC's freeze-out surface, one sample per oversample, with the event record (pT̂, the Glauber numbers, seeds) per unit |
| `oo_workflow_hadrons_jet_frag.h5` | the jet hadrons of iColoredHadronization, one sample per event, with the partons that started the showers (`initiators/`)               |

A module that throws inside an event costs that event only: it is listed as skipped, and the run goes on.

### A look at the hadrons

The files are in the jetscape.hadrons_h5 format of all productions. In the same environment (or the [analysis environment](https://jhputschke.github.io/js-contrib/install/analysis-env/index.md), which needs no X-SCAPE):

```python
import awkward as ak
import jetscape as js

jet = js.HadronArray.from_h5("out_oo/oo_workflow_hadrons_jet_frag.h5")
bulk = js.HadronArray.from_h5("out_oo/oo_workflow_hadrons_bulk_bg.h5")
print(jet, "|", bulk)          # HadronArray(87 hadrons in 1 samples) | HadronArray(7819 hadrons in 20 samples)
print(jet.info["units"]["pthat"])                 # the event record: pT-hat, Glauber numbers, seeds

b = bulk.to_awkward(by_unit=True)                 # events x oversamples x hadrons
ch = b[js.select(b, "charged")]
print(ak.mean(ak.num(ch[abs(ch.eta) < 0.5], axis=2)))   # dN_ch/deta at |eta| < 0.5, averaged over oversamples
```

The oversamples of one event share one fluid: average over them, they are not independent collisions. The notebook version of the run, [`pythonic/oo_workflow.ipynb`](https://github.com/jhputschke/js-contrib/blob/main/contribs/PyJetscape/example/pythonic/oo_workflow.ipynb), goes on from here: awkward views, PDG selections, spectra with errors, FastJet on every event and every oversample in one call. The interface is described in [The Pythonic interface](https://jhputschke.github.io/js-contrib/python/pythonic/index.md); the O+O analysis in [O+O](https://jhputschke.github.io/js-contrib/analysis/oo/index.md).

Make it yours

`oo_workflow.py` is also a template: change the XML (`--xml my_job.xml`) and the per-event block that decides what is stored. For a production with campaigns, seeds and restarts, use the O+O production itself: [O+O with ISR](https://jhputschke.github.io/js-contrib/run/oo-isr/index.md).

### The same XML without Python: `xscape-run`

The user XML runs with X-SCAPE's own executable too, without the Python layer: then X-SCAPE's writers decide what is stored (here none are on, so set e.g. `<JetScapeWriterFinalStateHadronsAscii> on </JetScapeWriterFinalStateHadronsAscii>` in a copy). On a Mac:

```bash
xscape-run -w ~/xscape/runs/oo -u ~/xscape/examples/pythonic/oo_workflow.xml
```

`xscape-run` copies both XMLs into the run directory with their `../` paths made absolute (your file is not changed), links the tables, and checks the XML before it starts: tags the main XML lacks, inputs that aren't there, modules the wheel doesn't have. Each stops it with the reason (exit code 3). Plain `runJetscape` in a directory of yours stops and points to `xscape-run`: 3dMCGlauber and MUSIC read their tables from the working directory. Details: [Mac, One XML](https://jhputschke.github.io/js-contrib/install/mac/#one-xml-xscape-run). In a source build the script behind it is `X-SCAPE/examples/run_in_workdir.sh -d BUILD -w RUN_DIR -u USER_XML`, with the tag and input checks (the module checks are the wheel's).

## 2. Two Au+Au jet events

Now the main production's driver, `run_prod_jet.py`: two 0–10 % Au+Au events at 200 GeV, each a background and a jet leg (two MUSIC runs), with the freeze-out surfaces and the partons stored for hadronization (`--write-particlize both`). Then stage 2 turns them into hadrons on the CPU.

**Docker:**

```bash
IMG=jhputschke/xscape-prod:cu126
mkdir -p prod
# stage 1 (Docker starts in prod_AuAu_0_10_jet)
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD/prod:/work" $IMG \
  python run_prod_jet.py --events 2 --seed 1 --write-particlize both --outdir /work/out
# stage 2: no GPU
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/prod:/work" $IMG \
  python run_hadronize.py /work/out -j 4 --oversample 500 --n-frag 50
```

**Apptainer:**

```bash
EX=/opt/X-SCAPE/external_packages/js-contrib/contribs/PyJetscape/example
W=$SCRATCH/xscape; mkdir -p $W
# stage 1
apptainer exec --nv --pwd $EX/prod_AuAu_0_10_jet --bind $W:/work xscape_prod.sif \
  python run_prod_jet.py --events 2 --seed 1 --write-particlize both --outdir /work/out
# stage 2: no GPU, no --nv
apptainer exec --pwd $EX/prod_AuAu_0_10_jet --bind $W:/work xscape_prod.sif \
  python run_hadronize.py /work/out -j 4 --oversample 500 --n-frag 50
```

**Mac:**

```bash
cd ~/xscape/examples/prod_AuAu_0_10_jet
# stage 1: about 40 s on an M3 Max
python run_prod_jet.py --events 2 --seed 1 --write-particlize both --outdir ~/xscape/prod/out
# stage 2, on the CPU
python run_hadronize.py ~/xscape/prod/out -j 4 --oversample 500 --n-frag 50
```

**Source build:**

```bash
cd X-SCAPE/external_packages/js-contrib/contribs/PyJetscape/example/prod_AuAu_0_10_jet
python run_prod_jet.py --events 2 --seed 1 --write-particlize both --outdir out
python run_hadronize.py out -j 4 --oversample 500 --n-frag 50
```

Put the output one level inside your directory

Every job records its seed in `seeds_used.tsv` in the **parent** of its output directory. So write to `/work/out` (or `~/xscape/prod/out`), not to `/work` itself, whose parent is inside the read-only image.

With an explicit `--seed 1` the stem is `AuAu_0_10_jet_seed0001`. Stage 1 writes `AuAu_0_10_jet_seed0001.h5` (the hydro pair: the jet leg `arr` and the background `arr_bg`), `AuAu_0_10_jet_seed0001_particlize.h5` (both freeze-out surfaces and the final partons), the job's `.xml` and `.json`. Stage 2 writes next to the particlize file:

| file                         | hadrons                                                    |
| ---------------------------- | ---------------------------------------------------------- |
| `<stem>_hadrons_bulk_jet.h5` | iSS on the jet leg's surface: the bulk with the jet's wake |
| `<stem>_hadrons_bulk_bg.h5`  | iSS on the background's surface                            |
| `<stem>_hadrons_jet_frag.h5` | the jet partons, fragmented by Pythia                      |

The difference between the first two is the medium's response to the jet, at hadron level. Read the three together with HadronFileReader: [Hadrons](https://jhputschke.github.io/js-contrib/analysis/hadrons/index.md).

**Analyse them** with the analyses of [js-analysis](https://github.com/jhputschke/js-analysis), from your clone of it (where it goes in each setup: [Choose your setup](https://jhputschke.github.io/js-contrib/install/index.md)). The jet and wake observables of the two events, in the clone:

```bash
python analysis/wake_hadrons.py OUTDIR -o wake_hadrons.h5     # OUTDIR: ~/xscape/prod/out on a Mac, ...
```

In the container, run it as in [Production container](https://jhputschke.github.io/js-contrib/install/container/#7-the-analyses-js-analysis-and-analysis-without-a-gpu), with `./prod` mounted at `/data`: OUTDIR is then `/data/out`.

A first look at the hydro pair

`arr - arr_bg` is the jet's effect on the medium and nothing else: both legs start from the same initial condition and are bit-identical until the first droplet deposits. With h5py: `f["arr"][0] - f["arr_bg"][0]` for event 0 (after `import hdf5plugin`: the files are Blosc-compressed) (channels energy density, vx, vy, vz). More in [Hydro and hadrons together](https://jhputschke.github.io/js-contrib/analysis/hydro-hadrons/index.md).

## Next steps

- [Au+Au jets (two stages)](https://jhputschke.github.io/js-contrib/run/auau-jet/index.md): from these two events to a campaign.
- [O+O with ISR](https://jhputschke.github.io/js-contrib/run/oo-isr/index.md): the O+O production behind `oo_workflow.py`.
- [Notebooks](https://jhputschke.github.io/js-contrib/analysis/notebooks/index.md): the analysis notebooks to run on these files.
- [Writing an analysis](https://jhputschke.github.io/js-contrib/analysis/writing/index.md): your own analysis on the readers' building blocks.
