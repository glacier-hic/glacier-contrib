# Your first event

Before a campaign, run one event through the whole chain and look at what comes out. This
page does that twice: first one central Au+Au event at 200 GeV with a jet in the
[one-stage chain](auau-one-stage.md) (3D MC-Glauber, Pythia, 3+1D MUSIC on the GPU, MATTER +
LBT with recoils and holes, Colorless and iSS: seconds on a GPU), then two Au+Au jet events with
the production driver of the [two-stage production](auau-jet.md), which adds the medium's
response to the jet. You need the [production container](../install/container.md), the
[xscape wheel](../install/mac.md) on a Mac, or a [source build](../install/source.md).

## 1. One Au+Au event (one stage)

`run_prod_jet_single.py` runs Au+Au collisions at 0–10 % with a jet in one MUSIC run per
medium; with `config/AuAu_JS_tune_AA22_3d.xml` it has JETSCAPE's AA22 energy loss on the RHIC
bulk tune, the settings of the [R<sub>AA</sub> validation](../analysis/auau-rhic.md). It
hadronizes in the job and writes the jet's and the medium's hadrons to two hadron files. The
examples can't run inside the read-only image or the installed wheel (they write next to
themselves), so `xscape-examples` first copies them into a directory of yours. Each block goes
on to analyse the event with [js-analysis](https://github.com/jhputschke/js-analysis)'s
`analysis/tutorials/first_event.py`, from a clone of it (the analyses are not part of the image
or the wheel).

=== "Docker"

    ```bash
    mkdir -p work
    git clone https://github.com/jhputschke/js-analysis.git work/js-analysis   # the analyses (once)
    docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD/work:/work" -w /work \
      jhputschke/xscape-prod:cu126 bash -c \
      'test -d /work/examples || xscape-examples /work/examples; cd /work/examples/prod_AuAu_0_10_jet &&
       python run_prod_jet_single.py --events 1 --seed 1 --user-xml ../config/AuAu_JS_tune_AA22_3d.xml \
         --pthat-min 30 --pthat-max 40 --parton-ymax 1 --outdir /work/out_auau'
    docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/work:/work" -w /work/js-analysis \
      jhputschke/xscape-prod:cu126 python analysis/tutorials/first_event.py /work/out_auau
    ```

    The hadron files land in `./work/out_auau/`, next to the js-analysis clone. `--gpus all` gives the container the GPU and
    `--user` makes the files yours. Other CUDA versions (`cu130` for Blackwell and GH200,
    `cu124` for older drivers): [Production container](../install/container.md).

=== "Apptainer"

    ```bash
    apptainer pull xscape_prod.sif docker://jhputschke/xscape-prod:cu126
    W=$SCRATCH/xscape; mkdir -p $W
    git clone https://github.com/jhputschke/js-analysis.git $W/js-analysis     # the analyses (once)
    apptainer exec --bind $W:/work xscape_prod.sif xscape-examples /work/examples
    apptainer exec --nv --pwd /work/examples/prod_AuAu_0_10_jet --bind $W:/work xscape_prod.sif \
      python run_prod_jet_single.py --events 1 --seed 1 --user-xml ../config/AuAu_JS_tune_AA22_3d.xml \
        --pthat-min 30 --pthat-max 40 --parton-ymax 1 --outdir /work/out_auau
    apptainer exec --pwd /work/js-analysis --bind $W:/work xscape_prod.sif \
      python analysis/tutorials/first_event.py /work/out_auau
    ```

    Apptainer needs `--nv` for the GPU and `--pwd` for the working directory: it ignores the
    image's own and starts where you launched it. On a cluster run this on a GPU node (in a
    batch script, or after `salloc`).

=== "Mac"

    ```bash
    source ~/.venvs/xscape-1.9/bin/activate
    git clone https://github.com/jhputschke/js-analysis.git ~/xscape/js-analysis
    xscape-examples ~/xscape/examples
    cd ~/xscape/examples/prod_AuAu_0_10_jet && python run_prod_jet_single.py --events 1 --seed 1 --user-xml ../config/AuAu_JS_tune_AA22_3d.xml --pthat-min 30 --pthat-max 40 --parton-ymax 1 --outdir ~/xscape/out_auau
    cd ~/xscape/js-analysis && python analysis/tutorials/first_event.py ~/xscape/out_auau
    ```

    The first line activates the environment of the [installation](../install/mac.md); the clone
    is needed once. No comments in these lines: zsh, the Mac's shell, hands a pasted `# ...` on to
    the command ([pasting commands](../install/mac.md#pasting-commands-into-the-terminal-zsh)).
    MUSIC runs on the Mac's GPU (Metal) without any setting. LBT needs its tables
    (`xscape-fetch-data lbt`, part of the [installation](../install/mac.md)).

=== "Source build"

    ```bash
    cd X-SCAPE
    git clone https://github.com/jhputschke/js-analysis.git ~/js-analysis
    (cd external_packages/js-contrib/contribs/PyJetscape/example/prod_AuAu_0_10_jet &&
     python run_prod_jet_single.py --events 1 --seed 1 --user-xml ../config/AuAu_JS_tune_AA22_3d.xml \
       --pthat-min 30 --pthat-max 40 --parton-ymax 1 --outdir ~/xscape/out_auau)
    source ~/js-analysis/env/use_tree.sh "$PWD"
    cd ~/js-analysis && python analysis/tutorials/first_event.py ~/xscape/out_auau
    ```

    In your built X-SCAPE tree; the clone is needed once, and `use_tree.sh` points js-analysis at
    this tree. In the environment PyJetscape was built in, with the `jetscape` package importable
    ([Source build](../install/source.md)). The driver finds the X-SCAPE tree it sits in and
    runs the build `X-SCAPE/build_gpu`, or the one `$JETSCAPE_BUILD` names (`--build DIR`
    overrides both).

The options used here (all of them: [Au+Au jets (one stage)](auau-one-stage.md#options)):

| option | |
|---|---|
| `--events 1` | one jet event, one MUSIC event (`--reuse N` lets N jet events share a medium) |
| `--seed 1` | the framework seed; it also names the files (`single_jet_seed0001`) and is recorded in `seeds_used.tsv` in the output directory's parent |
| `--user-xml ../config/AuAu_JS_tune_AA22_3d.xml` | the physics: the RHIC bulk tune and JETSCAPE's AA22 energy loss ([the settings](auau-one-stage.md#the-settings-configauau_js_tune_aa22_3dxml)) |
| `--pthat-min 30 --pthat-max 40` | the p̂<sub>T</sub> window of Pythia's hard process |
| `--parton-ymax 1` | the hard process is regenerated until its leading parton is at \|y\| < 1 (before any shower or hydro) |
| `--outdir DIR` | the output directory; put it one level inside a directory of yours (`seeds_used.tsv` goes into its parent) |

### What it prints and writes

Between the modules' own log lines (3dMCGlauber, MUSIC, iSS, Matter, LBT), the driver prints
its plan, one line per event and a JSON summary. One event on the GB10 (container `cu130-v1.9`,
2026-12-08), 6 s for the event and 16 s in all:

```text
prod_single: 1 jet event(s), 1 hydro event(s) (reuse 1), seed 1, Au+Au 200 GeV, b in [0.0, 4.7] fm, PythiaGun pTHat 30.0-40.0 GeV, partons |y| < 1 (leading)
  ...
prod_single: event 1/1 done in 6.11 s (hydro 0), 2 showers, 156 final partons (63 holes), 195.0 particles/fragmentation, pTHat 30.3 GeV (window 0), 6836 bulk hadrons
prod_single: {"out": "/…/out_auau/single_jet_seed0001_hadrons_jet_frag.h5", "seed": 1, ...}
```

In `out_auau/`:

| file | content |
|---|---|
| `single_jet_seed0001.xml`, `.json` | the job's XML as run and the summary (settings, seeds, cross section of the p̂<sub>T</sub> window, timing) |
| `single_jet_seed0001_hadrons_jet_frag.h5` | the jet's hadrons from Colorless, recoils included; the hadrons of the medium's holes with `pstat` −1, to be subtracted; the event record (p̂<sub>T</sub>, the Glauber numbers, seeds) per unit, the partons with the holes |
| `single_jet_seed0001_hadrons_bulk_bg.h5` | the medium's hadrons: iSS on MUSIC's freeze-out surface, full acceptance; the medium does not respond to the jet here |

`first_event.py` then prints (same event):

```text
HadronArray(9131 hadrons in 1 samples) | HadronArray(267 hadrons in 1 samples)
event 0: pT-hat 30.3 GeV, b 4.23 fm, N_part 284, N_coll 852
medium: dN_ch/deta at |eta| < 0.5 = 566.0 (one sample)
medium: <pT> of those = 0.578 GeV
jet hadrons, sample 0: 3 anti-kT R=0.4 jets above 5 GeV, leading pT 20.5 GeV, 19.7 GeV after subtracting the holes' hadrons (76 in the event) at eta 1.10
```

The hadron counts are after the decays applied when reading (the files are stored at the base
decay level: π⁰, η, Σ⁰, K⁰ undecayed); the driver's 6836 bulk hadrons are the stored ones.
Another GPU gives slightly different numbers.

### A look at the hadrons

The files are in the [`jetscape.hadrons_h5`][jetscape.hadrons_h5] format of all productions. In the same environment
(or the [analysis environment](../install/analysis-env.md), which needs no X-SCAPE):

```python
import awkward as ak
import jetscape as js

jet = js.HadronArray.from_h5("out_auau/single_jet_seed0001_hadrons_jet_frag.h5")
bulk = js.HadronArray.from_h5("out_auau/single_jet_seed0001_hadrons_bulk_bg.h5")
print(jet, "|", bulk)          # HadronArray(267 hadrons in 1 samples) | HadronArray(9131 hadrons in 1 samples)
print(jet.info["units"]["pthat"])                 # the event record: pT-hat, Glauber numbers, seeds
print((jet.pstat < 0).sum())                      # the holes' hadrons: count them with weight -1

b = bulk.to_awkward(by_unit=True)                 # events x samples x hadrons
ch = b[js.select(b, "charged")]
print(ak.mean(ak.num(ch[abs(ch.eta) < 0.5], axis=2)))   # dN_ch/deta at |eta| < 0.5
```

Every observable of the jet's hadrons counts the holes' hadrons negative: spectra with weight −1,
jets clustered from the positive hadrons with the holes' hadrons in the cone subtracted
([Writing an analysis](../analysis/writing.md#jets-with-the-holes-subtracted)). The interface is
described in [The Pythonic interface](../python/pythonic.md); readers for whole productions
(several files, p̂<sub>T</sub> windows, errors) in [Hadrons](../analysis/hadrons.md).

!!! tip "Make it yours"
    From one event to a sample: more events per medium with `--reuse`, several p̂<sub>T</sub>
    windows with `--pthat-bins`, several fragmentations with `--n-frag`, campaigns through
    `run_jobs.sh`, and the whole R<sub>AA</sub> validation as one launcher in js-analysis:
    [Au+Au jets (one stage)](auau-one-stage.md#commands).

## 2. Two Au+Au jet events

Now the main production's driver, `run_prod_jet.py`: two 0–10 % Au+Au events at 200 GeV,
each a background and a jet leg (two MUSIC runs), with the freeze-out surfaces and the
partons stored for hadronization (`--write-particlize both`). Then stage 2 turns them into
hadrons on the CPU.

=== "Docker"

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

=== "Apptainer"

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

=== "Mac"

    ```bash
    cd ~/xscape/examples/prod_AuAu_0_10_jet
    # stage 1: about 40 s on an M3 Max
    python run_prod_jet.py --events 2 --seed 1 --write-particlize both --outdir ~/xscape/prod/out
    # stage 2, on the CPU
    python run_hadronize.py ~/xscape/prod/out -j 4 --oversample 500 --n-frag 50
    ```

=== "Source build"

    ```bash
    cd X-SCAPE/external_packages/js-contrib/contribs/PyJetscape/example/prod_AuAu_0_10_jet
    python run_prod_jet.py --events 2 --seed 1 --write-particlize both --outdir out
    python run_hadronize.py out -j 4 --oversample 500 --n-frag 50
    ```

!!! warning "Put the output one level inside your directory"
    Every job records its seed in `seeds_used.tsv` in the **parent** of its output directory.
    So write to `/work/out` (or `~/xscape/prod/out`), not to `/work` itself, whose parent is
    inside the read-only image.

With an explicit `--seed 1` the stem is `AuAu_0_10_jet_seed0001`. Stage 1 writes
`AuAu_0_10_jet_seed0001.h5` (the hydro pair: the jet leg `arr` and the background `arr_bg`),
`AuAu_0_10_jet_seed0001_particlize.h5` (both freeze-out surfaces and the final partons), the
job's `.xml` and `.json`. Stage 2 writes next to the particlize file:

| file | hadrons |
|---|---|
| `<stem>_hadrons_bulk_jet.h5` | iSS on the jet leg's surface: the bulk with the jet's wake |
| `<stem>_hadrons_bulk_bg.h5` | iSS on the background's surface |
| `<stem>_hadrons_jet_frag.h5` | the jet partons, fragmented by Pythia |

The difference between the first two is the medium's response to the jet, at hadron level.
Read the three together with [`HadronFileReader`][jetscape.hadrons_h5.HadronFileReader]:
[Hadrons](../analysis/hadrons.md).

**Analyse them** with the analyses of [js-analysis](https://github.com/jhputschke/js-analysis),
from your clone of it (where it goes in each setup: [Choose your setup](../install/index.md)).
The jet and wake observables of the two events, in the clone:

```bash
python analysis/wake_hadrons.py OUTDIR -o wake_hadrons.h5     # OUTDIR: ~/xscape/prod/out on a Mac, ...
```

In the container, run it as in [Production container](../install/container.md#7-the-analyses-js-analysis-and-analysis-without-a-gpu),
with `./prod` mounted at `/data`: OUTDIR is then `/data/out`.

!!! note "A first look at the hydro pair"
    `arr - arr_bg` is the jet's effect on the medium and nothing else: both legs start from the
    same initial condition and are bit-identical until the first droplet deposits. With h5py:
    `f["arr"][0] - f["arr_bg"][0]` for event 0 (after `import hdf5plugin`: the files are Blosc-compressed) (channels energy density, vx, vy, vz). More in
    [Hydro and hadrons together](../analysis/hydro-hadrons.md).

## Next steps

- [Au+Au jets (one stage)](auau-one-stage.md): from the first event to a sample, and the
  [R<sub>AA</sub> validation](../analysis/auau-rhic.md) at RHIC.
- [Au+Au jets (two stages)](auau-jet.md): from these two events to a campaign.
- [Notebooks](../analysis/notebooks.md): the analysis notebooks to run on these files.
- [Writing an analysis](../analysis/writing.md): your own analysis on the readers' building
  blocks.
