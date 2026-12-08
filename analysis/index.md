# Analyse

A production leaves behind HDF5 files: the hydro evolution of every event, the freeze-out surfaces and partons that hadronization starts from, and the hadrons themselves, plus ROOT copies of the hadrons if you made them. This section shows how to read each kind, how to combine many production files into one data set with the right statistics, and how to go from there to spectra, jets, the jet-induced wake and the O+O observables. Start here if you have production files in hand, your own or downloaded, and want physics out of them.

None of the analysis needs X-SCAPE, a GPU or the production container. Everything on these pages runs in a plain Python environment; ROOT is needed only for the C++ route.

Decay levels: what the readers give you (defaults, releases after v1.7)

**Default: `decay_to="auto"`.** Files stored at the base level (the productions' default, π⁰, η, Σ⁰ and K⁰ undecayed in jets and bulk alike, [Run](https://jhputschke.github.io/js-contrib/run/index.md)) are decayed when read to `standard`, the experiments' usual particle level (cτ > 10 mm stable: K⁰S, Λ, Σ±, Ξ, Ω stay), with the mother of every decay product and the decayed hadrons kept (`parent`, `decayed`); one info line per process says so. Older files, which carry no level, are read as stored, so their results do not change. Every reader (`HadronFileReader`, `JetEvents`, `HadronFile`, `Hadrons.from_h5`, `HadronArray.from_h5`), the analysis scripts, the notebooks, the [ROOT export](https://jhputschke.github.io/js-contrib/analysis/root/index.md) and the [HepMC3 converter](https://jhputschke.github.io/js-contrib/rivet/hepmc/index.md) follow the same rule.

**Why decay when reading:** the level is your choice per analysis, not fixed by the production. The same base-level files serve a charged-jet analysis, a π⁰ or decay-photon analysis and a Rivet comparison, each at its own level, and a different choice never means reproducing the files on GPU nodes. The price is the read-time decay (below).

| to choose             | in Python: `decay_to=`                                                                   | scripts `--decay-to`, notebooks `DECAY_TO=`       |
| --------------------- | ---------------------------------------------------------------------------------------- | ------------------------------------------------- |
| the default           | `"auto"`                                                                                 | `auto`                                            |
| the stored hadrons    | `None` (`"base"`: the same, with an empty history)                                       | `stored`                                          |
| another level         | `"standard"`, `"pi0_stable"`, `"alice_primary"`, `"weak"`, or a list of pids kept stable | `pi0_stable`, `weak`, `111,221`                   |
| a level per file type | `{"jet_frag": "standard",` `"bulk_jet": "base", "bulk_bg": "base"}`                      | `jet_frag=standard,` `bulk_jet=base,bulk_bg=base` |

- **Cost:** decaying makes a pure read 2.5–5 times slower (about 8 ms per Au+Au bulk sample, 0.1 ms per jet event with the compiled decayer; 5–8 times more without `pyjetscape_core`); in a whole analysis the share is smaller.
- **Correlated sampling** (`--correlated`): decays when reading lose part of the paired errors' gain for the products (full-jet wake energy 5.2× as stored, 4.4× decayed; charged hadrons below 0.5 GeV). For charged-hadron, charged-jet and wake observables, a level per file type (jets decayed, bulk as stored) keeps both the gain and the speed; for photons and π⁰ every part must be decayed.
- **Files stored with `--eta-max`:** at the base level, hadrons stored just outside the cut lose their decay products inside it. Stay 0.5 inside the stored |η| for charged particles and photons above 0.5 GeV, about 1.5 for softer photons ([Run](https://jhputschke.github.io/js-contrib/run/index.md), the box).
- **Mixing old and new files** in one campaign: pass `--decay-to standard` explicitly, so the old files' bulk (stored with π⁰, η, Σ⁰, K⁰) is decayed too.
- **Which environment can decay:** the container, the Mac wheel and the analysis venv on Linux x86-64 and macOS 15 or later; on Linux aarch64 use the container ([the table](https://jhputschke.github.io/js-contrib/install/analysis-env/index.md)).
- Only `base` and `standard` are validated; `pi0_stable` and `alice_primary` (an alias of `standard`) are implemented, not tested. Tools that write or re-make files read as stored.
- **`weak`** (after v1.7; implemented, not validated): `standard` plus the weak decays of Λ, Σ±, Ξ, Ω and K⁰S (stable only at cτ > 1 m: π±, K±, K⁰L, p, n, μ), with their decay vertices, for feed-down and DCA studies. Pythia does these decays as it does π⁰ → γγ, so they are right in principle; the unit tests check the mechanics (each species decays, four-momentum is conserved at every decay, the proper decay lengths average to cτ: Λ 78.8 ± 0.6 mm, K⁰S 26.6 ± 0.2 mm, Ξ⁻ 48.9 ± 0.4 mm, ...), but no analysis has been checked with it. It works on old files too: their Λ, Σ±, Ξ, Ω and K⁰S are stored undecayed. A pid list keeps species stable on top of `standard`, not of `weak`.

Work in progress: examples, not vetted physics results

The physics analysis scripts, notebooks and their implementations in this section (spectra, jets and jet-hadron correlations, the wake observables, bulk and flow observables such as vₙ{2} and v₂(p_T), the O+O and Z+jet analyses) are work in progress and need further vetting: definitions, corrections, centrality selection and the comparisons with published data have not been checked to the standard of a publication. They are meant mainly as **examples of how to use the simulation outputs** for an analysis. Validate any result, against the experiments' exact procedures and against independent code, before you rely on it.

```mermaid
%%{init: {"themeVariables": {"fontSize": "18px"}, "flowchart": {"nodeSpacing": 18, "rankSpacing": 26, "subGraphTitleMargin": {"top": 6, "bottom": 22}}}}%%
flowchart TB
  subgraph prod["1 · produce: a job's files"]
    direction LR
    P["production job<br/>(GPU)"] --> PART["stem_particlize.h5<br/>surfaces, partons"]
    PART --> HAD["hadronize.py<br/>(CPU)"]
    HAD --> H["stem_hadrons_*.h5<br/>bulk_jet, bulk_bg,<br/>jet_frag (+ extra_frag)<br/>base level"]
    P --> PAIR["stem.h5<br/>hydro pair"]
  end
  subgraph ana["2 · analyse: the hadron files (three routes), the hydro pair"]
    direction LR
    RD["HadronFileReader"] --> RS["decayed to standard,<br/>mother links"] --> A2["FastJet, notebooks,<br/>scripts"]
    RT["run_h5toROOT.py"] --> R["stem_hadrons.root"] --> A3["uproot, RDataFrame,<br/>HadronFileReader.h"]
    HM["hadrons_to_hepmc3.py"] --> F["*_pthat*.hepmc.gz"] --> RV["Rivet<br/>(own conda env)"]
    PR["stem.h5"] --> PH["h5py"] --> A1["wake_observables.py,<br/>jet_wake.ipynb"]
  end
  prod --> ana
```

## 1. Pick an environment

| environment                          | use it for                                                                                                                    | set up                                                                                                                                                                            |
| ------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **the analysis venv** (recommended)  | every HDF5 file, the ROOT files through uproot, FastJet in Python, the notebooks, `run_h5toROOT.py`                           | [Analysis environment](https://jhputschke.github.io/js-contrib/install/analysis-env/index.md)                                                                                     |
| **the analysis venv + ROOT** (conda) | the above plus PyROOT, RDataFrame, the C++ macros and FastJet in C++                                                          | [Analysis environment](https://jhputschke.github.io/js-contrib/install/analysis-env/index.md), and [ROOT and C++](https://jhputschke.github.io/js-contrib/analysis/root/index.md) |
| **the Mac wheel** (Apple Silicon)    | the same environment that runs X-SCAPE also analyses; on any other computer `pyjetscape[analysis]` installs the readers alone | [Mac (xscape wheel)](https://jhputschke.github.io/js-contrib/install/mac/index.md)                                                                                                |
| **the production container**         | re-hadronizing stored surfaces (`hadronize.py`: more oversamples, other iSS settings), which needs X-SCAPE                    | [Production container](https://jhputschke.github.io/js-contrib/install/container/index.md)                                                                                        |
| **an X-SCAPE source build**          | developers: the analyses with the tree's own readers and build                                                                | [Analysis environment](https://jhputschke.github.io/js-contrib/install/analysis-env/#an-x-scape-source-build)                                                                     |

**The analyses are in [js-analysis](https://github.com/jhputschke/js-analysis).** The analysis scripts and notebooks (everything under `analysis/`, `analysis_root/` and `rivet_ana/` on these pages) are in that repository: run them from a clone of it. Where the clone goes: for the analysis venv, it is the clone the venv was made from; for the container, cloned on the host into the folder mounted at `/work` (`/work/js-analysis`); for the Mac wheel, `~/xscape/js-analysis`; for a source build, any clone plus `source env/use_tree.sh <X-SCAPE tree>`. `~/js-analysis` on these pages stands for it. js-analysis needs js-contrib v1.9 or later. The production notebooks (`jet_wake.ipynb`, `oo_isr_overview.ipynb`, `pythonic/`) and the converters stay in js-contrib's examples: your `xscape-examples` copy, or `$(python -c 'from jetscape import paths; print(paths.examples_dir())')` in any setup.

The venv installs PyJetscape's pure-Python readers (jetscape.hadrons_h5, jetscape.particlize_h5, ...), h5py with `hdf5plugin` (the files are Blosc-compressed), uproot, awkward, scikit-hep `fastjet`, matplotlib and Jupyter, and it sets `MUSIC_EOS_TABLE` for converting energy density to temperature.

Always `import hdf5plugin`

The production files are compressed with Blosc-zstd. h5py reads them only after `import hdf5plugin`; without it every dataset read fails with `OSError: Can't synchronously read data`. The PyJetscape readers import it for you.

## 2. Get the files

- **Your own run:** the job writes everything into its output directory, one set of files per job (`<stem>.h5`, `<stem>_particlize.h5`, ...); `hadronize.py` adds the hadron files next to them. See [Au+Au jets](https://jhputschke.github.io/js-contrib/run/auau-jet/index.md), [O+O with ISR](https://jhputschke.github.io/js-contrib/run/oo-isr/index.md) and [Z+jet and other systems](https://jhputschke.github.io/js-contrib/run/zjet-other/index.md).
- **Shared productions:** campaigns are published on the OSDF under `osdf:///fno4hic`, public to read. `js_osdf.py` downloads a whole campaign or only the kind of file an analysis needs (`--what h5` for the hadron analyses, `--what root`, `--what pair`), and small files can be read in place without downloading. See [Data on the OSDF](https://jhputschke.github.io/js-contrib/run/osdf/index.md).

## 3. A first analysis

The charged-hadron pT spectrum of the background events of a whole campaign, at `$|\eta| < 0.5$`, each event averaged over its oversamples:

```python
import numpy as np
import matplotlib.pyplot as plt
from jetscape.hadrons_h5 import HadronFileReader

edges = np.linspace(0, 4, 41)                                  # pT bins [GeV]
with HadronFileReader("/path/to/campaign") as r:               # the production files in there
    print(r.n_files, "files,", r.n_events, "events, tags", r.tags())
    mid = lambda ev, info: ev.charged & (np.abs(ev.eta) < 0.5)   # charged, |eta| < 0.5
    dn, err = r.hist("bulk_bg", "pt", edges, mask=mid, per_event=False)

pt, w = 0.5 * (edges[1:] + edges[:-1]), np.diff(edges)
plt.errorbar(pt, dn / w, err / w, fmt="o")                     # per event: d^2N/dpT deta
plt.yscale("log"); plt.xlabel(r"$p_T$ [GeV]"); plt.ylabel(r"$dN_{ch}/dp_T\,d\eta$")
plt.savefig("pt_spectrum.png")
```

`hist` returns, per bin, the count per event (each event first averaged over its own oversamples, then over the events) and its error. Replace `"bulk_bg"` with `"bulk_jet"` for the events with the jet's wake, `"jet_frag"` for the jet's own hadrons, or `"extra_frag"` for the fragments of the event's other hard scatterings (productions with `--extra-hard`). [Hadrons](https://jhputschke.github.io/js-contrib/analysis/hadrons/index.md) explains all of it.

## 4. The pages of this section

| page                                                                                                  | what you learn                                                                                                                                                                  |
| ----------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [What a production writes](https://jhputschke.github.io/js-contrib/analysis/files/index.md)           | every file, its layout, what an "event" is, the settings to check before combining files, `h5_inspect.py`                                                                       |
| [Hadrons](https://jhputschke.github.io/js-contrib/analysis/hadrons/index.md)                          | HadronFileReader for a campaign, single events, cross sections of pT̂ windows, the lower-level readers, bad runs, HadronArray                                                    |
| [Jets with FastJet](https://jhputschke.github.io/js-contrib/analysis/jets/index.md)                   | the jet conventions, the classic and the awkward interface, areas and ρ subtraction, embedding, and the Z+jet, Z+hadron and dijet Δη analyses as worked examples                |
| [Hydro and hadrons together](https://jhputschke.github.io/js-contrib/analysis/hydro-hadrons/index.md) | the background/jet hydro pair, the wake in the fluid and in hadrons, matching hadron files to pair events, `jet_wake.ipynb`, and hadrons from the stored hydro history          |
| [O+O](https://jhputschke.github.io/js-contrib/analysis/oo/index.md)                                   | the O+O event record, cross-section and Ncoll weights, multiplicity, centrality, flow from oversamples, jets                                                                    |
| [Au+Au RAA at RHIC](https://jhputschke.github.io/js-contrib/analysis/auau-rhic/index.md)              | the one-stage validation of the jet chain with JETSCAPE's AA22 settings against STAR, PHENIX and JETSCAPE's published curve: the samples, the notebook and its figures          |
| [Bulk and flow](https://jhputschke.github.io/js-contrib/analysis/bulk/index.md)                       | Nch, [pT] and its fluctuation, vₙ{2} with an η gap, per N_coll class, and the paired difference to the background: what the extra hard scatterings and the wakes do to the bulk |
| [ROOT and C++](https://jhputschke.github.io/js-contrib/analysis/root/index.md)                        | `run_h5toROOT.py`, uproot, RDataFrame, `HadronFileReader.h`, FastJet in C++, the ROOT Z+jet map steps                                                                           |
| [Notebooks](https://jhputschke.github.io/js-contrib/analysis/notebooks/index.md)                      | every analysis notebook, its input, its environment                                                                                                                             |
| [Writing an analysis](https://jhputschke.github.io/js-contrib/analysis/writing/index.md)              | your own script from the readers' building blocks: `read_units`, `jetscape.kinematics`, `jets`, `stitching`; a charged-hadron RAA in 60 lines                                   |
| [The wake in 2+1D](https://jhputschke.github.io/js-contrib/analysis/wake-2d/index.md)                 | the 2+1D wake approximation against the same events in 3+1D hydro                                                                                                               |

## Next steps

- New to the files: read [What a production writes](https://jhputschke.github.io/js-contrib/analysis/files/index.md) first; the statistics of oversamples matter for every result.
- Want hadron observables right away: [Hadrons](https://jhputschke.github.io/js-contrib/analysis/hadrons/index.md).
- Every class and method of the readers, with examples: [Python API → Analyse the files](https://jhputschke.github.io/js-contrib/python/api/analyse/index.md).
- The physics behind the two legs, the liquefier and the wake: [The physics](https://jhputschke.github.io/js-contrib/about/physics/index.md).
