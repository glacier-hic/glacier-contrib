# Notebooks

!!! warning "Work in progress"
    The analysis scripts and notebooks on this page are work in progress and need further
    vetting; they are meant mainly as examples of how to use the simulation outputs. See the
    [note on the analysis section](index.md).

Every notebook sits next to the code or the production it belongs to; this page is the index.
Those under `analysis/` and `analysis_root/` are in [js-analysis](https://github.com/jhputschke/js-analysis)
(run them from your clone); those under `prod_*/`, `pythonic/` and the validation studies are
js-contrib's examples (in the container and the Mac wheel, your `xscape-examples` copy).
Each one reads its inputs from environment variables, listed in its first code cell; set them
(most have no usable default, and the notebook stops with the variable's name), so the same
notebook runs on your own run or on a downloaded campaign. Most are committed with their outputs, so they can be read on GitHub before running
anything.

## Running a notebook

Set the notebook's variables, then open it in Jupyter or run it headless:

```bash
source ~/.venvs/js_analysis/bin/activate                  # the analysis venv
cd ~/js-analysis                                          # your clone of js-analysis
HADRON_DIR=/path/to/campaign jupyter lab analysis/tutorials/hadron_distributions.ipynb
HADRON_DIR=/path/to/campaign jupyter nbconvert --to notebook --execute --inplace \
    analysis/tutorials/hadron_distributions.ipynb
```

**The decay level** (after v1.7): the tutorials `hadron_distributions.ipynb`,
`jet_fastjet.ipynb` and `jet_fastjet_awkward.ipynb` read `DECAY_TO` (default `auto`: base-level
files decayed to `standard`; `stored`, `pi0_stable`, pids or per file type, as `--decay-to`):
`DECAY_TO=stored HADRON_DIR=... jupyter lab ...`. See [Analyse](index.md), the box at the top.

The notebooks name the kernel they were saved with; in the venv choose `Python 3 (ipykernel)`, or
the kernel registered with `setup_analysis_env.sh --kernel NAME` (for VS Code or another
JupyterLab). On the Mac, the xscape environment runs them too, from your clone of js-analysis
([Analysis environment](../install/analysis-env.md#the-mac-wheel)); from 0.2.0 it has pelicanfs, so the notebooks that
read from the OSDF need nothing extra.

**Environments** in the tables: *venv* = the [analysis environment](../install/analysis-env.md)
(no X-SCAPE, no ROOT); *venv + ROOT* = the same with ROOT ≥ 6.34 ([ROOT and C++](root.md#1-set-up));
*X-SCAPE* = an environment that runs X-SCAPE: the [production container](../install/container.md),
the [Mac wheel](../install/mac.md) or a [source build](../install/source.md).

## Reading the files: tutorials

| notebook | what it shows | input | environment |
|---|---|---|---|
| [`analysis/tutorials/hadron_distributions.ipynb`](https://github.com/jhputschke/js-analysis/blob/main/analysis/tutorials/hadron_distributions.ipynb) | η, φ, pT of background, background + wake, jet fragments and the wake, in the lab and relative to the jet; checks how the oversamples were drawn | `HADRON_DIR` (hadron files of `hadronize.py` or of hadrons-only jobs), `MAX_EVENTS`, `PAIRED` (`auto`, `1`, `0`) | venv |
| [`analysis/tutorials/jet_fastjet.ipynb`](https://github.com/jhputschke/js-analysis/blob/main/analysis/tutorials/jet_fastjet.ipynb) | FastJet's classic interface: jet spectrum and fragmentation function of the jet hadrons, jet areas, ρ from kT jets, random cones, the ρA-subtracted spectrum, embedding δpT | `HADRON_DIR`, `MAX_EVENTS`, `MAX_OVERSAMPLES`, `PARTICLES` (`charged`, `full`) | venv |
| [`analysis/tutorials/jet_fastjet_awkward.ipynb`](https://github.com/jhputschke/js-analysis/blob/main/analysis/tutorials/jet_fastjet_awkward.ipynb) | the same with the array interface, every sample clustered in one call; exclusive jets, SoftDrop, Lund planes, energy correlators, N-subjettiness; areas with hand-made ghosts | as above | venv |

## Hydro and the wake

| notebook | what it shows | input | environment |
|---|---|---|---|
| [`prod_AuAu_0_10_jet/jet_wake.ipynb`](https://github.com/jhputschke/js-contrib/blob/main/contribs/PyJetscape/example/prod_AuAu_0_10_jet/jet_wake.ipynb) | one pair from the energy density through the deposit and freeze-out to hadrons, and the jet energy balance ([walk-through](hydro-hadrons.md#5-one-event-end-to-end-jet_wakeipynb)) | `WAKE_H5`: a pair file, with its particlize and hadron files next to it; `MUSIC_EOS_TABLE` | venv |
| [`analysis/wake_observables.ipynb`](https://github.com/jhputschke/js-analysis/blob/main/analysis/wake_observables.ipynb) | jet energy loss and the wake at parton and hydro level over a campaign | `WAKE_OBS`: `wake_observables.h5` of `wake_observables.py` | venv |
| [`analysis/wake_hadrons.ipynb`](https://github.com/jhputschke/js-analysis/blob/main/analysis/wake_hadrons.ipynb) | the same at hadron level: jet frame, ΔR profiles, identified spectra, energy balance | `WAKE_HAD`: `wake_hadrons.h5` of `wake_hadrons.py`, and `WAKE_OBS` | venv |
| [`hydro_hist_vs_surface/hydro_hist_vs_surface.ipynb`](https://github.com/jhputschke/js-contrib/blob/main/contribs/PyJetscape/example/hydro_hist_vs_surface/hydro_hist_vs_surface.ipynb) | hadrons from a surface found in the stored hydro history against MUSIC's full surface: yields, ⟨pT⟩, v_n, the wake, corrections ([summary](hydro-hadrons.md#6-hadrons-from-the-stored-hydro-history)) | `HVS_SUMMARY`: the study's `summary.npz` | venv (the study itself: X-SCAPE) |
| [`prod_AuAu_0_10/check_output.ipynb`](https://github.com/jhputschke/js-contrib/blob/main/contribs/PyJetscape/example/prod_AuAu_0_10/check_output.ipynb) | hydro-only files: a sanity scan (finite, e ≥ 0, \|v\| < 1), e and flow against τ, freeze-out times | `PROD_H5_GLOB` | venv |

## Z+jet

| notebook | what it shows | input | environment |
|---|---|---|---|
| [`analysis/zjet/zjet_wake.ipynb`](https://github.com/jhputschke/js-analysis/blob/main/analysis/zjet/zjet_wake.ipynb) | the Z–hadron wake (paired truth) in Δφ and Δη, Pb+Pb − pp, the wake against pT,Z, one event's hydro wake and movie frames | `ZJET_HADRONS` (directory or glob), optional `ZJET_VACUUM`, `ZJET_PAIR`, `ZJET_PAIR_EVENT`, `ZJET_MOVIE` | venv |

The campaign analyses themselves are scripts, not notebooks: [Jets with FastJet](jets.md#7-worked-examples-the-zjet-campaign-analyses).

## Extra hard scatterings and the bulk

| notebook | what it shows | input | environment |
|---|---|---|---|
| [`analysis/bulk/extra_hard_bulk_jets.ipynb`](https://github.com/jhputschke/js-analysis/blob/main/analysis/bulk/extra_hard_bulk_jets.ipynb) | a minimum-bias extras campaign: the number of extras against the Poisson expectation, their p̂T and initiators; η, φ, φ − Ψ₂ and pT of bulk, bulk + wakes and bulk + extras; unsubtracted R = 0.4 jets; ratios with jackknife errors over the hydro backgrounds; v₂(p_T) against ALICE v₂{2, \|Δη\| > 1} and CMS v₂{SP} | `../runs/pbpb_extra_hard/data/extra_hard_hists.npz` of `extra_hard_hists.py` ([Bulk and flow](bulk.md#6-histograms-and-jets-of-a-minimum-bias-campaign)); the HEPData of `get_hepdata.sh` | venv |
| [`analysis/bulk/extra_hard_bulk_jets_hist.ipynb`](https://github.com/jhputschke/js-analysis/blob/main/analysis/bulk/extra_hard_bulk_jets_hist.ipynb) | the same with `hist` + mplhep: a jackknife `block` axis, rebinning, `hist.loc`, a `Mean` profile; writes the results as `Hist` objects | as above | venv |

Nch, [pT] and vₙ2 per class are a script, `bulk_obs.py`: [Bulk and flow](bulk.md).

## O+O

| notebook | what it shows | input | environment |
|---|---|---|---|
| [`prod_OO_isr/oo_isr_overview.ipynb`](https://github.com/jhputschke/js-contrib/blob/main/contribs/PyJetscape/example/prod_OO_isr/oo_isr_overview.ipynb) | one job: the medium at three τ with the freeze-out contour and the hard scattering; η, φ, pT and Δφ to the leading parton of bulk and jet hadrons | `OO_STEM`; `XSCAPE_BUILD` for the EoS | venv |
| [`prod_OO_isr/hard_sub_compare/hard_sub_compare.ipynb`](https://github.com/jhputschke/js-contrib/blob/main/contribs/PyJetscape/example/prod_OO_isr/hard_sub_compare/hard_sub_compare.ipynb) | two campaigns with and without the hard-momentum subtraction: the centrality bias of a multiplicity estimator, dN/dη, dE/dη and spectra, per window; N_coll-weighted | `HSC_DIR` (the output of `run_compare.sh`) | venv |
| [`pythonic/oo_analysis.ipynb`](https://github.com/jhputschke/js-contrib/blob/main/contribs/PyJetscape/example/pythonic/oo_analysis.ipynb) | the O+O hadron files of a public test run, streamed from the OSDF: the job, the event record, nested awkward views, spectra, jets with FastJet | the OSDF (`osdf:///fno4hic/test/OO_test`), or `OO_DIR` for downloaded files | venv (with `pelicanfs`), or the Mac wheel: nothing extra from 0.2.0 |
| [`pythonic/oo_workflow.ipynb`](https://github.com/jhputschke/js-contrib/blob/main/contribs/PyJetscape/example/pythonic/oo_workflow.ipynb) | three O+O events through the full chain with the Pythonic interface, the hadron files written and read back, awkward views, FastJet on every oversample in one call, a jet embedded in the bulk | runs X-SCAPE; writes `OO_OUT` (default `out_oo`) | X-SCAPE |

More on the Pythonic notebooks: [The Pythonic interface](../python/pythonic.md).

## Au+Au R<sub>AA</sub> at RHIC

| notebook | what it shows | input | environment |
|---|---|---|---|
| [`analysis/AuAu-RHIC/auau_validation.ipynb`](https://github.com/jhputschke/js-analysis/blob/main/analysis/AuAu-RHIC/auau_validation.ipynb) | the one-stage Au+Au 200 GeV validation: hadron and charged-jet R<sub>AA</sub> against PHENIX, STAR and JETSCAPE's published curve, the p+p reference against the p+p data and Pythia 8 ([the page](auau-rhic.md)); tracked with its outputs | the tracked `results/*.json` (no event files needed); to redo them `AUAU_RUN1`, `PP19_ROOT`, `PYTHIA_REFS` | venv |

## Wake approx. in 2+1D

| notebook | what it shows | input | environment |
|---|---|---|---|
| [`liquefier_in_2d/liquefier_in_2d_results.ipynb`](https://github.com/jhputschke/js-contrib/blob/main/contribs/PyJetscape/example/liquefier_in_2d/liquefier_in_2d_results.ipynb) | the 2+1D wake approximation against the same events in 3+1D hydro: fluid moments, sigma_r, hadrons in Δφ and Δy, PythiaGun with the leading-jet axis, 20–30 % ([the page](wake-2d.md)); tracked with its outputs | the validation runs of `make_data.sh` (`L2D_OUT`) | `js_fno` (source build, after v1.7) |

## ROOT

| notebook | what it shows | input | environment |
|---|---|---|---|
| [`analysis_root/read_hadrons.ipynb`](https://github.com/jhputschke/js-analysis/blob/main/analysis_root/read_hadrons.ipynb) | `read_hadrons.C` one step per cell: the C++ reader by example, pT spectra and Δφ per source and for the wake, drawn | `HADRON_DIR` (a campaign converted by `run_h5toROOT.py`), `HADRON_OUT`, `MAX_SAMPLES` | venv + ROOT, ROOT's C++ kernel (`pip install metakernel`) |

## FastHydro

FastHydro's notebooks (`jet_wake`, `hadron_wake`, `bulk_vs_music`) are in
[`contribs/FastHydro/notebooks/`](https://github.com/jhputschke/js-contrib/tree/main/contribs/FastHydro/notebooks);
see [FastHydro](../python/fasthydro.md).

## Next steps

- Before running a notebook on a campaign, check its settings: [What a production writes](files.md#6-settings-to-check-before-combining-files).
- Get example data: [Data on the OSDF](../run/osdf.md).
