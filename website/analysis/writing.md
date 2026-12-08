# Writing an analysis

js-contrib's `jetscape` package has the building blocks the analyses of
[js-analysis](https://github.com/jhputschke/js-analysis) are made of: reading the hadrons at a
decay level, their kinematics, jets with the medium's holes subtracted, and the weights and
errors of a production in pT&#770; windows. With them, an analysis of your own is a short
script; the one below computes a charged-hadron R<sub>AA</sub> in about 60 lines. They are in
the analysis venv, the Mac wheel, the production container and a source build alike
([Analysis environment](../install/analysis-env.md)), from js-contrib v1.9 on.

| what | where | for |
|---|---|---|
| the hadrons of a file's events at a decay level | [`hadrons_h5.read_units`][jetscape.hadrons_h5.read_units], [`unit_momenta`][jetscape.hadrons_h5.unit_momenta], [`decay_level_for`][jetscape.hadrons_h5.decay_level_for], [`CHARGED_ABS`][jetscape.hadrons_h5.CHARGED_ABS] | arrays straight from an open file: momenta, species, status, the oversample layout; the same decays as every reader and the HepMC3 converter |
| the fragmentations of an event | [`samples_of`][jetscape.hadrons_h5.samples_of], [`rows_to_samples`][jetscape.hadrons_h5.rows_to_samples], [`mean_over_samples`][jetscape.hadrons_h5.mean_over_samples] | `--n-frag`: analyse each fragmentation as a sub-event, average them into the event |
| kinematics | [`jetscape.kinematics`][jetscape.kinematics]: `pt_eta_phi`, `delta_phi`, `wrap_dphi`, `hist_per_event` | pT, η, φ of momentum rows; per-event histograms |
| jets | [`jetscape.jets`][jetscape.jets]: `antikt`, `subtract_negatives`, `has_leading_track`, `negative_partons`, `hard_partons`, `jet_flavour` | anti-k<sub>T</sub> per event (FastJet), the holes subtracted in the cone, the leading-track cut, quark or gluon jets |
| pT&#770; windows and errors | [`jetscape.stitching`][jetscape.stitching]: `pooled_window_sigma`, `stitch_pieces`, `error_groups`, `grouped_sum` | each window's cross section over many files, the event weights σ<sub>k</sub>/N<sub>k</sub> (also for overlapping windows), sums with errors per event and per reused medium |
| events with their record | [`HadronFileReader`][jetscape.hadrons_h5.HadronFileReader] ([Hadrons](hadrons.md)) | event by event, with the event record (N<sub>coll</sub>, the windows, the Z), histograms with per-event statistics |
| the analyses' own conventions | js-analysis [`analysis/common`](https://github.com/jhputschke/js-analysis/tree/main/analysis/common): `decay` (the `--decay-to` option for a script and its worker processes), `stitch_rule` (the minimum-entries stitching rule, spectra), `hstat` (weighted statistics, R<sub>AA</sub> and R<sub>CP</sub> of classes) | scripts that behave like the ones in js-analysis |

The analyses of js-analysis are built from the same pieces: `AuAu-RHIC/auau_raa.py`,
`PbPb-LHC/pbpb_raa.py` and `OO-RHIC/oo_analysis_rhic.py` are longer versions of the script
below, with more observables, jets and centrality classes.

## A charged-hadron R<sub>AA</sub>

The jet_frag files of a medium production (one hard scattering per event) and of its p+p
reference, in pT&#770; windows. Each event weighs σ<sub>k</sub>/N<sub>k</sub>, its window's
cross section over the window's events, so R<sub>AA</sub>(p<sub>T</sub>) = Σ<sub>AA</sub> w
dN/dp<sub>T</sub> / Σ<sub>pp</sub> w dN/dp<sub>T</sub>. The medium's holes come as hadrons with
`pstat` &lt; 0 (Colorless's negative pass) and count negative. With `--n-frag`, every
fragmentation of an event is a sample: histogrammed alone, then averaged into its event, so that
the errors stay per event.

```python
"""Charged-hadron R_AA from the jet_frag files of a medium and a p+p (vacuum) production:
    python hadron_raa.py 'AA/*_hadrons_jet_frag.h5' 'PP/*_hadrons_jet_frag.h5'"""
import glob
import sys

import h5py
import hdf5plugin  # noqa: F401  (the files are Blosc-compressed)
import numpy as np

from jetscape import hadrons_h5 as H, kinematics as K, stitching as S

EDGES = np.array([5, 6, 7, 8, 10, 12, 15, 20, 25.0])            # charged-hadron pT [GeV]


def one_file(path):
    """Per event: the pTHat window, pTHat and the charged-hadron histogram (|eta| < 1)."""
    with h5py.File(path) as f:
        n = int(f.attrs["nunits_written"])
        windows = [tuple(map(float, w)) for w in np.asarray(f.attrs["pthat_bins"]).reshape(-1, 2)]
        sigma = np.asarray(f.attrs["pthat_bin_sigma_gen"], float)
        n_acc = np.asarray(f.attrs["pthat_bin_n_accepted"], float)
        win = f["units/pthat_bin"][:n].astype(int)
        pthat = f["units/pthat"][:n].astype(float)
        # the |y| < 1 parton cut: applied in the medium's jobs, here for p+p
        cut_in_job = "parton_ymax" in f.attrs
        ylead, ysub = f["units/parton_y_lead"][:n], f["units/parton_y_sub"][:n]
        r = H.read_units(f, n)                       # at the default decay level ("auto")
    keep = np.ones(n, bool) if cut_in_job else (np.abs(ylead) < 1) | (np.abs(ysub) < 1)
    # every fragmentation (--n-frag) is a sample: histogram per sample, average per event
    _, n_samp, unit_of, per_sample, sample, _ = H.samples_of(r["sample_offsets"], r["unit_offsets"], n)
    pt, eta, _ = K.pt_eta_phi(r["p"])
    sign = np.where(r["pstat"] < 0, -1.0, 1.0)       # the medium's holes count negative
    m = np.isin(np.abs(r["pid"]), H.CHARGED_ABS) & (np.abs(eta) < 1.0)
    rows = K.hist_per_event(sample[m], pt[m], EDGES, n_samp, sign[m])
    rows = H.mean_over_samples(rows, unit_of, per_sample, n) * keep[:, None]
    return (windows, sigma, n_acc), win, pthat, rows


def spectrum(pattern):
    """The cross-section weighted yield and its error, over all files of a glob."""
    res = [one_file(p) for p in sorted(glob.glob(pattern))]
    windows, sigma, index = S.pooled_window_sigma([r[0] for r in res])
    win = np.concatenate([g[r[1]] for r, g in zip(res, index)])
    pthat = np.concatenate([r[2] for r in res])
    rows = np.concatenate([r[3] for r in res])
    w = S.stitch_pieces(windows, win, pthat, sigma)[0]    # sigma_k / N_k per event
    groups, n_groups = S.error_groups(np.arange(len(w))[:, None])   # one event, one group
    total, err, _ = S.grouped_sum(w[:, None] * rows, groups, n_groups)
    return total, err


aa, e_aa = spectrum(sys.argv[1])
pp, e_pp = spectrum(sys.argv[2])
with np.errstate(divide="ignore", invalid="ignore"):
    raa = np.where(pp > 0, aa / pp, np.nan)
    err = np.where((aa > 0) & (pp > 0), raa * np.hypot(e_aa / aa, e_pp / pp), np.nan)
for lo, hi, r, e in zip(EDGES[:-1], EDGES[1:], raa, err):
    print(f"{lo:5.1f}-{hi:5.1f} GeV   R_AA = {r:.3f} +- {e:.3f}")
```

On the Au+Au validation's quick test (`AuAu-RHIC/run_validation.sh quick`: one job of 20
Au+Au events and 100 p+p events) it gives `auau_raa.py`'s charged-hadron R<sub>AA</sub> (key
`had`) value for value; with so few events the values themselves mean nothing. For physics,
run it on [run 1 of the validation](auau-rhic.md) or the files on the [OSDF](../run/osdf.md).

**Events that share a medium.** With hydro reuse (`--reuse N`) the events of one medium are not
independent: give them one error group, and the error comes from their summed contributions.
`error_groups` takes one key row per event, for example (file, event // N):

```python
groups, n_groups = S.error_groups(np.stack([file_index, event // reuse], axis=1))
total, err_group, err_event = S.grouped_sum(w[:, None] * rows, groups, n_groups)
```

## Jets with the holes subtracted

Anti-k<sub>T</sub> jets of the positive (charged) hadrons, each sample on its own; then the
holes' hadrons inside the cone are subtracted from the jet's transverse momentum, as JETSCAPE
does (arXiv:2204.01163, eq. 28):

```python
from jetscape import jets as J

pt, eta, phi = K.pt_eta_phi(p)
ch = np.isin(np.abs(pid), H.CHARGED_ABS) & (pt > 0.2) & (np.abs(eta) < 1.0)
pos, neg = ch & (pstat >= 0), ch & (pstat < 0)                 # hadrons, and the holes' hadrons
je, jpt, jeta, jphi, jx, jy = J.antikt(p[pos], sample[pos], n_samp, 0.4, ptmin=5.0, full=True)
holes = np.column_stack([sample[neg], p[neg]])                   # rows (sample, E, px, py, pz)
jpt_sub = J.subtract_negatives(je, jeta, jphi, jx, jy, holes, 0.4)
lead = J.has_leading_track(je, jeta, jphi, sample[pos], pt[pos], eta[pos], phi[pos], 0.4, 5.0)
```

`antikt` returns per jet its sample (here: the event's fragmentation), p<sub>T</sub>, η, φ and,
with `full=True`, p<sub>x</sub> and p<sub>y</sub>. A file with the medium's holes as partons
instead (the chain with initial-state radiation) gives them with
[`negative_partons`][jetscape.jets.negative_partons]; for charged jets scale them with
`CHARGED_FRAC`. [`hard_partons`][jetscape.jets.hard_partons]
and [`jet_flavour`][jetscape.jets.jet_flavour] tag quark and gluon jets by the nearest hard
parton. FastJet's areas and background subtraction: [Jets with FastJet](jets.md).

## A script like the ones in js-analysis

The scripts of js-analysis read at a decay level chosen with `--decay-to`, also in their worker
processes, and keep their outputs out of the way of the data. With js-analysis's
`analysis/common` on the path:

```python
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, "/path/to/js-analysis/analysis")          # common/, as the scripts do
from common import decay as D                                # --decay-to and the workers


def one_file(path):
    import h5py
    import hdf5plugin  # noqa: F401
    with h5py.File(path) as f:
        r = D.read_hadrons(f, int(f.attrs["nunits_written"]))   # at the level of --decay-to
    return len(r["pid"])


if __name__ == "__main__":                                   # the workers import this file
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("-j", type=int, default=4)
    D.add_decay_to_option(ap)
    a = ap.parse_args()
    D.set_decay_to(a)
    with ProcessPoolExecutor(max_workers=a.j, **D.pool_kwargs(a.files)) as ex:
        print(sum(ex.map(one_file, a.files)), "hadrons")
```

`common.stitch_rule` adds the minimum-entries rule of the R<sub>AA</sub> analyses (a window
enters a bin only where the reference has enough raw entries there) and their spectra with both
errors; `common.hstat` the weighted counts, profiles, class fractions, R<sub>AA</sub> and
R<sub>CP</sub> of centrality classes the O+O analysis uses. Both are documented in their
modules.

## Where to go from here

- The functions' arguments and return values: the [Python API](../python/api/analyse.md#the-analyses-building-blocks).
- Event-level reading, histograms with per-event statistics and pT&#770; windows with
  `HadronFileReader`: [Hadrons](hadrons.md).
- The full analyses, their inputs and results: [Au+Au R<sub>AA</sub>](auau-rhic.md),
  [O+O](oo.md), [Bulk and flow](bulk.md), the [notebooks](notebooks.md), and js-analysis's
  [README](https://github.com/jhputschke/js-analysis#readme).
