# Writing an analysis

js-contrib's `jetscape` package has the building blocks the analyses of [js-analysis](https://github.com/jhputschke/js-analysis) are made of: reading the hadrons at a decay level, their kinematics, jets with the medium's holes subtracted, and the weights and errors of a production in pT̂ windows. With them, an analysis of your own is a short script; the one below computes a charged-hadron RAA in about 60 lines. They are in the analysis venv, the Mac wheel, the production container and a source build alike ([Analysis environment](https://jhputschke.github.io/js-contrib/install/analysis-env/index.md)), from js-contrib v1.9 on.

| what                                            | where                                                                                                                                                                                                                                                                                             | for                                                                                                                                                   |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| the hadrons of a file's events at a decay level | hadrons_h5.read_units, unit_momenta, decay_level_for, CHARGED_ABS                                                                                                                                                                                                                                 | arrays straight from an open file: momenta, species, status, the oversample layout; the same decays as every reader and the HepMC3 converter          |
| the fragmentations of an event                  | samples_of, rows_to_samples, mean_over_samples                                                                                                                                                                                                                                                    | `--n-frag`: analyse each fragmentation as a sub-event, average them into the event                                                                    |
| kinematics                                      | jetscape.kinematics: pt_eta_phi, delta_phi, wrap_dphi, hist_per_event                                                                                                                                                                                                                             | pT, η, φ of momentum rows; per-event histograms                                                                                                       |
| jets                                            | jetscape.jets: antikt, subtract_negatives, has_leading_track, negative_partons, hard_partons, jet_flavour                                                                                                                                                                                         | anti-kT per event (FastJet), the holes subtracted in the cone, the leading-track cut, quark or gluon jets                                             |
| pT̂ windows and errors                           | jetscape.stitching: pooled_window_sigma, stitch_pieces, error_groups, grouped_sum                                                                                                                                                                                                                 | each window's cross section over many files, the event weights σk/Nk (also for overlapping windows), sums with errors per event and per reused medium |
| events with their record                        | HadronFileReader ([Hadrons](https://jhputschke.github.io/js-contrib/analysis/hadrons/index.md))                                                                                                                                                                                                   | event by event, with the event record (Ncoll, the windows, the Z), histograms with per-event statistics                                               |
| the analyses' own conventions                   | js-analysis [`analysis/common`](https://github.com/jhputschke/js-analysis/tree/main/analysis/common): `decay` (the `--decay-to` option for a script and its worker processes), `stitch_rule` (the minimum-entries stitching rule, spectra), `hstat` (weighted statistics, RAA and RCP of classes) | scripts that behave like the ones in js-analysis                                                                                                      |

The analyses of js-analysis are built from the same pieces: `AuAu-RHIC/auau_raa.py`, `PbPb-LHC/pbpb_raa.py` and `OO-RHIC/oo_analysis_rhic.py` are longer versions of the script below, with more observables, jets and centrality classes.

## A charged-hadron RAA

The jet_frag files of a medium production (one hard scattering per event) and of its p+p reference, in pT̂ windows. Each event weighs σk/Nk, its window's cross section over the window's events, so RAA(pT) = ΣAA w dN/dpT / Σpp w dN/dpT. The medium's holes come as hadrons with `pstat` < 0 (Colorless's negative pass) and count negative. With `--n-frag`, every fragmentation of an event is a sample: histogrammed alone, then averaged into its event, so that the errors stay per event.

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

**The API it uses**, each with its arguments and return values: read_units, samples_of, mean_over_samples and CHARGED_ABS (reading, the fragmentations); pt_eta_phi, hist_per_event (kinematics, per-event histograms); pooled_window_sigma, stitch_pieces, error_groups, grouped_sum (the windows' cross sections, the event weights, the sums and their errors). All of them: [Python API, the analyses' building blocks](https://jhputschke.github.io/js-contrib/python/api/analyse/#the-analyses-building-blocks).

On the Au+Au validation's quick test (`AuAu-RHIC/run_validation.sh quick`: one job of 20 Au+Au events and 100 p+p events) it gives `auau_raa.py`'s charged-hadron RAA (key `had`) value for value; with so few events the values themselves mean nothing. For physics, run it on [run 1 of the validation](https://jhputschke.github.io/js-contrib/analysis/auau-rhic/index.md) or the files on the [OSDF](https://jhputschke.github.io/js-contrib/run/osdf/index.md).

**Events that share a medium.** With hydro reuse (`--reuse N`) the events of one medium are not independent: give them one error group, and the error comes from their summed contributions. `error_groups` takes one key row per event, for example (file, event // N):

```python
groups, n_groups = S.error_groups(np.stack([file_index, event // reuse], axis=1))
total, err_group, err_event = S.grouped_sum(w[:, None] * rows, groups, n_groups)
```

## Several fragmentations per event: the errors

With `--n-frag N` every event's partons are hadronized N times, and the jet file holds N samples per event. They are **not N events**: they share the hard scattering, the shower and the medium, and differ only in the hadronization. Counted as events of their own, they give the right values but errors that are too small. The independent unit is the event (with hydro reuse, the medium; above). So: histogram every fragmentation, average the N into their event with mean_over_samples, weight the event, and take the error from the spread over events with grouped_sum:

```python
import sys

import h5py
import hdf5plugin  # noqa: F401  (the files are Blosc-compressed)
import numpy as np

from jetscape import hadrons_h5 as H, kinematics as K, stitching as S

EDGES = np.array([2, 3, 4, 6, 8, 12, 20.0])                    # charged-hadron pT [GeV]
with h5py.File(sys.argv[1]) as f:                              # a jet_frag file made with --n-frag N
    n = int(f.attrs["nunits_written"])
    windows = [tuple(map(float, w)) for w in np.asarray(f.attrs["pthat_bins"]).reshape(-1, 2)]
    sigma = np.asarray(f.attrs["pthat_bin_sigma_gen"], float)
    n_acc = np.asarray(f.attrs["pthat_bin_n_accepted"], float)
    win, pthat = f["units/pthat_bin"][:n].astype(int), f["units/pthat"][:n].astype(float)
    r = H.read_units(f, n)                                     # every fragmentation of every event
windows, sigma, index = S.pooled_window_sigma([(windows, sigma, n_acc)])
w = S.stitch_pieces(windows, index[0][win], pthat, sigma)[0]   # sigma_k / N_k per event

frags, n_samp, unit_of, per_sample, sample, _ = H.samples_of(r["sample_offsets"], r["unit_offsets"], n)
pt, eta, _ = K.pt_eta_phi(r["p"])
sign = np.where(r["pstat"] < 0, -1.0, 1.0)                     # the medium's holes count negative
m = np.isin(np.abs(r["pid"]), H.CHARGED_ABS) & (np.abs(eta) < 1.0)
h_frag = K.hist_per_event(sample[m], pt[m], EDGES, n_samp, sign[m])   # one row per fragmentation

# right: the event is the independent unit; average its N fragmentations into one row,
# weight the event, and take the error from the spread over events
h_ev = H.mean_over_samples(h_frag, unit_of, per_sample, n)     # one row per event
g, ng = S.error_groups(np.arange(n)[:, None])                  # with --reuse: (file, event // reuse)
xs, err, _ = S.grouped_sum(w[:, None] * h_ev, g, ng)           # sigma per pT bin [mb], its error

# wrong: every fragmentation as an event of its own (weight w / N): the same values, too small errors
wf = (w / np.asarray(frags, float))[unit_of]
gf, ngf = S.error_groups(np.arange(n_samp)[:, None])
xs_f, err_f, _ = S.grouped_sum(wf[:, None] * h_frag, gf, ngf)

print(f"{n} events x {n_samp // n} fragmentations")
for lo, hi, x, e, ef in zip(EDGES[:-1], EDGES[1:], xs, err, err_f):
    print(f"{lo:4.0f}-{hi:2.0f} GeV  {x:.3e} mb  +- {e:.1e} (per event)   +- {ef:.1e} (per fragmentation: x{ef / e:.2f})")
```

On one file of the tutorials' p+p reference (`pp_ref`: 1,500 events with 10 fragmentations each, three p̂T windows) the two give the same cross sections, and the errors per fragmentation are 0.41 to 0.85 of the right ones, the smallest fraction at low pT:

```text
1500 events x 10 fragmentations
   2- 3 GeV  2.355e-03 mb  +- 1.1e-04 (per event)   +- 4.7e-05 (per fragmentation: x0.41)
   3- 4 GeV  1.126e-03 mb  +- 5.8e-05 (per event)   +- 2.7e-05 (per fragmentation: x0.48)
   4- 6 GeV  8.165e-04 mb  +- 4.4e-05 (per event)   +- 2.2e-05 (per fragmentation: x0.50)
   6- 8 GeV  2.418e-04 mb  +- 1.8e-05 (per event)   +- 1.1e-05 (per fragmentation: x0.61)
   8-12 GeV  1.170e-04 mb  +- 1.1e-05 (per event)   +- 7.3e-06 (per fragmentation: x0.67)
  12-20 GeV  1.471e-05 mb  +- 2.6e-06 (per event)   +- 2.2e-06 (per fragmentation: x0.85)
```

- **The same holds for everything per sample:** the bulk's oversamples (they share one fluid), and the jets of the next section, found in each fragmentation: histogram them per sample, then mean_over_samples before any sum or error. A sample without hadrons (Pythia could not hadronize it) is left out of its event's average.
- **More fragmentations** make the average per event smoother, not the error N times smaller: the error goes down only as far as the hadronization's share of the event-to-event spread.
- **With hydro reuse,** give the events of one medium one group (above): the averaging per event comes first, then the grouping.
- The RAA script above does exactly this. HadronFileReader's `hist` also averages the samples per event first; its error is compound-Poisson per event, not the spread over events ([Hadrons](https://jhputschke.github.io/js-contrib/analysis/hadrons/index.md)). `HadronFileReader.n_frag(e)` says how many fragmentations an event has.

## Jets with the holes subtracted

Anti-kT jets of the positive (charged) hadrons, each sample on its own; then the holes' hadrons inside the cone are subtracted from the jet's transverse momentum, as JETSCAPE does (arXiv:2204.01163, eq. 28):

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

`antikt` returns per jet its sample (here: the event's fragmentation), pT, η, φ and, with `full=True`, px and py. A file with the medium's holes as partons instead (the chain with initial-state radiation) gives them with negative_partons; for charged jets scale them with `CHARGED_FRAC`. hard_partons and jet_flavour tag quark and gluon jets by the nearest hard parton. FastJet's areas and background subtraction: [Jets with FastJet](https://jhputschke.github.io/js-contrib/analysis/jets/index.md).

## A script like the ones in js-analysis

The scripts of js-analysis read at a decay level chosen with `--decay-to`, also in their worker processes, and keep their outputs out of the way of the data. With js-analysis's `analysis/common` on the path:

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

`common.stitch_rule` adds the minimum-entries rule of the RAA analyses (a window enters a bin only where the reference has enough raw entries there) and their spectra with both errors; `common.hstat` the weighted counts, profiles, class fractions, RAA and RCP of centrality classes the O+O analysis uses. Both are documented in their modules.

## Where to go from here

- The functions' arguments and return values: the [Python API](https://jhputschke.github.io/js-contrib/python/api/analyse/#the-analyses-building-blocks).
- Event-level reading, histograms with per-event statistics and pT̂ windows with `HadronFileReader`: [Hadrons](https://jhputschke.github.io/js-contrib/analysis/hadrons/index.md).
- The full analyses, their inputs and results: [Au+Au RAA](https://jhputschke.github.io/js-contrib/analysis/auau-rhic/index.md), [O+O](https://jhputschke.github.io/js-contrib/analysis/oo/index.md), [Bulk and flow](https://jhputschke.github.io/js-contrib/analysis/bulk/index.md), the [notebooks](https://jhputschke.github.io/js-contrib/analysis/notebooks/index.md), and js-analysis's [README](https://github.com/jhputschke/js-analysis#readme).
