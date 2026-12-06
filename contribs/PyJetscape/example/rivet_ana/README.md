# rivet_ana: Rivet analyses of X-SCAPE HepMC3 files

This example shows how someone who has only the HepMC3 files analyses them with
[Rivet](https://rivet.hepforge.org): no X-SCAPE and no `jetscape` package, just Rivet. The files
come from a production's hadron files through
[`../prod_AuAu_0_10_jet/hadrons_to_hepmc3.py`](../prod_AuAu_0_10_jet/hadrons_to_hepmc3.py).

> [!WARNING]
> `XSCAPE_HEPMC_TEST` is an example that checks the files. It is not a vetted analysis.

| file | what |
|---|---|
| [`XSCAPE_HEPMC_TEST.cc`](XSCAPE_HEPMC_TEST.cc) | charged hadrons and anti-kT R = 0.4 jets at \|η\| < 1, the heavy-ion record, particles per status |
| [`XSCAPE_HEPMC_TEST.info`](XSCAPE_HEPMC_TEST.info) | its metadata; `Reentrant: true` is needed for `rivet-merge` (§5) |

## Decay history: which HepMC3 files have it

At present **only the files made with `hadrons_to_hepmc3.py`** (`jetscape.hepmc3_out`) carry
the full decay history. In those files every decayed hadron has status 2 (holes: 121), a decay
vertex and its daughters. Bulk and jet hadrons are decayed in the same way, when the files are
read, down to the level `--decay-to` sets.

The HepMC3 writers of the C++ X-SCAPE / JETSCAPE framework (`JetScapeWriterHepMC`, switched on
in a `runJetscape` XML) **do not have it yet**: their hadrons have no mother links.

## 1. Install Rivet in its own conda environment

Use a conda environment of its own, apart from the one X-SCAPE or `jetscape` runs in. Rivet
then sees only the HepMC3 files, as any user outside the project would, and its compilers and
libraries cannot clash with those of X-SCAPE, PyTorch or ROOT.

```bash
conda create -n rivet -c conda-forge --override-channels rivet yoda python=3.12
conda activate rivet
rivet --version            # tested: rivet v4.1.5, yoda 2.1.5 (linux-aarch64, GB10)
```

conda-forge has ready-built Rivet packages, so nothing is compiled. To see which builds exist for
your platform: `conda search -c conda-forge rivet`. Rivet's Docker images (`hepstore/rivet`)
also work.

## 2. Make the HepMC3 files

This step runs in an environment with `jetscape` and `pyhepmc`: the production container, or
the analysis environment plus `pip install pyhepmc`
([`utils/analysis_env/README.md`](../../../../utils/analysis_env/README.md)). The `rivet`
environment is not used here.

```bash
cd ../prod_AuAu_0_10_jet
python hadrons_to_hepmc3.py OUT/out --out auau.hepmc.gz --centrality 5      # Au+Au 0-10 %
python hadrons_to_hepmc3.py OUT/vacuum --out pp.hepmc.gz                     # p+p reference
python hadrons_to_hepmc3.py OUT/out --out test.hepmc --events 0:20           # a quick look
```

- **One HepMC3 event per physical event**: bulk sample 0 plus fragmentation sample 0, the pair
  that looks like one experimental event. Oversamples and further fragmentations are not
  written. They are not events, and Rivet would count them as events (errors too small).
  Analyses that use them stay with the h5 files and `jetscape.hadrons_h5`.
- **`--decay-to`** (default `standard`: stable at cτ > 10 mm, what most Rivet analyses expect)
  sets the decay level: `standard`, `base` (as stored), `pi0_stable`, `alice_primary`, or a list
  of pids that stay stable. Only `base` and `standard` are tested.
- **`--centrality PERCENT`** writes the campaign's centrality class into every event (5 for
  0–10 %). It is a label for the class, not a per-event measurement. Rivet reads it with
  `cent=RAW` (§4).
- **A name ending in `.gz`** writes the file gzipped. Rivet reads it as it is. Au+Au with the
  bulk out to |η| < 5.2 takes about 2.4 MB per event as plain text, 2.6 times less gzipped.
- **Several pT-hat windows** give one file per window (`auau_ptbin0.hepmc.gz`, ...), each with
  its own cross section; `--one-file` puts them all together.
- **No HepMC3 ROOT files.** pyhepmc writes ASCII only (HepMC3 v3, plain or compressed), and the
  conda-forge HepMC3 has no ROOT I/O. Use `.gz`.

What is in an event:

| | |
|---|---|
| beams | two particles with status 4: nuclei with pid 100ZZZAAA0 and their mass (p+p: protons); √s per nucleon pair from the files' `system` attribute, or `--beams Au,Au,200` |
| vertices | beams → a collision vertex → one hadronization vertex per source (bulk, jet, extra hard scatterings, holes), each with an incoming status-0 placeholder |
| status 1 / 2 | final / decayed hadrons; a decayed hadron has a decay vertex at its decay point (when the files store positions) |
| status 120 / 121 | hole hadrons, final / decayed, under the holes vertex |
| status 3 | hole partons (iColored: holes that were not hadronized), no end vertex |
| `js_status` | a particle attribute: the status stored in the h5 file, when it is not 0 or the HepMC3 status |
| weight | the event's weight (`units/event_weight`, else 1) |
| cross section | the pT-hat window's, in pb |
| heavy-ion record | impact parameter [fm] and N_coll when stored; the total N_part as the event attribute `js_npart` (HepMC3 only has the projectile / target split); centrality from `--centrality`; any other field is −1 |
| units | GeV, mm (positions converted from fm) |

## 3. Build and run the example

```bash
conda activate rivet
cd example/rivet_ana
rivet-build RivetXSCAPE.so XSCAPE_HEPMC_TEST.cc
export RIVET_ANALYSIS_PATH=$PWD
rivet -a XSCAPE_HEPMC_TEST auau.hepmc.gz -o auau.yoda
```

At the end the analysis prints the number of events, the sum of weights, the cross section, √s
and the particles per status per event. Au+Au 0–10 % with the bulk (|η| < 5.2): about 10,350
final hadrons, 2,990 decayed, 70 hole partons and 2 beams per event. Plot the histograms with
`rivet-mkhtml auau.yoda`.

## 4. Stock analyses and centrality

```bash
rivet -a BRAHMS_2004_I647076:cent=RAW auau.hepmc.gz -o brahms.yoda    # π, K spectra, 0-5 %
```

Rivet's heavy-ion analyses take the centrality from the option `cent`:

| `cent=` | centrality from |
|---|---|
| `RAW` | the generator's value in the heavy-ion record: here `--centrality` |
| `GEN` | the analysis's centrality observable, calibrated with a min-bias run of its calibration analysis (preloaded with `-p`) |
| `IMP` | the impact parameter, with the same min-bias calibration |
| `REF` | the experiment's calibration of the observable |

A campaign at fixed centrality has no min-bias sample to calibrate with, so use `cent=RAW`
together with a matching `--centrality` (for BRAHMS 0–5 %: a value below 5).

## 5. pT-hat windows: one run per file, then `rivet-merge`

```bash
rivet -a XSCAPE_HEPMC_TEST auau_ptbin0.hepmc.gz -o bin0.yoda
rivet -a XSCAPE_HEPMC_TEST auau_ptbin1.hepmc.gz -o bin1.yoda
rivet-merge bin0.yoda bin1.yoda -o merged.yoda        # different windows: no -e
```

- Without `-e`, `rivet-merge` treats the files as different processes: the cross sections add
  up, and each window enters with its own cross section. Check: the merged jet spectrum equals
  the sum of the two windows' spectra.
- Use **`-e`** only for statistically equivalent runs of the same window (several jobs).
- **`rivet-merge` silently drops every analysis whose `.info` lacks `Reentrant: true`**: it
  reruns `finalize()` on the merged histograms, which is only right when `finalize()` scales
  with `sumW()` and `crossSection()` alone. Many stock analyses are not marked;
  `--assume-reentrant` forces it, at your own risk.

## 6. Limits

- **Holes are not subtracted.** Rivet's projections (`FinalState`, `ChargedFinalState`, jets)
  take status 1 only, so hole hadrons (120) and hole partons (3) are left out, not subtracted.
  `XSCAPE_HEPMC_TEST` only counts them. Subtracting them (as JEWEL's constituent subtraction
  does) needs a projection of its own, which is planned.
- **Statistical errors** are Rivet's, one entry per physical event. With several jobs of the
  same window, merge them with `-e`.
- **p+p and jet-only files** have no heavy-ion record: `HepMCHeavyIon` warns and returns −1,
  which the example skips.

Tested on the GB10 (2026-12-06):

- the converted Au+Au (with bulk), p+p and two-window files
- BRAHMS_2004_I647076 with `cent=RAW`
- weights and cross sections
- `rivet-merge` of two pT-hat windows (merged = bin0 + bin1)
- gzipped files (identical histograms)
