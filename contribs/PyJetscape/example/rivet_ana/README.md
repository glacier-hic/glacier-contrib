# rivet_ana: Rivet analyses of X-SCAPE HepMC3 files

This example shows how someone who has only the HepMC3 files analyses them with
[Rivet](https://rivet.hepforge.org): no X-SCAPE and no `jetscape` package, just Rivet. The files
come from a production's hadron files through
[`../prod_AuAu_0_10_jet/hadrons_to_hepmc3.py`](../prod_AuAu_0_10_jet/hadrons_to_hepmc3.py).

To try it without a production: the Au+Au validation's run 1, its p+p reference PP19 and the
π⁰ example are public on the OSDF as HepMC3 files (1.3 GB, no login needed), with js-contrib's
OSDF tool (it makes its own Python environment, so the `rivet` environment stays as it is):

```bash
../../../../utils/remote_transfer/js_osdf.py download RHIC/AuAu200_eloss_validation_hepmc --to ~/data
```

The website's [Rivet analysis examples](https://jhputschke.github.io/js-contrib/rivet/rivet/#the-validations-hepmc3-files-on-the-osdf)
list the folders and run the R<sub>AA</sub> from them.

> [!WARNING]
> `XSCAPE_HEPMC_TEST` is an example that checks the files. `XSCAPE_AUAU_RAA` is the Au+Au
> validation's analysis in Rivet form (§7). Model results, not vetted.

| file | what |
|---|---|
| [`XSCAPE_HEPMC_TEST.cc`](XSCAPE_HEPMC_TEST.cc) | charged hadrons and anti-kT R = 0.4 jets at \|η\| < 1, the heavy-ion record, particles per status |
| [`XSCAPE_HEPMC_TEST.info`](XSCAPE_HEPMC_TEST.info) | its metadata; `Reentrant: true` is needed for `rivet-merge` (§5) |
| [`XSCAPE_AUAU_RAA.cc`](XSCAPE_AUAU_RAA.cc), [`.info`](XSCAPE_AUAU_RAA.info) | the R<sub>AA</sub> observables of the one-stage Au+Au validation (`analysis/AuAu-RHIC/auau_raa.py`) with JETSCAPE's hadron-level hole subtraction (§7) |
| [`merge_pthat_windows.py`](merge_pthat_windows.py) | combines the Rivet outputs of pT-hat windows, also from several campaigns (§5) |
| [`raa_from_yoda.py`](raa_from_yoda.py) | R<sub>AA</sub> from the Au+Au and p+p outputs, and a bin-by-bin comparison with `auau_raa.py` (§7) |
| [`XSCAPE_PI0_TRACE.cc`](XSCAPE_PI0_TRACE.cc), [`.info`](XSCAPE_PI0_TRACE.info) | traces π⁰ to their photons: the decay history in Rivet (§8) |
| [`compare_raa.ipynb`](compare_raa.ipynb) | figure: jet R<sub>AA</sub> from Rivet against `auau_raa.py` on the same files and the tracked validation, and the hole subtraction's effect (§7) |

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
- **Several pT-hat windows** give one file per window, named by the window
  (`auau_pthat7-9.hepmc.gz`, ...), each with its own cross section; `--one-file` puts them all
  together. Campaigns with different window sets give the same name to a shared window.
- **`--parton-ymax Y`** (with `--parton-y-mode any|leading|both`) writes only the events whose
  hardest partons pass the drivers' rapidity cut, and scales each window's cross section by the
  acceptance. Use it for files made without the cut, such as the p+p reference of the Au+Au
  validation (`--parton-ymax 1`); the Au+Au jobs apply it themselves.
- **`-j N`** writes the output files in parallel (one worker per file); **`--parts P`** splits
  every file into P files of consecutive events (`auau_pthat7-9_part0.hepmc.gz`, ...), to spread
  one window, or a campaign with one window, over the workers. The parts are equivalent runs of
  their window: `merge_pthat_windows.py` merges them with `-e`. The events are identical to a
  serial conversion (checked event by event).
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
rivet -a XSCAPE_HEPMC_TEST auau_pthat5-7.hepmc.gz -o auau_pthat5-7.yoda
rivet -a XSCAPE_HEPMC_TEST auau_pthat7-9.hepmc.gz -o auau_pthat7-9.yoda
rivet-merge auau_pthat5-7.yoda auau_pthat7-9.yoda -o merged.yoda   # different windows: no -e
```

Several campaigns (or jobs) with the same windows: keep the window in each YODA name and let
`merge_pthat_windows.py` do both steps: runs of one window with `-e` (their cross sections
averaged by events, as the readers combine the jobs' estimates), then the windows without:

```bash
python merge_pthat_windows.py merged.yoda a/*_pthat*.yoda b/*_pthat*.yoda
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

- **Stock analyses do not subtract holes.** Rivet's projections (`FinalState`,
  `ChargedFinalState`, jets) take status 1 only, so hole hadrons (120) and hole partons (3) are
  left out, not subtracted. `XSCAPE_HEPMC_TEST` only counts them. `XSCAPE_AUAU_RAA` subtracts
  the hole hadrons (Colorless's negative pass, §7): the validated route, and the one for physics
  now. Hole partons (status 3: iColored, whose holes are not hadronized) need a parton-level
  subtraction, JEWEL's approach for its status-3 thermal recoil partons (their four-momenta in
  the jet subtracted from it: arXiv:1707.01539, 4MomSub and GridSub; constituent subtraction in
  arXiv:2207.14814). An example is in progress: the hole partons and the copies of their colour partners are
  stored (`partons/`, `hadronization_input/`), and `analysis/OO-RHIC/oo_analysis_rhic.py`
  subtracts both (charged jets with a charged fraction of 2/3), but the converter writes only the
  holes as status 3 so far, not the partner copies, and `XSCAPE_AUAU_RAA` has no parton-level
  option yet.
- **Statistical errors** are Rivet's: every particle an independent entry, not the per-event
  (or per-medium, with hydro reuse) errors of `auau_raa.py`. The central values are the same.
- **p+p and jet-only files** have no heavy-ion record: `HepMCHeavyIon` warns and returns −1,
  which the example skips.

## 7. Au+Au R<sub>AA</sub> with the hole subtraction: `XSCAPE_AUAU_RAA`

The one-stage Au+Au validation ([`analysis/AuAu-RHIC`](../analysis/AuAu-RHIC/README.md),
`config/AuAu_JS_tune_AA22_3d.xml`: MATTER + LBT, Colorless with the holes hadronized in a
negative pass) as Rivet sees it. `XSCAPE_AUAU_RAA` has `auau_raa.py`'s observables, bins and cuts:
pions, charged hadrons, STAR's acceptances, charged jets R = 0.2–0.4 with and without the
leading-track cut, full jets R = 0.4. The holes are subtracted as in JETSCAPE (2204.01163
eq. 28): spectra are positive (status 1) minus hole (status 120) hadrons; jets are clustered from
the positive hadrons, and the holes within ΔR < R of the axis are subtracted from the jet's
transverse momentum. Every jet spectrum also comes without the subtraction (`_raw`).

```bash
# 1. HepMC3 files, one per pTHat window (jetscape environment). Hard event only: --no-bulk when
#    the jobs wrote bulk files; the p+p reference needs the parton cut the Au+Au jobs applied.
python ../prod_AuAu_0_10_jet/hadrons_to_hepmc3.py RUN1/a --out hepmc/run1_a/auau.hepmc.gz --no-bulk --centrality 5
python ../prod_AuAu_0_10_jet/hadrons_to_hepmc3.py PP19 --out hepmc/pp19/pp.hepmc.gz --parton-ymax 1

# 2. Rivet per file, then merge the windows (rivet environment)
rivet-build RivetXSCAPEAuAu.so XSCAPE_AUAU_RAA.cc && export RIVET_ANALYSIS_PATH=$PWD
for f in hepmc/*/*.hepmc.gz; do
  rivet -q -a XSCAPE_AUAU_RAA "$f" -o "yoda/$(echo "$f" | tr / _ | sed 's/.hepmc.gz/.yoda/')"
done
python merge_pthat_windows.py auau.yoda yoda/hepmc_run1_*.yoda
python merge_pthat_windows.py pp.yoda yoda/hepmc_pp19_*.yoda

# 3. R_AA, optionally against a result of auau_raa.py
python raa_from_yoda.py auau.yoda pp.yoda --out raa.json --compare ../analysis/AuAu-RHIC/results/auau_raa_run1.json
```

**Checked against `auau_raa.py`** (GB10, 2026-12-06): run 1 (78,042 Au+Au events in three sets
with different window sets) and PP19 (288,000 p+p events, 243,758 in the parton cut; two sets),
converted, run through Rivet in 6.5 s (31 files, 16 at a time), merged. Against `auau_raa.py`
on the same files, every spectrum and every R<sub>AA</sub> agree to 2 × 10⁻⁴ or better (the
hadrons pass through HepMC3's text format; Au+Au, p+p and the ratio, with and without the hole
subtraction).

The tracked `results/auau_raa_run1.json` is from **10** Colorless fragmentations per event; the
HepMC3 files carry one (sample 0, §2). Against it the jets agree within about 1σ of the
one-fragmentation error (mean |ΔR<sub>AA</sub>|/σ 0.7–1.3); the hadron spectra scatter more
(1.1–1.9 on average, up to 6 for single pion bins), because a few high-weight events from the
low windows carry each hadron bin, which one fragmentation does not average out. For hadron
R<sub>AA</sub> use the h5 files with all fragmentations. The figure: [`compare_raa.ipynb`](compare_raa.ipynb), which runs on its own from
[`results/`](results/): the merged Rivet outputs (`auau_run1.yoda`, `pp19.yoda`), their R<sub>AA</sub>
(`raa_rivet_run1.json`), `auau_raa.py` on the same files (`auau_raa_samefiles.json`), and the
figure (`jet_raa_rivet_vs_auau_raa.png`). `python raa_from_yoda.py results/auau_run1.yoda
results/pp19.yoda --compare results/auau_raa_samefiles.json` redoes the check in the Rivet
environment.

## 8. Tracing a π⁰: `XSCAPE_PI0_TRACE` and STAR's π⁰ cross section

`XSCAPE_PI0_TRACE` counts, in STAR's window 0.8 < η < 2.0, the π⁰ that Rivet's `UnstableParticles`
returns, whether they decayed (status 2, with their photons as children) or are final (status 1),
the γγ mass of each decayed π⁰, and the final photons with a π⁰ mother. It also reconstructs π⁰
**blind**, as an experiment would: the mass of every pair of final photons (E > 1 GeV each, pair
p<sub>T</sub> > 5 GeV), without the record's links, and only afterwards checks with the links
which peak pairs come from one π⁰. Run it with the stock
`STAR_2014_I1253360` (π⁰ cross section in p+p at 200 GeV, 0.8 < η < 2.0, p<sub>T</sub> 5–16 GeV,
found with `UnstableParticles`):

```bash
rivet -a XSCAPE_PI0_TRACE pp/*.hepmc.gz -o trace.yoda          # counts in the log
for f in pp/*.hepmc.gz; do rivet -q -a STAR_2014_I1253360 "$f" -o "star_$(basename "$f" .hepmc.gz).yoda"; done
python merge_pthat_windows.py --assume-reentrant star.yoda star_pp_pthat*.yoda
```

Three versions of p+p at 200 GeV (PP19 settings, 8 windows 5–40 GeV; GB10, 2026-12-06):

| file | π⁰ in 0.8 < η < 2.0 per Rivet | final photons with a π⁰ mother | STAR π⁰ cross section |
|---|---|---|---|
| base level, `--decay-to standard` (64,000 events) | 116,533, all status 2; 115,122 → γγ, m<sub>γγ</sub> = 0.13498 GeV, every decay balanced | 225,101 of 240,841 | MC/data 0.9–2.7 (STAR's errors 40–145 %) |
| the same files, `--decay-to base` (π⁰ as stored) | found, as status 1 (no children) | none: no photons from π⁰ | the same as above |
| legacy PP19 (Pythia decayed the π⁰ in the job; 145,566 events) | **0** | **0** of 369,603 | **0** |

Blind photon-pair reconstruction (windows 14–23 GeV only):

| file | pairs in the π⁰ peak, 0.115–0.155 GeV | side band 0.20–0.24 GeV | peak pairs from one π⁰ |
|---|---|---|---|
| base level, `--decay-to standard` (16,000 events) | 774 | 66 | 727 (94 %), checked with the links |
| the same files, `--decay-to base` | **0** | 0 | (751 photons in all, none from a π⁰) |
| legacy PP19 (29,955 events) | 1,055 | 93 | cannot be checked: no mothers |

- **What matters is that the π⁰ is in the record.** Rivet 4.1.5's `UnstableParticles` also
  returns a final (status-1) π⁰, despite its header's comment, so for an analysis like STAR's a
  stored-stable π⁰ is enough. The legacy jet files have no π⁰ at all: Pythia decayed it and only
  the photons were written, without a mother. No status code can bring it back.
- **The photons need the decay.** With the π⁰ left stable there are no π⁰ photons: a π⁰
  reconstructed from photon pairs finds nothing, and photon and full-final-state analyses see a π⁰
  where the experiment sees two photons; Rivet cannot decay it. The legacy files have the photons,
  so the blind reconstruction works there, but nothing can be checked against the truth
  (efficiency, combinatorial background, feed-down). Decaying at read time with the history (`--decay-to standard`) serves both kinds of
  analysis from the same file.

Tested on the GB10 (2026-12-06):

- the converted Au+Au (with bulk), p+p and two-window files
- BRAHMS_2004_I647076 with `cent=RAW`
- weights and cross sections
- `rivet-merge` of two pT-hat windows (merged = bin0 + bin1)
- gzipped files (identical histograms)
- `XSCAPE_AUAU_RAA` on run 1 and PP19, against `auau_raa.py` (§7)
- `XSCAPE_PI0_TRACE` and `STAR_2014_I1253360` on base-level and legacy p+p (§8)
