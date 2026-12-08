# Au+Au RAA at RHIC: the one-stage validation

Validation status

With JETSCAPE's published AA22 settings, this chain on our 3D medium (3dMCGlauber + 3D MUSIC) gives RAA of jets and hadrons in central Au+Au at 200 GeV close to JETSCAPE's published result and compatible with the STAR and PHENIX data ([details and limits](#why-the-two-stage-xmls-now-use-aa22)). The validation at the LHC (Pb+Pb) still has to be done. Model results, not vetted.

**Requires js-contrib 1.9 or later** for the analysis: it is in [js-analysis](https://github.com/jhputschke/js-analysis), which needs the v1.9 readers (release `v1.9`, its `cu*-v1.9` containers, the xscape 1.9 Mac wheel). The one-stage driver options and the configuration file exist from v1.6 on, with X-SCAPE `contrib` and the hadronization fixes; v1.5 and its images do not have them.

Energy-loss start time: `<Eloss><tStart>` decides after v1.6

From the release after v1.6 on, the `<Eloss><tStart>` of the user XML is the start of the medium interaction of MATTER, LBT and AdS/CFT, also with a hydro (as in JETSCAPE). Up to v1.6 X-SCAPE replaced it by MUSIC's τ0, 0.40 fm/c in this chain (the strings are deposited at 0.424 fm/c), so the results on this page started the energy loss there. The A+A XMLs now set AA22's (the hard tune's) 0.6 fm/c; the paper finds RAA insensitive to the start between 0.3 and 0.9 fm/c (its Fig. 9). `<Eloss><tStartFromHydro> 1` restores the old rule. MUSIC prints the start per event (`Energy loss start time = ... fm/c`), MATTER and LBT once at the start of the run, and the production files record it (`eloss_tstart`).

**Model results, not vetted.** Does X-SCAPE's jet chain, with JETSCAPE's published energy-loss settings and nothing tuned, give the measured RAA in central Au+Au collisions at 200 GeV on our 3D medium? This page shows the chain, how to run it, and its comparison with STAR, PHENIX and JETSCAPE's published calculation. Everything is in js-analysis's [`analysis/AuAu-RHIC`](https://github.com/jhputschke/js-analysis/tree/main/analysis/AuAu-RHIC) (README, scripts, the notebook with its figures and the result files); the driver and its XML are js-contrib's.

## The chain

|               | Au+Au (0–10 %)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      | p+p reference                                                                                              |
| ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| medium        | 3dMCGlauber + 3D MUSIC (GPU), b < 4.7 fm; one MUSIC event reused for 20 jets. Bulk: the **RHIC best fit** (MAP) of JETSCAPE's 3D Bayesian calibration of 3D Glauber + MUSIC + iSS + UrQMD ([arXiv:2601.17234](https://arxiv.org/abs/2601.17234), Table IV: η/s(T), ζ/s(T) and the hydro settings), with this project's string parameters, the **RHIC bulk tune** (`BG` 5.0, `shadowing_factor` 0.45, rapidity-loss nodes 1.6 / 2.15 / 2.15 / 2.15, variance 0.45); Tfo 150 MeV, no afterburner. Initial state: Shen and Schenke's 3D Monte Carlo Glauber with string deceleration ([arXiv:2203.04685](https://arxiv.org/abs/2203.04685)); [details](https://jhputschke.github.io/js-contrib/about/physics/index.md) | none                                                                                                       |
| hard process  | PythiaGun, 200 GeV, Pythia's ISR and MPI on, FSR off, p̂T windows from 5 GeV, a hard parton at                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | y                                                                                                          |
| energy loss   | JETSCAPE's **AA22** setting ([arXiv:2204.01163](https://arxiv.org/abs/2204.01163), Table II, Type 3): MATTER above Qsw = 2 GeV with q̂ = q̂HTLrun f(Q²) (`QhatParametrizationType` 5, `qhatA` 10, `qhatB` 100), αsfix 0.3, `vir_factor` 0.25, recoils; LBT below, αs 0.3; Tc 160 MeV                                                                                                                                                                                                                                                                                                                                                                                                                                  | MATTER in vacuum to Q0 = 1 GeV: JETSCAPE's **PP19** ([arXiv:1910.05481](https://arxiv.org/abs/1910.05481)) |
| hadronization | Colorless as released (close-pair shift on), π⁰, η and resonances decayed, weakly decaying strange hadrons not; the medium's holes hadronized in a negative pass and subtracted at hadron level (2204.01163 eq. 28)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 | the same                                                                                                   |
| driver        | `prod_AuAu_0_10_jet/run_prod_jet_single.py` (one hydro leg, no liquefier) with [`config/AuAu_JS_tune_AA22_3d.xml`](https://github.com/jhputschke/js-contrib/blob/main/contribs/PyJetscape/example/config/AuAu_JS_tune_AA22_3d.xml)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | `run_prod_vacuum.py` with `config/pp19_200.xml`                                                            |

`config/AuAu_JS_tune_AA22_3d.xml` holds all physics settings, so it can be used directly:

```bash
cd prod_AuAu_0_10_jet      # in your copy of the examples (xscape-examples; source build: contribs/PyJetscape/example)
python run_prod_jet_single.py --events 200 --seed 1 --reuse 20 --user-xml ../config/AuAu_JS_tune_AA22_3d.xml \
    --pthat-bins 5-7,7-9,9-11,11-14,14-18,18-23,23-30,30-40,40-55,55-80 \
    --parton-ymax 1 --parton-y-mode any --eta-max 1.5 --outdir OUT
```

The medium does not respond to the jet in this chain (JETSCAPE's recoil-and-hole picture); the driver's options (the bulk hadrons written by default, `--n-frag`, `--file-uuid`) are in [Au+Au jets in one stage](https://jhputschke.github.io/js-contrib/run/auau-one-stage/index.md).

## Running the validation

From `analysis/AuAu-RHIC` of your clone of [js-analysis](https://jhputschke.github.io/js-contrib/install/analysis-env/index.md) (`run_validation.sh` runs js-contrib's production drivers, so it needs an environment that runs X-SCAPE: the container, the Mac wheel or a source build):

```bash
./run_validation.sh --out /data/AuAu-RHIC_val quick                 # one small job of each part, half a minute
./run_validation.sh --out /data/AuAu-RHIC_val --n-frag 10 all       # run 1 (a, b, c) and PP19, 10 fragmentations per event
./run_validation.sh --out /data/AuAu-RHIC_val pythia                # the Pythia 8 references (CPU)
python fetch_data.py                                                # the p+p data tables (HEPData) -> data/
export AUAU_RUN1=/data/AuAu-RHIC_val/run1 PP19_ROOT=/data/AuAu-RHIC_val/pp19 PYTHIA_REFS=/data/AuAu-RHIC_val/pythia
python auau_raa.py -j 12                                            # -> results/auau_raa_run1.json
python pp_ref_check.py -j 6                                         # -> results/pp_ref_check.json
jupyter nbconvert --to notebook --execute auau_validation.ipynb --output-dir results --output auau_validation_executed.ipynb
```

- **The samples**: run 1 is 78,042 Au+Au events (three parts, about 3.2 h on one GB10 GPU with one fragmentation per event), PP19 288,000 p+p events (CPU). The validation runs the jobs without the bulk hadrons (`--no-bulk-hadrons`), as the stored samples were made; `--bulk` adds them.
- **The notebook** `auau_validation.ipynb` is tracked with its outputs and its result files (`results/`): it draws the figures below without any event file and runs the analysis scripts only when a result file is missing.
- **The 1M 2+1D campaign** (below) was made by its own `run_campaign.sh`, not by `run_validation.sh`. Its folder, with the script, the XMLs and a README, is public on the OSDF at `osdf:///fno4hic/RHIC/AuAu-RHIC_0_10_1M_2d/` (140.9 GB: per Au+Au job a jet file with one fragmentation and a bulk file; the 10-fragmentation jet files in `rehad_nfrag10/`). `auau_raa.py --medium 2d --tag 1m_2d` and `--tag 1m_2d_nf10` with `--auau-glob` and `--pp-glob` read it (the commands are in the analysis [README](https://github.com/jhputschke/js-analysis/tree/main/analysis/AuAu-RHIC)).
- **Several fragmentations per event** (`--n-frag 10`): the hadron spectra of bins that a few high-weight events carry scatter far more than their quoted errors with one fragmentation; the tracked results use ten, averaged per event before any sum.
- **A stored job remade exactly**: `./run_validation.sh --out NEW --njobs 1 a -- --file-uuid STORED.h5`, then `python check_stored.py NEW/run1/a/<file> STORED.h5 --build BUILD` compares every dataset (identical in the same build environment; LBT's colour-tag columns differ unless `-- --xml-set Eloss/Lbt/colour_tags=1`).
- **The bulk alone**: `./run_bulk.sh --out DIR quick` or `./run_bulk.sh --out DIR 300` runs run 1's medium and writes its bulk hadrons only.

## The event data on the OSDF

All event files behind the notebook are public on the OSDF at `osdf:///fno4hic/RHIC/AuAu200_eloss_validation/` (7.7 GB, 363 files, uploaded 2 December 2026, with a README; reading needs no login). They are the jet files (`*_hadrons_jet_frag.h5`) only: **no bulk hadrons** (the stored run has none), no logs or job summaries. Run 1 and PP19 converted to HepMC3, for Rivet, are in `RHIC/AuAu200_eloss_validation_hepmc/` ([Rivet analysis examples](https://jhputschke.github.io/js-contrib/rivet/rivet/#the-validations-hepmc3-files-on-the-osdf)).

| folder                                       | what                                                                                                  | size           | variable                       |
| -------------------------------------------- | ----------------------------------------------------------------------------------------------------- | -------------- | ------------------------------ |
| `AuAu_0_10_AA22_nfrag10/`                    | run 1 (parts a, b, c together): 323 files, 78,042 Au+Au events, 10 Colorless fragmentations per event | 5.1 GB         | `AUAU_RUN1`                    |
| `pp_PP19_nfrag10/`                           | PP19 with its 5–9 GeV extension: 24 files, 288,000 p+p events, 10 fragmentations per event            | 2.3 GB         | `PP19_ROOT`                    |
| `pp_pythia8/default/`, `pp_pythia8/detroit/` | Pythia 8 Monash and STAR's Detroit tune: 8 files and 160,000 events each                              | 137 MB, 123 MB | `PYTHIA_REFS` (= `pp_pythia8`) |

With js-contrib's OSDF tool, found through `jetscape.paths` in any setup ([Data on the OSDF](https://jhputschke.github.io/js-contrib/run/osdf/index.md) has more on it; it makes its own Python environment on its first run; in the Mac wheel the same command is `xscape-osdf`), then from your js-analysis clone:

```bash
U=$(python -c 'from jetscape import paths; print(paths.utils_dir())')   # js-contrib's utils/
python $U/remote_transfer/js_osdf.py download RHIC/AuAu200_eloss_validation --to /data      # everything, 7.7 GB
python $U/remote_transfer/js_osdf.py download RHIC/AuAu200_eloss_validation/pp_pythia8 --to /data/AuAu200_eloss_validation   # or one folder
V=/data/AuAu200_eloss_validation
export AUAU_RUN1=$V/AuAu_0_10_AA22_nfrag10 PP19_ROOT=$V/pp_PP19_nfrag10 PYTHIA_REFS=$V/pp_pythia8
cd ~/js-analysis/analysis/AuAu-RHIC
python auau_raa.py -j 12              # -> results/auau_raa_run1.json
python pp_ref_check.py -j 6           # -> results/pp_ref_check.json
```

Both take `--decay-to` (after v1.7; default `auto`: base-level files decayed to `standard` as every reader does, older files read as before; [Analyse](https://jhputschke.github.io/js-contrib/analysis/index.md), the box at the top) and record the level in their JSON. `auau_raa.py` and `pp_ref_check.py` read the files directly in each folder or one level below it (as `run_validation.sh` writes them), and the Pythia folders under either name (`default`, `detroit` or `pythia8_<tune>_icdecays`); with these files they give the tracked result files again (`auau_raa_run1.json` up to the recorded file pattern). Move the tracked files away first: the notebook only redraws when they exist.

## Results

The tracked results: run 1 (made 26–27 November 2026) and PP19 (26–27 November 2026), their stored partons hadronized ten times each with the released Colorless (27 November 2026), and the Pythia 8 references (160k events per tune). Errors are statistical, with the events that share a MUSIC event as one group.

**The 2+1D medium** (green circles in Figures 1 and 2): the same three parts, seeds, events, p̂T windows and reuse on TRENTo with JETSCAPE's SIMS tune + free streaming + 2+1D MUSIC (`config/AuAu_SIMS_2d_AA22.xml`, TRENTo's own 0–10 %), the same energy loss, hadronization and p+p reference: 78,042 events made on 3 December 2026 on an M3 Max in 57 minutes (`run_validation.sh --medium 2d --n-frag 10 -j 10 a b c`, js-contrib after v1.6; `results/auau_raa_run1_2d.json`). Not a like-for-like comparison of the two media: its energy loss starts at `<Eloss><tStart>` = 0.6 fm/c, inside free streaming, run 1's at MUSIC's τ0 = 0.40 fm/c; and its tune is provisional (multiplicity at |η| < 1 0.95 × PHOBOS, the 3D medium 1.03).

**The 1M 2+1D campaign** (cyan triangles and magenta diamonds in Figures 1 and 2): 1,000,800 Au+Au events on the 2+1D medium (`config/AuAu_SIMS_2d_AA22_v2.xml`, the corrected TRENTo k and dmin, within the errors of v1 at 0–10 %), with the same energy loss (from 0.6 fm/c) and hadronization, against their own 2.25M-event p+p reference in the same windows (PP19's settings). Nine p̂T windows (5–7 … 30–40, 40–80 GeV) of 111,200 events each, 18 jets per medium; made on 5 December 2026 on two RTX 3090s in 4 h 10 min, with the bulk hadrons of every event in the job files. Cyan (`results/auau_raa_1m_2d.json`): the jobs' own single Colorless fragmentation per event. Magenta (`results/auau_raa_1m_2d_nf10.json`): the same events, their stored partons fragmented 10 times (Au+Au and p+p), with no new hydro or energy loss.

*Figure 1. Hadron RAA, Au+Au 200 GeV 0–10 %. Left: pions; PHENIX π⁰ (bars statistical, grey band type-B systematic), STAR π± 0–12 % (bars statistical, band systematic), JETSCAPE's published Type 3 curve (purple). Right: (h⁺+h⁻)/2 against STAR 0–5 % and 10–20 % (bars statistical and systematic combined). Normalisation uncertainties are not drawn. Model: holes subtracted; open marker: few contributing events; red and orange the 3D medium (run 1), green the 2+1D medium (run 1), cyan and magenta the 1M 2+1D campaign with 1 and 10 fragmentations per event.*

*Figure 2. Charged-jet RAA, anti-kT R = 0.2, 0.3, 0.4, |ηjet| < 1 − R, STAR's 5 GeV leading-track requirement on the Au+Au jets. STAR (2006.00582): stars, open in the "biased" region; inner band the shape, outer band shape and correlated systematic uncertainties; statistical errors below the marker size. The model results have the holes subtracted: the 3D medium red (the dotted line: before the hole subtraction, for comparison only), the 2+1D medium green (run 1), cyan and magenta (the 1M campaign, 1 and 10 fragmentations).*

*Figure 2b. The model's relative statistical error σ(RAA)/RAA per bin: the 2+1D run 1 (78k Au+Au events, 10 fragmentations, PP19 with 10), the 1M campaign with 1 fragmentation per event (its own 2.25M p+p, 1 each) and the same events with 10 (Au+Au and p+p). Lower is better.*

*Figure 3. The p+p reference: PP19 and Pythia 8 (Monash, Detroit) over the measured p+p spectra (grey: the data's uncertainty), and PP19's charged jets over Pythia 8's.*

- **Charged jets**: RAA of about 0.14–0.27 from 10 to 30 GeV, rising slowly with pT,jet (STAR's points rise from about 0.2 to 0.35–0.38). From 10 to 20 GeV the model is inside STAR's systematic band for all three R; from 20 to 30 GeV inside it for R = 0.3 and 0.4, below it for R = 0.2, and below STAR's points for all R; at 8–10 GeV (STAR's biased region) below the band. It lies 0.02–0.12 below JETSCAPE's published curve, about 0.05 typically above 10 GeV. The hole subtraction lowers it by 2–13 %.
- **Hadrons**: pions of about 0.17–0.34 from 5 to 20 GeV, in line with PHENIX's π⁰ in every bin within about one combined uncertainty and within about 0.05 of JETSCAPE's pion curve (except two bins with large errors); π± at |y| < 0.5 below STAR's 0–12 % points by up to 0.1. Charged hadrons about 0.20–0.25, close to STAR's 0–5 % points.
- **The p+p reference**: PP19 over the measured p+p spectra rises with pT, for pions from 0.8–0.95 at 6 GeV to 1.15–1.6 above 9 GeV; Pythia 8 scatters by similar amounts with larger errors.
- **The 2+1D medium**: less suppression than the 3D one in almost every bin, RAA typically 1.2–1.4 times run 1's. Charged jets 0.20 → 0.34 (R = 0.2) and 0.12 → 0.33 (R = 0.4) from 8 to 30 GeV, close to STAR's points and JETSCAPE's published curve (itself on a 2+1D medium), mostly within STAR's systematic band (above it for R = 0.2 at 16–20 GeV); pions 0.21–0.36 and charged hadrons 0.27–0.33, at or above STAR's points and about 0.1 above PHENIX's π⁰.
- **The 1M 2+1D campaign** agrees with the 2+1D run 1 within the errors in every observable. With 10 fragmentations: pions (|η| < 0.35) rise smoothly from 0.26 to 0.33 between 5 and 20 GeV (± 0.008–0.020), (h⁺+h⁻)/2 from 0.27 to 0.32 (± 0.005–0.008); charged jets from 0.19 to 0.35 (R = 0.2) and from 0.11 to 0.33 (R = 0.4) between 8 and 30 GeV (± 0.002–0.006); full jets R = 0.4 from 0.28 to 0.36 between 10 and 50 GeV (± 0.003–0.008). Pions stay about 0.08 above PHENIX's π⁰, the hadrons at or above STAR's points.
- **What the fragmentations buy** (Figure 2b): with one fragmentation per event, the 1M sample's hadrons are hardly more precise than the 78k-event run 1 with ten (pions ± 0.02–0.04): a hadron above 5 GeV is a rare fragment, so the fragmentation noise dominates. Ten fragmentations make the hadron errors 3 times smaller (neff × 8) and the charged jets with STAR's leading-track cut 2–3 times; full jets, set by the partons, gain little. They cost about 45 min of CPU and 40 GB, against 3.5 h of GPU production. The 10 fragmentations of an event share its bulk and partons: average them per event and take the errors from the event-to-event spread (the campaign README, "Using the files").

## Why the two-stage XMLs now use AA22

With JETSCAPE's published AA22 settings unchanged, this chain on our 3D medium comes out close to JETSCAPE's published calculation and compatible with the RHIC data: the charged-jet RAA lies 0.02–0.12 below JETSCAPE's curve (about 0.05 typically above 10 GeV), inside STAR's systematic band from 10 to 20 GeV for all three jet radii and from 20 to 30 GeV for R = 0.3 and 0.4, below STAR's points at 20–30 GeV and below the band at 8–10 GeV; the pion RAA agrees with PHENIX's π⁰ within about one combined uncertainty from 5 to 20 GeV. A comparison at the LHC (Pb+Pb at 5.02 TeV) is still to be done. On this basis the AA22 values are the default energy loss of the two-stage production XMLs since 2026-12-02 (Au+Au, Pb+Pb, Z+jet, O+O, Ne+Ne, and X-SCAPE's two-stage example; samples made before and after are not combinable): see [The physics](https://jhputschke.github.io/js-contrib/about/physics/#4-jet-energy-loss-matter-and-lbt).

What this comparison does not show:

- the **two-stage chain itself** (the liquefier and the second hydro leg) is not validated with these values;
- it uses **Colorless as released** (close-pair shift on), not the other jet hadronizations;
- the energy loss of run 1 **starts with the hydro at MUSIC's τ0, 0.40 fm/c**, where AA22 has τ0 = 0.6 fm/c (the paper finds RAA insensitive to it between 0.3 and 0.9 fm/c, which was not checked here);
- PP19's p+p hadron spectra lie above the measured ones at high pT (above).

Model results, not vetted.
