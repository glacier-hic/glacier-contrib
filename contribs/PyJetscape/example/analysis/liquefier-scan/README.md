# liquefier-scan: how the jet's energy enters the medium, setting by setting

A systematic check of the jet-deposition (liquefier) settings, in the simplest setting where
their effect can be seen: **one parton per event**, of fixed energy and type, shot from the
centre of a 0–10 % Au+Au 200 GeV medium. Every setting is changed alone from a baseline, on the
same backgrounds and the same events, so that each difference is a paired one. Model results,
not vetted.

Why a gun and not PYTHIA: Z+jet or dijet events mix the wakes of many partons with a falling
p̂<sub>T</sub> spectrum, a vertex distribution, ISR and MPI. With one parton per event the wake is
one parton's response to the deposition settings, separately for quarks and gluons, two
energies, and against the parton's angle to the participant plane.

## The runs

| | |
|---|---|
| medium | Au+Au 200 GeV 0–10 %: `config/AuAu_JS_tune_AA22_3d.xml`, the validated tune of run 1 (`../AuAu-RHIC`: 3dMCGlauber with the RHIC bulk tune, b < 4.7 fm; 3D MUSIC on a ±13 fm grid; JETSCAPE's Type 3 MATTER + LBT), run with two MUSIC legs (the background, and the jet leg with the droplets) by `prod_AuAu_0_10_jet/run_prod_jet.py --hard pgun` |
| energy loss start | `<Eloss><tStart>` 0.6 fm/c (from the main XML, `<tStartFromHydro>` 0), the default from now on. Run 1 started at MUSIC's τ<sub>0</sub> ≈ 0.4 fm/c (X-SCAPE's rule up to v1.6), so this scan's baseline differs from run 1 there |
| parton | at the origin (PGun's vertex is always the origin), p<sub>T</sub> 20 and 40 GeV (`PTS`); u quark (`--pgun-id 2`) and gluon (21); φ random per event (`PHI=random`, the default: `--pgun-phi random`, PGun's `<phi>random</phi>`); the first run: φ = 0 and π/2 (`PHI=fixed`) |
| rapidity | y = 0 for every setting; also y = 1.5 for the baseline and the two other frames, where the frames differ |
| backgrounds | one per job: `NJOB` = 8 seeds per species (quarks 81001–81008, gluons 81009–81016), the same in every setting; the first run: `NBG` = 4 seeds (81001–81004) shared by both species and directions |
| statistics | `PER` = 10 events per p<sub>T</sub> per job: 80 events per point (setting, y, species, p<sub>T</sub>); the first run 40 per point and direction |
| outputs | pair file and particlize file (`--write-particlize both`); hadrons: the wake with correlated sampling and common seeds (`bulk_jet`, `bulk_bg`, `--oversample 100`), the parton's fragments 20 times (`jet_frag`, `--n-frag 20`) |

**The settings** (one change from the baseline each):

| setting | change | y | what stays identical with the baseline |
|---|---|---|---|
| `baseline` | `<frame>` bjorken, `tau_delay` 1.0 fm, `e_threshold` 2.0 GeV, `d_diff` 0.08 fm, `time_relax` 0.1 fm (the XML's values) | 0, 1.5 | |
| `frame_lab` | `--liquefier-frame lab` (the liquefier's paper; X-SCAPE before 2026-11) | 0, 1.5 | showers and droplets |
| `frame_fluid` | `--liquefier-frame fluid` (the background fluid's rest frame) | 0, 1.5 | showers and droplets |
| `tau_delay_0p5`, `tau_delay_2p0` | `<CausalLiquefier><tau_delay>` 0.5, 2.0 fm | 0 | showers and droplets |
| `d_diff_0p04` | `<CausalLiquefier><d_diff>` 0.04 fm: diffusion speed c = √(d_diff / time_relax) 0.63 instead of 0.89 | 0 | showers and droplets |
| `e_threshold_1p0`, `e_threshold_3p0` | `<Liquefier><e_threshold>` 1.0, 3.0 GeV: partons below it leave LBT for the fluid | 0 | events and backgrounds (the energy loss changes) |

The variant XMLs are made from `AuAu_JS_tune_AA22_3d.xml` by `../zjet/wake_scan/make_xml.py` (one value
changed in the text, everything else byte for byte) into `$OUT/xml/`.

**The holes go into the fluid.** In this two-leg chain the medium's holes (LBT's negative
partons) are liquefied as negative droplets and enter MUSIC_2 with the rest of the deposit, so
the wake (`bulk_jet` − `bulk_bg`) already contains them. The final partons carry no hole status
(−1), and `jet_frag` has no negative hadrons: there is no hadron-level hole subtraction here
(unlike `../AuAu-RHIC/auau_raa.py` for run 1, which has no liquefier).

**A job** is one background, one species and one rapidity: 20 events (2 p<sub>T</sub> × 10), all on
that job's background, each with its own φ. PGun draws φ from its own generator seeded by the run's
seed and the event number (`PGun::RandomPhi`), so event *k* of a job has the same φ in every setting.
Per setting and y: 2 species × 8 backgrounds = 16 jobs. A job has a single rapidity because the PGun
shoots point `i mod K` and the showers' random numbers follow the events in order: with the same points
in every setting, event *k* of a setting is event *k* of the baseline. The random φ needs X-SCAPE's PGun
with `<phi>random</phi>` (X-SCAPE and js-contrib branches `pgun_random_phi`); `run_scan.sh check`
verifies it in every job's XML.

**Why random φ and a background per job** (the second run). In the first run 40 events shared one
background and two fixed directions. The 20 events of a job are hadronized with their background's
100 samples (correlated sampling, common seeds), so that background's sampling noise is common to all
of them, and with a fixed direction it lands at the same Δφ in every event: the away side of the wake
was jagged with the same wiggle in every setting, and the errors of the absolute wake had to resample
the 16 jobs, not the events (3× larger on the away side). With a random φ the noise lands at a different
Δφ in every event, and 16 backgrounds instead of 4 sample the medium better, at the same number of
events, hydro runs and disk.

**Size:** 11 groups (8 settings at y = 0, 3 at y = 1.5) × 16 jobs = **176 jobs, 3,520 events**.

**In-plane / out-of-plane.** At 0–10 % the almond comes from fluctuations, so the participant
plane Ψ<sub>2</sub> is random from background to background and unrelated to the impact parameter (3dMCGlauber puts b along x). The
analysis computes Ψ<sub>2</sub> of each background from its initial energy density and classifies
each event by the angle between the parton and Ψ<sub>2</sub>: with a random φ that angle is continuous
(fig10); in plane means within 45°. (In the first run φ = 0 and π/2 gave every background exactly one
in-plane and one out-of-plane direction.)

## Running

```bash
cd contribs/PyJetscape/example/analysis/liquefier-scan
./run_scan.sh list                 # the 176 jobs and which are done (nothing runs)
OUT=/data/liquefier_scan ./run_scan.sh pilot      # baseline, one background, y = 0: 4 jobs, 80 events, then hadrons
OUT=/data/liquefier_scan ./run_scan.sh prod       # every setting (or: prod baseline frame_lab ...)
OUT=/data/liquefier_scan ./run_scan.sh hadronize  # the hadron files of finished jobs (CPU)
OUT=/data/liquefier_scan ./run_scan.sh check      # every finished job's XML and JSON (below)
```

- **`check`:** each finished job's own XML has `<Eloss><tStart>` 0.6 with `<tStartFromHydro>` 0,
  the ±13 fm grid, and its setting's frame and value; its JSON reports no event hitting the grid's
  edge (`events_hit_edge`). `tStart` comes from the main XML, so a change there would show here.
- **Hadronization XML:** `config/hadronize.xml` for the wake and the fragments. Its Colorless
  block is identical to run 1's `../AuAu-RHIC/refs/hadronize_pp19_icdecays.xml`, which has no
  SoftParticlization block and so cannot sample the wake.

- **GPUs:** jobs round-robin over `NGPU` GPUs, `JPG` (8) at a time on each, one CUDA MPS daemon
  per GPU, `OMP` = 3 threads per job, the first jobs on a GPU started `STAGGER` = 10 s apart,
  `MUSIC_CUDA_SYNC=block`, `OMP_WAIT_POLICY=passive`, the LBT table cache. This is the setup of
  `docs/BENCHMARK_2x3090.md` (8–10 jobs per GPU with MPS is the measured optimum on the 2 × RTX
  3090 box; 10 per GPU peaks at ~105 GB host memory).
- **Hadronization:** `HJOBS` (12) jobs at once with `HOMP` (2) threads each, on the CPU, after the
  production: `hadronize.py --tags bulk_jet,bulk_bg --correlated --common-seeds --oversample 100`,
  then `--tags jet_frag --n-frag 20`.
- **Shared hadronization seeds** (`SHARED_SEEDS=1`, the default): `hadronize.py --seed-uuid` with a
  UUID fixed by (y group, species, direction, seed), the same for every setting, instead of each
  job's random file UUID. Every setting then draws the same random numbers: with the cell-addressed
  correlated sampling it gives the same hadrons wherever its surface agrees with the baseline's,
  and the same fragments where its partons do (bit-identical `jet_frag` for the settings that act
  after the energy loss). Tested on the pilot's background (80 events per setting, 4 December
  2026): the error of the mean wake difference to the baseline (charged hadrons, |η| < 1) is 1.2–1.6
  times smaller for `tau_delay_0p5` and 2–3 times smaller for `frame_fluid` than with per-file seeds,
  i.e. worth 1.5–2.5 and 4–9 times the events. With per-file seeds the fluid frame's ΣpT difference
  came out −0.40 ± 0.14 GeV (2.8σ); with shared seeds −0.07 ± 0.06 GeV.
- **Resuming:** a job whose `.json` and particlize file exist is skipped; `hadronize.py
  --skip-complete` redoes only missing or incomplete hadron files. The same command resumes.
- **Layout:** `$OUT/<setting>/<y0|y1p5>/<q|g>/gun_seed<seed>.*` (`PHI=fixed`: `<q|g>_phi<0|90>/`), with the job's log
  (`gun_seed<seed>.log`) and the hadronization's (`gun_seed<seed>_hadronize.log`).
- **Environment:** `OUT`, `PHI` (random, fixed), `NJOB`, `SEED0`, `NBG` (`PHI=fixed`), `PTS`, `PER`, `JPG`, `NGPU`, `OMP`, `STAGGER`, `HJOBS`,
  `HOMP`, `OVERSAMPLE`, `NFRAG`, `SHARED_SEEDS`, `XSCAPE_BUILD`, `LBT_TABLE_CACHE`, `CONDA_ENV` (the script's header).

**Expected cost** on the 2 × RTX 3090 box (from `docs/BENCHMARK_2x3090.md`, not measured for this
scan): ~1,100–2,200 events/h, so the production takes 2–3 h; disk ~0.24 GB per event with pair
and particlize files, ~0.85 TB in all (plus the hadron files).

**Measured** on a GB10 (one GPU, 20 cores; `NGPU=1 JPG=4 OMP=5 HJOBS=8 HOMP=2`, MPS, the LBT table
cache), 4 December 2026: the pilot (4 jobs, 80 events) 4.2 min; the production of the other 172 jobs
17:32–20:34 (~1,150 events/h, 7–13 s per event, GPU ~80–96 % busy); the hadronization 20:34–20:54; 855 GB
in all (pair files ~2.5 GB, particlize files ~1.7 GB, hadron files ~0.5 GB per job). `check` passes on
all 176 jobs; no event touches the grid's edge. The second run (random φ, same setup), 4–5 December:
the pilot 4.4 min; the other 172 jobs 23:58–02:54 (~1,170 events/h); the hadronization 02:54–03:13;
829 GB; `check` passes on all 176 jobs (φ random in every XML), no event at the grid's edge.

## Analysis

```bash
python scan_summary.py $OUT -j 16                         # per job: hydro + hadrons (~10 min on the GB10)
python scan_summary.py $OUT -j 8 --parts hydro,hadrons,cf   # + smooth Cooper-Frye on the GPU (~25 min)
python scan_summary.py $OUT -j 16 --parts dep             # + the deposit MUSIC cannot take (~1 min)
python scan_figures.py $OUT/summary/scan_summary.npz -o figs_rphi
python scan_hists.py $OUT/summary/scan_summary.npz -o figs_rphi/root        # hist pickle + ROOT file (~20 s)
root -l -b -q 'plot_scan_hists.C("figs_rphi/root/liquefier_scan_hists.root")' # the figures in ROOT (~5 s)
jupyter lab liquefier_scan.ipynb        # runs all of the above into figs_rphi/ (git-ignored; OUT, SUMMARY, FIGS)
```

**The figures as histograms.** `scan_hists.py` writes the data of every figure as
[`hist`](https://hist.readthedocs.io) histograms with Weight storage: value = the per-event mean,
variance = the bootstrap error² (over whole jobs, as in the figures; not Poisson). The values are the
figures', computed with `scan_figures.py`'s own functions; the errors agree with theirs within the
bootstrap's own noise (400 resamples each).

- `liquefier_scan_hists.pkl`: `{name: hist.Hist}` with category axes and the full arrays, e.g.

  ```python
  import pickle
  H = pickle.load(open("figs_rphi/root/liquefier_scan_hists.pkl", "rb"))
  h = H["wake_dphi"][{"setting": "frame_fluid", "pt": 1}]   # dN/dΔφ, 0.5 < p_T < 1 GeV
  h.values(), h.variances() ** 0.5, h.axes[0].edges, h.label  # y label: h.label (TLatex: h.metadata)
  ```
- `liquefier_scan_hists.root` (uproot, no ROOT needed to write it): `figN/<panel>/top/<series>` (TH1D,
  TH2D for the maps) and `figN/<panel>/bottom/<series>` (setting / or − baseline, paired), with TLatex
  axis titles; per panel a TObjString `opts` (drawing options), per figure `title` and `opts`. ROOT has
  no category axes, so the series names carry them (`baseline`, `frame_fluid`, `quark_40GeV`, …).
  The figures' masks apply: a bin where a ratio is not resolved is left empty (content and error 0).
- `plot_scan_hists.C` draws every figure from that file (no physics in it: it draws what the file
  lays out) and saves `liquefier_scan_canvases.root` (one TCanvas per figure) and `<fig>.png`;
  arguments `(input, outdir, "fig4,fig4e", "png,pdf")`.

`scan_summary.py` reduces each job in its own process to `$OUT/summary/jobs/<job>.npz` (a rerun
redoes only missing jobs or parts) and merges them into `$OUT/summary/scan_summary.npz` (145 MB, one
row per event): from the pair file the energy bookkeeping (`../jet_edep_balance_check.py`), the
droplets, the fluid's energy and momentum (jet leg − background) against τ, per η<sub>s</sub> and as
maps rotated to each event's parton (by bilinear interpolation when φ is not a multiple of π/2), and each background's participant plane; from the hadron files the wake
(sample *k* of the jet leg minus sample *k* of its background, shared seeds) against Δφ, η and
p<sub>T</sub> of π, K, p, cone sums, and the fragments; from the particlize file (`--parts cf`) the
wake's direct π⁺, K⁺, p by a smooth Cooper–Frye integral (`../../liquefier_frame_test/smooth_cf.py`, now on
the GPU with torch, ~1 s per surface; it was ~30 s). `scan_figures.py` makes the figures and
`summary.json`. Every comparison is paired: event *k* of a job against event *k* of the same job
in the baseline; errors are a bootstrap over whole jobs (the 20 events of a job share their
background's hadron samples and are not independent).

## Results (second run, 5 December 2026: random φ, 16 backgrounds)

### Quick summary

**Model results, not vetted.** Paired change of each setting to the baseline, in %, y = 0 unless marked (y = 1.5: against the
baseline at y = 1.5); in parentheses: below 3σ (errors in the full table below). Wake = jet leg −
background; its hadrons charged, sampled, at |η − y| < 1. The fragments are identical to the baseline
(0) in every setting but e_threshold. The direct hadrons come from the smooth Cooper–Frye integral,
which has no sampling noise.

**Size of the wake** (yield), largest first:

| setting | fluid ΔE (τ = 8) | wake N<sub>ch</sub> | wake Σp<sub>T</sub> near side | fragments p<sub>T</sub> in R < 0.4 |
|---|---|---|---|---|
| e_threshold 1.0 | −27 | −34 | −32 | +23 |
| e_threshold 3.0 | +13 | +13 | +15 | −12 |
| τ_delay 0.5 | −1.3 | −8.1 | −9.0 | 0 |
| frame lab, y = 1.5 | +1.7 | −5.4 | −8.2 | 0 |
| d_diff 0.04 | −1.2 | −4.1 | −4.1 | 0 |
| τ_delay 2.0 | −4.4 | +4.9 | (+1.9) | 0 |
| frame fluid | (−0.1) | −1.8 | −1.4 | 0 |
| frame fluid, y = 1.5 | (0.0) | −2.2 | −1.9 | 0 |
| frame lab | −0.4 | (+0.1) | (+0.3) | 0 |

**Hardness of the wake's spectrum** (⟨p<sub>T</sub>⟩; + harder, − softer), largest first:

| setting | direct π⁺ (smooth CF) | direct K⁺ | direct p | charged, sampled |
|---|---|---|---|---|
| τ_delay 2.0 | −4.8 | −5.5 | −5.9 | −3.0 |
| e_threshold 1.0 | +3.1 | +4.8 | +6.2 | (+1.3) |
| frame lab, y = 1.5 | −2.2 | −3.1 | −3.9 | (+0.1) |
| τ_delay 0.5 | +1.7 | +1.9 | +1.9 | (+0.5) |
| frame fluid, y = 1.5 | +1.4 | +1.5 | +1.5 | (+0.5) |
| frame fluid | +1.3 | +1.4 | +1.4 | (+0.8) |
| e_threshold 3.0 | +1.0 | (+1.0) | (+0.7) | (+1.8) |
| d_diff 0.04 | +0.6 | +0.8 | +0.8 | (+0.6) |
| frame lab | +0.1 | (+0.1) | (+0.1) | (+0.3) |

- **The size of the wake is set by e_threshold** (±1 GeV: −30 / +15 %). It is the only knob that
  moves energy between the jet and the medium; the fragments move the other way (+23 / −12 %). The
  others reshape the same droplets: τ_delay 0.5 −9 % (about half of it is energy MUSIC drops), the lab
  frame at y = 1.5 −8 %, d_diff 0.04 −4 %, the fluid frame −2 %.
- **The hardness of the wake is set by τ_delay:** a late deposit (2.0 fm/c) gives −5 to −6 %, more
  but softer hadrons; an early one (0.5) +2 %. Plausibly the later deposit enters cooler fluid with less
  time to be pushed by the flow (not tested separately).
- **The fluid frame hardens the wake by 1.3–1.5 %,** mass-ordered: the droplets start out moving
  with the fluid (a flow blue shift). It is resolved only without sampling noise. At y = 0 the lab
  frame changes nothing; at y = 1.5 it gives 5–8 % fewer wake hadrons (partly energy MUSIC drops) and a softer wake
  (−2 to −4 %).
- **e_threshold 1.0 makes a smaller but harder wake** (+3 to +6 %); why is not isolated here.
- The ⟨p<sub>T</sub>⟩ shifts are mass-ordered (|p| ≥ |K| ≥ |π|) except for e_threshold 3.0. Of
  them, the sampled hadrons resolve only τ_delay 2.0's at 3σ.

### All results

**Model results, not vetted.** 3,520 events, 80 per point (setting, y, species, p<sub>T</sub>), 16 jobs per
setting and y, each with its own background; `liquefier_scan.ipynb` shows every figure with its reading
(saved outputs: this run; `figs_rphi/liquefier_scan.html` when made locally, and
`$OUT/summary/figs/` next to the data). Paired change to the baseline at y = 0 (y = 1.5 where marked), in
% of the baseline (± bootstrap error over jobs; **bold: ≥ 5σ**); the wake's charged hadrons at |η − y| < 1,
sampled; the direct π⁺ from the smooth Cooper–Frye integral (no sampling noise; K⁺ and p move alike,
mass-ordered):

| setting | fluid ΔE (τ = 8) | wake Σp<sub>T</sub> near side | wake p<sub>T</sub> in R < 0.4 | wake ⟨p<sub>T</sub>⟩ (sampled) | direct π⁺ ⟨p<sub>T</sub>⟩ (smooth CF) | fragments in R < 0.4 |
|---|---|---|---|---|---|---|
| frame lab | −0.4 ± 0.1 | +0.3 ± 0.3 | +1.8 ± 0.5 | +0.3 ± 0.4 | +0.10 ± 0.03 | 0 |
| frame fluid | −0.1 ± 0.1 | −1.4 ± 0.3 | +0.4 ± 0.8 | +0.8 ± 0.4 | **+1.29 ± 0.09** | 0 |
| frame lab, y = 1.5 | +1.7 ± 0.5 | **−8.2 ± 0.7** | **−10.5 ± 1.2** | +0.1 ± 0.9 | **−2.18 ± 0.11** | 0 |
| frame fluid, y = 1.5 | −0.0 ± 0.2 | −1.9 ± 0.4 | −1.1 ± 0.9 | +0.5 ± 0.3 | **+1.36 ± 0.10** | 0 |
| τ_delay 0.5 | −1.3 ± 0.3 | **−9.0 ± 0.7** | **−12.8 ± 1.4** | +0.5 ± 0.4 | **+1.68 ± 0.19** | 0 |
| τ_delay 2.0 | **−4.4 ± 0.7** | +1.9 ± 0.6 | +1.3 ± 1.1 | −3.0 ± 0.9 | **−4.76 ± 0.09** | 0 |
| d_diff 0.04 | −1.2 ± 0.3 | **−4.1 ± 0.4** | −4.1 ± 0.8 | +0.6 ± 0.4 | **+0.64 ± 0.10** | 0 |
| e_threshold 1.0 | **−27 ± 3** | **−32 ± 2** | **−39 ± 3** | +1.3 ± 1.4 | **+3.1 ± 0.4** | **+23 ± 4** |
| e_threshold 3.0 | +13 ± 3 | +15 ± 3 | **+24 ± 4** | +1.8 ± 0.7 | +1.0 ± 0.3 | **−12 ± 2** |

- **The noise of the first run is gone.** With a background per job and a random φ per event the
  background's shared sampling noise no longer lands at the same Δφ: bootstrapping jobs and events give
  the same errors (ratio 1.06; first run 3), the away side of the wake is smooth (±0.04 per π/6 bin at
  0–0.5 GeV against ±0.16), so the figures now use bins half as wide as the first run's (Δφ π/12, Δη
  0.25), and the Δη profile at y = 0 is symmetric (2.66 and 2.56 charged hadrons in 0.125 < |Δη| < 1.125
  on the two sides). Same events, hydro runs and disk as the first run.
- **The conclusions of the first run hold:** e_threshold is the knob that matters (±1 GeV moves −27 /
  +13 % of the fluid's gain and −32 / +15 % of the wake's hadrons, +23 / −12 % of the fragments in R < 0.4;
  fragments + wake agree between thresholds only at R ≈ 1); of the deposition-only settings τ_delay 0.5
  matters most, then d_diff 0.04; τ_delay 2.0 softens the wake (direct ⟨p<sub>T</sub>⟩ −4.8 to −5.9 %,
  N<sub>ch</sub> +5 %); the frame matters only at y = 1.5, where the lab frame loses 8–10 % of the near-side
  wake and softens it (direct ⟨p<sub>T</sub>⟩ −2.2 / −3.1 / −3.9 % for π / K / p), while its hadrons' η
  distribution does not move (momentum rapidity as bjorken's from τ ≈ 4); the fluid frame makes the wake
  harder at both rapidities (direct ⟨p<sub>T</sub>⟩ +1.3 to +1.5 %, yields −2 to −2.6 %); quark and gluon
  wakes are the same per GeV deposited (fluid share 0.93–0.94, charged Σp<sub>T</sub> 0.40–0.43 GeV per
  GeV); the wake's chemistry moves by at most 1.6 % (direct p/π); the wake is much harder than the bulk
  (inverse slope of dN/(p<sub>T</sub> dp<sub>T</sub>) at 1–3 GeV 0.33 / 0.37 / 0.52 GeV for π / K / p
  against 0.24 / 0.26 / 0.34) and at fixed p<sub>T</sub> has about half to two thirds of the bulk's p/π.
- **What moved** (first run → second, all within about 2σ of the first run's errors): τ_delay 0.5's fluid
  energy −4.3 → −1.3 % and its near side −10.2 → −9.0 %; the energy its wake hadrons lose numerically
  −6.3 ± 1.5 → −3.2 ± 2.1 % (combined −5.3 ± 1.2 %; 7.8 % of the droplets' |E| in cells MUSIC cannot
  take); e_threshold 1.0's sampled ⟨p<sub>T</sub>⟩ +5.3 ± 1.8 → +1.3 ± 1.4 % (direct +2.0 → +3.1 %);
  the lab frame's sampled ⟨p<sub>T</sub>⟩ at y = 1.5 −2.9 ± 1.0 → +0.1 ± 0.9 % (direct −2.9 → −2.2 %);
  the fluid frame's direct ⟨p<sub>T</sub>⟩ +1.0 → +1.3 %; e_threshold 3.0's fragments −16 → −12 %.
- **MUSIC's numerical loss**, in the share of the droplets' |E| landing in cells with
  |T<sup>τi</sup>| > T<sup>ττ</sup>: τ_delay 0.5 7.8 %, the lab frame at y = 1.5 6.7 % (its wake hadrons
  carry 3.2 ± 1.3 % less energy than bjorken's from the same droplets), d_diff 0.04 2.6 % (−2.2 ± 0.6 %),
  the fluid frame 1.1 % (−1.7 ± 0.5 %), the baseline 0.2 %.
- **The angle to the participant plane** (fig10, new): in 0–10 % the wake does not depend on it (±5 %
  against ±8 % errors; ε<sub>2</sub> ≈ 0.1, partons from the centre), nor do the settings' effects, except
  e_threshold 3.0, again larger out of plane than in plane (fluid +20 ± 5 against +6 ± 6 %, near side +23 ±
  6 against +8 ± 6 %; first run +27 ± 7 against +6 ± 3 % with 4 backgrounds): about 2σ, a hint.
- **The wake's direction in η** at y = 1.5: its momentum rapidity ends 0.10 below the gun's and its
  hadrons' η centroid 0.04 ± 0.03 below (2.60 against 2.32 hadrons on the two sides of the parton): the
  wake leans toward mid-rapidity in every frame.
- The droplets made before the energy loss starts (below) are 7.5 % of the baseline's droplet energy here.
- **The wake in (Δη, Δφ)** (`liquefier_wake_maps.ipynb`, baseline only): opposite to the parton the fluid loses
  hadrons (the diffusion wake), −1.1 charged per event at y = 0 (−1.5 at y = 1.5), almost all below 1 GeV,
  about −0.2 times the near-side excess. Two such wakes added back to back give the structure of the CMS
  η-separated dijet observable (a dip at the subleading jet's Δη growing with the gap), but in CMS's p<sub>T</sub>
  bins only −0.04 ± 0.02 per dijet at 1–2 GeV (−0.28 ± 0.06 at 0.5–1 GeV, gap 1.5–2): this wake is soft. A
  toy (RHIC, 20–40 GeV partons, wakes assumed to add); the LHC case needs PGunDiJet on an LHC background.
  - **The toy as a closure test of the CMS method** (notebook section 3b; the input depletion is known, the
    wakes are assumed to add). The method does what it is built for: the subleading jet's depletion comes out
    as a dip at Δη ≈ −gap, the leading jet's own wake and fragments cancel exactly (they do not depend on the
    gap), and the bump at Δη ≈ 0 is an artefact of the small-gap reference R<sub>sym</sub>, which holds the
    subleading jet's depletion under the leading peak (the paper's reading of HYBRID's enhancement).
  - **It recovers only part of the wake.** extracted = (T<sub>asym</sub> − S<sub>asym</sub>) − (T<sub>sym</sub>
    − S<sub>sym</sub>), with T the subleading jet's depletion in the window −2.4 < Δη < −0.6 and S in the
    sideband 1.5 < Δη < 2.5 (× the window's width); ideal would be T<sub>asym</sub>. (1) R<sub>sym</sub> is not
    wake-free: its depletion at Δη ≈ 0 is broad (±1.5 below 1 GeV) and reaches into the window, so subtracting
    it removes −0.17 (0–0.5 GeV) / −0.13 (0.5–1 GeV) per dijet of signal, the same for every gap. (2) Below
    0.5 GeV it also reaches the sideband (−0.12), lowering R<sub>sym</sub>'s background and partly compensating.
    Recovered: 65 ± 10 % and 69 ± 12 % at 0.5–1 GeV (gaps 1–1.5, 1.5–2); 80–90 % ± 35 % at 0–0.5 GeV (the two
    terms cancel by luck); ≈ 85 % ± 40 % at 1–2 GeV (noise). The window itself holds 56–84 % of the
    subleading jet's whole near-side depletion below 1 GeV. The wider (softer) the wake, the larger the bias.
  - **What it means:** comparing models with the data through the same procedure (as CMS does with HYBRID and
    CoLBT) carries the bias in both; an absolute diffusion-wake strength from the data needs a model-dependent
    correction, which the pp subtraction does not supply (pp has no wake). Not tested here: that two wakes in
    one fluid add (PGunDiJet `<fire>first|second`), that one shifted map describes both jets (jet 2's wake from
    y = 1.5 doubles the dip), and real-data effects (selection and quenching biases per gap class, p<sub>T</sub>
    imbalance, flow correlations).

## Results of the first run (4 December 2026; φ = 0, π/2, 4 backgrounds)

**Model results, not vetted.** 3,520 events, 40 per point; the notebook of this run, with its figures,
is kept in `summary_fixed/` of its output (`liquefier_scan_fixed.ipynb`, `figs/liquefier_scan.html`). Paired change to the baseline at y = 0 (y = 1.5 for the frames where marked), in % of
the baseline (± bootstrap error over jobs); the wake's charged hadrons at |η − y| < 1, sampled; the
direct π⁺ from the smooth Cooper–Frye integral (no sampling noise; K⁺ and p move alike):

| setting | fluid ΔE (τ = 8) | wake Σp<sub>T</sub> near side | wake p<sub>T</sub> in R < 0.4 | wake ⟨p<sub>T</sub>⟩ (sampled) | direct π⁺ ⟨p<sub>T</sub>⟩ (smooth CF) | fragments in R < 0.4 |
|---|---|---|---|---|---|---|
| frame lab | −0.8 ± 0.2 | +0.3 ± 0.3 | +2.2 ± 0.6 | +0.3 ± 0.2 | +0.13 ± 0.04 | 0 |
| frame fluid | −0.5 ± 0.2 | −2.0 ± 0.5 | −0.5 ± 1.4 | +0.2 ± 0.5 | **+0.98 ± 0.21** | 0 |
| frame lab, y = 1.5 | +0.8 ± 0.5 | **−7.2 ± 1.0** | **−10.1 ± 1.3** | −2.9 ± 1.0 | **−2.86 ± 0.20** | 0 |
| frame fluid, y = 1.5 | −0.5 ± 0.1 | −1.6 ± 0.5 | −1.6 ± 0.9 | −0.1 ± 0.6 | **+1.04 ± 0.12** | 0 |
| τ_delay 0.5 | −4.3 ± 0.5 | **−10.2 ± 1.0** | **−12.0 ± 1.9** | +0.6 ± 1.1 | +1.14 ± 0.31 | 0 |
| τ_delay 2.0 | −5.1 ± 0.7 | +0.3 ± 1.0 | −1.1 ± 2.4 | −5.0 ± 1.1 | **−4.41 ± 0.34** | 0 |
| d_diff 0.04 | −2.5 ± 0.4 | −4.6 ± 0.6 | −4.3 ± 1.3 | +0.1 ± 0.5 | +0.45 ± 0.16 | 0 |
| e_threshold 1.0 | **−23 ± 3** | **−30 ± 3** | **−35 ± 3** | +5.3 ± 1.8 | +2.0 ± 0.6 | **+22 ± 4** |
| e_threshold 3.0 | **+16 ± 4** | **+19 ± 5** | **+25 ± 6** | −0.2 ± 0.9 | +0.8 ± 0.4 | **−16 ± 4** |

- **Where the energy goes** (baseline): a 20 / 40 GeV gluon deposits 76 / 49 % of its energy, a quark
  47 / 31 %. The energy bookkeeping E<sub>gun</sub> = E<sub>surv</sub> + E<sub>drop</sub> (holes negative) closes to
  10<sup>−6</sup> GeV, and the wake's hadrons carry the deposit (1.01 ± 0.03 of it at y = 0). The fluid's
  energy computed from the pair file is 3–8 % low at τ = 8 fm/c: the ideal part of T<sup>μν</sup> (no shear
  stress in the pair file) on the stored, coarser, point-sampled grid, not a loss (the background's lab
  energy stays within 0.8 % on the same grid; MUSIC's native grid gives 0.99–1.07 in the frame test).
- **MUSIC drops part of compact deposits.** It must turn every cell back into (e, u), which needs
  |T<sup>τi</sup>| < T<sup>ττ</sup>; a droplet's nearly light-like four-momentum put into a few cells can violate
  that, and MUSIC resets the cell, losing the deposit there. The kernel's radius is about c · τ_delay, so
  τ_delay 0.5 is the worst: 8.6 % of the droplets' |E| lands in such cells (net +3.6 %; `--parts dep`,
  Python port of the kernel), against 0.3 % in the baseline, 3.1 % with d_diff 0.04, 1.9 % in the fluid
  frame. Its wake hadrons carry 6.3 ± 1.5 % less energy than the baseline's from the same droplets
  (d_diff 0.04: −2.6 ± 0.9 %). **About 6 % of τ_delay 0.5's −10 % wake is this numerical loss**; the rest
  is a wake spread wider in η (all-η N<sub>ch</sub> −6.4 %, |η − y| < 1 −9.9 %). A finer grid does not help:
  the same droplets on a grid twice as fine (0.15 fm, Δη<sub>s</sub> 0.1) lose the same 9.0 % (holes 54 %),
  twice as coarse 2.5 %; the loss is the deposit's own concentration (rms radius 0.30 fm against 0.53 fm in
  the baseline) in dilute fluid, mostly at late τ and from holes (54 % of their |E|). Remedies are in the
  model: τ_delay ≥ 1 fm/c (loss ≤ 0.3 %), a deposit limiter that keeps cells physical (pushing the excess to
  neighbours or over several steps), holes spread wider or subtracted at hadron level, and a per-event
  count of what MUSIC resets.
- **e_threshold** is the knob that matters: ±1 GeV around 2 GeV moves 15–35 % of the deposit between
  the jet and the wake. With 1.0 GeV the positive deposit hardly changes (14.7 against 14.9 GeV per event)
  but the holes grow (−4.5 against −0.8 GeV): partons stay longer in LBT and kick more medium partons, whose
  recoils above 1 GeV now hadronize as fragments while their holes are liquefied. Counting the wake in a cone does not undo it: charged p<sub>T</sub> within R = 0.4,
  fragments + wake, is 16.1, 14.8 and 13.7 GeV for 1.0, 2.0 and 3.0 GeV (40 GeV partons), because the
  wake is spread wider than the fragments.
- Of the settings that act only on how the same droplets enter the fluid, **τ_delay 0.5** changes the
  wake's hadrons most (−10 %, about 6 % of it the numerical loss above), then **d_diff 0.04** (−5 %); **τ_delay 2.0** keeps the wake's
  Σp<sub>T</sub> but softens it (N<sub>ch</sub> +5 %, ⟨p<sub>T</sub>⟩ −5 %). τ_delay moves the wake's front
  ahead (0.5) or behind (2.0) in the hydro maps.
- **The frame** is irrelevant at mid-rapidity for the wake's size; at y = 1.5 the lab frame deposits
  narrower in η<sub>s</sub> and toward mid-rapidity (the wake's energy centroid −0.13 in η<sub>s</sub> up to
  freeze-out, though its momentum rapidity atanh(P<sub>z</sub>/E) is the same as bjorken's, so the
  hadrons' η distribution does not move: fig3d), loses 7–10 % of the near-side wake against bjorken
  and makes it softer (direct ⟨p<sub>T</sub>⟩ −3 to −5 %, more so for heavier hadrons). **The fluid frame
  makes the wake harder** by 1.0 % in direct ⟨p<sub>T</sub>⟩ (π, K and p alike) with 2–3 % lower yields,
  at both rapidities (4–9σ without sampling noise), as the LHC frame test found (+1.5 %,
  `../../liquefier_frame_test/`); the sampled hadrons (±0.5 % on ⟨p<sub>T</sub>⟩, decays dilute it) do not
  resolve it.
- **The wake against the bulk** (fig4b–d): the wake is much harder than the bulk it sits in (inverse
  slope at 1–3 GeV 0.40 / 0.50 / 0.71 GeV for π / K / p against 0.28 / 0.31 / 0.43 GeV). Its integrated
  p/π and K/π are close to the bulk's, but at fixed p<sub>T</sub> it has about half the bulk's protons
  per pion (p/π 0.94 against 2.0 at 2.5 GeV); K/π follows the bulk.
- **The wake's chemistry** barely moves: sampled p/π within 1.5σ for every setting; without sampling
  noise p/π of direct hadrons changes by at most 1.6 % (lab frame at y = 1.5), +1.0 % with τ_delay 2.0.
- **Quark against gluon** (fig9): a gluon deposits 1.6 times a quark's energy and its wake is bigger by
  as much; per GeV deposited the two wakes are the same (fluid share 0.90–0.93, wake charged Σp<sub>T</sub>
  0.40–0.43 GeV per GeV, the same Δφ, Δη and p<sub>T</sub> shapes). The wake remembers how much
  energy the parton gave, not which parton gave it. The same holds in the fluid frame (fig9b), whose
  hardening is about the same for quarks and gluons (direct ⟨p<sub>T</sub>⟩ +0.8 ± 0.2 and
  +1.1 ± 0.3 % at y = 0).
- **Splits** (quark / gluon, 20 / 40 GeV, in / out of plane) change the sizes and reverse no effect; the
  largest contrast, e_threshold 3.0 in (+6 ± 3 %) against out of plane (+27 ± 7 %) in the fluid's
  energy, is 2.8σ and needs more than 4 backgrounds.
- **The smooth Cooper–Frye wake** (fig8; ideal, Boltzmann, direct hadrons, the same in every setting)
  confirms the sampled hadrons' yield changes (e.g. τ_delay 0.5: −11.2 ± 0.5 % against −9.9 ± 1.3 %;
  e_threshold 1.0: −32 ± 3 % against −35 ± 4 %) and resolves the spectral shapes: τ_delay 2.0 softer
  (⟨p<sub>T</sub>⟩ −4.4 to −5.3 %, yields +6 %), τ_delay 0.5 and e_threshold 1.0 slightly harder
  (+1.1 to +1.3 %, +2 to +5 %).
- **Errors.** The 20 events of a job share one background and its 100 hadron samples (common
  seeds): the background's sampling noise is common to them and does not average down within the job.
  It is what makes the wake's away side jagged in fig4 (the same wiggle in every setting, correlation
  0.94–0.99, which cancels in the paired differences). The errors therefore resample whole jobs (16 per
  setting at y = 0), not events; resampling events made the absolute wake's errors 3× too small on the
  away side. (The second run removes this noise.)

**Open: droplets before the energy loss starts.** The first droplets are made at τ = 0.05–0.15 fm/c:
soft partons of MATTER's vacuum stage, before `<Eloss><tStart>` (0.6 fm/c) and before MUSIC's τ₀
(0.4 fm/c). `LiquefierBase::filter_partons` turns every parton below `e_threshold` into a droplet
whenever it is made; nothing checks the energy loss's start time. They carry 7–7.5 % of the baseline's droplet
energy at y = 0 (3–3.5 % with e_threshold 1.0) and enter the fluid at τ<sub>drop</sub> + τ_delay. Whether the
liquefier should wait for tStart (or τ₀) is a physics decision; this scan has them in every setting.

## Files

| file | |
|---|---|
| `run_scan.sh` | the variant XMLs, the production (GPUs, MPS) and the hadronization; `list`, `pilot`, `prod`, `hadronize`, `check`, `all` |
| `scan_summary.py` | every job reduced in parallel processes, merged into `$OUT/summary/scan_summary.npz` |
| `scan_figures.py` | the figures (fig1–fig10; fig10: the wake against the angle to Ψ<sub>2</sub>; fig4b/c: identified wake spectra with the bulk's shape, fig4d: p/π and K/π of wake and bulk, fig3d: the wake's energy centroid and momentum rapidity against τ, fig4e: dN/dΔη at y = 0 and 1.5, fig8b: smooth CF at y = 1.5, fig9/9b: quark against gluon, bjorken and fluid frame) and `summary.json` from the summary |
| `scan_hists.py` | the figures' data as `hist` histograms: `liquefier_scan_hists.pkl` and `liquefier_scan_hists.root` |
| `plot_scan_hists.C` | ROOT macro: the figures from `liquefier_scan_hists.root`, as canvases (`liquefier_scan_canvases.root`) and images |
| `wake_maps.py` | the baseline's (or `--setting`'s) wake and fragments per event in (Δη, Δφ) and p<sub>T</sub> bins, from the hadron files (~15 s, `-j 16`) -> `$OUT/summary/wake_maps_<setting>.npz` |
| `liquefier_wake_maps.ipynb` | the baseline's 2D wake (the diffusion wake at Δφ ≈ π, below 1 GeV) and a toy of the CMS η-separated dijet observable (arXiv:2602.19431) built by adding two single-parton wakes back to back; figures into `figs_rphi/wake_maps/` |
| `liquefier_scan.ipynb` | the figures with their readings, executed on the second run of 4–5 December 2026 (its outputs are the record); rerun, it calls `scan_figures.py` into `figs_rphi/` (git-ignored; `OUT`, `SUMMARY`, `FIGS` to point it elsewhere) |

Related: `../../liquefier_frame_test/` (the three frames on tutorial 06's Au+Au event, LHC Z+jet,
and one quark at a time on an LHC background), `../zjet/wake_scan/` (the Z+jet wake versus
`tau_delay` and `e_threshold`).
