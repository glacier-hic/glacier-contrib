# AuAu-RHIC — the one-stage Au+Au 200 GeV validation of the released jet chain

**Model results, not vetted.** This folder makes and compares the samples of one check: does X-SCAPE's
jet chain as released, on the RHIC bulk medium, give the published Au+Au 0–10 % R<sub>AA</sub>? No
hadronization variants: those studies are on branch `oo_rhic_run` (`analysis/OO-RHIC/hadronization/`,
`auau_calibration/`).

**The plain-Glauber chain only**: 3dMCGlauber strings from all collisions, PythiaGun for the hard process
(no PythiaIsrGun or iMATTER, no `prod_OO_isr/run_prod_oo_isr.py`, `Subtract_hard_momentum` 0), as
`prod_AuAu_0_10_jet` runs it; the chain with initial-state radiation and its Au+Au samples are on branch
`oo_rhic_run`.

## The chain

| | Au+Au (run 1) | p+p reference (PP19) |
|---|---|---|
| medium | 3dMCGlauber + 3D MUSIC, b < 4.7 fm (0–10 % geometric), one MUSIC event reused for 20 (part b: 21) jets. Bulk: the RHIC best fit (MAP) of JETSCAPE's 3D Bayesian calibration (arXiv:2601.17234, Table IV: η/s(T), ζ/s(T), the hydro settings) with this project's string parameters, the RHIC bulk tune (BG 5.0, shadowing 0.45, y-loss nodes 1.6 / 2.15 / 2.15 / 2.15, variance 0.45); T<sub>fo</sub> 150 MeV, no afterburner; initial state: Shen and Schenke's 3D MC Glauber (arXiv:2203.04685) | none |
| hard process | PythiaGun, 200 GeV, `HardQCD:all`, Pythia's ISR and MPI on, FSR off, p̂<sub>T</sub> windows from 5 GeV | the same |
| energy loss | MATTER (Q0 2 GeV, recoils) + LBT with JETSCAPE's Type 3 settings (arXiv:2204.01163: QhatParametrizationType 5, α<sub>s</sub> 0.3, q̂A 10, q̂B 100, LBT α<sub>s</sub> 0.3) | MATTER in vacuum to Q0 1 GeV (`config/pp19_200.xml`) |
| hadronization | Colorless (close-pair shift at its default 1), π⁰, η and resonances decayed, weakly decaying strange hadrons not (`refs/hadronize_pp19_icdecays.xml`); the medium's holes in Colorless's negative pass | the same |
| driver | `prod_AuAu_0_10_jet/run_prod_jet_single.py` with `auau_run1_args.txt` (user XML `config/AuAu_JS_tune_AA22_3d.xml`) | `prod_AuAu_0_10_jet/run_prod_vacuum.py` |

The two hard processes are the same by construction: PythiaGun itself sets `PartonLevel:ISR = on`,
`PartonLevel:MPI = on`, `PromptPhoton:all = on` and the FSR from `<FSR_on>` (0 in both) before the XML's
lines, and neither job changes the PDF or the tune, so the explicit ISR and MPI lines of `pp19_200.xml`
repeat the defaults; `config/AuAu_JS_tune_AA22_3d.xml` writes the same two lines for Au+Au (run 1's job XMLs had only
`HardQCD:all = on`; the job XML is otherwise unchanged, and the partons of a remade run-1 job are bit
identical to the stored ones, see below). Pythia's ISR here is the initial-state shower inside Pythia's hard
event, with no momentum taken from the medium's strings; its MPI add soft partons to the hard event, which
Matter and Colorless treat like the others. What differs is the design: MATTER's Q0 (1 GeV in vacuum, 2 GeV with LBT below it), the
medium, and the |y| < 1 cut on the hardest partons, applied in the Au+Au jobs and to the p+p events offline.

## Running

```bash
./run_validation.sh --out /data/AuAu-RHIC_val --build ~/JetScape/X-SCAPE/build_gpu quick   # one small job each
./run_validation.sh --out /data/AuAu-RHIC_val all          # run 1 (a, b, c), PP19 (pp19, pp19ext)
./run_validation.sh --out /data/AuAu-RHIC_val pythia       # the Pythia 8 references (CPU)
./run_validation.sh --out /data/AuAu-RHIC_val --njobs 1 a  # only the first job of a part (seed 942001)
python fetch_data.py                                       # data/data.json: PHENIX pi0 and STAR jets in p+p (HEPData)
export AUAU_RUN1=/data/AuAu-RHIC_val/run1 PP19_ROOT=/data/AuAu-RHIC_val/pp19 PYTHIA_REFS=/data/AuAu-RHIC_val/pythia
python auau_raa.py -j 12                                   # -> results/auau_raa_run1.json
python pp_ref_check.py -j 6                                # -> results/pp_ref_check.json
jupyter nbconvert --to notebook --execute auau_validation.ipynb --output-dir results --output auau_validation_executed.ipynb
```

**The same run on the 2+1D medium** (X-SCAPE PR #200 built with `USE_FREESTREAM`, free
streaming on the GPU). `--medium 2d` runs parts a, b and c with run 1's seeds, jobs, events, p̂<sub>T</sub>
windows and reuse on TRENTo with JETSCAPE's SIMS tune + free streaming + 2+1D MUSIC
(`auau_run1_args_2d.txt`: `config/AuAu_SIMS_2d_AA22.xml`, TRENTo's own 0–10 %, the same `<Eloss>` block and
hadronization), into `OUT/run1_2d/{a,b,c}`; the p+p references are the same. The notebook overlays its
R<sub>AA</sub> (green circles) when `results/auau_raa_run1_2d.json` exists:

```bash
./run_validation.sh --out /data/AuAu-RHIC_val --medium 2d --n-frag 10 -j 10 a b c  # 78k events, 57 min on an M3 Max
export AUAU_RUN1_2D=/data/AuAu-RHIC_val/run1_2d PP19_ROOT=...                     # PP19 as above (or the OSDF's)
python auau_raa.py --medium 2d -j 12                                             # -> results/auau_raa_run1_2d.json
```

Two differences besides the medium: its energy loss starts at `<Eloss><tStart>` = 0.6 fm/c, inside free
streaming (which ends at 1.46 fm/c), while run 1 started at MUSIC's τ<sub>0</sub> = 0.40 fm/c (X-SCAPE's rule
up to v1.6); and the 2D tune is provisional (`bulk_2d_vs_3d/`: 0.95 × PHOBOS at |η| < 1, 3D 1.03).
`--n-frag 10` gives the ten Colorless fragmentations per event that run 1's stored partons got afterwards.

**The 1M 2+1D campaign** (`/data/AuAu-RHIC_0_10_1M`, made by its own `run_campaign.sh`, with
1,000,800 Au+Au events and a 2.25M-event p+p reference in nine windows), analysed with:

```bash
python auau_raa.py --medium 2d --tag 1m_2d -j 32 \
  --auau-glob '/data/AuAu-RHIC_0_10_1M/auau/gpu*/single_jet_seed*_hadrons_jet_frag.h5' \
  --pp-glob '/data/AuAu-RHIC_0_10_1M/pp/vacuum_jet_seed*_hadrons_jet_frag.h5'   # -> results/auau_raa_1m_2d.json, ~2 min
# the same events with 10 fragmentations (run_campaign.sh rehad: prod_OO_isr/rehadronize_colorless.py
# --n-frag 10 --eta-max 1.5 on every job's stored partons, ~45 min on 44 cores, 40 GB):
python auau_raa.py --medium 2d --tag 1m_2d_nf10 -j 16 \
  --auau-glob '/data/AuAu-RHIC_0_10_1M/rehad_nfrag10/auau/single_jet_seed*_hadrons_jet_frag.h5' \
  --pp-glob '/data/AuAu-RHIC_0_10_1M/rehad_nfrag10/pp/vacuum_jet_seed*_hadrons_jet_frag.h5'  # -> results/auau_raa_1m_2d_nf10.json, ~25 min
```

With 10 fragmentations a p+p file of 22,500 events needs ~3.4 GB per worker (4.4 GB under load), the
Au+Au files ~0.4 GB: `-j 40` ran out of the 125 GB in the p+p phase, `-j 16` peaked at ~64 GB.

**The tracked results.** `results/auau_raa_run1.json`, `results/pp_ref_check.json` and the outputs of
`auau_validation.ipynb` (its figures) are from the stored samples with **10 Colorless fragmentations per
event**: run 1 (78,042 Au+Au events, 323 jobs, made 26–27 November 2026 on the GB10) and PP19 (8 × 20k events,
26 November 2026, production container on the 2 × RTX 3090 box, with its 5–9 GeV extension, 16 × 8k,
27 November 2026, GB10), their stored partons hadronized again ten times each on 27 November 2026 (GB10,
`prod_OO_isr/rehadronize_colorless.py --n-frag 10` with `refs/hadronize_pp19_icdecays.xml`: the same
Colorless as the jobs, the close-pair shift at its default 1, the same decays; the partons, the event records
and the cross sections are those of the jobs), and the Pythia 8 references (2 × 8 × 20k events, 26 November
2026). The samples of an event are averaged before any sum. With one fragmentation per event (the jobs' own
hadrons) the hadron R<sub>AA</sub> of bins that a few high-weight events carry scatters far more than its
quoted error (ten single-fragmentation passes of the same events spread, e.g., from 0.15 to 0.45 for pions at
12–14 GeV), so the ten fragmentations matter for the hadron panels; the jets move within their errors. A new
production makes such samples directly: `run_validation.sh --n-frag 10 all`. The notebook needs no event files:
with the two JSON files present it only draws, and it runs `auau_raa.py` / `pp_ref_check.py` only for a missing
one. To redo them from one's own events, run the samples with `run_validation.sh`, set `AUAU_RUN1`, `PP19_ROOT`
and `PYTHIA_REFS` as above, remove (or move) the two JSON files and run the scripts or the notebook. The JSON
files record their inputs symbolically (`$AUAU_RUN1/*/*_hadrons_jet_frag.h5`), not as local paths.

`run_validation.sh --help` lists the parts with their seeds, jobs, events and p̂<sub>T</sub> windows (as the
stored samples were made: run 1 a 100 × 200 events, b 143 × 294, c 80 × 200, 78k events; PP19 8 × 20k plus
16 × 8k at 5–9 GeV; Pythia 2 × 8 × 20k). Paths come from options or the environment (`--out` / `OUT`,
`--build` / `XSCAPE_BUILD`); finished jobs are skipped, so the same command resumes. Au+Au runs on one GPU
through `prod_AuAu_0_10/run_jobs.sh` with CUDA MPS (6 jobs at a time), p+p and Pythia on the CPU.
Arguments after `--` go to the drivers (e.g. `-- --xml-set Eloss/Lbt/colour_tags=1`).

**macOS (Metal).** The launchers run there as they are: `--mps` is left out, and the p+p and Pythia jobs
are started without `xargs -I`. To set by hand: six Au+Au jobs at a time with three threads each suit a
CUDA box; on an M3 Max (16 cores, 64 GB) that oversubscribes the cores and takes about 53 GB, so use `-j 3`
or `-j 4` for the Au+Au parts. `-j` also sets the p+p and Pythia jobs at a time, so run those parts with a
command of their own (default 10). The `pythia` part needs Pythia 8's Python module in the Python that runs
it: `pythia8` (in the production image) or the PyPI wheel `pythia8mc`, which `refs/pythia_ref.py` imports
as a fallback. The wheel pinned in `utils/analysis_env/requirements_pythia.txt` (8.312.1, the version of the
stored references) exists for Python 3.9 to 3.12 on Apple silicon only; for Python 3.13 there are wheels
from 8.313 on, which is another Pythia version than the references. Without the module only that part
fails. A failed job is reported as a line `FAILED: <seed>`; the launcher itself still exits with 0, so look
for such lines. A Mac job does not reproduce a Linux job (see "Checking a remade job").

### Options of the launchers

| script | option | default | what it does |
|---|---|---|---|
| both | `--out DIR` | `$OUT` (required) | output root: `run_validation.sh` → `DIR/run1/{a,b,c}`, `DIR/pp19/{main,ext}`, `DIR/pythia/…`, the quick test in `DIR/quick/`; `run_bulk.sh` → `DIR/bulk` (`DIR/quick/bulk`) |
| both | `--build DIR` | `$XSCAPE_BUILD`, else the drivers' (`$JETSCAPE_BUILD` or the checkout's `build_gpu`) | the X-SCAPE build tree |
| both | `-j N` | Au+Au and bulk 6 (one GPU, CUDA MPS); p+p and Pythia 10 (CPU) | jobs at a time |
| both | `--dry-run` | off | print the commands, run nothing |
| both | `-- ARGS…` | none | passed on to the drivers after the settings (`run_validation.sh`: Au+Au and p+p, not Pythia) |
| `run_validation.sh` | `-- --file-uuid STORED.h5` (with `--njobs 1` and the job's part) | a new identifier per job | remake one stored job exactly: the driver takes the stored file's identifier, so its fragmentation seeds repeat; refuses to overwrite an existing output (section "Checking a remade job") |
| `run_validation.sh` | `PART…` | (required) | `a`, `b`, `c` (run 1), `pp19`, `pp19ext`, `pythia`, `all` (= a b c pp19 pp19ext), `quick` (one small job of a, pp19, pythia); seeds, jobs, events and windows in `--help` |
| `run_validation.sh` | `--njobs N` | all of the part | only N jobs of each part |
| `run_validation.sh` | `--first-job K` | 0 | start with job K (seed = first seed + K) |
| `run_validation.sh` | `--n-frag N` | 1 (run 1 and PP19 were made so; `quick` stays at 1) | Colorless fragmentations per event in the job, Au+Au and p+p alike; `auau_raa.py` averages the samples of an event (weight 1/N) before any sum. Sample 0 is the fragmentation an N = 1 job gives. The hadrons grow N-fold, the partons not (p+p jet file +45 % for N = 3) |
| `run_validation.sh` | `--bulk` | off (the jobs get `--no-bulk-hadrons`, though the driver's default is on) | Au+Au: also the bulk hadrons (`--bulk-hadrons`, section "Bulk hadrons") |
| `run_validation.sh` | `--bulk-eta-max X` | the jet files' 1.5 | with `--bulk`: keep only bulk hadrons with \|η\| < X; 0: full acceptance |
| `run_validation.sh` | `--bulk-oversample N` | 1 | with `--bulk`: N independent bulk samples per jet event |
| `run_bulk.sh` | `quick` or a number | (required) | one job of 2 hydro events, or that many hydro events |
| `run_bulk.sh` | `--per-job N` | 10 | hydro events per job |
| `run_bulk.sh` | `--oversample N` (or `--bulk-oversample N`) | 1 | iSS samples per hydro event |
| `run_bulk.sh` | `--first-seed S` | 950001 | seed of the first job (job k: S + k) |
| `run_bulk.sh` | `--eta-max X` | all | keep only hadrons with \|η\| < X in the bulk files |

The driver's options (`--n-frag`, `--reuse`, `--bulk-*`) are listed in `prod_AuAu_0_10_jet/README.md`.

**Time on the GB10** (one GPU, 20 cores): run 1 about 3.2 h (a 53 min, b 99 min, c 40 min with 6 jobs at a
time), PP19 and its extension well under an hour on the CPU, Pythia a few minutes; the quick test half a
minute. **The stored samples** (GB10): run 1 in `~/prod/AuAu-RHIC_runs/run1/{a,b,c}` (made with
`X-SCAPE/build_gpu`, branch `oo_rhic_run`), PP19 in `~/prod/AuAu-RHIC_hadtests/from3090/pp19_icdecays` (made in
the production container on the 2 × RTX 3090 box) and its extension in
`~/prod/AuAu-RHIC_hadtests/pp19_icdecays_ext` (GB10), Pythia in `~/prod/OO-RHIC_pp_refs`.

## What is compared

`auau_raa.py`: R<sub>AA</sub> = Σ<sub>AA</sub> w dN/dp<sub>T</sub> / Σ<sub>pp</sub> w dN/dp<sub>T</sub> over the hard
event's hadrons (one hard scattering per Au+Au event, w = σ<sub>window</sub>/N<sub>window</sub>), the medium's holes
subtracted at hadron level (Colorless's negative hadrons): pions (PHENIX's |η| < 0.35 and STAR's |y| < 0.5),
(h⁺+h⁻)/2 at |η| < 0.5, charged jets R = 0.2, 0.3, 0.4 in STAR's definition (the 5 GeV leading track on the
Au+Au jets only) and full jets R = 0.4; errors with the events of one reused MUSIC event as one group.
**Hole subtraction** as in JETSCAPE's paper (arXiv:2204.01163, Sec. III B, eq. 28): Colorless hadronizes the
shower partons with the recoils, and the holes separately into negative hadrons (pstat −1); jets are clustered
from the positive hadrons and the negative hadrons within ΔR < R of the axis are subtracted (spectra: positive
minus negative). The script has no other mode and stops on a medium file without negative hadrons (the
parton-level subtraction belongs to the chain with initial-state radiation, branch `oo_rhic_run`). The 5 GeV
leading-charged-track requirement on the STAR charged jets follows the paper (Sec. V F, "in the same way as done
in the experiment"); as in STAR's R<sub>AA</sub><sup>Pythia</sup> it is put on the Au+Au jets only, and the
variant with the cut on both sides is stored as well (`chjet_R*_lead5`).
`pp_ref_check.py`: PP19 and Pythia 8 (Monash, STAR's Detroit tune) against the measured p+p spectra.
`auau_validation.ipynb` (tracked with its outputs): Figure 1 hadrons against PHENIX π⁰, STAR π±
and STAR h±; Figure 2 charged jets against STAR; both with JETSCAPE's published Type 3 curve (2204.01163
Fig. 14); Figure 3 the p+p reference against the p+p data and Pythia 8.

## The event data on the OSDF

All event files behind the notebook are public on the OSDF at
`osdf:///fno4hic/RHIC/AuAu200_eloss_validation/` (7.7 GB, 363 files, uploaded 2 December 2026, with a
README; reading needs no login). They are the jet files (`*_hadrons_jet_frag.h5`) only: **no bulk hadrons**
(the stored run has none), no logs or job summaries.

| folder | what | size | variable |
|---|---|---|---|
| `AuAu_0_10_AA22_nfrag10/` | run 1 (parts a, b, c together): 323 files, 78,042 Au+Au events, 10 Colorless fragmentations per event | 5.1 GB | `AUAU_RUN1` |
| `pp_PP19_nfrag10/` | PP19 with its 5–9 GeV extension: 24 files, 288,000 p+p events, 10 fragmentations per event | 2.3 GB | `PP19_ROOT` |
| `pp_pythia8/default/`, `pp_pythia8/detroit/` | Pythia 8 Monash and STAR's Detroit tune: 8 files and 160,000 events each | 137 MB, 123 MB | `PYTHIA_REFS` (= `pp_pythia8`) |

From the js-contrib checkout's root (`utils/remote_transfer/js_osdf.py` makes its own Python environment on
its first run; in the Mac wheel the same command is `xscape-osdf`):

```bash
python utils/remote_transfer/js_osdf.py download RHIC/AuAu200_eloss_validation --to /data      # everything, 7.7 GB
python utils/remote_transfer/js_osdf.py download RHIC/AuAu200_eloss_validation/pp_pythia8 --to /data   # or one folder
V=/data/AuAu200_eloss_validation
export AUAU_RUN1=$V/AuAu_0_10_AA22_nfrag10 PP19_ROOT=$V/pp_PP19_nfrag10 PYTHIA_REFS=$V/pp_pythia8
cd contribs/PyJetscape/example/analysis/AuAu-RHIC
python auau_raa.py -j 12              # -> results/auau_raa_run1.json
python pp_ref_check.py -j 6           # -> results/pp_ref_check.json
```

`auau_raa.py` and `pp_ref_check.py` read the files directly in each folder or one level below it (as
`run_validation.sh` writes them), and the Pythia folders under either name (`default`, `detroit` or
`pythia8_<tune>_icdecays`); with these files they give the tracked result files again (`auau_raa_run1.json` up to
the recorded file pattern). Move the tracked files away first: the notebook only redraws when they exist.

## Results

**Model results, not vetted.** The chain as described above: X-SCAPE's MATTER + LBT with JETSCAPE's Type 3
settings on the RHIC bulk medium (3dMCGlauber + 3D MUSIC), Colorless as released (`close_pair_shift` 1), the
holes subtracted at hadron level; the stored samples above.

- **Charged jets** (Figure 2): R<sub>AA</sub> of about 0.14–0.27 for R = 0.2, 0.3 and 0.4 from 10 to 30 GeV,
  rising slowly with p<sub>T,jet</sub> (0.19 → 0.27 for R = 0.2, 0.14 → 0.26 for R = 0.4); STAR's points rise
  from about 0.2 to 0.35–0.38 over that range. From 10 to 20 GeV the model is inside STAR's systematic band for
  all three R; from 20 to 30 GeV it is inside the band for R = 0.3 and 0.4 and below it for R = 0.2, and below
  STAR's points for all R (0.25–0.27 against 0.29–0.38); in the 8–10 GeV bin (STAR's "biased" region) it is
  below the band for all three R (0.09–0.14). It lies below JETSCAPE's published Type 3 curve (2204.01163
  Fig. 14) by 0.02–0.12, about 0.05 typically above 10 GeV, most for R = 0.4 at 10–12 GeV. The hole subtraction
  lowers the charged-jet R<sub>AA</sub> by 2–13 % (most for R = 0.4).
- **Hadrons** (Figure 1): pions (|η| < 0.35) of about 0.17–0.34 from 5 to 20 GeV, in line with PHENIX's π⁰ in
  every bin within about one combined uncertainty (model, statistical and type B); within about 0.05 of
  JETSCAPE's pion curve except at 8.5–9 and 18–20 GeV, where the model's errors are large.
  At |y| < 0.5 the model's π<sup>±</sup> (0.20–0.27) is below STAR's 0–12 % π<sup>±</sup> (0.27–0.32) by up to 0.1,
  up to about twice STAR's systematic uncertainty. Charged hadrons are about 0.20–0.25 from 5 to 15 GeV, close
  to STAR's 0–5 % points: below them by about 0.05 at 5–7 GeV, above by 0.06 at 7–8 GeV, within their errors
  at 8–10 GeV. One pion point
  (8.5–9 GeV) still has few contributing Au+Au events (open marker).
- **The p+p reference** (Figure 3): PP19 over the measured p+p spectra rises with p<sub>T</sub>: for pions from
  0.8–0.95 at 6 GeV to 1.15–1.6 above 9 GeV (STAR π<sup>±</sup> and PHENIX π⁰), above the data's 10–25 %
  uncertainty there; for charged hadrons 0.77–1.0 at 6–10 GeV. Pythia 8 (Monash, Detroit; 160k events each)
  scatters by similar amounts with larger errors. PP19's charged jets (underlying event subtracted) over
  Pythia 8's are 0.82–1.24.
- **The 2+1D medium** (green circles in Figures 1 and 2; `results/auau_raa_run1_2d.json`, 78,042 events, 323
  jobs, made 3 December 2026 on an M3 Max with `--medium 2d --n-frag 10 -j 10` in 57 min): less suppression
  than run 1 in almost every bin, R<sub>AA</sub> typically 1.2–1.4 times run 1's (two pion bins with large
  errors, 8.5–9 and 18–20 GeV, below). Charged jets (STAR's definition) 0.20 → 0.34 for R = 0.2 and
  0.12 → 0.33 for R = 0.4 from 8 to 30 GeV, close to STAR's points and JETSCAPE's published Type 3 curve
  (itself on a 2+1D medium, TRENTo + VISHNU), mostly within STAR's systematic band (above it for R = 0.2 at
  16–20 GeV); full jets
  R = 0.4 0.30–0.36. Pions (|η| < 0.35) 0.21–0.36 and (h⁺+h⁻)/2 0.27–0.33, at or above STAR's points and above
  PHENIX's π⁰ (about 0.2) by about 0.1. Not a like-for-like comparison of the media: this energy loss starts
  at 0.6 fm/c, inside free streaming, run 1's at 0.40 fm/c (see "Running"); the 2D tune is provisional and
  its multiplicity at |η| < 1 is 0.95 × PHOBOS against 3D's 1.03 (`bulk_2d_vs_3d/`).
- **The 1M 2+1D campaign**, drawn twice in Figures 1 and 2:
  - cyan triangles: `results/auau_raa_1m_2d.json`, the jobs' own single fragmentation;
  - magenta diamonds: `results/auau_raa_1m_2d_nf10.json`, the same events fragmented 10 times.

  Figure 2b compares their statistical errors.
  - **Sample:** 1,000,800 Au+Au events in 1,112 jobs and 2,250,000 p+p events in 100 jobs, made
    5 December 2026 on the 2 × RTX 3090 box in 4 h 10 min. The campaign's folder and script, with
    every setting, are in `/data/AuAu-RHIC_0_10_1M` (README, `run_campaign.sh`).
  - **Settings:**
    - `config/AuAu_SIMS_2d_AA22_v2.xml`: the corrected TRENTo k and d<sub>min</sub>; at 0–10 % this is
      within the errors of v1.
    - The same energy loss (from 0.6 fm/c) and hadronization as run 1.
    - Nine windows (5–7 … 30–40, 40–80 GeV) with 111,200 events each, and reuse 18.
    - Its own p+p reference in the same windows: PP19's settings, with the parton cut in the jobs.
    - **One** Colorless fragmentation per event in the jobs; the bulk is in the jobs' files too.
    - Then **10 fragmentations** per event, Au+Au and p+p, from the stored partons (`run_campaign.sh
      rehad`, 5 December 2026). This is no new hydro or energy loss: the same events, with new
      fragmentation seeds.
  - **Agreement:** every observable agrees with the 2+1D run 1 within the errors.
  - **With 10 fragmentations** (magenta):
    - Pions (|η| < 0.35) rise smoothly from 0.26 to 0.33 between 5 and 20 GeV (± 0.008–0.020).
    - (h⁺+h⁻)/2 rises from 0.27 to 0.32 (± 0.005–0.008).
    - Charged jets (STAR's definition) rise from 0.19 to 0.35 for R = 0.2 and from 0.11 to 0.33 for
      R = 0.4 between 8 and 30 GeV (± 0.002–0.006).
    - Full jets R = 0.4 rise from 0.28 to 0.36 between 10 and 50 GeV (± 0.003–0.008).
    - Pions are still about 0.08 above PHENIX's π⁰, and the hadrons at or above STAR's points.
  - **What the fragmentations buy** (Figure 2b):
    - With one fragmentation, the hadrons are hardly more precise than the 78k-event run 1, which
      had ten: pions ± 0.02–0.04, (h⁺+h⁻)/2 ± 0.013–0.021. A hadron above 5 GeV is a rare
      fragment, so with one fragmentation per event its noise dominates.
    - Ten fragmentations make the hadron errors 3 times smaller (n<sub>eff</sub> × 8). The charged
      jets with STAR's leading-track cut gain 2–3 times; full jets, set by the partons, gain little.
    - The p+p reference behaves the same way. With one fragmentation per event, the 2.25M-event
      sample had a smaller n<sub>eff</sub> for the 5–6 GeV hadrons than PP19 (288k events,
      10 fragmentations).
    - So the fragmentations cost little: ~45 min of CPU and 40 GB, against 3.5 h of GPU production.
  - **Bulk + jet together:** the jobs' own folders are the experiment-like setup: each event's single
    fragmentation with its bulk sample. The 10-fragmentation files pair with the jobs' bulk files
    too, when both sit in one folder (they carry the job's `source_uuid` and `units/bg_unit`). The 10
    fragmentations are then oversamples of one event, sharing its bulk and partons, not 10 events.
    Average them per event and take the errors from the event-to-event spread, not from the reader's
    compound-Poisson default. See the campaign README, "Using the files".
  - **Bulk:** charged dN/dη at |η| < 0.5 is 560, and ⟨p<sub>T</sub>⟩ of π, K and p is 0.48, 0.74 and 1.13 GeV.

## Bulk hadrons

The medium of this chain does not respond to the jet (no liquefier, no second hydro leg), so its bulk hadrons
are the unmodified background event. Two ways to get them, both iSS in the job on MUSIC's freeze-out surface
(`config/hadronize.xml`'s iSS settings, those of `hadronize.py`), both writing `<stem>_hadrons_bulk_bg.h5`:

- **Bulk samples alone**: `run_bulk.sh` runs run 1's medium (`config/AuAu_JS_tune_AA22_3d.xml`: its string and hydro settings,
  b < 4.7 fm), MUSIC, the surface and iSS, and writes the bulk hadrons only (`run_prod_jet_single.py
  --bulk-only`: no hard process, no energy loss; one unit per hydro event with `--oversample` samples).
  `./run_bulk.sh --out DIR quick` is one job of two hydro events, `./run_bulk.sh --out DIR 300` 300 hydro
  events in jobs of 10. No analysis script or notebook goes with it. Where the number on the bulk comes from:
  at mid-rapidity the bulk with these settings agrees with PHOBOS to about 10 % (charged dN/dη 1.04–1.06 ×
  PHOBOS in two centrality classes, `bulk_tune/auau_bulk_phobos.ipynb` on branch `oo_rhic_run`). That comes
  from one 300-event sample of 25 November 2026 (on the RTX box), made with the chain with initial-state
  radiation run without the hard-momentum subtraction, with the same 3dMCGlauber and MUSIC settings as run 1
  (that sample had the hard-pair string veto off; in this chain no hard scattering is registered in
  3dMCGlauber, so the veto, 1 from the main XML, does nothing). It has not been repeated with this chain;
  `run_bulk.sh` is there to do that.
- **Bulk next to the jet hadrons**: the driver (`run_prod_jet_single.py`) writes them **by default**, so that a
  job gives all hadrons of the event and a real event subtraction with the bulk can be done;
  **`run_validation.sh` does not** (it passes `--no-bulk-hadrons`, so it repeats the stored run-1 files and
  their cost); `run_validation.sh --bulk [--bulk-eta-max X] [--bulk-oversample B]` turns them on. B (default
  1) independent iSS samples per jet event: iSS samples each MUSIC event `reuse` times and jet event i gets
  sample i mod reuse (further passes over the same surface, with their own seeds, for B > 1), so jet events
  that share a hydro event have independently sampled bulk hadrons from the same medium. The jet file's
  `units/bg_unit` pairs the two files in `jetscape.hadrons_h5.HadronFileReader` (`background_event`,
  `hist("bulk_bg", ...)`). The bulk file gets the jet file's acceptance unless `--bulk-eta-max` says
  otherwise (\|η\| < 1.5 with the run-1 settings; `0` for full acceptance). Pairing with F fragmentations
  (`--n-frag`): combined sample k uses fragmentation k mod F and bulk sample k mod B. The bulk leaves the jet
  file as it is (the same partons bit for bit, the same Colorless seeds: `check_stored.py` on one job), and
  iSS is seeded per hydro event from the job seed, so a rerun repeats the bulk as well. The stored run-1 files (78k events) have
  no bulk; a rerun of their seeds with `--bulk` gives the same media and partons, plus the bulk. A subtraction
  with the bulk file is an additional, experiment-style option; it does not replace the hole subtraction of
  the validation.

**Decays** differ between the two files, which matters for a subtraction: iSS (EOS 91, the SMASH list,
`decay_smash_list` 1) decays the resonances and keeps π⁰, η, Σ⁰, K⁰/K̄⁰ (as K⁰, not K⁰<sub>S</sub>/K⁰<sub>L</sub>),
Λ, Σ<sup>±</sup>, Ξ and Ω stable; Colorless with `refs/hadronize_pp19_icdecays.xml` (Pythia, τ<sub>0</sub> < 10 mm decays)
also decays π⁰, η and Σ⁰, writes K⁰<sub>S</sub>/K⁰<sub>L</sub>, and keeps K⁰<sub>S</sub>, K⁰<sub>L</sub>, Λ, Σ<sup>±</sup>, Ξ and
Ω stable. Charged hadrons from η decays are therefore in the jet file only; decay the bulk's π⁰, η and Σ⁰ the
same way first, or use only species both treat alike.

**Cost** (GB10, one job of 20 jet events with reuse 20, seed 942001): about 2.7 s more per hydro event (surface
and iSS with 20 samples), i.e. about 0.14 s per jet event on top of about 0.5 s, about +28 % for the job; the
bulk file is about 200 kB per jet event and bulk sample at full acceptance and about 90 kB at \|η\| < 1.5
(the jet file about 25 kB).

## Checking a remade job against the stored one

```bash
STORED=~/prod/AuAu-RHIC_runs/run1/a/single_jet_seed942001_hadrons_jet_frag.h5   # e.g. run 1, part a, first job
./run_validation.sh --out NEWOUT --njobs 1 a -- --file-uuid $STORED            # the same job, the stored file's identifier
python check_stored.py NEWOUT/run1/a/single_jet_seed942001_hadrons_jet_frag.h5 $STORED --build BUILD
```

"Identical" means: with the same seed, settings and file identifier (`--file-uuid`, which takes the stored
file's `source_uuid`) a remade job repeats the stored file in every dataset, partons, initiators, the
per-event records and the hadrons. `check_stored.py` then compares the files dataset by dataset and lists the
attributes that legitimately differ (host, build and working paths, wall times, the record of the reuse).
Without `--file-uuid` a rerun does not repeat its hadrons (the drivers seed Colorless per event from the job's
file identifier, a new random UUID per run); `check_stored.py` then replays the stored hadronization on the new
partons instead, which also serves for files made before `--file-uuid` existed. Two limits: since X-SCAPE
`hadronization_fixes` (LBT's colour tags off by default) the Au+Au partons differ in their colour tags, which
Colorless does not read (with `-- --xml-set Eloss/Lbt/colour_tags=1` they repeat in every column); and files
made in another build environment are not reproduced on this machine: the PP19 set made in the production
container on the 2 × RTX 3090 box (x86_64) diverges on the GB10 (aarch64): in a rerun of one of its jobs with
the same seed only 12,243 of 20,000 events had the same p̂<sub>T</sub>, three of the ten windows diverging; its
extension, made on the GB10, is reproduced exactly.

Measured on 2 December 2026 with run-1 job 942001 (200 events, made on the GB10): on an x86_64 Linux box
(CUDA) the rerun has the same strings per hydro event and the same p̂<sub>T</sub> to one part in 10⁶, but
the parton showers differ event by event (the same parton count in 39 of 200 events). **On macOS (Metal)
the medium itself differs**: 3dMCGlauber produces other strings from the same seed (for example 962 against
727 in the first hydro event), so a Mac job is statistically equivalent to a Linux job but never reproduces
it, and a Mac medium cannot be matched to a Linux one by its seed. The likely cause, not verified, is that
3dMCGlauber draws its random numbers through the C++ standard library's distributions, which differ
between macOS and Linux.

## Planning a production: events per p̂<sub>T</sub> window

`pthat_pilot.py` and `pthat_alloc.py` work out, from a finished sample (the pilot, e.g. run 1), how many
events each p̂<sub>T</sub> window of a new production needs, for example a calibration with many design
points. The goal: the model's R<sub>AA</sub> error stays below a fraction κ of the data's error in every bin
compared with data, at the lowest cost. Model results, not vetted.

```bash
export AUAU_RUN1=... PP19_ROOT=...            # as for auau_raa.py (or --auau-glob / --pp-glob, --medium 2d)
python pthat_pilot.py -j 24                   # once, ~2 min: per-event rows -> data/pthat_pilot_run1.npz
python pthat_alloc.py --smooth                # seconds: kappa 0.4, every observable with data
python pthat_alloc.py --smooth --kappa 0.5 --skip pion --json data/alloc.json
python pthat_alloc.py --smooth --pt-min pion=10       # targets of an observable only from 10 GeV up
```

**What it computes.** For windows k (cross section σ<sub>k</sub>, N<sub>k</sub> events) and bin b,
Y<sub>b</sub> = Σ<sub>k</sub> σ<sub>k</sub> m<sub>kb</sub> and Var(Y<sub>b</sub>) = f<sub>b</sub>
Σ<sub>k</sub> σ<sub>k</sub>² v<sub>kb</sub> / N<sub>k</sub>. Here m<sub>kb</sub> and v<sub>kb</sub> are the
per-event mean and variance of the bin entry in window k (holes subtracted, fragmentations averaged; the
rows `auau_raa.py` sums), and f<sub>b</sub> is the inflation from hydro reuse. The relative variance of
R<sub>AA</sub> is the Au+Au part plus the p+p part, and both fall as 1/N<sub>k</sub>.

The targets are σ<sub>model</sub> ≤ κ σ<sub>data</sub> in every bin with data:
- PHENIX π⁰ (`pion`), STAR π<sup>±</sup> (`pion_star`), STAR h<sup>±</sup> (`had_star`) and STAR's charged
  jets (`chjet_R*_star`).
- σ<sub>data</sub> is stat ⊕ point-to-point syst; global normalisations are left out.

It prints:
- per window: σ<sub>k</sub>, the step to the next window, and N<sub>k</sub>.
- per bin:
  - where the variance comes from: the Au+Au and p+p shares, n<sub>eff</sub>, and the window that carries
    most of it;
  - the lowest window's share of the yield.
- three allocations:
  - the pilot's own;
  - Neyman at the pilot's cost: N<sub>k</sub> ∝ σ<sub>k</sub> √(Σ<sub>b</sub> v<sub>kb</sub> /
    (Y<sub>b</sub>² T<sub>b</sub>));
  - the cheapest Au+Au and p+p counts that meet every target: a small convex program, solved with scipy.

**`--smooth`** (use it). A low window's contribution to a high bin rests on a few events. In run 1, 0–4
events of the 5–7 GeV window carry the Au+Au pions at 6.5–10 GeV, and one of them is 31 % of the 8.5–9 bin.
So the pilot's variance for those bins is noise, and a bin without such an event shows none at all. With
`--smooth`, each window's pT shape and the size of one entry come from p+p, which has hundreds of entries
per bin, scaled by the bin's R<sub>AA</sub>. This assumes the suppression does not depend on the window.

**Run 1 (3D, Type 3) as the pilot** (4 December 2026, `--smooth`, p+p cost 0.05 × Au+Au):

| Au+Au events needed per design point | κ = 0.4 | κ = 0.5 |
|---|---|---|
| all targets, with PHENIX's 0.5 GeV π⁰ bins | 1.13 M | 725k |
| STAR π<sup>±</sup>, h<sup>±</sup> and jets (`--skip pion`) | 141k | 91k |
| STAR charged jets only (`--skip pion,pion_star,had_star`) | 36k | – |
| PHENIX π⁰ from 8 GeV and the jets (`--skip pion_star,had_star --pt-min pion=8`) | 1.13 M | 725k |
| PHENIX π⁰ from 10 GeV and the jets (`--skip pion_star,had_star --pt-min pion=10`) | 225k | – |

How the `--skip pion` result at κ = 0.4 compares with run 1, per window:

| window [GeV] | Au+Au, run 1 | Au+Au, target | p+p, PP19 | p+p, target |
|---|---|---|---|---|
| 5–7 | 10,000 | 63,400 | 80,000 | 195,000 |
| 7–9 | 16,000 | 29,900 | 80,000 | 84,000 |
| 9–11 | 8,000 | 17,200 | 16,000 | 44,600 |
| 11–14 | 8,000 | 15,000 | 16,000 | 36,100 |
| 14–18 | 8,000 | 9,400 | 16,000 | 21,300 |
| 18–23 | 8,000 | 4,100 | 16,000 | 8,800 |
| 23–30 | 8,000 | 1,300 | 16,000 | 2,600 |
| 30–40 | 8,000 | 400 | 16,000 | 500 |
| 40–55 | 2,000 | 400 | 16,000 | 400 |
| 55–80 | 2,000 | 400 | 16,000 | 400 |

- **PHENIX's π⁰ drives the cost.** Its 0.5 GeV bins (about 13 % errors at 7–10 GeV) need 5–10 times more
  events than all the other targets. In a likelihood, use wider bins there, or the points above 10 GeV.
- **The jets are over-served.** Run 1 reaches σ<sub>model</sub> ≤ 0.32 σ<sub>data</sub> in every jet bin.
- **The hadrons need the low windows.** Run 1's own counts are too high above 18 GeV and too low at 5–11 GeV.
  Redistributing the same 78k events (Neyman) lowers the worst bin from 2.1 to 1.4 times its target.
- **p+p** needs about 1.4 × PP19, mostly at 5–7 GeV. It is shared by all design points, so make it larger.
- **Window edges:**
  - σ drops by 2.6–8.5 between neighbouring windows below 40 GeV.
  - The windows above 40 GeV give ≤ 8 % of the 25–30 GeV jet bin and 2–3 % of the top pion bins. 55–80
    contributes nothing: drop it, or merge 40–80 into one window.
  - The 5–7 window gives 30–40 % of the 5–6 GeV hadrons. How much would come from below 5 GeV cannot be
    seen in a pilot that starts there: check it with a small p+p sample with a 3–5 GeV window.
- **Limits:**
  - One pilot is one design point, and the variances depend on the quenching. Allocate with pilots at the
    strongest and the weakest coupling, and take the larger N<sub>k</sub>.
  - The cost per event is taken as the same in every window (`--cost` for others).
  - The drivers use window i mod K for event i, so unequal counts per window need parts with nested window
    lists (as run 1's a, b, c). A window repeated within one `--pthat-bins` list is not supported:
    `auau_raa.collect` would count its cross section once.

## Files

| file | |
|---|---|
| `run_validation.sh` | the launcher: run 1 (a, b, c), PP19 (pp19, pp19ext), Pythia 8, quick test; `--bulk` for the bulk hadrons; `--medium 2d` for run 1's parts on the 2+1D medium |
| `run_bulk.sh` | bulk samples of run 1's medium and nothing more (`run_prod_jet_single.py --bulk-only`), quick test and size |
| `bulk_2d_vs_3d/` | central dN_ch/dη of the 2+1D medium (TRENTo SIMS + free streaming, X-SCAPE PR #200) against this 3D chain and PHOBOS: samples, analysis, notebook (its own README) |
| `../../config/AuAu_JS_tune_AA22_3d.xml` | run 1's user XML (moved to `config/` so that it can be used directly): `config/AuAu_MCGlauber_MUSIC_0_10_jet.xml` with run 1's settings in place (the RHIC bulk tune's 3dMCGlauber parameters, b < 4.7 fm, the MUSIC grid, JETSCAPE's Type 3 MATTER + LBT, Pythia's ISR and MPI lines explicit) |
| `auau_run1_args_2d.txt` | the same for the 2+1D medium (`config/AuAu_SIMS_2d_AA22.xml`, free streaming on the GPU) |
| `auau_run1_args.txt` | run 1's driver options for `run_prod_jet_single.py` (the user XML above, the parton rapidity cut, the hadronization XML, the acceptance); the physics settings are all in the XML |
| `auau_raa.py`, `pp_ref_check.py` | the Au+Au R<sub>AA</sub> and the p+p comparison → `results/` |
| `auau_validation.ipynb` | the notebook, tracked with its outputs (the figures of the stored samples); further executed copies go to `results/` (git-ignored) |
| `results/` | the results the notebook draws, tracked: `auau_raa_run1.json`, `pp_ref_check.json` (the stored samples), `auau_raa_run1_2d.json` (the 2+1D run), `auau_raa_1m_2d.json` and `auau_raa_1m_2d_nf10.json` (the 1M 2+1D campaign, 1 and 10 fragmentations); executed notebook copies there are git-ignored |
| `pthat_pilot.py`, `pthat_alloc.py` | events per p̂<sub>T</sub> window for a new production, from a pilot sample: the per-event rows (→ `data/`, git-ignored), then the allocation against the data's errors (section above) |
| `check_stored.py` | a remade job against the stored one: dataset groups and the replay |
| `fetch_data.py` | HEPData tables of the p+p spectra → `data/` (git-ignored) |
| `_auau_paths.py` | this folder and `../OO-RHIC` on `sys.path`: the jet, stitching and histogram code of `oo_analysis_rhic.py`, `oo_bias.py` and `hstat.py` is reused |
| `refs/` | `star_auau200_chjet/`, `phenix_auau200_pi0/`, `star_auau200_hadrons/` (with STAR's p+p spectra), `jetscape_2204_fig14/`: the data and JETSCAPE's curves with their extraction scripts; `pp19_200.xml`, `hadronize_pp19.xml` (π⁰, η undecayed), `hadronize_pp19_icdecays.xml`; `pythia_ref.py` (standalone Pythia 8) |

Further local notes go to a git-ignored `phys_readme.md` next to this file.
