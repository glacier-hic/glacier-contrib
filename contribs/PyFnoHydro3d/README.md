# PyFnoHydro3d

`PyFnoHydro3d`: a 3+1D hydro module (a Python `FluidDynamics`) whose evolution comes from a
hydro-evolution file, MUSIC's production file or a prediction of glacier-ml-fno's 3+1D FNO
(`workflow_torch/predict.py`), and whose freeze-out surface is built by X-SCAPE's
SurfaceFinder. It is the hadronic validation of the FNO: a MUSIC event and its FNO
prediction go through the same freeze-out and hadronization, so their hadrons differ only
through the predicted (e, v).

```bash
pip install -e .               # in a clone of glacier-contrib (pyglacier with its compiled core first)
```

```python
from pyfnohydro3d import PyFnoHydro3d, EvolutionFile, HotQcdEos, surface_summary

evo = EvolutionFile("AuAu_0_10_v1_test_0001.h5")       # or AuAu_0_10_v1_test_0001_U800_s2_best.h5
eos = HotQcdEos.from_attrs(evo.attrs)                   # MUSIC's hotQCD table (EOS 91 here)
hydro = PyFnoHydro3d()
hydro.load(evo.event(0), evo.grid, eos)                 # bulk_info: e, T, P, s, vx, vy, vz
surface = hydro.surface(T_sw=0.15)                      # (N, 32), SURFACE_CELL_COLUMNS: what iSS reads
print(surface_summary(surface, evo.event(0), evo.grid, eos))
```

| file | what |
|---|---|
| [`python/pyfnohydro3d/hydro.py`](python/pyfnohydro3d/hydro.py) | `PyFnoHydro3d` (`load`, `surface`), `limit_speed` |
| [`python/pyfnohydro3d/eos.py`](python/pyfnohydro3d/eos.py) | `HotQcdEos`: T, P, s from e with the production's EoS (the file's `eos`, else the `<EOS>` of its MUSIC XML) |
| [`python/pyfnohydro3d/evolution.py`](python/pyfnohydro3d/evolution.py) | `EvolutionFile`: one event at a time from glacier's hydro-evolution layout |
| [`python/pyfnohydro3d/live.py`](python/pyfnohydro3d/live.py) | `LiveFnoEvolution`: the evolution predicted live on the GPU by glacier-ml-fno's `FnoPredictor` from each event's initial frame, no prediction file; `hadronize_file` takes it in place of a file |
| [`python/pyfnohydro3d/framework.py`](python/pyfnohydro3d/framework.py) | `FnoHydro3d`: the FNO as GLACIER's hydro module (`<Hydro><CustomModuleFnoHydro3d>`, `register()`): the strings deposited to τ = 0.5 fm/c by its own MUSIC, then the FNO's evolution as the framework medium and its surface |
| [`python/pyfnohydro3d/job.py`](python/pyfnohydro3d/job.py) | `prepare_job`: the job's XMLs and working directory (the string stage's MUSIC settings in the main XML, none in the user XML) |
| [`python/pyfnohydro3d/viscous.py`](python/pyfnohydro3d/viscous.py) | the opt-in viscous terms: π<sup>μν</sup> and Π rebuilt from the evolution (pyglacier's `viscous_history`, X-SCAPE's `HistoryViscous`), the transport parameters of the evolution's production |
| [`python/pyfnohydro3d/surface.py`](python/pyfnohydro3d/surface.py) | `surface_summary`: energy through the surface against the energy at τ<sub>0</sub>, per η<sub>s</sub> window; the open edges |
| [`python/pyfnohydro3d/hadronize.py`](python/pyfnohydro3d/hadronize.py) | `hadronize_file`: per event, the evolution → SurfaceFinder → iSS (the production's `hadronize.xml`, decays, oversampled) → a pyglacier hadron file (tag `bulk_bg`); the surface checks per event in `units/` |
| [`python/pyfnohydro3d/smooth.py`](python/pyfnohydro3d/smooth.py) | `flow_vectors`: the smooth Cooper–Frye integral resolved in φ (direct π⁺, K⁺, p; V<sub>0</sub> is pyglacier's `cooper_frye.spectra`), v<sub>n</sub>(p<sub>T</sub>) and Ψ<sub>n</sub> without sampling noise; `integrated_vn` |
| [`python/pyfnohydro3d/smooth_iss.py`](python/pyfnohydro3d/smooth_iss.py), `smooth_iss.cu`, [`smooth_decays.py`](python/pyfnohydro3d/smooth_decays.py) | `SmoothHadrons`: the mean of iSS's samples of a surface, δf and strong decays included ([below](#smooth-hadrons-as-iss-samples-them)) |
| [`example/hadronize_evolution.py`](example/hadronize_evolution.py) | the same as a command: one hadron file per input file |
| [`example/live_fno_hadrons.py`](example/live_fno_hadrons.py) | bulk hadrons from the default FNO run live (U800_s2, 10 samples per event); how to fetch a run's weights from the OSDF |
| [`example/run_fno_live.py`](example/run_fno_live.py) | a GLACIER job with the FNO as the hydro: 3D MC-Glauber → FnoHydro3d → SurfaceFinder → iSS → bulk hadron file, with the time of each stage |
| [`config/`](config) | `AuAu_0_10_fno_live.xml` (user XML: the training production's initial state, FnoHydro3d), `string_stage_AuAu_0_10_v1.xml` (the training production's MUSIC settings), `grid_AuAu_0_10_v1.yaml` (its grid) |
| [`example/surface_from_file.py`](example/surface_from_file.py) | surfaces of several files side by side, saved as `.npz` with their summaries |
| [`tests/test_pyfnohydro3d.py`](tests/test_pyfnohydro3d.py) | the EoS lookup, the file, the speed limit and the surface of a small fireball, with and without the viscous terms |
| [`tests/test_smooth_iss.py`](tests/test_smooth_iss.py) | `SmoothHadrons` against iSS's samples of the same surface, its kernel against NumPy |

## Hadrons

```bash
python example/hadronize_evolution.py AuAu_0_10_v1_test_0001.h5 AuAu_0_10_v1_test_0001_U800_s2_best.h5 \
    --events 0 --oversample 100 --out-dir hadrons/
```

Per event the surface is built in memory and handed to iSS through pyglacier's `Hadronizer`
(`core.soft_sample_cells`), as glacier's two-stage hadronization (`hadronize.py`) does: the
production's `hadronize.xml` (correlated sampling since 2026-12; `--uncorrelated-sampling`, here and
in `run_fno_live.py`, for the conventional one; the files record it as `iss_sampling`), iSS's
resonance decays, the base decay level. A MUSIC event and
its prediction get the same iSS seed (from the event and the production's `prod_seed`, which a
prediction file keeps). `music_input` gives iSS the EoS and no baryon density;
π<sup>μν</sup> and Π are zero on the surface, so the δf terms vanish, unless `--viscous` rebuilds
them (below; on by default in the live route, off here, where evolutions are compared). Surfaces are not stored
(`--save-surface DIR` for debugging). The same surface also goes through the smooth Cooper–Frye
integral (`smooth.flow_vectors`, |y| < 0.5, n = 2, 3, 4), written to `<stem>_hadrons_smoothcf.npz`
(`--no-smooth-cf` skips it): per φ the integrand's dependence is a Bessel
function per cell (∫dφ e<sup>inφ</sup> e<sup>a cos(φ−φ<sub>u</sub>)</sup> = 2π I<sub>n</sub>(a)
e<sup>inφ<sub>u</sub></sup>), so the flow vectors V<sub>n</sub>(p<sub>T</sub>) are sums over cells.
No decays, Boltzmann, ideal: compare ratios between evolutions. The sums run in PyTorch on the GPU (float64) when
CUDA is there, else in NumPy (`flow_vectors(..., backend=...)`; the two agree to about 1e-14, the log line names the
one that ran). On the GB10 an event takes about 3 s at 100 samples without the smooth pass (surface 1.7 s with
reading and the EoS, iSS 1.5 s; X-SCAPE `0ddf8a7`), the smooth Cooper–Frye pass about 1 s more on the GPU
(about 14 s in NumPy, 5 threads; 0–10 % Au+Au, 500k surface cells); the hadron file about 19 MB per event.

### Viscous terms (the default in the live route)

The FNO predicts e and the flow velocity only, so its surface has no π<sup>μν</sup> and no Π and
iSS applies no δf: against MUSIC's own surface, protons −28 %, ⟨p<sub>T</sub>⟩ +8 to +13 %,
v<sub>2</sub> +12 %, v<sub>3</sub> +30 % (0–10 % Au+Au). The viscous rebuild (on by default in
`run_fno_live.py` and the module, `<viscous>` 1; `--no-viscous` or `<viscous>` 0 for an ideal
surface; opt-in `--viscous` in `hadronize_evolution.py`, `surface(viscous=...)` in Python) rebuilds
both from the stored evolution: X-SCAPE's `HistoryViscous` integrates MUSIC's relaxation equations
through the frames with MUSIC's η/s(T) and ζ/s(T) (parametrization 3) and interpolates them to the
surface cells. On MUSIC's own evolution written on the FNO grid, the hadrons then agree with
MUSIC's surface to about 1 % in yields, ⟨p<sub>T</sub>⟩, v<sub>2</sub> and v<sub>3</sub>
(glacier-analysis `validation/hydro_hist_vs_surface`, variant `hist_visc`). The whole live route
against MUSIC from the same strings (U400_s2, 200 events of Au+Au 0–10 % with jets): charged
dN/dη 0.995, yields and ⟨p<sub>T</sub>⟩ within 0.5 %, v<sub>2</sub>{2} −2.7 ± 0.9 %,
v<sub>3</sub>{2} −3.3 ± 1.7 % (from p<sub>T</sub> < 0.6 GeV), the jets' hadrons within the errors
above 4 GeV (`viscous_corr/`, section 8).

```bash
python example/hadronize_evolution.py AuAu_0_10_v1_test_0001_U800_s2_best.h5 --viscous --out-dir hadrons/
python example/run_fno_live.py --events 5 --string-gpu --out-dir fno_live/                # viscous by default
python example/run_fno_live.py --events 5 --string-gpu --no-viscous --out-dir fno_ideal/  # ideal
```

The transport parameters come from the evolution's production: a file's `prod_user_xml` (MUSIC's
files, and live predictions from them), else the training production's string stage
(`config/string_stage_AuAu_0_10_v1.xml`; in a live job the job's `<Hydro><MUSIC>`, which is that
XML), or `--viscous-xml`. `--viscous-gpu` runs the rebuild on the GPU (music4gpu's
`HistoryViscousGPU`, Metal or CUDA, float, about 1e-6 of the CPU's); the CPU (OpenMP) is the
default. On the GB10 it takes 0.5 s per event on the CPU (5 threads) and 0.08 s on the GPU. The
files record `surface_ideal`, `viscous` (method, parameters, where they came from) and per unit
`seconds_viscous` and `viscous_gpu`. The smooth Cooper–Frye pass stays ideal. On by default in
the live route since 2026-12-20 (after the comparison with MUSIC above); on the M3 Max it costs
0.62 s per event on the CPU and 0.11 s with `--viscous-gpu`. Needs glacier with X-SCAPE's
`HistoryViscous` (glacier PR #33); X-SCAPE's Milne interpolation of the flow velocity (the same
PRs) also corrects the longitudinal flow every surface of a stored history gets.

## Smooth hadrons, as iSS samples them

```python
from pyfnohydro3d.smooth_iss import SmoothHadrons
smooth = SmoothHadrons.from_job("hadronize.xml", music_input_text)   # or a hadron file's attributes
counts = smooth(cells)        # mean hadrons per event, (group, pT, y, phi) bins
```

`flow_vectors` is ideal and for ratios. `SmoothHadrons` gives the absolute hadrons iSS would give
on average: viscous corrections (22-moment δf, shear and bulk), iSS's limits on the yields, the
decays of the SMASH list. Its use is a small difference of two surfaces, such as a jet event's
wake (the hydro with and without the jet's source), which takes thousands of iSS samples to see.
The groups are π<sup>±</sup>, π<sup>0</sup>, K<sup>±</sup>, K<sup>0</sup>, p, n (with their
antiparticles) and the rest.

- It needs an NVIDIA GPU and `nvcc`: the kernel is compiled at first use and kept with the decay
  table (about 10 s to make) in `~/.cache/pyfnohydro3d` (`PYFNOHYDRO3D_CACHE`). A surface of a
  million cells takes about 7 s on the GB10.
- `dy` sets the width of the rapidity bins (0.5) and `y_points` the points per bin (3). Bins of
  0.25 need two points: summed in pairs they give a jet's wake in the 0.5 bins within 0.5 % (rms)
  in every pT bin. Each setting has its own decay table.
- `from_job` reads the job's settings and refuses what is not covered: another δf than
  `deltaf_type` 20, another hadron list than SMASH's, no decays, conserved charges.
- Against 4000 iSS samples of a small viscous surface the yields agree within the statistics
  (pions 0.2 %).

## The FNO live

`LiveFnoEvolution` runs a trained glacier-ml-fno run inside the job: each event's initial frame is
read from a MUSIC file (only that frame), cropped as the training cropped it
(`FnoPredictor.training_view`), and predicted on the GPU; the evolution goes straight to
`PyFnoHydro3d`. With the batch size of `predict.py` (2) it equals the prediction file bit for bit,
and so do the hadrons (checked on test file 0001, MV_s2 and B0_s2, 5 events). Batch size 1 moves
single cells by up to 0.6 % in e where e > 0.3 GeV/fm³.

```python
from glacierfno.inference import FnoPredictor
from pyfnohydro3d import LiveFnoEvolution
from pyfnohydro3d.hadronize import hadronize_file

live = LiveFnoEvolution("AuAu_0_10_v1_test_0001.h5", FnoPredictor.from_run("runs/larger_check/U800_s2"))
hadronize_file(live, "hadrons/AuAu_0_10_v1_test_0001_U800_s2_best_live_hadrons.h5", oversample=10)
```

or `python example/live_fno_hadrons.py` (the best run and the first test file by default), or
`example/hadronize_evolution.py FILE --fno-run RUN`. It needs torch and glacierfno (a
glacier-ml-fno checkout with `FnoPredictor.training_view`, on the path or installed) besides
pyglacier. On the GB10 an event takes about 1.6 s to predict (MV_s2, batch 2), then 1.9 s for
the surface (with the EoS lookup) and 1.6 s for iSS at 10 samples. The hadron files say
`evolution_source = fno_live`, `fno_info` and `fno_batch_size`; `units/seconds_evolution` is the
prediction time per event.

## The FNO as the hydro of a GLACIER job

`FnoHydro3d` is a hydro module like MUSIC: the user XML says `<Hydro><CustomModuleFnoHydro3d>`
(with the run) after the production's `<IS><MCGlauber>` and `<NullPreDynamics>`, and the
automatic task list runs it. Inside, per event, it deposits the strings with its own MUSIC
(InitialProfile 131, the settings of the model's training production, `config/string_stage_*.xml`),
stops MUSIC a few steps after τ = 0.5 fm/c, puts that frame on the FNO grid with the production
writer's resampling (`pyglacier.bulk_sources.event_array`), predicts the evolution and keeps it as
its `bulk_info` (what MATTER and LBT read) and its freeze-out surface. MUSIC is not a task of the
job: jets, iSS and writers see only the FNO, and the user XML has no MUSIC block
(`prepare_job` puts the string stage's settings into the job's main XML).

```bash
python example/run_fno_live.py --events 5 --seed 7 --string-gpu --oversample 10 --out-dir fno_live/
# -> fno_live/AuAu_0_10_fno_live_U800_s2_best_seed7_hadrons_bulk_bg.h5
```

Checked (2026-12-17, MV_s2, the seed of test file 0001 with `--task-offset 1`, which reproduces
`run_prod.py`'s per-task seeds): with the CPU string fill the FNO's input frame equals the
training file's frame 0 bit for bit in all 5 events, and an event predicted alone in both routes
gives identical hadrons; `--string-gpu` changes the input frame by a median 7e-7 (at most 2e-5)
relative. GB10 per event: string stage 0.3–0.5 s with `--string-gpu` (2.0–2.4 s with the CPU
fill), hand-off 0.1 s, FNO 1.6 s, surface 1.7 s, iSS 1.6 s at 10 samples (2.2 s at 100).

### With jets: MATTER + LBT in the FNO's medium

`config/AuAu_0_10_fno_live_jet.xml` is `AuAu_0_10_fno_live.xml` plus `<Hard><PythiaGun>` and
`<Eloss>` with MATTER + LBT, both as in glacier's one-leg Au+Au jet validation
(`production/config/AuAu_JS_tune_AA22_3d.xml`, JETSCAPE's AA22 Type 3). It has no liquefier
and no second hydro leg: the FNO has no jet source, so the medium does not respond to the jet.
With `<Eloss>` in the user XML, `run_fno_live.py` also hadronizes the final partons with
Colorless (`--n-frag` times, glacier's `hadronize.xml`, as `run_prod_jet_single.py` does) into a
second file, tag `jet_frag`, next to the bulk file:

```bash
python example/run_fno_live.py --user-xml config/AuAu_0_10_fno_live_jet.xml --pthat 30 40 \
    --events 5 --seed 7 --string-gpu --oversample 10 --out-dir fno_jet/
# -> fno_jet/AuAu_0_10_fno_live_jet_U800_s2_best_seed7_hadrons_bulk_bg.h5    (bulk_bg)
#    fno_jet/AuAu_0_10_fno_live_jet_U800_s2_best_seed7_hadrons_jet_frag.h5   (jet_frag)
```

The two files are named and paired as `run_prod_jet_single.py`'s (one `source_uuid`; the jet
file `hadrons_only`, with `units/bg_unit`), so pyglacier's `HadronFileReader` reads the job as
a `--hadrons-only` one: `HadronFileReader("fno_jet/").hist("jet_frag", "pt", bins)`, and the
same for `bulk_bg` and `background_event`. `jet_event` needs a `bulk_jet` file, which only the
two-stage wake route writes.

The medium MATTER and LBT read is the prediction on the training grid (τ 0.5–11.6 fm/c,
|x|, |y| < 12.2 fm, |η<sub>s</sub>| < 4.84); outside it they see vacuum, as outside MUSIC's
grid. `<Eloss><tStart>` (0.6 fm/c) lies after the FNO's first frame.

Checked (2026-12-17, MV_s2, 2 events, seed 7, pTHat 30–40 GeV): the task list is MCGlauber,
PythiaGun, NullPreDynamics, CustomModuleFnoHydro3d, Matter, LBT. Per event 176–188 final
partons, 71–76 of them holes (61 GeV), 220–300 jet hadrons per fragmentation. The same job with
MATTER and LBT `in_vac 1` gives 5–7 final partons and no holes, and the same bulk to the bit, so
the energy loss reads the FNO's medium, and the modules made outside the task list (iSS,
Colorless) leave the jets' random engines alone. Not yet compared with the same jets in MUSIC's
medium.

## What is the same for MUSIC and the FNO

- **The EoS:** the production's hotQCD table fills T, P and s; the files store e, vx, vy, vz.
- **No viscous stress, no charges:** the stored fields hold neither, so the surface is ideal
  (π<sup>μν</sup>, Π zero; `--viscous` rebuilds them from the evolution, the default in the live route) and nB, nQ, nS, μ are zero. X-SCAPE's SurfaceFinder leaves the three
  densities unset (garbage that iSS would read); `surface` zeroes them.
- **The speed limit:** cells at or past the speed of light (lab |v| > 1 − 10<sup>−6</sup>) are
  boosted into the local Bjorken frame (by −η<sub>s</sub> along z), their speed there capped at
  0.9 and boosted back. MUSIC reaches 0.88 in that frame and 0.99999 in the lab at the η edges,
  so no MUSIC cell is changed; an FNO prediction has about 0.1 % of its hot cells past c, near
  the η edges. A lab-frame cap instead (`frame="lab"`) would give them γ ≈ 700 against
  Bjorken's cosh η ≈ 60 there.
- **Isothermal cells** (since 2026-12-17): every surface cell carries the isotherm's e, P and T
  (`surface(isothermal=True)`, the default; `<isothermal_surface>` in the framework module,
  `--no-isothermal` in the examples), as MUSIC writes its own freeze-out cells. The
  SurfaceFinder interpolates e at a point of each surface element that is not exactly on the
  isotherm: 0.236–0.42 GeV/fm³ for e_sw = 0.243 on the FNO grid. iSS takes each cell's T from its
  e, so those cells were sampled hotter, +0.2 to 3 % in the yields. iSS also reuses its thermal
  integrals only while (μ, T) stays exactly the same, so it took 4× longer: 1.6 s per event and
  call, now 0.4 s. The checks below were made with the interpolated cells; the MUSIC/FNO
  comparisons hold, since both went through the same surface, but their absolute yields were
  high by that much.
- **The lattice:** by default the stored grid's own (dτ, dx, dη<sub>s</sub>), so the Cornelius
  cubes are the grid cells. The grid must be symmetric about x = y = η<sub>s</sub> = 0.

## Checks (AuAu_0_10_v1 test file 0001, event 0, T_sw = 150 MeV)

| | MUSIC | FNO MV_s2 best |
|---|---|---|
| surface cells | 493,232 | 497,825 |
| energy through the surface / at τ<sub>0</sub> (T > T_sw) | 1.027 | 1.14 |
| energy through the surface, \|η<sub>s</sub>\| < 1 / 1–3 / 3–4 / > 4 [GeV] | 2063 / 9546 / 10426 / 6784 | 2092 / 9644 / 10784 / 9526 |
| hot cells on the η edges / in the last frame | 2238 / 0 | 988 / 0 |
| cells past c, changed (hot) | 0 | 2,142,289 (1,632) |

The surface closes in τ; only matter at the η edges (±4.84, MUSIC ran to ±6) leaves the grid.
MUSIC's surface carries the energy of the hot region at τ<sub>0</sub> to 3 % (ideal T<sup>μν</sup>
on a viscous evolution). The FNO's agrees with MUSIC's to 1.5 % per unit of η<sub>s</sub> up to
|η<sub>s</sub>| = 3 and 3.4 % at 3–4; the excess at |η<sub>s</sub>| > 4 is the grid edge, where
the network has no neighbours, the Fourier layers wrap and vz → tanh η<sub>s</sub> ≈ 1.
Mid-rapidity hadrons come from |η<sub>s</sub>| < 4. On the GB10 a surface takes 0.5 s with
X-SCAPE from `0ddf8a7` on ([glacier-hic/X-SCAPE#6](https://github.com/glacier-hic/X-SCAPE/pull/6):
node temperatures read from the stored cells; 2.2 s with `c3d66ae`,
[#5](https://github.com/glacier-hic/X-SCAPE/pull/5); 30 s before) and 2 GB. The surfaces of `c3d66ae`
and `0ddf8a7` agree to float rounding, not bit for bit.

The same event hadronized (100 iSS samples each, ideal freeze-out, no afterburner):
dN<sub>ch</sub>/dη at |η| < 0.5 is 574 (MUSIC) and 586 (FNO), 1–2 % apart at every |η| up to 4,
as the energy through the surfaces; π<sup>+</sup> dN/dy 263 and 266, ⟨p<sub>T</sub>⟩ 0.495 and
0.491 GeV; kaons, protons and v<sub>2</sub>{EP} (0.039, 0.042) agree within the sampling noise
of one event.
