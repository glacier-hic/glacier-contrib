# Au+Au jets on a 2+1D medium vs the 3D chain, Mac M3 Max

Measured 2026-12-02 on an Apple M3 Max (16 cores: 12 P + 4 E, 64 GB, macOS 26.2), MUSIC on Metal.
What one jet event costs, and how many fit in an hour with several jobs at once, for the two media
of the one-leg jet driver (`prod_AuAu_0_10_jet/run_prod_jet_single.py`'s chain):

* **3D**: 3dMCGlauber strings + 3+1D MUSIC, the RHIC bulk tune of the one-stage Au+Au validation
  (`config/AuAu_JS_tune_AA22_3d.xml`, grid 87 x 87 x 60 cells, 0.3 fm, eta +-6);
* **2D**: TRENTo + free streaming (freestream-milne) + 2+1D MUSIC, JETSCAPE's original chain, with
  the SIMS tune of arXiv:2011.01430 (`config/jetscape_user_sims.xml`: TRENTo p 0.063, k 1.05,
  w 1.12 fm, d 1.4 fm, free streaming to 1.46 fm/c, eta/s and zeta/s parametrizations 3,
  T_sw 136 MeV), on the same transverse grid (87 x 87 cells, 0.3 fm).

Both: central Au+Au 200 GeV (3D: b < 4.7 fm; 2D: TRENTo centrality 0-10 %), the same hard part
(PythiaGun with the validation's ten pTHat windows, MATTER + LBT with JETSCAPE's Type 3 settings,
`maxT` 20, hydro reused for 20 jets), the same MUSIC run settings (`beastMode` 1,
`late_delta_tau` 0.05 from 3 fm/c, a stored frame every 5 steps, no freeze-out surface).

**A cost comparison, not a physics one.** The two media are different tunes; jets on them are not
expected to agree. The 2D numbers are for the code on branch `music_2d_gpu` (below), which fixes
how the free-streaming and MUSIC histories are joined; 2D timings made before it are not valid
(the energy loss saw a time-compressed medium).

## Method

* `runJetscape` with the driver's job XML (no Python in the event loop; the driver adds about
  0.016 s per jet event for Colorless and the HDF5 files), 200 events per job = 10 media x 20 jets;
* each job in its own working directory, made by `jetscape.workdir.JobDir` as the production
  drivers do (jobs sharing a directory overwrite each other's `music_input`);
* `OMP_NUM_THREADS=3`, `OMP_WAIT_POLICY=passive` (the launchers' settings); J jobs started at
  once with different seeds; events/h = J x 200 / wall time of the slowest job;
* 2D free streaming: 100 directions (`<dim_phip>`), 14 steps (`<ntau>`; frames every 0.097 fm/c,
  MUSIC step 0.019 fm/c, late step 0.049 fm/c), on the CPU or on the GPU (`<gpu>1`, Metal);
* build: `X-SCAPE/build_2d` (Release, `USE_METAL`, `USE_FREESTREAM`, `USE_ROOT`), branches
  `music_2d_gpu` of X-SCAPE (from `contrib` 00e6cd71), js-contrib (from `main` cae52a7),
  MUSIC4GPU (from `XSCAPE` a31f166) and freestream-milne (from e0a21fe, fork
  jhputschke/freestream-milne).

## Results

**Events per hour** (all jobs finished in every row):

| jobs at once | 3D | 2D, free streaming on CPU | 2D, free streaming on GPU | 2D GPU / 3D |
|---|---|---|---|---|
| 1 | 7,820 | 17,020 | 17,750 | 2.3 |
| 3 | 17,840 | 49,620 | 51,330 | 2.9 |
| 6 | 22,930 | 98,530 | 103,550 | 4.5 |
| 10 | (not run: 8 GB per job) | 135,000 | **157,860** | |

**Wall time of a 200-event job**:

| jobs at once | 3D | 2D CPU | 2D GPU |
|---|---|---|---|
| 1 | 92 s | 42 s | 41 s |
| 3 | 121 s | 44 s | 42 s |
| 6 | 188 s | 44 s | 42 s |
| 10 | | 53 s | 46 s |

**Peak memory per job**: 3D 7.5-8.2 GB (46 M stored fluid cells per medium), 2D 1.1 GB
(0.9 M cells).

**Free streaming per medium** (mean over the jobs):

| jobs at once | CPU (3 threads) | GPU (Metal) |
|---|---|---|
| 1 | 0.19 s | 0.064 s |
| 3 | 0.19 s | 0.063 s |
| 6 | 0.21 s | 0.063 s |
| 10 | 0.34 s | 0.073 s |

* **3D saturates early**: 2.9x from 1 to 6 jobs. Each medium costs ~5 s at 3 threads, of which
  ~2.4 s are CPU work inside MUSIC (the string-source fill and the other CPU passes; 2.7 s with all
  cores), and a job holds ~8 GB.
* **2D scales almost linearly** to 6 jobs (5.8x) and still gains at 10: its medium is ~0.3 s of
  MUSIC on the GPU plus free streaming, and a job holds ~1.1 GB.
* **GPU free streaming** adds 3-5 % with the CPU idle and 17 % at 10 jobs, where the CPU version
  slows from 0.19 to 0.34 s per medium (cores busy) and the GPU version stays at 0.07 s. With 20
  jets per medium the medium is a small part of a 2D job, so the gain grows with fewer jets per
  medium and with busier CPUs.

### With the bulk hadrons (freeze-out surface + iSS)

The tables above are jet events only (`--no-bulk-hadrons`): MUSIC builds no freeze-out surface and iSS
does not run. With the driver's default, one bulk sample per jet event (`<stem>_hadrons_bulk_bg.h5`:
MUSIC's surface, iSS on it, one sample for every jet event of a medium), a job takes longer. Measured
2026-12-03 on the M3 Max, one job alone, 3 threads, `run_prod_jet_single.py` with the settings above
(200 events, one medium for 20 jets, the ten windows, seed 11), with the iSS table cache (iSS 839f33e):

| job | jets only | with bulk hadrons | per jet event |
|---|---|---|---|
| 2D (free streaming on the GPU; the bulk a complete boost-invariant event at \|eta\| < 1) | 31.4 s | 40.4 s | +29 % (+0.045 s) |
| 3D | 86.8 s | 123.4 s | +42 % (+0.18 s) |

`--bulk-oversample N` adds further iSS passes over the same surface (each about 50-65 ms less than
before the table cache). The events per hour above scale down accordingly when the bulk is written.

### Free streaming: where the time went

One Au+Au medium, 3 threads, 87 x 87 cells (`FS profile` line of freestream-milne on the branch):

| | directions | steps | free streaming |
|---|---|---|---|
| freestream-milne as pinned (the input file's 500 directions, 50 steps) | 500 | 51 | ~6 s |
| after the threading fix (per-thread spline accelerators, dynamic schedule) | 500 | 51 | 2.3 s |
| 100 directions | 100 | 51 | 0.8 s |
| 100 directions, 14 steps (frames 0.1 fm/c) | 100 | 15 | 0.18 s |
| on the GPU (Metal), 100 directions | 100 | 15 | 0.08 s (GPU 0.014 s, Landau matching 0.05 s on the CPU) |
| on the GPU (Metal), 500 directions | 500 | 15 | 0.10 s |

* The streaming step did not speed up with threads: every OpenMP thread evaluated the bicubic spline
  with one shared pair of GSL lookup accelerators, written at every evaluation (cache-line
  contention, and a race). With one pair per thread it scales (1.1 s on 1 thread, 0.29 s on 14).
* 500 directions are 10-15x the code's own minimum (`ceil(2 pi (taus - tau0) / min(dx, dy))`,
  31-46 here); with 100 the hadrons of one SIMS Au+Au event (iSS, 100 samples) agree with 500 and
  50 steps within the sampling errors: charged hadrons per sample 1063.6 vs 1066.0, <pT> 0.6052 vs
  0.6068 +- 0.0011 GeV, v2 0.0113 vs 0.0138 +- 0.0022, v3 0.0195 vs 0.0213 +- 0.0022.
* The GPU kernel agrees with the CPU to 4e-7 of the largest T^tautau per step
  (`FS_BACKEND_CHECK=1`); the fields handed to MUSIC agree to 1e-4 of their maxima
  (`tests/test_freestream_2d.py`).

### 3D with the strings' source on the GPU (`--string-gpu`)

The CPU cost of a 3D medium is mostly MUSIC's loop over all cells that asks the 3dMCGlauber strings
for their source, in the steps where they deposit (four fills of ~0.8 s at 3 threads). The opt-in
`<Hydro><MUSIC><string_source_gpu>1` (drivers: `--string-gpu`; MUSIC4GPU `StringSourceGPU`, kernel
`string_source_fill`, Metal and CUDA) fills it with one GPU kernel: 3.3 s -> 0.04 s per medium.
The same jobs and seeds as the 3D column above:

| jobs at once | 3D | 3D, `--string-gpu` | gain |
|---|---|---|---|
| 1 | 7,820 | 11,030 | +41 % |
| 3 | 17,840 (17,842 rerun) | 23,760 | +33 % |
| 6 | 22,930 | 26,940 | +17 % |

* The gain shrinks with more jobs at once: the fill was CPU time, and at 6 jobs the GPU is the
  limit (and 8 GB per job the memory).
* Against the CPU fill: 1.7e-6 of the largest source value (`MUSIC_STRING_GPU_CHECK=1` compares every
  fill); one medium with the same seed: freeze-out surface cells 1,141,341 vs 1,141,721, charged
  dN/deta at |eta| < 1 (200 iSS samples) 705.2 +- 1.5 vs 702.2 +- 1.6, <pT> equal to 1e-5. Float, not
  bit-identical: one setting per campaign.
* Only without baryon source (`Include_Rhob` 0) and transverse pre-flow (`stringPreEqFlowFactor`
  0), as in the RHIC tune; otherwise MUSIC keeps the CPU fill and says why. The two-leg driver
  with the MUSIC_2 restart runs with it unchanged. CUDA: checked on the GB10, below.

## CUDA: the same checks on the NVIDIA GB10

Measured 2026-12-03 on the DGX Spark (GB10) with the same branches (X-SCAPE 519e1a84, MUSIC4GPU
a4fd188, freestream-milne 2e56ac0, js-contrib 8b26e95), a separate build tree with
`USE_FREESTREAM`, `OMP_WAIT_POLICY=passive`, 8 threads unless noted. Both CUDA files
(`FreeStreamGPU_cuda.cu`, `StringSourceGPU_cuda.cu`) compile without warnings; the PyJetscape tests
of the branch pass (after the test grid fix below).

| check | GB10 (CUDA) | M3 Max (Metal) |
|---|---|---|
| free-streaming kernel against the CPU (`FS_BACKEND_CHECK=1`), max \|ΔT^μν\| / max T^ττ | 3.4-4.1e-7 | 4e-7 |
| 2D, free streaming on CPU vs GPU: charged dN/dη(0), 10 media, 50 iSS samples each | 542.3 vs 542.5 (paired difference +0.03 % ± 0.03 %) | |
| free streaming per medium, CPU -> GPU | 0.36 -> 0.16 s | 0.19 -> 0.06 s (3 threads) |
| string source on the GPU against the CPU (`MUSIC_STRING_GPU_CHECK=1`), max \|Δj^τ\| / max j^τ | 1.73e-6 | 1.7e-6 |
| one 3D medium, CPU vs GPU string fill: freeze-out cells | 1,181,243 vs 1,181,227 | 1,141,721 vs 1,141,341 |
| the same: charged dN/dη, \|η\| < 1, 200 iSS samples | 708.2 vs 708.0 (± 1.6) | 702.2 vs 705.2 (± 1.6) |
| string fill per call, CPU -> GPU | 353 ms -> 4 ms (8 threads) | ~800 ms -> 10 ms (3 threads) |
| two-leg `run_prod_jet.py --string-gpu`: MUSIC_2 restarts from the checkpoint | every event | every event |
| memory over 100 2D media with GPU free streaming | flat (~0.025 MB per medium) | flat |

(The two machines' 3D media are different events for the same seed: libstdc++ and libc++
draw different random numbers.)

**3D jet events per hour with `--string-gpu`** (`run_prod_jet.py`, two legs with the MUSIC_2
restart, `run_jobs.sh --mps`, 3 threads per job; short batches, about ±5 %):

| jobs at once | GPU MUSIC | + string source on the GPU | gain | M3 Max gain |
|---|---|---|---|---|
| 1 | 242 | 307 | +27 % | +41 % |
| 3 | 418 | 460 | +10 % | +33 % |
| 6 | 470 | 487 | +4 % | +17 % |

The GB10's CPU fill was already faster (353 ms per call at 8 threads, against ~800 ms on the
M3 Max at 3), and with
several jobs at once its GPU is the limit, so the string fill matters less there; at 6 jobs the
gain is within the batches' noise. (These are two-leg jet events with the liquefier, slower than
the single-leg events of the Mac tables above.)

## CUDA: 2D jet events per hour on 2 x RTX 3090

Measured 2026-12-03 on the Threadripper 3960X (24 cores / 48 threads, 125 GB) with 2 x RTX 3090
(24 GB, driver 550, CUDA 12.4), natively (conda env, no container), X-SCAPE `contrib` c7cac737
(#200 merged), MUSIC4GPU a4fd188, freestream-milne 2e56ac0, iSS 839f33e, js-contrib 4b7ae4c,
build `USE_CUDA`, `USE_FREESTREAM`, `USE_ROOT`.

**Method.** The campaign setting of the 2+1D page: `run_prod_jet_single.py --user-xml
../config/AuAu_SIMS_2d_AA22.xml --fs-gpu --reuse 20` with the ten pTHat windows,
`--parton-ymax 1 --parton-y-mode any --no-bulk-hadrons`, 200 events per job (10 media x 20 jets),
the driver included (Colorless and the HDF5 files), so the hard part is AA22's, not the Type 3
settings of the Mac table. J jobs started at once with different seeds, alternately on GPU 0 and 1
(`CUDA_VISIBLE_DEVICES`), `OMP_NUM_THREADS=3`, `OMP_WAIT_POLICY=passive`; events/h = J x 200 / wall
time of the slowest job (process wall, startup included). Two grids: the XML's (+-15 fm, 0.2 fm,
151 x 151) and the 3D chain's transverse grid (`--xml-set IS/grid_max_x=13`, `grid_max_y=13`,
`grid_step_x=0.3`, `grid_step_y=0.3`: 87 x 87, as the Mac table). All jobs finished, free
streaming on CUDA in every job, `free_streaming_history_bad` 0 everywhere.

**Startup: share TRENTo's table and LBT's tables.** One job alone (151 x 151):

| | job wall | events/h | peak memory |
|---|---|---|---|
| as built (no `BUILD/trento_data`, no `LBT_TABLE_CACHE`) | 104.8 s | 6,870 | 1.73 GB |
| + `mkdir BUILD/trento_data` | 79.2 s | 9,090 | 1.73 GB |
| + `LBT_TABLE_CACHE` | 63.7 s | 11,310 | 1.11 GB |

* `jetscape.workdir` links `trento_data` into a job's directory only if the build tree has one. A
  fresh build has none, so every job made TRENTo's centrality table again (~25 s) in its own
  directory and threw it away. With an (empty) `BUILD/trento_data` the first job writes the table
  there and all later jobs read it.
* `LBT_TABLE_CACHE=<file>` (above, `prod_AuAu_0_10_jet/README.md`): ~15 s and 0.6 GB per job less.
  The rows below use both.

**Jet events per hour** (3 threads per job, no MPS unless noted):

| jobs at once (per GPU) | 151 x 151 | 87 x 87 | job wall, 87 x 87 | CPU busy | GPU busy (each) |
|---|---|---|---|---|---|
| 1 (GPU 0 only) | 11,310 | 11,170 | 64.5 s | 2 % | ~1 % |
| 2 (1) | 22,330 | 22,490 | 64.0 s | 4 % | ~1 % |
| 4 (2) | 44,460 | 45,510 | 63.3 s | 9 % | 1-6 % |
| 8 (4) | 85,700 | 87,190 | 66.1 s | 17 % | 4-5 % |
| 16 (8) | 160,380 | 165,720 | 69.5 s | 33 % | 8-19 % |
| 24 (12) | 219,850 | 237,240 | 72.8 s | 49 % | 15-21 % |
| 32 (16) | 257,230 | 270,550 | 85.2 s | 65 % | 13-21 % |
| 40 (20) | 286,190 | 296,890 | 97.0 s | 82 % | 14-20 % |
| 48 (24) | 283,090 | 307,720 | 112.3 s | 95 % | 23-25 % |
| 48 (24), `--mps` (one daemon per GPU) | 298,030 | **321,130** | 107.6 s | 97 % | 15-26 % |
| 56 (28) | 297,100 | | | 97 % | ~30 % |

(CPU and GPU busy from `vmstat` / `nvidia-smi` every 2 s; the CPU column is the 87 x 87 run's.)

* **The CPU is the limit, not the GPUs.** A 2D job keeps about one core busy (the showers, LBT,
  Colorless); free streaming and MUSIC are a few % of a GPU. Throughput grows linearly to 16 jobs and
  flattens once the 48 hardware threads are full (40-48 jobs; SMT adds ~10 %). The second GPU is
  not needed for 2D: it only halves the GPU's share of each job's time.
* **Threads per job do not matter** at 48 jobs (151 x 151: 1 / 2 / 3 threads 283,280 / 283,440 /
  283,090), as expected with the CPU full. **MPS** adds 5 % at 48 jobs on both grids.
* **The grid hardly matters:** the same rate up to 16 jobs, +4-9 % for 87 x 87 at 24-48 jobs.
  Free streaming per medium 0.14 s (87 x 87) and 0.31 s (151 x 151) for one job, ~0.5-1 s at
  48 jobs (Landau matching on busy CPUs).
* **Memory:** 0.64 GB per job (87 x 87), 1.14 GB (151 x 151), with the LBT cache; 48 jobs fit
  easily in 125 GB.
* **Against the M3 Max:** one job here takes 64 s for 200 events where the Mac needs 41 s
  (runJetscape without the driver, Type 3 settings; the Mac's cores are faster). The machine filled
  with jobs gives **~308,000 events/h (321,000 with MPS)**, about twice the Mac's 157,860 at 10 jobs.

## Fixes found on the way (branch `music_2d_gpu`)

* **The free-streaming + MUSIC history (X-SCAPE `MusicWrapper.cc`).** With the free-streaming
  evolution in memory, the history has one frame spacing, free streaming's. MUSIC stores a frame
  every `output_evolution_every_N_timesteps` steps, but its step was set to the spacing itself, so
  with N > 1 the hydro frames sat at 1/N of their real times (the energy loss saw the medium end N
  times too early). MUSIC now steps with spacing / N, and `late_delta_tau` is set to a divisor of
  the spacing. The frame at the hydro's start was stored twice (free streaming's last, MUSIC's
  first), shifting every hydro frame one spacing late, also with N = 1. The wrapper now logs the
  history's range and warns when its last frame is not MUSIC's; `MpiMusic.get_history_info()`
  returns the check in Python.
* **2D test grid**: `tests/test_freestream_2d.py` ran a 16 fm grid; seed 17 gives a different
  TRENTo event on Linux (libstdc++'s random distributions), which reached the edge, and MUSIC's
  2+1D freeze-out finder exits there. The test grid is now 24 fm.
* **Metal buffers**: the MUSIC4GPU library is built without ARC, and `FreeStreamGPU` made new Metal
  buffers for every medium without releasing the old ones (~10 MB per 2D medium; fixed in
  a4fd188).
* **Job directories**: TRENTo keeps its centrality tables in `./trento_data` and freestream-milne
  reads `./freestream_input` (without it, it silently takes built-in defaults); both are now linked
  by `jetscape.workdir` (`WORKDIR_LINKS`) and X-SCAPE's `examples/run_in_workdir.sh`.

## The options

* `<Hydro><MUSIC><string_source_gpu>` (1: the 3dMCGlauber strings' source on the GPU); drivers
  `--string-gpu` (`run_prod.py`, `run_prod_jet.py`, `run_prod_jet_single.py`, `run_prod_oo_isr.py`).
* `<Preequilibrium><FreestreamMilne>`: `<dim_phip>` (0: the input file's 500), `<ntau>`, `<gpu>`
  (1: streaming + stress tensor on the GPU, 2+1D; Metal and CUDA tested).
* `run_prod_jet_single.py --fs-gpu --fs-dim-phip N --fs-ntau N`; the job `.json` records
  `free_streaming_backend`, `_directions`, `_time_steps`, `_s_total`, `_history_bad`.
* `config/AuAu_SIMS_2d_AA22.xml`: the 2D chain with this hard part, on the SIMS grid (+-15 fm,
  0.2 fm: about 3x the cells of the benchmark's 87 x 87), frames 0.1 fm/c (`tauj` 0.06, `ntau` 14).
* Python: `jetscape.HAS_FREESTREAM`, `jetscape.FreestreamMilneWrapper` (`get_directions`,
  `get_time_steps`, `get_streaming_backend`, `get_streaming_seconds`, `gpu_available()`,
  `gpu_backend()`).

## Reproducing

The job XMLs were the driver's job XML of the validation (3D) and the same with the medium replaced
(2D: `<IS><Trento>` with the SIMS parameters and centrality 0-10 %, `grid_max_z` 0,
`<Preequilibrium><FreestreamMilne>` with `ntau` 14, `dim_phip` 100, MUSIC `InitialProfile` 42,
`Initial_time_tau_0` 1.46 and the SIMS viscosities). One job:

```python
# evh_job.py BUILD USER_XML OUT_DIR NAME
import os, subprocess, sys
from jetscape.workdir import JobDir
build, user_xml, out_dir, name = sys.argv[1:5]
with JobDir(out_dir, user_xml, name=name, build=build,
            main_xml=os.path.expanduser("~/JetScape/X-SCAPE/config/jetscape_main.xml")) as job:
    r = subprocess.run([os.path.join(build, "runJetscape"), job.user_xml, job.main_xml])
sys.exit(r.returncode)
```

J at once (`run.sh CONFIG J`):

```bash
for k in $(seq 1 $J); do
  sed "s#<seed>[^<]*</seed>#<seed>$((1000*J+k))</seed>#" job_$C.xml > job_${C}_j${J}_$k.xml
  OMP_NUM_THREADS=3 OMP_WAIT_POLICY=passive python evh_job.py $BUILD job_${C}_j${J}_$k.xml out \
      ${C}_j${J}_$k > log_${C}_j${J}_$k.txt 2>&1 &
done
wait
```
