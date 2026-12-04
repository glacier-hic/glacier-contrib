# bulk_2d_vs_3d — central Au+Au 200 GeV bulk: the 2+1D medium, the 3D chain and PHOBOS

**Model results, not vetted.** Does the 2+1D medium (TRENTo + free streaming + 2+1D MUSIC, JETSCAPE's
original soft chain) give the right mid-rapidity multiplicity in central Au+Au at 200 GeV, and how does it
compare with the 3D chain of the one-stage validation? Charged dN/dη of bulk hadrons only (iSS on MUSIC's
surface, the SMASH list's decays, no hadronic afterburner), against PHOBOS.

| | 2D | 3D |
|---|---|---|
| user XML | `config/AuAu_SIMS_2d_AA22.xml` | `config/AuAu_JS_tune_AA22_3d.xml` |
| medium | TRENTo with JETSCAPE's SIMS tune (arXiv:2011.01430), free streaming to 1.46 fm/c, 2+1D MUSIC, T_sw 136 MeV | 3dMCGlauber with the RHIC bulk tune, 3+1D MUSIC, T_sw 150 MeV |
| centrality | TRENTo's own table, 0–10 % | b < 4.7 fm (geometric 0–10 %) |
| sample | `run_prod_jet_single.py --bulk-only --fs-gpu`, 1000 hydro events, each a complete boost-invariant event at \|η\| < 1 (`--bulk-2d-ymax 1`) | `../run_bulk.sh`, 300 hydro events |

**The 2D tune is provisional.** The SIMS parameters are taken from the example XML in the X-SCAPE
repository (`config/jetscape_user_sims.xml`), which may not be JETSCAPE's best or final SIMS tune
(e.g. the maximum a posteriori values of arXiv:2011.01430). The 2D numbers below are for that XML;
clarification and improvements are forthcoming.

**PHOBOS**, PRC 83, 024913 (2011), arXiv:1011.1940: Table V (tracklets, |η| < 1, 90 % C.L. systematic) and
Fig. 18 (`../refs/phobos_auau200/phobos_auau200_dndeta.json`, read from the vector figure), 0–10 % as the
width-weighted average of the 0–3, 3–6 and 6–10 % bins: dN_ch/dη(|η| < 1) = 609 ± 46.

## Files

| file | what |
|---|---|
| `run_samples.sh --out DIR` | the two samples (2D in `DIR/b2d/`, 3D in `DIR/b3d/bulk/`), each job in its own working directory; `--n2d`, `--n3d`, `--jobs2d`, `--cpu-fs`, `--build` |
| `dndeta.py --data DIR` | the analysis → `results/bulk_2d_vs_3d.json` |
| `dndeta.py --add-2d KEY DIR` | one more 2D sample (`DIR/b2d/` or `DIR`) added as KEY to that JSON, the rest kept (here `2d_v2`, `2d_v1_gb10`) |
| `trento_kd_check.py --trento BIN` | TRENTo alone (the build's standalone `trento`, 200 000 events per setting): k and d_min of v1 and v2 over the true 0–10 %, and the scatter of X-SCAPE's 0–10 % cut → `trento_kd_check` in the JSON |
| `bulk_2d_vs_3d.ipynb` | the figure and the numbers from the JSON (it runs `dndeta.py` only when the JSON is missing and `BULK_2D3D_DATA` is set); tracked with its outputs |
| `results/` | `bulk_2d_vs_3d.json`, `bulk_2d_vs_3d.png` |

The event files are not tracked. The build needs free streaming (`USE_FREESTREAM`), and the Python
environment X-SCAPE was built with on the `PATH`. `run_samples.sh --2d-ymax Y` sets the 2D bulk window
(default 1; 0: one unit of η_s, the first version of this comparison).

## dN/dη of a boost-invariant medium

The 2+1D medium is boost-invariant: MUSIC's 2+1D surface elements carry one unit of η_s (`DETA = 1` in
its boost-invariant Cornelius). The driver (`--bulk-2d-ymax 1`, its default for a 2+1D medium) runs iSS in
its boost-invariant mode (`hydro_mode` 1): it samples the primary hadrons with y uniform in |y| < 3 (the
yield scaled by the width) and keeps the hadrons at |η| < 1, so each sample is a complete boost-invariant
event at |η| < 1, filled from both sides by the resonance decays. `dndeta.py` counts it directly, as the 3D
ones. (Sampled only in |y| < 1, the decays empty the window's edges: on 100 events dN/dη at |η| < 1 came
out 6.5 % low.)

A boost-invariant source is flat in y, so its dN/dη rises away from η = 0 (dy/dη = p_T/m_T at η = 0, closer
to 1 further out): the average over |η| < 1 is about 3 % above dN/dη(0). dN/dη(0) itself is
Σ p_T/m_T over the hadrons at |y| < 0.5, printed as a check for both media.

The first version of this comparison (2 December 2026) used iSS's other mode (`hydro_mode` 2, `--bulk-2d-ymax
0`): every hadron emitted at its cell's η_s = 0, with y − η_s up to ±3, a sample being the yield of one unit
of η_s. Its dN/dη(0) = Σ p_T/m_T / 1 = 560.2 ± 2.3 agrees with this sample's 559.0 ± 2.2, but it was compared
with PHOBOS's |η| < 1 average, 3 % too low for a boost-invariant source (0.92 instead of 0.95 × PHOBOS).

## Results (v1)

Measured on an M3 Max (`run_samples.sh` defaults; 2D: 10 jobs of 100 events, free streaming on the
GPU, 3 December 2026, 233 s; 3D: 30 jobs of 10 events, 2 December 2026). Charged hadrons, statistical
errors only:

| | events | dN_ch/dη | / PHOBOS |
|---|---|---|---|
| PHOBOS 0–10 %, \|η\| < 1 | | 609 ± 46 (90 % C.L.) | 1 |
| 2D, TRENTo SIMS 0–10 %, \|η\| < 1 | 1000 | 577.9 ± 2.3 | 0.949 |
| 2D, \|η\| < 0.5 | 1000 | 566.2 ± 2.3 | 0.930 |
| 2D, dN/dη(0) (Σ p_T/m_T at \|y\| < 0.5) | 1000 | 559.0 ± 2.2 | 0.918 |
| 3D, RHIC tune b < 4.7 fm, \|η\| < 1 | 300 | 628.9 ± 4.6 | 1.033 |
| 3D, \|η\| < 0.5 | 300 | 623.6 ± 4.7 | 1.024 |
| 3D, dN/dη(0) (Σ p_T/m_T at \|y\| < 0.5) | 300 | 618.6 ± 4.6 | 1.016 |

![dN/deta](results/bulk_2d_vs_3d.png)

Statistical errors (standard deviation over the events / √events) on every model point and in the
ratios; right: |η| < 1.6 enlarged, where they are visible. PHOBOS: the 90 % C.L. systematic band
(Fig. 18 gives no statistical errors; they are negligible against it).

* **3D agrees with PHOBOS** at mid-rapidity (1.03) and follows Fig. 18's shape to |η| ≈ 2.5 within
  the band; beyond, it falls 3–12 % below the measured tails (more in the outermost bins).
* **2D is 5 % below PHOBOS** at |η| < 1 (578 against 609 ± 46), inside the 90 % C.L. band, and 8 %
  below the 3D chain. Its dN/dη has the dip at η = 0 of a boost-invariant source (559 at η = 0, about
  600 at |η| ≈ 0.9), where the data and the 3D chain are flat.
* **The two estimates agree**: dN/dη(0) from Σ p_T/m_T at |y| < 0.5 and the direct count at |η| < 0.5
  differ by 1.3 % in 2D and 0.8 % in 3D, as the shape of dN/dη near η = 0 makes them.
* Not checked here: JETSCAPE calibrated SIMS with SMASH after iSS, this sample has no afterburner
  (it changes spectra more than the charged multiplicity); TRENTo's 0–10 % comes from its own
  entropy table, not from a PHOBOS-like multiplicity selection. Either can move the 2D number by a
  few per cent, as can the provisional 2D tune (above); the deficit is a model result, not vetted.

## TRENTo's k and d_min: `AuAu_SIMS_2d_AA22_v2.xml`

arXiv:2011.01430 quotes σ_k = 1.05 (the standard deviation of the nucleon fluctuations) and d_min³ = 2.97 fm³.
TRENTo takes k = 1/σ_k² and d_min. v1 (and `config/jetscape_user_sims.xml`) enter 1.05 and 1.4 directly
(σ_k ≈ 0.98, d_min³ = 2.74 fm³); `config/AuAu_SIMS_2d_AA22_v2.xml` takes k = 0.907029 and d_min = 1.437426 fm,
everything else as v1.

On a GB10 (CUDA, 3 December 2026), v1 and v2 with 1000 events each, 10 jobs × 100, seeds 960001–960010
(164 s per setting), then `dndeta.py --add-2d 2d_v2 DIR_v2 --add-2d 2d_v1_gb10 DIR_v1` and
`trento_kd_check.py --trento build_gpu/external_packages/trento/src/trento --xscape-cut v1=697.908 v2=712.388`
(the cuts from the jobs' logs, identical in every job of a setting):

| | events | dN_ch/dη, \|η\| < 1 | / PHOBOS |
|---|---|---|---|
| 2D v1, M3 Max (above) | 1000 | 577.9 ± 2.3 | 0.949 |
| 2D v1, GB10 | 1000 | 570.2 ± 2.4 | 0.936 |
| 2D v2, GB10 | 1000 | 576.9 ± 2.3 | 0.947 |
| v1, GB10, the table's selection bias removed | | 573.5 – 574.6 | 0.942 – 0.944 |
| v2, GB10, the table's selection bias removed | | 574.5 – 575.1 | 0.943 – 0.944 |

(Bias removed assuming dN/dη ∝ (dE/dη)^a, a = 0.75 – 1.)

* **k and d_min hardly move the multiplicity.** Over the true 0–10 % (TRENTo alone, 200 000 events per setting)
  v2's initial dE/dη is 0.5 % lower, 0.9945 ± 0.0022 (⟨N_part⟩ 335.7 against 336.9): about −3 in dN_ch/dη,
  below the statistical error of 1000 hydro events.
* **The hydro samples show v2 − v1 = +6.8 ± 3.3 (+1.2 %)**, from the centrality cut. X-SCAPE's 0–10 % cut comes
  from a table of 10 000 TRENTo events (`TrentoInitial.cc`), whose cut scatters by about 1.1 %. On the GB10,
  v1's table cut fell 1.6 % low (10.4 % of the events selected, ⟨dE/dη⟩ × 0.992), v2's 0.9 % high (9.8 %, × 1.004).
  With that removed both give about 574, 0.94 × PHOBOS. The two samples are uncorrelated (r ≈ 0): other k and
  d_min give other TRENTo events from the same seeds.
* **The M3 Max sample has the same cut noise**: v1 there is 7.8 ± 3.3 above v1 on the GB10. Its table comes from
  other random numbers (libc++'s distributions), and its cut was not recorded. The 2D numbers therefore carry a
  centrality systematic of about ±0.8 % (±5 in dN_ch/dη); a larger table in `TrentoInitial` (10 000 events are
  hard-wired) would remove it.
* v2 is the correct reading of the paper's parameters; at 0–10 % it changes dN_ch/dη by less than the errors,
  so the comparison with PHOBOS stands (2D about 5 % below, inside the 90 % C.L. band). Model results, not vetted.
