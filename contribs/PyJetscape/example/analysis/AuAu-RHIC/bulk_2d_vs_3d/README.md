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
| sample | `run_prod_jet_single.py --bulk-only --fs-gpu`, 1000 hydro events | `../run_bulk.sh`, 300 hydro events |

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
| `bulk_2d_vs_3d.ipynb` | the figure and the numbers from the JSON (it runs `dndeta.py` only when the JSON is missing and `BULK_2D3D_DATA` is set); tracked with its outputs |
| `results/` | `bulk_2d_vs_3d.json`, `bulk_2d_vs_3d.png` |

The event files are not tracked. The build needs free streaming (`USE_FREESTREAM`; X-SCAPE, js-contrib,
MUSIC4GPU and freestream-milne on branch `music_2d_gpu`), and the Python environment X-SCAPE was built
with on the `PATH`.

## dN/dη of a boost-invariant medium

The 2+1D medium is boost-invariant, and iSS samples its surface only for η_s in [−0.5, 0.5]
(`eta_s_lb`, `eta_s_rb`): a 2D sample is a slice one unit of η_s wide, not an event in η. Counting its
hadrons at |η| < 1 undercounts (the neighbouring slices that would feed |η| < 1 are not sampled). For a
boost-invariant source dN/dy = N / W, with N the charged hadrons of the slice and W = 1 its width, and
dN/dη at η = 0 = (1/W) Σ p_T/m_T over the charged hadrons: each hadron boosted to y = 0, where
dy/dη = p_T/m_T. The same sum over the hadrons at |y| < 0.5 of the 3D sample is printed as a check of the
method against the 3D sample's direct count.

## Results

Measured 2026-12-02 on an M3 Max (`run_samples.sh` defaults; 2D: 10 jobs of 100 events, free
streaming on the GPU; 3D: 30 jobs of 10 events). Charged hadrons, statistical errors only:

| | events | dN_ch/dη | / PHOBOS |
|---|---|---|---|
| PHOBOS 0–10 %, \|η\| < 1 | | 609 ± 46 (90 % C.L.) | 1 |
| 2D, TRENTo SIMS 0–10 %, dN/dη(0) (boost-invariant) | 1000 | 560.2 ± 2.3 | 0.920 |
| 3D, RHIC tune b < 4.7 fm, \|η\| < 1 | 300 | 628.9 ± 4.6 | 1.033 |
| 3D, \|η\| < 0.5 | 300 | 623.6 ± 4.7 | 1.024 |
| 3D, the 2D method (Σ p_T/m_T at \|y\| < 0.5) | 300 | 618.6 ± 4.6 | 1.016 |

![dN/deta](results/bulk_2d_vs_3d.png)

Statistical errors (standard deviation over the events / √events) on every model point and in the
ratios; right: |η| < 1.6 enlarged, where they are visible. PHOBOS: the 90 % C.L. systematic band
(Fig. 18 gives no statistical errors; they are negligible against it).

* **3D agrees with PHOBOS** at mid-rapidity (1.03) and follows Fig. 18's shape to |η| ≈ 2.5 within
  the band; beyond, it falls 3–12 % below the measured tails (more in the outermost bins).
* **2D is 8 % below PHOBOS** (560 against 609 ± 46): at the lower edge of the 90 % C.L. band (563),
  and 11 % below the 3D chain. Its ⟨p_T⟩ is higher (0.518 against 0.481 GeV).
* **The 2D method holds**: on the 3D sample the Σ p_T/m_T estimate at |y| < 0.5 (618.6) is within
  1 % of the direct count at |η| < 0.5 (623.6).
* Not checked here: JETSCAPE calibrated SIMS with SMASH after iSS, this sample has no afterburner
  (it changes spectra more than the charged multiplicity); TRENTo's 0–10 % comes from its own
  entropy table, not from a PHOBOS-like multiplicity selection. Either can move the 2D number by a
  few per cent, as can the provisional 2D tune (above); the deficit is a model result, not vetted.
