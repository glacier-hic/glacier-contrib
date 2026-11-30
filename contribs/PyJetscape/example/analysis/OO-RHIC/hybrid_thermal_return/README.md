# hybrid_thermal_return

Branch `hybrid_thermal_return` (X-SCAPE and js-contrib, off `origin/hybrid_hadronization`): a different way to give
back the medium partons HybridHadronization uses. Today Hybrid closes open colour lines with thermal partons sampled on
the fluid's freeze-out surface and returns each one as a hole in its negative Pythia pass (strings, fake partons). The
idea here: return them as thermal hadrons instead, by thinning the freeze-out surface around each partner, i.e. sampling
iSS on the affected cells weighted by the removed fraction and subtracting those hadrons. No cluster hadronization and
no second hydro are needed.

Model results, not vetted. Findings are kept in a local, git-ignored `phys_readme.md` next to this file until public.

## Phases

| phase | what | status |
|---|---|---|
| 0 | groundwork: build, baseline recipe, surface storage next to Hybrid, the iSS cell convention, thinning tests, status codes, decay settings | done |
| 1 | Hybrid (C++): `<negative_pass_content>` (all = today, lbt = LBT holes only, none), `<negative_pass_own_stream>` (positive hadrons independent of the negative pass); export of the used thermal partons per fragmentation sample and of LBT's holes at their surface position (`HybridHadronization::ThermalExport/HoleExport`, `core.hybrid_medium_export`, driver `--hybrid-medium-export`); `--reuse-particlize` (surfaces stored with `--reuse`) | done |
| 2 | `jetscape.thermal_return`: energy-normalised block kernel per parton, summed per block and capped (widened, then clipped); one iSS call per source on the weighted cells; Hybrid's Pythia decays; statuses -841 (partners) / -842 (holes); leftover four-momentum; `calibrate_scale` (opt-in, sampled/lab energy per region) | done |
| 3 | R1 (original pass), R2 (local pass), T1 (partners returned, LBT holes through the local pass), T1o (same, original pass), on the same events | done (24 seeds) |
| 4 | T2: partners and LBT holes returned (holes widened by c_s (t - t0), c_s^2 = 0.2) | done (24 seeds) |
| 3'-4' | the same with Hybrid's thermal partons fixed (`<thermal_lab_flow>1`, `<thermal_surface_tau>1`): R1F, R2F, T1F, T2 from R2F (`--calibrate`) | done (24 seeds) |
| null | `<null_test_holes>1`: only LBT's holes and a positive copy of each, fixed thermal partons; every rule should give net 0 (R1FN, R2FN, T1FN, T2 from R2FN) | done (4 seeds) |
| T3 | `<deposit_soft_ecut>` (X-SCAPE merge branch): positive partons that started in the fluid with rest-frame E* below the cut at their exit go to the return as +843 (holes' rule); cuts 2, 1, 0.5 GeV, null with 2 and 100 GeV | done (4 seeds) |
| 2' | kernel variants on R2F: widths x 2, x 0.5; cap 0.15, 0.5; rest-frame normalisation | running |
| 5 | two hydros with the liquefier | |
| 6 | systematics, data | |

## Hybrid's thermal partons on a Milne surface (switches)

MUSIC hands the surface with Milne u^mu (u^tau, u^x, u^y, tau u^eta) and d3sigma_mu without a factor tau (iSS multiplies
by it). `ThermalPartonSampler::sample_3p1d` converts position and dsigma to Cartesian, but boosts with umu[1..3]/umu[0]
(the velocity relative to the Bjorken frame; v_z ~ 0 at every eta_s), forms the weight as gamma dsigma'_0 - v.dsigma'
from the rest-frame dsigma' (too large by gamma when the cell's normal lies along the flow), and leaves out tau.
`<JetHadronization><thermal_lab_flow>1`: lab velocity and the invariant weight u.dsigma = dsigma'_0;
`<thermal_surface_tau>1`: dsigma times tau. Both 0 reproduce the original bit for bit. With both on the thermal partons
follow n(T) V cell by cell (10,977 per sampling against 10,956 from n V; 7,379 as is) and are thermal in their cell's
rest frame (|p*| 0.49 GeV at every eta_s).
js-contrib-88's 71575ff1 (on `origin/hybrid_hadronization`) fixes the same three faults with the same tag names and
defaults 1; X-SCAPE `hybrid_thermal_return` now carries it (merged, theirs kept; bit-identical to the earlier
implementation with the switches on, the original with both 0). The as-is configurations set both to 0 explicitly.

## Rules

- Every comparison stays on one machine (RTX, GB10 or Mac); variants are never paired with another machine's baseline.
- `hybrid_hadronization` stays untouched; pushes and merges only with the user's OK.

## Files

| file | |
|---|---|
| `README.md` | this file |
| `surface_thinning.py` | phase 0 on one stored surface: the iSS cell convention (summed comoving and lab energy against the sampled hadrons) and the thinning tests with correlated sampling (uniform; block-constant local; the removed part sampled alone; cell-by-cell for contrast) |
| `return_module_tests.py` | `jetscape.thermal_return` on one stored surface with test partons: removed against requested energy, linearity, the cap, nothing added, reproducible seeds, species after Hybrid's decays |
| `return_job.py` | phases 3-4 for one R2 job: partners and LBT holes returned from its stored surfaces (`<stem>_return<TAG>.npz`); `--n-return`, `--cs2`, `--cap`, `--width`, `--rest-frame-norm`, `--calibrate`, `--eta-s-max`, `--soft-seed-as-hole`; the T3 soft partons (`soft` export) as +843 |
| `compare_configs.py` | R1, R2, T1, T1o, T2 on paired events: positive / negative hadrons, net charged (all, \|eta\| < 1), energy account, species, spectra, the return's closure and leftover, the rest-frame bias; checks that the positives are identical; `--suffix F` for the fixed set |
| `baseline_compare.py` | Hybrid as is against the fixed thermal partons (e.g. R2 against R2F): thermal partons, partners by kind and eta_s, fakes, retries, energy factor, hadron classes, time, memory, \|eta\| < 1 spectra |
| `null_compare.py` | the rules R1, R2, T1, T2 (and T3 with `--t3 DIR`) per event with standard errors: positive, negative, net (all, charged, \|eta\| < 1), net E and E_T, net charged spectra in total and by class, partners; `--dphi` the net charged yield against \|delta-phi\| to the leading parton jet; `--exclude SEED:UNIT` leaves events out in every rule; `--suffix FN` the null test, `--suffix F` the fixed set |
| `partner_frame.py` | the used thermal partners in their surface cell's rest frame: \|p*\|, y - eta_s, <cos theta*> along the jet, per \|eta_s\| (the test of the thermal-parton fix) |

## Phase 0 recipe

Run 1' part (b) settings, Hybrid original-like (as the GB10's `run1p_b_hybrid.sh`), one pTHat window 20-22 GeV, 280 events
per seed, seeds 967001-967008, n_frag 2, `--reuse 20`. Launchers on the RTX: `/data/AuAu-RHIC_phys/hybrid_thermal_return/
run_one_w2022.sh SEED OUTDIR GPU [options]`. `run_prod_oo_isr.py --reuse N` (N > 1) implies `--no-particlize`: a job that
reuses the hydro stores no surface; `surface_reuse1/` is a 2-event job with `--reuse 1` for the surface checks.

    python surface_thinning.py /data/AuAu-RHIC_phys/hybrid_thermal_return/surface_reuse1/OO_isr_seed967101_particlize.h5 --unit 0

## Phases 1-4 recipe (RTX)

Same recipe, tags off, remnants off, eCM 0, n_frag 2, seeds 967001-967024, `--hybrid-medium-export`,
`<negative_pass_own_stream>1` (identical positives in every configuration). `run_cfg.sh CFG SEED GPU` with CFG R1
(`negative_pass_local 0`, content all), R2 (local 1, all, `--reuse-particlize`), T1 (local 1, lbt), T1o (local 0, lbt),
N0 (none), V0 (original defaults); `FLOW=1` the fixed thermal partons (build `build_gpu_flow`, bindings in
`X-SCAPE-thermal/pyflow`, run through `pyflow/run_flow.py`, since `prod_AuAu_0_10/run_prod.py` puts
`PyJetscape/python` first on `sys.path`), outdir `<CFG>F`; `FLOW=off` that build with both switches 0 (`<CFG>Z`).
As-is runs set `<thermal_lab_flow>0`, `<thermal_surface_tau>0` explicitly. `NULL=1` the null test (build
`build_gpu_null`, outdir `<CFG>FN`). T3: `run_cfg_merge.sh T3 SEED GPU` (X-SCAPE-merge, `MERGE=on`,
`EXTRA=--xml-set=JetHadronization/deposit_soft_ecut=2.0`, `OUTSFX=_e2`).
Returns: `return_campaign.sh [return_job options]` (`DIR=R2F`, `TAG=_n10` ...); `--soft-seed-as-hole` gives the +843
sources the holes' random stream (exact cancellation in the null test with a high cut).

    python return_job.py R2/OO_isr_seed967001_particlize.h5                       # T1, T2 of the as-is set (x 0.95)
    python return_job.py R2F/OO_isr_seed967001_particlize.h5 --calibrate          # the fixed set
    python compare_configs.py /data/AuAu-RHIC_phys/hybrid_thermal_return [--suffix F --cfgs R1,R2,T1]
    python baseline_compare.py /data/AuAu-RHIC_phys/hybrid_thermal_return R1 R1F R2 R2F
    python null_compare.py /data/AuAu-RHIC_phys/hybrid_thermal_return --suffix FN --dphi --exclude 967001:248
    python null_compare.py /data/AuAu-RHIC_phys/hybrid_thermal_return --suffix F --t3 T3M1_e2
