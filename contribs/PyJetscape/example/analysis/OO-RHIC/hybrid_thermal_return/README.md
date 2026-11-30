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
| 0 | groundwork: build, baseline recipe, surface storage next to Hybrid, the iSS cell convention, thinning tests, status codes, decay settings | in progress |
| 1 | Hybrid (C++): a switch for what its own negative pass handles (everything = today, LBT holes only, nothing); export of the used thermal partons per fragmentation sample and of the surface positions of LBT holes; PyJetscape getter; the driver writes them | |
| 2 | Python module: energy-normalised kernel per parton, summed per cell and capped; one iSS call on the weighted cells; negative hadron list with its own status; leftover four-momentum per event | |
| 3 | partners returned thermally, LBT holes still through Pythia, against today's negative pass on the same events | |
| 4 | LBT holes returned thermally too | |
| 5 | two hydros with the liquefier | |
| 6 | systematics, data | |

## Rules

- Every comparison stays on one machine (RTX, GB10 or Mac); variants are never paired with another machine's baseline.
- `hybrid_hadronization` stays untouched; pushes and merges only with the user's OK.

## Files

| file | |
|---|---|
| `README.md` | this file |
| `surface_thinning.py` | phase 0 on one stored surface: the iSS cell convention (summed comoving and lab energy against the sampled hadrons) and the thinning tests with correlated sampling (uniform; block-constant local; the removed part sampled alone; cell-by-cell for contrast) |

## Phase 0 recipe

Run 1' part (b) settings, Hybrid original-like (as the GB10's `run1p_b_hybrid.sh`), one pTHat window 20-22 GeV, 280 events
per seed, seeds 967001-967008, n_frag 2, `--reuse 20`. Launchers on the RTX: `/data/AuAu-RHIC_phys/hybrid_thermal_return/
run_one_w2022.sh SEED OUTDIR GPU [options]`. `run_prod_oo_isr.py --reuse N` (N > 1) implies `--no-particlize`: a job that
reuses the hydro stores no surface; `surface_reuse1/` is a 2-event job with `--reuse 1` for the surface checks.

    python surface_thinning.py /data/AuAu-RHIC_phys/hybrid_thermal_return/surface_reuse1/OO_isr_seed967101_particlize.h5 --unit 0
