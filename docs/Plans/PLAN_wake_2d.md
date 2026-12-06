# The liquefier wake in 2+1D hydro with an eta response (moment legs)

Branches `wake_in_2d` of X-SCAPE, jhputschke/iSS and js-contrib (2026-12-05). The plan with its
derivation, the 3D scan's numbers and the validation steps is the Claude Doc "Plan: the
liquefier wake in 2+1D hydro with an eta response"
(<https://claude.ai/artifact/TsV3brbr42XVC4PnbG16Yt>); this page says what is implemented and
how to run it.

## Route

The 2D chain of `config/AuAu_SIMS_2d_AA22.xml` / `AuAu_SIMS_2d_AA22_v2.xml`: TRENTo, free
streaming to 1.46 fm/c, boost-invariant 2+1D MUSIC on the GPU, the AA22 hard part (PythiaGun,
MATTER + LBT, Colorless). The extra hard scatterings stay off. A fast tool for correlation-type
observables (jet-hadron, dijet-hadron, boson-hadron, cone sums) and parametrised detector
responses; comparisons with data stay with the 3+1D two-stage chain.

## Method

In linear response on a boost-invariant background the 3D wake integrated over eta_s is the
2+1D wake of the eta_s-integrated source, and its eta_s moments about eta_c follow from 2D jet
legs whose droplets are weighted by powers of u = eta_d - eta_c (the response G(k) to a
longitudinal mode is even in k):

| leg | MUSIC | droplet weight | hadron file | gives |
| --- | --- | --- | --- | --- |
| background | MUSIC_1 | (no droplets) | `bulk_bg` | the medium, reused over jets |
| A | MUSIC_2 | 1 | `bulk_jet` | M0 = A - bg (exact) |
| B+ | MUSIC_3 | u where u > 0 | `bulk_jet_m1p` | M1 = B+ - B- (exact) |
| B- | MUSIC_4 | -u where u < 0 | `bulk_jet_m1m` | |
| C | MUSIC_5 | u^2 | `bulk_jet_m2` | M2 = (C - bg) + sigma_r^2 M0 |
| D+, D- | MUSIC_6, 7 | (+-u)^3, one side each | `bulk_jet_m3p`, `_m3m` | M3 = (D+ - D-) + 3 sigma_r^2 M1 (`--moments 3`) |

eta_c is the energy-weighted mean rapidity of the event's droplets (the jet legs run after the
energy loss, so all droplets are known); eta_var their energy-weighted variance. The eta_s
distribution is rebuilt with one Gram-Charlier basis per event around eta_c, sigma^2 =
sigma_r^2 + eta_var; the rebuild is linear in the moment fields, so every hadron carries a weight
w(eta_s) of its leg (`jetscape.wake2d.leg_weight`), eta_s = atanh(z / t) of its production point.
sigma_r = 0.40 (the 3D scan's fluid rms) until it is calibrated.

## What changed

* **X-SCAPE** (`ca42af71`): CausalLiquefier 2D mode: on a boost-invariant grid each droplet
  deposits J_2D = (C(rho) p^tau(eta_d), A(rho) p^x, A(rho) p^y, 0) with A, C the eta'-integrals of
  the kernel's flux (without and with cosh eta'), tabulated per (tau, tau_d), normalized on the
  (x, y) grid so that sum tau dtau dx dy A = 1 (Bjorken frame only). `<droplet_weight>` and
  `<droplet_weight_eta_c>` in a MUSIC instance's own block (`MpiMusic.set_droplet_weight`).
  3D output bit-identical. iSS pin to `wake_in_2d`.
* **iSS** (`fdf50d3`): `decay_vertex_at_production`: decay products at their primary's
  production point, momenta bit-identical, so atanh(z / t) is the emitting cell's eta_s.
* **js-contrib**: `run_prod_wake_2d.py` (the production driver), `wake_2d_smooth.py` (the
  noise-free fold of stored surfaces with smooth Cooper-Frye, validation), `jetscape.wake2d`
  (weights, `Wake2D` reader, `fold_2d`, `replicate_2d_surface`), bindings for the new C++,
  `tests/test_wake_2d.py`.

## Running

```bash
conda activate js_fno
cd contribs/PyJetscape/example/prod_AuAu_0_10_jet
python run_prod_wake_2d.py --events 10 --seed 1 --reuse 5 --pthat-bins 20-30,30-40 \
    --correlated --oversample 5 --fs-gpu                 # production-like
python run_prod_wake_2d.py --events 4 --seed 1 --hard pgun --pgun-pt 60 --pgun-y 1 \
    --pgun-id 21 --write-surfaces                         # validation input
python wake_2d_smooth.py out_wake_2d/wake_2d_seed0001_surfaces.h5    # noise-free fold
```

```python
from jetscape.wake2d import Wake2D
with Wake2D("out_wake_2d/wake_2d_seed0001") as w:
    for e in w.events():
        ev = w.event(e, 0)           # ev["wake"]: pid, p, x, eta_s, weight; ev["frag"]
```

GB10 (CUDA), 0-10 % Au+Au: 2.3-3.7 s per PGun event for the background, four 2D jet legs, iSS on
five surfaces and Colorless; the fold of two events' surfaces: 28 s.

## Checks so far

* The 2D kernel equals a brute-force eta'-integral of the 3D kernel to < 6e-5 and integrates to
  1.00003 (tau - tau_d = 2 fm/c).
* Weighted deposit of synthetic droplets on a 2D grid: J^x, J^y = sum w p exactly, J^tau =
  1.01-1.016 sum w p^tau(eta_d) (the cosh eta' of the k = 0 mode), J^eta = 0.
* A leg whose weights are all 0 is bit-identical to the background.
* The noise-free fold's integral over y equals the eta-integrated A - bg to all printed digits;
  a PGun gluon at y = 1 gives a pi+ wake centred at 0.86-0.94 with eta_c = 0.99-1.13.

## Open

* Validation 1-5 of the plan against the 3D two-leg chain on a boost-invariant 3D background
  (M0, M1 exactness, sigma_r for excess and depletion, hadron closure, PythiaGun, the CMS dijet
  observable); cost per event at production settings; then moment legs or eta-bin legs.
* iSS's correlated sampling pairs only ~40 % of the hadrons of a leg with its background's: the
  jet changes every surface cell at the 1e-5 level (numerical spread of the explicit scheme; the
  3D legs alike), which remaps whole blocks of the correlated sampler. The weighted wake from
  sampled hadrons is therefore noisy (each leg carries the whole bulk); oversample, or use the
  smooth fold for calibration.
* `run_prod_wake_2d.py` runs every jet leg from tau0 (the liquefier's tau_delay, 1 fm/c in the
  2D XML, lies before MUSIC's tau0 = 1.46 fm/c, so there is no checkpoint to restart from; a 2D
  leg costs < 1 s).
* A 2D Pb+Pb XML (TRENTo + free streaming) for the LHC setup does not exist yet.
