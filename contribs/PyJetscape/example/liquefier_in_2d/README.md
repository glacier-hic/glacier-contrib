# liquefier_in_2d: validating the 2+1D wake with an eta response against 3D

The jet's medium response computed in 2+1D hydro, with its distribution in eta_s rebuilt from
**moment legs**, checked event by event against the same events in boost-invariant 3+1D hydro.
Model results, not vetted.

Method and plan: the Claude Doc "Plan: the liquefier wake in 2+1D hydro with an eta response"
(<https://claude.ai/artifact/TsV3brbr42XVC4PnbG16Yt>) and `docs/Plans/PLAN_wake_2d.md`. The
production driver is `../prod_AuAu_0_10_jet/run_prod_wake_2d.py`, the analysis side
`jetscape.wake2d`. Branches `wake_in_2d` of X-SCAPE, jhputschke/iSS and js-contrib.

## What is compared

Per jet event the 2D job runs the background (MUSIC_1, TRENTo + free streaming + 2+1D MUSIC, the
SIMS 2D AA22 chain) and 2D jet legs whose droplets are weighted by powers of
u = eta_d - eta_c (eta_c: the energy-weighted mean rapidity of the event's droplets). In linear
response on a boost-invariant background their differences to the background are the wake's
eta_s moments about eta_c at every transverse point:

| leg | weight | moment |
|---|---|---|
| A | 1 | M0 = A - bg (exact) |
| B+, B- | u > 0, -u < 0 | M1 = B+ - B- (exact) |
| C | u^2 (+ the kernel's own eta'^2, exact) | **calibrated** route: M2 = (C - bg) + sigma_r^2 M0 |
| C_s | as C, plus X-SCAPE's second-moment solver | **solver** route: M2 = C_s - bg |

The solver (opt-in, `--m2 solver|both`) transports the first eta moment of the eta momentum on
the 2D background (linearized ideal hydro, driven by leg A's pressure perturbation and the
kernel's eta current) and adds its divergence to leg C; no width is calibrated. The calibrated
route needs sigma_r, the hydro's own longitudinal spreading (the kernel's width is already in
leg C); default 0.20 until these runs calibrate it.

The 3D reference (`ref3d.py`) replays every event: the same job XML without the hard process,
the energy loss and the moment legs (the same TRENTo + free-streaming event), the background and
one jet leg in 3+1D with the boost-invariant initial state extruded in eta_s
(`<Hydro><MUSIC><extrude_eta>`), and the CausalLiquefier in its 3D mode given the event's
recorded droplets. The two chains therefore share the medium, the showers and the droplets; they
differ by the projection to 2+1D (and the non-linearity it neglects) and by the rebuild.

Compared (`compare.py`):

1. **Fluid moments** (validation step 1): M0, M1, M2 of the wake's tau T^{tau tau} (ideal part)
   about eta_c, summed over the plane and per transverse cell, 3D against 2D. M0 and M1 test the
   linear-response exactness, M2 the two routes.
2. **sigma_r** (step 2): (M2_3D - (C - bg)) / M0 per tau, in the excess and the depletion.
3. **Hadrons** (step 3): the wake's direct hadrons without sampling noise (smooth Cooper-Frye of
   jet minus background, resolved in y, pT and the azimuth to the parton: `smooth_phi.py`), 3D
   against the 2D rebuild (`smooth2d.py`, both routes): dN/ddphi per pT bin and dSum pT/ddphi at
   |y - y_gun| < 1, dN/dDelta y on the near and away side, identified spectra. Sampled hadrons
   (iSS with decays, the decay products at their primary's production point) as a cross-check.

## The runs

| case | gun | note |
|---|---|---|
| `gluon_y0` | gluon, pT 60 GeV, y 0 | the basic case: M1 ~ 0 |
| `gluon_y1p5` | gluon, 60 GeV, y 1.5 | forward: M1 and the shift of the wake |
| `quark_y0` | u quark, 60 GeV, y 0 | quark against gluon |
| `dijet_dy1p25` | gluon pair, 100 GeV, y 0 and -1.25 (PGunDiJet) | two wakes, the CMS-like separation |
| `dijet_dy2p5` | gluon pair, 100 GeV, y 1.25 and -1.25 | wakes far apart in eta: the Gram-Charlier limit |

Common: 0-10 % Au+Au 200 GeV (`config/AuAu_SIMS_2d_AA22_v2.xml`), phi random per event, one
background per event, `--m2 both` (both routes on the same events), `--correlated --oversample
OVERSAMPLE`, 3D grid |eta_s| < 5 in cells of 0.2 (the 2D XML's transverse grid, +-15 fm in 0.2),
the liquefier's settings of the XML (Bjorken frame, tau_delay 1 fm/c).

```bash
conda activate js_fno
export JETSCAPE_BUILD=<X-SCAPE wake_in_2d build> XSCAPE=<its source tree>
CASES=gluon_y0 NEV=2 OVERSAMPLE=10 OUT=/tmp/l2d ./make_data.sh      # pilot (~6 min)
OUT=/data/liquefier_in_2d NEV=20 ./make_data.sh                      # every case
STAGE=figs OUT=/data/liquefier_in_2d ./make_data.sh                  # only the figures
```

Per case `$OUT/<case>/`: the 2D job's hadron files (`*_hadrons_<tag>.h5`), `*_surfaces.h5`
(surfaces, droplets, fields at tau = 2, 3, 4, 6, 8), `*_ref3d.h5` and
`*_ref3d_hadrons_{bulk_jet,bulk_bg}.h5`, `*_smooth2d.npz`; the figures and `summary.json` in
`$OUT/figs/`.

Cost (GB10, CUDA): the 2D job ~5 s per event (background, five 2D legs, iSS on six surfaces,
Colorless); the 3D replay ~2 min per event (two 3+1D MUSIC runs on 150 x 150 x 50 cells from
tau0, the moments, iSS and the phi-resolved smooth Cooper-Frye of two 3D surfaces); the 2D fold
~20 s per event.

## Figures (`compare.py`, per case)

| file | content |
|---|---|
| `<case>_fig1_moments.png` | M0, M1, M2 against tau (3D line, 2D points), the sigma_r^2 3D asks for, the 2D / 3D ratios |
| `<case>_fig2_maps.png` | the moments per cell at tau = 4 fm/c, parton along +x: 3D, 2D, 2D - 3D |
| `<case>_fig3_dphi.png` | direct charged wake hadrons against dphi to the parton, per pT bin, and dSum pT/ddphi; 2D - 3D |
| `<case>_fig4_deta.png` | the same against Delta y = y - y_gun: all, near side, away side |
| `<case>_fig5_spectra.png` | identified near-side spectra, 2D / 3D |
| `<case>_fig6_sampled.png` | sampled charged hadrons (iSS, decays): the cross-check |
| `summary.json` | 2D / 3D moment ratios, sigma_r^2 from 3D, near / away yields and Delta y widths |

## Results so far (pilot: `gluon_y0`, 2 events, 2026-12-05)

Too few events for numbers with errors; what the pilot already shows:

- **M0**: 2D / 3D = 0.97 at tau = 4 fm/c, 1.01 at 8 fm/c.
- **M2**: the calibrated route with sigma_r = 0.20 gives 1.14 and 1.02 of 3D; the ideal solver
  0.72 and 0.79 (it lacks the viscous parts of T^{eta eta} and T^{i eta}). 3D asks for
  sigma_r^2 = 0.02-0.045 (sigma_r 0.15-0.21), similar in the excess and the depletion.
- **Hadrons, dphi**: the 2D rebuild follows 3D in every pT bin (within ~8 % at the peak).
- **Hadrons, Delta y**: near- and away-side yields agree within 3 % and 6 %, but the 2D wake
  is narrower (near-side rms 0.44 / 0.42 against 0.51) and peaks higher, although its fluid M2
  matches: the 3D wake's longitudinal flow spreads the hadrons' y beyond the 2D legs'
  boost-invariant emission, and three moments miss the 3D tails. To be quantified with the
  full runs.

## Known limitations

- The solver is ideal (MUSIC stores no pi^{mu nu}); the calibrated route depends on sigma_r.
- iSS's correlated sampling shares only ~40 % of a leg's hadrons with its background (the jet
  changes every surface cell at the 1e-5 level), so sampled weighted wakes need many
  oversamples; the smooth Cooper-Frye comparison has no such noise but is Boltzmann, ideal part,
  direct hadrons only.
- The smooth spectra are in rapidity y, the sampled ones in pseudorapidity.
- Linear response: each moment is a difference of two full MUSIC runs; the 3D replay measures
  what the non-linearity costs.
