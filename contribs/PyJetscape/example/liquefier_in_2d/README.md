# liquefier_in_2d: validating the 2+1D wake with an eta response against 3D

The jet's medium response computed in 2+1D hydro, with its distribution in eta_s rebuilt from
**moment legs**, checked event by event against the same events in boost-invariant 3+1D hydro.
Model results, not vetted.

Method and plan: the Claude Doc "Plan: the liquefier wake in 2+1D hydro with an eta response"
(<https://claude.ai/artifact/TsV3brbr42XVC4PnbG16Yt>) and `docs/Plans/PLAN_wake_2d.md`. The
production driver is `../prod_AuAu_0_10_jet/run_prod_wake_2d.py`, the analysis side
`jetscape.wake2d`. Requires js-contrib later than 1.7 (until merged: the branches `wake_in_2d` of
X-SCAPE, jhputschke/iSS and js-contrib).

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

RHIC: 0-10 % Au+Au 200 GeV (`config/AuAu_SIMS_2d_AA22_v2.xml`), partons at the wake scan's
energies (20, 40 GeV) and a 60 GeV stress case.

| case | gun | events | what it tests |
|---|---|---|---|
| `gluon20_y0`, `gluon40_y0` | gluon 20 / 40 GeV, y 0 | 20 each | the basic case; the non-linearity grows with the deposit |
| `quark20_y0`, `quark40_y0` | u quark 20 / 40 GeV, y 0 | 10 each | quark against gluon |
| `gluon40_y1p5` | gluon 40 GeV, y 1.5 | 10 | M1 != 0, the wake's forward shift |
| `dijet40_dy1p25` | gluon pair 40 GeV, y 0 and -1.25 (PGunDiJet) | 10 | two overlapping wakes |
| `dijet40_dy2p5` | gluon pair 40 GeV, y 1.25 and -1.25 | 10 | wakes far apart: the limit of one Gram-Charlier basis |
| `dijet40_dy2p5_m3` | the same with `--moments 3` (D+, D- legs) | 10 | does M3 help |
| `gluon60_y0` | gluon 60 GeV, y 0 | 10 | stress test of linearity |
| `pythia20_30`, `pythia30_40` | PythiaGun, pTHat 20-30 / 30-40 GeV, hardest parton at \|y\| < 1 | 30 / 20 | step 4: real events, the leading-jet axis |
| `gluon40_y0_c20_30` | gluon 40 GeV, y 0, **20-30 %** | 10 | sigma_r in another centrality |

PythiaGun runs with Pythia's own ISR and MPI, no extra hard scatterings. Its wake is measured
against the **leading jet** (`results.event_axes`): anti-kT R = 0.4 of the event's fragments
(all hadrons but neutrinos, pT > 0.2 GeV) at |eta| < 1 with pT > 10 GeV, cached in
`<stem>_axes.npz`; events without one are left out (7 of 30, 2 of 20). The hardest shower
initiator is kept as the cross-check axis. The 20-30 % case changes the XML's TRENTo
centrality cut (`CENT` in `make_data.sh`).

Common: phi random per event (guns), one background per event, `--m2 both` (both routes on the same
events), surfaces, droplets and fields at tau = 2, 3, 4, 6, 8 fm/c, `--correlated --oversample
20` (the sampled cross-check), hadrons kept at |eta| < 3; 3D grid |eta_s| < 5 in cells of 0.2
(the 2D XML's transverse grid, +-15 fm in 0.2); the liquefier's settings of the XML (Bjorken
frame, tau_delay 1 fm/c).  The 3D reference is boost-invariant by construction, so these runs
test the projection and the rebuild, not the finite rapidity plateau of a real RHIC medium
(which matters at y = 1.5).

```bash
conda activate js_fno
export JETSCAPE_BUILD=<X-SCAPE wake_in_2d build> XSCAPE=<its source tree>
CASES=gluon20_y0 NEV=2 OVERSAMPLE=5 OUT=/tmp/l2d ./make_data.sh     # pilot (~3 min)
OUT=/data/liquefier_in_2d ./make_data.sh                            # every case (~2.3 h)
STAGE=figs OUT=/data/liquefier_in_2d ./make_data.sh                 # only the figures
```

Per case `$OUT/<case>/`: the 2D job's hadron files (`*_hadrons_<tag>.h5`), `*_surfaces.h5`
(surfaces, droplets, fields), `*_ref3d.h5` and `*_ref3d_hadrons_{bulk_jet,bulk_bg}.h5`,
`*_smooth2d.npz`, the logs; the figures and `summary.json` in `$OUT/figs/`.

Cost (GB10, CUDA; measured): the 2D job ~5 s per event with the fields and both routes; the 3D
replay 40 s per event alone, **33 s per event with 4 replays at once** (`JOBS3D`, default 4; ~15
GB each): two 3+1D MUSIC runs of 150 x 150 x 50 cells from tau0 (15 s), reading the stored
evolution (5 s), the moments on the GPU (1 s), the phi-resolved smooth Cooper-Frye of two 3D
surfaces (17 s; float32 terms with float64 chunk sums, 2e-6 of the wake), iSS with 20 samples
(2 s); the 2D fold ~10 s per event.  The nine gun cases: ~1.5 h; step 4 and the 20-30 % case (70 events): ~45 min.

For comparison, production (not these scripts; 40 GeV gluon, 10 events per job, one background
per 5 events, 1 iSS sample): the 3D two-stage chain (3dMCGlauber + 3+1D MUSIC, jet leg restarted
from the background's checkpoint) 5.9 s per event alone, 3.5 s per event with 4 jobs (~1000
events/h, 5.9 GB per job); the 2D moment legs 1.9 s and 0.9 s (~4100 events/h, 1.5 GB per job):
a factor 3-4 at RHIC.

## Figures (`compare.py`, per case; the axis is the gun's direction, for PythiaGun the leading jet)

| file | content |
|---|---|
| `<case>_fig1_moments.png` | M0, M1, M2 against tau (3D line, 2D points), the sigma_r^2 3D asks for, the 2D / 3D ratios |
| `<case>_fig2_maps.png` | the moments per cell at tau = 4 fm/c, parton along +x: 3D, 2D, 2D - 3D |
| `<case>_fig3_dphi.png` | direct charged wake hadrons against dphi to the parton, per pT bin, and dSum pT/ddphi; 2D - 3D |
| `<case>_fig4_deta.png` | the same against Delta y = y - y_gun: all, near side, away side |
| `<case>_fig5_spectra.png` | identified near-side spectra, 2D / 3D |
| `<case>_fig6_sampled.png` | sampled charged hadrons (iSS, decays): the cross-check |
| `summary.json` | 2D / 3D moment ratios, sigma_r^2 from 3D, near / away yields and Delta y widths |

## Results (RHIC, 2026-12-05): steps 1-3 (110 gun events, 9 cases)

The notebook `liquefier_in_2d_results.ipynb` has the tables and figures (data:
`~/JetScape/X-SCAPE-wake2d/runs_liquefier_in_2d` on the GB10; `L2D_OUT` names another copy).

| criterion | result |
|---|---|
| M0 within 5 % (tau >= 4) | **pass** in every case: 1.00 +- 0.02 (worst 1.06) |
| M1 within 10 % (y != 0) | pass for the dijet at Delta y 1.25 (1.00-1.04); gluon at y 1.5: 0.77-0.91 of 3D's small backward shift (M1 / M0 ~ -0.05), ~1 sigma at 10 events |
| M2 calibrated within 10 % | pass for gluons 20 / 40 GeV, y 1.5, dijets at tau 6-8; overshoots early (sigma_r^2 grows from ~0 at 2 fm/c to 0.035-0.07 at 8 fm/c); 60 GeV and quarks 1.1-1.4 |
| M2 solver (information) | 0.75-0.80 for single gluons (quarks 0.6-0.85), ~1.0 for dijets: the ideal solver misses ~1/4 of the spreading |
| yields within 5 % | near +5-9 %, away +4-16 %: mostly just outside |
| dphi peak within 5 % | shapes follow 3D in every pT bin; peak +6-12 % |
| near-side Delta y rms within 10 % | **fail** in every single-parton case and both routes: 0.80-0.86 of 3D (0.42-0.45 against 0.49-0.53), not energy dependent |
| dijets | Delta y 1.25: moments pass, yields within 2-6 %; Delta y 2.5: one Gram-Charlier basis cannot separate the two wakes, `--moments 3` does not help |

In short: the projection to 2+1D is right at the fluid level (M0 exact, M1 close); the
calibrated second moment works where the wake freezes out (sigma_r ~ 0.2); eta-integrated hadron
observables (yields, dphi correlations) are good to 5-10 %; the hadron wake is 15-20 % too
narrow in Delta y (the 3D wake's longitudinal flow broadens its emission), which a hadron-level
smearing in y with sigma ~ 0.3 should fix; jets more than ~2 units apart need eta-bin legs.

**Why Delta y is narrower** (`diag_width.py`, 40 GeV gluons): the fluid's eta_s width matches
3D; the hadron width is lost at freeze-out. The 3D wake flows longitudinally (y_L ~ kappa
(eta_s - eta_c), kappa 0.42 at 4 fm/c, 0.14 at 8) and tilts the freeze-out surface in eta_s;
both broaden the emission, more for low m_T (extra variance ~1/m_T: 0.13, 0.06, 0.024 in the pT
bins 0.5-1, 1-2, 2-4 GeV, alike in every case). Removing them from the 3D surfaces closes the gap
above 2 GeV and about half of it below.

## Results: step 4 (PythiaGun) and sigma_r at 20-30 % (2026-12-05)

| case | events used | M0 | M1 | M2 cal. / solver | near / away yield | dphi peak | Delta y rms near / away |
|---|---|---|---|---|---|---|---|
| `pythia20_30` | 23 | 1.02 | 0.99 | 1.02 / 1.00 | 1.08 / 1.04 | 0.97 | 1.34 / 0.97 |
| `pythia30_40` | 18 | 1.00 | 0.96 | 1.01 / 0.97 | 1.01 / 1.06 | 1.05 | 0.96 / 0.97 |
| `gluon40_y0` (0-10 %) | 20 | 1.00 | - | 1.07 / 0.80 | 1.05 / 1.04 | 1.07 | 0.82 / 0.87 |
| `gluon40_y0_c20_30` | 10 | 1.01 | - | 1.13 / 0.80 | 1.09 / 1.08 | 1.10 | 0.92 / 0.91 |

2D / 3D, calibrated route, moments averaged over tau = 4-8 fm/c; M1 summed with the sign of each
event's eta_c (`results.moment_ratios`).

- **PythiaGun: the method holds.** The fluid moments agree within 1-4 % on both routes (the
  droplets are spread over both partons and ISR, eta_var ~ 1-2.5, so the rebuild's width is set
  by the droplets, as for the gun pairs); hadron yields 1-8 % high, the dphi peak within 5 %. The
  Delta y widths: away side 0.97 of 3D in both samples, near side 0.96 at 30-40 GeV, but 1.34 at
  20-30 GeV, where the 2D near-side wake is *broader* than 3D's (lower peak, wider tails). When
  the two partons' wakes sit far apart in y, the one Gram-Charlier basis about eta_c smears the
  near-side wake toward the other one: the dijet-at-Delta-y-2.5 limit, now in real events. The
  single parton's narrowness is diluted by the same mixing. Most of
  the wake sits on the away side of the leading jet (3D away yield 3.6 against 1.4-2.0 near).
- **The leading parton is no useful axis at these energies.** The two hard partons are nearly
  balanced (ISR), quenching decides which one leads: at 30-40 GeV the leading jet is on the
  hardest parton's away side in 10 of 18 events (median |dphi| 2.85), at 20-30 GeV in 6 of 23.
- **sigma_r does not depend on the centrality.** At 20-30 % 3D asks for sigma_r^2 = 0.003 /
  0.022 / 0.036 (excess) and 0.019 / 0.020 / 0.053 (depletion) at tau = 2 / 4 / 8 fm/c, against
  -0.009 / 0.023 / 0.045 and 0.022 / 0.017 / 0.034 at 0-10 %: the same within the scatter. The
  smaller medium freezes out earlier, where sigma_r^2 is still ~0.02, so the constant 0.20
  overshoots M2 a little more (1.06-1.17 at tau = 4-8 fm/c). A sigma_r(tau), the same at both
  centralities, would serve; the constant one is good to 10-15 % in M2.

**Decision (2026-12-05):** the method is used with these known deficits: eta-integrated
observables (yields, dphi correlations) at 5-10 %, Delta eta distributions with the width
caveat, jets more than ~2 units apart out of scope. A width correction (rapidity smearing with
sigma_c^2 ~ 0.10 GeV / m_T) and the other improvements are optional. Step 4 and the centrality
check (above) support it. Next: validation step 5 (the dijet observable at RHIC acceptance).

## Known limitations

- The solver is ideal (MUSIC stores no pi^{mu nu}); the calibrated route depends on sigma_r.
- iSS's correlated sampling shares only ~40 % of a leg's hadrons with its background (the jet
  changes every surface cell at the 1e-5 level), so sampled weighted wakes need many
  oversamples; the smooth Cooper-Frye comparison has no such noise but is Boltzmann, ideal part,
  direct hadrons only.
- The smooth spectra are in rapidity y, the sampled ones in pseudorapidity.
- Linear response: each moment is a difference of two full MUSIC runs; the 3D replay measures
  what the non-linearity costs.
