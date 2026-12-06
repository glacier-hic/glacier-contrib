# Wake approx. in 2+1D

A quick exploration tool, not suited for physics results

The 2+1D wake approximation gets **η-integrated correlations** (wake yields, Δφ correlations to the jet, cone sums) to **5–10 %** of the same events in 3+1D hydro. **Rapidity (Δη, Δy) shapes are not reliable:** a single parton's wake comes out 15–20 % too narrow in Δy, two wakes more than about 2 units apart are smeared into one, and no structure finer than about one unit in rapidity can be reproduced. Think of it as quick exploration of correlation observables, detector responses and parameter dependences, **not** as a production for comparisons with data: for those use the full 3+1D chain ([Au+Au jets (two stages)](https://jhputschke.github.io/js-contrib/run/auau-jet/index.md): the real wake). Compared with 3D at RHIC only (Au+Au 200 GeV, 0–10 % and one 20–30 % case). Model results, not vetted.

Requires js-contrib later than 1.7

The production, `jetscape.wake2d` and the comparison scripts are in the releases after v1.7; v1.7 and its containers and Mac wheel do not have them.

How good is the [wake approximation in 2+1D](https://jhputschke.github.io/js-contrib/run/wake-2d/index.md)? Every event of a 2D job was **replayed in boost-invariant 3+1D hydro**: the same TRENTo + free-streaming medium (extruded in ηs), the same showers and the same liquefier droplets, now deposited with the kernel's full ηs dependence. The two chains differ only by the projection to 2+1D (and the non-linearity it neglects) and by the rebuild from moments, so the comparison measures exactly the approximation. The hadrons are compared **without sampling noise**: a smooth Cooper–Frye of the jet leg minus the background (direct π, K, p, Boltzmann, ideal part), resolved in y, pT and the azimuth, for 3D and for the 2D rebuild. The remaining error bars are event-to-event fluctuations. Everything is in js-contrib's [`example/liquefier_in_2d`](https://github.com/jhputschke/js-contrib/tree/main/contribs/PyJetscape/example/liquefier_in_2d) (README, `make_data.sh`, the comparison scripts and the notebook `liquefier_in_2d_results.ipynb`).

## The runs

Au+Au 200 GeV, 0–10 % (`config/AuAu_SIMS_2d_AA22_v2.xml`), one medium per event, φ random per event, both routes of the second moment on the same events (`--m2 both`); the 3D grid |ηs| < 5 in cells of 0.2. 170 jet events in 12 cases:

| case                                                  | what                              | events  | tests                          |
| ----------------------------------------------------- | --------------------------------- | ------- | ------------------------------ |
| gluon 20, 40 GeV, y = 0                               | parton gun                        | 20 each | the basic case                 |
| quark 20, 40 GeV, y = 0                               | parton gun                        | 10 each | quark against gluon            |
| gluon 60 GeV, y = 0                                   | parton gun                        | 10      | stress test of linear response |
| gluon 40 GeV, y = 1.5                                 | parton gun                        | 10      | M1 ≠ 0: the wake's shift in η  |
| gluon pair 40 GeV, Δy = 1.25                          | PGunDiJet                         | 10      | two overlapping wakes          |
| gluon pair 40 GeV, Δy = 2.5 (also with `--moments 3`) | PGunDiJet                         | 10 + 10 | two wakes far apart            |
| PythiaGun, pTHat 20–30 and 30–40 GeV                  | real events, Pythia's ISR and MPI | 30 + 20 | the leading-jet axis           |
| gluon 40 GeV, y = 0, **20–30 %**                      | parton gun                        | 10      | σr in another centrality       |

For the parton guns the axis is the gun's direction; for PythiaGun it is the **leading jet** (anti-kT R = 0.4 of the event's own hadrons, |η| < 1, pT > 10 GeV), and events without one are left out (7 of 30 and 2 of 20).

## Results

2D / 3D (1 = perfect), calibrated route; the fluid moments averaged over τ = 4–8 fm/c:

|                             | single partons (gluons, quarks, 20–60 GeV) | gluon pair Δy = 1.25 | PythiaGun 20–30 / 30–40 GeV | gluon 40, 20–30 % |
| --------------------------- | ------------------------------------------ | -------------------- | --------------------------- | ----------------- |
| M0 (η-integrated wake)      | 1.00–1.03                                  | 1.01                 | 1.02 / 1.00                 | 1.01              |
| M1 (shift in η)             | y = 1.5: 0.82                              | 1.01                 | 0.99 / 0.96                 | –                 |
| M2 calibrated / solver      | 0.98–1.43 / 0.63–0.93                      | 1.06 / 1.00          | 1.02 / 1.00, 1.01 / 0.97    | 1.13 / 0.80       |
| wake yield near / away side | 1.05–1.09 / 1.04–1.16                      | 1.06 / 1.02          | 1.08 / 1.04, 1.01 / 1.06    | 1.09 / 1.08       |
| Δφ peak (1 < pT < 2 GeV)    | 1.06–1.12                                  | 1.03                 | 0.97 / 1.05                 | 1.10              |
| Δy rms, near side           | **0.80–0.86**                              | (two peaks)          | **1.34** / 0.96             | 0.92              |

*All cases at a glance: the fluid moments (left), the hadron yields and Δy widths (middle) and the σr² 3D asks for (right). The Δy width of the gluon pair at Δy = 1.25 is two peaks, not a width.*

**At the fluid level the projection works.** M0, the η-integrated wake, agrees within 1–3 % in every case and at every τ, also for the 60 GeV gluon: linear response on the boost-invariant medium holds. M1 is close where it matters. The calibrated M2 works around τ = 6–8 fm/c, where the wake freezes out (σr² grows from ~0 at 2 fm/c to 0.035–0.05 at 8 fm/c, the same in 0–10 % and 20–30 %), and overshoots earlier; the ideal η-moment solver misses about a quarter of the spreading for single partons.

*40 GeV gluon, 20 events: the wake's ηs moments against τ, 3D (line) and the 2D legs (points), and the ratios.*

### Δφ: the strength of the method

*40 GeV gluon: the wake's direct charged hadrons at |y − ygun| < 1 against Δφ to the parton, per pT bin and the pT sum; below 2D − 3D. Blue: calibrated route, red: solver.*

The Δφ shapes follow 3D in every pT bin; the peak comes out 6–12 % high (the rebuild puts a bit more of the wake into |Δy| < 1, see below). The same in real events:

*PythiaGun, pTHat 30–40 GeV, 18 events with a leading jet: Δφ to the leading jet. Most of the wake sits on the away side: the leading jet is the less quenched of two nearly balanced partons.*

### Δy: only the gross shape

*40 GeV gluon: against Δy = y − ygun, all Δφ, near and away side. The 2D wake is narrower and peakier.*

**A single parton's wake is 15–20 % too narrow in Δy**, in every single-parton case, both routes, 20–60 GeV alike, although the fluid's ηs width (M2) matches. The width is lost at freeze-out: in 3D the wake flows longitudinally (its rapidity relative to the Bjorken flow grows as 0.42 (ηs − ηc) at 4 fm/c, 0.14 at 8 fm/c) and tilts the freeze-out surface in ηs, and both broaden the emission, more for low mT (extra variance ≈ 0.10 GeV / mT). The 2D legs freeze out boost-invariantly and cannot have this.

*Two 40 GeV gluons at y = 1.25 and −1.25: 3D keeps two wakes, the 2D rebuild gives one bump between them. Third-moment legs (`--moments 3`) do not help.*

**Two wakes far apart are smeared into one.** The rebuild is one Gram–Charlier basis per event around ηc, so at most one bump in η per transverse point. At Δy = 1.25 the two wakes still pass, at 2.5 they do not. In real events this shows up as well:

*PythiaGun, pTHat 20–30 GeV: around the leading jet the 2D near-side wake is broader than 3D's (lower peak, wider tails): the other parton's wake, often far away in y, pulls it. The 3D away side's dip at Δy = 0 is about one standard error; whatever its origin, a structure like it cannot be rebuilt.*

## Limitations

- **Correlations only.** What the method gets right are η-integrated quantities: yields, Δφ correlations, cone sums around a jet, at 5–10 %. Use Δy (Δη) distributions at most for widths and gross shapes, with the width caveat above; nothing finer than about one unit of rapidity.
- **Separated jets.** Jets more than about 2 units apart in rapidity are out of scope (one basis per event); η-bin legs would be needed.
- **σr.** The calibrated route uses one constant σr = 0.20, calibrated here at RHIC; it overshoots M2 at early τ and in smaller media (1.13 at 20–30 %). The solver route is ideal hydro (MUSIC stores no πμν).
- **The reference is boost-invariant.** The 3D replay extrudes the 2D medium in ηs, so the comparison tests the projection and the rebuild, not the finite rapidity plateau of a real RHIC medium (which matters at y ≈ 1.5).
- **RHIC only.** No comparison at the LHC, one centrality besides 0–10 %, statistics of 10–30 events per case.
- **Sampling noise.** The hadron comparison with 3D is noise-free by construction. Sampled hadrons (what a production writes) carry large noise in the weighted wake: iSS's correlated sampling shares only ~40 % of a leg's hadrons with the background. The needed oversampling per observable has not been studied.
- **Direct hadrons.** The noise-free comparison is Boltzmann, ideal part, without decays; the sampled cross-check with decays (iSS, per case in the example's figures) is too noisy at these statistics to test more than the gross shape.

## Using the files

`jetscape.wake2d.Wake2D` opens a job's files and gives, per event and sample, every leg's and the background's hadrons with their weights (`ev["wake"]`) and the jet's own hadrons (`ev["frag"]`). Sum the weights in your bins; the background's hadrons carry negative weights, so the sum is the wake. An example, the wake's hadrons at 1 < pT < 2 GeV against Δφ to the leading jet, with errors over jet events:

```python
import glob
import numpy as np
import fastjet
from jetscape.wake2d import Wake2D

edges = np.linspace(-np.pi, np.pi, 25)
jd = fastjet.JetDefinition(fastjet.antikt_algorithm, 0.4)
per_event = []                                     # one histogram per jet event
for stem in sorted(glob.glob("OUT/wake2d/*_hadrons_bulk_jet.h5")):
    stem = stem[: -len("_hadrons_bulk_jet.h5")]
    with Wake2D(stem) as w:                        # calibrated route, sigma_r 0.20
        for e in w.events():
            h = np.zeros(len(edges) - 1)
            ok = False
            for k in range(w.n_samples(e)):
                ev = w.event(e, k)
                # the axis: the leading anti-kT R = 0.4 jet of the jet's own hadrons
                f = ev["frag"]
                p = np.asarray(f["p"], np.float64).reshape(-1, 4)
                sel = ~np.isin(np.abs(f["pid"]), (12, 14, 16)) & (np.hypot(p[:, 1], p[:, 2]) > 0.2)
                cs = fastjet.ClusterSequence(
                    [fastjet.PseudoJet(*q[[1, 2, 3, 0]]) for q in p[sel]], jd)
                jets = [j for j in fastjet.sorted_by_pt(cs.inclusive_jets(10.0)) if abs(j.eta()) < 1]
                if not jets:
                    break                          # no jet in the acceptance: skip the event
                ok = True
                # the wake: every leg's and the background's hadrons with their weights
                wk = ev["wake"]
                pt = np.hypot(wk["p"][:, 1], wk["p"][:, 2])
                eta = np.arctanh(wk["p"][:, 3] / np.linalg.norm(wk["p"][:, 1:], axis=1))
                s = (pt > 1) & (pt < 2) & (np.abs(eta - jets[0].rap()) < 1)
                dphi = np.angle(np.exp(1j * (np.arctan2(wk["p"][s, 2], wk["p"][s, 1]) - jets[0].phi_std())))
                h += np.histogram(dphi, edges, weights=wk["weight"][s])[0] / w.n_samples(e)
            if ok:
                per_event.append(h / np.diff(edges))
per_event = np.array(per_event)
mean = per_event.mean(0)
err = per_event.std(0, ddof=1) / np.sqrt(len(per_event))   # errors over jet events
```

- **The route:** `Wake2D(stem, m2="solver")` for files made with `--m2 solver` or `both`; `sigma_r=` changes the calibrated σr (default `jetscape.wake2d.SIGMA_R_DEFAULT`, 0.20).
- **Weights are per unit ηs** and come from each hadron's production point (ηs = atanh(z/t)); keep the analysis window inside the files' `--y-window`.
- **Statistics:** errors over jet events, as everywhere; the sampled wake is noisy, so expect to need many events and samples (above).
- `w.info(e)` gives the event's ηc, the droplets' rapidity variance, energy and number, and pTHat.

## Reproducing the comparison

From `example/liquefier_in_2d` (a source build after js-contrib v1.7 with its X-SCAPE contrib, CUDA GPU):

```bash
export JETSCAPE_BUILD=<X-SCAPE build> XSCAPE=<X-SCAPE source tree>
CASES=gluon20_y0 NEV=2 OVERSAMPLE=5 OUT=/tmp/l2d ./make_data.sh     # pilot (~3 min)
OUT=/data/liquefier_in_2d ./make_data.sh                            # all 12 cases (~2.3 h on a GB10)
L2D_OUT=/data/liquefier_in_2d jupyter lab liquefier_in_2d_results.ipynb
```

Per case the 2D job (`run_prod_wake_2d.py` with surfaces, droplets and fields), its 3D replay (`ref3d.py`), the noise-free 2D fold (`smooth2d.py`), then the figures (`compare.py`) and the width diagnostics (`diag_width.py`). A 3D replay takes 40–70 s per event on the GB10 (more droplets take longer), three or four at once (~15 GB each).
