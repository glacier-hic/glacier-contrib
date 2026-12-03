# bayes: PyJetscape design points for GPBayesTools-HIC

`pyjs_bayes.py` connects the Au+Au validation chain (`../AuAu-RHIC`) to
[GPBayesTools-HIC](https://github.com/Hendrik1704/GPBayesTools-HIC) (PCGP/PCSK emulators of BAND's
[surmise](https://github.com/bandframework/surmise), emcee, PTLMC, pocoMC). It writes one user XML and
the run commands per design point, collects each point's R<sub>AA</sub> from `auau_raa.py`, and writes the
data with its full covariance, all in GPBayesTools-HIC's formats. It does not import GPBayesTools-HIC.

**Model results, not vetted.** Sketch: the observable set, the error model and the run size per point
are first choices, to be revisited before a campaign.

## The spec

`spec_hard_2d.yaml` is the first calibration: MATTER + LBT on the 2+1D medium
(`config/AuAu_SIMS_2d_AA22.xml`), with the virtuality dependence of JETSCAPE arXiv:2408.08247 (Eq. 8).
That is Matter's `QhatParametrizationType 6`:
f = (e^{c3 (1 − x_B)} − 1) / (1 + c1 ln(μ²/Λ²) + c2 ln²(μ²/Λ²)), normalised at Q0, with x_B = μ²/2E
(M = 1 GeV in the code) and Λ² = 0.04 GeV². So c1, c2, c3 = `qhatA`, `qhatB`, `qhatC`.

| parameter | prior | XML |
|---|---|---|
| α_s^fix | [0.1, 0.5] | `Eloss/Matter/alphas`, `Eloss/Lbt/alphas` (tied) |
| Q0 | [1, 10] GeV | `Eloss/Matter/Q0`, `Eloss/Lbt/Q0` (tied) |
| τ0 (energy-loss start) | [0.1, 1.5] fm/c | `Eloss/tStart` (with `tStartFromHydro 0`) |
| ln c1, ln c2 | [−5, ln 10] | `Eloss/Matter/qhatA`, `qhatB` |
| ln c3 | [−3, ln 100] | `Eloss/Matter/qhatC` |

- **Spec entries:**
  - Each parameter lists the XML elements it sets.
  - `path@attr` sets an attribute (TRENTo's `IS/Trento/TransInputs@nucleon-width`).
  - `scale: ln` makes the design uniform in ln(value) and writes exp() into the XML.
  - `fixed` holds the settings applied to every point.
- **Soft parameters** for a joint design are commented in the spec. If `Preequilibrium/taus` is a
  parameter, `pyjs_bayes.py` keeps free streaming's frames 0.1 fm/c apart: taus = tauj + k·0.1,
  `ntau` = k, MUSIC's τ0 = taus. The design files record the taus actually used.
- **Observables:**
  - PHENIX π⁰ (0–10 %, 5–20 GeV)
  - STAR (h⁺+h⁻)/2 (0–5 %, 5–10 GeV)
  - STAR charged jets R = 0.2 and 0.4 (0–10 %, 8–30 GeV)

  They come in two emulator groups, `hadrons` and `jets`. Bins are matched to `auau_raa.py`'s bins
  by (lo, hi).
- **Data errors:**
  - Uncorrelated: statistical errors, and STAR's combined hadron errors.
  - Fully correlated: STAR's jet "correlated" systematics, and normalisations (PHENIX type C 9.86 %,
    STAR N_bin 16 %).
  - Length-correlated: PHENIX type B and STAR's jet "shape" systematics (power exponential,
    ℓ = 0.2 on p<sub>T</sub> rescaled to [0, 1], as in arXiv:2102.11337).
  - Asymmetric errors are averaged.

## Steps

```bash
python pyjs_bayes.py design  spec_hard_2d.yaml --npoints 120 --seed 1 --out DESIGN       # main set
python pyjs_bayes.py design  spec_hard_2d.yaml --npoints 30 --seed 2 --set validation --out DESIGN
DOUT=/data/bayes PP19_ROOT=/data/pp19 DESIGN/commands_main.sh                              # GPU: run + R_AA
python pyjs_bayes.py collect spec_hard_2d.yaml --out DESIGN --set main                      # -> training_*.pkl
python pyjs_bayes.py expdata spec_hard_2d.yaml --out DESIGN                                 # -> expdata.pkl, _cov.npy
python pyjs_bayes.py xml     spec_hard_2d.yaml --points batch2.tsv --set b2 --out DESIGN    # active learning
```

- **`design`:** a Latin hypercube from scipy, no R needed. GPBayesTools-HIC's own `Design` (MaxPro, in
  R) can be used instead: write its points as a TSV (`point` then the parameters in spec order) and
  pass it to `xml`.
- **`commands_<set>.sh`:** runs `run_validation.sh --medium 2d ... -- --user-xml <point>.xml`; the
  later `--user-xml` replaces the one in `auau_run1_args_2d.txt`. Then
  `auau_raa.py --tag bayes_<name>_<point>`, which writes into `../AuAu-RHIC/results/`. Paths in the
  script are absolute, so generate it on the machine that runs it.
- **`collect`:** skips points without results, or with missing or non-finite bins, and says why.
  - `training_index.json` maps the pickle keys to point names.
  - `obs_index.json` labels every element of the observable vector.

Then in GPBayesTools-HIC:

```python
from src.emulator_BAND import EmulatorBAND
from src.mcmc import Chain
from pyjs_bayes import use_full_covariance

emu = EmulatorBAND("DESIGN/training_hadrons.pkl", "DESIGN/parameters.txt", method="PCSK",
                   max_rel_uncertainty_data=0.5)     # see the warning below
emu.trainEmulatorAutoMask()                           # one emulator per group, saved with dill
chain = Chain(expdata_path="DESIGN/expdata.pkl", model_parafile="DESIGN/parameters.txt")
chain.loadEmulator(["emu_hadrons.dill", "emu_jets.dill"])   # in the spec's group order
use_full_covariance(chain, "DESIGN")                  # Chain's own reader is diagonal only
chain.run_pocoMC()                                    # or emcee / PTLMC
```

## Before a campaign

- **Statistics per point:**
  - GPBayesTools-HIC drops a training point if any bin's relative statistical error exceeds
    `max_rel_uncertainty_data`, which defaults to 0.1.
  - At run 1's size (78k events) the fine PHENIX bins reach 0.3–0.7. `collect` prints the spread.
  - Use PCSK, which takes the per-point errors through `simsd`, and raise the cut. Alternatively,
    rebin `pion` to 1–2 GeV, or run more events per point.
- **Parameters at the edges of the prior:**
  - τ0 ≲ 0.06 fm/c falls before the stored medium.
  - Q0 > 4 GeV moves most of the shower into MATTER.
  - Test both corners with one small job (`--njobs 1`) first.
- **Path-length observables:** high-p<sub>T</sub> v2 (scalar product with the soft Q-vector) would
  constrain τ0. It needs `auau_raa.py`-style output and is not here yet.
- **Closure test:** pick a validation point, treat its output as data, and recover its parameters.
  Do this before using real data.
