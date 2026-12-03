# bayes: PyJetscape design points for GPBayesTools-HIC

`pyjs_bayes.py` connects the Au+Au validation chain (`../AuAu-RHIC`) to
[GPBayesTools-HIC](https://github.com/Hendrik1704/GPBayesTools-HIC) (PCGP/PCSK emulators of BAND's
[surmise](https://github.com/bandframework/surmise), emcee, PTLMC, pocoMC). It writes one user XML and
the run commands per design point, collects each point's R<sub>AA</sub> from `auau_raa.py`, and writes the
data with its full covariance, all in GPBayesTools-HIC's formats. It does not import GPBayesTools-HIC.

**Model results, not vetted.** Sketch: the observable set, the error model and the run size per point
are first choices, to be revisited before a campaign.

## Install

Three stages, and each can run in its own environment:

| stage | what runs | needs |
|---|---|---|
| design, collect, expdata | `pyjs_bayes.py` | `numpy`, `PyYAML`; `scipy` (≥ 1.7, `scipy.stats.qmc`) for `design` only |
| the design points | `commands_<set>.sh`: `run_validation.sh`, `auau_raa.py` | the X-SCAPE / PyJetscape environment of `../AuAu-RHIC` (GPU build, `hdf5plugin`, `h5py`) |
| emulators and sampling | GPBayesTools-HIC | see below |

`pyjs_bayes.py` alone:

```bash
pip install numpy pyyaml scipy
```

### GPBayesTools-HIC

GPBayesTools-HIC is not a pip package. Clone it, and put the clone on the Python path:

```bash
export GPBT=$HOME/Jetscape/GPBayesTools-HIC                # anywhere; the commands below use $GPBT
git clone https://github.com/Hendrik1704/GPBayesTools-HIC.git "$GPBT"
git -C "$GPBT" checkout dc26ec0                            # optional: the version checked here (13 July 2026)

pip install "surmise==0.4.0" "emcee>=3.1.4" "dill>=0.3.8" "scikit-learn>=1.4.0" \
            "scipy>=1.10.1" "numpy>=1.26.0" "multiprocess>=0.70.16" pyyaml
pip install "pocomc==1.2.6"                                # pulls in torch, see below
```

In every shell that runs the analysis, from this folder (`analysis/bayes`):

```bash
export GPBT=$HOME/Jetscape/GPBayesTools-HIC
export PYTHONPATH="$GPBT:$PWD${PYTHONPATH:+:$PYTHONPATH}"   # GPBayesTools-HIC's src package and pyjs_bayes
export WORKDIR=$PWD/DESIGN                                 # GPBayesTools-HIC makes $WORKDIR/cache at import
```

```python
from src.emulator_BAND import EmulatorBAND    # surmise, scikit-learn
from src.mcmc import Chain                    # emcee, dill, scipy; pocomc (see below)
from pyjs_bayes import use_full_covariance
```

- **Notes on the path:**
  - GPBayesTools-HIC's package is called `src`. Another `src` package earlier on the path would shadow
    it, so keep `$GPBT` first.
  - Without `WORKDIR`, the `cache/` folder lands in the current directory.

### Why torch is installed, and how to leave it out

`torch` comes from `pocomc`. pocoMC preconditions its sampler with normalizing flows built on PyTorch:
it requires `torch >= 1.12` and `zuko`, a flow library that also needs torch. Nothing else here needs
torch.

GPBayesTools-HIC's `src/mcmc.py` imports `pocomc` at the top. So as cloned, `from src.mcmc import Chain`
fails without pocomc, and therefore without torch, even if you only use emcee or PTLMC.

- **With torch:**
  - pocoMC is the sampler GPBayesTools-HIC recommends, and it gives the Bayes evidence directly. You
    want that for comparing discrete model choices, such as the 2+1D against the 3D medium.
  - A CPU-only torch is enough.
  - If the environment already has a torch (for example for the FNO hydro), pip keeps it, since any
    torch ≥ 1.12 satisfies pocomc. Check with `pip show torch` before and after.
- **Without torch:** skip `pip install pocomc` and apply `gpbt_no_torch.patch` (in this folder) to the
  clone:

  ```bash
  git -C "$GPBT" apply "$PWD/gpbt_no_torch.patch"     # made against dc26ec0
  ```

  The patch makes `import pocomc` optional. Chain, emcee (`Chain.run_mcmc`) and surmise's PTLMC
  (`Chain.run_MCMC_PTLMC`) then work, and `Chain.run_pocoMC` stops with a clear message.
  `git -C "$GPBT" checkout src/mcmc.py` undoes it.

### What needs which package

- `EmulatorBAND` (PCGP, PCSK) needs `surmise` and `scikit-learn`.
- The plain scikit-learn emulator (`src/emulator.py`) needs only `scikit-learn`.
- `Chain` needs `emcee`, `dill` and `scipy`, plus `pocomc` (and so `torch`) unless patched as above.
- **Optional:**
  - `hetgpy==1.0.4`, only for `src/emulator_hetGPy.py`.
  - R with the `MaxPro` package, only for GPBayesTools-HIC's own `src/design.py`. `pyjs_bayes.py design`
    does not need it.
- **Checked with:** Python 3.13, numpy 2.1.3, scipy 1.14.1, PyYAML 6.0.3, surmise 0.4.0, pocomc 1.2.6,
  emcee 3.1.6, dill 0.4.1, scikit-learn 1.9.1, multiprocess 0.70.19, and GPBayesTools-HIC at
  `dc26ec0` (13 July 2026). That covers the end-to-end test: collect → EmulatorBAND (PCSK) → Chain with
  the full covariance → emcee. The same test passed in a fresh venv without torch or pocomc, with the
  patch applied and the paths set exactly as above.
- **One environment for everything:** install the packages above into the X-SCAPE / PyJetscape
  environment. They have no conflicts with it that we know of, but this has not been tested.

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

Then in GPBayesTools-HIC, with the paths of [Install](#install) set:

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
chain.run_pocoMC()                                    # needs torch; without: chain.run_mcmc() (emcee)
                                                      # or chain.run_MCMC_PTLMC()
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
