# js-contrib v1.9 (draft release notes)

> **Draft.** The body of the GitHub release of v1.9, written along GLACIER step 4. The items
> marked *pending* are not merged yet; this file is updated as they are. The changes page of
> the website mirrors X-SCAPE's `RELEASE_NOTES.md` and is not this file.

v1.9 is the last feature release of js-contrib and the content of GLACIER's first release.
After it, js-contrib takes bug fixes only; the analyses keep changing in
[js-analysis](https://github.com/jhputschke/js-analysis).

**Validation.** Every part was merged only when GLACIER's gate gave results identical to
the tag `glacier-transition` (js-contrib 1d59d50) on the GB10 (CUDA) and the M3 (Metal):
level 0 (inputs), level 1 (all tests), level 2 (short productions of every driver,
bit-identical files) and level A (every analysis of js-analysis on fixed inputs). The one
intended output change is listed under *Changed results*.

## The analyses in their own repository

- `example/analysis/`, `example/analysis_root/`, `example/rivet_ana/` and `utils/analysis_env/`
  (as `env/`) moved to [js-analysis](https://github.com/jhputschke/js-analysis) with their
  history (#100). The old places hold a pointer README. `analysis_root/` keeps frozen copies
  of `HadronFileReader.h`, `read_hadrons.C` and `hadron_distributions.C` (as of 1.8) for the
  published tutorials; the current versions are in js-analysis.
- The analysis venv is made by js-analysis's `env/setup_analysis_env.sh`; it clones js-contrib
  into the venv (`JS_CONTRIB_REF`, default `main`) or takes yours (`--js-contrib DIR`).
- One package list (#101): PyJetscape's extras (`analysis`, `pelican`, `viz`, `gcs`, `pythia`,
  `root`, `hepmc3`) are what the analysis venv, the production image and the Mac wheel install.
  The image no longer contains the analyses: clone js-analysis and mount it.

## The analyses' building blocks in the `jetscape` package (#103)

What the analyses of js-analysis did in their own copies is now in the package, tested against
the old code:

| module | for |
|---|---|
| `jetscape.hadrons_h5`: `read_units`, `unit_momenta`, `decay_level_for`, `CHARGED_ABS`, `samples_of`, `rows_to_samples`, `mean_over_samples` | a file's hadrons at a decay level, as arrays; the fragmentations (`--n-frag`) as samples |
| `jetscape.kinematics` | pT, η, φ, Δφ, per-event histograms |
| `jetscape.jets` | anti-kT per event (FastJet), the holes subtracted in the cone, the leading-track cut, quark and gluon jets |
| `jetscape.stitching` | pT̂ windows over many files, event weights σ<sub>k</sub>/N<sub>k</sub> (also overlapping windows), sums with errors per event and per reused medium |

The website's new page *Writing an analysis* shows a charged-hadron R<sub>AA</sub> in about 60
lines with them (it reproduces `auau_raa.py`'s values).

## The converters and the drivers' shared code in the package

- **Converters (#104):** `hadronize.py`, `run_h5toROOT.py` and `root_export/hadrons_to_root.py`
  stay at their paths as thin wrappers over `jetscape.hadronize`, `jetscape.h5_to_root` and
  `jetscape.root_out` (with its C++ writers). Same options, same outputs.
- **Drivers (#105):** what the production drivers shared by loading each other's files is the
  package `jetscape.prod` (`options`, `bulk`, `hard`, `xmledit`, `hadronization`); the smooth
  Cooper–Frye integral is `jetscape.cooper_frye`. No script loads another by its path any more.
  The drivers' names, options and job XMLs are unchanged.
- **`--xml-set` (#106):** one checked implementation for every driver. A setting must name one
  element without children; a value the driver later overwrites, or one in a block the driver
  removes, now stops the job at start with a message instead of being lost without a word.
  Valid settings give the same job XML as before.
- **The campaign runner (#108):** what `run_jobs.sh` did in bash is `jetscape.jobs` (also the
  command `xscape-run-jobs`), with the same options, messages, files and exit codes; the three
  `run_jobs.sh` are thin wrappers, `--dry-run` prints every job's command. `run_commands()`
  runs any list of commands the same way (P at a time, CUDA MPS, stagger, Ctrl-C);
  js-analysis's `oo_bias.py` launches through it. The launchers (`launch_2gpu.sh`,
  `launch_2gpu_oo.sh`, `slurm_prod_array.sh`, the Z+jet campaign scripts) keep their command
  lines and get a dry run (`--dry-run`, `DRY_RUN=1`).

## Tutorials

The PyJetscape tutorials are still the ones written for js-contrib 1.5; updated tutorials are
in preparation (see the note on the [Tutorials](https://jhputschke.github.io/js-contrib/tutorials/)
page). Tutorials 05–07 now point to the analyses in js-analysis and to *Writing an analysis*.
Two notebooks give other numbers with v1.9 than the ones shown, and say so at their top: 03
(the production job's droplets, their energy and the hadrons per sample; its job no longer
matches the first events of `auau_pair_mini`) and 12 (on Linux ARM some events get another
N<sub>part</sub>). Their final checks fail there.

## Validation studies

*Pending:* `liquefier_frame_test`, `liquefier_in_2d` and `hydro_hist_vs_surface` with their tests
move to js-analysis `validation/`.

## Other changes since v1.8

- Pb+Pb 5.02 TeV on the 2+1D AA22 chain: `analysis/PbPb-LHC/` (now in js-analysis),
  `config/PbPb_SIMS_2d_AA22.xml`, `rehadronize_colorless.py --ecm-hadronization`, the hole
  subtraction vectorised (150–320× faster, identical results) (#99).

## Known issues

- **HepMC3 of hadrons made by `hadronize.py` / `run_hadronize.py` has no beams** (stage 2 of
  the two-stage production, from the stored particlize files). `hadrons_to_hepmc3.py` takes the
  collision system from the hadron files only, and `hadronize.py`'s do not carry it, so the converter writes no beam particles and Rivet stops (`Could not identify beam
  particles`). Workaround, documented on the site: `--beams Au,Au,200` (the campaign's
  collision). The fix, reading the system from the particlize file, changes the converter's
  output and follows separately. Hadrons made in the job (one-stage, `--hadrons-only`, O+O,
  Z+jet, 2+1D, p+p) and the jet re-hadronizations (`rehadronize_*.py`) are not affected.
- `analysis/tutorials/jet_fastjet_awkward.ipynb` (js-analysis) stops on a campaign with an event
  without jets (`auau_stats` of the tutorial data); it runs on `auau_pair_mini`. Older than the split.

## Changed results

- `config/pp200_isr_rhictune.xml`, the p+p twin of the O+O RHIC-tune XML, regenerated: energy
  loss starts at `<Eloss><tStart>` 0.6 fm/c, as in the O+O XML (was 0.5) (#102). This matters
  for p+p with the jet in p+p's own medium (`pp_med`); the jet in vacuum (`pp_ref`) has no medium
  interaction to start. With 0.5, `oo_bias.py`'s XML check refused every group with p+p samples,
  so no samples were made with the mismatch.

## Moving from v1.8

| you used | now |
|---|---|
| `contribs/PyJetscape/example/analysis/...`, `analysis_root/`, `rivet_ana/` | the same paths in a clone of js-analysis (`analysis/`, `analysis_root/`, `rivet_ana/`) |
| js-contrib's `utils/analysis_env` (its setup and check scripts) | js-analysis `env/setup_analysis_env.sh`, `env/check_env.py` |
| your own copies of the analyses' reading, jet or window code | `jetscape.hadrons_h5`, `kinematics`, `jets`, `stitching` |
| `importlib` / `spec_from_file_location` of a driver or `hadronize.py` | `jetscape.prod`, `jetscape.hadronize` |
| your own job loop around the drivers | `jetscape.jobs.run_commands` (P at a time, MPS, stagger, Ctrl-C), or `run_jobs.sh --dry-run` to see the commands |
| `--xml-set` values that were silently dropped | a message at the job's start: name the element (with `[i]` where a tag repeats) or leave the setting out |
| the analyses inside the production image | mount your js-analysis clone (`-v ~/js-analysis:/js-analysis`) |

**Full Changelog**: https://github.com/jhputschke/js-contrib/compare/v1.8...v1.9
