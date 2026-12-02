# AuAu-RHIC — the one-stage Au+Au 200 GeV validation of the released jet chain

**Model results, not vetted.** This folder makes and compares the samples of one check: does X-SCAPE's
jet chain as released, on the RHIC bulk medium, give the published Au+Au 0–10 % R<sub>AA</sub>? No
hadronization variants: those studies are on branch `oo_rhic_run` (`analysis/OO-RHIC/hadronization/`,
`auau_calibration/`).

**The plain-Glauber chain only**: 3dMCGlauber strings from all collisions, PythiaGun for the hard process
(no PythiaIsrGun or iMATTER, no `prod_OO_isr/run_prod_oo_isr.py`, `Subtract_hard_momentum` 0), as
`prod_AuAu_0_10_jet` runs it; the chain with initial-state radiation and its Au+Au samples are on branch
`oo_rhic_run`.

## The chain

| | Au+Au (run 1) | p+p reference (PP19) |
|---|---|---|
| medium | 3dMCGlauber (RHIC bulk tune) + 3D MUSIC, b < 4.7 fm (0–10 % geometric), one MUSIC event reused for 20 (part b: 21) jets | none |
| hard process | PythiaGun, 200 GeV, `HardQCD:all`, Pythia's ISR and MPI on, FSR off, p̂<sub>T</sub> windows from 5 GeV | the same |
| energy loss | MATTER (Q0 2 GeV, recoils) + LBT with JETSCAPE's Type 3 settings (arXiv:2204.01163: QhatParametrizationType 5, α<sub>s</sub> 0.3, q̂A 10, q̂B 100, LBT α<sub>s</sub> 0.3) | MATTER in vacuum to Q0 1 GeV (`refs/pp19_200.xml`) |
| hadronization | Colorless (close-pair shift at its default 1), π⁰, η and resonances decayed, weakly decaying strange hadrons not (`refs/hadronize_pp19_icdecays.xml`); the medium's holes in Colorless's negative pass | the same |
| driver | `prod_AuAu_0_10_jet/run_prod_jet_single.py` with `auau_run1_args.txt` (user XML `auau_run1.xml`) | `prod_AuAu_0_10_jet/run_prod_vacuum.py` |

The two hard processes are the same by construction: PythiaGun itself sets `PartonLevel:ISR = on`,
`PartonLevel:MPI = on`, `PromptPhoton:all = on` and the FSR from `<FSR_on>` (0 in both) before the XML's
lines, and neither job changes the PDF or the tune, so the explicit ISR and MPI lines of `pp19_200.xml`
repeat the defaults; `auau_run1.xml` writes the same two lines for Au+Au (run 1's job XMLs had only
`HardQCD:all = on`; the job XML is otherwise unchanged, and the partons of a remade run-1 job are bit
identical to the stored ones, see below). Pythia's ISR here is the initial-state shower inside Pythia's hard
event, with no momentum taken from the medium's strings; its MPI add soft partons to the hard event, which
Matter and Colorless treat like the others. What differs is the design: MATTER's Q0 (1 GeV in vacuum, 2 GeV with LBT below it), the
medium, and the |y| < 1 cut on the hardest partons, applied in the Au+Au jobs and to the p+p events offline.

## Running

```bash
./run_validation.sh --out /data/AuAu-RHIC_val --build ~/JetScape/X-SCAPE/build_gpu quick   # one small job each
./run_validation.sh --out /data/AuAu-RHIC_val all          # run 1 (a, b, c), PP19 (pp19, pp19ext)
./run_validation.sh --out /data/AuAu-RHIC_val pythia       # the Pythia 8 references (CPU)
./run_validation.sh --out /data/AuAu-RHIC_val --njobs 1 a  # only the first job of a part (seed 942001)
python fetch_data.py                                       # data/data.json: PHENIX pi0 and STAR jets in p+p (HEPData)
export AUAU_RUN1=/data/AuAu-RHIC_val/run1 PP19_ROOT=/data/AuAu-RHIC_val/pp19 PYTHIA_REFS=/data/AuAu-RHIC_val/pythia
python auau_raa.py -j 12                                   # -> results/auau_raa_run1.json
python pp_ref_check.py -j 6                                # -> results/pp_ref_check.json
python make_auau_validation_nb.py                          # auau_validation.ipynb (source)
jupyter nbconvert --to notebook --execute auau_validation.ipynb --output-dir results --output auau_validation_executed.ipynb
```

`run_validation.sh --help` lists the parts with their seeds, jobs, events and p̂<sub>T</sub> windows (as the
stored samples were made: run 1 a 100 × 200 events, b 143 × 294, c 80 × 200, 78k events; PP19 8 × 20k plus
16 × 8k at 5–9 GeV; Pythia 2 × 8 × 20k). Paths come from options or the environment (`--out` / `OUT`,
`--build` / `XSCAPE_BUILD`); finished jobs are skipped, so the same command resumes. Au+Au runs on one GPU
through `prod_AuAu_0_10/run_jobs.sh` with CUDA MPS (6 jobs at a time), p+p and Pythia on the CPU.
Arguments after `--` go to the drivers (e.g. `-- --xml-set Eloss/Lbt/colour_tags=1`).

**Time on the GB10** (one GPU, 20 cores): run 1 about 3.2 h (a 53 min, b 99 min, c 40 min with 6 jobs at a
time), PP19 and its extension well under an hour on the CPU, Pythia a few minutes; the quick test half a
minute. **The stored samples** (GB10): run 1 in `~/prod/AuAu-RHIC_runs/run1/{a,b,c}` (made with
`X-SCAPE/build_gpu`, branch `oo_rhic_run`), PP19 in `~/prod/AuAu-RHIC_hadtests/from3090/pp19_icdecays` (made in
the production container on the 2 × RTX 3090 box) and its extension in
`~/prod/AuAu-RHIC_hadtests/pp19_icdecays_ext` (GB10), Pythia in `~/prod/OO-RHIC_pp_refs`.

## What is compared

`auau_raa.py`: R<sub>AA</sub> = Σ<sub>AA</sub> w dN/dp<sub>T</sub> / Σ<sub>pp</sub> w dN/dp<sub>T</sub> over the hard
event's hadrons (one hard scattering per Au+Au event, w = σ<sub>window</sub>/N<sub>window</sub>), the medium's holes
subtracted at hadron level (Colorless's negative hadrons): pions (PHENIX's |η| < 0.35 and STAR's |y| < 0.5),
(h⁺+h⁻)/2 at |η| < 0.5, charged jets R = 0.2, 0.3, 0.4 in STAR's definition (the 5 GeV leading track on the
Au+Au jets only) and full jets R = 0.4; errors with the events of one reused MUSIC event as one group.
`pp_ref_check.py`: PP19 and Pythia 8 (Monash, STAR's Detroit tune) against the measured p+p spectra.
`auau_validation.ipynb` (built by `make_auau_validation_nb.py`): Figure 1 hadrons against PHENIX π⁰, STAR π±
and STAR h±; Figure 2 charged jets against STAR; both with JETSCAPE's published Type 3 curve (2204.01163
Fig. 14); Figure 3 the p+p reference against the p+p data and Pythia 8.

## Checking a remade job against the stored one

```bash
python check_stored.py NEW_hadrons_jet_frag.h5 STORED_hadrons_jet_frag.h5 --build BUILD
```

compares the dataset groups and replays the stored hadronization. "Identical" means: everything before the
hadronization (partons, initiators, the per-event records) repeats bit for bit for the same seed and settings,
and the stored hadrons are reproduced exactly when the new partons are hadronized with the stored file's
seeds. A plain rerun does not repeat its hadrons: the drivers seed Colorless per event from the job's file
identifier, a new random UUID per run. Since X-SCAPE `hadronization_fixes` (LBT's colour tags off by default)
the Au+Au partons also differ in their colour tags, which Colorless does not read; with
`-- --xml-set Eloss/Lbt/colour_tags=1` they repeat in every column.

## Files

| file | |
|---|---|
| `run_validation.sh` | the launcher: run 1 (a, b, c), PP19 (pp19, pp19ext), Pythia 8, quick test |
| `auau_run1.xml` | run 1's user XML: `config/AuAu_MCGlauber_MUSIC_0_10_jet.xml` with run 1's settings in place (the RHIC bulk tune's 3dMCGlauber parameters, b < 4.7 fm, the MUSIC grid, Type 3, Pythia's ISR and MPI lines explicit) |
| `auau_run1_args.txt` | the remaining arguments of `run_prod_jet_single.py` (the user XML, the parton rapidity cut, the hadronization XML, the acceptance) |
| `auau_raa.py`, `pp_ref_check.py` | the Au+Au R<sub>AA</sub> and the p+p comparison → `results/` |
| `make_auau_validation_nb.py`, `auau_validation.ipynb` | the notebook (source without outputs; executed copies in `results/`, git-ignored) |
| `check_stored.py` | a remade job against the stored one: dataset groups and the replay |
| `fetch_data.py` | HEPData tables of the p+p spectra → `data/` (git-ignored) |
| `_auau_paths.py` | this folder and `../OO-RHIC` on `sys.path`: the jet, stitching and histogram code of `oo_analysis_rhic.py`, `oo_bias.py` and `hstat.py` is reused |
| `refs/` | `star_auau200_chjet/`, `phenix_auau200_pi0/`, `star_auau200_hadrons/` (with STAR's p+p spectra), `jetscape_2204_fig14/`: the data and JETSCAPE's curves with their extraction scripts; `pp19_200.xml`, `hadronize_pp19.xml` (π⁰, η undecayed), `hadronize_pp19_icdecays.xml`; `pythia_ref.py` (standalone Pythia 8) |

Numbers and conclusions are kept in a local, git-ignored `phys_readme.md` next to this file.
