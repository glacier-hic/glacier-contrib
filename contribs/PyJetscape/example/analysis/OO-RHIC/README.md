# OO-RHIC: the O+O physics run at √s<sub>NN</sub> = 200 GeV

**Not vetted, experimental.** This folder provides the way to run the O+O physics run of the RHIC tune
(selection bias against quenching in O+O, with the p+p reference) and its analysis. It contains no
results. The tunes it rests on, the tests and the studies (the p+p hard tune, the p+p / O+O bulk tune,
the closure and centrality-bias tests, the MPI gate G2, the reading of the O+O results, the Au+Au
calibration with this chain and the hadronization study) are on js-contrib branch **`oo_rhic_run`**,
`analysis/OO-RHIC/`, in the directories named below. The one-stage Au+Au validation of the released jet
chain is in [`../AuAu-RHIC/`](../AuAu-RHIC/README.md).

## Running it

The chain: `prod_OO_isr/run_prod_oo_isr.py` (3dMCGlauber with the RHIC bulk tune, PythiaIsrGun +
iMATTER, the strings from what the hard scattering left, MUSIC, the final-state shower, iColored
hadronization, iSS in the job) with the tune XMLs below. `oo_bias.py` defines the samples, one
sub-sample per p̂<sub>T</sub> window, and runs them:

| sample | | role |
|---|---|---|
| `phys_mb` | O+O minimum bias (bulk hadrons only) | class edges, ⟨N<sub>coll</sub>⟩ per class |
| `oo_vac_w*` | O+O, the jet in vacuum (`--vacuum-jet`; the medium is made) | selection only |
| `oo_med_w*` | O+O, the jet in the medium, the same seeds | selection × quenching |
| `pp_ref_w*` | p+p (`config/pp200_isr_rhictune.xml`), the jet in vacuum | the R<sub>AA</sub> reference |
| `pp_med_w*` | p+p, the jet in p+p's own medium | consistent reference |

```bash
cd contribs/PyJetscape/example/analysis/OO-RHIC
python oo_bias.py run phys3 --list --out /data/OO-RHIC_phys          # the jobs and their commands
python oo_bias.py run phys1 -j 8 --mps --out /data/OO-RHIC_phys       # phys_mb
python oo_bias.py run phys3 -j 8 --mps --out /data/OO-RHIC_phys       # oo_vac, oo_med, pp_ref
#   then optionally phys3_icp (STAR's I_CP trigger windows), phys3_hijet (narrow high windows),
#   phys3_ppmed (pp_med), phys3_ppref (more pp_ref); NAME:EVENTS runs the first jobs of NAME
./oo_bias_docker.sh --dev /data/OO-RHIC_phys phys3                     # the same on a multi-GPU Docker host
python oo_bias_jets.py --out /data/OO-RHIC_phys --sample oo_vac -j 16  # selection vs jet and hadron pT
python oo_analysis_rhic.py --out /data/OO-RHIC_phys -j 16              # -> results/oo_analysis_rhic.json
jupyter nbconvert --to notebook --execute oo_analysis_rhic.ipynb --output-dir results --output oo_analysis_rhic_executed.ipynb
```

Every physics run stores the final partons and iColored's Pythia input (`--store-partons
--store-hadronization-input`), so the medium's holes and their colour partners can be subtracted
(`prod_OO_isr/README.md`, "Holes and partners"). The same command resumes (finished jobs are skipped).

### The energy loss: Matter alone by default, Matter + LBT experimental

With iColored the driver runs **Matter alone** by default (since 2026-12-02: no LBT, Matter without
recoils; `prod_OO_isr/README.md`, "Energy loss and hadronization defaults"). **Matter + LBT** is an
**experimental** option: it needs LBT's colour tags and iColored's colour closure, an extension that is
not vetted:

```bash
python oo_bias.py run phys3 --eloss matter+lbt -j 8 --mps --out /data/OO-RHIC_phys_lbt
```

It acts on the samples with the jet in the medium (`oo_med`, `pp_med`). **The samples of 24–25 November
2026 were made with Matter + LBT** (the driver's default then): `--eloss matter+lbt` with the same seeds
(`oo_bias.py` defines them) reproduces them. Keep one setting per output root; every job's `.json`
records it (`eloss_mode`).

## The tune XMLs and where the tunes were made

| file | what | made on branch `oo_rhic_run`, `analysis/OO-RHIC/` |
|---|---|---|
| `config/OO_MCGlauber_MUSIC_isr_rhictune.xml` | O+O 200 GeV: the RHIC bulk tune (3dMCGlauber set and MUSIC), the p+p hard tune's Pythia settings, Pythia's soft MPI, Matter (Q0 2 GeV) + LBT, iColored | `hard_tune/` (α<sub>s</sub>, C<sub>v</sub>, Q<sub>0</sub> against PHENIX π⁰ and STAR jets), `bulk_tune/` and `oo_bias.py`'s screening samples (the 3dMCGlauber set), `g2_mpi_check/` (the MPI), `closure_bias/` and `oo_followup/` (the selection tests and the reading of the O+O results) |
| `config/pp200_isr_rhictune.xml` | p+p 200 GeV in the same chain (strings, MUSIC where a string exists, iSS): the physics run's p+p reference; the O+O file with only the nuclei changed (`rhictune_xml.py check`) | as above |
| `config/pp200_isr_vacuum.xml` | the p+p hard tune's chain in vacuum (no strings, no hydro; `run_prod_oo_isr.py --vacuum`) | `hard_tune/` |

**Matter's Q0 = 2 GeV in these files was chosen with Matter + LBT** (Matter above Q0, LBT below), the
energy loss of the tune and of the physics run of 24–25 November. With Matter alone (the default now)
there is no energy loss below that virtuality.

## Files

| file | |
|---|---|
| `oo_bias.py` | the samples of the physics run and their jobs (`run`, `--list`, `--shard`, `--eloss`); checks the tune XMLs (`rhictune_xml.py`) before launching; the estimator counts per event (`load`) for the analyses |
| `oo_bias_docker.sh` | `oo_bias.py` on a multi-GPU Docker host: one container per GPU, each its shard; `--dev` mounts this checkout's `example/` over the image's |
| `oo_analysis_rhic.py`, `oo_analysis_rhic.ipynb` | the analysis of the physics run: classes from `phys_mb` (STAR's EPD, sPHENIX's MBD, mid-rapidity, the impact parameter as truth), selection = R<sub>AA</sub> of `oo_vac` per class, quenching = `oo_med` / `oo_vac`, total R<sub>AA</sub> / R<sub>CP</sub>, STAR's I<sub>CP</sub>, against STAR and sPHENIX; p̂<sub>T</sub> windows stitched by cross section; holes and partners subtracted in jets at parton level |
| `oo_bias_jets.py` | the vacuum jets' selection bias against the jet and the charged-hadron p<sub>T</sub>, per class |
| `hstat.py` | statistical errors (hist `Weight` / `Mean` storages): per-class means, R<sub>AA</sub><sup>vac</sup>, R<sub>CP</sub>, plotting helpers |
| `rhictune_xml.py` | writes `config/pp200_isr_rhictune.xml` from the O+O tune XML and checks that the two differ only in the nuclei |
| `_paths.py` | puts this directory on `sys.path` |

Outputs go to `results/` (git-ignored); executed notebooks with `--output-dir results`.

## Reference data (`refs/`)

| file | |
|---|---|
| `refs/star_oo_icp/` | STAR O+O h–h and h+jet I<sub>CP</sub> (arXiv:2604.13935, HEPData ins3145466 v1: Figs. 3, 5, 6 as `figure*.yaml`; git-ignored). hepdata.net refuses scripted downloads from some hosts: download the record's submission zip in a browser (https://www.hepdata.net/record/ins3145466, "Download All", YAML) and unzip its `*.yaml` here; read by `oo_analysis_rhic.py` (`load_data`) |
| `refs/sphenix_oo_jet/` | sPHENIX's preliminary O+O jet R<sub>CP</sub> and R<sub>AA</sub> 0–100 % (sPH-CONF-JET-2026-02; R = 0.4, \|η\| < 0.7, MBD classes, 19–60 GeV) and the note's model curves, read from the note's vector figures: `extract_sphenix_oo_jet.py NOTE.pdf` → `sphenix_oo_jet_prelim.json`. Preliminary, for comparison only |

## Environment

The analyses need the analysis environment (`utils/analysis_env`, `pyjetscape[analysis]`: numpy, scipy,
h5py, hdf5plugin, awkward, fastjet, hist, pyyaml, matplotlib, jupyter); running events needs X-SCAPE (the
production container or a source build).

## Definitions and caveats

- **Holes and partners (the jet in the medium).** With Matter's recoils or LBT the medium's holes
  (pstat −1) are dropped by iColored, and for part of them it inserts colour partners with the hole's
  three-momentum; the physics runs store both. Full jets subtract holes + partners at parton level in
  the cone; leading hadrons above 3 GeV need nothing; charged jets, hadrons below 3 GeV, soft and recoil
  observables need the negative hadrons of `prod_OO_isr/negative_hadrons.py`. With Matter alone there are
  no holes.
- **Statistical errors**: every model point carries one (`hstat.py`). Each event has one sample (no hydro
  or iSS oversampling), so events are independent; particle distributions take the event-to-event
  spread, weighted quantities use Σw².
- **Model results, not vetted physics results.** State the samples, cuts and number of events with any
  number taken from here.
