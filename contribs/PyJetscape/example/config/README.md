# config — the productions' inputs

One user XML per setup, the hadronization settings they share, and the output-grid YAMLs. The
drivers in `../prod_*` take their defaults from here (`run_prod.CONFIG`); pass another file with
`--user-xml`, `--hadronize-xml` or `--grid`. In the image this folder is
`/opt/X-SCAPE/external_packages/js-contrib/contribs/PyJetscape/example/config/`.

| file | setup | driver |
|---|---|---|
| `AuAu_MCGlauber_MUSIC_0_10_fast.xml` | Au+Au 200 GeV 0–10 %, hydro only; the RHIC bulk tune's string parameters since 2026-12-02, as the other Au+Au files (hydro evolutions made before and after are not the same medium: do not mix them in one training set) | `../prod_AuAu_0_10/run_prod.py` |
| `AuAu_MCGlauber_MUSIC_0_10_jet.xml` | Au+Au 200 GeV 0–10 % with a jet (PythiaGun, Matter + LBT, liquefier, two MUSIC legs) | `../prod_AuAu_0_10_jet/run_prod_jet.py`, `run_prod_vacuum.py` (its pp reference) |
| `AuAu_JS_tune_AA22_3d.xml` | Au+Au 200 GeV 0–10 % (b < 4.7 fm) with a jet: JETSCAPE's Type 3 MATTER + LBT settings (arXiv:2204.01163) on 3dMCGlauber with the RHIC bulk tune and 3D MUSIC, PythiaGun, for Colorless; the user XML of the Au+Au validation's run 1 ([`../analysis/AuAu-RHIC/`](https://github.com/jhputschke/js-analysis/blob/main/analysis/AuAu-RHIC/README.md)), its p+p reference `pp19_200.xml` | `../prod_AuAu_0_10_jet/run_prod_jet_single.py` (one hydro leg) |
| `PbPb_0_10_jet.xml` | Pb+Pb 5.02 TeV 0–10 % with a jet: the Au+Au jet XML through [README_2stage §9](../../../../docs/README_2stage.md)'s recipe | `run_prod_jet.py` |
| `PbPb_0_30_ZJet.xml` | Pb+Pb 5.02 TeV 0–30 % Z+jet (the CMS class): `PbPb_0_10_jet.xml` with `b_max` 8.57 fm and a Z+jet `<PythiaGun>` (`<trigger>Z`; [PLAN_ZJET_CMS10x.md](../../../../docs/Plans/PLAN_ZJET_CMS10x.md)) | `run_prod_jet.py`, `run_prod_vacuum.py`, `utils/zjet/` |
| `OO_MCGlauber_MUSIC_isr.xml` | O+O with ISR (PythiaIsrGun + iMATTER), Matter + LBT, iColored with the colour closure | `../prod_OO_isr/run_prod_oo_isr.py` |
| `hadronize.xml` | iSS and Colorless settings of every system; `eCMforHadronization` is set to the job's collision energy (`<PythiaGun><eCM>`) by every driver | `hadronize.py`, `run_prod_jet.py --hadrons-only / --validate-inline`, `run_prod_vacuum.py`; O+O: its iSS block |
| `grid_fno.yaml` | output grid, Au+Au (default of `run_prod.py`, `run_prod_jet.py`) | |
| `grid_x10_eta2p5.yaml` | `grid_fno.yaml` cut to \|η_s\| ≤ 2.5 | |
| `grid_PbPb.yaml` | output grid, Pb+Pb (pass it with `--grid`) | |
| `OO_5360_jet.xml`, `NeNe_5360_jet.xml` | O+O and Ne+Ne 5.36 TeV 0–10 % with a jet (b < 2.09 / 2.41 fm, the 0–10 % of minimum-bias 3dMCGlauber; ¹⁶O / PGCM ²⁰Ne tables): `PbPb_0_10_jet.xml`'s set, untuned for small systems, `<extraHard><pTHatMin>` 10 GeV ([PLAN_multi_hard.md](../../../../docs/Plans/PLAN_multi_hard.md) §3.9). `b_max` 20: minimum bias. Name the files with `TAG_PREFIX=OO_5360_seed` / `NeNe_5360_seed` (or `--out`) | `run_prod_jet.py` with `grid_oo.yaml` |
| `grid_oo.yaml` | output grid, O+O and Ne+Ne (default of `run_prod_oo_isr.py`) | |

**Energy loss in the two-stage XMLs** (`AuAu_MCGlauber_MUSIC_0_10_jet.xml`, `PbPb_0_10_jet.xml`,
`PbPb_0_30_ZJet.xml`, `OO_5360_jet.xml`, `NeNe_5360_jet.xml`): JETSCAPE's AA22 Type 3 setting since
2026-12-02 (arXiv:2204.01163, Table II: Matter `QhatParametrizationType` 5, α_s 0.3, `qhatA` 10,
`qhatB` 100, `vir_factor` 0.25, Q0 2 GeV; LBT α_s 0.3; `hydro_Tc` 0.16), as in
`AuAu_JS_tune_AA22_3d.xml`; before, q̂ type 1 with α_s 0.25: samples from before and after are not
combinable. The Au+Au file also has the RHIC bulk tune's 3dMCGlauber parameters since then. Not
validated in the two-stage chain (AA22 was tuned without a liquefier, on a 2+1D medium); the
energy loss starts at MUSIC's τ0 (0.424 fm/c), not AA22's 0.6 fm/c. Their p+p reference is PP19, tracked
per energy (below): run `run_prod_vacuum.py` with the PP19 file, not with the A+A file (which would run Matter
in vacuum with Q0 2 GeV, not PP19's 1 GeV).

**PP19, the p+p reference** (arXiv:1910.05481, Table I: Pythia's ISR and MPI on, FSR off, partons above 2 GeV
to Matter, Matter in vacuum with Q_ini = 0.5 p_T and Q0 = 1 GeV, Colorless; the same settings at every energy),
for `../prod_AuAu_0_10_jet/run_prod_vacuum.py`:

| file | for |
|---|---|
| `pp19_200.xml` | 200 GeV: `AuAu_JS_tune_AA22_3d.xml`, `AuAu_MCGlauber_MUSIC_0_10_jet.xml` (the Au+Au validation's p+p reference) |
| `pp19_5020.xml` | 5.02 TeV: `PbPb_0_10_jet.xml` |
| `pp19_5020_ZJet.xml` | 5.02 TeV Z+jet: `PbPb_0_30_ZJet.xml`'s hard process (Z + parton, the same `<PythiaGun>` block) with PP19's Matter |
| `pp19_5360.xml` | 5.36 TeV: `OO_5360_jet.xml`, `NeNe_5360_jet.xml` |

X-SCAPE's PythiaGun switches prompt-photon processes on (`PromptPhoton:all`), which PP19's Table I has off; the
A+A XMLs and these files have the same hard process, so A+A and p+p match (the Z+jet file switches them off,
as its A+A file does).

Each job writes the XML it ran next to its output (`<stem>.xml`) and stores it in its files
(`prod_user_xml`), so a file always records what it was made with.
