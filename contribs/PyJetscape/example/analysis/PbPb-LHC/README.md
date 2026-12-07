# PbPb-LHC — Colorless's close-pair shift in central Pb+Pb 5.02 TeV

**Model results, not vetted.** Does X-SCAPE's Colorless close-pair shift (CPS) change the LHC R<sub>AA</sub>, as
it does at RHIC? arXiv:2204.01163 (App. C) says the shift leaves single hadrons unchanged; the Au+Au 200 GeV
study (branch `oo_rhic_run`, `analysis/OO-RHIC/hadronization/`) finds it lowers the hadron R<sub>AA</sub> 4–5× and
the charged-jet R<sub>AA</sub> 2.5–3.3×. This folder runs the same comparison on the paper's 2+1D chain at the LHC,
for charged hadrons, charged jets and full jets, against CMS, ALICE and ATLAS. Its companion,
`pbpb_validation.ipynb`, shows only the default (Colorless with the shift) as a physics check of the 2+1D AA22
chain at RHIC and the LHC: the dN<sub>ch</sub>/dη normalisation, the p+p reference against the p+p data, and the
R<sub>AA</sub> against the data and JETSCAPE's own curves, next to Au+Au 200 GeV (`../AuAu-RHIC`). The numbers and
the reading are in the executed notebooks, not here: `pbpb_validation.ipynb` is tracked with its outputs, the shift notebook only as
source (its executed copy git-ignored in `results/`).

## The run (GB10, 2026-12-07)

| | Pb+Pb 5.02 TeV, 0–10 % | p+p (PP19 at 5.02 TeV) |
|---|---|---|
| medium | TRENTo (SIMS MAP for Pb, normalization 19.8) + free streaming (GPU) + 2+1D MUSIC; one hydro event for 28 jets | none |
| hard process | PythiaGun, p̂<sub>T</sub> windows 5–7, …, 280–400 GeV (14), hardest partons \|y\| < 1 ("any") | the same |
| energy loss | Type 3 (MATTER + LBT, from τ = 0.6 fm/c), `config/PbPb_SIMS_2d_AA22.xml` (from `config/AuAu_SIMS_2d_AA22_v2.xml`; TRENTo normalisation 19.8 for ALICE's 0–10 % dN<sub>ch</sub>/dη) | MATTER in vacuum, `config/pp19_5020.xml` |
| hadronization | Colorless, `../AuAu-RHIC/refs/hadronize_pp19_icdecays.xml`, `--decay-level legacy`; then every file re-hadronized from its partons with `prod_OO_isr/rehadronize_colorless.py --n-frag 10 --eta-max 1.5 --ecm-hadronization 2510` (2204.01163's value; the jobs and a first re-hadronization used the drivers' default, the collision energy 5020), `<close_pair_shift>` 1 and 0 | the same |
| events | 900 × 280 = 252,000 | 50 × 8,400 = 420,000 |

```bash
cd prod_AuAu_0_10_jet
PROD_SCRIPT=$PWD/run_prod_jet_single.py TAG_PREFIX=single_jet_seed ../prod_AuAu_0_10/run_jobs.sh -j 12 --mps \
  900 280 1100001 OUT/aa --reuse 28 --pthat-bins 5-7,7-10,...,280-400 --user-xml ../config/PbPb_SIMS_2d_AA22.xml --fs-gpu \
  --parton-ymax 1 --parton-y-mode any --hadronize-xml ../analysis/AuAu-RHIC/refs/hadronize_pp19_icdecays.xml \
  --eta-max 1.5 --seed-registry none --no-bulk-hadrons --decay-level legacy
python run_prod_vacuum.py --events 8400 --seed S --user-xml ../config/pp19_5020.xml --pthat-bins ... \
  --parton-ymax 1 --parton-y-mode any --hadronize-xml ... --eta-max 1.5 --decay-level legacy --outdir OUT/pp
python ../prod_OO_isr/rehadronize_colorless.py FILE --out OUT/rehad_ecm2510/aa/shift1/FILE --hadronize-xml hadronize_shift1.xml \
  --n-frag 10 --eta-max 1.5 --decay-level legacy --ecm-hadronization 2510   # and shift0, and the p+p files (~50 min, 18 at a time)
# without --ecm-hadronization (eCM 5020) into OUT/rehad/: the check of pbpb_shift_lhc.ipynb Section 7
```

## Running the analysis

```bash
python fetch_data.py                       # HEPData -> data/hepdata/ (raw) and refs/lhc_raa.json
python refs/jetscape_2204_fig6/extract_js_fig6.py PAPER.pdf   # 2204.01163 Fig. 6 -> refs/jetscape_2204_fig6/js_fig6.json
python pbpb_raa.py --aa-glob 'OUT/rehad_ecm2510/aa/shift1/*_hadrons_jet_frag.h5' \
                   --pp-glob 'OUT/rehad_ecm2510/pp/shift1/*_hadrons_jet_frag.h5' --tag shift1 -j 16   # ~2 min
python make_pbpb_shift_nb.py               # writes pbpb_shift_lhc.ipynb (no outputs)
python make_pbpb_validation_nb.py          # writes pbpb_validation.ipynb (no outputs)
export PBPB_SHIFT_ROOT=OUT PBPB_BULK_ROOT=BULK   # BULK/bulk_N17.2, BULK/bulk_N20: the normalisation scan
jupyter nbconvert --to notebook --execute pbpb_shift_lhc.ipynb --output-dir results --output pbpb_shift_lhc_executed.ipynb
jupyter nbconvert --to notebook --execute --inplace pbpb_validation.ipynb   # tracked with its outputs
```

The shift notebook runs `pbpb_raa.py` itself for the tags shift1, shift0 (eCM 2510), job, shift1_e5020 and
shift0_e5020 where `results/pbpb_raa_<tag>.json` is missing, and overlays Au+Au 200 GeV (the JS chain hadronized
both ways) when the shift study's results `../OO-RHIC/results/auau_raa_css_run1_cl_{shift,noshift}.json` are there.
The validation notebook takes shift1 and, for Au+Au, `../AuAu-RHIC/results/auau_raa_1m_2d_nf10.json` (the 1M 2+1D
campaign, `../AuAu-RHIC/README.md`).

The normalisation scan (bulk only, 6 jobs × 10 events per value, seeds 993001–993006):

```bash
cd prod_AuAu_0_10_jet
python run_prod_jet_single.py --bulk-only --events 10 --seed 993001 --user-xml PbPb_N20.xml --fs-gpu \
  --bulk-2d-ymax 1 --seed-registry none --outdir BULK/bulk_N20     # PbPb_N20.xml: normalization='20.0'; and 17.2
```

## Files

| file | |
|---|---|
| `pbpb_raa.py` | R<sub>AA</sub> of Pb+Pb 0–10 % against p+p: charged hadrons \|η\| < 1 (CMS bins), charged jets R = 0.2, 0.4 \|η\| < 0.9 − R (ALICE), full jets R = 0.4 \|η\| < 1.0 (ATLAS bins, extended down to 20 GeV); with ALICE's leading-track cut (5 GeV for R = 0.2, 7 GeV for R = 0.4, in both systems): full jets \|η\| < 0.7 − R (1909.09718, 2204.01163 Fig. 6) and charged jets (2303.00592's area-based results); holes subtracted at hadron level (2204.01163 eq. 28), each also unsubtracted (`_raw`); hadrons per fragmentation and their summed p<sub>T</sub> per p̂<sub>T</sub> window. Reuses `../AuAu-RHIC/auau_raa.py` (stitching, error groups, n<sub>eff</sub>) |
| `fetch_data.py`, `refs/lhc_raa.json` | the data: the p+p spectra of CMS h± (1611.01664), ATLAS jets R = 0.4 at \|y\| < 1.2 (1805.05635) and ALICE full jets with the leading-track cut (1909.09718); CMS h± 0–10 % (1611.01664), ALICE h± 0–5 %, 5–10 % (1802.09145), ALICE charged jets R = 0.2, 0.4, 0–10 % (2303.00592, ML and area-based with the leading-track cut), ATLAS jets R = 0.4, 0–10 %, \|y\| < 2.8 (1805.05635), ALICE full jets R = 0.2, 0.4 with the leading-track cut (1909.09718) |
| `refs/jetscape_2204_fig6/` | JETSCAPE's own Pb+Pb curves read from the vector Fig. 6 of 2204.01163, Types 1, 2, 3 (`extract_js_fig6.py`; the data points read the same way fall on HEPData's to 0.001) |
| `make_pbpb_shift_nb.py`, `pbpb_shift_lhc.ipynb` | the shift notebook: the shift's added hadrons per window, the spectra hadronized each way, R<sub>AA</sub> against the data, R<sub>AA</sub>(CL+CPS)/R<sub>AA</sub>(CL) against p<sub>T</sub> next to Au+Au 200 GeV, the holes' subtraction, eCMforHadronization 2510 against 5020, integrated R<sub>AA</sub> |
| `make_pbpb_validation_nb.py`, `pbpb_validation.ipynb` | the physics companion, default hadronization only: dN<sub>ch</sub>/dη against the TRENTo normalisation, PP19 at 5.02 TeV against the p+p data (CMS, ATLAS, ALICE), hadron and jet R<sub>AA</sub> against the data and 2204.01163's Type 3, RHIC and LHC side by side, model/data, integrated R<sub>AA</sub> (data and curves weighted by the model's p+p yield, as the model's bins) |
| `_pbpb_paths.py` | puts `../AuAu-RHIC` and `../OO-RHIC` on `sys.path` |
| `pair_cut_window.py` | the shift at one p̂<sub>T</sub> window, energy-loss arm against arm (MATTER + LBT, MATTER only, vacuum), paired on the same partons: hadron and jet yields with and without it, matched hadron / parton jets, close pairs |
| `string_topology.py` | the strings Colorless builds from an event's partons and where the leading parton's string runs, per arm; one event per arm for a figure |
| `results/` | tracked: `pbpb_raa_shift1.json`, the default chain's R<sub>AA</sub> (Colorless with the shift, as released) that `pbpb_validation.ipynb` reads; git-ignored: the shift study's results and the executed shift notebook |
