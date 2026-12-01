#!/usr/bin/env python3
"""Write stageB.ipynb (stage B of hybrid_thermal_return: the high-statistics set against STAR) next to this file.

    python build_stageB_notebook.py
    jupyter nbconvert --to notebook --execute --inplace stageB.ipynb
    jupyter nbconvert --to html stageB.ipynb
The notebook reads results/{pp_vs_data,star_ppi,raa,jet,check200R}/*.json, results/reco_share_vs_pthat.json and
results/failed_events_common199.txt below BASE (pp_vs_data.py, star_ppi.py, stageB_raa.py, stageB_jet.py,
failed_events.py). Execute with: python -m jupyter nbconvert --Exporter.preprocessors=[] --to notebook --execute
--inplace stageB.ipynb (a machine-wide nbconvert config may list missing preprocessors).
"""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s))  # noqa: E731

md("""# Stage B: the high-statistics set against STAR (in-jet p/pi, hadron and jet R_AA)

Au+Au 200 GeV, b 0-4.7 fm (0-10 %), PythiaIsrGun in seven pTHat windows (7-9, 9-11, 11-14, 14-18, 18-23, 23-30,
30-40 GeV; equal events per window, weighted by sigma_window / N_window), Matter + LBT in MUSIC, deposition of the
in-fluid partons below E* = 2 GeV and their thermal return (holes -842, partners -841, deposited +843).
RTX campaign `/data/AuAu-RHIC_phys/hybrid_thermal_return`. **Model results, not vetted.**

| module | Au+Au files | medium part | p+p reference |
|---|---|---|---|
| Hybrid | T3F_hs_e2 (eCM 0, junction fix on) | own returns | Hybrid 200 GeV + remnants (PPHS200R, the reference), eCM 0 (PPHS, variant) |
| HR: Hybrid without recombination | T3F_hs_e2_HR (merged build 8da5937c) | own returns | Hybrid without recombination, 200 GeV + remnants (PPHS200RNR), eCM 0 (PPHSNR, variant) |
| Colorless 200 / 0 | MOD_HS/HD200, HD (offline, cps0) | Hybrid's holes + deposited | Colorless 200 (PPHSC200) / 0 (PPHSC) |
| iColored as is | MOD_HS/HF (reconnect) | Hybrid's holes + deposited | iColored (PPHSE) |
| IB / IC: iColored surface closure B (main) / C | MOD_E2 | own partners + Hybrid's holes + deposited (shared) | iColored (PPHSE) |

- **Seeds**: the 199 common seeds (207 minus the 4 that crashed in Hybrid step 1 and the 4 whose tagged run dropped an
  event). p+p: 100 seeds x 7000 events per variant (100k per window).
- **Excluded events** ("excl"): events in which an iColored variant (IB, IC or HF) lost a fragmentation sample, left
  out whole in every module (rule of 2026-11-30); "all" keeps them. The excluded events are strongly quenched
  low-pTHat events, so the exclusion biases R_AA slightly upward.
- **Feed-down**: Lambda, Sigma, Xi, Omega and K0S are final in every hadron list. "fd" decays Lambda, Sigma+, Xi and K0S
  at analysis level (every feed-down proton and pion counted). STAR does not correct but cuts DCA < 1 cm: between the two.
- **Not modelled**: STAR's BEMC high-tower trigger (E_T > 3.4 GeV); STAR's 9 GeV jet threshold is at detector level.
- Errors: jackknife over seeds (files) in each sample.

Order: **0. the p+p reference** (every p+p set against STAR p+p data), then the Au+Au sections.
""")

code("""import json, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
BASE = '/data/AuAu-RHIC_phys/hybrid_thermal_return'
R = BASE + '/results'
J = lambda p: json.load(open(p))
CFG = ['R0.2_c2.0', 'R0.3_c2.0', 'R0.4_c2.0', 'R0.3_c3.0']
STAR_PPI = {'pp': [0.125, 0.127, 0.138], 'AA': [0.133, 0.124, 0.137],
            'pp_err': [0.0072, 0.0057, 0.0057], 'AA_err': [0.0122, 0.0183, 0.0313]}
PP = {'Hybrid 200R': 'PPHS200R', 'Hybrid 0': 'PPHS', 'Hybrid no reco 200R': 'PPHS200RNR', 'Hybrid no reco 0': 'PPHSNR',
      'Colorless 200': 'PPHSC200', 'Colorless 0': 'PPHSC', 'iColored': 'PPHSE'}
PP = {k: v for k, v in PP.items() if os.path.exists(f'{R}/star_ppi/{v}.json')}
AA = {'Hybrid': 'Hybrid', 'HR (no reco)': 'HR', 'Colorless 200': 'HD200', 'Colorless 0': 'HD', 'iColored as is': 'HF',
      'IB (closure B)': 'IB', 'IC (closure C)': 'IC'}
plt.rcParams.update({'figure.dpi': 110, 'font.size': 9})""")

md("""## 0. The p+p reference against STAR p+p data

Every p+p set hadronizes **the same partons** (PythiaIsrGun, pp200_isr_rhictune.xml, seven pTHat windows, 100k events
per window), so differences between the sets are hadronization only. Data: STAR (h+ + h-)/2, |eta| < 0.5, NSD
(PRL 91, 172302; HEPData ins619063 Figure 1) and STAR (pi+ + pi-)/2, |y| < 0.5, NSD (PRL 108, 072302; HEPData
ins930463 Figure 1.1). Model: d sigma / dpT deta = sum over windows sigma_w / N_w x counts, divided by
**sigma_NSD = 30 mb** (STAR's; its +-12 % is not in the errors). **Truncation**: only pTHat 7-40 GeV and no
underlying event in the jet_frag hadrons, so the model is incomplete below about 8.5 GeV (charged) and 9 GeV (pions),
where the lowest window still carries more than ~15 % of a bin (shaded).""")

code("""PPD = {'Hybrid 200R': 'PPHS200R', 'Hybrid 0': 'PPHS', 'Hybrid no reco 200R': 'PPHS200RNR', 'Hybrid no reco 0': 'PPHSNR',
       'Colorless 200': 'PPHSC200', 'Colorless 0': 'PPHSC', 'iColored': 'PPHSE'}
PPD = {k: J(f'{R}/pp_vs_data/{v}.json') for k, v in PPD.items() if os.path.exists(f'{R}/pp_vs_data/{v}.json')}
TRUNC = {'h': 8.5, 'pi': 9.0}
fig, axs = plt.subplots(2, 2, figsize=(12, 7), gridspec_kw={'height_ratios': [2, 1.2]}, sharex='col')
for col, (key, title) in enumerate((('h', '(h+ + h-)/2, |eta| < 0.5'), ('pi', '(pi+ + pi-)/2, |y| < 0.5'))):
    o0 = next(iter(PPD.values()))['obs'][key]
    c = 0.5 * (np.array(o0['pt_lo']) + np.array(o0['pt_hi']))
    axs[0, col].errorbar(c, o0['data'], o0['data_err'], fmt='*', color='k', ms=7, label='STAR p+p (NSD)', zorder=5)
    for lab, d in PPD.items():
        o = d['obs'][key]
        axs[0, col].plot(c, o['model'], '-', lw=1.2, label=lab)
        axs[1, col].errorbar(c, o['ratio'], o['ratio_err'], fmt='o-', ms=3, label=lab)
    for ax in axs[:, col]:
        ax.axvspan(0, TRUNC[key], color='gray', alpha=0.15)
    axs[0, col].set_yscale('log'); axs[0, col].set_title(title); axs[0, col].set_xlim(2, 15)
    axs[1, col].axhline(1, color='gray', lw=0.5); axs[1, col].set_ylim(0, 4); axs[1, col].set_xlabel('pT (GeV)')
axs[0, 0].set_ylabel('1/(2 pi pT) d2N/dpT deta (NSD, GeV^-2)'); axs[1, 0].set_ylabel('model / data')
axs[0, 0].legend(fontsize=7); axs[1, 0].text(2.2, 3.5, 'shaded: model truncated by the lowest pTHat window', fontsize=7)
plt.tight_layout()""")

md("""Model against model (the truncation is common to all sets, so this is valid below 8 GeV too): each p+p set over
Colorless 200.""")

code("""fig, axs = plt.subplots(1, 2, figsize=(12, 3.4))
for ax, key in zip(axs, ('h', 'pi')):
    ref = np.array(PPD['Colorless 200']['obs'][key]['model'])
    o0 = PPD['Colorless 200']['obs'][key]; c = 0.5 * (np.array(o0['pt_lo']) + np.array(o0['pt_hi']))
    for lab, d in PPD.items():
        if lab != 'Colorless 200':
            ax.plot(c, np.array(d['obs'][key]['model']) / ref, 'o-', ms=3, label=f'{lab} / Colorless 200')
    ax.axhline(1, color='gray', lw=0.5); ax.set_xlim(1, 15); ax.set_ylim(0, 3.5); ax.set_xlabel('pT (GeV)')
    ax.set_title({'h': 'charged', 'pi': 'pions'}[key])
axs[0].legend(fontsize=7); plt.tight_layout()""")

code("""rows = []
for lab, d in PPD.items():
    for key, lo in (('h', 8.5), ('pi', 9.0)):
        o = d['obs'][key]; c = 0.5 * (np.array(o['pt_lo']) + np.array(o['pt_hi'])); m = c >= lo - 1e-9
        cm = 0.5 * (c[1:] + c[:-1]); ms = cm >= 7.0
        rows.append([lab, key, ' '.join(f"{x:.1f}:{r:.2f}+-{e:.2f}" for x, r, e in zip(c[m], np.array(o['ratio'])[m], np.array(o['ratio_err'])[m])),
                     ' '.join(f"{x:.1f}:{y:+.2f}" for x, y in zip(cm[ms], np.array(o['slope_model'])[ms]))])
for key in ('h', 'pi'):
    o = next(iter(PPD.values()))['obs'][key]; c = 0.5 * (np.array(o['pt_lo']) + np.array(o['pt_hi'])); cm = 0.5 * (c[1:] + c[:-1]); ms = cm >= 7.0
    rows.append(['STAR data', key, '', ' '.join(f"{x:.1f}:{y:+.2f}" for x, y in zip(cm[ms], np.array(o['slope_data'])[ms]))])
pd.DataFrame(rows, columns=['set', 'species', 'model/data in the complete range (pT:ratio)', 'local slope d ln Y / dpT (pT:slope)'])""")

md("""In-jet p/pi in p+p (STAR's selection, 2-5 GeV) for every set against STAR's p+p values.""")

code("""rows = []
for lab, f in PP.items():
    j = J(f'{R}/star_ppi/{f}.json')
    rows.append([lab] + [f"{j['configs'][c]['avg_yield']:.3f} +- {j['configs'][c]['avg_yield_err']:.3f} (fd {j['configs'][c]['avg_yield_fd']:.3f})" for c in CFG[:3]])
rows.append(['STAR p+p'] + [f"{a:.3f} +- {b:.3f}" for a, b in zip(STAR_PPI['pp'], STAR_PPI['pp_err'])])
pd.DataFrame(rows, columns=['p+p set', 'R=0.2', 'R=0.3', 'R=0.4'])""")

md("""**References used below.** Hybrid: Au+Au at eCM 0 against p+p at 200 GeV with remnants (PPHS200R; the agreed
reference, closer to the p+p data than eCM 0, and Hybrid Au+Au moves little with the setting: section 2b, 20-seed
check); eCM 0 shown as the variant. HR: against the no-recombination p+p (PPHS200RNR; PPHSNR as the variant).
Colorless 200 / 0 against Colorless 200 / 0. iColored as is, IB and IC against iColored p+p.""")

md("""## 1. In-jet p/pi (STAR, arXiv:2606.06551)

Charged anti-kT jets, constituents > 2 GeV (and > 3 GeV for R = 0.3), jet pT > 9 GeV, |eta_jet| < 1 - R;
(p + pbar) / (pi+ + pi-) of all charged hadrons within dr < R of the axis, 2-5 GeV (yield ratio of the summed counts).
Return hadrons count as weighted tracks and never enter the jet finding.""")

code("""rows = []
for lab, f in PP.items():
    j = J(f'{R}/star_ppi/{f}.json')
    for fd in ('', '_fd'):
        rows.append(['p+p', lab, 'as is' if not fd else 'all feed-down'] +
                    [f"{j['configs'][c]['avg_yield'+fd]:.3f} +- {j['configs'][c]['avg_yield_err'+fd]:.3f}" for c in CFG])
for lab, f in AA.items():
    for t in ('jet', 'med'):
        p = f'{R}/star_ppi/AA_{f}_{t}_excl.json'
        if not os.path.exists(p):
            continue
        j = J(p)
        for fd in ('', '_fd'):
            rows.append(['Au+Au', lab + (' (jet hadrons)' if t == 'jet' else ' (+ medium)'), 'as is' if not fd else 'all feed-down'] +
                        [f"{j['configs'][c]['avg_yield'+fd]:.3f} +- {j['configs'][c]['avg_yield_err'+fd]:.3f}" for c in CFG])
rows.append(['p+p', 'STAR', ''] + [f"{a:.3f} +- {b:.3f}" for a, b in zip(STAR_PPI['pp'], STAR_PPI['pp_err'])] + [''])
rows.append(['Au+Au', 'STAR 0-10 %', ''] + [f"{a:.3f} +- {b:.3f}" for a, b in zip(STAR_PPI['AA'], STAR_PPI['AA_err'])] + [''])
pd.set_option('display.width', 220)
pd.DataFrame(rows, columns=['system', 'module', 'decays', 'R=0.2', 'R=0.3', 'R=0.4', 'R=0.3 cons>3'])""")

code("""fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for i, c in enumerate(CFG[:3]):
    ax = axs[i]
    x = 0
    ticks = []
    for (lab_aa, f_aa), lab_pp in zip(AA.items(), ['Hybrid 200R', 'Hybrid no reco 200R' if 'Hybrid no reco 200R' in PP else 'Hybrid 200R', 'Colorless 200', 'Colorless 0', 'iColored', 'iColored', 'iColored']):
        p = f'{R}/star_ppi/AA_{f_aa}_med_excl.json'
        if not os.path.exists(p):
            continue
        a = J(p)['configs'][c]; q = J(f'{R}/star_ppi/{PP[lab_pp]}.json')['configs'][c]
        ax.errorbar(x - 0.12, q['avg_yield'], q['avg_yield_err'], fmt='o', mfc='white', color='C0', label='p+p' if x == 0 else None)
        ax.errorbar(x + 0.12, a['avg_yield'], a['avg_yield_err'], fmt='s', color='C3', label='Au+Au' if x == 0 else None)
        ax.plot([x - 0.12, x + 0.12], [q['avg_yield_fd'], a['avg_yield_fd']], '_', color='gray', ms=10, label='all feed-down' if x == 0 else None)
        ticks.append(lab_aa); x += 1
    ax.axhspan(STAR_PPI['pp'][i] - STAR_PPI['pp_err'][i], STAR_PPI['pp'][i] + STAR_PPI['pp_err'][i], color='C0', alpha=0.15, label='STAR p+p')
    ax.axhspan(STAR_PPI['AA'][i] - STAR_PPI['AA_err'][i], STAR_PPI['AA'][i] + STAR_PPI['AA_err'][i], color='C3', alpha=0.12, label='STAR Au+Au')
    ax.set_xticks(range(len(ticks))); ax.set_xticklabels(ticks, rotation=60, ha='right')
    ax.set_title(f'{c.split("_")[0].replace("R", "R = ")}, constituents > 2 GeV'); ax.set_ylim(0, 0.2)
axs[0].set_ylabel('<p/pi> 2-5 GeV (in jet)'); axs[0].legend(fontsize=7, loc='upper left')
plt.tight_layout()""")

md("""**Caveat (Hybrid in Au+Au):** one event (seed 970087, unit 91, pTHat 8.87 GeV, a 9.3 GeV jet with two
shower-thermal recombination protons) carries 44 % of Hybrid's weighted in-jet protons at R = 0.3; without it Hybrid
would be about 0.043. The low windows' cross-section weight (up to 12,000 x the highest) makes the Au+Au in-jet ratio
sensitive to rare upward fluctuations past 9 GeV (7,960 Au+Au events per window against 100k in p+p). The jet-pT
binned ratio (below) from 11 GeV on is stable: Hybrid about 0.06 against 0.09 in p+p.""")

code("""fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
pb = np.array(J(f'{R}/star_ppi/PPHS200R.json')['pt_bins']); pc = 0.5 * (pb[1:] + pb[:-1])
for ax, (lab_aa, f_aa, lab_pp) in zip(axs, [('Hybrid', 'Hybrid', 'Hybrid 200R'), ('Colorless 200', 'HD200', 'Colorless 200'), ('iColored: as is, B, C', 'HF', 'iColored')]):
    q = J(f'{R}/star_ppi/{PP[lab_pp]}.json')['configs']['R0.3_c2.0']
    ax.errorbar(pc, q['ratio'], q.get('ratio_err'), fmt='o', mfc='white', label=f'p+p {lab_pp}')
    for f, m in ([(f_aa, 's')] + ([('IB', '^'), ('IC', 'v')] if f_aa == 'HF' else [])):
        a = J(f'{R}/star_ppi/AA_{f}_med_excl.json')['configs']['R0.3_c2.0']
        ax.errorbar(pc + 0.03, a['ratio'], a.get('ratio_err'), fmt=m, label=f'Au+Au {f}')
    ax.set_title(lab_aa + ', R = 0.3'); ax.set_xlabel('pT (GeV)'); ax.set_ylim(0, 0.35); ax.legend(fontsize=7)
axs[0].set_ylabel('in-jet p/pi')
plt.tight_layout()""")

md("""### p/pi against jet pT, against dr, and below 2 GeV (prediction)
Jet pT bins 9-11-14-18-23-30-40 GeV (R = 0.3, constituents > 2 GeV, 2-5 GeV hadrons). dr: axis = hardest constituent,
2-3 GeV (STAR's dr steps 0.1, 0.2, 0.3 are the cumulative values) and 0.5-2 GeV out to dr = 1.""")

code("""fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
E = np.array(J(f'{R}/star_ppi/PPHS200R.json')['jet_pt_bins']); ec = 0.5 * (E[1:] + E[:-1])
for lab, f in [('p+p Hybrid 200R', 'PPHS200R'), ('p+p iColored', 'PPHSE'), ('p+p Colorless 200', 'PPHSC200')]:
    c = J(f'{R}/star_ppi/{f}.json')['configs']['R0.3_c2.0']
    axs[0].errorbar(ec[:6], c['ratio_jetpt'][:6], c['ratio_jetpt_err'][:6], fmt='o', mfc='white', label=lab)
for lab, f in [('Au+Au Hybrid', 'Hybrid'), ('Au+Au iColored as is', 'HF'), ('Au+Au IB', 'IB'), ('Au+Au Colorless 200', 'HD200'), ('Au+Au HR', 'HR')]:
    p = f'{R}/star_ppi/AA_{f}_med_excl.json'
    if os.path.exists(p):
        c = J(p)['configs']['R0.3_c2.0']
        axs[0].errorbar(ec[:6] + 0.3, c['ratio_jetpt'][:6], c['ratio_jetpt_err'][:6], fmt='s', label=lab)
axs[0].set_xlabel('jet pT (GeV)'); axs[0].set_ylabel('in-jet p/pi, 2-5 GeV'); axs[0].set_ylim(0, 0.22); axs[0].legend(fontsize=6)
dr = np.array(J(f'{R}/star_ppi/PPHS200R.json')['dr_rings']); dc = 0.5 * (dr[1:] + dr[:-1])
for ax, key, title in ((axs[1], 'ring_2_3', 'rings, 2-3 GeV'), (axs[2], 'ring_05_2', 'rings, 0.5-2 GeV (prediction)')):
    for lab, f, mk in [('p+p Hybrid 200R', 'PPHS200R', 'o'), ('p+p iColored', 'PPHSE', 'o')]:
        ax.plot(dc, J(f'{R}/star_ppi/{f}.json')['configs']['R0.3_c2.0'][key], mk + '--', mfc='white', label=lab)
    for lab, f in [('Au+Au Hybrid', 'Hybrid'), ('Au+Au iColored as is', 'HF'), ('Au+Au IB', 'IB'), ('Au+Au Colorless 200', 'HD200')]:
        ax.plot(dc, J(f'{R}/star_ppi/AA_{f}_med_excl.json')['configs']['R0.3_c2.0'][key], 's-', label=lab)
    ax.set_xlabel('dr to the hardest constituent'); ax.set_title(title); ax.set_ylim(0, 0.4)
axs[1].legend(fontsize=6)
plt.tight_layout()""")

md("""### Cut dependence: 1 GeV against 2 GeV on the 20-22 GeV window
Four seeds (about 400-600 jets per module; errors by jackknife over 4 files, rough). B = Hybrid, D = Colorless eCM 0,
F = iColored as is; medium part included.""")

code("""W = R + '/star_ppi/w2022'
rows = []
for lab, f in [('Hybrid 1 GeV (B1)', 'B1_med'), ('Hybrid 2 GeV (B2)', 'B2_med'), ('Colorless 1 GeV (D)', 'D1_med'),
               ('Colorless 2 GeV (D2)', 'D2_med'), ('Colorless 200, 2 GeV (D2_200)', 'D2_200_med'), ('iColored 1 GeV (F)', 'F1_med'),
               ('iColored 2 GeV (F2)', 'F2_med'), ('p+p Hybrid 200R', 'pp_H200R'), ('p+p Hybrid 0', 'pp_H0'),
               ('p+p Colorless 0', 'pp_C0'), ('p+p Colorless 200', 'pp_C200'), ('p+p iColored', 'pp_E')]:
    j = J(f'{W}/{f}.json')
    rows.append([lab] + [f"{j['configs'][c]['avg_yield']:.3f} +- {j['configs'][c]['avg_yield_err']:.3f}" for c in CFG[:3]])
pd.DataFrame(rows, columns=['module', 'R=0.2', 'R=0.3', 'R=0.4'])""")

md("""## 2. Hadron R_AA against STAR, and identified spectra
Hard event only (jet_frag hadrons + the medium part; no bulk): valid from about 4 GeV on.
(h+ + h-)/2, |eta| < 0.5 against STAR 0-5 % (nucl-ex/0305015); pi+-, |y| < 0.5 against STAR 0-12 % (1110.0579).""")

code("""MODS = [('Hybrid vs 200R', 'Hybrid_ppH200R'), ('Hybrid vs eCM 0', 'Hybrid_ppH0'), ('HR vs no-reco 200R', 'HR_ppH200RNR'),
        ('Colorless 200', 'HD200_ppC200'), ('Colorless 0', 'HD_ppC0'), ('iColored as is', 'HF_ppE'),
        ('IB', 'IB_ppE'), ('IC', 'IC_ppE')]
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for ax, key, star_key, title in ((axs[0], 'had_star', 'had_star_0-5', '(h+ + h-)/2, |eta| < 0.5'), (axs[1], 'pion_star', 'pion_star_0-12', 'pi+-, |y| < 0.5')):
    ref = J(f'{R}/raa/Hybrid_ppH200R_excl.json')
    b = np.array(ref['bins'][key]); bc = 0.5 * (b[1:] + b[:-1])
    st = ref['star'][star_key]
    ax.errorbar([0.5 * (p['lo'] + p['hi']) for p in st], [p['value'] for p in st],
                [p.get('stat_syst', p.get('syst', 0)) for p in st], fmt='*', color='k', ms=8, label='STAR')
    for i, (lab, f) in enumerate(MODS):
        p = f'{R}/raa/{f}_excl.json'
        if not os.path.exists(p):
            continue
        o = J(p)['obs'][key]; m = bc >= 3
        ax.errorbar(bc[m] + 0.04 * i, np.array(o['raa'])[m], np.array(o['err'])[m], fmt='o-', ms=3, label=lab)
    ax.set_xlim(2.5, 12); ax.set_ylim(0, 1); ax.set_xlabel('pT (GeV)'); ax.set_ylabel('R_AA'); ax.set_title(title)
axs[0].legend(fontsize=7, ncol=2)
plt.tight_layout()""")

md("""**The reference issue.** Hybrid's own p+p spectrum depends strongly on the hadronization energy: 200 GeV with beam
remnants over eCM 0 is 1.00 at 2 GeV, 0.74 at 4.4, 0.53 at 6 and 0.42-0.52 at 7-10 GeV. Hybrid at eCM 0 is the
hardest of all p+p modules; with remnants it comes close to iColored. Colorless p+p does not depend on eCM, Colorless
Au+Au does. The Au+Au Hybrid set is at eCM 0, so its R_AA against the agreed reference (200R) and against eCM 0 differ
by up to a factor 2 (open decision).""")

code("""ref = J(f'{R}/raa/Hybrid_ppH200R_excl.json'); b = np.array(ref['bins']['had_star']); bc = 0.5 * (b[1:] + b[:-1])
pp = {lab: np.array(J(f'{R}/raa/{f}_all.json')['obs']['had_star']['pp']) for lab, f in
      [('Hybrid 200R', 'Hybrid_ppH200R'), ('Hybrid 0', 'Hybrid_ppH0'), ('Colorless 200', 'HD200_ppC200'), ('Colorless 0', 'HD_ppC0'), ('iColored', 'HF_ppE')]}
fig, ax = plt.subplots(figsize=(6, 3.6))
for lab in ('Hybrid 200R', 'Colorless 200', 'Colorless 0', 'iColored'):
    ax.plot(bc, pp[lab] / pp['Hybrid 0'], 'o-', ms=3, label=f'{lab} / Hybrid 0')
ax.axhline(1, color='gray', lw=0.5); ax.set_xlim(1, 12); ax.set_ylim(0, 1.3); ax.set_xlabel('pT (GeV)')
ax.set_ylabel('p+p charged hadrons, ratio'); ax.legend(fontsize=7); plt.tight_layout()""")

code("""sp = np.array(J(f'{R}/raa/Hybrid_ppH200R_excl.json')['bins']['spec']); sc = 0.5 * (sp[1:] + sp[:-1])
fig, axs = plt.subplots(1, 2, figsize=(12, 3.6))
for i, (lab, f) in enumerate(MODS):
    p = f'{R}/raa/{f}_excl.json'
    if not os.path.exists(p) or 'eCM 0' in lab:
        continue
    o = J(p)['obs']
    l, = axs[0].plot(sc, o['aa_p_over_pi']['ratio'], 's-', ms=3, label=f'Au+Au {lab}')
    axs[0].plot(sc, o['pp_p_over_pi']['ratio'], 'o--', ms=3, mfc='white', color=l.get_color())
    axs[1].plot(sc, o['aa_K_over_pi']['ratio'], 's-', ms=3, color=l.get_color(), label=f'Au+Au {lab}')
    axs[1].plot(sc, o['pp_K_over_pi']['ratio'], 'o--', ms=3, mfc='white', color=l.get_color())
for ax, t in zip(axs, ('p/pi, hard event + medium (dashed: p+p)', 'K/pi')):
    ax.set_xlim(0.5, 10); ax.set_ylim(0, 0.6); ax.set_xlabel('pT (GeV)'); ax.set_title(t)
axs[0].legend(fontsize=6); plt.tight_layout()""")

md("""### 2b. Check: Hybrid Au+Au at 200 GeV with remnants (20-seed subset, NOT high statistics)
T3F_hs_e2_200R: the first 20 common seeds (5,600 events), same build, partons, holes and deposited lists as
T3F_hs_e2, hadronized with eCMforHadronization 200 and beam remnants (3dMCGlauber's remnant momentum). Errors are large
(low-window weights with 800 events per window).""")

code("""C = R + '/check200R'
rows = []
for lab, f in (('Au+Au 200R vs p+p 200R', 'raa_AA200R_ppH200R'), ('Au+Au eCM 0 vs p+p 200R', 'raa_AA0_ppH200R'), ('Au+Au eCM 0 vs p+p eCM 0', 'raa_AA0_ppH0')):
    o = J(f'{C}/{f}.json'); b = np.array(o['bins']['had_star']); h = o['obs']['had_star']
    rows.append([lab] + [f"{h['raa'][i]:.2f} +- {h['err'][i]:.2f}" for i in range(len(b) - 1) if b[i] in (4.4, 6.0, 8.0) or abs(b[i] - 4.4) < 0.05])
st = J(f'{C}/raa_AA0_ppH0.json')['star']['had_star_0-5']
rows.append(['STAR 0-5 %'] + [f"{p['value']:.2f}" for p in st if abs(p['lo'] - 4.4) < 0.05 or p['lo'] in (6.0, 8.0)])
P2 = J(f'{C}/paired_ratio.json')['had_star']; b = np.array(P2['bins'])
rows.append(['paired Au+Au 200R / Au+Au eCM 0'] + [f"{P2['ratio'][i]:.2f} +- {P2['err'][i]:.2f}" for i in range(len(b) - 1) if b[i] in (6.0, 8.0) or abs(b[i] - 4.4) < 0.05])
display(pd.DataFrame(rows, columns=['hadron R_AA, 20 seeds', '4.4 GeV', '6.0 GeV', '8.0 GeV']))
rows = []
for lab, f in (('Au+Au 200R', 'ppi_AA200R'), ('Au+Au eCM 0', 'ppi_AA0')):
    j = J(f'{C}/{f}.json')
    rows.append([lab] + [f"{j['configs'][c]['avg_yield']:.3f} +- {j['configs'][c]['avg_yield_err']:.3f}" for c in CFG[:3]])
pd.DataFrame(rows, columns=['in-jet p/pi, 20 seeds, + medium', 'R=0.2', 'R=0.3', 'R=0.4'])""")

md("""## 3. Charged-jet R_AA (STAR, PRC 102, 054913: R_AA^Pythia, Au+Au with a 5 GeV leading track / p+p without)
Return hadrons within dr < R are added to the jet's four-momentum with their signed weights (one return sample per
fragmentation sample unless stated).""")

code("""JM = [('Hybrid jet hadrons vs 200R', 'Hybrid_jet_ppH200R'), ('Hybrid + medium vs 200R', 'Hybrid_ret1_ppH200R'),
      ('Hybrid + medium vs 0', 'Hybrid_ret1_ppH0'), ('HR + medium vs no-reco 200R', 'HR_ret1_ppH200RNR'),
      ('Colorless 200', 'HD200_ret1_ppC200'), ('Colorless 0', 'HD_ret1_ppC0'), ('iColored as is', 'HF_ret1_ppE'),
      ('IB', 'IB_ret1_ppE'), ('IC', 'IC_ret1_ppE')]
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for ax, Rr in zip(axs, (0.2, 0.3, 0.4)):
    ref = J(f'{R}/jet/Hybrid_ret1_ppH200R_excl.json')
    E = np.array(ref['edges'][f'R{Rr}']); ec = 0.5 * (E[1:] + E[:-1])
    st = ref['star'][f'R{Rr}']
    ax.errorbar(ec, [p['value'] for p in st], [[p['sys_corr_lo'] + p['sys_shape_lo'] for p in st], [p['sys_corr_hi'] + p['sys_shape_hi'] for p in st]],
                fmt='*', color='k', ms=8, label='STAR 0-10 %')
    for i, (lab, f) in enumerate(JM):
        p = f'{R}/jet/{f}_excl.json'
        if os.path.exists(p):
            o = J(p)['obs'][f'R{Rr}_star']
            ax.errorbar(ec + 0.15 * (i - 4), o['raa'], o['err'], fmt='o-', ms=3, label=lab)
    ax.set_title(f'R = {Rr}'); ax.set_xlabel('charged-jet pT (GeV)'); ax.set_ylim(0, 0.8)
axs[0].set_ylabel('R_AA'); axs[0].legend(fontsize=6)
plt.tight_layout()""")

md("""### How many return samples? (20-seed Hybrid subset, paired over the same events)
One minus jet hadrons alone = the medium correction from one return sample; five minus one = the sampling noise of a
single sample (it should scatter around 0).""")

code("""P = J(f'{R}/jet/sub20_paired.json')
fig, axs = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
for ax, Rr in zip(axs, (0.2, 0.3, 0.4)):
    E = np.array(P['edges'][f'R{Rr}']); ec = 0.5 * (E[1:] + E[:-1])
    for i, k in enumerate(('ret1-jet', 'ret5-jet', 'ret5-ret1')):
        d = P['diff'][f'R{Rr}_{k}']
        ax.errorbar(ec + 0.3 * (i - 1), d['d'], d['err'], fmt='o', ms=3, label=k)
    ax.axhline(0, color='gray', lw=0.5); ax.set_title(f'R = {Rr}'); ax.set_xlabel('jet pT (GeV)')
axs[0].set_ylabel('difference in R_AA^STAR'); axs[0].legend(fontsize=7); plt.tight_layout()""")

md("""Five minus one is consistent with sampling noise in every bin (mostly within 1 sigma, none beyond 2); the single-sample
noise (0.01-0.03 per bin on 20 seeds) becomes 0.003-0.01 on 199 seeds, below the event-statistics errors. One return
sample is enough for the jet R_AA at this statistics; the medium correction is small at R = 0.2 and a few per cent at
R = 0.4.""")

md("""## 4. Hybrid's recombination share and the excluded events""")

code("""S = J(f'{R}/reco_share_vs_pthat.json')
win = ['7-9', '9-11', '11-14', '14-18', '18-23', '23-30', '30-40']
fig, axs = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
for ax, (bi, (lo, hi)) in zip(axs, enumerate(S['bands'])):
    for k, st in (('AA Hybrid (T3F_hs_e2)', 's-'), ('pp Hybrid 200R', 'o--'), ('pp Hybrid 0', 'o:')):
        t = np.array(S['counts'][k])[:, bi, :]
        ax.plot(win, (t[:, 0] + t[:, 1]) / t.sum(1), st, ms=4, label=k + ' (811+812)')
        if k.startswith('AA'):
            ax.plot(win, t[:, 1] / t.sum(1), 'x-', label='AA shower-thermal (812)')
    ax.set_title(f'charged {lo}-{hi} GeV'); ax.set_xlabel('pTHat window (GeV)'); ax.tick_params(axis='x', rotation=45)
axs[0].set_ylabel('recombination share'); axs[0].legend(fontsize=6); plt.tight_layout()""")

code("""import h5py, hdf5plugin
fail = {}
for line in open(f'{R}/failed_events_common199.txt'):
    if line.startswith('#') or not line.strip():
        continue
    s, u, v = line.split()
    fail.setdefault(int(s), {})[int(u)] = v.split(',')
cnt = {k: np.zeros(7, int) for k in ('IB', 'IC', 'HF', 'union')}; tot = np.zeros(7, int)
for s in map(int, open(f'{R}/seeds_common199.txt').read().split()):
    with h5py.File(f'{BASE}/T3F_hs_e2/OO_isr_seed{s}_hadrons_jet_frag.h5') as h:
        n = int(h.attrs['nunits_written']); pb = h['units/pthat_bin'][:n].astype(int)
    tot += np.bincount(pb, minlength=7)
    for u, vs in fail.get(s, {}).items():
        cnt['union'][pb[u]] += 1
        for v in vs:
            cnt[v][pb[u]] += 1
pd.DataFrame({k: [f'{c} ({c / t:.2%})' for c, t in zip(v, tot)] for k, v in cnt.items()}, index=win).T""")

md("""Status (2026-12-01): the Hybrid reference is p+p 200R (section 0 and 2b); HR uses the no-recombination p+p.
Model results, not vetted.""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("stageB.ipynb")
nbf.write(nb, out)
print(f"build_stageB_notebook.py: wrote {out}")
