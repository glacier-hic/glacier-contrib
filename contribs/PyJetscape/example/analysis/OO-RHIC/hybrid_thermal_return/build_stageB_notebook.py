#!/usr/bin/env python3
"""Write stageB.ipynb (stage B of hybrid_thermal_return, regenerated 2026-12-01) next to this file.

    python build_stageB_notebook.py
    python -m jupyter nbconvert --Exporter.preprocessors=[] --to notebook --execute --inplace stageB.ipynb
    python -m jupyter nbconvert --Exporter.preprocessors=[] --to html stageB.ipynb
Sections: 0. the p+p reference (results/pp_figures from pp_figure.py, ppx_check.json; windows 5-80 GeV),
1. the mixed closure (results/regen, results/mix), 2. the heavy end, the "no remnants" limit (results/heavy, results/regen),
3. absolute Au+Au against data (results/regen/abs_compare.json), 4. excluded events and notes.
The version before the regeneration (old weights, PPHSE as the iColored reference): stageB_v1.html.
"""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s))  # noqa: E731

md("""# Stage B: the high-statistics set against STAR and PHENIX (regenerated)

Au+Au 200 GeV, b 0-4.7 fm (0-10 %), PythiaIsrGun in seven pTHat windows 7-40 GeV (equal events per window, weighted by
sigma_window / N_window, the final sigma_gen of each job), Matter + LBT in MUSIC, deposition below E* = 2 GeV and the
thermal return (holes -842, partners -841, deposited +843). RTX campaign `/data/AuAu-RHIC_phys/hybrid_thermal_return`.
**Model results, not vetted.**

| set | Au+Au files | medium part | p+p reference (R_AA) |
|---|---|---|---|
| Hybrid | T3F_hs_e2 (eCM 0) | own returns | Hybrid 200 GeV + remnants (PPHS200R) |
| HR: Hybrid without recombination | T3F_hs_e2_HR | own returns | the same without recombination (PPHS200RNR) |
| Colorless 200 / 0 | MOD_HS/HD200, HD (cps0) | Hybrid's holes + deposited | Colorless 200 (PPHSC200) / 0 (PPHSC) |
| HF: iColored as is | MOD_HS/HF (reconnect) | Hybrid's holes + deposited | **iColored tuned, real remnants (PPHSER)**; PPHSE (no remnants) as a labelled variant |
| HFR: iColored, stored remnants | MOD_HS_ER2 | Hybrid's holes + deposited | PPHSER |
| R, R+A2, R+A2S2j: the mixed closure | MIX_hs (ICT_hs with stored remnants + T3F_hs_e2 surfaces) | own partners (fast) + Hybrid's holes + deposited (R+A2S2j: own soft) | PPHSER |
| IB, A2, AM2: the heavy end (no remnants) | HEAVY_hs | own fast returns | PPHSER (the "no remnants" limit) |

- **Seeds**: the 199 common seeds; p+p 100 seeds x 1000 events per window per set (the same partons in every p+p set).
- **Excluded events** (all numbers here are "excl"): 699 events in which an iColored variant lost a fragmentation sample,
  left out whole in every module; they are strongly quenched low-pTHat events, so the exclusion biases R_AA slightly up.
- **Weights**: fixed per window (sigma_w / N_w); every R_AA uses the 7-40 GeV subset of its p+p set (the Au+Au sets are
  7-40 only). The p+p sets were extended to 5-80 GeV for the comparison with p+p data (section 0).
- **Feed-down**: Lambda, Sigma, Xi, Omega, K0S final in the hadron lists (STAR cuts DCA < 1 cm). **Not modelled**: STAR's
  BEMC trigger; detector-level jet thresholds. Errors: jackknife over seeds.
""")

md("""## What the labels mean

The six closure labels (IB, A2, AM2; R, R+A2, R+A2S2j) are all **iColored** for the Au+Au jet partons, rehadronized
offline from the same events (`rehadronize_icolored.py --colour-closure surface`, with the Hybrid run's surfaces and
deposits). The deposited partons and the holes are taken out of the event before hadronization. That leaves colour lines
open, and the labels differ in two ways:

1. **Whether the event's real beam remnants are present** for strings to end on. In the mixed family they are the remnants
   stored by the job (`--beam-ends stored`); the heavy-end family has none.
2. **What a "medium end" gets.** A medium end is an open colour line whose partner went into the fluid, as a deposited
   parton or a hole, identified by LBT's colour tags. All other open lines are "beam-side ends". Medium ends and beam-side
   ends are counted separately in every set.

**Heavy end, no remnants (section 2).** Per event: 3.25 medium ends and 1.25 beam-side ends (the jet's lines toward the
remnants, which are missing here). Each medium end gets a partner from the medium. The beam-side ends are closed by
iColored's own reconnection and fake partners (0.52 per event).

- **IB** (closure B): the nearest unused thermal parton of the right kind on the Hybrid freeze-out surface. These are light
  partners, 1.2 GeV in the lab on average (3.9 GeV per event). The strings are short (median mass 2.7 GeV, 57 % below
  3 GeV) and the leading hadron is too hard: <z_lead> 0.444, and the charged R_AA rises to 1.07 at 9.5 GeV.
- **A2**: a massive "spectator" end, a u or d quark of mass 2 GeV at rest in the fluid cell where the parton leaves the
  medium (`--surface-partner spectator --spectator-energy 2`). Its energy is borrowed from the fluid (exported as a
  partner) and returned by the fast return: 2.8 GeV per end in the lab, 9.0 GeV per event.
- **AM2**: the same 2 GeV end, but massless, pointing opposite to the parton's own direction in the cell frame
  (`--spectator-mode massless`), so it pulls momentum against the parton: 2.0 GeV per end in the lab, 6.5 GeV per event.

**Mixed closure, real stored remnants (section 1).** Each colour line is closed according to where it ends. A line that
reaches a remnant or a surviving parton is closed as in tuned iColored. Only a line whose partner went into the fluid can
get a medium end. In p+p no line ends in the fluid, so the medium options have nothing to act on. GB10 checked this on
p+p seeds 967001-967002 (2 x 2000 events): the R, R+A2 and R+A2S2 hadron files (R+A2S2 is the drag without j) are
byte-identical to each other. R+A2S2j was not in that check. All three use the surface path, which is not byte-identical
to the tuned reconnect path (PPHSER, their R_AA reference): the two agree statistically, not bit for bit. Per event there are about 5.5
medium ends: about 2.5 on the jet's own colour lines and about 3 on remnant lines whose partner was deposited or is a hole.

- **R**: tuned iColored as it is (reconnection plus the stored remnants) with nothing special for the medium ends
  (`--surface-partner none`). Its 5.48 medium ends per event go to iColored's reconnection chain like beam ends
  (1.09 reconnected, 0.97 fake partners per event).
- **R+A2**: every medium end (5.50 per event) gets the massive 2 GeV end of A2. 27.3 GeV per event are borrowed and
  returned (returned / requested 0.996). The remnant-line ends sit in fast cells, about 7 GeV each in the lab.
- **R+A2S2j**: the 2 GeV end plus a drag, with medium ends only on the jet side.
  - **S2**, the drag with the size rule (`--drag-kappa 1 --drag-shell 2 --drag-lmax 4 --drag-ecut 2.0`): before
    hadronization every surviving parton that was in the fluid loses Delta = kappa L along its direction, with
    kappa = 1 GeV/fm. L = 2 fm / |cos theta| is the path through a 2 fm shell, where theta is the angle to the surface
    normal in the cell frame; L is capped at 4 fm, so Delta is 2-4 GeV.
  - Delta is deposited at the exit point and comes back through the set's own soft return. Partons never in the fluid
    lose nothing. A parton whose cell-frame energy would fall below 2 GeV is deposited whole.
  - **j** (`--remnant-medium-ends chain`): remnant lines whose partner went into the fluid get no medium end. They are
    closed as in R, as ordinary beam ends for the reconnection chain.
  - Per event: 2.50 medium ends on the jet side (6.4 GeV borrowed, 2.6 GeV per end in the lab) and 3.12 remnant lines
    closed as in R.

**Reference sets.**

- **C200**: Colorless hadronization at eCM 200, with the Hybrid run's holes and deposited partons as the medium part
  (p+p: PPHSC200).
- **Hybrid**: Hybrid hadronization at eCM 0 with its own returns (p+p: PPHS200R, eCM 200 with remnants).
- **HR**: the same without recombination (p+p: PPHS200RNR).
- **HF**: iColored as is (reconnection), without remnants.
- **HFR**: tuned iColored with the stored remnants (`--colour-closure reconnect --beam-ends stored`). It is the earlier
  path and the check of R's surface path.
- HF and HFR are both against PPHSER.

**Reading** (in-jet p/pi R = 0.3; charged R_AA at 4.4 / 6 / 8 / 9.5 GeV):

- **The heavy end alone brings the in-jet p/pi to the data**: A2 0.132, R+A2 0.130 and AM2 0.117 against STAR
  0.124 ± 0.018. The light partner of IB (0.066) and R without a medium end (0.068) stay at half of that.
- **The suppression comes from the drag, or from the massless end's pull in AM2.** R_AA: R+A2 0.55 / 0.62 / 0.53 / 0.61,
  A2 0.59 / 0.61 / 0.57 / 0.59; R+A2S2j 0.28 / 0.29 / 0.28 / 0.27, AM2 0.24 / 0.23 / 0.29 / 0.32. STAR is 0.32 / 0.26 /
  0.22 / 0.19.
- **R+A2S2j is the only label that does both with real remnants** and a p+p reference that describes p+p data (PPHSER,
  section 0). AM2 does both, but without remnants. R+A2S2j's R_AA is flat, so it lies above STAR above about 7 GeV, and its
  p/pi (0.108) is about 1 sigma low.
- **The drag closure's null test is not informative.** It exists (RA2S2jn, cuts 2 and 1 GeV, 20 seeds) and gives zero
  (above 1 GeV: +0.02 ± 0.03 at cut 1). But it passes only because the 2-4 GeV drag deposits almost every positive copy
  whole: 0.82 module hadrons per event remain, against 13.4 in the same test of R+A2. It therefore tests the return, not
  how the drag closure hadronizes.
- **Model results, not vetted.**
""")

code("""import json, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, HTML, display
BASE = '/data/AuAu-RHIC_phys/hybrid_thermal_return'
R = BASE + '/results'
G, MX, HV = R + '/regen', R + '/mix', R + '/heavy'
J = lambda p: json.load(open(p))
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 120)
plt.rcParams.update({'figure.dpi': 110, 'font.size': 9})
STAR_PPI = {'pp': [0.125, 0.127, 0.138], 'AA': [0.133, 0.124, 0.137],
            'pp_err': [0.0072, 0.0057, 0.0057], 'AA_err': [0.0122, 0.0183, 0.0313]}
CFG = ['R0.2_c2.0', 'R0.3_c2.0', 'R0.4_c2.0']
# (label, regen tag, ppi tag, colour, style)
SETS = [('R', 'R_ppER', 'R', '#9467bd', '-'), ('R+A2', 'RA2_ppER', 'RA2', '#d62728', '-'),
        ('R+A2S2j', 'RA2S2j_ppER', 'RA2S2j', '#8c564b', '-'), ('HFR', 'HFR_ppER', 'HFR', '#9467bd', ':'),
        ('HF', 'HF_ppER', 'HF', '#7f7f7f', '-'), ('HF vs PPHSE', 'HF_ppE', 'HF', '#7f7f7f', ':'),
        ('Hybrid', 'Hybrid_ppH200R', 'Hybrid', '#ff7f0e', '-'), ('HR', 'HR_ppH200RNR', 'HR', '#2ca02c', '-'),
        ('Colorless 200', 'C200_ppC200', 'C200', '#1f77b4', '-'), ('Colorless 0', 'C0_ppC0', 'C0', '#1f77b4', '--')]

def centers(b):
    b = np.asarray(b, float); return 0.5 * (b[1:] + b[:-1])

def raa_panel(ax, key, sets, title, star_key=None):
    for lab, tag, _, col, st in sets:
        d = J(f'{G}/raa_{tag}_excl.json') if os.path.exists(f'{G}/raa_{tag}_excl.json') else J(f'{HV}/raa_{tag}_excl.json')
        bk = 'had_star' if key == 'had_star' else 'pion_star'
        x = centers(d['bins'][bk]); o = d['obs'][key]; m = x >= 3.0
        ax.errorbar(x[m], np.array(o['raa'])[m], np.array(o['err'])[m], fmt='o' + st, ms=3, color=col, label=lab, lw=1)
    sk = star_key or ('had_star_0-5' if key == 'had_star' else 'pion_star_0-12')
    s = d['star'][sk]; xs = [0.5 * (p['lo'] + p['hi']) for p in s]
    ax.errorbar(xs, [p['value'] for p in s], [p.get('stat_syst', 0) for p in s], fmt='*', color='k', ms=7, label='STAR ' + sk.split('_')[-1] + ' %')
    ax.set_xlim(3, 15); ax.set_ylim(0, 1.3); ax.axhline(1, color='gray', lw=0.5); ax.set_title(title); ax.set_xlabel('pT (GeV)')
""")

# ------------------------------------------------------------------ 0
md("""## 0. The p+p reference against p+p data (windows 5-80 GeV)

Every p+p set hadronizes **the same partons**, so differences between sets are hadronization only. The 7-40 GeV sets were
extended by the windows 5-7, 40-55 and 55-80 GeV (100 seeds x 1000 events per window, same construction; partons shared
between the sets, checked on one seed). Windows are combined by their pTHat edges with fixed weights sigma_w / N_w.
**Complete range** (unshaded): where the windows not generated (below 5, above 80 GeV) would add an estimated 5 % or less
in every set; the estimate continues the step between the two outermost windows on each side geometrically
(s0^2/s1, s_-1^2/s_-2). The R_AA below keep the 7-40 subset of each p+p set (the Au+Au sets are 7-40 only).
Figures and table: `results/pp_figures/` (pp_figure.py; the same page as pp_reference.html).""")

code("""S = J(f'{R}/pp_figures/pp_summary.json')
OS = J(f'{R}/pp_figures_prev_740/pp_summary.json') if os.path.exists(f'{R}/pp_figures_prev_740/pp_summary.json') else {}
C = S['_complete']
f = lambda k: (f"from {C[k][0]:g}" if C[k][1] > 1e8 else f"{C[k][0]:g}-{C[k][1]:g}") + ' GeV'
print('windows:', ', '.join(f'{a:g}-{b:g}' for a, b in S['_windows']))
print('complete ranges: ' + '; '.join(f'{k}: {f(k)}' for k in C))
NAMES = {'PPHSC200': 'Colorless 200', 'PPHSC': 'Colorless eCM 0', 'PPHS200R': 'Hybrid 200 + remnants', 'PPHS': 'Hybrid eCM 0',
         'PPHS200RNR': 'Hybrid no reco 200 + rem.', 'PPHSNR': 'Hybrid no reco eCM 0', 'PPHSER': 'iColored tuned (real remnants)',
         'PPHSE': 'iColored, no remnants', 'pp_ref': 'old tuned ref.', 'pythia8_detroit_ic': 'PYTHIA 8 detroit'}
COLS = ['h', 'pi', 'pi0', 'full_eta0', 'full_eta1', 'chjet_R0.3_all_over_pythia8', 'chjet_R0.3_lead5_over_pythia8']
rows = []
for s, n in NAMES.items():
    for tag, src in (('5-80', S), ('7-40 (before)', OS)):
        if s in src and not (tag != '5-80' and s in ('pp_ref', 'pythia8_detroit_ic')):
            rows.append([n, tag] + [f"{src[s][k][0]:.2f} ± {src[s][k][1]:.2f}" if k in src[s] else '' for k in COLS])
pd.DataFrame(rows, columns=['set', 'windows', 'STAR h', 'STAR pi', 'PHENIX pi0', 'STAR jets |eta|<0.5', 'STAR jets 0.5-0.9',
                            'ch. jets R=0.3 / PYTHIA 8', 'ch. jets R=0.3 lead>5 / PYTHIA 8'])""")

code("""display(Image(f'{R}/pp_figures/pp_D_summary.png', width=1100))""")

md("""**Panels A-C** (top: spectra; middle: model/data for the 200 GeV / with-remnant sets; bottom: eCM 0 / without
remnants; shaded: incomplete).""")

code("""for f in ('pp_A_hadrons', 'pp_B_fulljets', 'pp_C_chjets_all', 'pp_C_chjets_lead5'):
    display(Image(f'{R}/pp_figures/{f}.png', width=1100))""")

md("""**What the extension adds.** Share of the 5-7 GeV window and of 40-80 GeV per bin (extended run), and the check of
the old 7-40 complete ranges (the largest share the added windows actually give inside them). Caveat on 5-7: less
final-state shower (6.05 final partons per event against 6.55 at 7-9; median leading final-parton pT / pTHat 1.02 against
1.00 at 7-9 and 0.90 at 30-40), because Matter's virtuality floor is close to pTHat; the 4-5 window was tested and not used.""")

code("""X = J(f'{R}/pp_figures/ppx_check.json')
fig, axs = plt.subplots(1, 3, figsize=(13, 3.4))
for ax, k, t in ((axs[0], 'h', 'STAR charged'), (axs[1], 'full_eta0', 'STAR full jets |eta| < 0.5'), (axs[2], 'ch_R0.3_nocut', 'charged jets R = 0.3')):
    for s, col in (('PPHSC200', 'C0'), ('PPHS', 'C1'), ('PPHSER', 'C4')):
        e = X[s][k]; c = 0.5 * (np.array(e['pt_lo']) + np.array(e['pt_hi']))
        ax.plot(c, e['share_5_7'], 'o-', ms=3, color=col, label=f'{NAMES[s]}: 5-7 GeV')
        ax.plot(c, e['share_40_80'], 's--', ms=3, color=col, label=f'{NAMES[s]}: 40-80 GeV')
    ax.set_yscale('log'); ax.set_ylim(1e-4, 1.2); ax.set_title(t); ax.set_xlabel('pT (GeV)')
axs[0].set_ylabel('share of the yield'); axs[0].legend(fontsize=6)
plt.tight_layout()
rows = []
for k in ('h', 'pi', 'pi0', 'full_eta0', 'full_eta1'):
    rows.append([k, max(X[s][k]['old_range_max_added_share'] for s in X), max(X[s][k]['old_range_max_est'] for s in X)])
pd.DataFrame(rows, columns=['observable', 'old 7-40 range: max share the added windows give', 'estimate from 7-40 alone'])""")

md("""In-jet p/pi in p+p (STAR's selection: charged anti-kT jets, constituents > 2 GeV, jet pT > 9 GeV, 2-5 GeV hadrons in
dr < R; 7-40 windows) against STAR p+p.""")

code("""rows = []
for s in ('PPHSER', 'PPHSE', 'PPHS200R', 'PPHS', 'PPHS200RNR', 'PPHSNR', 'PPHSC200', 'PPHSC'):
    j = J(f'{R}/star_ppi_w/{s}.json')  # fixed weights
    rows.append([NAMES[s]] + [f"{j['configs'][c]['avg_yield']:.3f} ± {j['configs'][c]['avg_yield_err']:.3f} (fd {j['configs'][c]['avg_yield_fd']:.3f})" for c in CFG])
rows.append(['STAR p+p'] + [f"{a:.3f} ± {b:.3f}" for a, b in zip(STAR_PPI['pp'], STAR_PPI['pp_err'])])
pd.DataFrame(rows, columns=['p+p set', 'R=0.2', 'R=0.3', 'R=0.4'])""")

# ------------------------------------------------------------------ 1
md("""## 1. The mixed closure: R, R+A2, R+A2S2j (199 seeds)

*Labels (see "What the labels mean"): all three keep the real stored remnants. R gives the lines ending in the fluid
nothing special. R+A2 gives them a massive 2 GeV end borrowed from the fluid. R+A2S2j uses that end on the jet side only
and adds a 2-4 GeV drag (kappa 1 GeV/fm, 2 fm shell).*

iColored with the stored beam remnants (ICT_hs) and the Hybrid surfaces of T3F_hs_e2 (`--colour-closure surface`):
**R** closes the medium ends with fallbacks; **R+A2** gives every medium end a thermal partner borrowed from the fluid
(spectator, 2 GeV), returned by the fast return; **R+A2S2j** adds the drag (kappa 1, shell 2, lmax 4, E cut 2 GeV) and
chains the remnant lines that end in the medium (`--remnant-medium-ends chain`), with its own soft return. HFR (iColored with
the stored remnants, the earlier path) is the check of the surface path for R. All against PPHSER.""")

code("""fig, axs = plt.subplots(1, 2, figsize=(13, 4.2))
raa_panel(axs[0], 'had_star', SETS, 'charged hadrons (h+ + h-)/2, |eta| < 0.5')
raa_panel(axs[1], 'pion_star', SETS, 'pions (pi+ + pi-)/2, |y| < 0.5')
axs[0].set_ylabel('R_AA'); axs[1].legend(fontsize=7, ncol=2); plt.tight_layout()""")

code("""rows = []
for lab, tag, *_ in SETS:
    d = J(f'{G}/raa_{tag}_excl.json')
    for key, bk, pts in (('had_star', 'had_star', (4.4, 6.0, 8.0, 9.0)), ('pion_star', 'pion_star', (4.0, 6.0, 8.0, 10.0))):
        b = np.array(d['bins'][bk]); o = d['obs'][key]
        rows.append([lab, 'charged' if key == 'had_star' else 'pions'] +
                    [f"{o['raa'][i]:.2f} ± {o['err'][i]:.2f}" for i in [int(np.where(b[:-1] <= p + 1e-9)[0][-1]) for p in pts]])
pd.DataFrame(rows, columns=['set', 'species', 'bin from 4 / 4.4', '6', '8', '9 / 10 GeV'])""")

md("""### Charged-jet R_AA (STAR: Au+Au with a 5 GeV leading track over PYTHIA p+p; model: over the model's p+p, all jets)""")

code("""fig, axs = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
for ax, Rj in zip(axs, ('R0.2', 'R0.3', 'R0.4')):
    for lab, tag, _, col, st in SETS:
        j = J(f'{G}/jet_{tag}_excl.json'); x = centers(j['edges'][Rj]); o = j['obs'][f'{Rj}_star']
        ax.errorbar(x, o['raa'], o['err'], fmt='o' + st, ms=3, color=col, lw=1, label=lab)
    s = j['star'][Rj]; xs = [0.5 * (p['lo'] + p['hi']) for p in s]
    ax.errorbar(xs, [p['value'] for p in s], [np.hypot(p['sys_corr_hi'], p['sys_shape_hi']) for p in s], fmt='*', color='k', ms=7, label='STAR 0-10 %')
    ax.set_title(f'charged jets {Rj.replace("R", "R = ")}'); ax.set_xlabel('jet pT (GeV)'); ax.set_ylim(0, 0.8)
axs[0].set_ylabel('R_AA'); axs[2].legend(fontsize=6, ncol=2); plt.tight_layout()""")

md("""### In-jet p/pi (STAR selection, 2-5 GeV; returns enter as weighted tracks, never in the jet finding)""")

code("""rows = []
for lab, tag, ptag, *_ in SETS:
    if lab == 'HF vs PPHSE':
        continue
    c = J(f'{G}/ppi_{ptag}_excl.json')['configs']
    rows.append([lab] + [f"{c[k]['avg_yield']:.3f} ± {c[k]['avg_yield_err']:.3f}" for k in CFG] +
                [' '.join(f'{x:.3f}' for x in c['R0.3_c2.0']['ratio_jetpt'][:5])])
rows.append(['STAR Au+Au 0-10 %'] + [f"{a:.3f} ± {b:.3f}" for a, b in zip(STAR_PPI['AA'], STAR_PPI['AA_err'])] + [''])
pd.DataFrame(rows, columns=['set', 'R=0.2', 'R=0.3', 'R=0.4', 'R=0.3 vs jet pT 9-11 / 11-14 / 14-18 / 18-23 / 23-30'])""")

md("""### z_lead, strings, net charged, energy to and from the fluid, line fates, samples""")

code("""M = J(f'{MX}/metrics.json')['variants']; E = J(f'{MX}/extra_ER_excl.json')['sets']
rows = []
for v, lab in (('R', 'R'), ('RA2', 'R+A2'), ('RA2S2j', 'R+A2S2j')):
    m, e = M[v], E[v]; st = e['strings']
    rows.append([lab, f"{m['zlead_pt10']['mean'][0]:.3f}", f"{m['zlead_pt10']['gt06'][0]:.3f}", f"{st['median_all']:.2f}", f"{st['frac_lt3']:.2f}",
                 '{:.2f} [{:.2f}, {:.2f}]'.format(st['hardest_q'][1], st['hardest_q'][0], st['hardest_q'][2]),
                 f"{m['net_ch_all'][0]:.2f} ± {m['net_ch_all'][1]:.2f}", f"{m['net_ch_lt1.5'][0]:.2f}", f"{m['net_ch_1.5-3'][0]:.3f}", f"{m['net_ch_gt3'][0]:.3f}",
                 f"{m['exported_per_es'][0]:.2f}", f"{m['returned_over_requested'][0]:.3f}", f"{m['clipped_per_es'][0]:.0f}"])
pd.DataFrame(rows, columns=['set', '<z_lead>', 'P(z>0.6)', 'string mass median', 'frac < 3 GeV', 'hardest string [10, 90 %]',
                            'net ch |eta|<1', '< 1.5 GeV', '1.5-3', '> 3', 'partner E exported / es', 'returned / requested', 'cap hits'])""")

code("""rows = []
for v, lab in (('R', 'R'), ('RA2', 'R+A2'), ('RA2S2j', 'R+A2S2j'), ('HFR', 'HFR')):
    f = E[v]['fates']
    rows.append([lab] + [f"{f.get(k, float('nan')):.2f}" for k in ('removed', 'removed_GeV', 'medium_ends', 'beam_ends', 'open_ends', 'reconnected',
                                                                 'fakes', 'thermal_partners', 'thermal_partner_GeV', 'to_fallbacks', 'failed_samples')])
pd.DataFrame(rows, columns=['set', 'removed / ev', 'removed GeV', 'medium ends', 'beam ends', 'open ends', 'reconnected', 'fakes',
                            'thermal partners', 'partner GeV', 'medium ends to fallbacks', 'failed samples / file'])""")

code("""rows = []
for fn, names in (('ER', ('R', 'RA2', 'RA2S2j', 'HF', 'HFR')), ('C200', ('C200',)), ('H200R', ('Hybrid',)), ('HR', ('HR',))):
    X = J(f'{MX}/extra_{fn}_excl.json')['sets']
    for v in names:
        s = X[v]['samples']; w = X[v]['window_gt3_per_event']
        rows.append([v, s['n_es'], s['n_empty'], s['n_single'], ' '.join(f'{r:.2f}' for r in w['ratio'])])
pd.DataFrame(rows, columns=['set', 'event-samples', 'without hadrons', 'single hadron', 'net ch > 3 GeV |eta|<1 / p+p per window (7-9 ... 30-40)'])""")

md("""Empty samples in Hybrid, HR, HF and Colorless: 2669 events (4.8 %, all pTHat < 18 GeV) in which everything went to the
fluid (deposited energy 24 x pTHat against 15 x pTHat elsewhere); the iColored sets keep the beam remnants and always make
hadrons. The per-window ratio of R+A2S2j in 18-23 GeV (0.451 ± 0.005) settles the 4-seed difference (0.471 here, 0.439 on
the GB10) as sampling noise.""")

code("""fig, axs = plt.subplots(1, 2, figsize=(13, 3.8))
eb = np.array(J(f'{MX}/extra_ER_excl.json')['eta_edges']); ec = centers(eb)
for fn, names in (('ER', ('R', 'RA2', 'RA2S2j', 'HF')), ('C200', ('C200',)), ('H200R', ('Hybrid',))):
    X = J(f'{MX}/extra_{fn}_excl.json')['sets']
    for v in names:
        axs[0].plot(ec, np.array(X[v]['deta_all']['value']) / np.diff(eb), 'o-', ms=3, label=v)
        axs[1].plot(ec, np.array(X[v]['deta_gt3']['value']) / np.diff(eb), 'o-', ms=3, label=v)
axs[0].set_title('net charged dN/deta per event, all pT'); axs[1].set_title('net charged dN/deta per event, pT > 3 GeV')
for ax in axs:
    ax.set_xlabel('eta'); ax.axhline(0, color='gray', lw=0.5)
axs[0].legend(fontsize=7); plt.tight_layout()""")

# ------------------------------------------------------------------ 2
md("""## 2. The heavy end: the "no remnants" limit (IB, A2, AM2; Colorless 200 for scale)

*Labels (see "What the labels mean"): there are no remnants, and every line ending in the fluid gets a partner from the
medium. IB gives it the nearest thermal parton (about 1 GeV). A2 gives it a massive 2 GeV end at rest in the exit cell.
AM2 gives it the same 2 GeV end, massless and pointing against the parton.*

Remnant-free iColored with surface closure B (IB), with a borrowed thermal partner per medium end (A2: spectator 2 GeV;
AM2: massless), fast returns; against PPHSER, so these are the limit without the beam remnants on the Au+Au side.
Colorless 200 against PPHSC200 (its jets from the regeneration, with the p+p cache made after the weight fix).""")

code("""HS = [('IB', 'IB', 'IB', '#17becf', '-'), ('A2', 'A2', 'A2', '#d62728', '--'), ('AM2', 'AM2', 'AM2', '#e377c2', '--'),
      ('R+A2 (mixed)', 'RA2_ppER', 'RA2', '#d62728', '-'), ('Colorless 200', 'C200_ppC200', 'C200', '#1f77b4', '-')]
fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
raa_panel(axs[0], 'had_star', HS, 'charged hadrons'); raa_panel(axs[1], 'pion_star', HS, 'pions')
for lab, tag, _, col, st in HS:
    p = f'{HV}/jet_{tag}_excl.json' if os.path.exists(f'{HV}/jet_{tag}_excl.json') and tag != 'HD200' else f'{G}/jet_{tag}_excl.json'
    j = J(p); x = centers(j['edges']['R0.3']); o = j['obs']['R0.3_star']
    axs[2].errorbar(x, o['raa'], o['err'], fmt='o' + st, ms=3, color=col, label=lab)
s = j['star']['R0.3']; axs[2].errorbar([0.5 * (q['lo'] + q['hi']) for q in s], [q['value'] for q in s], fmt='*', color='k', ms=7, label='STAR')
axs[2].set_title('charged jets R = 0.3'); axs[2].set_ylim(0, 0.8); axs[2].set_xlabel('jet pT (GeV)'); axs[2].legend(fontsize=7)
plt.tight_layout()
HM = J(f'{HV}/metrics.json')['variants']; HSTR = J(f'{HV}/strings.json')
rows = []
for v in ('IB', 'A2', 'AM2'):
    m = HM[v]; st = HSTR[v]; c = J(f'{HV}/ppi_{v}_excl.json')['configs']
    rows.append([v] + [f"{c[k]['avg_yield']:.3f} ± {c[k]['avg_yield_err']:.3f}" for k in CFG] +
                [f"{m['zlead_pt10']['mean'][0]:.3f}", f"{st['median_all']:.2f}", f"{m['net_ch_gt3'][0]:.3f}", f"{m['gt3_over_pp'][0]:.3f}",
                 f"{m['exported_per_es'][0]:.2f}", f"{m['returned_over_requested'][0]:.3f}", f"{m['clipped_per_es'][0]:.0f}"])
c = J(f'{G}/ppi_C200_excl.json')['configs']
rows.append(['Colorless 200'] + [f"{c[k]['avg_yield']:.3f} ± {c[k]['avg_yield_err']:.3f}" for k in CFG] + [''] * 7)
pd.DataFrame(rows, columns=['set', 'p/pi R=0.2', 'R=0.3', 'R=0.4', '<z_lead>', 'string mass median', 'net ch > 3 GeV', '/ p+p',
                            'partner E / es', 'returned / requested', 'cap hits'])""")

# ------------------------------------------------------------------ 3
md("""## 3. Absolute Au+Au against data

Model yield = T_AA x d sigma (hard event + returns) / (2 pi pT dpT d eta), T_AA = <N_coll> / sigma_NN = 933.4 / 42 mb =
22.2 mb^-1 (our 0-4.7 fm sample). Data: STAR charged (h+ + h-)/2 |eta| < 0.5, the mean of 0-5 % and 5-10 % (ins619063;
0-5 % <N_bin> 1051 ± 71, 5-10 % not published, MC Glauber about 805); STAR pions = R_AA(0-12 %) x N_bin x measured NSD
p+p, N_bin not published, set to ours (933.4: the comparison is per binary collision); PHENIX pi0 0-10 % (ins778168 Fig.
1a, N_coll not given in the paper); STAR charged jets 0-10 %, leading track > 5 GeV (Table 1) and > 7 GeV (Table 3),
<T_AA> 22.8 ± 1.6 mb^-1. **Centrality**: the model is b < 4.7 fm (about 0-10 %); the STAR h data average 0-5 and 5-10 %,
the pions are 0-12 %. Model/data, the shape with the normalisation floated (model/data over its weighted mean in the
complete bins), and R_AA with the **measured** p+p where it exists (Au+Au model over T_AA x measured p+p). Shaded:
incomplete (the lowest or highest 7-40 window carries too much of the bin). No bulk: below about 4 GeV the model lacks the
soft part by construction.""")

code("""CM = J(f'{G}/abs_compare.json')['sets']
AS = [('IB', '#17becf', '-'), ('HF', '#7f7f7f', '-'), ('HR', '#2ca02c', '-'), ('Hybrid', '#ff7f0e', '-'), ('A2', '#d62728', '--'),
      ('RA2', '#d62728', '-'), ('R', '#9467bd', '-'), ('HFR', '#9467bd', ':'), ('C0', '#1f77b4', '--'), ('RA2S2j', '#8c564b', '-'),
      ('AM2', '#e377c2', '--'), ('C200', '#1f77b4', '-')]
OBS = [('h', 'STAR charged, 0-5/5-10 %'), ('pi', 'STAR pions, 0-12 % (per N_bin)'), ('pi0', 'PHENIX pi0, 0-10 %'),
       ('jet0.3_lead5', 'STAR ch. jets R=0.3, lead > 5'), ('jet0.3_lead7', 'STAR ch. jets R=0.3, lead > 7')]

def rows_of(s, k):
    r = CM[s][k]['rows']; x = np.array([0.5 * (q['lo'] + q['hi']) for q in r]); return r, x

def shade(ax, r, x):
    inc = np.array([not q['complete'] for q in r])
    for xi, q in zip(x[inc], np.array(r)[inc]):
        ax.axvspan(q['lo'], q['hi'], color='0.9', lw=0, zorder=0)

fig, axs = plt.subplots(3, len(OBS), figsize=(19, 10), sharex='col', gridspec_kw={'height_ratios': [2, 1, 1]})
for i, (k, t) in enumerate(OBS):
    r0, x0 = rows_of('C200', k); lo = 3.0 if not k.startswith('jet') else 8.0; m0 = x0 >= lo
    axs[0, i].errorbar(x0[m0], np.array([q['data'] for q in r0])[m0], np.array([q['data_err'] for q in r0])[m0], fmt='*', color='k', ms=7, label='data')
    for s, col, st in AS:
        r, x = rows_of(s, k); m = x >= lo
        axs[0, i].plot(x[m], np.array([q['model'] for q in r])[m], st, color=col, lw=1.2, label=s)
        axs[1, i].plot(x[m], np.array([q['ratio'] for q in r])[m], st, color=col, lw=1.2)
        axs[2, i].plot(x[m], np.array([q['shape'] for q in r])[m], st, color=col, lw=1.2)
    for ax in axs[:, i]:
        shade(ax, [q for q, mm in zip(r0, m0) if mm], x0[m0])
    axs[0, i].set_yscale('log'); axs[0, i].set_title(t, fontsize=9)
    axs[1, i].axhline(1, color='k', lw=0.5); axs[1, i].set_ylim(0, 7); axs[2, i].axhline(1, color='k', lw=0.5); axs[2, i].set_ylim(0, 2.5)
    axs[2, i].set_xlabel('pT (GeV)' if not k.startswith('jet') else 'jet pT (GeV)')
axs[0, 0].set_ylabel('yield'); axs[1, 0].set_ylabel('model / data'); axs[2, 0].set_ylabel('shape (norm. floated)')
axs[0, -1].legend(fontsize=7, ncol=2); plt.tight_layout()""")

md("""**Summary panel** (as pp_D): model/data averaged over the complete bins, and R_AA with the measured p+p.""")

code("""def wavg(r, key='ratio', ekey='ratio_err'):
    q = [x for x in r if x['complete'] and key in x and np.isfinite(x[key]) and x[ekey] > 0]
    if not q:
        return np.nan, np.nan
    w = np.array([1 / x[ekey] ** 2 for x in q]); v = np.array([x[key] for x in q])
    return (w * v).sum() / w.sum(), 1 / np.sqrt(w.sum())
KS = ['h', 'pi', 'pi0', 'jet0.2_lead5', 'jet0.3_lead5', 'jet0.4_lead5', 'jet0.2_lead7', 'jet0.3_lead7', 'jet0.4_lead7']
fig, axs = plt.subplots(1, 2, figsize=(17, 5), gridspec_kw={'width_ratios': [3, 1.3]})
for j, k in enumerate(KS):
    for i, (s, col, st) in enumerate(AS):
        v, e = wavg(CM[s][k]['rows'])
        axs[0].errorbar(j + (i - len(AS) / 2) * 0.06, v, e, fmt='o' if st == '-' else 's', color=col, mfc=col if st == '-' else 'none', ms=5, label=s if j == 0 else None)
axs[0].axhline(1, color='k', lw=0.5); axs[0].set_xticks(range(len(KS))); axs[0].set_xticklabels(KS, rotation=20); axs[0].set_ylabel('model / data (complete bins)')
axs[0].set_ylim(0, 6.5); axs[0].legend(fontsize=7, ncol=3)
for j, k in enumerate(('h', 'pi', 'pi0')):
    for i, (s, col, st) in enumerate(AS):
        v, e = wavg(CM[s][k]['rows'], 'raa_measured_pp', 'raa_measured_pp_err')
        axs[1].errorbar(j + (i - len(AS) / 2) * 0.06, v, e, fmt='o' if st == '-' else 's', color=col, mfc=col if st == '-' else 'none', ms=5)
axs[1].axhspan(0.17, 0.30, color='k', alpha=0.08); axs[1].set_xticks(range(3)); axs[1].set_xticklabels(['STAR h (9-10)', 'STAR pi', 'PHENIX pi0'])
axs[1].set_ylabel('R_AA with measured p+p (complete bins)'); axs[1].set_ylim(0, 1.6); axs[1].set_title('grey: measured R_AA range at 8-12 GeV', fontsize=8)
plt.tight_layout()
rows = []
for s, *_ in AS:
    rows.append([s] + [('{:.2f} ± {:.2f}'.format(*wavg(CM[s][k]['rows']))) for k in KS] +
                [('{:.2f} ± {:.2f}'.format(*wavg(CM[s][k]['rows'], 'raa_measured_pp', 'raa_measured_pp_err'))) for k in ('h', 'pi', 'pi0')])
pd.DataFrame(rows, columns=['set'] + [f'{k} model/data' for k in KS] + ['R_AA(meas. pp) h', 'pi', 'pi0'])""")

md("""Reading: the absolute model/data is the product of the p+p model/data (section 0; e.g. Colorless 200 about 0.9 for STAR
charged, 1.2 for pions) and the R_AA model/data. Colorless 200 is closest to the data in absolute terms (about 1.0-1.4), R+A2S2j
next (1.0-1.7); the sets with R_AA well above the data (IB, HR, Hybrid, HF) overshoot by 3-5. The STAR jet R_AA itself uses a
PYTHIA p+p reference (no measured p+p charged-jet spectrum): Table 10 equals the vector-figure R_AA to 0.001 and adds the 6-7
and 7-8 GeV bins.""")

# ------------------------------------------------------------------ 4
md("""## 4. Notes
- The 699 excluded events: `results/failed_events_common199.txt`; "all" variants of every number are in the same
  directories (`*_all.json`, results/mix/extra_*_all.json).
- The version of this notebook before the regeneration (old weights, PPHSE as the iColored reference, IB/IC, cut
  dependence, return-sample study): `stageB_v1.html`.
- Null tests (1 and 2 GeV cuts, 20 seeds): `results/null/` (null_net.py), reported separately.""")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("stageB.ipynb")
nbf.write(nb, out)
print("wrote", out)
