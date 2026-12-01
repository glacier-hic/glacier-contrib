#!/usr/bin/env python3
"""Builds wake_vs_standin.ipynb: the two-hydro medium response ("wake") against the
one-hydro deposition stand-in, from the RTX result files in data/ (models_p5.json,
models_cut2.json, models_pp.json). Run: python build_wake_vs_standin.py, then
jupyter nbconvert --to notebook --execute --inplace wake_vs_standin.ipynb."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md("""# Wake against stand-in: what the real medium response changes

Central Au+Au at 200 GeV, hard scatterings at 20 to 22 GeV, deposition cut 2 GeV, sampler fixed, junction fix off.
Model results from the RTX campaign `/data/AuAu-RHIC_phys/hybrid_thermal_return` (30 Nov 2026), not compared with data.

| Label | Chain | Events |
|---|---|---|
| **Two-hydro** (wake) | liquefier at 2 GeV, second MUSIC with the sources, medium response = iSS(with jet) - iSS(background), common seeds | 800 (8 seeds x 100, a new background every event) |
| **Stand-in** | one hydro; partons below 2 GeV in the exit cell's rest frame and all holes returned as thermal hadrons from the surface | 1120 (4 seeds x 280) |
| p+p | vacuum, same window, same hard-process settings as Au+Au | 20 000 |

**p+p reference, redone 30 Nov 2026, 15:48:** the p+p reference now has the hard-process settings of the Au+Au runs (PDF set 20, alpha_s 0.152; file `pp200_isr_rhictune.xml`). An earlier version of this notebook used a reference with Pythia's default PDF and coupling (set 13, 0.130). The change moves the p+p spectra by -3 % at 1 to 3 GeV and +3 to +12 % above 6 GeV, and the ratios of Au+Au to p+p above 3 GeV by 2 % at most (per bin 5 to 12 % lower at 6 to 20 GeV). The old reference is kept in the results folder as `models_pp_vacxml.*` and `models_z_vacxml.*`. Eleven p+p Hybrid hadrons (in 20,000 events) have a non-finite four-momentum and are left out.

Each chain is hadronized with **Hybrid** (solid lines, filled circles) and with **Colorless** (dashed lines, open squares) on its own partons.
The two chains are independent samples; errors are standard errors over events and are combined in quadrature in ratios.
**Net** means hadrons with weight +1 minus hadrons with weight -1. The weight marks hadrons that have to be subtracted (holes, borrowed thermal partners); it is not the electric charge.
All yields are net yields of electrically charged hadrons, both signs together, per event at |eta| < 1 unless stated.""")

code("""import json, numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
from IPython.display import Markdown, display
import os
RES = next(d for d in ('/data/AuAu-RHIC_phys/hybrid_thermal_return/results', 'data') if os.path.exists(d + '/models_p5.json'))   # the RTX results folder, or a copy next to the notebook
P5 = json.load(open(RES + '/models_p5.json')); C2 = json.load(open(RES + '/models_cut2.json')); PP = json.load(open(RES + '/models_pp.json'))
EVENTS = {**{n: P5['events'] for n in P5['variants']}, **{n: C2['events'] for n in C2['variants']}, **{n: PP['events'] for n in PP['variants']}}
V = {**P5['variants'], **C2['variants'], **PP['variants']}
ed = np.array(P5['pt_edges']); w = np.diff(ed); pc = 0.5 * (ed[1:] + ed[:-1])
BLUE, ORANGE, GREY, INK, MUTED, GRID = '#257de0', '#f47230', '#8a8a8a', '#191919', '#666666', '#e7e7e7'
STY = {  # chain -> colour, module -> line style and marker
    'P5H': dict(color=BLUE, ls='-', marker='o', mfc=BLUE, label='two-hydro, Hybrid'),
    'P5C': dict(color=BLUE, ls='--', marker='s', mfc='white', label='two-hydro, Colorless'),
    'B2':  dict(color=ORANGE, ls='-', marker='o', mfc=ORANGE, label='stand-in, Hybrid'),
    'D2':  dict(color=ORANGE, ls='--', marker='s', mfc='white', label='stand-in, Colorless'),
    'GH':  dict(color=GREY, ls='-', marker='o', mfc=GREY, label='p+p, Hybrid'),
    'GC':  dict(color=GREY, ls='--', marker='s', mfc='white', label='p+p, Colorless'),
}
mpl.rcParams.update({'figure.dpi': 110, 'font.size': 10, 'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': MUTED,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.titlecolor': INK, 'axes.titlesize': 10.5, 'axes.titleweight': 'bold',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
    'lines.linewidth': 1.8, 'lines.markersize': 4.5, 'legend.frameon': False, 'legend.fontsize': 8.5, 'axes.titlelocation': 'left'})
def g(name, key):
    a = np.array(V[name][key], float); return a[0], a[1]
def eb(ax, x, y, e, name, **kw):
    s = dict(STY[name]); s.update(kw)
    return ax.errorbar(x, y, e, capsize=0, elinewidth=1.0, markeredgewidth=1.0, markeredgecolor=s['color'], **s)
def ratio(a, ea, b, eb_):
    r = a / b; return r, np.abs(r) * np.sqrt((ea / a) ** 2 + (eb_ / b) ** 2)
def zero(ax): ax.axhline(0, color='#c2c2c2', lw=0.8, zorder=0)
def rebin(y, e, groups):
    return np.array([y[i:j].sum() for i, j in groups]), np.array([np.sqrt((e[i:j] ** 2).sum()) for i, j in groups])""")

md("""## 0. How each curve is constructed

Every curve is a **net** yield: hadrons counted with weight +1 minus hadrons counted with weight -1. The two chains build that net differently.

**Two-hydro chain ("wake")**

```
net  =  [ iSS(background + deposition)  -  iSS(background) ]   +   jet fragmentation   -   partner return
```

| Term | What it is | File of the RTX campaign | Class |
|---|---|---|---|
| iSS(background + deposition) | hadrons sampled from the freeze-out surface of the **second** hydro: the background restarted at tau = 0.86 fm/c with the liquefier's sources (absorbed partons below 2 GeV, all holes as negative sources, the missing momentum) | `*_hadrons_bulk_jet.h5`, weight + | 851 |
| iSS(background) | hadrons sampled from the surface of the **first** hydro, the same event without the jet | `*_hadrons_bulk_bg.h5`, weight - | -851 |
| jet fragmentation | Hybrid (or Colorless) on the partons that survive the liquefier, 2.9 per event | `*_hadrons_jet_frag.h5` | 811, 812, 821, 822 (Colorless: 0) |
| partner return | the thermal partons Hybrid borrowed from the background surface, given back as thermal hadrons from that surface; 3.7 per sample, 4.8 GeV; absent for Colorless | `*_return.npz` | -841 |

- The two surface samplings use **common seeds** and 20 oversamples per event, so the bulk cancels hadron by hadron wherever the two surfaces agree; the table below shows how large the two terms are and what is left.
- **No negative hadrons from holes.** The liquefier takes each hole when it is made, so holes act only through the second hydro.
- Hybrid samples its thermal partons from the first hydro (the background).

**Stand-in (one hydro)**

```
net  =  jet fragmentation   +   deposited partons, returned   -   holes, returned   -   partner return
```

| Term | What it is | Class |
|---|---|---|
| jet fragmentation | Hybrid (or Colorless) on the partons above the cut, about 5 per event | 811, 812, 821, 822 (Colorless: 0) |
| deposited, returned | positive partons below 2 GeV in the rest frame of the cell where they leave the fluid (134 per event, 174 GeV), given back as thermal hadrons from the surface near that cell | +843 |
| holes, returned | all LBT holes (95 per event, 120 GeV), removed as thermal hadrons from the surface | -842 |
| partner return | as above; 10.2 per sample, 18.3 GeV | -841 |

**Names used in this notebook**

- **Jet part**: the hadrons the hadronization module makes itself (for Hybrid the classes 811 shower-shower recombination, 812 shower-thermal recombination, 821 strings, 822 strings with thermal partners).
- **Medium part**: the net minus the jet part. Two-hydro: the hydro difference minus the partner return. Stand-in: deposited minus holes minus partners.
- **Wake** is used loosely for the whole hydro difference. It contains the excess that travels with the jet, the depletion behind it (the diffusion wake proper), and the response to the deposited soft partons.""")

code("""def col(name, key):
    return np.array(V[name][key], float)[0] if key in V[name] else np.zeros(len(pc))
lab = [f'{a:g}-{b:g}' for a, b in zip(ed[:-1], ed[1:])]
lab_bins = lab
def table(title, name, terms):
    hdr = '| pT bin [GeV] | ' + ' | '.join(t[0] for t in terms) + ' | sum | net in file |'
    out = [f'**{title}**', '', hdr, '|' + '---|' * (len(terms) + 3)]
    cols = [t[1] for t in terms]; tot = sum(cols); net = col(name, 'spec')
    for i in range(8):
        out.append(f'| {lab[i]} | ' + ' | '.join(f'{c[i]:+.2f}' for c in cols) + f' | {tot[i]:+.2f} | {net[i]:+.2f} |')
    out.append('| **all pT** | ' + ' | '.join(f'**{c.sum():+.2f}**' for c in cols) + f' | **{tot.sum():+.2f}** | **{net.sum():+.2f}** |')
    out.append(''); out.append(f'Closure: largest difference between the sum of the terms and the stored net in any bin is {np.abs(tot - net).max():.3f}.')
    display(Markdown('\\n'.join(out)))
jet = lambda n: sum(col(n, k) for k in ('cls811', 'cls812', 'cls821', 'cls822'))
table('Two-hydro chain with Hybrid: the terms per event, charged hadrons at |eta| < 1', 'P5H',
      [('iSS(bg + deposition)', col('P5H', 'cls851')), ('- iSS(bg)', col('P5H', 'cls-851')),
       ('hydro difference', col('P5H', 'cls851') + col('P5H', 'cls-851')), ('jet part', jet('P5H')), ('- partners', col('P5H', 'cls-841'))][0:2]
      + [('jet part', jet('P5H')), ('- partners', col('P5H', 'cls-841'))])
d = col('P5H', 'cls851') + col('P5H', 'cls-851')
display(Markdown(f"Of {col('P5H', 'cls851').sum():.0f} charged hadrons per event from each surface, {d.sum():.2f} are left in the difference: "
                 f"{100 * d.sum() / col('P5H', 'cls851').sum():.2f} % of the bulk."))
table('Stand-in with Hybrid: the terms per event', 'B2',
      [('+ deposited (843)', col('B2', 'cls843')), ('- holes (842)', col('B2', 'cls-842')), ('jet part', jet('B2')), ('- partners (841)', col('B2', 'cls-841'))])""")

md("""## 1. The headline numbers

The two chains agree on the total and on the hard part; they differ in where the soft and intermediate hadrons sit and in how many protons there are.""")

code("""def band(name, lo, hi, key='spec'):
    y, e = g(name, key); m = (ed[:-1] >= lo) & (ed[1:] <= hi); return y[m].sum(), np.sqrt((e[m] ** 2).sum())
rows = [('total', 0, 20), ('below 0.5 GeV', 0, 0.5), ('0.5 to 0.75 GeV', 0.5, 0.75), ('0.75 to 3 GeV', 0.75, 3), ('above 3 GeV', 3, 20)]
out = ['| net charged, &#124;eta&#124; < 1 | two-hydro, Hybrid | stand-in, Hybrid | ratio | two-hydro, Colorless | stand-in, Colorless | ratio |', '|---|---|---|---|---|---|---|']
for lab, lo, hi in rows:
    a, ea = band('P5H', lo, hi); b, eb_ = band('B2', lo, hi); c, ec = band('P5C', lo, hi); d, ed_ = band('D2', lo, hi)
    r1, e1 = ratio(a, ea, b, eb_); r2, e2 = ratio(c, ec, d, ed_)
    out.append(f'| {lab} | {a:.2f} ± {ea:.2f} | {b:.2f} ± {eb_:.2f} | **{r1:.2f} ± {e1:.2f}** | {c:.2f} ± {ec:.2f} | {d:.2f} ± {ed_:.2f} | **{r2:.2f} ± {e2:.2f}** |')
for lab, key in (('net p + pbar below 3 GeV', 'spec_p'), ('net pi+- below 3 GeV', 'spec_pi'), ('net K+- below 3 GeV', 'spec_K')):
    a, ea = band('P5H', 0, 3, key); b, eb_ = band('B2', 0, 3, key); c, ec = band('P5C', 0, 3, key); d, ed_ = band('D2', 0, 3, key)
    r1, e1 = ratio(a, ea, b, eb_); r2, e2 = ratio(c, ec, d, ed_)
    out.append(f'| {lab} | {a:.2f} ± {ea:.2f} | {b:.2f} ± {eb_:.2f} | **{r1:.2f} ± {e1:.2f}** | {c:.2f} ± {ec:.2f} | {d:.2f} ± {ed_:.2f} | **{r2:.2f} ± {e2:.2f}** |')
display(Markdown('\\n'.join(out)))""")

md("""## 2. Spectrum: the wake is harder

Left: the net spectrum on a log scale. Middle: the same below 3 GeV on a linear scale. Right: two-hydro divided by stand-in.
The ratio is below 1 under 0.5 GeV, crosses 1 near 0.6 GeV, reaches about 1.6 between 1 and 2 GeV and returns to 1 above 3 GeV.""")

code("""fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
for n in ('B2', 'D2', 'P5H', 'P5C'):
    y, e = g(n, 'spec'); eb(ax[0], pc, y / w, e / w, n); eb(ax[1], pc, y / w, e / w, n)
ax[0].set_yscale('log'); ax[0].set_xlim(0, 20); ax[0].set_title('Net charged spectrum'); ax[0].legend()
ax[1].set_xlim(0, 3); ax[1].set_ylim(0, 17); ax[1].set_title('The same below 3 GeV, linear')
for a in ax[:2]: a.set_xlabel('pT [GeV]'); a.set_ylabel('net dN/dpT per event [1/GeV]')
for num, den in (('P5H', 'B2'), ('P5C', 'D2')):
    a, ea = g(num, 'spec'); b, eb_ = g(den, 'spec'); r, er = ratio(a, ea, b, eb_)
    s = dict(STY[num]); s['label'] = 'Hybrid' if num == 'P5H' else 'Colorless'
    ax[2].errorbar(pc, r, er, capsize=0, elinewidth=1.0, markeredgecolor=s['color'], **s)
ax[2].axhline(1, color='#c2c2c2', lw=0.8, zorder=0); ax[2].set_xscale('log'); ax[2].set_ylim(0.3, 2.1)
ax[2].set_xlabel('pT [GeV]'); ax[2].set_ylabel('two-hydro / stand-in'); ax[2].set_title('Ratio two-hydro / stand-in'); ax[2].legend(title='hadronized with')
ax[2].annotate('softer part:\\nstand-in has more', (0.14, 0.52), fontsize=8.5, color=MUTED)
ax[2].annotate('wake pushes hadrons\\nto 0.75-3 GeV', (0.9, 1.85), fontsize=8.5, color=MUTED)
fig.tight_layout()""")

md("""## 3. Where the difference sits: the medium part, not the jet part

For the Hybrid variants the net is split into the hadrons Hybrid itself makes (recombination and strings) and the medium part.
In the two-hydro chain the medium part is the difference of the two hydros minus the returned partners; in the stand-in it is deposited minus holes minus partners.
The medium part is drawn as net minus Hybrid's own hadrons, with the error of the net.""")

code("""def split(name):
    y, e = g(name, 'spec'); own = sum(g(name, k)[0] for k in ('cls811', 'cls812', 'cls821', 'cls822'))
    return own, y - own, e
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3)); m = pc < 4.5
for n in ('B2', 'P5H'):
    own, med, e = split(n)
    ax[0].plot(pc[m], (own / w)[m], color=STY[n]['color'], marker='o', label=STY[n]['label'].split(',')[0])
    eb(ax[1], pc[m], (med / w)[m], (e / w)[m], n, label=STY[n]['label'].split(',')[0])
    tot = np.where(np.abs(own + med) > 0, own + med, np.nan)
    ax[2].plot(pc[m], (med / tot)[m], color=STY[n]['color'], marker='o', label=STY[n]['label'].split(',')[0])
ax[0].set_title("Hybrid's own hadrons (jet part)"); ax[1].set_title('Medium part'); ax[2].set_title('Share of the medium part in the net')
for a in ax: a.set_xlabel('pT [GeV]'); a.legend(); zero(a)
ax[0].set_ylabel('net dN/dpT per event [1/GeV]'); ax[1].set_ylabel('net dN/dpT per event [1/GeV]'); ax[2].set_ylabel('medium part / net'); ax[2].set_ylim(-0.05, 1.05)
fig.tight_layout()
own_p, med_p, _ = split('P5H'); own_b, med_b, _ = split('B2')
display(Markdown(f"Integrated: jet part {own_p.sum():.2f} (two-hydro) against {own_b.sum():.2f} (stand-in); medium part {med_p.sum():.2f} against {med_b.sum():.2f}. "
                 f"Hybrid receives 2.9 partons per event in the two-hydro chain and about 5 in the stand-in, and borrows {V['P5H']['partners_n'][0]:.1f} against {V['B2']['partners_n'][0]:.1f} thermal partners per sample."))""")

md("""## 4. Chemistry: the wake is proton-rich, for both modules

Net p/pi and K/pi in coarse pT bins (0-0.5, 0.5-1, 1-2, 2-4, above 4 GeV). The bottom row shows the net proton and pion yields per bin, so that a ratio is not read where the pion yield is small.
The two-hydro chain has two to four times the stand-in's p/pi between 1 and 4 GeV. Colorless shows it as much as Hybrid, so it comes from the fluid's response and not from recombination.""")

code("""G = [(0, 2), (2, 4), (4, 6), (6, 8), (8, 12)]; xc = np.array([0.25, 0.75, 1.5, 3.0, 6.0]); xl = ['0-0.5', '0.5-1', '1-2', '2-4', '>4']
fig, ax = plt.subplots(2, 2, figsize=(12.5, 7.6)); off = {'P5H': -0.09, 'P5C': -0.03, 'B2': 0.03, 'D2': 0.09, 'GH': 0.15, 'GC': 0.21}
xi = np.arange(5)
for n in ('GH', 'GC', 'B2', 'D2', 'P5H', 'P5C'):
    p, ep = rebin(*g(n, 'spec_p'), G); pi, epi = rebin(*g(n, 'spec_pi'), G); k, ek = rebin(*g(n, 'spec_K'), G)
    ok = pi > 5 * epi
    r, er = ratio(p, ep, pi, epi); eb(ax[0, 0], (xi + off[n])[ok], r[ok], er[ok], n)
    r, er = ratio(k, ek, pi, epi); eb(ax[0, 1], (xi + off[n])[ok], r[ok], er[ok], n)
    if n in ('B2', 'D2', 'P5H', 'P5C'):
        eb(ax[1, 0], xi + off[n], p, ep, n); eb(ax[1, 1], xi + off[n], pi, epi, n)
ax[0, 0].set_title('net (p + pbar) / (pi+ + pi-)'); ax[0, 1].set_title('net (K+ + K-) / (pi+ + pi-)')
ax[1, 0].set_title('net p + pbar per event and bin'); ax[1, 1].set_title('net pi+- per event and bin')
for a in ax.ravel(): a.set_xticks(xi); a.set_xticklabels(xl); a.set_xlabel('pT bin [GeV]'); zero(a)
ax[0, 0].set_ylim(-0.02, 0.3); ax[0, 1].set_ylim(-0.02, 0.45); ax[0, 0].legend(ncol=2); ax[1, 0].legend()
ax[0, 0].set_ylabel('ratio'); ax[1, 0].set_ylabel('hadrons per event')
fig.tight_layout()""")

md("""## 5. Angular shape around the jet

Net charged yield against the azimuthal distance to the leading parton jet (top, |eta| < 1) and against the pseudorapidity distance (bottom, all eta), in three pT bands.

**Jet axis and normalisation.** The axis is the leading anti-kT (R = 0.4) parton jet. For the stand-in it is found on the full shower before deposition; for the two-hydro chain on the shower as the liquefier cut it, including the absorbed partons. About 87 % of the stand-in events and 84 % of the two-hydro events have such a jet (table below); the curves are per event **with** an axis. An earlier version of the result files took the axis from each variant's own leftover partons and lost a third of the two-hydro events; that is corrected here.""")

code("""dphi_ed = np.array(P5['dphi_edges']); dphi_w = np.diff(dphi_ed); dphi_c = 0.5 * (dphi_ed[1:] + dphi_ed[:-1])
deta_ed = np.array(P5['deta_edges']); deta_w = np.diff(deta_ed); deta_c = 0.5 * (deta_ed[1:] + deta_ed[:-1])
BANDS = [('pT below 0.5 GeV', 0, 0.5), ('0.5 to 1.5 GeV', 0.5, 1.5), ('above 1.5 GeV', 1.5, 20)]
def axis_fraction(n):
    if 'events_with_axis' in V[n]: return V[n]['events_with_axis'] / EVENTS[n], f"{V[n]['events_with_axis']} of {EVENTS[n]}"
    y = g(n, 'dphi')[0]; f = y.sum() / g(n, 'spec')[0].sum(); return f, f'{f:.2f} (from the histogram, not stored)'
cov = ['| variant | events with a jet axis | 0.5-1.5 GeV: near | around 90 deg | away | below 0.5 GeV: near | around 90 deg | away |',
       '|---|---|---|---|---|---|---|---|']
RNG = {'near': slice(0, 2), 'mid': slice(6, 9), 'away': slice(14, 16)}   # 0-0.39, 1.18-1.77, 2.75-3.14 rad
fig, ax = plt.subplots(2, 3, figsize=(15, 7.8))
for n in ('GH', 'B2', 'D2', 'P5H', 'P5C'):
    y, e = g(n, 'dphi'); z, ez = g(n, 'deta'); f, ftxt = axis_fraction(n)
    for i, (lab, lo, hi) in enumerate(BANDS):
        if n == 'GH' and i < 2: continue        # the vacuum jet is shown only where it is the natural reference
        kw = dict(lw=1.2, markersize=0) if n == 'GH' else {}
        eb(ax[0, i], dphi_c, y[i] / dphi_w / f, e[i] / dphi_w / f, n, **kw)
        eb(ax[1, i], deta_c, z[i] / deta_w / f, ez[i] / deta_w / f, n, **kw)
        ax[0, i].set_title(lab + ': against delta-phi'); ax[1, i].set_title(lab + ': against delta-eta')
    pr = lambda i, r: f'{y[i][RNG[r]].sum() / dphi_w[RNG[r]].sum() / f:.2f} ± {np.sqrt((e[i][RNG[r]] ** 2).sum()) / dphi_w[RNG[r]].sum() / f:.2f}'
    cov.append(f'| {STY[n]["label"]} | {ftxt} | ' + ' | '.join(pr(1, r) for r in ('near', 'mid', 'away')) + ' | ' + ' | '.join(pr(0, r) for r in ('near', 'mid', 'away')) + ' |')
for a in ax[0]: a.set_xlabel('|delta phi| to the leading parton jet'); a.set_ylabel('net dN/d(delta phi) per event with an axis [1/rad]'); zero(a)
for a in ax[1]: a.set_xlabel('eta - eta_jet'); a.set_ylabel('net dN/d(delta eta) per event with an axis'); zero(a); a.set_xlim(-3, 3)
ax[0, 2].legend(loc='upper center'); fig.tight_layout()
display(Markdown('Net dN/d(delta phi) per radian and per event with an axis, averaged over 0-0.39 rad (near), 1.18-1.77 rad (around 90 degrees) and 2.75-3.14 rad (away):\\n\\n' + '\\n'.join(cov)))""")

md("""What the shapes show (ranges as in the table):

- **Below 0.5 GeV** the stand-in is about 40 % higher on the near side and about twice as high around 90 degrees (1.6 against 0.7 per radian); on the away side the two agree. In delta-eta its soft yield around the jet is about 1.5 times the two-hydro one.
- **0.5 to 1.5 GeV** the two-hydro response is more strongly correlated with the dijet: about 40 % more yield on the near side and 70 % more on the away side, and around 90 degrees about a third of the stand-in's level (0.3 against 0.9 per radian).
- **Above 1.5 GeV** both show the jet itself. The two-hydro chain is about 20 % higher on the near side and 30 % higher on the away side, in line with its larger yield between 1.5 and 3 GeV. The thin grey line is the p+p jet with Hybrid.""")

md("""## 6. Suppression and enhancement relative to p+p

The p+p reference has the same hard-process settings as the Au+Au runs (redone 30 Nov, see the top).

Net Au+Au yield divided by the p+p yield of the same module in the same window, per event. This is one window of hard scatterings, not an R_AA.
Both chains give the same suppression above 3 GeV (0.54 with Hybrid, 0.48 to 0.52 with Colorless). Below that the two-hydro chain has its enhancement at 0.75 to 2 GeV, the stand-in below 0.5 GeV.""")

code("""fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.3))
for n, ref in (('B2', 'GH'), ('D2', 'GC'), ('P5H', 'GH'), ('P5C', 'GC')):
    a, ea = g(n, 'spec'); b, eb_ = g(ref, 'spec'); r, er = ratio(a, ea, b, eb_)
    eb(ax[0], pc, r, er, n)
    p, ep = g(n, 'spec_p'); q, eq = g(ref, 'spec_p'); pg, epg = rebin(p, ep, G); qg, eqg = rebin(q, eq, G); r, er = ratio(pg, epg, qg, eqg)
    eb(ax[1], xi + off[n], r, er, n)
ax[0].axhline(1, color='#c2c2c2', lw=0.8, zorder=0); ax[0].set_xscale('log'); ax[0].set_xlabel('pT [GeV]'); ax[0].set_ylabel('Au+Au net / p+p, per event')
ax[0].set_title('Charged hadrons'); ax[0].legend(); ax[0].set_ylim(0, 2.0)
ax[1].axhline(1, color='#c2c2c2', lw=0.8, zorder=0); ax[1].set_xticks(xi); ax[1].set_xticklabels(xl); ax[1].set_xlabel('pT bin [GeV]')
ax[1].set_title('Protons and antiprotons'); ax[1].set_ylabel('Au+Au net / p+p, per event'); ax[1].set_ylim(0, 4.5)
fig.tight_layout()""")

md("""## 7. Hybrid against Colorless within each chain

Colorless minus Hybrid on the same partons (paired within a chain, so the medium part cancels). The module difference is small against the difference between the chains below 3 GeV, but it is not zero: Colorless gives more soft hadrons and fewer above 3 GeV.""")

code("""fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.1))
for num, den, cc, ll in (('P5C', 'P5H', BLUE, 'two-hydro'), ('D2', 'B2', ORANGE, 'stand-in')):
    a, ea = g(num, 'spec'); b, eb_ = g(den, 'spec')
    ax[0].plot(pc, (a - b) / w, color=cc, marker='o', label=ll)
    r = a / b; ax[1].plot(pc, r, color=cc, marker='o', label=ll)
zero(ax[0]); ax[0].set_xlim(0, 6); ax[0].set_xlabel('pT [GeV]'); ax[0].set_ylabel('Colorless - Hybrid, dN/dpT [1/GeV]'); ax[0].set_title('Difference (errors not shown: the two share events)'); ax[0].legend()
ax[1].axhline(1, color='#c2c2c2', lw=0.8, zorder=0); ax[1].set_xscale('log'); ax[1].set_ylim(0.6, 1.5); ax[1].set_xlabel('pT [GeV]'); ax[1].set_ylabel('Colorless / Hybrid'); ax[1].set_title('Ratio'); ax[1].legend()
fig.tight_layout()
t = ['| | two-hydro | stand-in |', '|---|---|---|']
for lab, lo, hi in (('Colorless - Hybrid, total', 0, 20), ('below 1.5 GeV', 0, 1.5), ('above 3 GeV', 3, 20)):
    t.append(f"| {lab} | {band('P5C', lo, hi)[0] - band('P5H', lo, hi)[0]:+.2f} | {band('D2', lo, hi)[0] - band('B2', lo, hi)[0]:+.2f} |")
t.append(f"| Colorless / Hybrid above 3 GeV | {band('P5C', 3, 20)[0] / band('P5H', 3, 20)[0]:.2f} | {band('D2', 3, 20)[0] / band('B2', 3, 20)[0]:.2f} |")
display(Markdown('\\n'.join(t)))""")

md("""## 7b. Hybrid over Colorless at high pT, with hadronization energy 0

The ratio Hybrid / Colorless on the same partons, in vacuum and in both chains. With hard scatterings fixed at 20 to 22 GeV, a hadron above about 8 GeV carries most of its parton's momentum, so the high-pT end of this ratio is the leading-fragment region.
Hybrid is harder than Colorless already in p+p, by up to about 45 % at 12 to 20 GeV; the stand-in follows the vacuum ratio and the two-hydro chain lies a little above it.
This holds for hadronization energy 0 in vacuum. With the standard p+p setting of 200 GeV the vacuum difference largely goes away (section 7d), and what remains in Au+Au is mostly a medium property of Hybrid.""")

code("""fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.2)); m = pc > 1.4
t = ['| pT bin [GeV] | p+p | stand-in | two-hydro |', '|---|---|---|---|']; cols = {}
for num, den, cc, ll, dx in (('GH', 'GC', GREY, 'p+p (vacuum)', 0.97), ('B2', 'D2', ORANGE, 'stand-in', 1.0), ('P5H', 'P5C', BLUE, 'two-hydro', 1.03)):
    a, ea = g(num, 'spec'); b, eb_ = g(den, 'spec'); r, er = ratio(a, ea, b, eb_); cols[ll] = (r, er, a, b)
    ax[0].errorbar(pc[m] * dx, r[m], er[m], color=cc, marker='o', mfc=cc, markeredgecolor=cc, capsize=0, elinewidth=1.0, label=ll)
ax[0].axhline(1, color='#c2c2c2', lw=0.8, zorder=0); ax[0].set_xscale('log'); ax[0].set_ylim(0.6, 2.1)
ax[0].set_xlabel('pT [GeV]'); ax[0].set_ylabel('Hybrid / Colorless'); ax[0].set_title('Hybrid / Colorless, net charged'); ax[0].legend()
for i in range(7, 12):
    t.append(f'| {lab_bins[i]} | ' + ' | '.join(f'{cols[k][0][i]:.2f} ± {cols[k][1][i]:.2f}' for k in cols) + ' |')
t.append('| **all above 3 GeV** | ' + ' | '.join(f'**{cols[k][2][7:].sum() / cols[k][3][7:].sum():.2f}**' for k in cols) + ' |')
names = {'cls811': 'recombination of shower partons (811)', 'cls812': 'recombination with a thermal parton (812)', 'cls821': 'string (821)', 'cls822': 'string with a thermal partner (822)'}
bottom = np.zeros(3); xs = np.arange(3); shades = ['#6a4ce2', '#f2a600', '#b8b8b8', '#00b894']   # recombination violet / yellow, plain string neutral grey, string with partner aqua
for (k, nm), sh in zip(names.items(), shades):
    v = np.array([col(n, k)[7:].sum() / col(n, 'spec')[7:].sum() for n in ('GH', 'B2', 'P5H')])
    ax[1].bar(xs, v, 0.55, bottom=bottom, color=sh, edgecolor='white', linewidth=2, label=nm); bottom += v
ax[1].set_xticks(xs); ax[1].set_xticklabels(['p+p', 'stand-in', 'two-hydro']); ax[1].set_ylim(0, 1.3); ax[1].set_ylabel('share of the hadrons above 3 GeV')
ax[1].set_title("Hybrid's hadrons above 3 GeV by origin"); ax[1].legend(loc='upper center', ncol=1, fontsize=8); ax[1].grid(axis='x', visible=False); ax[1].set_axisbelow(True)
fig.tight_layout(); display(Markdown('Hybrid / Colorless per pT bin:\\n\\n' + '\\n'.join(t)))""")

md("""- In vacuum Hybrid's hard hadrons are almost all plain string hadrons; in the medium three quarters come from strings closed with a thermal partner and about a fifth from recombination of shower partons. The few per cent missing from the two-hydro bar are the medium part above 3 GeV.
- For a ratio to p+p the vacuum part of the difference cancels, since each module is divided by its own p+p: above 3 GeV that ratio is 0.54 (Hybrid) against 0.48 (Colorless) in the two-hydro chain and 0.54 against 0.52 in the stand-in.
- The direct test of the cause follows in section 7c.""")

md("""## 7c. Direct test: the momentum fraction of the leading hadron

For every event the **leading parton** is the highest-pT positive parton in the list the module was given (after deposition or after the liquefier). Its **leading hadron** is the highest-pT charged hadron of the jet part within delta-R < 0.4 of it, and z_lead = pT(hadron) / pT(parton). The medium part does not enter. Hybrid and Colorless run on the same partons, so each pair differs only in the hadronization.
Top: the distribution of z_lead for partons above 10 GeV. Bottom: Hybrid's distribution split by the origin of the leading hadron, with Colorless as the dashed reference.""")

code("""Z = json.load(open(RES + '/models_z.json')); ze = np.array(Z['z_edges']); zc = 0.5 * (ze[1:] + ze[:-1])
PAIRS = [('pp', 'GH', 'GC', GREY, 'p+p (vacuum)'), ('cut2', 'B2', 'D2', ORANGE, 'stand-in, cut 2 GeV'), ('p5', 'P5H', 'P5C', BLUE, 'two-hydro')]
def zz(pair, name, sel, key, nreb):
    a = np.array(Z['pairs'][pair][name][sel][key], float)
    y = a[0].reshape(-1, nreb).mean(axis=1); e = np.sqrt((a[1].reshape(-1, nreb) ** 2).sum(axis=1)) / nreb
    return zc.reshape(-1, nreb).mean(axis=1), y, e
CLS = [('zlead_822', '#00b894', 'string with a thermal partner (822)'), ('zlead_821', '#8a8a8a', 'plain string (821)'), ('zlead_811', '#6a4ce2', 'recombination of shower partons (811)')]
fig, ax = plt.subplots(2, 3, figsize=(15, 8.2), sharey='row')
for j, (pair, H, C, cc, title) in enumerate(PAIRS):
    nreb = 1 if pair == 'pp' else 2; n = Z['pairs'][pair][H]['pt10']['n_partons']
    x, y, e = zz(pair, H, 'pt10', 'zlead', nreb); ax[0, j].errorbar(x, y, e, color=cc, ls='-', marker='o', mfc=cc, markeredgecolor=cc, capsize=0, elinewidth=1.0, label='Hybrid')
    x, y, e = zz(pair, C, 'pt10', 'zlead', nreb); ax[0, j].errorbar(x, y, e, color=cc, ls='--', marker='s', mfc='white', markeredgecolor=cc, capsize=0, elinewidth=1.0, label='Colorless')
    ax[0, j].set_title(f'{title}: {n} leading partons above 10 GeV'); ax[0, j].legend(); ax[0, j].axvline(0.6, color='#c2c2c2', lw=0.8, ls=':')
    for key, col_, lab_ in CLS:
        x, y, e = zz(pair, H, 'pt10', key, nreb)
        if y.sum() > 0: ax[1, j].plot(x, y, color=col_, marker='o', markersize=3.5, label=lab_)
    x, y, e = zz(pair, C, 'pt10', 'zlead', nreb); ax[1, j].plot(x, y, color=INK, ls='--', lw=1.2, label='Colorless, all')
    ax[1, j].set_title("Hybrid's leading hadron by origin"); ax[1, j].legend(fontsize=8)
    for a in ax[:, j]: a.set_xlim(0, 1.2); a.set_xlabel('z_lead = pT(leading hadron) / pT(leading parton)')
ax[0, 0].set_ylabel('(1/N_parton) dN/dz_lead'); ax[1, 0].set_ylabel('(1/N_parton) dN/dz_lead'); ax[0, 0].annotate('z = 0.6', (0.62, 0.05), fontsize=8, color=MUTED)
fig.tight_layout()
t = ['| leading partons | pair | n | mean z_lead, Hybrid | Colorless | P(z_lead > 0.6), Hybrid | Colorless | ratio | pT in the cone / parton pT, Hybrid | Colorless |', '|---|---|---|---|---|---|---|---|---|---|']
f2 = lambda v: f'{v[0]:.3f} ± {v[1]:.3f}'
for sel, sl in (('pt10', 'above 10 GeV'), ('pt5_10', '5 to 10 GeV')):
    for pair, H, C, cc, title in PAIRS:
        h, c = Z['pairs'][pair][H][sel], Z['pairs'][pair][C][sel]; r, er = ratio(h['zlead_gt06'][0], h['zlead_gt06'][1], c['zlead_gt06'][0], c['zlead_gt06'][1])
        t.append(f"| {sl} | {title} | {h['n_partons']} | {f2(h['zlead_mean'])} | {f2(c['zlead_mean'])} | {f2(h['zlead_gt06'])} | {f2(c['zlead_gt06'])} | **{r:.2f} ± {er:.2f}** | {f2(h['fcone'])} | {f2(c['fcone'])} |")
display(Markdown('\\n'.join(t)))""")

md("""What the test shows:

- **The difference is in the leading hadron.** With Hybrid the leading hadron takes a larger share of its parton's momentum: the probability of z_lead above 0.6 is about 1.4 times that of Colorless in vacuum and about 1.6 to 1.7 times in the medium (partons above 10 GeV).
- **The momentum kept in the cone differs much less:** 2 % in vacuum and 5 to 11 % in the medium. Hybrid does not create momentum; it shares the parton's momentum among fewer, harder hadrons.
- **In the medium the effect is carried by strings closed with a thermal partner** (80 to 90 % of Hybrid's leading hadrons). Such a string is short and light, so its first hadron keeps most of the parton's momentum. Colorless pairs the few surviving partons with each other, which gives longer strings, a softer leading hadron and more soft hadrons.
- **In vacuum the same tendency exists without thermal partons:** Hybrid's own string building gives a harder leading hadron than Colorless's pairing.

**The strings behind Hybrid's hard hadrons** (string diagnostic on one stand-in seed, 280 events, cut 2 GeV; 678 hadrons above 3 GeV at |eta| < 1, of them 297 above 5 GeV):

| | hadrons above 3 GeV | above 5 GeV |
|---|---|---|
| partons in the string, median (1 / 2 / 3 / 4 partons: 107 / 441 / 121 / 8) | 2 | 2 |
| strings holding a thermal partner | 81 % | 82 % |
| strings holding a fake parton | 0 | 0 |
| string invariant mass, median (quartiles 1.37 and 3.59 GeV) | 2.45 GeV | 2.81 GeV |
| hadron pT / pT of the string's hardest parton, median | 0.56 | 0.64 |

So a hard hadron from Hybrid in the medium is typically the leading parton plus one soft thermal parton in a string of about 2.5 GeV, and it keeps more than half of the parton's pT. Colorless builds its strings inside the module and stores only the hadrons, so its strings could not be inspected; its string and remnant counts in section 7d are reconstructed from its algorithm.""")

md("""## 7d. What the strings end on: hadronization energy 0 against 200 GeV

All results above use `eCMforHadronization` 0 and no beam remnants, in Au+Au and in the p+p reference alike. An open colour line then ends on a fake parton **at rest**. The standard p+p setting is 200 GeV: fake or remnant partons at pz = ±33 GeV (eCM/6), or the real beam remnants.
Here the same partons are hadronized again with 200 GeV: p+p with Hybrid (fake partons at ±33 GeV, and separately with the real beam remnants) and with Colorless, and the Au+Au partons with Colorless. Hybrid in Au+Au closes its strings on thermal partners and uses no fake partons, so the setting should not matter there; one stand-in seed was rerun with 200 GeV to check this (last table of this section).""")

code("""E = json.load(open(RES + '/models_ecm.json'))
t = ['| Hybrid | fake partons per event | of them at pz = ±eCM/6 | beam remnants per event |', '|---|---|---|---|']
for k, v in E['hybrid'].items(): t.append(f"| {k} | {v['fakes']:.2f} | {v['fakes_at_beam_pz']:.2f} | {v['beam_remnants']:.2f} |")
t += ['', '| Colorless (same for 0 and 200 GeV) | strings per event | remnant partons per event |', '|---|---|---|']
for k, v in E['colorless'].items(): t.append(f"| {k} | {v['strings']:.2f} | {v['remnant_partons']:.2f} |")
display(Markdown('\\n'.join(t)))
fig, ax = plt.subplots(1, 2, figsize=(13, 4.3)); m = pc > 1.4
def hc(H, C): a, ea = g(H, 'spec'); b, eb_ = g(C, 'spec'); return ratio(a, ea, b, eb_)
for H, C, cc, ls, mfc, ll, dx in (('GH', 'GC', GREY, '-', GREY, 'p+p, 0 GeV', 0.97), ('GH200R', 'GC200', INK, ':', 'white', 'p+p, 200 GeV (beam remnants)', 1.0),
                                  ('B2', 'D2', ORANGE, '-', ORANGE, 'stand-in, 0 GeV', 0.985), ('B2', 'D2_200', ORANGE, ':', 'white', 'stand-in, Colorless at 200 GeV', 1.015),
                                  ('P5H', 'P5C', BLUE, '-', BLUE, 'two-hydro, 0 GeV', 1.03), ('P5H', 'P5C_200', BLUE, ':', 'white', 'two-hydro, Colorless at 200 GeV', 1.045)):
    r, er = hc(H, C); ax[0].errorbar(pc[m] * dx, r[m], er[m], color=cc, ls=ls, marker='o', mfc=mfc, markeredgecolor=cc, capsize=0, elinewidth=0.9, label=ll)
ax[0].axhline(1, color='#c2c2c2', lw=0.8, zorder=0); ax[0].set_xscale('log'); ax[0].set_ylim(0.6, 3.0); ax[0].set_xlabel('pT [GeV]'); ax[0].set_ylabel('Hybrid / Colorless')
ax[0].set_title('Hybrid / Colorless under the two settings'); ax[0].legend(fontsize=8, loc='upper left')
for num, den, cc, ls, mk, mfc, ll in (('GH200R', 'GH', GREY, '-', 'o', GREY, 'Hybrid, p+p'), ('GC200', 'GC', GREY, '--', 's', 'white', 'Colorless, p+p'),
                                      ('D2_200', 'D2', ORANGE, '--', 's', 'white', 'Colorless, stand-in'), ('P5C_200', 'P5C', BLUE, '--', 's', 'white', 'Colorless, two-hydro')):
    a, ea = g(num, 'spec'); b, eb_ = g(den, 'spec'); r = a / b
    ax[1].plot(pc, r, color=cc, ls=ls, marker=mk, mfc=mfc, markeredgecolor=cc, label=ll)
ax[1].axhline(1, color='#c2c2c2', lw=0.8, zorder=0); ax[1].set_xscale('log'); ax[1].set_ylim(0.6, 1.25); ax[1].set_xlabel('pT [GeV]'); ax[1].set_ylabel('yield at 200 GeV / yield at 0 GeV')
ax[1].set_title('What the setting does to each module (same partons)'); ax[1].legend(fontsize=8.5)
fig.tight_layout()
hi3 = lambda n: col(n, 'spec')[7:].sum()
zp = lambda pair, n: Z['pairs'][pair][n]['pt10']['zlead_gt06'][0]
t = ['| | 0 GeV | 200 GeV | change |', '|---|---|---|---|']
rows = [('Hybrid, p+p: yield above 3 GeV', hi3('GH'), hi3('GH200R')), ('Colorless, p+p: yield above 3 GeV', hi3('GC'), hi3('GC200')),
        ('Colorless, stand-in: yield above 3 GeV', hi3('D2'), hi3('D2_200')), ('Colorless, two-hydro: yield above 3 GeV', hi3('P5C'), hi3('P5C_200')),
        ('Hybrid, p+p: P(z_lead > 0.6)', zp('pp', 'GH'), zp('pp200R', 'GH200R')), ('Colorless, p+p: P(z_lead > 0.6)', zp('pp', 'GC'), zp('pp200R', 'GC200')),
        ('Colorless, stand-in: P(z_lead > 0.6)', zp('cut2', 'D2'), zp('cut2_200', 'D2_200')), ('Colorless, two-hydro: P(z_lead > 0.6)', zp('p5', 'P5C'), zp('p5_200', 'P5C_200')),
        ('**Ratio to p+p above 3 GeV**, Hybrid, stand-in (Au+Au side unchanged)', hi3('B2') / hi3('GH'), hi3('B2') / hi3('GH200R')),
        ('Ratio to p+p above 3 GeV, Hybrid, two-hydro (Au+Au side unchanged)', hi3('P5H') / hi3('GH'), hi3('P5H') / hi3('GH200R')),
        ('Ratio to p+p above 3 GeV, Colorless, stand-in', hi3('D2') / hi3('GC'), hi3('D2_200') / hi3('GC200')),
        ('Ratio to p+p above 3 GeV, Colorless, two-hydro', hi3('P5C') / hi3('GC'), hi3('P5C_200') / hi3('GC200'))]
for lab_, a, b in rows: t.append(f'| {lab_} | {a:.3f} | {b:.3f} | {100 * (b / a - 1):+.0f} % |')
display(Markdown('\\n'.join(t)))""")

md("""What this shows:

- **In vacuum the high-z difference between the modules shrinks with beam ends,** and it is Hybrid that moves: at 12 to 20 GeV its yield drops by about 15 % and the ratio to Colorless goes from 1.43 to 1.23. Colorless in p+p hardly changes, because it adds a remnant parton in only 0.3 of the events. Fake partons at ±33 GeV and the real beam remnants give the same result for Hybrid within a few per cent.
- **In Au+Au the setting moves Colorless,** which needs a remnant parton in 0.7 to 0.8 of the events: its yield above 3 GeV drops by 4 to 8 %, and by a quarter to a third at 12 to 20 GeV. Hybrid in the medium has no fake partons to move.
- **The ratio to p+p above 3 GeV changes by a few per cent either way:** Hybrid +3 % (its p+p reference gets softer), Colorless -3 to -7 %. With 200 GeV the modules differ by 0.55 against 0.46 to 0.48, with 0 GeV by 0.54 against 0.48 to 0.52.
- **So the difference is mostly a medium property of Hybrid, not a vacuum property of the modules.** In vacuum with beam ends the yields above 3 GeV agree within 2 % and the leading-hadron ratio P(z_lead > 0.6) is 1.20 +- 0.03. In the medium it is 1.6 to 1.7 against Colorless at 0 GeV and about 2.0 against Colorless at 200 GeV. What looked like a vacuum property in section 7b was largely the choice to hadronize p+p without beam ends. The medium part is carried by Hybrid's short strings closed on a thermal partner (section 7c).""")

code("""t = ['| stand-in, cut 2 GeV, seed 967001 only (161 leading partons above 10 GeV) | 0 GeV | 200 GeV |', '|---|---|---|']
a, b = Z['pairs']['cut2_s1'], Z['pairs']['cut2_200H_s1']
f3 = lambda v: f"{v['pt10']['zlead_gt06'][0]:.3f} ± {v['pt10']['zlead_gt06'][1]:.3f}"
t.append(f"| Hybrid in the medium: P(z_lead > 0.6) | {f3(a[a['hybrid']])} | {f3(b[b['hybrid']])} |")
t.append(f"| Colorless in the medium: P(z_lead > 0.6) | {f3(a[a['colorless']])} | {f3(b[b['colorless']])} |")
t.append('| Hybrid in the medium: fake partons per event | 0 | 0 |')
t.append('| Hybrid in the medium: jet-part charged hadrons per sample at mid-rapidity, all pT / above 3 GeV | 7.77 / 1.066 | 7.76 / 1.089 |')
display(Markdown('\\n'.join(t)))""")

md("""**Hybrid in the medium does not depend on the setting.** It adds no fake partons at either value, and none of its 980 strings contains one; the yields and the leading-hadron momentum fraction agree within the statistics of one seed. Only Colorless moves in Au+Au.""")

md("""## 8. Balance

| | two-hydro, Hybrid | stand-in, Hybrid |
|---|---|---|
| absorbed or deposited per event | 33 partons, 80 GeV (liquefier, at every step) | 134 partons, 174 GeV (once, at the exit cell), plus 95 holes with 120 GeV |
| partons left for Hybrid per event | 2.9 | about 5 |

The two "deposited" numbers measure different things: a parton the liquefier absorbs early never makes the recoils that the stand-in later counts.""")

code("""t = ['| | two-hydro, Hybrid | two-hydro, Colorless | stand-in, Hybrid | stand-in, Colorless |', '|---|---|---|---|---|']
t.append('| net energy per event [GeV] | ' + ' | '.join(f"{V[n]['netE'][0]:.1f} ± {V[n]['netE'][1]:.1f}" for n in ('P5H', 'P5C', 'B2', 'D2')) + ' |')
t.append('| net transverse energy [GeV] | ' + ' | '.join(f"{V[n]['netET'][0]:.1f}" for n in ('P5H', 'P5C', 'B2', 'D2')) + ' |')
t.append('| thermal partners borrowed per sample | ' + ' | '.join((f"{V[n]['partners_n'][0]:.1f} ({V[n]['partners_E'][0]:.1f} GeV)" if 'partners_n' in V[n] else 'none') for n in ('P5H', 'P5C', 'B2', 'D2')) + ' |')
t.append('| leftover energy of the surface return, rms [GeV] | ' + ' | '.join((f"{V[n]['left_E_mean_rms'][1]:.1f}" if 'left_E_mean_rms' in V[n] else '-') for n in ('P5H', 'P5C', 'B2', 'D2')) + ' |')
display(Markdown('\\n'.join(t)))""")

md("""## 9. iColored on the same window

iColored does not appear in sections 1 to 8, because it has no two-hydro result: with a liquefier its colour lines are cut, and its README marks that case as not validated. It does have stand-in results, and they are collected here in two parts that must not be mixed.

- **9a, RTX set:** iColored as it is, with deposition at 2 GeV, on the same 1120 events and partons as the stand-in curves above.
- **9b, GB10 set:** the new closure for colour lines cut by deposition (variants B, A, C) and Hybrid without recombination, from the stage D runs on the GB10. That set has its own Hybrid, Colorless and p+p references, made on the same machine; its numbers are compared only with each other.

"As it is" means: iColored follows the LBT colour tags, and an open colour line is closed by its fallbacks (joins inside a shower, joins across showers, soft end partons).""")

code("""ICOL, AQUA, YELLOW = '#6a4ce2', '#00b894', '#f2a600'
STY['F2'] = dict(color=ICOL, ls='-.', marker='^', mfc=ICOL, label='stand-in, iColored as is')
fig, ax = plt.subplots(1, 3, figsize=(15, 4.3)); m = pc > 0
for n in ('B2', 'D2', 'F2'):
    y, e = g(n, 'spec'); eb(ax[0], pc, y / w, e / w, n)
ax[0].set_yscale('log'); ax[0].set_xlim(0, 20); ax[0].set_xlabel('pT [GeV]'); ax[0].set_ylabel('net dN/dpT per event [1/GeV]'); ax[0].set_title('9a. Net charged spectrum, stand-in (RTX set)'); ax[0].legend()
for n in ('D2', 'F2'):
    a, ea = g(n, 'spec'); b, eb_ = g('B2', 'spec'); r, er = ratio(a, ea, b, eb_); eb(ax[1], pc, r, er, n)
ax[1].axhline(1, color='#c2c2c2', lw=0.8, zorder=0); ax[1].set_xscale('log'); ax[1].set_ylim(0.4, 1.8); ax[1].set_xlabel('pT [GeV]'); ax[1].set_ylabel('module / Hybrid'); ax[1].set_title('Ratio to Hybrid, same partons'); ax[1].legend()
for n, ref in (('B2', 'GH'), ('D2', 'GC'), ('F2', 'GE')):
    a, ea = g(n, 'spec'); b, eb_ = g(ref, 'spec'); r, er = ratio(a, ea, b, eb_); eb(ax[2], pc, r, er, n)
ax[2].axhline(1, color='#c2c2c2', lw=0.8, zorder=0); ax[2].set_xscale('log'); ax[2].set_ylim(0, 2.0); ax[2].set_xlabel('pT [GeV]'); ax[2].set_ylabel('Au+Au net / p+p of the same module'); ax[2].set_title('Ratio to p+p'); ax[2].legend()
fig.tight_layout()
def pband(n, lo, hi):
    return band(n, lo, hi, 'spec_p')[0] / band(n, lo, hi, 'spec_pi')[0]
t = ['| RTX set, 1120 events, cut 2 GeV | Hybrid | Colorless | iColored as is |', '|---|---|---|---|']
T3 = (('B2', 'GH'), ('D2', 'GC'), ('F2', 'GE'))
t.append('| net charged, all pT | ' + ' | '.join(f"{V[n]['net_ch_mid'][0]:.2f} ± {V[n]['net_ch_mid'][1]:.2f}" for n, r in T3) + ' |')
for lab_, lo, hi in (('below 0.5 GeV', 0, 0.5), ('0.75 to 3 GeV', 0.75, 3), ('above 3 GeV', 3, 20)):
    t.append(f'| {lab_} | ' + ' | '.join('%.2f ± %.2f' % band(n, lo, hi) for n, r in T3) + ' |')
t.append('| ratio to p+p above 3 GeV | ' + ' | '.join(f'{band(n, 3, 20)[0] / band(r, 3, 20)[0]:.2f}' for n, r in T3) + ' |')
t.append('| net p/pi at 1 to 3 GeV | ' + ' | '.join(f'{pband(n, 1, 3):.3f}' for n, r in T3) + ' |')
t.append('| jet part (the module\\'s own hadrons) | ' + ' | '.join(f"{(col(n, 'spec') - col(n, 'cls843') - col(n, 'cls-842') - col(n, 'cls-841')).sum():.2f}" for n, r in T3) + ' |')
t.append('| net energy per event [GeV] | ' + ' | '.join(f"{V[n]['netE'][0]:.1f}" for n, r in T3) + ' |')
display(Markdown('\\n'.join(t)))""")

md("""**9a in words.** With deposition iColored as it is gives about 8 % fewer hadrons in total than Hybrid and about 10 % more above 3 GeV. Its jet part is the smallest of the three, because fewer and harder hadrons come out of its strings; the medium part is the same for all three by construction (same deposited partons and holes), except for Hybrid's partner return. The errors in the ratios are those of independent samples, although the three share events.""")

code("""SD = next((d for d in (RES + '/../from_gb10_stageD', 'data/stageD', os.path.expanduser('~/prod/stageD/results')) if os.path.exists(d + '/stageD.json')), None)
if SD is None:
    display(Markdown('**9b: the stage D result files of the GB10 were not found** (looked for `from_gb10_stageD/stageD.json` next to the results folder and for `data/stageD/`).'))
else:
    D = json.load(open(SD + '/stageD.json')); DP = json.load(open(SD + '/stageD_pp.json')); DZ = json.load(open(SD + '/stageD_z.json'))
    assert D['pt_edges'] == P5['pt_edges'], 'stage D uses other pT bins'
    DV = {**D['variants'], **DP['variants']}
    dg = lambda n, k: (np.array(DV[n][k], float)[0], np.array(DV[n][k], float)[1])
    dc = lambda n, k: np.array(DV[n][k], float)[0] if k in DV[n] else np.zeros(len(pc))
    def dband(n, lo, hi, key='spec'):
        y, e = dg(n, key); mm = (ed[:-1] >= lo) & (ed[1:] <= hi); return y[mm].sum(), np.sqrt((e[mm] ** 2).sum())
    NAMES = {'H': 'Hybrid', 'HR': 'Hybrid, no recombination', 'D': 'Colorless', 'F': 'iColored as is', 'IB': 'iColored, closure B (main)', 'IA': 'iColored, closure A (bridge)', 'IC': 'iColored, closure C (reconnect)'}
    REF = {'H': 'PH', 'HR': 'PHR', 'D': 'PPC', 'F': 'PPE', 'IB': 'PPE', 'IA': 'PPE', 'IC': 'PPE'}
    SS = {'H': dict(color=ORANGE, ls='-', marker='o', mfc=ORANGE), 'HR': dict(color=INK, ls=':', marker='D', mfc='white'), 'D': dict(color=ORANGE, ls='--', marker='s', mfc='white'),
          'F': dict(color=ICOL, ls='-.', marker='^', mfc=ICOL), 'IB': dict(color=AQUA, ls='-', marker='v', mfc=AQUA), 'IC': dict(color=YELLOW, ls='--', marker='P', mfc='white')}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4)); dx = {'HR': 0.96, 'D': 0.98, 'F': 1.0, 'IB': 1.02, 'IC': 1.04, 'H': 0.94}
    for n in ('HR', 'D', 'F', 'IB', 'IC'):
        a, ea = dg(n, 'spec'); b, eb_ = dg('H', 'spec'); r, er = ratio(a, ea, b, eb_)
        ax[0].errorbar(pc * dx[n], r, er, capsize=0, elinewidth=0.9, markeredgecolor=SS[n]['color'], label=NAMES[n], **SS[n])
    ax[0].axhline(1, color='#c2c2c2', lw=0.8, zorder=0); ax[0].set_xscale('log'); ax[0].set_ylim(0.4, 2.0); ax[0].set_xlabel('pT [GeV]'); ax[0].set_ylabel('variant / Hybrid'); ax[0].set_title('9b. Ratio to Hybrid (GB10 set)'); ax[0].legend(fontsize=8)
    for n in ('H', 'HR', 'D', 'F', 'IB', 'IC'):
        a, ea = dg(n, 'spec'); b, eb_ = dg(REF[n], 'spec'); r, er = ratio(a, ea, b, eb_)
        ax[1].errorbar(pc * dx[n], r, er, capsize=0, elinewidth=0.9, markeredgecolor=SS[n]['color'], label=NAMES[n], **SS[n])
    ax[1].axhline(1, color='#c2c2c2', lw=0.8, zorder=0); ax[1].set_xscale('log'); ax[1].set_ylim(0, 2.0); ax[1].set_xlabel('pT [GeV]'); ax[1].set_ylabel('Au+Au net / p+p of the same module'); ax[1].set_title('Ratio to p+p (GB10 set)'); ax[1].legend(fontsize=8)
    medium = lambda n: dc(n, 'cls843') + dc(n, 'cls-842') + dc(n, 'cls-841')
    mlow = pc < 4.5
    for n in ('H', 'HR', 'D', 'F', 'IB', 'IC'):
        ax[2].plot(pc[mlow], ((dc(n, 'spec') - medium(n)) / w)[mlow], label=NAMES[n], **SS[n])
    ax[2].set_xlabel('pT [GeV]'); ax[2].set_ylabel('jet part, net dN/dpT per event [1/GeV]'); ax[2].set_title("Jet part: the module's own hadrons"); ax[2].legend(fontsize=8)
    fig.tight_layout()
    order = ('H', 'HR', 'D', 'F', 'IB', 'IA', 'IC')
    t = ['| GB10 set, 1120 events, cut 2 GeV | net charged | jet part | medium part | above 3 GeV | ratio to p+p above 3 GeV | net p/pi at 1 to 3 GeV | partners per event | net energy [GeV] |', '|---|---|---|---|---|---|---|---|---|']
    for n in order:
        v = DV[n]; med = medium(n).sum(); hi = dband(n, 3, 20); pp3 = dband(REF[n], 3, 20)[0]
        par = f"{v['partners_n'][0]:.1f} ({v['partners_E'][0]:.1f} GeV)" if 'partners_n' in v and v['partners_n'][0] > 0 else 'none'
        t.append(f"| {NAMES[n]} | {v['net_ch_mid'][0]:.2f} ± {v['net_ch_mid'][1]:.2f} | {dc(n, 'spec').sum() - med:.2f} | {med:.2f} | {hi[0]:.2f} ± {hi[1]:.2f} | {hi[0] / pp3:.2f} | "
                 f"{dband(n, 1, 3, 'spec_p')[0] / dband(n, 1, 3, 'spec_pi')[0]:.3f} | {par} | {v['netE'][0]:.1f} |")
    t += ['', '| colour closure, per event | open ends to the beam | open ends to the medium | medium ends joined in pairs | thermal partners from the surface | joins across showers | soft end partons |', '|---|---|---|---|---|---|---|']
    for n in ('F', 'IB', 'IA', 'IC'):
        a = DV[n]['colour_audit_per_event']
        if n == 'F':
            t.append(f"| {NAMES[n]} | not separated: {a['unpaired_col'] + a['unpaired_acol']:.2f} open ends | | none | none | {a['reconnected_cross']:.2f} (and {a['reconnected']:.2f} inside a shower) | {a['fakes']:.2f} |")
        else:
            t.append(f"| {NAMES[n]} | {a['beam_ends']:.2f} | {a['medium_ends']:.2f} | {(a['medium_ends'] - a['surface_partners']) / 2:.2f} | {a['surface_partners']:.2f} ({a['surface_partner_energy']:.1f} GeV) | {a['reconnected_cross']:.2f} | {a['fakes']:.2f} |")
    t += ['', '| leading hadron, leading partons above 10 GeV | n | mean z_lead | P(z_lead > 0.6) |', '|---|---|---|---|']
    for n in order:
        zq = DZ['models'][n]['pt10']; t.append(f"| {NAMES[n]} | {zq['n_partons']} | {zq['zlead_mean'][0]:.3f} ± {zq['zlead_mean'][1]:.3f} | {zq['zlead_gt06'][0]:.3f} ± {zq['zlead_gt06'][1]:.3f} |")
    display(Markdown('\\n'.join(t)))""")

md("""**9b in words.**

- **The closure does what it was built for.** In variant B every colour line that ends in the medium gets a thermal partner from the surface (about 4 per event, 5 GeV), and none goes to a fallback. Events that still need a join across showers or a soft end parton fall from 97 % to 49 % (stage D tables); what remains are the open ends that point to the beam, about 1.2 per event.
- **The yields barely move.** Total and hard part of closure B equal those of iColored as it is. About one hadron per event moves from the medium part to the jet part, and the leading hadron becomes harder. The one visible change in the spectrum is the hardest bin: at 12 to 20 GeV closure B has 0.061 ± 0.005 hadrons per event against 0.034 ± 0.004 for iColored as it is.
- **A equals B in practice** (0.07 pairs joined per event). C joins about one pair per event, uses half the partners and gives 4 % fewer hadrons.
- **Hybrid without recombination** has the same total as Hybrid and about 8 % more hadrons above 3 GeV.
- **The modules still differ:** closure B gives 9 % fewer hadrons than Hybrid in total and 13 % more above 3 GeV; Colorless gives 6 % more in total and 10 % fewer above 3 GeV.
- **The null test in this set is near-trivial:** at a cut of 2 GeV almost nothing survives deposition in the null events, so all variants give the same value (-0.34 ± 0.15). A null test at 1 GeV has not been run.

The GB10 Hybrid agrees with the RTX Hybrid of section 1 (13.65 ± 0.19 against 13.76 ± 0.19), but the two sets are separate machines and are not combined. Model results, not vetted.""")

md("""## Reading

1. **Same total, same hard part.** Net charged yield and the yield above 3 GeV agree between the chains within about 3 %.
2. **The wake is harder.** About a third fewer hadrons below 0.5 GeV and about 50 % more between 0.75 and 3 GeV.
3. **The wake is proton-rich.** Twice the net protons below 3 GeV, and two to four times the p/pi between 1 and 4 GeV, with Colorless as with Hybrid.
4. **The wake is more strongly correlated with the dijet.** At 0.5 to 1.5 GeV it has about 40 % more yield on the near side, 70 % more on the away side and a third of the stand-in's yield around 90 degrees; below 0.5 GeV the stand-in has a higher, flatter pedestal.
5. **The difference is in the medium part.** Hybrid's own hadrons are fewer in the two-hydro chain because the liquefier leaves it fewer partons; the spectrum shape and chemistry follow the medium part.
6. **Module dependence is second order below 3 GeV** but about 15 % above 3 GeV in the two-hydro chain. Hybrid's leading hadron keeps more of its parton's momentum than Colorless's, in vacuum already and more so with thermal partners (section 7c).

7. **iColored (section 9).** With deposition iColored as it is gives about 8 % fewer hadrons than Hybrid and about 10 % more above 3 GeV. The new closure for colour lines cut by deposition removes the fallbacks for medium ends and leaves the yields unchanged (GB10 set, compared only within itself). There is no iColored result for the two-hydro chain.

Limits: one window of hard scatterings, independent samples of 800 and 1120 events, a new background per event in the two-hydro chain and one per 20 events in the stand-in, net energy 95 against 90 GeV not yet understood.""")

nb["cells"] = cells
nbf.write(nb, "wake_vs_standin.ipynb")
print("written wake_vs_standin.ipynb with", len(cells), "cells")
