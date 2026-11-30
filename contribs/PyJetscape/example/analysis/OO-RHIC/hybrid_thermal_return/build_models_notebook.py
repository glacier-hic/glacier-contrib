#!/usr/bin/env python3
"""Write models_compare.ipynb (the hadronization-model comparison figures) next to this file.

    python build_models_notebook.py
    jupyter nbconvert --to notebook --execute --inplace models_compare.ipynb
    jupyter nbconvert --to html models_compare.ipynb
The notebook reads results/models_*.json|npz (models_compare.py), the job logs and the medium exports below BASE.
"""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s))  # noqa: E731

md("""# Hadronization models on the same events: Hybrid, Colorless, iColored, with and without deposition

Au+Au 200 GeV, b 0-4.7 fm, pTHat 20-22 GeV (one window), Matter + LBT in MUSIC (run 1' settings), RTX campaign
`/data/AuAu-RHIC_phys/hybrid_thermal_return`. Every variant hadronizes the **same parton lists** (the stored partons of
the R2F jobs; iColored's from a rerun with LBT colour tags on, whose kinematics are identical). **Model results, not
vetted.** Errors are standard errors over events; differences between variants are paired (same events).

| variant | hadronization | negative partons (holes) | near-thermal partons |
|---|---|---|---|
| A1 | Hybrid, original negative pass (R1F) | Hybrid's negative pass | - |
| A | Hybrid, local negative pass (R2F) | Hybrid's negative pass | - |
| A2 | Hybrid (R2F positives) | thermal return: partners -841, holes -842 (T2F) | - |
| B (B2, B05) | Hybrid (T3M1_e1, _e2, _e05) | holes -842, partners -841 | deposited at E* < 1 (2, 0.5) GeV, returned +843 |
| C | Colorless (eCM 0, `<close_pair_shift>0`) | Colorless's hole hadrons (pstat -1) | - |
| D | Colorless (same settings) | holes -842 | the same deposited list as B, +843 |
| Cshift, Dshift | Colorless with X-SCAPE's default `<close_pair_shift>1` | as C, D | as C, D |
| E | iColored (closure reconnect) | not hadronized (by design) | - |
| E2 | iColored | holes -842 | - |
| F | iColored | holes -842 (tags dropped: no medium partners) | the same deposited list as B, +843 |

Colorless's default close-pair shift (pz + 4 Lambda_QCD for every pair of partons closer than that, pair by pair)
triples the hadron energy on these parton lists (net E 279 GeV against 90 GeV of net parton energy); C and D use
`<close_pair_shift>0` and eCM 0 (beam remnants at rest), as Hybrid's eCMforHadronization 0. Cshift/Dshift are shown
as the cross-check.

Null test: Hybrid's `<null_test_holes>`: only LBT's holes and a positive copy of each enter; every rule should give
zero. Deposition variants of the null use the cut 2 GeV run (T3M1_null_e2); the exact-cancellation run uses 100 GeV.""")

code("""import json, re, os
import numpy as np
import matplotlib.pyplot as plt
import h5py, hdf5plugin  # noqa: F401
BASE = '/data/AuAu-RHIC_phys/hybrid_thermal_return'
R = f'{BASE}/results'
def load(stem):
    js = json.load(open(f'{R}/{stem}.json'))
    nz = np.load(f'{R}/{stem}.npz')
    return js, nz
real, real_ev = load('models_real')
null, null_ev = load('models_null')
e100, _ = load('models_e100')
r24, r24_ev = load('models_real24') if os.path.exists(f'{R}/models_real24.json') else (None, None)
PT = np.array(real['pt_edges']); ptc = 0.5 * (PT[1:] + PT[:-1]); dpt = np.diff(PT)
V = real['variants']; N = null['variants']
LAB = {'A1': 'A1 Hybrid orig. pass', 'A': 'A Hybrid local pass', 'A2': 'A2 Hybrid + return (T2F)',
       'B': 'B Hybrid + dep. 1 GeV', 'B2': 'B2 Hybrid + dep. 2 GeV', 'B05': 'B05 Hybrid + dep. 0.5 GeV',
       'C': 'C Colorless', 'D': 'D Colorless + dep. 1 GeV', 'Cshift': 'C Colorless, close-pair shift on',
       'Dshift': 'D Colorless + dep., shift on', 'E': 'E iColored (holes dropped)',
       'E2': 'E2 iColored + holes -842', 'F': 'F iColored + dep. 1 GeV'}
COL = {'A1': '#999999', 'A': '#1f77b4', 'A2': '#17becf', 'B': '#d62728', 'B2': '#ff9896', 'B05': '#8c564b',
       'C': '#2ca02c', 'D': '#98df8a', 'Cshift': '#bcbd22', 'Dshift': '#dbdb8d', 'E': '#9467bd', 'E2': '#c5b0d5', 'F': '#ff7f0e'}
def m(v, k, d=None):
    d = d or V
    return np.array(d[v][k][0]), np.array(d[v][k][1])
print('real:', real['events'], 'events, seeds', real['seeds'])
print('null:', null['events'], 'events, excluded', null['excluded'])
print('e100:', e100['events'], 'events')
if r24: print('real24:', r24['events'], 'events, seeds', r24['seeds'][0], '-', r24['seeds'][-1])""")

md("## Summary: net charged hadrons at |eta| < 1 per event, pT bins 0-0.25-0.5-0.75-1-1.5-2-3->3 GeV")
code("""def coarse(sp, se):
    s = np.append(sp[:7], sp[7:].sum()); e = np.append(se[:7], np.sqrt((se[7:] ** 2).sum()))
    return s, e
def table(d, title):
    print(title)
    print(f"{'':5s}{'net ch |eta|<1':>17s}   " + ''.join(f'{b:>13s}' for b in ['0-.25', '.25-.5', '.5-.75', '.75-1', '1-1.5', '1.5-2', '2-3', '>3']))
    for v in d:
        a, ae = m(v, 'net_ch_mid', d); s, e = coarse(*m(v, 'spec', d))
        print(f'{v:5s}{a:9.2f} +-{ae:5.2f}   ' + ''.join(f'{x:7.2f}+-{y:4.2f}' for x, y in zip(s, e)))
table(V, f"real events ({real['events']})")
print()
table(N, f"null events ({null['events']}; truth 0)")
print()
table(e100['variants'], f"exact cancellation, cut 100 GeV ({e100['events']} events)")
if r24:
    print(); table(r24['variants'], f"real events, {len(r24['seeds'])} seeds ({r24['events']})")""")

md("## 1. Net charged pT spectrum at |eta| < 1 (positive, negative, net) and the class breakdown")
code("""groups = [['A1', 'A', 'A2', 'B'], ['C', 'D', 'Cshift', 'B'], ['E', 'E2', 'F', 'B']]
fig, ax = plt.subplots(2, 3, figsize=(16, 9), sharex='row')
for j, g in enumerate(groups):
    a = ax[0, j]
    for v in g:
        for k, ls in (('spec_pos', '-'), ('spec_neg', ':')):
            y, e = m(v, k); a.errorbar(ptc, y / dpt, e / dpt, ls=ls, color=COL[v], marker='', lw=1.2,
                                       label=f'{v} {k[5:]}' if v == g[0] or k == 'spec_pos' else None)
        y, e = m(v, 'spec'); a.errorbar(ptc, np.abs(y) / dpt, e / dpt, ls='--', color=COL[v], lw=2, label=f'{v} |net|')
    a.set_yscale('log'); a.set_xlim(0, 20); a.set_xlabel('pT [GeV]'); a.set_ylabel('dN/dpT per event [1/GeV]')
    a.legend(fontsize=7, ncol=2); a.set_title(' / '.join(g) + ': positive (-), negative (:), |net| (--)')
    b = ax[1, j]
    for v in g:
        y, e = m(v, 'spec'); s = slice(0, 6)
        b.errorbar(ptc[s], y[s] / dpt[s], e[s] / dpt[s], color=COL[v], marker='o', ms=3, label=LAB[v])
    b.axhline(0, color='k', lw=0.5); b.set_xlim(0, 2); b.set_xlabel('pT [GeV]'); b.set_ylabel('net dN/dpT per event [1/GeV]')
    b.legend(fontsize=8); b.set_title('net, linear, pT < 2 GeV')
plt.tight_layout(); plt.show()""")
code("""cls_lab = {'811': '+811 str(sh)', '812': '+812 reco th', '821': '+821 str', '822': '+822 str th', '-821': '-821', '-822': '-822',
           '-811': '-811', '-812': '-812', '-841': '-841 partners', '-842': '-842 holes', '843': '+843 deposited',
           '0': '+ Colorless', '-1': '- Colorless holes', '81': '+81', '82': '+82', '83': '+83', '84': '+84', '91': '+91'}
show = ['A', 'A2', 'B', 'C', 'D', 'E2', 'F']
fig, ax = plt.subplots(2, 4, figsize=(18, 8), sharey=True); ax = ax.ravel()
for i, v in enumerate(show):
    a = ax[i]
    for k in sorted(V[v]):
        if not k.startswith('cls'): continue
        y, e = m(v, k); c = k[3:]
        if np.abs(y).max() < 0.02: continue
        a.errorbar(ptc[:7], y[:7] / dpt[:7], e[:7] / dpt[:7], marker='o', ms=3, label=cls_lab.get(c, c))
    y, e = m(v, 'spec'); a.plot(ptc[:7], y[:7] / dpt[:7], 'k-', lw=2, label='net')
    a.axhline(0, color='k', lw=0.5); a.set_xlim(0, 3); a.set_title(LAB[v]); a.legend(fontsize=7); a.set_xlabel('pT [GeV]')
ax[-1].axis('off'); ax[0].set_ylabel('net charged dN/dpT, |eta|<1 [1/GeV]')
plt.tight_layout(); plt.show()""")

md("## 2. Net yield against delta-eta and delta-phi to the leading parton jet, in pT bands")
code("""bands = ['pT < 0.5', '0.5-1.5', '> 1.5 GeV']
DE = np.array(real['deta_edges']); dec = 0.5 * (DE[1:] + DE[:-1])
DP = np.array(real['dphi_edges']); dpc = 0.5 * (DP[1:] + DP[:-1])
sel = ['A', 'A2', 'B', 'C', 'D', 'E', 'E2', 'F']
fig, ax = plt.subplots(2, 3, figsize=(17, 9))
for b in range(3):
    for v in sel:
        y, e = m(v, 'deta'); ax[0, b].errorbar(dec, y[b] / np.diff(DE), e[b] / np.diff(DE), color=COL[v], label=LAB[v], lw=1.2)
        y, e = m(v, 'dphi'); ax[1, b].errorbar(dpc, y[b] / np.diff(DP), e[b] / np.diff(DP), color=COL[v], label=LAB[v], lw=1.2)
    ax[0, b].set_title(f'charged, all eta, {bands[b]}'); ax[0, b].set_xlabel('eta - eta_jet'); ax[0, b].set_ylabel('net dN/d(delta eta)')
    ax[1, b].set_title(f'charged, |eta|<1, {bands[b]}'); ax[1, b].set_xlabel('|delta phi|'); ax[1, b].set_ylabel('net dN/d(delta phi)')
    for a in ax[:, b]: a.axhline(0, color='k', lw=0.5)
ax[0, 0].legend(fontsize=7); plt.tight_layout(); plt.show()""")

md("## 3. Null test: net charged against pT (truth zero), and the exact-cancellation run")
code("""fig, ax = plt.subplots(1, 2, figsize=(15, 5))
for v in N:
    y, e = m(v, 'spec', N); s = slice(0, 8)
    ax[0].errorbar(ptc[s] + 0.01 * list(N).index(v), y[s] / dpt[s], e[s] / dpt[s], color=COL[v], marker='o', ms=3, label=LAB[v])
y, e = m('B', 'spec', e100['variants'])
ax[0].errorbar(ptc[:8], y[:8] / dpt[:8], e[:8] / dpt[:8], color='k', marker='x', ls='none', label='B cut 100 GeV (exact)')
ax[0].axhline(0, color='k', lw=0.5); ax[0].set_xlim(0, 4); ax[0].set_xlabel('pT [GeV]'); ax[0].set_ylabel('net dN/dpT, |eta|<1 [1/GeV]')
ax[0].legend(fontsize=8); ax[0].set_title(f"null events ({null['events']})")
vals = [(v, *m(v, 'net_ch_mid', N)) for v in N]
ax[1].bar([x[0] for x in vals], [x[1] for x in vals], yerr=[x[2] for x in vals], color=[COL[x[0]] for x in vals])
ax[1].axhline(0, color='k', lw=0.5); ax[1].set_ylabel('net charged |eta|<1 per event'); ax[1].set_title('null: integrated')
plt.tight_layout(); plt.show()""")

md("## 4. Cut dependence of the deposition (2, 1, 0.5 GeV)")
code("""fig, ax = plt.subplots(1, 2, figsize=(15, 5))
for v in ['A2', 'B2', 'B', 'B05']:
    y, e = m(v, 'spec'); s = slice(0, 9)
    ax[0].errorbar(ptc[s], y[s] / dpt[s], e[s] / dpt[s], color=COL[v], marker='o', ms=3, label=LAB[v])
ax[0].set_yscale('symlog', linthresh=1); ax[0].axhline(0, color='k', lw=0.5); ax[0].set_xlim(0, 6); ax[0].legend()
ax[0].set_xlabel('pT [GeV]'); ax[0].set_ylabel('net dN/dpT, |eta|<1 [1/GeV]')
cuts = [('B2', 2), ('B', 1), ('B05', 0.5)]
for k, lab in (('net_ch_mid', 'net charged |eta|<1'),):
    y = [m(v, k)[0] for v, _ in cuts]; e = [m(v, k)[1] for v, _ in cuts]
    ax[1].errorbar([c for _, c in cuts], y, e, marker='o', label=lab)
for v in ['A2', 'D', 'F']:
    ax[1].axhline(m(v, 'net_ch_mid')[0], color=COL[v], ls='--', label=LAB[v])
ax[1].set_xscale('log'); ax[1].set_xlabel('E_cut [GeV]'); ax[1].set_ylabel('per event'); ax[1].legend()
plt.tight_layout(); plt.show()
for v in ['B2', 'B', 'B05']:
    print(v, 'deposited E per (event, sample):', round(V[v].get('deposited_E', np.nan), 1), 'GeV; partners', V[v].get('partners_n'), V[v].get('partners_E'))""")

md("## 5. p/pi and K/pi of the net yields against pT (|eta| < 1)")
code("""fig, ax = plt.subplots(1, 2, figsize=(15, 5))
for v in ['A', 'A2', 'B', 'C', 'D', 'E', 'E2', 'F']:
    pi, pie = m(v, 'spec_pi')
    for j, sp in enumerate(['p', 'K']):
        y, e = m(v, f'spec_{sp}')
        ok = np.abs(pi) > 5 * pie
        r = np.where(ok, y / np.where(ok, pi, 1), np.nan)
        re_ = np.abs(r) * np.sqrt((e / np.where(y != 0, y, 1)) ** 2 + (pie / np.where(pi != 0, pi, 1)) ** 2)
        ax[j].errorbar(ptc[:10], r[:10], re_[:10], color=COL[v], marker='o', ms=3, label=LAB[v])
for j, sp in enumerate(['(p + pbar)/(pi+ + pi-)', '(K+ + K-)/(pi+ + pi-)']):
    ax[j].set_title(f'net {sp}; bins with |net pi| < 5 sigma left out'); ax[j].set_xlabel('pT [GeV]'); ax[j].set_ylim(-0.5, 1.5)
    ax[j].axhline(0, color='k', lw=0.5); ax[j].legend(fontsize=7)
plt.tight_layout(); plt.show()""")

md("## 6. The hard part: paired ratios of the net spectra above 2 GeV, and the negative tail above 4 GeV")
code("""ev = real_ev
ref = ev['A/spec']
hi = PT[:-1] >= 2
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
for v in ['A1', 'A2', 'B', 'C', 'D', 'E', 'E2', 'F']:
    x = ev[f'{v}/spec']
    num, den = x.mean(0), ref.mean(0)
    # paired error of the ratio from the per-event differences
    d = x - ref * (num / np.where(den != 0, den, 1))
    rerr = d.std(0) / np.sqrt(len(d)) / np.where(den != 0, np.abs(den), 1)
    ax[0].errorbar(ptc[hi], (num / den)[hi], rerr[hi], color=COL[v], marker='o', ms=3, label=f'{v} / A')
ax[0].axhline(1, color='k', lw=0.5); ax[0].set_xscale('log'); ax[0].set_xlabel('pT [GeV]'); ax[0].set_ylabel('net spectrum / A (paired)')
ax[0].legend(fontsize=8); ax[0].set_title('net charged |eta|<1, pT > 2 GeV')
vals = [(v, *m(v, 'neg_gt4_mid')) for v in ['A1', 'A', 'A2', 'B', 'C', 'D', 'E2', 'F']]
ax[1].bar([x[0] for x in vals], [x[1] for x in vals], yerr=[x[2] for x in vals], color=[COL[x[0]] for x in vals])
ax[1].set_yscale('log'); ax[1].set_ylabel('negative charged hadrons pT > 4 GeV, |eta|<1, per event'); ax[1].set_title('negative tail')
plt.tight_layout(); plt.show()
for v, y, e in vals: print(f'{v:4s} negatives > 4 GeV: {y:.4f} +- {e:.4f}')""")

md("""## 6b. p+p reference in vacuum (G), the same window: models on identical vacuum partons, and Au+Au / p+p per model

`run_prod_oo_isr.py --vacuum` with `config/pp200_isr_vacuum.xml` (3dMCGlauber p+p, PythiaIsrGun + iMATTER, Matter in
vacuum), Hybrid in the job (no thermal partons, eCM 0, no remnants), Colorless and iColored re-hadronizing the stored
partons (same settings as C and E). 4 seeds x 5000 events. The ratio Au+Au / p+p per event is per jet event of the same
pTHat window (no Ncoll scaling): the medium modification as each model hadronizes it.""")
code("""pp, _ = load('models_pp')
P = pp['variants']
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
ppcol = {'GH': COL['B'], 'GC': COL['D'], 'GE': COL['F']}
for v, lab in (('GH', 'Hybrid'), ('GC', 'Colorless'), ('GE', 'iColored')):
    y, e = m(v, 'spec', P); ax[0].errorbar(ptc, y / dpt, e / dpt, color=ppcol[v], marker='o', ms=3, label=f'p+p {lab}')
ax[0].set_yscale('log'); ax[0].set_xlim(0, 20); ax[0].set_xlabel('pT [GeV]'); ax[0].set_ylabel('dN/dpT per event, |eta|<1 [1/GeV]'); ax[0].legend()
for aa, v, lab in (('A', 'GH', 'A Hybrid / p+p Hybrid'), ('B', 'GH', 'B Hybrid+dep / p+p Hybrid'), ('D', 'GC', 'D Colorless+dep / p+p Colorless'),
                   ('C', 'GC', 'C Colorless / p+p Colorless'), ('F', 'GE', 'F iColored+dep / p+p iColored'), ('E2', 'GE', 'E2 iColored+holes / p+p iColored')):
    y, e = m(aa, 'spec'); yp, ep = m(v, 'spec', P)
    r = y / yp; re_ = np.abs(r) * np.sqrt((e / np.where(y != 0, y, 1)) ** 2 + (ep / yp) ** 2)
    ax[1].errorbar(ptc[1:], r[1:], re_[1:], color=COL[aa], marker='o', ms=3, label=lab)
ax[1].axhline(1, color='k', lw=0.5); ax[1].set_xscale('log'); ax[1].set_xlabel('pT [GeV]'); ax[1].set_ylabel('Au+Au net / p+p, per event')
ax[1].set_ylim(-1, 6); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
print(f"p+p {pp['events']} events:")
for v in P:
    a, ae = m(v, 'net_ch_mid', P); s_, e_ = coarse(*m(v, 'spec', P))
    print(f'{v:4s} {a:7.2f} +- {ae:4.2f}  ' + ' '.join(f'{x:6.2f}' for x in s_))""")

md("## 7. Balance: net E and E_T, the return's leftover, fake partons, energy factor, borrowed partners")
code("""def log_vals(path):
    t = re.sub(r'\\x1b\\[[0-9;]*m', '', open(path, errors='replace').read())
    g = lambda rx: float(mm.group(1)) if (mm := re.search(rx, t)) else np.nan
    return g(r'fake partons \\d+ \\(([\\d.]+) per event'), g(r'energy factor \\(applied, all samples\\): \\d+ negative passes, mean ([-\\d.na]+)'), g(r'retries (\\d+)')
logs = {'A1': 'R1F', 'A': 'R2F', 'A2': 'R2F', 'B': 'T3M1_e1', 'B2': 'T3M1_e2', 'B05': 'T3M1_e05'}
print(f"{'':5s}{'net E':>14s}{'net E_T':>14s}{'leftover E (rms)':>20s}{'fakes/ev':>10s}{'E factor':>10s}{'retries/job':>12s}{'partners n / E per sample':>28s}")
for v in V:
    nE, nEe = m(v, 'netE'); nT, nTe = m(v, 'netET')
    lo = V[v].get('left_E_mean_rms'); lo = f'{lo[0]:7.1f} ({lo[1]:5.1f})' if lo else '-'
    fk = ef = rt = np.nan
    if v in logs:
        x = np.array([log_vals(f'{BASE}/{logs[v]}/run_seed{s}.log') for s in real['seeds']], float)
        fk, ef, rt = np.nanmean(x, 0)
    au = V[v].get('colour_audit_per_event')
    if au: fk = au.get('fakes', np.nan)
    pn = V[v].get('partners_n'); pe = V[v].get('partners_E')
    ps = f'{pn[0]:6.1f} / {pe[0]:6.1f} GeV' if pn else (f"{au.get('partners', 0):6.1f} / {au.get('partner_energy', 0):6.1f} GeV (iColored)" if au else '-')
    print(f'{v:5s}{nE:8.1f}+-{nEe:4.1f}{nT:8.1f}+-{nTe:4.1f}{lo:>20s}{fk:10.2f}{ef:10.3f}{rt:12.1f}{ps:>28s}')
fig, ax = plt.subplots(1, 1, figsize=(8, 4))
LE = np.linspace(-300, 300, 61)
for v in V:
    h = V[v].get('left_E_hist')
    if h: ax.stairs(np.array(h) / max(sum(h), 1), LE, color=COL[v], label=LAB[v])
ax.set_xlabel("return's leftover E per (event, sample) [GeV]"); ax.set_ylabel('fraction'); ax.legend(fontsize=7)
plt.show()""")

md("## 8. Sampler diagnostic: rapidity of Hybrid's borrowed partners against eta_s, as is (R2) and fixed (R2F)")
code("""ES = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6])
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
for j, d in enumerate(['R2', 'R2F']):
    ys, es, n_s = [], [], 0
    for s in real['seeds']:
        with h5py.File(f'{BASE}/{d}/OO_isr_seed{s}_hybrid_medium.h5') as f:
            th = f['thermal'][:]
        n_s += len(np.unique(th[:, 0] * 10 + th[:, 1]))
        E, pz, t, z = th[:, 4], th[:, 7], th[:, 8], th[:, 11]
        ys.append(0.5 * np.log(np.clip(E + pz, 1e-12, None) / np.clip(E - pz, 1e-12, None)))
        es.append(0.5 * np.log(np.clip(t + z, 1e-12, None) / np.clip(t - z, 1e-12, None)))
    y, e = np.concatenate(ys), np.concatenate(es)
    ax[j].hist2d(e, y, bins=[np.linspace(-5, 5, 51), np.linspace(-5, 5, 51)], cmin=1, norm='log')
    ax[j].plot([-5, 5], [-5, 5], 'r--', lw=0.8); ax[j].set_xlabel('eta_s'); ax[j].set_ylabel('y'); ax[j].set_title(f'{d}: borrowed partners')
    ax[2].stairs(np.histogram(np.abs(e), ES)[0] / n_s, ES, label=f'{d} ({n_s} samples)')
ax[2].set_xlabel('|eta_s|'); ax[2].set_ylabel('partners per (event, sample) and bin'); ax[2].legend()
plt.tight_layout(); plt.show()""")

md("## 9. iColored's colour audit per event (sample 0)")
code("""keys = ['partons', 'holes', 'hole_energy', 'unpaired_col', 'unpaired_acol', 'reconnected', 'reconnected_cross', 'partners',
        'partner_energy', 'fakes', 'fake_energy', 'retries', 'reseeded', 'failed', 'duplicate_tags']
rows = [('E', V), ('F', V), ('En (null E2)', N, 'E2'), ('Fn (null F)', N, 'F')]
print(f"{'per event':22s}" + ''.join(f'{r[0]:>14s}' for r in rows))
for k in keys:
    line = f'{k:22s}'
    for r in rows:
        d, v = r[1], (r[2] if len(r) > 2 else r[0])
        au = d[v].get('colour_audit_per_event', {})
        line += f"{au.get(k, np.nan):14.3f}"
    print(line)
print('events with a nonzero entry (fakes, cross-shower joins, retries, failed):')
for r in rows:
    d, v = r[1], (r[2] if len(r) > 2 else r[0])
    nz = d[v].get('colour_audit_events_nonzero', {})
    print(f"  {r[0]:14s} fakes {nz.get('fakes')}, reconnected_cross {nz.get('reconnected_cross')}, retries {nz.get('retries')}, failed {nz.get('failed')}, reseeded {nz.get('reseeded')}")""")

md("## Notes\n\nSee the report in `phys_readme.md` (section *Hadronization models*) for the reading of these figures.")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).resolve().parent / "models_compare.ipynb"
nbf.write(nb, out)
print("wrote", out)
