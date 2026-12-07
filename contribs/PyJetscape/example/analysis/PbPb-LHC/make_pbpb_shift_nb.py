#!/usr/bin/env python3
"""
analysis/PbPb-LHC/make_pbpb_shift_nb.py -- writes pbpb_shift_lhc.ipynb (source without outputs): Colorless's
close-pair shift (CPS) in central Pb+Pb 5.02 TeV on arXiv:2204.01163's 2+1D chain, R_AA of charged hadrons,
charged jets and full jets with and without the shift, against CMS, ALICE and ATLAS, and the shift's effect
next to Au+Au 200 GeV's.

    python make_pbpb_shift_nb.py
    jupyter nbconvert --to notebook --execute pbpb_shift_lhc.ipynb --output-dir results --output pbpb_shift_lhc_executed.ipynb

The notebook runs pbpb_raa.py per hadronization where results/pbpb_raa_<tag>.json is missing (the samples
under $PBPB_SHIFT_ROOT, default the GB10's ~/prod/PbPb_shift_scope/legacy).  Model results, not vetted.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CELLS = []


def md(s):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(r"""
# Colorless's close-pair shift at the LHC: Pb+Pb 5.02 TeV, 0–10 %

*Model results, not vetted.* GB10 run of 2026-12-07 (`~/prod/PbPb_shift_scope`); the Au+Au study it follows is
`analysis/OO-RHIC/hadronization/colorless_shift_study.ipynb` (branch `oo_rhic_run`), the mechanism is on the
page "Colorless close-pair shift" (claude.ai artifact 1YMh9Mj4Lq2cYVwpbcrJxf).

## Motivation

- **The close-pair shift (CPS).** X-SCAPE's `ColorlessHadronization` gives every pair of partons with
  |Δp⃗| < 4 Λ_QCD = 0.8 GeV a 0.8 GeV p_z kick on the parton with the larger |p_z|, and nothing conserves the
  energy (`ColorlessHadronization.cc:459–537`). It runs in the positive pass and in the holes' pass.
- **Au+Au 200 GeV.** The CPS sets the agreement with the data: without it the hadron R_AA rises 4–5× and the
  charged-jet R_AA 2.5–3.3×. The hard partons are not kicked; their soft colour neighbours on the same string are,
  so the leading hadron loses the soft partons that joined it and shares the hard parton's momentum with more
  hadrons; the holes' hadrons are pushed out of the jet cone.
- **arXiv:2204.01163 App. C** says the CPS does not change single-hadron spectra, and the paper's LHC hadron
  R_AA reaches down to ~10 GeV. The CPS takes an absolute amount of p_T from a jet (soft partons, ~GeV), so its
  effect on R_AA should fall with p_T, and at the LHC the spectra are less steep (n ≈ 5–6 against 7–8.5 at RHIC).
- **This test:** the same events hadronized with and without the CPS, at the LHC, over p_T 5–300 GeV.

## Names

| name | |
|---|---|
| **CL+CPS** | Colorless with the close-pair shift (X-SCAPE's default, as in 2204.01163) |
| **CL** | Colorless without the shift (`<JetHadronization><close_pair_shift>0`) |
| **(job)** | the hadrons the job made itself: CL+CPS, one fragmentation per event |

CL+CPS and CL are re-hadronizations of the jobs' stored partons (`prod_OO_isr/rehadronize_colorless.py`,
10 fragmentations per event, |η| < 1.5 stored), Pb+Pb and p+p alike, each R_AA against the p+p reference
hadronized the same way.
""")

md(r"""
## The run

| | Pb+Pb 5.02 TeV, 0–10 % | p+p reference (PP19 at 5.02 TeV) |
|---|---|---|
| medium | TRENTo (SIMS MAP, Pb, normalization 19.8 → dN_ch/dη ≈ 1765 as ALICE) + free streaming (GPU) + 2+1D MUSIC; one hydro event for 28 jets (two per p̂_T window) | none |
| hard process | PythiaGun 5.02 TeV, p̂_T windows 5–7, 7–10, 10–14, 14–18, 18–23, 23–30, 30–40, 40–55, 55–80, 80–110, 110–150, 150–200, 200–280, 280–400 GeV; hardest partons \|y\| < 1 ("any") | the same windows and cut (offline) |
| energy loss | 2204.01163's Type 3: MATTER + LBT from τ = 0.6 fm/c, T_c 0.16 GeV, recoils and holes (`PbPb_SIMS_2d_AA22.xml`, from `config/AuAu_SIMS_2d_AA22_v2.xml`) | MATTER in vacuum (`config/pp19_5020.xml`) |
| hadronization | Colorless, `refs/hadronize_pp19_icdecays.xml`, decay level legacy (Pythia decays cτ < 10 mm in the job); `eCMforHadronization` 2510 as the paper's XML (the jobs themselves and a first re-hadronization: 5020, Section 7) | the same |
| statistics | 900 jobs × 280 = 252,000 events, 18,000 per window | 50 jobs × 8,400 = 420,000 events, 30,000 per window |
| time (GB10, 12 jobs in parallel, MPS) | 3.0 h | 0.3 h; re-hadronization of both, ×2: 1.0 h (each eCM) |

The bins of the R_AA stop where the p̂_T windows stop carrying them: the last window ends at 400 GeV, so
hadrons are shown to 165–250 GeV and jets to 250–316 GeV; the top bins miss some of the quenched yield from
p̂_T > 400 GeV and are biased low.
""")

code(r"""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({"figure.dpi": 90, "axes.grid": True, "grid.alpha": 0.3})
HERE = Path.cwd()
RES = HERE / "results"
L = Path(os.environ.get("PBPB_SHIFT_ROOT", os.path.expanduser("~/prod/PbPb_shift_scope/legacy")))
G = "*_hadrons_jet_frag.h5"
# eCMforHadronization 2510 (fake remnants at +-418 GeV), as 2204.01163's XML: rehad_ecm2510/; the first
# re-hadronization with the drivers' default, the collision energy 5020 (+-837 GeV): rehad/, and the job's own hadrons
SAMPLES = {"shift1": (L / "rehad_ecm2510/aa/shift1" / G, L / "rehad_ecm2510/pp/shift1" / G),
           "shift0": (L / "rehad_ecm2510/aa/shift0" / G, L / "rehad_ecm2510/pp/shift0" / G),
           "job": (L / "aa" / G, L / "pp" / G),
           "shift1_e5020": (L / "rehad/aa/shift1" / G, L / "rehad/pp/shift1" / G),
           "shift0_e5020": (L / "rehad/aa/shift0" / G, L / "rehad/pp/shift0" / G)}
NAME = {"shift1": "CL+CPS", "shift0": "CL", "job": "(job)", "shift1_e5020": "CL+CPS 5020", "shift0_e5020": "CL 5020"}
NAME_L = {"shift1": "CL+CPS: Colorless with the close-pair shift, n_frag 10",
          "shift0": "CL: Colorless without the shift, n_frag 10",
          "job": "(job): CL+CPS as produced in the job, n_frag 1, eCMforHadronization 5020",
          "shift1_e5020": "CL+CPS with eCMforHadronization 5020", "shift0_e5020": "CL with eCMforHadronization 5020"}
STY = {"shift1": ("C3", "o", "-"), "shift0": ("C2", "s", "-"), "job": ("0.35", "x", ":"),
       "shift1_e5020": ("C1", "^", "--"), "shift0_e5020": ("C9", "v", "--")}
R = {}
for tag, (ga, gp) in SAMPLES.items():
    fn = RES / f"pbpb_raa_{tag}.json"
    if not fn.exists():
        r = subprocess.run([sys.executable, "pbpb_raa.py", "--aa-glob", str(ga), "--pp-glob", str(gp), "--tag", tag, "-j", "12"],
                           capture_output=True, text=True)
        if r.returncode:
            print(tag, r.stderr[-800:]); continue
    R[tag] = json.loads(fn.read_text())
    d = R[tag]
    print(f"{NAME[tag]:7s} Pb+Pb {d['aa_events']:7d} events ({d['aa_files']} files, n_frag {d['aa_nfrag']:g}); "
          f"p+p {d['pp_events_in_cut']:7d} events in the cut (n_frag {d['pp_nfrag']:g})")
D = json.loads((HERE / "refs/lhc_raa.json").read_text())["sets"]
# JETSCAPE's own curves, arXiv:2204.01163 Fig. 6 (refs/jetscape_2204_fig6/extract_js_fig6.py): type3 (the final setting),
# type1, type2; panels had (CMS), fjet_R0.4_atlas, fjet_R0.4_alice_lead7
JS6 = json.loads((HERE / "refs/jetscape_2204_fig6/js_fig6.json").read_text())["panels"]
JSSTY = {"type3": ("C4", "-", "JETSCAPE 2204.01163 Fig. 6, Type 3 (final: running α_s × f(Q²), α_s^fix 0.3)"),
         "type1": ("C9", "--", "JETSCAPE Fig. 6, Type 1 (both α_s fixed, 0.25)"),
         "type2": ("C8", ":", "JETSCAPE Fig. 6, Type 2 (running α_s, α_s^fix 0.25)")}
def js_step(ax_, panel, t="type3", xmax=None, **kw):
    q = [r for r in JS6[panel][t] if xmax is None or r["lo"] < xmax]
    c, ls, lab = JSSTY[t]
    e = [q[0]["lo"]] + [r["hi"] for r in q]; v = [r["value"] for r in q]
    ax_.stairs(v, e, baseline=None, color=c, ls=ls, lw=1.8, label=lab, **kw)
# Au+Au 200 GeV, 0-10 %, the JS chain (JS T3-78k, 3D medium) hadronized both ways: the shift study's results
# (branch oo_rhic_run, analysis/OO-RHIC/results, local and git-ignored); left out where missing
AU = {}
for k, f in (("shift1", "cl_shift"), ("shift0", "cl_noshift")):
    p = HERE.parent / "OO-RHIC/results" / f"auau_raa_css_run1_{f}.json"
    if p.exists():
        AU[k] = json.loads(p.read_text())
print("Au+Au 200 GeV (JS T3-78k) for comparison:", "found" if len(AU) == 2 else "not found")

def model(tag, key, src=None):
    d = (src or R)[tag]["raa"][key]; e = np.array(d["edges"])
    return 0.5 * (e[1:] + e[:-1]), 0.5 * np.diff(e), np.array(d["raa"], float), np.array(d["err"], float)
def integ(tag, key, lo, hi, src=None):
    # sum of the yields over the bins in [lo, hi]; error from the bins' errors (bins taken as independent)
    d = (src or R)[tag]["raa"][key]; e = np.array(d["edges"])
    a = np.array(d.get("aa", d.get("auau"))); p = np.array(d["pp"]); er = np.array(d["err"])
    s = (e[:-1] >= lo - 1e-9) & (e[1:] <= hi + 1e-9)
    return a[s].sum() / p[s].sum(), np.sqrt(((er * p)[s] ** 2).sum()) / p[s].sum()
def wmean(tag, key, pts, lo, hi):
    # the mean R_AA of intervals (data points, steps of a curve) inside [lo, hi], each weighted by the model's p+p
    # yield in it (its bins' yields times the overlap fraction), as integ weighs the model's own bins
    d = R[tag]["raa"][key]; e = np.array(d["edges"]); p = np.array(d["pp"])
    s = [q for q in pts if q["lo"] >= lo - 1.6 and q["hi"] <= hi + 1.6]
    pw = lambda a, b: (np.clip(np.minimum(b, e[1:]) - np.maximum(a, e[:-1]), 0, None) / np.diff(e) * p).sum()
    w = np.array([pw(q["lo"], q["hi"]) for q in s])
    # the intervals must cover at least 80 % of the range's p+p yield (a curve or data set starting inside it does not)
    return float((w * np.array([q["value"] for q in s])).sum() / w.sum()) if s and w.sum() >= 0.8 * pw(lo, hi) else np.nan
def ratio(a, ea, b, eb):
    r = np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)
    return r, np.abs(r) * np.hypot(np.divide(ea, a, out=np.zeros_like(a), where=a != 0),
                                   np.divide(eb, b, out=np.zeros_like(b), where=b != 0))
def data(ax, name, color, marker, mfc=None, label=None, xmax=None):
    pts = [q for q in D[name]["points"] if q["hi"] > 4.7 and (xmax is None or q["lo"] < xmax)]
    for q in pts:
        ax.add_patch(plt.Rectangle((q["lo"], q["value"] - q["sys"]), q["hi"] - q["lo"], 2 * q["sys"],
                                   color=color, alpha=0.18, lw=0))
    x = [0.5 * (q["lo"] + q["hi"]) for q in pts]
    ax.errorbar(x, [q["value"] for q in pts], [q["stat"] for q in pts], fmt=marker, ms=5, color=color,
                mfc=mfc or color, label=label or D[name]["label"])
PANELS = [("had", "charged hadrons |η|<1", (4.5, 260), True),
          ("chjet_R0.2", "charged jets R=0.2 |η|<0.7", (10, 250), True),
          ("chjet_R0.4", "charged jets R=0.4 |η|<0.5", (10, 250), True),
          ("fjet_R0.4", "full jets R=0.4 |η|<1.0", (20, 316), True)]
""")

md(r"""
## 1. What the shift adds: hadrons per fragmentation

Per p̂_T window, the mean number of the hadrons stored (|η| < 1.5) per fragmentation and their summed p_T, for the
positive pass (the jet, its recoils, Pythia's ISR and MPI partons) and the negative pass (the holes, hadronized
into hadrons with pstat −1 and subtracted). Left: Pb+Pb; right: p+p (no holes).
""")

code(r"""
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
for tag in ("shift1", "shift0"):
    c, mk, _ = STY[tag]
    if tag not in R:
        continue
    for side, ls, mfc in (("aa", "-", c), ("pp", "--", "white")):
        m = R[tag][f"mult_{side}"]
        x = [np.sqrt(q["window"][0] * q["window"][1]) for q in m]
        sys_ = "Pb+Pb" if side == "aa" else "p+p"
        ax[0].plot(x, [q["pos_per_frag"] for q in m], mk + ls, color=c, mfc=mfc, label=f"{sys_}, {NAME[tag]}: positive hadrons")
        ax[1].plot(x, [q["pos_pt_per_frag"] for q in m], mk + ls, color=c, mfc=mfc, label=f"{sys_}, {NAME[tag]}: positive hadrons")
        if side == "aa":
            ax[0].plot(x, [q["neg_per_frag"] for q in m], mk + ":", color=c, mfc="0.8", label=f"Pb+Pb, {NAME[tag]}: hole hadrons")
            ax[1].plot(x, [q["neg_pt_per_frag"] for q in m], mk + ":", color=c, mfc="0.8", label=f"Pb+Pb, {NAME[tag]}: hole hadrons")
if "shift1" in R and "shift0" in R:
    for side, sys_, mk in (("aa", "Pb+Pb", "o"), ("pp", "p+p", "s")):
        m1, m0 = R["shift1"][f"mult_{side}"], R["shift0"][f"mult_{side}"]
        x = [np.sqrt(q["window"][0] * q["window"][1]) for q in m1]
        ax[2].plot(x, [a["pos_pt_per_frag"] - b["pos_pt_per_frag"] for a, b in zip(m1, m0)], mk + "-", color="C3",
                   label=f"{sys_}: positive hadrons, CL+CPS − CL")
        if side == "aa":
            ax[2].plot(x, [a["neg_pt_per_frag"] - b["neg_pt_per_frag"] for a, b in zip(m1, m0)], mk + ":", color="C0",
                       label="Pb+Pb: hole hadrons, CL+CPS − CL")
for a_, yl, t in zip(ax, ("hadrons per fragmentation (|η|<1.5)", "Σ p_T per fragmentation [GeV] (|η|<1.5)",
                          "Σ p_T added by the shift [GeV] (|η|<1.5)"),
                     ("multiplicity", "summed p_T", "the shift's addition")):
    a_.set_xscale("log"); a_.set_xlabel(r"$\hat p_T$ window (geometric centre) [GeV]"); a_.set_ylabel(yl); a_.set_title(t, fontsize=10)
ax[0].set_yscale("log"); ax[1].set_yscale("log")
ax[0].legend(fontsize=7); ax[2].legend(fontsize=7); ax[2].axhline(0, color="k", lw=0.8)
fig.suptitle("Figure 1. Hadrons per fragmentation per p̂_T window, Pb+Pb 0–10 % and p+p (model, not vetted)", fontsize=11)
fig.tight_layout(); plt.show()
if "shift1" in R and "shift0" in R:
    print("window      Pb+Pb pos  CL+CPS / CL     holes CL+CPS / CL     p+p pos CL+CPS / CL   (hadrons per fragmentation; Σ pT [GeV])")
    for a, b, c_, d_ in zip(R["shift1"]["mult_aa"], R["shift0"]["mult_aa"], R["shift1"]["mult_pp"], R["shift0"]["mult_pp"]):
        w = a["window"]
        print(f"{w[0]:5g}-{w[1]:<5g} {a['pos_per_frag']:6.0f} / {b['pos_per_frag']:4.0f} ({a['pos_pt_per_frag']:5.0f} / {b['pos_pt_per_frag']:5.0f})"
              f"   {a['neg_per_frag']:5.0f} / {b['neg_per_frag']:4.0f} ({a['neg_pt_per_frag']:4.0f} / {b['neg_pt_per_frag']:4.0f})"
              f"   {c_['pos_per_frag']:5.0f} / {d_['pos_per_frag']:4.0f} ({c_['pos_pt_per_frag']:5.0f} / {d_['pos_pt_per_frag']:5.0f})")
""")

md(r"""
## 2. The spectra behind the R_AA: p+p and Pb+Pb, hadronized each way

Every R_AA below divides a Pb+Pb spectrum by the p+p reference hadronized the same way; both are shown here.
Pb+Pb is one hard scattering per event in the normalization of p+p (σ_window / N_window per event), so
spectrum(Pb+Pb) / spectrum(p+p) is R_AA directly. Holes are subtracted (Pb+Pb).

Rows: the cross section per p_T bin in the acceptance; the ratio to CL+CPS (not drawn there itself); n_eff per
bin, the effective number of equally weighted events (Σw)²/Σw² — below ~20 (dashed) a few heavily weighted
events from low p̂_T windows carry the bin and its error is unreliable. The ratio errors treat the samples as
independent; all hadronizations fragment the same partons, so the true errors of the ratios are smaller.
""")

code(r"""
def spec(tag, key, side):
    d = R[tag]["raa"][key]; e = np.array(d["edges"]); y = np.array(d[side], float); ey = np.array(d[f"{side}_err"], float)
    return e, y / np.diff(e), ey / np.diff(e), np.array(d[f"neff_{side}"], float)
def spectra_fig(side, title):
    fig, ax = plt.subplots(3, 4, figsize=(20, 9), sharex="col", gridspec_kw={"height_ratios": [2, 1, 1]})
    for tag in ("shift1", "shift0", "job"):
        if tag not in R or "shift1" not in R:
            continue
        c, mk, _ = STY[tag]
        for j, (key, t, xl, logx) in enumerate(PANELS):
            e, y, ey, n = spec(tag, key, side); _, yb, eyb, _ = spec("shift1", key, side)
            x, xe = 0.5 * (e[1:] + e[:-1]), 0.5 * np.diff(e)
            ok = y > 0
            ax[0, j].errorbar(x[ok], y[ok], ey[ok], xe[ok], fmt=mk, ms=4, color=c, label=NAME_L[tag])
            if tag != "shift1":
                r, er = ratio(y, ey, yb, eyb)
                ax[1, j].errorbar(x, r, er, xe, fmt=mk, ms=4, color=c, label=f"{NAME[tag]} / CL+CPS")
            ax[2, j].plot(x[n > 0], n[n > 0], mk + "-", ms=4, lw=0.8, color=c, label=NAME[tag])
    for j, (key, t, xl, logx) in enumerate(PANELS):
        ax[0, j].set_yscale("log"); ax[0, j].set_title(t, fontsize=10)
        ax[1, j].axhline(1, color="k", lw=0.8); ax[1, j].set_ylim(*((0, 3) if side == "aa" else (0.7, 1.3)))
        ax[2, j].set_yscale("log"); ax[2, j].axhline(20, color="k", lw=0.8, ls="--"); ax[2, j].set_xlabel(r"$p_T$ [GeV]")
        ax[2, j].set_xlim(*xl)
        if logx:
            ax[2, j].set_xscale("log")
    ax[0, 0].set_ylabel(r"d$\sigma$/d$p_T$ in the acceptance [mb/GeV]"); ax[1, 0].set_ylabel("ratio to CL+CPS")
    ax[2, 0].set_ylabel("n_eff per bin"); ax[0, 0].legend(fontsize=7, loc="lower left")
    ax[1, 0].legend(fontsize=7); ax[2, 0].plot([], [], "k--", lw=0.8, label="n_eff = 20"); ax[2, 0].legend(fontsize=7)
    fig.suptitle(title, fontsize=11); fig.tight_layout(); plt.show()
spectra_fig("pp", "Figure 2a. p+p 5.02 TeV (PP19), hadronized each way (model, not vetted)")
spectra_fig("aa", "Figure 2b. Pb+Pb 5.02 TeV 0–10 %, holes subtracted, hadronized each way (model, not vetted)")
""")

md(r"""
## 3. R_AA against the LHC data

Data: CMS charged hadrons 0–10 % (|η| < 1, 1611.01664) and ALICE 0–5 % / 5–10 % (|η| < 0.8, 1802.09145);
ALICE charged jets 0–10 % with the ML background subtraction (|η_jet| < 0.9 − R, no leading-track cut,
2303.00592); ATLAS jets R = 0.4, 0–10 %, |y| < 2.8 (1805.05635). Bars: statistical errors; boxes:
point-to-point systematic errors; the normalisation uncertainties (T_AA, luminosity, a few %) are not drawn.

Model: each hadronization against its own p+p reference, holes subtracted. The model's full jets are at
|η| < 1.0 (the hadrons are stored to |η| < 1.5); ATLAS measures |y| < 2.8 and finds R_AA nearly independent of
|y| there.
""")

code(r"""
fig, ax = plt.subplots(1, 4, figsize=(21, 5))
data(ax[0], "cms_h_0_10", "k", "o")
data(ax[0], "alice_h_0_5", "navy", "D", mfc="navy"); data(ax[0], "alice_h_5_10", "navy", "D", mfc="white")
data(ax[1], "alice_chjet_R0.2", "k", "*"); data(ax[2], "alice_chjet_R0.4", "k", "*")
data(ax[3], "atlas_jet_R0.4", "k", "s")
js_step(ax[0], "had", xmax=260); js_step(ax[3], "fjet_R0.4_atlas", xmax=320)
for tag in ("shift1", "shift0", "job"):
    if tag not in R:
        continue
    c, mk, ls = STY[tag]
    for j, (key, t, xl, logx) in enumerate(PANELS):
        x, xe, r, e = model(tag, key)
        ok = (x > xl[0]) & (x < xl[1])
        ax[j].errorbar(x[ok], r[ok], e[ok], xe[ok], fmt=mk + ls, ms=4, color=c, label=NAME_L[tag])
for a_, (key, t, xl, logx) in zip(ax, PANELS):
    a_.set_title(t, fontsize=10); a_.set_xlim(*xl); a_.set_ylim(0, 1.6); a_.axhline(1, color="k", lw=0.8)
    a_.set_xlabel(r"$p_T$ [GeV]")
    if logx:
        a_.set_xscale("log")
ax[0].set_ylabel(r"$R_{AA}$")
for a_ in ax:
    a_.legend(fontsize=7, loc="upper left")
fig.suptitle("Figure 3. Pb+Pb 5.02 TeV 0–10 %: R_AA with and without the close-pair shift, against CMS, ALICE and ATLAS (model, not vetted)", fontsize=11)
fig.tight_layout(); plt.show()
""")

md(r"""
### 3b. Against the paper's own curves: the three q̂ settings

2204.01163 compares three q̂ formulations (Sec. III A): **Type 1**, HTL q̂ with both α_s fixed; **Type 2**, one α_s
running at 2ET; **Type 3**, Type 2 × the virtuality factor f(Q²) above Q_sw — the final setting, α_s^fix = 0.3
(Types 1 and 2 are tuned to α_s^fix = 0.25). This run is **Type 3** exactly as the paper's published XML
(JETSCAPE `config/publications_config/arXiv_2204.01163`): Matter `QhatParametrizationType` 5, α_s 0.3, qhatA 10,
qhatB 100, Q0 2 GeV, T_c 0.16 GeV; LBT α_s 0.3 with `run_alphas` 1; τ₀ 0.6 fm/c. The hadronization too: CL+CPS and CL
have the paper's `eCMforHadronization` 2510 (Colorless's fake remnants at ±418 GeV; our drivers' default is the
collision energy, 5020, ±837 GeV: Section 7 compares).

The curves are read from the vector Fig. 6 (`refs/jetscape_2204_fig6/extract_js_fig6.py`; check: the data points read
the same way fall on HEPData's values to 0.001). The paper's charged-hadron curve starts at 9.6 GeV. Bottom: this run
(CL+CPS) / the paper's Type 3.
""")

code(r"""
fig, ax = plt.subplots(2, 2, figsize=(14, 7.5), sharex="col", gridspec_kw={"height_ratios": [2, 1]})
data(ax[0, 0], "cms_h_0_10", "k", "o", xmax=260); data(ax[0, 1], "atlas_jet_R0.4", "k", "s", xmax=330)
for j, (key, panel, xl) in enumerate((("had", "had", (8, 260)), ("fjet_R0.4", "fjet_R0.4_atlas", (90, 330)))):
    for t in ("type3", "type1", "type2"):
        js_step(ax[0, j], panel, t, xmax=xl[1])
    for tag in ("shift1", "shift0"):
        if tag not in R:
            continue
        c, mk, ls = STY[tag]
        x, xe, r, e = model(tag, key); ok = (x > xl[0]) & (x < xl[1])
        ax[0, j].errorbar(x[ok], r[ok], e[ok], xe[ok], fmt=mk, ms=4, color=c, label=NAME_L[tag])
    # ratio to Type 3, bin by bin where the bins coincide
    q = {(round(r_["lo"], 1), round(r_["hi"], 1)): r_["value"] for r_ in JS6[panel]["type3"]}
    x, xe, r, e = model("shift1", key); d = R["shift1"]["raa"][key]; E = d["edges"]
    rr = [(x[i], xe[i], r[i] / q[(round(E[i], 1), round(E[i + 1], 1))], e[i] / q[(round(E[i], 1), round(E[i + 1], 1))])
          for i in range(len(x)) if (round(E[i], 1), round(E[i + 1], 1)) in q and xl[0] < x[i] < xl[1]]
    if rr:
        a_ = np.array(rr)
        ax[1, j].errorbar(a_[:, 0], a_[:, 2], a_[:, 3], a_[:, 1], fmt="o", ms=4, color="C3", label="this run, CL+CPS / JETSCAPE Type 3")
    ax[0, j].set_ylim(0, 1.4); ax[0, j].axhline(1, color="k", lw=0.8); ax[0, j].set_xscale("log"); ax[0, j].set_xlim(*xl)
    ax[1, j].set_ylim(0.6, 1.4); ax[1, j].axhline(1, color="k", lw=0.8); ax[1, j].set_xlabel(r"$p_T$ [GeV]")
    ax[0, j].legend(fontsize=7, loc="upper left"); ax[1, j].legend(fontsize=7, loc="upper left")
ax[0, 0].set_title("charged hadrons |η|<1 (model) vs CMS 0–10 %", fontsize=10)
ax[0, 1].set_title("full jets R=0.4: model |η|<1.0, JETSCAPE and ATLAS |y|<2.8", fontsize=10)
ax[0, 0].set_ylabel(r"$R_{AA}$"); ax[1, 0].set_ylabel("this run / JETSCAPE Type 3")
fig.suptitle("Figure 3b. This run against JETSCAPE's published Pb+Pb curves (2204.01163 Fig. 6, three q̂ types) (model, not vetted)", fontsize=11)
fig.tight_layout(); plt.show()
for key, panel, rng in (("had", "had", ((9.6, 19.2), (19.2, 48), (48, 103.6), (103.6, 165), (165, 250))),
                        ("fjet_R0.4", "fjet_R0.4_atlas", ((100, 199), (199, 316)))):
    for lo, hi in rng:
        v = wmean("shift1", key, JS6[panel]["type3"], lo, hi)
        a, ea = integ("shift1", key, lo, hi)
        print(f"{key:10s} {lo:5g}-{hi:<5g}  this run CL+CPS {a:.3f}±{ea:.3f}   JETSCAPE Type 3 (p+p-weighted) {v:.3f}   ratio {a / v:.2f}")
""")

md(r"""
### 3c. ALICE's leading-track cut

ALICE's full jets (1909.09718: |η_jet| < 0.7 − R, a leading charged track above 5 GeV for R = 0.2 and 7 GeV for R = 0.4,
in Pb+Pb and in the p+p reference) and ALICE's charged jets with the area-based subtraction (2303.00592, the same cuts;
the main ML results in Fig. 3 have none). The model applies the same cut to both systems: a positive charged hadron
above the threshold within ΔR < R of the axis (the hole subtraction does not move it). 2204.01163 Fig. 6 compares its
R = 0.4 full jets with this ALICE measurement; its three curves are drawn.
""")

code(r"""
LPAN = [("fjet_R0.2_lead5", "alice_fjet_R0.2_lead5", None, "full jets R=0.2 |η|<0.5, lead > 5 GeV"),
        ("fjet_R0.4_lead7", "alice_fjet_R0.4_lead7", "fjet_R0.4_alice_lead7", "full jets R=0.4 |η|<0.3, lead > 7 GeV"),
        ("chjet_R0.2_lead5", "alice_chjet_R0.2_ab_lead5", None, "charged jets R=0.2 |η|<0.7, lead > 5 GeV"),
        ("chjet_R0.4_lead7", "alice_chjet_R0.4_ab_lead7", None, "charged jets R=0.4 |η|<0.5, lead > 7 GeV")]
fig, ax = plt.subplots(1, 4, figsize=(21, 5))
for a_, (key, dn, jsp, t) in zip(ax, LPAN):
    data(a_, dn, "k", "*" if "chjet" in key else "D")
    if jsp:
        for tt in ("type3", "type1", "type2"):
            js_step(a_, jsp, tt)
    for tag in ("shift1", "shift0", "job"):
        if tag not in R or key not in R[tag]["raa"]:
            continue
        c, mk, ls = STY[tag]
        x, xe, r, e = model(tag, key); ok = (x > 25) & (x < 210)
        a_.errorbar(x[ok], r[ok], e[ok], xe[ok], fmt=mk + ls, ms=4, color=c, label=NAME_L[tag])
    a_.set_title(t, fontsize=10); a_.set_xlim(25, 210); a_.set_ylim(0, 1.4); a_.axhline(1, color="k", lw=0.8)
    a_.set_xlabel(r"$p_T$ [GeV]"); a_.legend(fontsize=7, loc="upper left")
ax[0].set_ylabel(r"$R_{AA}$")
fig.suptitle("Figure 3c. Pb+Pb 5.02 TeV 0–10 % with ALICE's leading-track cut (both systems), against ALICE and 2204.01163 Fig. 6 (model, not vetted)", fontsize=11)
fig.tight_layout(); plt.show()
print(f"{'observable':18s} {'pT':>9s}  {'CL+CPS':>11s}  {'CL':>11s}  {'(job)':>11s}  data  JETSCAPE Type 3")
for key, dn, jsp, t in LPAN:
    for lo, hi in ((40, 70), (60, 100), (100, 140)):
        v = {tg: integ(tg, key, lo, hi) for tg in R if key in R[tg]["raa"]}
        dm = wmean("shift1", key, D[dn]["points"], lo, hi)
        jv = wmean("shift1", key, JS6[jsp]["type3"], lo, hi) if jsp else np.nan
        mod = "  ".join(f"{v[tg][0]:.3f}±{v[tg][1]:.3f}" if tg in v else "     -     " for tg in ("shift1", "shift0", "job"))
        print(f"{key:18s} {lo:4g}-{hi:<4g}  {mod}  {dm:5.2f}  {jv:5.2f}")
""")

md(r"""
## 4. The shift's effect against p_T, LHC and RHIC

R_AA(CL+CPS) / R_AA(CL) per bin: the factor by which the shift lowers R_AA. Each R_AA is against its own p+p
reference, so the shift's (small) effect in p+p cancels in part. Filled: Pb+Pb 5.02 TeV (this run); open: Au+Au
200 GeV, 0–10 %, the JS chain (JS T3-78k: 3D medium, MATTER + LBT Type 3, Colorless, n_frag 10; the shift study
on branch `oo_rhic_run`) in its observables (h± |η| < 1, charged jets |η| < 1 − R without STAR's
leading-track cut, full jets R = 0.4 |η| < 0.5). The errors treat the two hadronizations as independent;
they fragment the same partons, so the true errors are smaller.

The dotted line is the expectation for an *absolute* loss Δ from every jet or hadron, with a power-law spectrum
dσ/dp_T ∝ p_T^−n: ratio ≈ (1 + Δ/p_T)^−(n−1) — shown for Δ = 1.5 GeV and n = 5.5 (LHC) and 8 (RHIC), only to
show the shape; Δ and n are not fitted.
""")

code(r"""
fig, ax = plt.subplots(1, 4, figsize=(21, 4.8))
for j, (key, t, xl, logx) in enumerate(PANELS):
    if "shift1" in R and "shift0" in R:
        x, xe, a, ea = model("shift1", key); _, _, b, eb = model("shift0", key)
        r, er = ratio(a, ea, b, eb); ok = (x > xl[0]) & (x < xl[1])
        ax[j].errorbar(x[ok], r[ok], er[ok], xe[ok], fmt="o-", ms=5, color="C3", label="Pb+Pb 5.02 TeV 0–10 %")
        x, xe, a, ea = model("job", key); _, _, b, eb = model("shift0", key)
        r, er = ratio(a, ea, b, eb)
        ax[j].errorbar(x[ok], r[ok], er[ok], xe[ok], fmt="x:", ms=5, color="0.35", label="Pb+Pb, (job) / CL")
    if len(AU) == 2:
        x, xe, a, ea = model("shift1", key, AU); _, _, b, eb = model("shift0", key, AU)
        r, er = ratio(a, ea, b, eb)
        ax[j].errorbar(x, r, er, xe, fmt="o--", ms=5, color="C0", mfc="white", label="Au+Au 200 GeV 0–10 % (JS T3-78k)")
    pt = np.geomspace(5, 320, 100)
    for n, ls, lab in ((5.5, ":", "LHC"), (8.0, "-.", "RHIC")):
        ax[j].plot(pt, (1 + 1.5 / pt) ** -(n - 1), "k", ls=ls, lw=0.9, label=f"(1+Δ/p_T)^−(n−1), Δ=1.5 GeV, n={n:g} ({lab})")
    ax[j].set_title(t + " (Au+Au: its own acceptance)", fontsize=9); ax[j].set_xscale("log"); ax[j].set_xlim(4.5, xl[1])
    ax[j].set_ylim(0, 1.3); ax[j].axhline(1, color="k", lw=0.8); ax[j].set_xlabel(r"$p_T$ [GeV]")
ax[0].set_ylabel(r"$R_{AA}$(CL+CPS) / $R_{AA}$(CL)")
for a_ in ax:
    a_.legend(fontsize=7, loc="lower right")
fig.suptitle("Figure 4. The close-pair shift's factor on R_AA against p_T: Pb+Pb 5.02 TeV and Au+Au 200 GeV (model, not vetted)", fontsize=11)
fig.tight_layout(); plt.show()
""")

md(r"""
## 5. The holes: R_AA with and without the subtraction

Colorless hadronizes the holes in a second pass and subtracts those hadrons (2204.01163 eq. 28): from the
spectra, and from the jets within R of the axis. The shift kicks the holes' soft partons too, which pushes the
hole hadrons out of the cone, so the subtraction shrinks with the shift. Top: R_AA without (open, dashed) and
with (filled) the subtraction; bottom: subtracted / unsubtracted, i.e. how much the subtraction removes.
""")

code(r"""
fig, ax = plt.subplots(2, 4, figsize=(21, 7), sharex="col", gridspec_kw={"height_ratios": [2, 1]})
for tag in ("shift1", "shift0"):
    if tag not in R:
        continue
    c, mk, _ = STY[tag]
    for j, (key, t, xl, logx) in enumerate(PANELS):
        x, xe, r, e = model(tag, key); _, _, r0, e0 = model(tag, key + "_raw")
        ok = (x > xl[0]) & (x < xl[1])
        ax[0, j].errorbar(x[ok], r[ok], e[ok], xe[ok], fmt=mk + "-", ms=4, color=c, label=f"{NAME[tag]}, holes subtracted")
        ax[0, j].errorbar(x[ok], r0[ok], e0[ok], xe[ok], fmt=mk + "--", ms=4, color=c, mfc="white", label=f"{NAME[tag]}, not subtracted")
        q = np.divide(r, r0, out=np.full_like(r, np.nan), where=r0 > 0)
        ax[1, j].plot(x[ok], q[ok], mk + "-", ms=4, color=c, label=f"{NAME[tag]}: subtracted / not")
for j, (key, t, xl, logx) in enumerate(PANELS):
    ax[0, j].set_title(t, fontsize=10); ax[0, j].set_ylim(0, 1.6); ax[0, j].axhline(1, color="k", lw=0.8)
    ax[1, j].set_ylim(0.5, 1.1); ax[1, j].axhline(1, color="k", lw=0.8); ax[1, j].set_xlabel(r"$p_T$ [GeV]")
    ax[1, j].set_xlim(*xl)
    if logx:
        ax[1, j].set_xscale("log")
ax[0, 0].set_ylabel(r"$R_{AA}$"); ax[1, 0].set_ylabel("subtracted / not")
ax[0, 0].legend(fontsize=7, loc="upper left"); ax[1, 0].legend(fontsize=7, loc="lower right")
fig.suptitle("Figure 5. The holes' subtraction with and without the shift, Pb+Pb 5.02 TeV 0–10 % (model, not vetted)", fontsize=11)
fig.tight_layout(); plt.show()
""")

md(r"""
## 6. Integrated R_AA

R_AA over p_T ranges (sum of the Pb+Pb yields over the sum of the p+p yields in the bins inside the range), and
data where the experiments measure in the range (the data points inside it, each weighted by the model's p+p
yield in its bin, as the model's own bins are; an unweighted mean favours the sparse high-p_T end). Au+Au 200 GeV
(JS T3-78k) in its own ranges for comparison.
""")

code(r"""
RANGES = [("had", 9.6, 19.2), ("had", 19.2, 48.0), ("had", 48.0, 103.6), ("had", 103.6, 165.0),
          ("chjet_R0.2", 20, 40), ("chjet_R0.2", 40, 70), ("chjet_R0.2", 70, 140),
          ("chjet_R0.4", 30, 50), ("chjet_R0.4", 50, 85), ("chjet_R0.4", 85, 140),
          ("fjet_R0.4", 40, 100), ("fjet_R0.4", 100, 199), ("fjet_R0.4", 199, 316)]
DSET = {"had": ["cms_h_0_10", "alice_h_0_5"], "chjet_R0.2": ["alice_chjet_R0.2"], "chjet_R0.4": ["alice_chjet_R0.4"],
        "fjet_R0.4": ["atlas_jet_R0.4"]}
def dmean(name, lo, hi, key):
    v = wmean("shift1", key, D[name]["points"], lo, hi)
    return f"{v:.2f}" if np.isfinite(v) else " -  "
print(f"{'observable':12s} {'pT [GeV]':>12s}   {'CL+CPS':>11s}  {'CL':>11s}  {'(job)':>11s}  {'CL+CPS/CL':>9s}   data")
for key, lo, hi in RANGES:
    v = {t: integ(t, key, lo, hi) for t in R}
    rat = v["shift1"][0] / v["shift0"][0] if "shift1" in v and "shift0" in v else np.nan
    ds = "  ".join(f"{D[n]['label'].split(',')[0]} {dmean(n, lo, hi, key)}" for n in DSET[key])
    print(f"{key:12s} {lo:5g}-{hi:<6g}   " + "  ".join(f"{v[t][0]:.3f}±{v[t][1]:.3f}" if t in v else "     -     "
                                                     for t in ("shift1", "shift0", "job")) + f"  {rat:9.2f}   {ds}")
if len(AU) == 2:
    print("\nAu+Au 200 GeV 0-10 %, JS T3-78k (Colorless, n_frag 10), its own acceptances:")
    for key, lo, hi in (("had", 10, 25), ("chjet_R0.2", 16, 30), ("chjet_R0.4", 16, 30), ("fjet_R0.4", 15, 50)):
        a, b = integ("shift1", key, lo, hi, AU), integ("shift0", key, lo, hi, AU)
        print(f"{key:12s} {lo:5g}-{hi:<6g}   {a[0]:.3f}±{a[1]:.3f}  {b[0]:.3f}±{b[1]:.3f}  CL+CPS/CL {a[0] / b[0]:.2f}")
""")

md(r"""
## 7. `eCMforHadronization`: 2510 (the paper's) against 5020 (our drivers' default)

Colorless closes a string that has a free colour end with a fake beam remnant of momentum eCMforHadronization / 6
along the beam (`ColorlessHadronization.cc:58`): ±418 GeV with 2510, ±837 GeV with 5020. The same stored partons
re-hadronized both ways (`rehadronize_colorless.py --ecm-hadronization 2510`, and the first re-hadronization at the
drivers' default), each R_AA against its own p+p reference. Ratio R_AA(2510) / R_AA(5020), bars: the two statistical
errors in quadrature (the fragmentations differ, the events are the same, so this overstates the error a little).
""")

code(r"""
KEYS6 = (("had", "h±, |η| < 1"), ("chjet_R0.2", "charged jets R = 0.2"), ("chjet_R0.4", "charged jets R = 0.4"),
         ("fjet_R0.4", "full jets R = 0.4"), ("fjet_R0.4_lead7", "full jets R = 0.4, lead > 7 GeV"))
if all(t in R for t in ("shift1", "shift0", "shift1_e5020", "shift0_e5020")):
    fig, ax = plt.subplots(1, len(KEYS6), figsize=(4 * len(KEYS6), 3.8), sharey=True)
    for a_, (key, t) in zip(ax, KEYS6):
        for new, old, c, m, lab in (("shift1", "shift1_e5020", "C3", "o", "CL+CPS"), ("shift0", "shift0_e5020", "C2", "s", "CL")):
            x, xe, a, ea = model(new, key); _, _, b, eb = model(old, key)
            ok = np.isfinite(a) & np.isfinite(b) & (b > 0)
            r_ = a[ok] / b[ok]; er = r_ * np.hypot(ea[ok] / a[ok], eb[ok] / b[ok])
            a_.errorbar(x[ok] * (1.03 if new == "shift0" else 1.0), r_, er, xe[ok] if new == "shift1" else None, fmt=m, ms=4,
                        color=c, label=f"{lab}: 2510 / 5020")
        a_.axhline(1, color="k", lw=0.8); a_.set_xscale("log"); a_.set_title(t, fontsize=10)
        a_.set_xlabel(r"$p_T$ [GeV]"); a_.set_ylim(0.6, 1.4)
    ax[0].set_ylabel(r"$R_{AA}$(2510) / $R_{AA}$(5020)"); ax[0].legend(fontsize=7)
    fig.suptitle("Figure 6. eCMforHadronization 2510 against 5020: the ratio of R_AA (model, not vetted)", fontsize=11)
    fig.tight_layout(); plt.show()
    print("integrated R_AA, 2510 / 5020:")
    for key, lo, hi in (("had", 9.6, 19.2), ("had", 19.2, 48.0), ("had", 48.0, 103.6), ("had", 103.6, 165.0),
                        ("chjet_R0.2", 20, 50), ("chjet_R0.4", 50, 140), ("fjet_R0.4", 100, 199), ("fjet_R0.4_lead7", 60, 140)):
        row = []
        for new, old in (("shift1", "shift1_e5020"), ("shift0", "shift0_e5020")):
            a, ea = integ(new, key, lo, hi); b, eb = integ(old, key, lo, hi)
            row.append(f"{a:.3f}/{b:.3f} = {a / b:.3f} ± {a / b * np.hypot(ea / a, eb / b):.3f}")
        print(f"  {key:16s} {lo:6.1f}-{hi:6.1f} GeV   CL+CPS {row[0]}   CL {row[1]}")
else:
    print("missing:", [t for t in ("shift1", "shift0", "shift1_e5020", "shift0_e5020") if t not in R])
""")

md(r"""
## Reading

*(Written after the run; model results, not vetted. CL+CPS and CL with eCMforHadronization 2510, as the paper's
XML. Data and the paper's curves averaged over a range with the model's p+p yield as weights, as the model's own
bins are, Section 6.)*

- **With the shift (X-SCAPE's default, as in 2204.01163) the chain gives the paper's LHC results.** Charged hadrons
  0.25 / 0.42 / 0.64 / 0.79 at 10–19 / 19–48 / 48–104 / 104–165 GeV: the paper's Type 3 curve at 10–48 GeV (ratio
  0.98, 1.00), 14–20 % above it at 48–165 GeV. CMS gives 0.21 / 0.34 / 0.59 / 0.77: the chain and the paper
  both lie ~20 % above CMS at 10–48 GeV, the chain agrees with it above. Full jets R = 0.4 0.43 (100–199 GeV) and
  0.54 (199–316 GeV), ATLAS 0.46 and 0.56 (the paper's curve 0.49 and 0.59). Charged jets agree with ALICE at
  20–40 GeV (R = 0.2: 0.26 vs 0.24) and lie above it at higher p_T (R = 0.4, 85–140 GeV: 0.49 vs 0.36). The medium
  differs from the paper's (TRENTo + free streaming + MUSIC instead of VISHNU); the energy loss is the same.
- **Without the shift the hadrons are not suppressed at all.** R_AA = 1.28 / 1.01 / 0.95 / 1.03 in the same ranges
  (≈ 1 from 15 to 250 GeV), 2.5 at 5 GeV (8.6 before the hole subtraction). Charged jets 0.63–0.75, full jets
  0.55–0.74.
- **The shift's factor rises with p_T but stays well below 1:** hadrons 0.20 / 0.41 / 0.67 / 0.77 (≈ 0.8 up to 250 GeV),
  charged jets 0.39–0.66, full jets 0.50–0.74. At the same p_T it is RHIC's: hadrons 0.20 at 10–19 GeV here, 0.23 at
  10–25 GeV in Au+Au 200 GeV; jets 0.39–0.42 at 20–50 GeV here, 0.32 at 16–30 GeV there. The estimate before this
  run (toy jet, fixed soft cloud: the factor fades to ~1 above 50 GeV) is wrong. In Pb+Pb the soft material grows
  with the jet (4,450 kicks per event at p̂_T 18–23 GeV, 11,500 at 150–200 GeV, emulator), and the no-shift R_AA
  stays at ~1.
- **ALICE's leading-track cut (Fig. 3c).** Full jets (1909.09718), R = 0.4: 0.33 / 0.41 at 60–100 / 100–140 GeV, on the
  paper's curve (0.34 / 0.43); both ~0.1 below ALICE (0.45 / 0.49), inside its systematic boxes. R = 0.2:
  0.32 / 0.39 / 0.48 at 40–70 / 60–100 / 100–140 GeV against 0.39 / 0.46 / 0.50. Charged jets with the area-based
  subtraction (2303.00592): R = 0.2 0.03–0.05 above ALICE, R = 0.4 0.07–0.10 above (60–140 GeV), as for the ML results. Without
  the shift every one of them is at 0.60–0.79.
- **eCMforHadronization (Section 7, Fig. 6).** 2510 and 5020 give the same R_AA, with and without the shift: integrated ratios
  0.98–1.00 ± 0.02–0.04, bins within 1–2 %. The fake remnants' momentum does not matter here.
- **Controls.** p+p with and without the shift agrees within 3 % in every bin. The job's own hadrons (CL+CPS, one
  fragmentation, eCM 5020) agree with the re-hadronization with the shift within the statistical errors.
- **So 2204.01163 App. C.1's statement fails at the LHC too**, at every p_T up to 250 GeV: the paper's LHC hadron
  and jet R_AA rest on the shift. Without it, Colorless gives the medium's energy loss back to the leading
  hadrons, and there is no hadron suppression from 15 to 250 GeV. The shift removes that and lands on the data.
  Which of the two is closer to the physical hadronization of a quenched jet is open. The parton-level reference
  (Au+Au: jet R_AA 0.31, between CL+CPS 0.25 and CL 0.78) is not yet made for Pb+Pb.
- **The physics of the default alone**, RHIC and LHC side by side, the dN_ch/dη normalisation and the p+p
  reference against the p+p data: `pbpb_validation.ipynb`.
""")


def main():
    for i, c in enumerate(CELLS):
        c["id"] = f"cell-{i:02d}"
    nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = HERE / "pbpb_shift_lhc.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print("->", out)


if __name__ == "__main__":
    main()
