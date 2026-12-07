#!/usr/bin/env python3
"""
analysis/PbPb-LHC/make_pbpb_validation_nb.py -- writes pbpb_validation.ipynb (source without outputs): the physics
companion of pbpb_shift_lhc.ipynb.  One setting only, the default: JETSCAPE's 2+1D soft chain with the SIMS tune
and our dN_ch/deta normalisation, AA22's Type 3 energy loss (arXiv:2204.01163), Colorless with the close-pair shift
(eCMforHadronization 2510, as the paper's XML), PP19 as the p+p reference; Pb+Pb 5.02 TeV 0-10 % against the LHC
data and JETSCAPE's own curves, next to Au+Au 200 GeV 0-10 % from the same chain (../AuAu-RHIC).

    python make_pbpb_validation_nb.py
    jupyter nbconvert --to notebook --execute --inplace pbpb_validation.ipynb     # tracked with its outputs

Inputs: results/pbpb_raa_shift1.json (pbpb_raa.py, run by the notebook from $PBPB_SHIFT_ROOT where missing), the bulk
samples of the normalisation scan ($PBPB_BULK_ROOT/bulk_N17.2, bulk_N20), refs/lhc_raa.json (fetch_data.py),
refs/jetscape_2204_fig6, and the Au+Au side: ../AuAu-RHIC/results/auau_raa_1m_2d_nf10.json and ../AuAu-RHIC/refs.
Model results, not vetted.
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
# Pb+Pb 5.02 TeV and Au+Au 200 GeV, 0–10 %: the 2+1D AA22 chain against the data

*Model results, not vetted.* The physics companion of `pbpb_shift_lhc.ipynb`. That notebook asks what Colorless's
close-pair shift does; this one shows only the default and asks: **does the chain as set up here, at RHIC and at the
LHC with one set of parameters, give the published R_AA and JETSCAPE's own results?** If it does, the 2+1D
AA22 setup (`config/AuAu_SIMS_2d_AA22.xml`, `config/PbPb_SIMS_2d_AA22.xml`) can be used at both energies.

## The chain

| | Au+Au 200 GeV, 0–10 % (`../AuAu-RHIC`, the 1M campaign) | Pb+Pb 5.02 TeV, 0–10 % (this folder, GB10 2026-12-07) |
|---|---|---|
| initial state | TRENTo, SIMS Grad MAP (arXiv:2011.01430: p 0.063, σ_k 1.05, w 1.12 fm, d_min), 0–10 % by TRENTo's own table | the same, Pb |
| normalisation (our dN_ch/dη tune) | 5.73: 0.95 × PHOBOS 0–10 % (`../AuAu-RHIC/bulk_2d_vs_3d`) | 19.8: ALICE 0–10 % (Section 1) |
| pre-equilibrium, hydro | free streaming to 1.46 fm/c (GPU), 2+1D MUSIC, SIMS η/s(T), ζ/s(T), T_sw 136 MeV, no afterburner | the same |
| hard process | PythiaGun 200 GeV, p̂_T windows from 5 GeV, hardest partons \|y\| < 1 | PythiaGun 5.02 TeV, 14 windows 5–400 GeV, \|y\| < 1 |
| energy loss | AA22 Type 3 (2204.01163's final): MATTER (Q0 2 GeV, α_s 0.3, `QhatParametrizationType` 5, q̂A 10, q̂B 100) + LBT (α_s 0.3, running), from τ = 0.6 fm/c, T_c 0.16 GeV, recoils and holes | the same |
| hadronization | Colorless with the close-pair shift (X-SCAPE's default), π⁰, η and resonances decayed; `eCMforHadronization` 200 | the same; `eCMforHadronization` 2510, as the paper's Pb+Pb XML |
| holes | Colorless's negative pass, subtracted at hadron level (2204.01163 eq. 28) | the same |
| p+p reference | PP19 (arXiv:1910.05481) at 200 GeV, hadronized the same way | PP19 at 5.02 TeV (`config/pp19_5020.xml`) |
| statistics | 1,000,800 events, 10 fragmentations each; p+p 2.25M | 252,000 events (18,000 per window), 10 fragmentations each; p+p 420,000 |

The two user XMLs differ only in the collision (nucleus, √s, TRENTo's cross-section and normalisation), the grid
(±15 / ±20 fm) and, for Pb+Pb, `AuAu_SIMS_2d_AA22_v2.xml`'s conversion of σ_k and d_min to TRENTo's inputs (k
0.907, d 1.437 fm; v1, used for Au+Au, sets 1.05 and 1.4: 0.5 % in dE/dη). What is not AA22's: the medium. The
paper ran VISHNU on a hand-tuned RHIC medium and on Duke's LHC MAP; here both energies use TRENTo + free
streaming + MUSIC with the SIMS parameters and only the normalisation set per energy.

**Not shown here (see `pbpb_shift_lhc.ipynb`):** Colorless without the shift, the hole subtraction's size, the eCM
check. The R_AA bins stop where the p̂_T windows stop carrying them (Pb+Pb: last window 280–400 GeV).
""")

code(r"""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({"figure.dpi": 90, "axes.grid": True, "grid.alpha": 0.3})
HERE = Path.cwd()
RES = HERE / "results"
AUD = HERE.parent / "AuAu-RHIC"
L = Path(os.environ.get("PBPB_SHIFT_ROOT", os.path.expanduser("~/prod/PbPb_shift_scope/legacy")))
BULK = Path(os.environ.get("PBPB_BULK_ROOT", os.path.expanduser("~/prod/PbPb_shift_scope")))
G = "*_hadrons_jet_frag.h5"
# the default: CL+CPS, eCMforHadronization 2510 (pbpb_shift_lhc.ipynb's "shift1")
fn = RES / "pbpb_raa_shift1.json"
if not fn.exists():
    r = subprocess.run([sys.executable, "pbpb_raa.py", "--aa-glob", str(L / "rehad_ecm2510/aa/shift1" / G),
                        "--pp-glob", str(L / "rehad_ecm2510/pp/shift1" / G), "--tag", "shift1", "-j", "12"],
                       capture_output=True, text=True)
    print(r.stdout[-600:], r.stderr[-800:])
PB = json.loads(fn.read_text())
print(f"Pb+Pb: {PB['aa_events']} events ({PB['aa_files']} files, {PB['aa_nfrag']:g} fragmentations each); "
      f"p+p {PB['pp_events_in_cut']} events in the cut ({PB['pp_nfrag']:g} each); {PB['aa_glob']}")
D = json.loads((HERE / "refs/lhc_raa.json").read_text())["sets"]
JS6 = json.loads((HERE / "refs/jetscape_2204_fig6/js_fig6.json").read_text())["panels"]
# Au+Au 200 GeV: the 1M 2+1D campaign, 10 fragmentations per event (../AuAu-RHIC/README.md), and its data
f = AUD / "results/auau_raa_1m_2d_nf10.json"
AU = json.loads(f.read_text()) if f.exists() else None
print(f"Au+Au: {AU['auau_events']} events, p+p {AU['pp_events']}" if AU else "Au+Au: results/auau_raa_1m_2d_nf10.json not found")
PHX = json.loads((AUD / "refs/phenix_auau200_pi0/phenix_pi0_raa_0_10.json").read_text())["points"]
SH = json.loads((AUD / "refs/star_auau200_hadrons/star_hadron_raa.json").read_text())
STAR = json.loads((AUD / "refs/star_auau200_chjet/star_chjet_raa.json").read_text())["centrality"]["0-10"]
JS14 = json.loads((AUD / "refs/jetscape_2204_fig14/js_fig14.json").read_text())["panels"]

CM, CJS = "C3", "C4"          # model, JETSCAPE's curve
def model(src, key):
    d = src["raa"][key]; e = np.array(d["edges"])
    ne = np.array(d.get("neff_aa", d.get("neff_auau", np.full(len(e) - 1, 99.0))))
    return 0.5 * (e[1:] + e[:-1]), 0.5 * np.diff(e), np.array(d["raa"], float), np.array(d["err"], float), ne
def rebin(src, key, lo, hi, tol=1.6):
    # R_AA over the model bins that make up [lo, hi] (edges within tol GeV): sum AA / sum pp; None if they do not
    d = src["raa"][key]; e = np.array(d["edges"])
    i0, i1 = int(np.argmin(abs(e - lo))), int(np.argmin(abs(e - hi)))
    if abs(e[i0] - lo) > tol or abs(e[i1] - hi) > tol or i1 <= i0:
        return None
    a = np.array(d.get("aa", d.get("auau")))[i0:i1]; p = np.array(d["pp"])[i0:i1]; er = np.array(d["err"])[i0:i1]
    return a.sum() / p.sum(), np.sqrt(((er * p) ** 2).sum()) / p.sum()
def draw_model(ax, src, key, label, dx=1.0, color=CM, marker="o", xmax=None):
    x, xe, r, e, ne = model(src, key)
    ok = np.isfinite(r) & ((x < xmax) if xmax else True)
    for sel, mfc in ((ok & (ne >= 20), color), (ok & (ne < 20), "white")):
        if sel.any():
            ax.errorbar(x[sel] * dx, r[sel], e[sel], xe[sel], fmt=marker, ms=4, color=color, mfc=mfc, zorder=5,
                        label=label if mfc == color else label + ", n_eff < 20")
def data(ax, pts, label, color="k", marker="s", mfc=None, sys=lambda q: q["sys"], stat=lambda q: q["stat"]):
    for q in pts:
        ax.add_patch(plt.Rectangle((q["lo"], q["value"] - sys(q)), q["hi"] - q["lo"], 2 * sys(q), color=color, alpha=0.18, lw=0))
    ax.errorbar([0.5 * (q["lo"] + q["hi"]) for q in pts], [q["value"] for q in pts], [stat(q) for q in pts],
                fmt=marker, ms=5, color=color, mfc=mfc or color, label=label + " (bars stat., boxes syst.)")
def lhc(name, ptmin=4.7, ptmax=1e9):
    return [q for q in D[name]["points"] if q["hi"] > ptmin and q["lo"] < ptmax]
def js_step(ax, steps, label, xmax=None, color=CJS):
    q = [r for r in steps if xmax is None or r["lo"] < xmax]
    ax.stairs([r["value"] for r in q], [q[0]["lo"]] + [r["hi"] for r in q], baseline=None, color=color, lw=1.8, label=label)
def js_mean(steps, lo, hi):
    # JETSCAPE's curve over one bin [lo, hi]: the steps' values weighted by their overlap
    w = np.array([max(0.0, min(hi, r["hi"]) - max(lo, r["lo"])) for r in steps]); v = np.array([r["value"] for r in steps])
    return float((w * v).sum() / w.sum()) if w.sum() > 0.5 * (hi - lo) else np.nan
def ppw(src, key, lo, hi):
    # the model's p+p yield in [lo, hi] (its bins' yields times their overlap fraction): the weight of a data bin or
    # of a step of JETSCAPE's curve when averaged over a p_T range, as the model's R_AA = sum AA / sum pp weighs its bins
    d = src["raa"][key]; e = np.array(d["edges"]); p = np.array(d["pp"])
    f = np.clip(np.minimum(hi, e[1:]) - np.maximum(lo, e[:-1]), 0, None) / np.diff(e)
    return float((f * p).sum())
def wmean(src, key, pts, lo, hi, err=None):
    # the R_AA of intervals (data points, curve steps) inside [lo, hi], weighted by the model's p+p yield
    s = [q for q in pts if q["lo"] >= lo - 1.6 and q["hi"] <= hi + 1.6]
    w = np.array([ppw(src, key, q["lo"], q["hi"]) for q in s])
    # the intervals must cover most of the range's p+p yield (a curve or data set that starts inside it does not)
    if not s or w.sum() < 0.8 * ppw(src, key, lo, hi):
        return (np.nan, np.nan) if err else np.nan
    v = np.array([q["value"] for q in s]); m = float((w * v).sum() / w.sum())
    return (m, float((w * np.array([err(q) for q in s])).sum() / w.sum())) if err else m
# a data point's whole uncertainty: stat. ⊕ point-to-point syst. ⊕ normalisation (T_AA, luminosity) where given
tot = lambda q: float(np.sqrt(q["stat"] ** 2 + q["sys"] ** 2 + q.get("norm", 0.0) ** 2))
# the RHIC data in one shape: lo, hi, value, stat, sys
star_sys = lambda q: 0.5 * (np.hypot(q.get("sys_corr_lo", 0), q.get("sys_shape_lo", 0)) + np.hypot(q.get("sys_corr_hi", 0), q.get("sys_shape_hi", 0)))
RHIC = {"phenix_pi0": [{"lo": q["lo"], "hi": q["hi"], "value": q["value"], "stat": q["stat"], "sys": q["syst_B"]} for q in PHX],
        "star_h_0_5": [{"lo": q["lo"], "hi": q["hi"], "value": q["value"], "stat": 0.0, "sys": q["stat_syst"]}
                       for q in SH["hadron"]["centrality"]["0-5%"]],
        **{f"star_chjet_R{R}": [{"lo": q["lo"], "hi": q["hi"], "value": q["value"], "stat": 0.5 * (q["stat_lo"] + q["stat_hi"]),
                                 "sys": star_sys(q), "kind": q["kind"]} for q in STAR[f"R{R}"]] for R in (0.2, 0.4)}}
""")

md(r"""
## 1. The medium: dN_ch/dη, our normalisation of TRENTo

TRENTo's normalisation sets the entropy, and with it dN_ch/dη; the SIMS fit was made at 2.76 TeV and its
normalisation does not carry over to 5.02 TeV, nor to Au+Au. At each energy we set it from bulk-only events of the
same chain (`run_prod_jet_single.py --bulk-only`, TRENTo 0–10 %, free streaming, 2+1D MUSIC, iSS, no afterburner):
Pb+Pb, 60 events at N = 17.2 and 60 at N = 20.0 (the same seeds), dN_ch/dη ∝ N^α between them, N for ALICE's 0–10 %:
**1765**, the mean of 0–5 % (1943 ± 54) and 5–10 % (1587 ± 47) at |η| < 0.5 (ALICE, PRL 116, 222302, arXiv:1512.06104).
The jet events use N = 19.8 and store no bulk hadrons, so the tune point itself is the interpolation. Au+Au: N = 5.73,
0.95 × PHOBOS 0–10 % at |η| < 1 (`../AuAu-RHIC/bulk_2d_vs_3d`).
""")

code(r"""
import glob
sys.path.insert(0, str(AUD / "bulk_2d_vs_3d"))
import dndeta as DN
NCH = {}
for N, sub in ((17.2, "bulk_N17.2"), (20.0, "bulk_N20")):
    fs = sorted(glob.glob(str(BULK / sub / "*_hadrons_bulk_bg.h5")))
    if fs:
        s = DN.samples(fs); NCH[N] = (*DN.mean_err(s["eta05"]), len(s["n"]), DN.mean_err(s["mean_pt"])[0])
ALICE = {"0-5": (1943, 54), "5-10": (1587, 47)}
A010 = (0.5 * (ALICE["0-5"][0] + ALICE["5-10"][0]), 0.5 * (ALICE["0-5"][1] + ALICE["5-10"][1]))
if len(NCH) == 2:
    (n1, e1, k1, _), (n2, e2, k2, _) = NCH[17.2], NCH[20.0]
    alpha = np.log(n2 / n1) / np.log(20.0 / 17.2)
    Nt = 17.2 * (A010[0] / n1) ** (1 / alpha)
    pred = n1 * (19.8 / 17.2) ** alpha
    for N, (n, e, k, mpt) in NCH.items():
        print(f"N = {N:5.1f}: dN_ch/deta(|eta|<0.5) = {n:7.1f} ± {e:5.1f}  ({k} events; <pT> charged {mpt:.3f} GeV)")
    print(f"alpha = {alpha:.3f};  N for ALICE 0-10 % ({A010[0]:.0f} ± {A010[1]:.0f}): {Nt:.2f};  at N = 19.8: {pred:.0f} "
          f"({pred / A010[0]:.3f} × ALICE)")
    fig, ax = plt.subplots(figsize=(6, 4))
    for N, (n, e, k, _) in NCH.items():
        ax.errorbar(N, n, e, fmt="o", color=CM, ms=6)
    ax.plot([], [], "o", color=CM, label="TRENTo + FS + 2+1D MUSIC, 60 bulk events each")
    xs = np.linspace(16.5, 21, 50); ax.plot(xs, n1 * (xs / 17.2) ** alpha, "--", color=CM, lw=1, label=f"∝ N^{alpha:.2f}")
    ax.axhspan(A010[0] - A010[1], A010[0] + A010[1], color="k", alpha=0.15, lw=0)
    ax.axhline(A010[0], color="k", lw=1, label="ALICE 0–10 % (mean of 0–5 %, 5–10 %) ± syst.")
    ax.axvline(19.8, color="C4", lw=1.2, label="N = 19.8 (the jet events)")
    ax.set_xlabel("TRENTo normalisation N"); ax.set_ylabel(r"d$N_{ch}$/d$\eta$, |η| < 0.5"); ax.legend(fontsize=7)
    ax.set_title("Figure 1. Pb+Pb 5.02 TeV 0–10 %: dN_ch/dη against the normalisation (model, not vetted)", fontsize=9)
    fig.tight_layout(); plt.show()
else:
    print("bulk samples not found under", BULK)
""")

md(r"""
## 2. The p+p reference: PP19 at 5.02 TeV against the p+p data

The R_AA's denominator, as absolute cross sections: the model's σ per bin is Σ_events w·N with w = σ_window /
N_window (Pythia's σ_gen in mb), over the same acceptance as the data. **CMS** h± at |η| < 1 as (1/N) E d³N/dp³ =
dσ/(2π p_T dp_T dη) / 70 mb at the bin centre (CMS's own conversion); **ATLAS** jets R = 0.4, d²σ/dp_T dy: the
model at |η| < 1.0 (the stored hadrons reach |η| < 1.5) against the width-weighted mean of ATLAS's |y| < 0.3,
0.3–0.8 and 0.8–1.2 (dσ/dy falls by 15 % from 0 to 1.2); ATLAS's bin edges 126, 200 and 251 GeV are the model's
125, 199 and 251; **ALICE** full jets with the leading-track cut (the same cut and acceptance as their R_AA).
Two limits of the model's reference: the p̂_T windows start at 5 GeV, so the lowest hadron bins miss the yield
from p̂_T < 5 GeV; and the events need a hard parton at |y| < 1, as the Pb+Pb jobs (both cancel to first order in
R_AA). Data: bars statistical, band the systematic uncertainty (point-to-point ⊕ luminosity).
""")

code(r"""
def pp_model(key, conv):
    d = PB["raa"][key]; e = np.array(d["edges"]); lo, hi = e[:-1], e[1:]
    v, ve = np.array(d["pp"]), np.array(d["pp_err"])
    return lo, hi, conv(v, lo, hi), conv(ve, lo, hi)
def pp_rebin(key, lo, hi, conv, tol=1.6):
    d = PB["raa"][key]; e = np.array(d["edges"])
    i0, i1 = int(np.argmin(abs(e - lo))), int(np.argmin(abs(e - hi)))
    if abs(e[i0] - lo) > tol or abs(e[i1] - hi) > tol or i1 <= i0:
        return None
    v = np.array(d["pp"])[i0:i1].sum(); ve = np.sqrt((np.array(d["pp_err"])[i0:i1] ** 2).sum())
    return float(conv(v, e[i0], e[i1])), float(conv(ve, e[i0], e[i1]))
ATL = ("atlas_jet_pp_y0_03", "atlas_jet_pp_y03_08", "atlas_jet_pp_y08_12"); ATW = (0.3, 0.5, 0.4)
atlas_pp = [{"lo": q0["lo"], "hi": q0["hi"],
             "value": sum(w * D[n]["points"][i]["value"] for n, w in zip(ATL, ATW)) / 1.2,
             "stat": np.sqrt(sum((w * D[n]["points"][i]["stat"]) ** 2 for n, w in zip(ATL, ATW))) / 1.2,
             "sys": sum(w * np.hypot(D[n]["points"][i]["sys"], D[n]["points"][i]["norm"]) for n, w in zip(ATL, ATW)) / 1.2}
            for i, q0 in enumerate(D[ATL[0]]["points"])]
PPSETS = [  # (title, data points, model key, conversion of a bin's sigma [mb] to the data's quantity, y label, x range)
    ("CMS h± p+p, |η| < 1", [dict(q, sys=np.hypot(q["sys"], q["norm"])) for q in lhc("cms_h_pp", 4.7, 260)], "had",
     lambda s, lo, hi: s / (2 * np.pi * 0.5 * (lo + hi) * (hi - lo) * 2.0) / 70.0, r"(1/N) E d$^3$N/dp$^3$ [GeV$^{-2}$]", (4.5, 260)),
    ("ATLAS jets R = 0.4 p+p (model |η| < 1, data |y| < 1.2)", [q for q in atlas_pp if q["lo"] < 320], "fjet_R0.4",
     lambda s, lo, hi: s * 1e6 / ((hi - lo) * 2.0), r"d$^2\sigma$/dp$_T$dy [nb/GeV]", (38, 330)),
    ("ALICE full jets R = 0.2 p+p, |η| < 0.5, lead > 5 GeV", [dict(q, sys=np.hypot(q["sys"], q["norm"])) for q in lhc("alice_fjet_pp_R0.2_lead5")],
     "fjet_R0.2_lead5", lambda s, lo, hi: s / ((hi - lo) * 1.0), r"d$^2\sigma$/dp$_T$d$\eta$ [mb/GeV]", (38, 145)),
    ("ALICE full jets R = 0.4 p+p, |η| < 0.3, lead > 7 GeV", [dict(q, sys=np.hypot(q["sys"], q["norm"])) for q in lhc("alice_fjet_pp_R0.4_lead7")],
     "fjet_R0.4_lead7", lambda s, lo, hi: s / ((hi - lo) * 0.6), r"d$^2\sigma$/dp$_T$d$\eta$ [mb/GeV]", (58, 145))]
fig, ax = plt.subplots(2, 4, figsize=(19, 6.6), sharex="col", gridspec_kw={"height_ratios": [2, 1]})
PPR = {}
for j, (t, pts, key, conv, yl, xr) in enumerate(PPSETS):
    lo, hi, v, ve = pp_model(key, conv); ok = (hi > xr[0]) & (lo < xr[1]) & (v > 0)
    ax[0, j].errorbar(0.5 * (lo + hi)[ok], v[ok], ve[ok], 0.5 * (hi - lo)[ok], fmt="o", ms=3, color=CM, label="PP19 5.02 TeV (model)")
    data(ax[0, j], pts, t.split(" (")[0].split(",")[0] + " data", marker="s")
    rr = []
    for q in pts:
        m = pp_rebin(key, q["lo"], q["hi"], conv)
        if m is None:
            continue
        c = 0.5 * (q["lo"] + q["hi"]); r = m[0] / q["value"]
        rr.append((q["lo"], q["hi"], r))
        ax[1, j].add_patch(plt.Rectangle((q["lo"], 1 - q["sys"] / q["value"]), q["hi"] - q["lo"], 2 * q["sys"] / q["value"],
                                         color="k", alpha=0.15, lw=0))
        ax[1, j].errorbar(c, r, r * np.hypot(m[1] / m[0], q["stat"] / q["value"]), 0.5 * (q["hi"] - q["lo"]), fmt="o", ms=3, color=CM)
    PPR[key] = rr
    ax[0, j].set_yscale("log"); ax[0, j].set_title(t, fontsize=9); ax[0, j].legend(fontsize=7)
    ax[0, j].set_ylabel(yl); ax[1, j].axhline(1, color="k", lw=0.8); ax[1, j].set_ylim(0.5, 1.5)
    ax[1, j].set_xlabel(r"$p_T$ [GeV]"); ax[1, j].set_xlim(*xr); ax[1, j].set_xscale("log")
    ax[1, j].fill_between([], [], [], color="k", alpha=0.15, lw=0, label="data syst. (relative)")
ax[1, 0].set_ylabel("model / data"); ax[1, 0].legend(fontsize=7)
fig.suptitle("Figure 2. The p+p reference at 5.02 TeV: PP19 against CMS, ATLAS and ALICE (model, not vetted)", fontsize=11)
fig.tight_layout(); plt.show()
for key, rr in PPR.items():
    print(f"{key:16s} model/data: " + "  ".join(f"{lo:g}-{hi:g}: {r:.2f}" for lo, hi, r in rr))
""")

md(r"""
## 3. Charged hadrons

R_AA of charged hadrons at |η| < 1 (CMS's acceptance and bins) against CMS 0–10 % and ALICE 0–5 %, 5–10 % (|η| < 0.8),
with JETSCAPE's Type 3 curve read from 2204.01163 Fig. 6 (`refs/jetscape_2204_fig6`; it starts at 9.6 GeV). Open
markers: bins with fewer than 20 effective events. Bottom: this run / JETSCAPE's curve and this run / CMS (bars:
the model's statistical error; band: CMS's point-to-point systematic uncertainty; the T_AA and luminosity
normalisation, ±2–3 %, is not drawn).
""")

code(r"""
fig, ax = plt.subplots(2, 1, figsize=(8.5, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
data(ax[0], lhc("cms_h_0_10", 4.7, 260), "CMS h± 0–10 %, |η| < 1", marker="s")
data(ax[0], lhc("alice_h_0_5", 4.7), "ALICE h± 0–5 %, |η| < 0.8", color="C0", marker="D")
data(ax[0], lhc("alice_h_5_10", 4.7), "ALICE h± 5–10 %", color="C0", marker="D", mfc="white")
js_step(ax[0], JS6["had"]["type3"], "JETSCAPE 2204.01163 Fig. 6, Type 3")
draw_model(ax[0], PB, "had", "this chain, h± |η| < 1")
ax[0].set_ylim(0, 1.2); ax[0].axhline(1, color="k", lw=0.8); ax[0].legend(fontsize=7, loc="upper left"); ax[0].set_ylabel(r"$R_{AA}$")
x, xe, r, e, ne = model(PB, "had")
js = np.array([js_mean(JS6["had"]["type3"], a - b, a + b) for a, b in zip(x, xe)])
ok = np.isfinite(js)
ax[1].errorbar(x[ok], r[ok] / js[ok], e[ok] / js[ok], xe[ok], fmt="o", ms=4, color=CJS, label="this chain / JETSCAPE Type 3")
for q in lhc("cms_h_0_10", 4.7, 260):
    m = rebin(PB, "had", q["lo"], q["hi"])
    if m:
        ax[1].add_patch(plt.Rectangle((q["lo"], 1 - q["sys"] / q["value"]), q["hi"] - q["lo"], 2 * q["sys"] / q["value"], color="k", alpha=0.12, lw=0))
        ax[1].errorbar(0.5 * (q["lo"] + q["hi"]) * 1.02, m[0] / q["value"], np.hypot(m[1], q["stat"]) / q["value"], fmt="s", ms=4,
                       color=CM, label="this chain / CMS" if q["lo"] < 5 else None)
ax[1].fill_between([], [], [], color="k", alpha=0.12, lw=0, label="CMS syst. (relative)")
ax[1].axhline(1, color="k", lw=0.8); ax[1].set_ylim(0.4, 1.6); ax[1].legend(fontsize=7, ncol=3); ax[1].set_ylabel("ratio")
ax[1].set_xscale("log"); ax[1].set_xlim(4.5, 260); ax[1].set_xlabel(r"$p_T$ [GeV]")
fig.suptitle("Figure 3. Pb+Pb 5.02 TeV 0–10 %: charged-hadron R_AA (model, not vetted)", fontsize=11); fig.tight_layout(); plt.show()
""")

md(r"""
## 4. Jets

**Full jets** (anti-k_T, the visible hadrons above 0.2 GeV): R = 0.4 at |η| < 1.0 against ATLAS (|y| < 2.8; our
hadrons are stored to |η| < 1.5); and with ALICE's leading-track cut (a charged hadron above 5 GeV for R = 0.2, 7 GeV
for R = 0.4, imposed in Pb+Pb and p+p alike, |η_jet| < 0.7 − R) against ALICE 1909.09718: R = 0.4 is the panel of
2204.01163's Fig. 6. **Charged jets** at |η_jet| < 0.9 − R against ALICE 2303.00592: its machine-learning
subtraction has no leading-track cut but is trained on PYTHIA fragmentation; its area-based results carry the
same 5 / 7 GeV cut, applied here too. All with the holes subtracted.
""")

code(r"""
JP = [("fjet_R0.4", "full jets R = 0.4, |η| < 1.0", [("atlas_jet_R0.4", "ATLAS 0–10 %, |y| < 2.8", "s", None)],
       "fjet_R0.4_atlas", (40, 330), True),
      ("fjet_R0.4_lead7", "full jets R = 0.4, |η| < 0.3, lead > 7 GeV", [("alice_fjet_R0.4_lead7", "ALICE 0–10 %", "D", None)],
       "fjet_R0.4_alice_lead7", (35, 150), False),
      ("fjet_R0.2_lead5", "full jets R = 0.2, |η| < 0.5, lead > 5 GeV", [("alice_fjet_R0.2_lead5", "ALICE 0–10 %", "D", None)],
       None, (35, 150), False),
      ("chjet_R0.2", "charged jets R = 0.2, |η| < 0.7", [("alice_chjet_R0.2", "ALICE 0–10 %, ML", "o", None)], None, (15, 150), False),
      ("chjet_R0.4", "charged jets R = 0.4, |η| < 0.5", [("alice_chjet_R0.4", "ALICE 0–10 %, ML", "o", None)], None, (25, 150), False),
      ("chjet_R0.2_lead5", "charged jets R = 0.2, lead > 5 GeV", [("alice_chjet_R0.2_ab_lead5", "ALICE 0–10 %, area-based, lead > 5 GeV", "^", None)],
       None, (35, 150), False),
      ("chjet_R0.4_lead7", "charged jets R = 0.4, lead > 7 GeV", [("alice_chjet_R0.4_ab_lead7", "ALICE 0–10 %, area-based, lead > 7 GeV", "^", None)],
       None, (55, 150), False)]
fig, axs = plt.subplots(2, 4, figsize=(20, 8.6)); axs = axs.ravel()
for a_, (key, t, sets, jsp, xr, logx) in zip(axs, JP):
    for name, lab, mk, mfc in sets:
        data(a_, lhc(name, xr[0], xr[1]), lab, marker=mk, mfc=mfc)
    if jsp:
        js_step(a_, JS6[jsp]["type3"], "JETSCAPE 2204.01163 Fig. 6, Type 3", xmax=xr[1])
    draw_model(a_, PB, key, "this chain", xmax=xr[1])
    a_.set_title(t, fontsize=10); a_.set_xlim(*xr); a_.set_ylim(0, 1.2); a_.axhline(1, color="k", lw=0.8)
    a_.set_xlabel(r"$p_{T,jet}$ [GeV]"); a_.legend(fontsize=7, loc="upper left")
    if logx:
        a_.set_xscale("log")
axs[0].set_ylabel(r"$R_{AA}$"); axs[4].set_ylabel(r"$R_{AA}$"); axs[-1].axis("off")
fig.suptitle("Figure 4. Pb+Pb 5.02 TeV 0–10 %: jet R_AA (model, not vetted)", fontsize=11); fig.tight_layout(); plt.show()
""")

md(r"""
## 5. RHIC and LHC with one setting

Top row: Au+Au 200 GeV 0–10 % from the same chain (the 1M 2+1D campaign of `../AuAu-RHIC`, 10 fragmentations per
event) against PHENIX π⁰ (the model's (π⁺+π⁻)/2 at |η| < 0.35), STAR h± 0–5 % ((h⁺+h⁻)/2, |η| < 0.5; bars stat. ⊕
syst.) and STAR charged jets 0–10 % (5 GeV leading track in Au+Au only, as STAR; open stars: STAR's
"biased" points), with JETSCAPE's Type 3 curves of 2204.01163 Fig. 14. Bottom row: Pb+Pb from Sections 3 and 4.
Figure 6: model / data for every data point the model's bins cover (the model's bins merged to the data's, edges
within 1.6 GeV), with the data's relative uncertainty (stat. ⊕ syst. ⊕ the normalisation where given; PHENIX's
type C, 9.7 % + 1.5 %, is not in its file) as a wide light bar.
""")

code(r"""
if AU:
    fig, ax = plt.subplots(2, 3, figsize=(17, 8.6))
    data(ax[0, 0], [q for q in RHIC["phenix_pi0"] if q["hi"] > 5], "PHENIX π⁰ 0–10 %", marker="o")
    data(ax[0, 0], [q for q in RHIC["star_h_0_5"] if q["hi"] > 5], "STAR h± 0–5 %", color="C0", marker="D")
    js_step(ax[0, 0], JS14["pion"], "JETSCAPE 2204.01163 Fig. 14, Type 3 (π)")
    draw_model(ax[0, 0], AU, "pion", "this chain, π |η| < 0.35")
    draw_model(ax[0, 0], AU, "had_star", "this chain, h± |η| < 0.5", color="C1", marker="D", dx=1.02)
    for j, R in ((1, 0.2), (2, 0.4)):
        pts = RHIC[f"star_chjet_R{R}"]
        data(ax[0, j], [q for q in pts if q["kind"] == "unbiased"], "STAR 0–10 %", color="navy", marker="*")
        data(ax[0, j], [q for q in pts if q["kind"] != "unbiased"], "STAR 0–10 %, biased", color="navy", marker="*", mfc="white")
        js_step(ax[0, j], JS14[f"chjet_R{R}"], "JETSCAPE 2204.01163 Fig. 14, Type 3")
        draw_model(ax[0, j], AU, f"chjet_R{R}_star", "this chain (lead > 5 GeV in Au+Au)")
    for a_, t, xr in zip(ax[0], ("Au+Au 200 GeV: hadrons", "Au+Au 200 GeV: charged jets R = 0.2", "Au+Au 200 GeV: charged jets R = 0.4"),
                         ((4.8, 20.5), (7, 32), (7, 32))):
        a_.set_title(t, fontsize=10); a_.set_xlim(*xr)
    data(ax[1, 0], lhc("cms_h_0_10", 4.7, 260), "CMS h± 0–10 %", marker="s")
    js_step(ax[1, 0], JS6["had"]["type3"], "JETSCAPE 2204.01163 Fig. 6, Type 3")
    draw_model(ax[1, 0], PB, "had", "this chain, h± |η| < 1"); ax[1, 0].set_xscale("log"); ax[1, 0].set_xlim(4.5, 260)
    data(ax[1, 1], lhc("alice_fjet_R0.4_lead7"), "ALICE full jets R = 0.4, lead > 7 GeV", marker="D")
    js_step(ax[1, 1], JS6["fjet_R0.4_alice_lead7"]["type3"], "JETSCAPE Fig. 6, Type 3", xmax=150)
    draw_model(ax[1, 1], PB, "fjet_R0.4_lead7", "this chain", xmax=150); ax[1, 1].set_xlim(35, 150)
    data(ax[1, 2], lhc("atlas_jet_R0.4", 40, 330), "ATLAS full jets R = 0.4", marker="s")
    js_step(ax[1, 2], JS6["fjet_R0.4_atlas"]["type3"], "JETSCAPE Fig. 6, Type 3", xmax=330)
    draw_model(ax[1, 2], PB, "fjet_R0.4", "this chain, |η| < 1.0", xmax=330); ax[1, 2].set_xscale("log"); ax[1, 2].set_xlim(40, 330)
    for a_, t in zip(ax[1], ("Pb+Pb 5.02 TeV: charged hadrons", "Pb+Pb 5.02 TeV: full jets R = 0.4, ALICE", "Pb+Pb 5.02 TeV: full jets R = 0.4, ATLAS")):
        a_.set_title(t, fontsize=10)
    for a_ in ax.ravel():
        a_.set_ylim(0, 1.2); a_.axhline(1, color="k", lw=0.8); a_.legend(fontsize=7, loc="upper left"); a_.set_xlabel(r"$p_T$ [GeV]")
    ax[0, 0].set_ylabel(r"$R_{AA}$"); ax[1, 0].set_ylabel(r"$R_{AA}$")
    fig.suptitle("Figure 5. The 2+1D AA22 chain at RHIC (top) and the LHC (bottom), 0–10 % (model, not vetted)", fontsize=11)
    fig.tight_layout(); plt.show()

# model / data, every data point the model's bins cover
CMP = [("RHIC", "PHENIX π⁰", AU, "pion", RHIC["phenix_pi0"], "o", "k"),
       ("RHIC", "STAR h± 0–5 %", AU, "had_star", RHIC["star_h_0_5"], "D", "C0"),
       ("RHIC", "STAR ch. jets R = 0.2", AU, "chjet_R0.2_star", RHIC["star_chjet_R0.2"], "*", "navy"),
       ("RHIC", "STAR ch. jets R = 0.4", AU, "chjet_R0.4_star", RHIC["star_chjet_R0.4"], "*", "C9"),
       ("LHC", "CMS h±", PB, "had", D["cms_h_0_10"]["points"], "s", "k"),
       ("LHC", "ATLAS jets R = 0.4", PB, "fjet_R0.4", D["atlas_jet_R0.4"]["points"], "s", "C1"),
       ("LHC", "ALICE full jets R = 0.2, lead 5", PB, "fjet_R0.2_lead5", D["alice_fjet_R0.2_lead5"]["points"], "D", "C2"),
       ("LHC", "ALICE full jets R = 0.4, lead 7", PB, "fjet_R0.4_lead7", D["alice_fjet_R0.4_lead7"]["points"], "D", "C0"),
       ("LHC", "ALICE ch. jets R = 0.2, ML", PB, "chjet_R0.2", D["alice_chjet_R0.2"]["points"], "o", "C5"),
       ("LHC", "ALICE ch. jets R = 0.4, ML", PB, "chjet_R0.4", D["alice_chjet_R0.4"]["points"], "o", "C6")]
fig, ax = plt.subplots(1, 2, figsize=(16, 4.8))
for k, (coll, lab, src, key, pts, mk, c) in enumerate(CMP):
    if src is None:
        continue
    a_ = ax[0] if coll == "RHIC" else ax[1]
    xs, rs, es, us = [], [], [], []
    for q in pts:
        if q["hi"] < 4.7:
            continue
        m = rebin(src, key, q["lo"], q["hi"])
        if m is None or not np.isfinite(m[0]):
            continue
        xs.append(0.5 * (q["lo"] + q["hi"]) * (1 + 0.012 * (k % 5))); rs.append(m[0] / q["value"])
        es.append(m[1] / q["value"]); us.append(tot(q) / q["value"])
    if xs:
        xs, rs, es, us = map(np.array, (xs, rs, es, us))
        a_.errorbar(xs, rs, rs * us, fmt="none", elinewidth=5, alpha=0.25, color=c)
        a_.errorbar(xs, rs, es, fmt=mk, ms=5, color=c, label=lab)
for a_, t in zip(ax, ("Au+Au 200 GeV 0–10 %", "Pb+Pb 5.02 TeV 0–10 %")):
    a_.errorbar([], [], [], fmt="none", elinewidth=5, alpha=0.25, color="0.3", label="wide light bars: the data's stat. ⊕ syst. ⊕ norm.")
    a_.errorbar([], [], [], fmt="none", color="0.3", label="thin bars: the model's stat.")
    a_.axhline(1, color="k", lw=0.8); a_.set_xscale("log"); a_.set_ylim(0.3, 1.9); a_.set_title(t, fontsize=10)
    a_.set_xlabel(r"$p_T$ [GeV]"); a_.legend(fontsize=7, ncol=2, loc="upper left")
ax[0].set_ylabel("model / data (R_AA)")
fig.suptitle("Figure 6. R_AA of the chain / the data, RHIC and LHC (model, not vetted)", fontsize=11); fig.tight_layout(); plt.show()
""")

md(r"""
## 6. In numbers

R_AA integrated over p_T ranges. The model: Σ AA / Σ p+p over its bins in the range, i.e. its bins weighted by
their p+p yield. The data and JETSCAPE's Type 3 curve (where the paper shows one) are averaged with the same weights,
the model's p+p yield in each data bin or curve step, if they cover at least 80 % of the range's p+p yield (else
"-"); the data's error is the same average of the bins' stat. ⊕ syst. ⊕ normalisation (as if fully correlated). Unweighted means would favour the sparse high-p_T end of a range.
""")

code(r"""
TAB = [("Au+Au", "PHENIX π⁰", AU, "pion", RHIC["phenix_pi0"], JS14["pion"], [(5, 10), (10, 20)]),
       ("Au+Au", "STAR h± 0–5 %", AU, "had_star", RHIC["star_h_0_5"], None, [(5.1, 10), (10, 15)]),
       ("Au+Au", "STAR ch. jets R = 0.2", AU, "chjet_R0.2_star", RHIC["star_chjet_R0.2"], JS14["chjet_R0.2"], [(10, 20), (20, 30)]),
       ("Au+Au", "STAR ch. jets R = 0.4", AU, "chjet_R0.4_star", RHIC["star_chjet_R0.4"], JS14["chjet_R0.4"], [(16, 20), (20, 30)]),
       ("Pb+Pb", "CMS h±", PB, "had", D["cms_h_0_10"]["points"], JS6["had"]["type3"], [(9.6, 19.2), (19.2, 48.0), (48.0, 103.6), (103.6, 165.0)]),
       ("Pb+Pb", "ATLAS jets R = 0.4", PB, "fjet_R0.4", D["atlas_jet_R0.4"]["points"], JS6["fjet_R0.4_atlas"]["type3"], [(100, 158), (158, 251), (251, 316)]),
       ("Pb+Pb", "ALICE full jets R = 0.2, lead 5", PB, "fjet_R0.2_lead5", D["alice_fjet_R0.2_lead5"]["points"], None, [(40, 70), (70, 100), (100, 140)]),
       ("Pb+Pb", "ALICE full jets R = 0.4, lead 7", PB, "fjet_R0.4_lead7", D["alice_fjet_R0.4_lead7"]["points"], JS6["fjet_R0.4_alice_lead7"]["type3"], [(60, 100), (100, 140)]),
       ("Pb+Pb", "ALICE ch. jets R = 0.2, ML", PB, "chjet_R0.2", D["alice_chjet_R0.2"]["points"], None, [(20, 40), (40, 70), (70, 140)]),
       ("Pb+Pb", "ALICE ch. jets R = 0.4, ML", PB, "chjet_R0.4", D["alice_chjet_R0.4"]["points"], None, [(30, 50), (50, 85), (85, 140)]),
       ("Pb+Pb", "ALICE ch. jets R = 0.2, AB, lead 5", PB, "chjet_R0.2_lead5", D["alice_chjet_R0.2_ab_lead5"]["points"], None, [(40, 70), (70, 140)]),
       ("Pb+Pb", "ALICE ch. jets R = 0.4, AB, lead 7", PB, "chjet_R0.4_lead7", D["alice_chjet_R0.4_ab_lead7"]["points"], None, [(60, 85), (85, 140)])]
print(f"{'':6s} {'data':34s} {'pT [GeV]':>13s} {'data':>13s} {'this chain':>14s} {'chain/data':>10s} {'JETSCAPE T3':>11s} {'chain/JS':>8s}")
for coll, lab, src, key, pts, js, ranges in TAB:
    if src is None:
        continue
    for lo, hi in ranges:
        m = rebin(src, key, lo, hi)
        if m is None:
            continue
        dv, du = wmean(src, key, pts, lo, hi, err=tot)
        j = wmean(src, key, js, lo, hi) if js else np.nan
        print(f"{coll:6s} {lab:34s} {lo:5.1f}-{hi:6.1f}  {dv:5.2f} ± {du:4.2f}  {m[0]:6.3f} ± {m[1]:5.3f}  {m[0] / dv:9.2f}  "
              + (f"{j:10.2f}  {m[0] / j:8.2f}" if np.isfinite(j) else f"{'-':>10s}  {'-':>8s}"))
""")

md(r"""
## Reading

*(Written after the run of 2026-12-07; model results, not vetted. Numbers from Section 6 and Figure 2.)*

- **To first order, yes.** With one set of parameters, the energy loss and hadronization of 2204.01163's final
  fit and only TRENTo's normalisation set per energy, the chain gives the jet R_AA at both energies and the hadron
  R_AA at the LHC at the level of JETSCAPE's own calculation: this chain / JETSCAPE's Type 3 is 0.98–1.00 for CMS's
  hadrons at 10–48 GeV, 0.88–0.92 for ATLAS's jets, 0.95–0.98 for ALICE's R = 0.4 jets with the leading track, and
  1.02–1.17 for STAR's charged jets. The exception is the RHIC hadrons (below).
- **The medium.** N = 19.8 gives dN_ch/dη = 1766 at |η| < 0.5, ALICE's 0–10 % (1765 ± 50), from the two scan points
  (1567 ± 21 at N = 17.2, 1781 ± 26 at 20.0). This is an interpolation: the jet events store no bulk hadrons.
- **The p+p reference** (PP19 at 5.02 TeV) against the p+p data: hadrons 1.01–1.07 × CMS from 12 to 165 GeV, 1.09–1.16
  at 5–12 GeV; jets 1.09–1.21 × ATLAS and 1.13–1.26 × ALICE (with the leading track), at or just above the data's
  systematic uncertainty and falling with p_T. The same generator enters numerator and denominator, so this
  cancels to first order in R_AA.
- **Pb+Pb hadrons** (CMS): 1.22–1.23 × CMS at 10–48 GeV, where JETSCAPE's curve is as high (it lies on it), and
  1.03–1.08 at 48–165 GeV, where the chain is 14–20 % above the paper's curve and closer to CMS. Below about
  8 GeV the comparison does not hold: the model has no bulk hadrons and its p̂_T windows start at 5 GeV.
- **Pb+Pb jets.** ATLAS R = 0.4: 0.92–1.02 × the data (model |η| < 1.0, data |y| < 2.8). ALICE full jets with the
  leading track: R = 0.4 0.73–0.83 × ALICE on the paper's curve, so the paper sits as far below, inside ALICE's
  ±0.13 systematics; R = 0.2 0.82–0.97. ALICE charged jets: above the data, 1.06–1.20 (R = 0.2) and 1.17–1.37
  (R = 0.4, most at 85–140 GeV) against the ML results, 1.09–1.21 against the area-based ones with the cut. The
  paper shows no charged-jet curve to compare with.
- **Au+Au jets** (STAR, 1M events): 1.00–1.17 × STAR and 1.02–1.17 × the paper's curve, inside STAR's systematics.
- **Au+Au hadrons are the open point:** pions 1.36–1.42 × PHENIX's π⁰ and 1.44 × the paper's curve at 10–20 GeV,
  (h⁺+h⁻)/2 1.08 × STAR's 0–5 % at 5–10 GeV. The pions are ~0.1 above PHENIX, as `../AuAu-RHIC` found for this
  2+1D medium (its energy loss starts at 0.6 fm/c inside free streaming; the 3D medium's pions agree with PHENIX).
  At the LHC the same chain's hadrons agree with the paper. That points to the 2+1D medium or the start of the
  energy loss at RHIC rather than to the energy-loss or hadronization parameters (not tested here).
- **Usable, not vetted.** The setup reproduces the published LHC results and the RHIC jets. The RHIC hadron
  suppression is too weak, the LHC charged jets are too little suppressed against ALICE, and CMS is overshot at
  10–48 GeV as the paper overshoots it. Statistical errors are the model's only; the medium is not AA22's.
""")

md(r"""
## Notes

- R_AA = Σ_AA w dN/dp_T / Σ_pp w dN/dp_T, w = σ_window / N_window, one hard scattering per event; errors from the
  summed squared weights, the events that share a reused hydro event as one group (`../AuAu-RHIC/auau_raa.py`);
  10 fragmentations per event averaged into the event. n_eff = (Σw)²/Σw² per bin (open markers below 20).
- The Pb+Pb hadrons are the jobs' stored partons re-hadronized with `prod_OO_isr/rehadronize_colorless.py --n-frag 10
  --ecm-hadronization 2510` (the jobs themselves hadronized once, at the drivers' default eCM 5020; the two agree,
  `pbpb_shift_lhc.ipynb` Section 7). The Au+Au campaign: `eCMforHadronization` 200 (the drivers' default there);
  JETSCAPE's published Au+Au XML is not in the paper's config folder, so its value is not known.
- The medium is not AA22's (VISHNU, hand-tuned at RHIC, Duke MAP at the LHC); the energy loss and the
  hadronization are. Differences to the paper are therefore expected from the medium (its temperature profile and
  the start of the energy loss inside free streaming, τ = 0.6 fm/c) and from the statistics of the curves read off
  the figures.
- The ALICE charged-jet results use a machine-learning background subtraction trained on PYTHIA jets (2303.00592):
  the fragmentation assumed there is vacuum-like, so model jets with a modified fragmentation are not compared
  like for like.
""")


def main():
    for i, c in enumerate(CELLS):
        c["id"] = f"cell-{i:02d}"
    nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = HERE / "pbpb_validation.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print("->", out)


if __name__ == "__main__":
    main()
