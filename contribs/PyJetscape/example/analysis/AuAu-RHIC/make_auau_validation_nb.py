#!/usr/bin/env python3
"""
analysis/AuAu-RHIC/make_auau_validation_nb.py -- writes auau_validation.ipynb (source, no outputs): the one-stage
Au+Au 200 GeV validation, R_AA in 0-10 % against STAR, PHENIX and JETSCAPE's published Type 3 curve, and the
PP19 p+p reference against the measured p+p spectra and Pythia 8.

    python make_auau_validation_nb.py
    AUAU_RUN1=OUT/run1 PP19_ROOT=OUT/pp19 PYTHIA_REFS=OUT/pythia \\
        jupyter nbconvert --to notebook --execute auau_validation.ipynb --output-dir results --output auau_validation_executed.ipynb

The notebook runs auau_raa.py and pp_ref_check.py when their results/ files are missing.  Executed notebooks
and HTML exports stay in results/ (git-ignored).  Model results, not vetted.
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
# Au+Au 200 GeV, 0–10 %: the one-stage validation of the released jet chain

**Model results, not vetted.**

The chain as released, on the RHIC bulk medium: 3dMCGlauber + 3D MUSIC (b < 4.7 fm, one MUSIC event reused
for 20 jets), PythiaGun, MATTER + LBT with JETSCAPE's Type 3 settings (arXiv:2204.01163: α_s 0.3, q̂A 10,
q̂B 100, LBT α_s 0.3), Colorless hadronization (close-pair shift at its default), the medium's holes
hadronized in Colorless's negative pass and subtracted at hadron level. p+p reference: JETSCAPE's PP19
(arXiv:1910.05481) hadronized the same way. Samples: `run_validation.sh` (run 1: parts a, b, c; PP19 and its
5–9 GeV extension); R_AA from `auau_raa.py`, the p+p comparison from `pp_ref_check.py`.

**Compared with:**
- **PHENIX π⁰** 0–10 % (PRC 87, 034911 (2013), Table VII; |y| < 0.35): `refs/phenix_auau200_pi0/`.
- **STAR π±** 0–12 % (PRL 108, 072302 (2012), arXiv:1110.0579) and **STAR (h⁺+h⁻)/2** 0–5 % and 10–20 %
  (PRL 91, 172302 (2003), nucl-ex/0305015), both with STAR's measured p+p reference:
  `refs/star_auau200_hadrons/`.
- **STAR charged jets** R = 0.2, 0.3, 0.4 (PRC 102, 054913 (2020), arXiv:2006.00582, Fig. 17): R_AA^Pythia
  with the 5 GeV leading-track cut on the Au+Au jets only; STAR's reference is PYTHIA, not a measurement.
  The model uses the same definition (`chjet_R*_star`). `refs/star_auau200_chjet/`.
- **JETSCAPE's published Type 3** (2204.01163 Fig. 14; TRENTo + VISHNU, PP19, Colorless): purple steps.
  `refs/jetscape_2204_fig14/`.

**Inputs** (environment): `AUAU_RUN1` (run 1's output root, `OUT/run1`), `PP19_ROOT` (`OUT/pp19`),
`PYTHIA_REFS` (`OUT/pythia`), as `run_validation.sh` writes them; `data/data.json` from `fetch_data.py`
(PHENIX π⁰ p+p).
""")

code(r"""
import json, os, subprocess, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
HERE = Path.cwd()
RES = HERE / "results"
REFS = HERE / "refs"
def ensure(fn, cmd):
    if not (RES / fn).exists():
        r = subprocess.run([sys.executable, *cmd], capture_output=True, text=True)
        print(r.stdout[-1500:], r.stderr[-1500:])
    return json.loads((RES / fn).read_text()) if (RES / fn).exists() else None
RAA = ensure("auau_raa_run1.json", ["auau_raa.py", "-j", "12"])
PR = ensure("pp_ref_check.json", ["pp_ref_check.py", "-j", "6"])
STAR = json.loads((REFS / "star_auau200_chjet/star_chjet_raa.json").read_text())["centrality"]
PHX = json.loads((REFS / "phenix_auau200_pi0/phenix_pi0_raa_0_10.json").read_text())["points"]
SH = json.loads((REFS / "star_auau200_hadrons/star_hadron_raa.json").read_text())
JS14 = json.loads((REFS / "jetscape_2204_fig14/js_fig14.json").read_text())["panels"]
if RAA:
    print(f"Au+Au: {RAA['auau_events']} events in {RAA['auau_files']} files; p+p: {RAA['pp_events']} events, "
          f"{RAA['pp_events_in_cut']} with a hard parton at |y| < 1; holes: {RAA['hole_subtraction']}")
def js_step(ax_, key, **kw):
    q = JS14[key]; e = [q[0]["lo"]] + [r["hi"] for r in q]; v = [r["value"] for r in q]
    ax_.stairs(v, e, baseline=None, color="C4", lw=1.8, **kw)
def band(ax_, pts, dlo, dhi, color, alpha, zorder=0):
    # a systematic uncertainty as a shaded band through the points: one box per bin (adjacent bins join)
    for q in pts:
        lo_, hi_ = dlo(q), dhi(q)
        ax_.fill_between([q["lo"], q["hi"]], [q["value"] - lo_] * 2, [q["value"] + hi_] * 2,
                         color=color, alpha=alpha, lw=0, zorder=zorder)
def model(key):
    d = RAA["raa"][key]; e = np.array(d["edges"])
    return 0.5 * (e[1:] + e[:-1]), 0.5 * np.diff(e), np.array(d["raa"], float), np.array(d["err"], float), np.array(d["neff_auau"])
""")

md(r"""
## 1. Hadrons

Left: pions, the model's (π⁺+π⁻)/2 at |η| < 0.35 (PHENIX's acceptance; the model's π⁰ are decayed) and at
|y| < 0.5 (STAR's), against PHENIX π⁰ 0–10 % and STAR π± 0–12 %. PHENIX: bars statistical, grey band the
type-B systematic uncertainty (point-to-point correlated); the type-C normalisation (p+p 9.7 %, off-vertex
1.5 %) is not drawn. STAR π±: bars statistical, blue band the systematic uncertainty; the p+p normalisation
(σ_NSD 30.0 ± 3.5 mb) is not drawn. Right: (h⁺+h⁻)/2 at |η| < 0.5 against STAR 0–5 % (filled) and 10–20 %
(open), which bracket a geometric 0–10 %; the table gives statistical and systematic uncertainties only
combined, drawn as bars; the N_bin normalisation (±16 %, ±17 %) is not drawn. Model: the medium's holes
subtracted at hadron level (2204.01163 eq. 28), bars statistical; points with a small effective number of
events (n_eff < 20 in Au+Au: a few events of the lowest p̂_T windows carry the bin) are drawn open.
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
band(ax[0], PHX, lambda q: q["syst_B"], lambda q: q["syst_B"], "0.55", 0.35)
ax[0].errorbar([q["pt"] for q in PHX], [q["value"] for q in PHX], [q["stat"] for q in PHX], fmt="o", ms=4, color="k",
               label="PHENIX π⁰ 0-10 % (bars: stat.)")
ax[0].fill_between([], [], [], color="0.55", alpha=0.35, lw=0, label="PHENIX type-B syst.")
spi = [q for q in SH["pion"]["points"] if q["hi"] > 4.5]
band(ax[0], spi, lambda q: q["syst"], lambda q: q["syst"], "navy", 0.15)
ax[0].errorbar([0.5 * (q["lo"] + q["hi"]) for q in spi], [q["value"] for q in spi], [q["stat"] for q in spi],
               fmt="*", ms=9, color="navy", label="STAR π± 0-12 % (bars: stat.)")
ax[0].fill_between([], [], [], color="navy", alpha=0.15, lw=0, label="STAR π± syst.")
js_step(ax[0], "pion", label="JETSCAPE Fig. 14 (Type 3)")
for c_, mfc in (("0-5%", "navy"), ("10-20%", "white")):
    pts = [q for q in SH["hadron"]["centrality"][c_] if q["hi"] > 4.5]
    ax[1].errorbar([0.5 * (q["lo"] + q["hi"]) for q in pts], [q["value"] for q in pts], [q["stat_syst"] for q in pts],
                   fmt="D", ms=5, color="navy", mfc=mfc, label=f"STAR h± {c_} (bars: stat. ⊕ syst.)")
if RAA:
    for j, key, lab, c in ((0, "pion", "model π, |η| < 0.35 (holes subtracted)", "C3"),
                           (0, "pion_star", "model π±, |y| < 0.5 (holes subtracted)", "C1"),
                           (1, "had_star", "model (h⁺+h⁻)/2, |η| < 0.5 (holes subtracted)", "C3")):
        x, xe, r, e, ne = model(key)
        for sel, mfc in ((ne >= 20, c), (ne < 20, "white")):
            ax[j].errorbar(x[sel], r[sel], e[sel], xe[sel], fmt="s", ms=4, color=c, mfc=mfc,
                           label=lab if mfc == c else (lab.rsplit(" (holes", 1)[0] + ", n_eff < 20" if sel.any() else None))
for a_, t, xl in zip(ax, ("pions", "charged hadrons"), ((4.5, 20.5), (4.5, 15.5))):
    a_.set_title(t, fontsize=10); a_.set_xlim(*xl); a_.set_ylim(0, 1.2); a_.axhline(1, color="k", lw=0.8)
    a_.set_xlabel(r"$p_T$ [GeV]"); a_.legend(fontsize=7)
ax[0].set_ylabel(r"$R_{AA}$")
fig.suptitle("Figure 1. Au+Au 200 GeV 0–10 %: hadron R_AA (model, not vetted)", fontsize=11); fig.tight_layout(); plt.show()
""")

md(r"""
## 2. Charged jets

Anti-k_T R = 0.2, 0.3, 0.4, constituents p_T > 0.2 GeV, |η_jet| < 1 − R; STAR's definition: the 5 GeV
leading charged track required of the Au+Au jets only (2204.01163 imposes it "in the same way as done in the
experiment"). **The model result** (red squares, bars statistical) has the medium's holes subtracted at hadron
level: the negative hadrons within ΔR < R of the jet axis, eq. (28) of 2204.01163. The thin dotted red line is
the same model before the hole subtraction, shown for comparison only.
STAR (Fig. 17 of 2006.00582): stars; points below ≈ 15 GeV (R = 0.2) and 17 GeV (R = 0.3, 0.4) are "biased" by
the leading-track cut (open stars). Statistical bars as read from the figure: hidden by the marker there, so
they are below the marker size (zero in the refs file). Systematic uncertainty as a band: the inner, darker band
is the shape component, the lighter outer band the shape and the correlated components added in quadrature
(asymmetric as tabulated); the normalisation uncertainties (T_AA, the PYTHIA reference) are not per point and
not drawn.
""")

code(r"""
fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
for j, R in enumerate((0.2, 0.3, 0.4)):
    pts = STAR["0-10"][f"R{R}"]
    tot = lambda q, s_: np.hypot(q.get(f"sys_corr_{s_}", 0.0), q.get(f"sys_shape_{s_}", 0.0))
    band(ax[j], pts, lambda q: tot(q, "lo"), lambda q: tot(q, "hi"), "navy", 0.12)
    band(ax[j], pts, lambda q: q.get("sys_shape_lo", 0.0), lambda q: q.get("sys_shape_hi", 0.0), "navy", 0.22)
    for q in pts:
        ax[j].errorbar(0.5 * (q["lo"] + q["hi"]), q["value"], [[q["stat_lo"]], [q["stat_hi"]]], fmt="*", ms=10,
                       color="navy", mfc="navy" if q["kind"] == "unbiased" else "white")
    ax[j].plot([], [], "*", ms=10, color="navy", label="STAR 0-10 %, unbiased (stat. bars < marker)")
    ax[j].plot([], [], "*", ms=10, color="navy", mfc="white", label="STAR 0-10 %, biased")
    ax[j].fill_between([], [], [], color="navy", alpha=0.22 + 0.12 - 0.22 * 0.12, lw=0, label="STAR syst., shape")
    ax[j].fill_between([], [], [], color="navy", alpha=0.12, lw=0, label="STAR syst., shape ⊕ correlated")
    js_step(ax[j], f"chjet_R{R}", label="JETSCAPE Fig. 14 (Type 3)")
    if RAA:
        x, xe, r, e, ne = model(f"chjet_R{R}_star")
        ax[j].errorbar(x, r, e, xe, fmt="s", ms=4, color="C3", label="model (holes subtracted)")
        x, xe, r, e, ne = model(f"chjet_R{R}_star_raw")
        ax[j].plot(x, r, ":", lw=0.9, color="C3", label="model before hole subtraction, for comparison")
    ax[j].set_title(f"charged jets R = {R}", fontsize=10); ax[j].set_xlim(7, 32); ax[j].set_ylim(0, 1.2)
    ax[j].axhline(1, color="k", lw=0.8); ax[j].set_xlabel(r"$p_{T,jet}$ [GeV]"); ax[j].legend(fontsize=7)
ax[0].set_ylabel(r"$R_{AA}$")
fig.suptitle("Figure 2. Au+Au 200 GeV 0–10 %: charged-jet R_AA (model, not vetted)", fontsize=11); fig.tight_layout(); plt.show()
""")

md(r"""
## 3. The p+p reference: PP19 against the p+p data and Pythia 8

PP19 (`refs/pp19_200.xml`: PythiaGun with Pythia's ISR and MPI, FSR off; MATTER in vacuum to Q0 = 1 GeV;
Colorless) and standalone Pythia 8.312, Monash and STAR's Detroit tune (`refs/pythia_ref.py`), all with
iColored's decays (π⁰, η and resonances decay, the weakly decaying strange hadrons do not: the data's
primary particles), the same p̂_T windows from 5 GeV (hadrons compared from 6 GeV). Data: STAR π± and
(h⁺+h⁻)/2 p+p (the references of STAR's R_AA; NSD yields × 30 mb) and PHENIX π⁰ (`data/data.json`). Grey
boxes: the data's uncertainty. Right: PP19's charged jets over Pythia's, the underlying event (the mean
charged p_T in two perpendicular cones) subtracted from both. STAR's charged-jet R_AA uses PYTHIA 6 Perugia
2012 as its p+p reference, not available here; Monash and Detroit stand in for it.
""")

code(r"""
DD = json.loads((HERE / "data/data.json").read_text()) if (HERE / "data/data.json").exists() else None
if DD is None:
    print("no data/data.json: run fetch_data.py (PHENIX pi0 p+p is then left out)")
PPS = {"pp19_ic": ("PP19", "C4", "D"), "pythia8_default_ic": ("Pythia 8 Monash", "C1", "s"),
       "pythia8_detroit_ic": ("Pythia 8 Detroit", "C2", "^")}
def pdata(k):
    if k == "pi_star":
        return {(q["lo"], q["hi"]): (q["value"] * 30, np.hypot(q["stat"], q["syst"]) * 30) for q in SH["pp_pion"]["points"]}
    if k == "h_star":
        return {(q["lo"], q["hi"]): (q["value"] * 30, q["stat_syst"] * 30) for q in SH["pp_hadron"]["points"]}
    if DD is None:
        return {}
    P_ = DD["phenix_pi0"]
    return {tuple(e): (v, np.hypot(a, b)) for e, v, a, b in zip(P_["edges"], P_["value"], P_["stat"], P_["sys"])}
def ratio_to_data(n, k, lo=6):
    s = PR["samples"][n]["spectra"][k]; e = s["edges"]; dd = pdata(k); x, xe, r, er, de = [], [], [], [], []
    for i in range(len(e) - 1):
        if e[i] < lo or (e[i], e[i + 1]) not in dd:
            continue
        v, dv = dd[(e[i], e[i + 1])]
        x.append(0.5 * (e[i] + e[i + 1])); xe.append(0.5 * (e[i + 1] - e[i])); r.append(s["value"][i] / v)
        er.append(s["err"][i] / v); de.append(dv / v)
    return map(np.array, (x, xe, r, er, de))
if PR:
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.4))
    for j_, (k, tit) in enumerate((("pi_star", "π±, |y| < 0.5: model / STAR p+p"), ("pi_phenix", "π (model) / PHENIX π⁰ p+p, |y| < 0.35"),
                                   ("h_star", "(h⁺+h⁻)/2, |η| < 0.5: model / STAR p+p"))):
        x = []
        for n, (lab, c, mk) in PPS.items():
            if n not in PR["samples"]:
                continue
            x, xe, r, er, de = ratio_to_data(n, k)
            ax[j_].errorbar(x + {"pp19_ic": 0.0, "pythia8_default_ic": 0.12, "pythia8_detroit_ic": -0.12}[n], r, er, fmt=mk, ms=4, color=c, label=lab)
        for xx, xw, d_ in zip(x, xe, de) if len(x) else ():
            ax[j_].add_patch(plt.Rectangle((xx - xw, 1 - d_), 2 * xw, 2 * d_, color="0.85", lw=0, zorder=0))
        ax[j_].set_title(tit, fontsize=10); ax[j_].set_ylim(0, 2.5); ax[j_].axhline(1, color="k", lw=0.8); ax[j_].set_xlabel(r"$p_T$ [GeV]")
    ax[0].set_ylabel("model / data"); ax[0].legend(fontsize=7)
    if "pp19_ic" in PR["samples"]:
        for Rj, ls in ((0.2, ":"), (0.3, "--"), (0.4, "-")):
            s0 = PR["samples"]["pp19_ic"]["spectra"][f"chjet_R{Rj}_uesub"]; e = np.array(s0["edges"]); xc = 0.5 * (e[1:] + e[:-1])
            for n, c in (("pythia8_default_ic", "C1"), ("pythia8_detroit_ic", "C2")):
                if n in PR["samples"]:
                    ax[3].plot(xc, np.array(s0["value"]) / np.array(PR["samples"][n]["spectra"][f"chjet_R{Rj}_uesub"]["value"]),
                               ls, color=c, marker="o", ms=3, label=f"R = {Rj}: PP19 / {PPS[n][0]}")
    ax[3].set_ylim(0, 1.6); ax[3].set_xlim(7, 32); ax[3].axhline(1, color="k", lw=0.8); ax[3].legend(fontsize=6.5, loc="lower left")
    ax[3].set_title("charged jets (UE-subtracted): PP19 / Pythia 8", fontsize=10); ax[3].set_xlabel(r"$p_{T,jet}$ [GeV]")
    fig.suptitle("Figure 3. The p+p reference: PP19 and Pythia 8 against p+p data (model, not vetted)", fontsize=11)
    fig.tight_layout(); plt.show()
""")

md(r"""
## Notes

- One hard scattering per Au+Au event: R_AA = Σ_AA w dN/dp_T / Σ_pp w dN/dp_T with w = σ_window / N_window;
  errors from the summed squared weights, with the events that share a reused MUSIC event as one group.
- The p+p reference gets the same cut as the Au+Au jobs (a hard parton at |y| < 1), from its stored hardest
  partons.
- `auau_raa.py --min-entries N` applies a stitching rule (a p̂_T window enters a bin only with ≥ N p+p events
  there) and reports the yield it leaves out; without it every window enters every bin.
- Numbers and conclusions are kept in a local, git-ignored note next to the README, not here.
""")

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell{i:02d}"
(HERE / "auau_validation.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print("wrote", HERE / "auau_validation.ipynb")
