#!/usr/bin/env python3
"""
analysis/OO-RHIC/hybrid_had/make_hybrid_had_nbs.py -- writes the two notebooks of this directory (committed
without outputs; run them, or `--execute`, which also writes executed copies with outputs and HTML to the
git-ignored results/hybrid_had/):

    hybrid_had_models_c.ipynb          iCol-R, Colorless with / without close-pair shift, Hybrid (five settings)
    hybrid_vs_icol_closures_c.ipynb    Hybrid against iColored with its four colour closures

    python make_hybrid_had_nbs.py [--execute] [--only NAME]

Order of every notebook: the positive hadrons (the jet hadronization proper, same partons for every
model), the negative hadrons (the holes; for iColored also the partner copies, for Hybrid also the holes
of the thermal partons it used), then positive - negative.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent

SETUP = r'''import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))
import _paths  # noqa: F401
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import had_compare as H
import had_plots as P
plt.rcParams["figure.dpi"] = 110
pd.set_option("display.width", 220)
YPT = r"$(1/N_{ev})\,d^2N/(dp_T\,d\eta)$ [1/GeV]"
YZ = r"$(1/N_{ev})\,d^2N/(dz\,d\eta)$"
YJ = r"$(1/N_{ev})\,dN/dp_{T,jet}$ [1/GeV]"
YJZ = r"$(1/N_{ev})\,dN/d(p_{T,jet}/\hat{p}_T)$"
RECOMPUTE = False      # True: rerun had_compare.py for these models (new or more files)
if RECOMPUTE:
    for m in MODELS + CHECKS:
        H.run_model(m, j=6)
data = H.load(MODELS + CHECKS)
print({m: (int(d["n_files"]), len(d["key"])) for m, d in data.items()}, "(files, events)")
print("missing (no results yet):", [m for m in MODELS + CHECKS if m not in data])'''

METHOD = """**Method.** Run 1' part (c): Au+Au 200 GeV, b < 4.7 fm (0-10 %), XS-ISR with Type 3 energy loss (Matter
+ LBT), MUSIC reused for 20 events, pTHat windows 5-7 and 7-9 GeV (seeds 969001-969080, 200 events each).
Every model hadronizes **the same partons** (identical event by event), so the models are compared
**per window, paired on the event**: within a window every event has the same weight, no window stitching.
Per event the observables are averaged over its fragmentation samples (iColored and Colorless: n_frag 10
offline; Hybrid: n_frag 5 in the job, thermal partons sampled again per sample).

**Positive and negative hadrons.** The positive hadrons are the jet hadronization proper (each model also
adds medium partons of its own: iColored the holes' colour partners, Hybrid the thermal partons it
recombines or strings with). The negative hadrons subtract what the medium lost: the holes (and the
borrowed partons). Colorless and Hybrid hadronize them themselves (pstat < 0); for iColored
`prod_OO_isr/negative_hadrons.py` hadronizes holes + partner copies, **since 2026-11-28 with random string
pairing**: the nearest-angle pairing used before put nearby holes on low-mass strings that collapsed into
one hadron with both momenta, 4-16x more negative h+- at 2-4 GeV than there are holes (section 3).

**Errors** are statistical, from a bootstrap over the error groups (the 20 events sharing a reused
medium); model ratios are paired (same events, same draws), so the parton-level fluctuations cancel. Ratio
panels show only bins where the reference is positive by more than 3 sigma.

**The two windows** are two jet scales (pTHat ~ 6 and ~ 8 GeV). A difference that lines up in
z = pT / pTHat between them is fragmentation-like; one that lines up in pT is medium-like. Hadrons above
~ 5 GeV are not complete here (higher windows missing): this is not an R_AA.

Model results, not vetted."""


def code(s):
    return nbf.v4.new_code_cell(s)


def md(s):
    return nbf.v4.new_markdown_cell(s)


def positive_cells(ref_name):
    return [
        md("## 2. Positive hadrons\nThe jet hadronization of the same partons; ratio panels to " + ref_name + "."),
        code('P.spectra_figure(data, MODELS, REF, "pt_ch", "pt", "pT [GeV]", YPT, mode="pos", suptitle="h+-, positive hadrons");\n'
             'P.ratio_table(data, MODELS, REF, "pt_ch", mode="pos")'),
        md("### Against z = pT / pTHat (positive)"),
        code('P.z_scaling_figure(data, MODELS, REF, "z_ch", suptitle="h+- against z, positive hadrons: model / reference", mode="pos");'),
        md("### Identified hadrons (positive)\npi+-, then p/pi, K/pi and Lambda/K0S (Lambda and K0S are not decayed: "
           "tau0 < 10 mm/c)."),
        code('P.spectra_figure(data, MODELS, REF, "pt_pi", "pt", "pT [GeV]", YPT, mode="pos", suptitle="pi+-, positive hadrons");\n'
             'P.species_ratio_figure(data, MODELS, [("pt_p", "pt_pi", "(p + pbar) / (pi+ + pi-)", (0, 0.8)),\n'
             '    ("pt_K", "pt_pi", "(K+ + K-) / (pi+ + pi-)", (0, 1.0)),\n'
             '    ("pt_Lam", "pt_K0S", "(Lambda + Lambdabar) / K0S", (0, 2.0))], suptitle="particle ratios, positive hadrons", mode="pos");'),
    ]


def net_cells(ref_name):
    return [
        md("## 4. Positive - negative\nThe jet's hadrons with the medium's loss subtracted. Ratios to " + ref_name +
           " only where it is significantly positive; the second figure shows the difference to it."),
        code('P.spectra_figure(data, MODELS, REF, "pt_ch", "pt", "pT [GeV]", YPT, suptitle="h+- (positive - negative)");\n'
             'P.spectra_figure(data, MODELS, REF, "pt_ch", "pt", "pT [GeV]", YPT, bottom="diff", '
             'suptitle="h+- (positive - negative): difference to the reference");\n'
             'P.ratio_table(data, MODELS, REF, "pt_ch")'),
        code('P.z_scaling_figure(data, MODELS, REF, "z_ch", suptitle="h+- against z, positive - negative: model / reference");'),
    ]


def jet_subtraction_cells(Rs, closures=False):
    rs = ", ".join(f"{R}" for R in Rs)
    extra = (" The closures differ exactly in their partners, so (b) subtracts each closure's own partner copies."
             if closures else
             " (b) does not subtract what a model adds of its own beyond the partners, such as Hybrid's thermal "
             "partons; the difference to (a) shows how much of that its negative pass removes.")
    return [
        md(f"## 6. Jet subtraction: negative hadrons or 2/3 of the parton-level negatives (R = {rs})\n"
           "The same jets (positive charged constituents), subtracted in two ways: (a) the negative charged hadrons "
           "inside dR < R of the jet axis, as in section 5; (b) 2/3 of the transverse momentum of the parton-level "
           "negatives inside dR < R: the holes for every model, for iColored also the copies of its partners (it "
           "hadronized the partners with its positive hadrons). 2/3 is the charged fraction of an isospin-symmetric "
           "hadronization (`oo_analysis_rhic.CHARGED_FRAC`, as in `auau_raa.py` and `closure_bias/validate_holes.py`). "
           "The holes are the same for every model (identical partons) and carry no constituent cut." + extra +
           "\n\nFirst the jet yield with (b) over the yield with (a), then the mean pT subtracted per jet against the "
           "raw jet pT, then the models compared with (b)."),
        code(f'Rs = {tuple(Rs)!r}\n'
             'P.subtraction_figure(data, MODELS, Rs, suptitle="charged jets: parton-level (2/3) against negative-hadron subtraction");\n'
             'P.subtracted_pt_figure(data, MODELS, Rs, suptitle="pT subtracted per jet");\n'
             'P.subtraction_table(data, MODELS, Rs)'),
        code('for R in Rs:\n'
             '    P.spectra_figure(data, MODELS, REF, f"jet{R}_psub", "jet", "pT,jet [GeV]", YJ, mode="as_is", deta=1.0, '
             'suptitle=f"charged jets R = {R}, 2/3 of the parton-level negatives in the cone subtracted");'),
    ]


def nb_models():
    c = [md("# Jet hadronization models on the same partons: iCol-R, Colorless, Hybrid (run 1' part c)\n\n"
            "`hybrid_had/` — HybridHadronization in the Au+Au ISR chain. Models:\n"
            "- **iCol-R**: iColoredHadronization with the real 3dMCGlauber remnants, closure reconnect (n_frag 10)\n"
            "- **CL+CPS**: ColorlessHadronization with its close-pair shift; **CL**: without it (n_frag 10)\n"
            "- **Hybrid original-like**: HybridHadronization without remnants, LBT's partons untagged, "
            "eCMforHadronization 0 (n_frag 5)\n"
            "- **Hybrid remnants**: with the real remnants and LBT's colour tags (n_frag 5)\n"
            "- **Hybrid local negative pass**: Hybrid original-like with the fixed negative pass, the default since "
            "X-SCAPE 8343be9f: the holes, thermal holes included, are strung among themselves, each quark with an "
            "antiquark nearby in rapidity (string mass at least 1 GeV), without recombination and without fake "
            "partons at rest; every thermal hole is hadronized (the original pass drops the holes of thermal "
            "partons used in recombination). The original pass stays available as `<negative_pass_local>0` "
            "(n_frag 5)\n"
            "- **Hybrid, both fixes**: the local negative pass and the thermal-parton sampler corrected on MUSIC's "
            "3+1D surface: the flow velocity converted from Milne to the lab frame with the cell's eta_s, a cell's "
            "parton number from its rest-frame volume u.dsigma, and the surface element times tau "
            "(`<thermal_lab_flow>1`, `<thermal_surface_tau>1`; before, v_z = tau u^eta / u^tau, about 0 at every "
            "eta_s, so forward cells emitted mid-rapidity thermal partons, and the missing tau and an extra gamma "
            "left mid-rapidity with far too few thermal partons and the forward surface with too many); the "
            "original sampler stays available with both switches 0 (n_frag 5)\n"
            "- **Hybrid, both fixes, heavy junctions as strings**: as both fixes, plus `<junction_baryon_mmax>2.0` "
            "(the default since X-SCAPE 1c61608e): a junction that stringprep() cuts out of a junction network becomes "
            "one baryon only if its three partons' invariant mass is at most 2 GeV; a heavier one goes to Pythia as a "
            "junction with three one-quark legs (a Y-shaped string, Hybrid's existing single-junction path). "
            "`<junction_baryon_mmax>0` is the original. Part (c) ran with `<debug_bookkeeping>1`, which logs the "
            "negative pass's input partons (n_frag 5)\n\n"
            "Both Hybrid settings sample their thermal partons on MUSIC's freeze-out surface (Tc = MUSIC's "
            "0.15 GeV; Matter and LBT stop at 0.16). Only Colorless has the close-pair shift.\n\n" + METHOD),
         code('MODELS = ["icol", "cl_shift", "cl_noshift", "hyb_orig", "hyb_fix", "hyb_fix2", "hyb_fix3", "hyb_remn"]\n'
              'CHECKS = ["icol_job", "icol_reco", "icol_negnear", "icol_negfar"]\nREF = "icol"\n' + SETUP),
         md("## 1. Bookkeeping at mid-rapidity\nPer event, |eta| < 1: charged multiplicity (pT > 0.2 GeV) and "
            "energy of the positive and negative hadrons and their difference."),
         code("P.bookkeeping_table(data, MODELS)"),
         *positive_cells("iCol-R"),
         md("## 3. Negative hadrons\nPer model (iColored: random pairing). Then iCol-R's negative pass with the "
            "three pairings, nearest (before the fix), random (now) and farthest (20 files): the nearest pairing "
            "made hadrons harder than the holes (central Au+Au, |eta| < 1, window 5-7 GeV, per event at 2-3 GeV: "
            "0.19 holes + partner copies, 0.71 negative h+- nearest, 0.10 random, 0.07 farthest)."),
         code('P.spectra_figure(data, MODELS, REF, "pt_ch", "pt", "pT [GeV]", YPT, mode="neg", suptitle="h+-, negative hadrons");\n'
              'P.spectra_figure(data, ["icol", "icol_negnear", "icol_negfar"], REF, "pt_ch", "pt", "pT [GeV]", YPT, '
              'mode="neg", ratio_ylim=(0, 6), suptitle="iCol-R negative hadrons: pairing random / nearest (old) / farthest");'),
         md("Hybrid's negative pass, original against local. The original ties every unpartnered hole to a fake parton "
            "at rest; Pythia collapses those light strings and hands their energy to a few recoiling strings, whose "
            "hadrons carry 2-4 times their partons' energy: negative hadrons above 4 GeV where no hole is. The local "
            "pass strings the holes among themselves (seed 969001: fake partons 68.2 -> 1.6 per event, the negative "
            "hadrons' energy factor 1.04 (0.82-1.27) -> 1.00 (0.97-1.01)). Reference: the original pass. The positive "
            "pass is the same model; its ratio checks that (statistical differences only: the random sequence after "
            "the first sample differs)."),
         code('P.spectra_figure(data, ["hyb_orig", "hyb_fix"], "hyb_orig", "pt_ch", "pt", "pT [GeV]", YPT, mode="neg", '
              'suptitle="Hybrid negative hadrons: original pass (reference) against the local pass");\n'
              'P.spectra_figure(data, ["hyb_orig", "hyb_fix"], "hyb_orig", "pt_ch", "pt", "pT [GeV]", YPT, mode="pos", '
              'ratio_ylim=(0.7, 1.3), suptitle="Hybrid positive hadrons: the same positive pass, two runs");'),
         md("The thermal-parton sampler: with the fix, forward surface cells emit forward thermal partons and each "
            "cell gets the partons of its rest-frame volume. Reference: the local negative pass without it."),
         code('for mode, t in (("pos", "positive"), ("neg", "negative")):\n'
              '    P.spectra_figure(data, ["hyb_fix", "hyb_fix2"], "hyb_fix", "pt_ch", "pt", "pT [GeV]", YPT, mode=mode, '
              'suptitle=f"Hybrid {t} hadrons: thermal sampler as before (reference) against fixed");\n'
              'P.spectra_figure(data, ["hyb_orig", "hyb_fix", "hyb_fix2"], "hyb_orig", "pt_ch", "pt", "pT [GeV]", YPT, '
              'suptitle="Hybrid positive - negative: original, local negative pass, both fixes");'),
         md("What the corrected sampler changes (|eta| < 1, per event, the bookkeeping table above; 5-7 / 7-9 GeV). The local negative pass alone keeps the positive hadrons (N_ch 62.0 / 72.0) and lowers the negative ones (63.3 -> 55.5 / 72.7 -> 63.9). With the corrected sampler as well, there are fewer positive charged hadrons (50.9 / 61.3) and more negative ones (61.1 / 72.9), so the net is -10.3 / -11.6. The energy at mid-rapidity, positive - negative, is 2.6 / 4.9 GeV, against 14.0 / 17.6 with the local pass alone, 10.4 / 13.9 with the original and 2.3 / 4.2 for iCol-R. In the cones of the parton jets (5-12 GeV, R = 0.4; `../hadronization/hybrid_locality.py --cone-classes`), per unit of the cone's parton pT: shower-thermal recombination (812) rises from 0.27 to 0.63, and the negative pass's strings with thermal holes (-822) from 0.59 to 0.76. The net goes from 0.40 to 0.36; the holes are 0.25.\n\n"
            "**A new hard tail.** `hybrid_hard_tail.py` counts the charged hadrons at |eta| < 1 above z = pT/pTHat 1, per 1000 samples in the 5-7 GeV window, positive / negative: original 0.33 / 2.95, local negative pass 0.30 / 0.00, both fixes 1.02 / 0.00. With both fixes, the positive ones above z = 1.5 (0.40) are all class 812, up to 15 GeV from pTHat 5.1 GeV. They are decay products of baryons that Hybrid's stringprep() forms from the three partons of a junction whose legs are shared with other junctions. There is no kinematic check, and the baryon's mass is the partons' invariant mass. Now that the thermal partons move with their cells, such a baryon can reach 20 GeV or more. A temporary print (seed 969013, 60 events) found three junction baryons above 3 GeV, of 3.4, 21 and 26 GeV. The 26 GeV one is a soft thermal u-bar and two u-bar at |pz| 12-13 GeV with pT < 0.3 GeV, one forward and one backward, nearly at rest. It is the parent of the campaign's back-to-back anti-proton and pi- of 13 GeV each in that event: their momenta add up to its own. Pythia decays such baryons isotropically. The R_AA notebook shows what this does with all windows."),
         code('import os, hybrid_hard_tail as HT\n'
              'dirs = [str(H.HY / d) for d in ("run1p_c_orig", "run1p_c_fix", "run1p_c_fix2", "run1p_c_fix3") if (H.HY / d).is_dir()]\n'
              'HT.main(["-j", str(min(12, os.cpu_count() or 1))] + dirs) if dirs else print("Hybrid part (c) samples not on this machine")'),
         md("**Heavy junctions as strings** (`hyb_fix3`). Part (c), 80 files: 26,118 junction baryons, all in the "
            "positive pass (0.33 per sample), none above 2 GeV (mass quantiles 10/50/90 %: 1.00 / 1.29 / 1.71 GeV). "
            "The class-812 hadrons above z = 1.5 are gone (window 5-7 GeV, per 1000 samples: 0.40 with both fixes, "
            "0.00 now; the scan above). The spectra and the cone are otherwise unchanged within errors. Reference: "
            "both fixes."),
         code('for mode, t in (("pos", "positive"), ("neg", "negative"), ("net", "positive - negative")):\n'
              '    P.spectra_figure(data, ["hyb_fix2", "hyb_fix3"], "hyb_fix2", "pt_ch", "pt", "pT [GeV]", YPT, '
              'mode=mode, ratio_ylim=(0.7, 1.3), '
              'suptitle=f"Hybrid {t} hadrons: both fixes (reference) against heavy junctions as strings");'),
         md("**The cone bookkeeping** (`hybrid_bookkeeping.py`, from part (c)'s `<debug_bookkeeping>1` log). Parton "
            "jets 5-12 GeV (R = 0.4, |eta| < 0.6, 4296 jets), per unit of the cone's shower-parton pT:\n"
            "- Into the positive pass go the shower partons (1) and the thermal partons it borrows (0.525: 0.325 "
            "recombined, 0.200 as string ends); its hadrons carry 1.127 (out / in 0.74).\n"
            "- Into the negative pass go the holes (0.246) and the same borrowed thermal partons as thermal holes "
            "(0.525); its hadrons carry 0.766 (out / in 0.99).\n"
            "- Net: partons 0.754 (= 1 - holes), hadrons 0.361.\n\n"
            "The borrowed thermal partons enter both passes with the same pT, so they cancel in positive - negative. "
            "A run without thermal partons on seeds 969001-969008 (`hybrid/diag_vacuum/`, `<thermal_partons>0`) "
            "keeps 0.61 positive and 0.37 net, against 0.385 net with them on the same seeds: the thermal partons "
            "change the net cone pT by about 0.01. The negative pass does not subtract more than the holes in the "
            "cone; the net cone pT is what the positive pass keeps of the shower minus the holes.\n\n"
            "The hadron counts do not cancel. Per sample, charged at |eta| < 1, positive / negative / net: N_ch "
            "(pT > 0.2 GeV) 56.1 / 67.1 / -11.0; net by pT: +12.8 below 0.2 GeV, -0.3 at 0.2-0.5, -10.7 at 0.5-1.5, "
            "+0.1 above 1.5 GeV; the energy at |eta| < 1 stays positive (84.3 / 80.7 / +3.7 GeV). On seeds "
            "969001-969008 the thermal partons add 27 charged hadrons (pT > 0.2 GeV) to the positive pass and 45 to "
            "the negative pass (without them the net N_ch is +6.7): the same partons, recombined with shower partons "
            "in one pass and strung among themselves in the other, give different numbers of hadrons. The negative "
            "net yield at 0.5-1.5 GeV comes from that, not from missing or extra energy."),
         code('import hybrid_bookkeeping as HB\n'
              'd = H.HY / "run1p_c_fix3"\n'
              'HB.main(["-j", str(min(12, os.cpu_count() or 1)), str(d)]) if d.is_dir() else print("Hybrid part (c) fix3 samples not on this machine")'),
         *net_cells("iCol-R"),
         code('P.spectra_figure(data, ["icol", "icol_negnear"], REF, "pt_ch", "pt", "pT [GeV]", YPT, bottom="diff", '
              'suptitle="iCol-R positive - negative: random pairing against the old nearest pairing");'),
         md("## 5. Charged jets\nanti-kT, constituents pT > 0.2 GeV, |eta_jet| < 1 - R; the negative charged hadrons in "
            "the cone subtracted (raw: without). Then pT_jet / pTHat (how much of the hard energy the cone holds)."),
         code('for R in H.JET_R:\n'
              '    P.spectra_figure(data, MODELS, REF, f"jet{R}_raw", "jet", "pT,jet [GeV]", YJ, mode="as_is", deta=1.0, '
              'suptitle=f"charged jets R = {R}, positive hadrons only (raw)");\n'
              '    P.spectra_figure(data, MODELS, REF, f"jet{R}_sub", "jet", "pT,jet [GeV]", YJ, mode="as_is", deta=1.0, '
              'suptitle=f"charged jets R = {R}, negatives in the cone subtracted");\n'
              '    P.spectra_figure(data, MODELS, REF, f"jetz{R}_sub", "jetz", "pT,jet / pTHat", YJZ, mode="as_is", deta=1.0, '
              'logy=False, suptitle=f"charged jets R = {R}: pT,jet / pTHat (subtracted)");'),
         *jet_subtraction_cells((0.2, 0.4)),
         md("## 7. Hybrid: where its hadrons come from\nShare of each class among the positive charged hadrons (|eta| < 1)."),
         code('P.composition_figure(data, ["hyb_orig", "hyb_fix", "hyb_fix2", "hyb_fix3", "hyb_remn"], suptitle="HybridHadronization classes");'),
         md("## 8. Checks\niCol-R three ways: offline n_frag 10 (rehadronize_jets.py, from the stored input), in the job "
            "(n_frag 1) and rehadronize_icolored.py (closure reconnect, from the stored partons): the same model, "
            "ratios of the positive hadrons should be 1 within errors."),
         code('P.spectra_figure(data, ["icol", "icol_job", "icol_reco"], REF, "pt_ch", "pt", "pT [GeV]", YPT, mode="pos", '
              'suptitle="iCol-R three ways, positive hadrons", ratio_ylim=(0.7, 1.3));\n'
              'P.ratio_table(data, ["icol_job", "icol_reco"], REF, "pt_ch", mode="pos")'),
         ]
    nb = nbf.v4.new_notebook()
    nb["cells"] = c
    return nb


def nb_closures():
    c = [md("# Hybrid against iColored's colour closures (run 1' part c)\n\n"
            "`hybrid_had/` — how much of the Hybrid / iColored difference is the closing of the colour lines "
            "that end in the medium. iColored (real remnants, n_frag 10) with:\n"
            "- **reconnect** (default): open ends joined within a shower by the shortest string, the holes' "
            "medium partners for the rest\n"
            "- **reconnect_global**: joined across showers too (fewer partners)\n"
            "- **thermal**: every hole gets its medium partner\n"
            "- **fake**: soft (anti)quarks along the beam, no partners\n\n"
            "against Hybrid original-like and Hybrid with remnants (n_frag 5). Each closure's negative hadrons "
            "are its holes + its own partner copies (`rehadronize_icolored.py --store-input`, then "
            "`negative_hadrons.py --pairing random`; fake: holes only).\n\n" + METHOD),
         code('MODELS = ["icol_reco", "icol_rglobal", "icol_thermal", "icol_fake", "hyb_orig", "hyb_remn"]\n'
              'CHECKS = []\nREF = "icol_reco"\n' + SETUP),
         md("## 1. The closures' partners and the bookkeeping\nPer event (from the negative-hadron files): holes, "
            "partners and their energies; then multiplicity and energy at mid-rapidity."),
         code(r'''import glob, h5py, hdf5plugin
recs = []
for m, cl in (("icol_reco", "reconnect"), ("icol_rglobal", "reconnect_global"), ("icol_thermal", "thermal"), ("icol_fake", "fake")):
    acc = {k: [] for k in ("neg_n_holes", "neg_hole_E", "neg_n_partners", "neg_partner_E", "neg_in_E")}
    for f in sorted(glob.glob(str(H.NEG / cl / "c" / "*_hadrons_jet_neg.h5"))):
        try:                                     # a file still being written is skipped
            with h5py.File(f, "r", locking=False) as h:
                n = int(h.attrs["nunits_written"])
                vals = {k: h[f"units/{k}"][:n] for k in acc}
        except (OSError, KeyError):
            continue
        for k in acc:
            acc[k].append(vals[k])
    if acc["neg_in_E"]:
        recs.append({"closure": m, "files": len(acc["neg_in_E"]), **{k: float(np.concatenate(v).mean()) for k, v in acc.items()}})
display(pd.DataFrame(recs).set_index("closure").round(2))
P.bookkeeping_table(data, MODELS)'''),
         *positive_cells("closure reconnect"),
         md("## 3. Negative hadrons"),
         code('P.spectra_figure(data, MODELS, REF, "pt_ch", "pt", "pT [GeV]", YPT, mode="neg", suptitle="h+-, negative hadrons");'),
         *net_cells("closure reconnect"),
         md("## 5. Charged jets R = 0.4"),
         code('P.spectra_figure(data, MODELS, REF, "jet0.4_raw", "jet", "pT,jet [GeV]", YJ, mode="as_is", deta=1.0, '
              'suptitle="charged jets R = 0.4, positive hadrons only (raw)");\n'
              'P.spectra_figure(data, MODELS, REF, "jet0.4_sub", "jet", "pT,jet [GeV]", YJ, mode="as_is", deta=1.0, '
              'suptitle="charged jets R = 0.4, negatives in the cone subtracted");\n'
              'P.spectra_figure(data, MODELS, REF, "jetz0.4_sub", "jetz", "pT,jet / pTHat", YJZ, mode="as_is", deta=1.0, '
              'logy=False, suptitle="charged jets R = 0.4: pT,jet / pTHat (subtracted)");'),
         *jet_subtraction_cells((0.4,), closures=True),
         ]
    nb = nbf.v4.new_notebook()
    nb["cells"] = c
    return nb


NOTEBOOKS = {"hybrid_had_models_c.ipynb": nb_models, "hybrid_vs_icol_closures_c.ipynb": nb_closures}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--execute", action="store_true",
                    help="also run them: executed copies (with outputs) and HTML in results/hybrid_had/")
    ap.add_argument("--only", choices=list(NOTEBOOKS), default=None, help="just this notebook")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(HERE.parent))
    import _paths  # noqa: F401
    out = _paths.RESULTS / "hybrid_had"
    out.mkdir(parents=True, exist_ok=True)
    for name, make in NOTEBOOKS.items():
        if a.only and name != a.only:
            continue
        nbf.write(make(), HERE / name)
        print(f"make_hybrid_had_nbs.py: wrote {HERE / name}")
        if a.execute:
            ex = out / name
            subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                            "--ExecutePreprocessor.timeout=1800", "--output", str(ex), str(HERE / name)],
                           check=True, cwd=HERE)
            subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", str(ex)], check=True,
                           cwd=HERE)
            print(f"make_hybrid_had_nbs.py: executed -> {ex} (+ .html)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
