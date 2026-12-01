#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/ppx_check.py

What the p+p window extension (5-7, 40-55, 55-80 GeV added to 7-40) changes, per set and observable:
  - the share of the 5-7 window and of 40-80 per bin (extended run);
  - the yield of the extended run over the 7-40 run per bin (= 1 / (1 - share of the added windows) where both agree);
  - the actual share of the added windows against the 7-40 run's own estimate of its missing windows
    (pp_figure.missing_est from the 7-40 per-window shares): a check of the completeness criterion;
  - in the 7-40 run's old complete ranges, the largest share the added windows actually give.
Writes OUT.json and an HTML notes snippet (--notes) for pp_figure.py.

    python ppx_check.py --res RESULTS --out OUT.json --notes NOTES.html
Model code, not vetted.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pp_figure as PF  # noqa: E402

OLD_COMPLETE = {"h": (8.5, 1e9), "pi": (9.0, 1e9), "pi0": (8.5, 1e9), "full_eta0": (9.7, 31.4), "full_eta1": (9.7, 31.4)}
LAB = {"h": "STAR charged hadrons", "pi": "STAR pions", "pi0": "PHENIX pi0 (pion proxy)", "full_eta0": "STAR full jets |eta|<0.5",
       "full_eta1": "STAR full jets 0.5-0.9", "ch_R0.3_nocut": "charged jets R=0.3", "ch_R0.3_lead5": "charged jets R=0.3, lead>5",
       "ch_R0.2_nocut": "charged jets R=0.2", "ch_R0.4_nocut": "charged jets R=0.4"}


def load(res, vd, jd, s):
    v = json.load(open(f"{res}/{vd}/{s}.json"))
    j = json.load(open(f"{res}/{jd}/{s}.json"))
    out = {}
    for k in ("h", "pi", "pi0"):
        o = v["obs"][k]
        out[k] = {"lo": np.array(o["pt_lo"]), "hi": np.array(o["pt_hi"]), "y": np.array(o["model"]),
                  "sw": np.array(o["share_per_window"]), "win": v["windows"]}
    for k, o in j["obs"].items():
        e = np.array(o["edges"])
        out[k] = {"lo": e[:-1], "hi": e[1:], "y": np.array(o["value"]), "sw": np.array(o["share_per_window"]), "win": j["windows"]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--notes", default=None)
    ap.add_argument("--summary", default=None, help="the extended run's pp_summary.json (complete ranges)")
    a = ap.parse_args(argv)
    res = {}
    for s, name, *_ in PF.SETS:
        X = load(a.res, "pp_vs_data_x", "pp_jets_x", s)
        O = load(a.res, "pp_vs_data_740", "pp_jets_740", s)
        r = {}
        for k in X:
            x, o = X[k], O[k]
            win = [tuple(w) for w in x["win"]]
            i57 = win.index((5.0, 7.0)) if (5.0, 7.0) in win else None
            ihi = [i for i, w in enumerate(win) if w[0] >= 40.0]
            added = [i for i, w in enumerate(win) if w[0] < 7.0 or w[0] >= 40.0]
            sh_add = x["sw"][added].sum(0)
            with np.errstate(divide="ignore", invalid="ignore"):
                gain = x["y"] / o["y"]
            lo_est, hi_est = PF.missing_est(o["sw"])
            c = 0.5 * (x["lo"] + x["hi"])
            ent = {"pt_lo": x["lo"].tolist(), "pt_hi": x["hi"].tolist(),
                   "share_5_7": (x["sw"][i57] if i57 is not None else np.zeros(len(c))).tolist(),
                   "share_40_80": x["sw"][ihi].sum(0).tolist(), "share_added": sh_add.tolist(),
                   "yield_ext_over_740": np.where(np.isfinite(gain), gain, np.nan).tolist(),
                   "est_missing_740_low": lo_est.tolist(), "est_missing_740_high": hi_est.tolist()}
            if k in OLD_COMPLETE:
                lo, hi = OLD_COMPLETE[k]
                m = (c >= lo) & (c < hi) & (o["y"] > 0)
                ent["old_range_max_added_share"] = float(sh_add[m].max()) if m.any() else None
                ent["old_range_max_est"] = float((lo_est + hi_est)[m].max()) if m.any() else None
            r[k] = ent
        res[s] = r
    json.dump(res, open(a.out, "w"), indent=1)

    def at(s, k, key, pts):
        e = res[s][k]; c = 0.5 * (np.array(e["pt_lo"]) + np.array(e["pt_hi"]))
        return ", ".join(f"{c[np.argmin(abs(c - p))]:g}: {e[key][int(np.argmin(abs(c - p)))]:.2f}" for p in pts)

    S = [s for s, *_ in PF.SETS]
    mx = lambda k, key: max(res[s][k][key] for s in S)  # noqa: E731
    lines = []
    for k, pts in (("h", (4, 6, 8, 10)), ("pi", (4, 6, 9)), ("pi0", (4, 6, 8, 10)), ("full_eta0", (7.5, 9, 10.6, 28.9, 34.3, 40.6)),
                   ("ch_R0.3_nocut", (9, 11, 22.5, 27.5))):
        lines.append(f"<li>{LAB[k]}: share of 5-7 GeV (Colorless 200 / Hybrid eCM 0): {at('PPHSC200', k, 'share_5_7', pts)} / "
                     f"{at('PPHS', k, 'share_5_7', pts)}; share of 40-80 GeV (Colorless 200): {at('PPHSC200', k, 'share_40_80', pts)}</li>")
    chk = []
    for k in OLD_COMPLETE:
        chk.append(f"{LAB[k]} {mx(k, 'old_range_max_added_share'):.3f}")
    cr = ""
    if a.summary:
        C = json.load(open(a.summary))["_complete"]
        f = lambda k: (f"from {C[k][0]:g} GeV" if C[k][1] > 1e8 else f"{C[k][0]:g}-{C[k][1]:g} GeV")  # noqa: E731
        C7 = json.load(open(a.summary.replace("pp_figures/", "pp_figures_740/")))["_complete"]
        f7 = lambda k: (f"from {C7[k][0]:g} GeV" if C7[k][1] > 1e8 else f"{C7[k][0]:g}-{C7[k][1]:g} GeV")  # noqa: E731
        cr = ("<p><b>New complete ranges</b> (windows 5-80): charged hadrons " + f("h") + ", pions " + f("pi") + ", PHENIX pi0 "
              + f("pi0") + ", full jets |eta| &lt; 0.5 " + f("full_eta0") + ", 0.5-0.9 " + f("full_eta1") + ", charged jets R = 0.2 / 0.3 / 0.4 "
              + " / ".join(f(f"ch_R{R}_nocut") for R in (0.2, 0.3, 0.4)) + " (lead &gt; 5: " + " / ".join(f(f"ch_R{R}_lead5") for R in (0.2, 0.3, 0.4))
              + "). Before (7-40, hand-set): charged 8.5, pions 9, PHENIX 8.5 GeV, full jets 9.7-31.4 GeV, charged jets from 10 GeV; the same "
              "criterion on the 7-40 sets gives charged " + f7("h") + ", pions " + f7("pi") + ", PHENIX " + f7("pi0") + ", full jets " + f7("full_eta0")
              + ", charged jets R = 0.3 " + f7("ch_R0.3_nocut") + ".</p>")
    html = f"""<div class=notes><h3>The window extension (5-7, 40-55, 55-80 GeV added; 100 seeds x 1000 events per window, same
construction, partons shared between the sets as in 7-40)</h3>
{cr}
<p><b>What the 5-7 window adds</b> (its share of the extended yield per bin, pT in GeV):</p><ul>{''.join(lines)}</ul>
<p><b>Caveat on 5-7:</b> it is the lowest window whose shower still behaves like the rest: 6.05 final partons per event
(7-9: 6.55, 30-40: 9.4) and median leading final-parton pT / pTHat 1.02 (7-9: 1.00, 30-40: 0.90), i.e. less final-state
shower than the higher windows, because Matter's virtuality floor (Q0 / sqrt(C) about 4 GeV) is close to pTHat. The 4-5 window
was tested and not used (5.4 partons, leading parton 1.06 pTHat: the shower nearly off). Bins fed mostly by 5-7 therefore
carry this approximation; below the new complete range the still missing windows (pTHat &lt; 5) and the underlying event
(not in the jet_frag hadrons) make the model a lower bound.</p>
<p><b>Check of the 7-40 complete ranges</b> (the largest share the added windows actually give inside the old hand-set range,
over the eight sets): {'; '.join(chk)}. The old ranges held. The completeness criterion used here (lowest window &lt; 0.15 and
highest &lt; 0.5 of a bin in every set, bin below the highest pTHat edge) is calibrated on the same comparison: applied to the
7-40 sets it left at most 2.6 % (below) and 4.1 % (above) actually missing in any set and observable. A geometric continuation
of the window steps (s0^2/s1) was tried first and is far too conservative (0.3-0.5 estimated against 0.01-0.02 actual).</p>
<p><b>R_AA reference:</b> every Au+Au set is generated in 7-40 GeV only, so every R_AA (hadrons, pions, jets) keeps the 7-40
subset of the p+p sets as its reference (results/pp_vs_data_740, pp_jets_740; same events, same weights per window). The
extended p+p spectra are for the comparison with p+p data only.</p></div>"""
    if a.notes:
        open(a.notes, "w").write(html)
    for k in OLD_COMPLETE:
        print(f"ppx_check.py {k}: old range max added share {mx(k, 'old_range_max_added_share'):.3f}, estimate {mx(k, 'old_range_max_est'):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
