#!/usr/bin/env python3
"""
refs/jetscape_2204_fig6/extract_js_fig6.py -- JETSCAPE's MATTER+LBT R_AA in central (0-10 %) Pb+Pb at 5.02 TeV, read
from the vector Fig. 6 (page 15) of arXiv:2204.01163 (PRC 107, 054901 (2023)), all three q-hat types:

    python extract_js_fig6.py PAPER.pdf      # -> js_fig6.json (this folder)

Type 3 (red solid, the paper's final setting): HTL q-hat, alpha_s running at 2ET x alpha_s^fix 0.3, x f(Q^2) above
Q_sw 2 GeV (Matter QhatParametrizationType 5, qhatA 10, qhatB 100; LBT alpha_s 0.3 running).  Type 1 (blue dashed):
both alpha_s fixed at 0.25.  Type 2 (green dotted): running, alpha_s^fix 0.25.  tau0 0.6 fm/c, T_c 0.16 GeV;
TRENTo + free streaming + VISHNU; Colorless (eCMforHadronization 2510 in the paper's XML).
Panels: jets R = 0.4 |y_jet| < 2.8 (ATLAS), jets R = 0.4 |eta_jet| < 0.3 with a 7 GeV leading charged track (ALICE
1909.09718), charged hadrons |eta| < 1 (CMS).  Each model is a step histogram with vertical error bars at the bin
centres; axes from the frame's major ticks (log x for ATLAS and CMS).  Check: CMS's and ATLAS's data points read
with the same mapping, against HEPData.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "OO-RHIC/refs/sphenix_oo_jet"))
import extract_sphenix_oo_jet as X  # noqa: E402

BLACK = "rgb(0%, 0%, 0%)"
TYPES = {"type3": "rgb(100%, 0%, 0%)", "type1": "rgb(0%, 0%, 100%)", "type2": "rgb(0%, 50.195312%, 0%)"}
# panel: transform, x major-tick values (log: decades), log x, y major-tick values from the top
PANELS = {"fjet_R0.4_atlas": ("matrix(0.5528, 0, 0, -0.5528, 320.152, 231.18)", (100, 1000), True, (1.2, 0.0)),
          "fjet_R0.4_alice_lead7": ("matrix(0.56454, 0, 0, -0.56454, 317.613, 415.088)", (60, 140), False, (1.0, -0.2)),
          "had": ("matrix(0.5528, 0, 0, -0.5528, 320.152, 595.19)", (10, 100), True, (1.6, 0.0))}


def calib(ps, tr, xv, logx, yv):
    S = [p["P"] for p in ps if p["tr"] == tr and p["stroke"] == BLACK and p["sw"] == "1.5" and len(p["P"]) == 2]
    V = [P for P in S if abs(P[0, 0] - P[1, 0]) < 1e-3]; H = [P for P in S if abs(P[0, 1] - P[1, 1]) < 1e-3]
    fv = sorted(V, key=lambda P: -np.ptp(P[:, 1]))[:2]; fh = sorted(H, key=lambda P: -np.ptp(P[:, 0]))[:2]
    xl, xr = sorted(P[0, 0] for P in fv); yt, yb = sorted(P[0, 1] for P in fh)
    xt = [(P[0, 0], np.ptp(P[:, 1])) for P in V if abs(max(P[:, 1]) - yb) < 0.3 and np.ptp(P[:, 1]) < 20]
    yk = [(P[0, 1], np.ptp(P[:, 0])) for P in H if abs(min(P[:, 0]) - xl) < 0.3 and np.ptp(P[:, 0]) < 20]
    Lx, Ly = max(t[1] for t in xt), max(t[1] for t in yk)
    mx = sorted(t[0] for t in xt if t[1] > 0.8 * Lx); my = sorted(t[0] for t in yk if t[1] > 0.8 * Ly)
    a0, a1 = (np.log10(xv[0]), np.log10(xv[1])) if logx else xv
    u0, u1 = mx[0], mx[-1]
    def fx(u):
        v = a0 + (np.asarray(u) - u0) * (a1 - a0) / (u1 - u0)
        return 10 ** v if logx else v
    fy = lambda w: yv[0] + (np.asarray(w) - my[0]) * (yv[1] - yv[0]) / (my[-1] - my[0])
    return fx, fy, (xl, xr, yt, yb)


def curve(ps, tr, col, fx, fy, frame):
    xl, xr, yt, yb = frame
    C = [p["P"] for p in ps if p["tr"] == tr and p["stroke"] == col]
    step = max(C, key=len)
    err = [P for P in C if len(P) == 2 and abs(P[0, 0] - P[1, 0]) < 1e-3]
    pts = []
    for a, b in zip(step[:-1], step[1:]):
        if abs(a[1] - b[1]) > 1e-3 or abs(a[0] - b[0]) < 0.5:        # horizontal pieces only
            continue
        u0, u1 = min(a[0], b[0]), max(a[0], b[0])
        if u0 < xl - 0.5 or u1 > xr + 0.5:
            continue
        xc = 0.5 * (u0 + u1)
        val = float(fy(a[1]))
        e = [P for P in err if abs(P[0, 0] - xc) < 1.0 and min(P[:, 1]) - 0.5 <= a[1] <= max(P[:, 1]) + 0.5]
        elo = ehi = 0.0
        if e:
            elo, ehi = val - float(fy(max(e[0][:, 1]))), float(fy(min(e[0][:, 1]))) - val
        pts.append({"lo": round(float(fx(u0)), 1), "hi": round(float(fx(u1)), 1), "value": round(val, 4),
                    "err_lo": round(abs(elo), 4), "err_hi": round(abs(ehi), 4)})
    return pts


def data_points(ps, tr, fx, fy):
    """Black error bars (stroke width 2) of the data: (x, y centre)."""
    C = [p["P"] for p in ps if p["tr"] == tr and p["stroke"] == BLACK and p["sw"] == "2" and len(p["P"]) == 2
         and abs(p["P"][0, 0] - p["P"][1, 0]) < 1e-3]
    return sorted((round(float(fx(P[0, 0])), 1), round(float(fy(P[:, 1].mean())), 3)) for P in C)


def main(pdf):
    with tempfile.TemporaryDirectory() as d:
        svg = f"{d}/p15.svg"
        subprocess.run(["pdftocairo", "-svg", "-f", "15", "-l", "15", pdf, svg], check=True, stderr=subprocess.DEVNULL)
        ps = X.paths(svg)
    res = {"source": "JETSCAPE, arXiv:2204.01163 (PRC 107, 054901), Fig. 6, read from the vector figure",
           "model": "MATTER+LBT; type3 = HTL q-hat running x alpha_s^fix 0.3 x f(Q^2) (the paper's final setting); "
                    "type1 = both alpha_s fixed 0.25; type2 = running, alpha_s^fix 0.25; Q_sw 2 GeV, tau0 0.6 fm/c, "
                    "T_c 0.16 GeV; TRENTo + free streaming + VISHNU; Colorless",
           "observables": {"fjet_R0.4_atlas": "jets anti-kT R = 0.4, |y_jet| < 2.8, 0-10 % (ATLAS)",
                           "fjet_R0.4_alice_lead7": "jets R = 0.4, |eta_jet| < 0.3, leading charged track > 7 GeV (ALICE 1909.09718)",
                           "had": "charged hadrons |eta| < 1, 0-10 % (CMS)"},
           "panels": {}, "data_check": {}}
    for k, (tr, xv, logx, yv) in PANELS.items():
        fx, fy, frame = calib(ps, tr, xv, logx, yv)
        res["panels"][k] = {t: curve(ps, tr, col, fx, fy, frame) for t, col in TYPES.items()}
        res["data_check"][k] = data_points(ps, tr, fx, fy)
        for t, pts in res["panels"][k].items():
            print(f"{k:22s} {t}: " + " ".join(f"{q['lo']:g}-{q['hi']:g}:{q['value']:.3f}" for q in pts))
        print(f"{'':22s} data: {res['data_check'][k][:8]}")
    (HERE / "js_fig6.json").write_text(json.dumps(res, indent=1))
    print("->", HERE / "js_fig6.json")


if __name__ == "__main__":
    main(sys.argv[1])
