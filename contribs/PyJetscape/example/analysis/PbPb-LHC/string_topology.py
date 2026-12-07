#!/usr/bin/env python3
"""
analysis/PbPb-LHC/string_topology.py -- the strings X-SCAPE's ColorlessHadronization builds from an event's partons, and
where the string of the event's leading parton runs: vacuum p+p, MATTER alone in Pb+Pb, MATTER + LBT in Pb+Pb, one
p-hat window.  Model results, not vetted.

    python string_topology.py --window 18 23 \\
        --arm "vacuum p+p:$L/pp/*_hadrons_jet_frag.h5" --arm "MATTER only:$R/armB/aa/*_hadrons_jet_frag.h5" \\
        --arm "MATTER+LBT:$L/aa/*_hadrons_jet_frag.h5"
        -> results/string_topology_<lo>_<hi>.json (statistics per arm, and one event per arm for a figure)

The strings are rebuilt from the stored partons (partons/, positive pass: pstat 0 and 1) with a copy of
ColorlessHadronization.cc:294-450 (X-SCAPE contrib): every quark or antiquark is a string end; ends paired in record order
with the nearest unpaired quark in dR = (y, phi); a quark left over, or none at all, gets fake beam remnants
(pT 0.28 GeV, pz = +-eCMforHadronization / 6); each gluon to the string whose two ends are nearest on average; the gluons
of a string chained from its first end by nearest dR.  Then the close-pair loop (:459-537): every pair with
|p_i - p_j| < 0.8 GeV, the parton with the larger |pz| gets pz +- 0.8 GeV, one pass.
For the leading parton's string: its length, its partons within dR < 0.4 of the leader and on the away side
(|dphi| > pi/2), its two ends (within 0.4, away side, a fake remnant), whether the hardest away-side parton is on it,
the leader's direct colour neighbours (pT, dR), and the partons the shift moves (at least once:
below the emulator's count of kicks, as a parton can be kicked several times).
The exported event of an arm: the first event in file order whose leading string has the arm's median length and the
arm's most common end topology (vacuum and MATTER only: an end on the away side; MATTER + LBT: an end within 0.4).
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _pbpb_paths as P  # noqa: E402

SHIFT = 0.8
P_FAKE = 2510.0 / 6.0


def yphi(p):
    y = 0.5 * np.log(np.maximum(p[:, 0] + p[:, 3], 1e-300) / np.maximum(p[:, 0] - p[:, 3], 1e-300))
    return y, np.arctan2(p[:, 2], p[:, 1])


def dphi(a, b):
    d = np.abs(a - b) % (2 * np.pi)
    return np.where(d > np.pi, 2 * np.pi - d, d)


def dR(y1, f1, y2, f2):
    return np.hypot(y1 - y2, dphi(f1, f2))


def colorless_strings(pid, p, rng, shift):
    """pid (N,), p (N, 4: E px py pz) -> pid, col, acol, p (fake remnants appended) as ColorlessHadronization hands
    them to Pythia; shift: apply the close-pair loop."""
    pid = list(pid.astype(int)); p = [np.array(r, float) for r in p]
    isq = [i for i, q in enumerate(pid) if abs(q) <= 6]
    done = [0] * len(pid)
    sign = 1.0 if rng.random() > 0.5 else -1.0

    def fake(sz):
        q = np.array([0.0, 0.2, 0.2, sz * P_FAKE]); q[0] = np.sqrt((q[1:] ** 2).sum())
        pid.append(1); p.append(q); done.append(1)
        return len(pid) - 1
    one, two = [], []
    if not isq:
        a = fake(sign); b = fake(-sign); isq += [a, b]; one.append(a); two.append(b)
    k = 0
    while k < len(isq):
        iq = isq[k]
        if not done[iq]:
            done[iq] = 1; one.append(iq)
            cand = [j for j in isq if j != iq and not done[j]]
            if cand:
                Pc = np.array([p[j] for j in cand]); y, f = yphi(Pc); y0, f0 = yphi(p[iq][None])
                j = cand[int(np.argmin(dR(y0[0], f0[0], y, f)))]
                done[j] = 1; two.append(j)
            else:
                j = fake(sign); isq.append(j); two.append(j)
        k += 1
    nstr = len(one)
    Pa = np.array(p); y, f = yphi(Pa)
    my = np.zeros(len(pid), int)
    gl = [i for i, q in enumerate(pid) if q == 21]
    for g in gl:
        d = [(dR(y[g], f[g], y[one[s]], f[one[s]]) + dR(y[g], f[g], y[two[s]], f[two[s]])) / 2 for s in range(nstr)]
        my[g] = int(np.argmin(d))
    col = [0] * len(pid); acol = [0] * len(pid); lab = 102
    for s in range(nstr):
        t = one[s]
        if pid[t] > 0:
            col[t] = lab
        else:
            acol[t] = lab
        lab += 1; link = t
        while True:
            cand = [g for g in gl if not done[g] and my[g] == s]
            if not cand:
                break
            g = cand[int(np.argmin(dR(y[link], f[link], y[cand], f[cand])))]
            done[g] = 1
            if col[link] == lab - 1:
                col[g], acol[g] = lab, lab - 1
            else:
                col[g], acol[g] = lab - 1, lab
            lab += 1; link = g
        if col[link] == lab - 1:
            col[two[s]], acol[two[s]] = 0, lab - 1
        else:
            col[two[s]], acol[two[s]] = lab - 1, 0
    if shift:
        for i in range(len(pid)):
            pi = p[i].copy()
            for j in range(i + 1, len(pid)):
                pj = p[j]
                if np.sqrt(((pi[1:] - pj[1:]) ** 2).sum()) < SHIFT:     # the outer parton's values are read once
                    if abs(pi[3]) >= abs(pj[3]):
                        q = pi.copy(); q[3] += (1.0 if pi[3] >= 0 else -1.0) * SHIFT; p[i] = q
                    else:
                        q = pj.copy(); q[3] += (1.0 if pj[3] >= 0 else -1.0) * SHIFT; p[j] = q
    return np.array(pid), np.array(col), np.array(acol), np.array(p)


def chains(col, acol):
    """The strings as ordered index lists, from one end (one colour tag) along the shared tags."""
    by = {}
    for i in range(len(col)):
        for t in (col[i], acol[i]):
            if t:
                by.setdefault(int(t), []).append(i)
    seen, out = set(), []
    for i in range(len(col)):
        if i in seen or (col[i] != 0) == (acol[i] != 0):
            continue
        ch, cur, prev_t = [i], i, None
        seen.add(i)
        while True:
            tags = [t for t in (col[cur], acol[cur]) if t and t != prev_t]
            nxt = [j for t in tags for j in by[int(t)] if j != cur and j not in seen]
            if not nxt:
                break
            t_used = [t for t in tags if nxt[0] in by[int(t)]][0]
            cur, prev_t = nxt[0], t_used
            ch.append(cur); seen.add(cur)
        out.append(ch)
    return out


def event_rows(files, lo, hi, maxev, seed=1):
    rng_seed = seed
    for fn in files:
        import h5py
        import hdf5plugin  # noqa: F401
        with h5py.File(fn) as h:
            n = int(h.attrs["nunits_written"]); pth = h["units/pthat"][:n]
            yl, ys = h["units/parton_y_lead"][:n], h["units/parton_y_sub"][:n]
            keep = np.ones(n, bool) if "parton_ymax" in h.attrs else (np.abs(yl) < 1) | (np.abs(ys) < 1)
            off = h["partons/offsets"][: n + 1]; d = h["partons/data"][: off[-1]].astype(float)
        for e in np.flatnonzero((pth >= lo) & (pth < hi) & keep):
            q = d[off[e]:off[e + 1]]
            q = q[(q[:, 2] >= 0) & (q[:, 2] != 22) & (q[:, 1] != 22)]     # photons pass Colorless without a string
            if len(q) < 2:
                continue
            rng_seed += 1
            yield fn, int(e), q, rng_seed
            maxev -= 1
            if maxev <= 0:
                return


def analyse(q, seed):
    pid0, p40, pst = q[:, 1], q[:, 3:7], q[:, 2]
    nreal = len(pid0)
    pid, col, acol, p = colorless_strings(pid0, p40, np.random.default_rng(seed), shift=False)
    _, _, _, ps = colorless_strings(pid0, p40, np.random.default_rng(seed), shift=True)
    m2 = np.maximum(p[:, 0] ** 2 - (p[:, 1:] ** 2).sum(1), 0.0)            # on-shell after the kick, as Pythia gets it
    ps[:, 0] = np.sqrt((ps[:, 1:] ** 2).sum(1) + m2)
    y, f = yphi(p); ys_, _ = yphi(ps); pt = np.hypot(p[:, 1], p[:, 2])
    ch = chains(col, acol)
    sid = np.full(len(pid), -1)
    for k, c in enumerate(ch):
        sid[c] = k
    L = int(np.argmax(pt[:nreal])); S = ch[sid[L]]
    ends = [S[0], S[-1]]
    away = [i for i in range(nreal) if dphi(f[i], f[L]) > np.pi / 2]
    A = away[int(np.argmax(pt[away]))] if away else -1
    pos = S.index(L); nb = [S[k] for k in (pos - 1, pos + 1) if 0 <= k < len(S)]
    kicked = np.abs(ps[:, 3] - p[:, 3]) > 1e-9
    st = {"n_partons": nreal, "n_quarks": int(np.sum(np.abs(pid0) <= 6)), "n_strings": len(ch), "lead_pt": float(pt[L]),
          "string_size": len(S),
          "in_R04": int(sum(dR(y[i], f[i], y[L], f[L]) < 0.4 for i in S if i < nreal)),
          "away": int(sum(dphi(f[i], f[L]) > np.pi / 2 for i in S if i < nreal)),
          "end_fake": any(i >= nreal for i in ends),
          "end_away": any(i < nreal and dphi(f[i], f[L]) > np.pi / 2 for i in ends),
          "end_near": any(i < nreal and dR(y[i], f[i], y[L], f[L]) < 0.4 for i in ends),
          "away_hard_on_string": bool(A >= 0 and sid[A] == sid[L] and pt[A] > 0.3 * pt[L]),
          "nb_pt": [float(pt[i]) for i in nb if i < nreal],
          "nb_dR": [float(dR(y[i], f[i], y[L], f[L])) for i in nb if i < nreal],
          "kicked_partons_on_string": int(sum(kicked[i] for i in S)),
          "kicked_partons_on_string_left_R04": int(sum(kicked[i] and dR(y[i], f[i], y[L], f[L]) < 0.4
                                               and dR(ys_[i], f[i], y[L], f[L]) >= 0.4 for i in S)),
          "kicked_partons_event": int(kicked.sum())}
    ev = {"lead": L, "lead_string": int(sid[L]), "lead_phi": float(f[L]), "lead_y": float(y[L]),
          "partons": [[round(float(y[i]), 3), round(float(ys_[i]), 3),
                       round(float((f[i] - f[L] + np.pi) % (2 * np.pi) - np.pi), 3), round(float(pt[i]), 3),
                       int(sid[i]), int(abs(pid[i]) <= 6), int(i < nreal and pst[i] == 1), int(i >= nreal), int(kicked[i])]
                      for i in range(len(pid))],
          "strings": [list(map(int, c)) for c in ch]}
    return st, ev


def summary(rows):
    a = lambda k: np.array([r[k] for r in rows], float)
    nbpt = np.concatenate([r["nb_pt"] for r in rows]); nbdr = np.concatenate([r["nb_dR"] for r in rows])
    return {"events": len(rows), "partons": a("n_partons").mean(), "quarks": a("n_quarks").mean(),
            "strings": a("n_strings").mean(), "lead_pt": a("lead_pt").mean(),
            "lead_string_size_median": float(np.median(a("string_size"))),
            "lead_string_in_R04": a("in_R04").mean(), "lead_string_away": a("away").mean(),
            "frac_end_away": a("end_away").mean(), "frac_end_within_R04": a("end_near").mean(),
            "frac_end_fake": a("end_fake").mean(), "frac_away_hard_on_lead_string": a("away_hard_on_string").mean(),
            "neighbour_pt_median": float(np.median(nbpt)), "frac_neighbours_below_2GeV": float((nbpt < 2).mean()),
            "neighbour_dR_median": float(np.median(nbdr)),
            "kicked_partons_on_lead_string": a("kicked_partons_on_string").mean(),
            "kicked_partons_out_of_R04_on_lead_string": a("kicked_partons_on_string_left_R04").mean(),
            "kicked_partons_per_event": a("kicked_partons_event").mean()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window", nargs=2, type=float, default=(18, 23))
    ap.add_argument("--arm", action="append", required=True, help="'NAME:GLOB' of jet_frag files with partons/")
    ap.add_argument("--events", type=int, default=400)
    a = ap.parse_args(argv)
    lo, hi = a.window
    out = {"window": [lo, hi], "p_fake": P_FAKE, "arms": {}}
    for spec in a.arm:
        name, g = spec.split(":", 1)
        rows, evs = [], []
        for fn, e, q, seed in event_rows(sorted(glob.glob(g)), lo, hi, a.events):
            st, ev = analyse(q, seed)
            rows.append(st); evs.append((fn, e, st, ev))
        s = summary(rows)
        med = s["lead_string_size_median"]
        near = "end_near" if s["frac_end_within_R04"] > s["frac_end_away"] else "end_away"
        pick = next(x for x in evs if abs(x[2]["string_size"] - med) <= 1 and x[2][near]
                    and abs(x[2]["lead_pt"] - s["lead_pt"]) < 0.25 * s["lead_pt"])
        out["arms"][name] = {"summary": s, "event": {"file": Path(pick[0]).name, "index": pick[1],
                                                      "selection": f"first event with string size within 1 of the median "
                                                                   f"{med:g}, {near}, leading pT within 25 % of the mean",
                                                      "stats": pick[2], **pick[3]}}
        print(name, json.dumps({k: round(v, 3) for k, v in s.items()}))
        print("  event:", Path(pick[0]).name, pick[1], {k: v for k, v in pick[2].items() if not isinstance(v, list)})
    P.RESULTS.mkdir(exist_ok=True)
    fn = P.RESULTS / f"string_topology_{lo:g}_{hi:g}.json"
    fn.write_text(json.dumps(out))
    print("->", fn)


if __name__ == "__main__":
    sys.exit(main())
