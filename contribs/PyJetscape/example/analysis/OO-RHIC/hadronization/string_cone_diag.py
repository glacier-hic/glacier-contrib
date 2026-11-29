#!/usr/bin/env python3
"""
analysis/OO-RHIC/hadronization/string_cone_diag.py -- where the extra jet energy of string hadronization in Au+Au comes
from: parton-level jets against the hadrons in the same cone, for iColored (replayed in standalone Pythia from the
stored hadronization_input/, as icolored_diag.py) and Colorless without the close-pair shift (colorless_emul.py), in
central Au+Au (run 1' part c) and in p+p (pp_ref) in the same pTHat windows (5-7, 7-9 GeV).

    python string_cone_diag.py -j 24 --auau 'DIR/*_hadrons_jet_frag.h5' --pp 'DIR1/*.h5' 'DIR2/*.h5' --out OUT.npz

Jets: anti-kT R = 0.4 on the positive partons (pstat >= 0: shower and recoils; holes not clustered), pT > 5 GeV,
|eta| < 0.6.  Per jet: the partons' scalar pT in the cone (dR < 0.4 of the axis), the holes' pT in the cone, and the
final hadrons' scalar pT in the cone, for each model.  The cone hadron pT is split
  - by how its primary hadron was made (Pythia status 81: ministring -> one hadron, 82: ministring -> two hadrons,
    83/84: normal string, 85-89: junction topologies), and
  - by what its string (colour singlet) contains: jet partons only, + recoils, + iColored's partners (on a hole's
    momentum), + beam remnants, + fake ends.
The cone hadron pT also by exclusive string category (had_cat_*): strings with a recoil (pstat 1); else with a soft
shower parton (lab energy < --soft-e, default 2 GeV); else hard only (shower partons above it, plus remnant, partner or
fake ends; had_hard_remnant: those with a remnant), next to the stored partons in the cone by kind (par_hard, par_soft,
par_recoil).  And by local attribution (att_*): each cone hadron's pT shared out by its string's input pT inside the
cone by parton kind (hard / soft shower, recoil, partner, remnant, fake; nocone: the string has no input parton there).
Per string feeding a cone also where its input energy sits: in the cone, the away hemisphere, forward (|eta| > 2),
or near side outside the cone.  Per jet also the model's own input in the cone by class (in_jet, in_recoil, in_remnant, in_partner, in_fake).
Per string with hadrons in a cone: the energy of its primary hadrons over the energy of its input partons (above 1:
energy handed over from collapsing ministrings, the mechanism of Hybrid's hard negative tail; the string's input
partons are traced through every mother, including Pythia's merging of nearby partons, status 73), and the cone pT with
every hadron scaled back by its string's ratio (had_corr: the cone without the handed-over energy).  Per event: the
energy strings gain and lose in the handover.  Per event: strings,
ministrings (81/82) and their mass.  Model results, not vetted.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import icolored_diag as I  # noqa: E402
import colorless_emul as C  # noqa: E402

R, JPTMIN, JETA = 0.4, 5.0, 0.6
CONTENT = ("jet_only", "recoil", "partner", "remnant", "fake")      # string content flags
PRIM = ("s81", "s82", "s8384", "s85")                               # primary-hadron status groups
KIND = ("hard", "soft", "recoil", "partner", "remnant", "fake", "nocone")   # local attribution (att_*)
CAT = ("hard", "soft", "recoil")    # exclusive string categories: + a recoil; else + a soft shower parton; else hard only
ESOFT = 2.0                         # [GeV] lab-frame energy below which a shower parton counts as soft (--soft-e)
INVISIBLE = (12, 14, 16)


def jets_of(par):
    """Parton-level anti-kT jets of the positive partons: (pt, eta, phi) arrays."""
    import awkward as ak
    import fastjet
    pos = par[par[:, 2] >= 0]
    if not len(pos):
        return np.zeros((0, 3))
    parts = ak.Array([{"px": float(r[4]), "py": float(r[5]), "pz": float(r[6]), "E": float(r[3])} for r in pos])
    cs = fastjet.ClusterSequence(parts, fastjet.JetDefinition(fastjet.antikt_algorithm, R))
    js = cs.inclusive_jets(min_pt=JPTMIN)
    out = []
    for j in js:
        px, py, pz = float(j["px"]), float(j["py"]), float(j["pz"])
        pt = np.hypot(px, py)
        eta = np.arcsinh(pz / max(pt, 1e-12))
        if abs(eta) < JETA:
            out.append((pt, eta, np.arctan2(py, px)))
    return np.array(out).reshape(-1, 3)


def classify_icolored(par, inp):
    """iColored input rows -> class index into I.CLASSES (jet, recoil, remnant, partner, fake, unknown)."""
    key = {tuple(np.round(r[4:7], 6)): int(r[2]) for r in par if r[2] >= 0}
    hole = {tuple(np.round(r[4:7], 6)) for r in par if r[2] == -1}
    cls = np.empty(len(inp), int)
    for i, r in enumerate(inp):
        k = tuple(np.round(r[4:7], 6))
        if k in key:
            st = key[k]
            cls[i] = 0 if st in (0, 1000) else (1 if st == 1 else 5)
        elif r[4] == 0 and r[5] == 0 and abs(r[3] - 1) < 1e-9:
            cls[i] = 4
        elif k in hole:
            cls[i] = 3
        else:
            cls[i] = 2
    return cls


def analyse(ev, n_input, cls, jets, par):
    """One hadronized event (Pythia record ev; input rows 1..n_input with classes cls) against the parton jets."""
    N = ev.size()
    st = np.array([ev[i].status() for i in range(N)])
    m1 = np.array([ev[i].mother1() for i in range(N)])
    m2 = np.array([ev[i].mother2() for i in range(N)])
    P = np.array([[ev[i].e(), ev[i].px(), ev[i].py(), ev[i].pz()] for i in range(N)])
    ids = np.array([ev[i].id() for i in range(N)])
    fin = np.array([ev[i].isFinal() for i in range(N)]) & ~np.isin(np.abs(ids), INVISIBLE)

    def origins(q, acc=None):           # a string parton (or copy, or merged parton) -> all its input rows (0-based)
        acc = set() if acc is None else acc
        if 1 <= q <= n_input and abs(st[q]) == 23:
            acc.add(q - 1)
            return acc
        # Pythia: a mother RANGE m1..m2 only for primary hadrons (81-86); a parton has one mother (71, 72 copies) or
        # exactly two (73: two nearby partons merged before fragmentation, mothers m1 and m2)
        for k in {m1[q], m2[q]}:
            if 0 < k != q:
                origins(k, acc)
        return acc

    def primary(i):                     # a final particle -> its primary hadron
        j = i
        while abs(st[j]) >= 90 and m1[j] > 0:
            j = m1[j]
        return j

    # strings: primary hadrons grouped by their mother range (the string's partons)
    prim_idx = np.where((np.abs(st) >= 81) & (np.abs(st) <= 89))[0]
    strings = {}
    for j in prim_idx:
        lo, hi = m1[j], max(m2[j], m1[j])
        strings.setdefault((lo, hi), []).append(j)
    sinfo = {}
    for (lo, hi), hads in strings.items():
        acc = set()
        for q in range(lo, hi + 1):
            origins(q, acc)
        rows = sorted(acc)
        c = cls[rows] if rows else np.zeros(0, int)
        E_in = float(P[[r + 1 for r in rows], 0].sum()) if rows else 0.0    # the input rows' original energies
        tot = P[[r + 1 for r in rows]].sum(0) if rows else np.zeros(4)
        mass = float(np.sqrt(max(tot[0] ** 2 - (tot[1:] ** 2).sum(), 0.0)))
        flags = {"recoil": bool((c == 1).any()), "partner": bool((c == 3).any()), "remnant": bool((c == 2).any()),
                 "fake": bool((c == 4).any())}
        flags["jet_only"] = not any(flags.values())
        Er = P[[r + 1 for r in rows], 0] if rows else np.zeros(0)
        soft = bool(((c == 0) & (Er < ESOFT)).any())
        flags["cat"] = "recoil" if flags["recoil"] else ("soft" if soft else "hard")
        sinfo[(lo, hi)] = (E_in, float(P[hads, 0].sum()), mass, flags, int(abs(st[hads[0]])), rows)
    # final hadrons -> string key, primary status
    hk, hprim = {}, {}
    for i in np.where(fin)[0]:
        j = primary(i)
        if 81 <= abs(st[j]) <= 89:
            hk[i] = (m1[j], max(m2[j], m1[j]))
            hprim[i] = int(abs(st[j]))
    fpt, feta, fphi = I.kin(P[fin])
    ipt, ieta, iphi = I.kin(P[1:n_input + 1])          # the input rows as handed to Pythia
    fidx = np.where(fin)[0]
    ppt, peta, pphi = I.kin(par[:, 3:7])
    pos, hole = par[:, 2] >= 0, par[:, 2] == -1
    jrows, srows = [], []
    for (jpt, jeta, jphi) in jets:
        inc = I.dr(jeta, jphi, feta, fphi) < R
        pin = I.dr(jeta, jphi, peta, pphi) < R
        row = {"jet_pt": jpt, "parton_pt": float(ppt[pos & pin].sum()), "hole_pt": float(ppt[hole & pin].sum()),
               "had_pt": float(fpt[inc].sum())}
        # the stored partons in the cone by kind: shower (pstat 0, 1000) above / below ESOFT in energy, recoils (pstat 1)
        shw = np.isin(par[:, 2], (0, 1000))
        row["par_hard"] = float(ppt[pin & shw & (par[:, 3] >= ESOFT)].sum())
        row["par_soft"] = float(ppt[pin & shw & (par[:, 3] < ESOFT)].sum())
        row["par_recoil"] = float(ppt[pin & (par[:, 2] == 1)].sum())
        for c_ in CAT:
            row["had_cat_" + c_] = 0.0
        row["had_hard_remnant"] = 0.0      # of had_cat_hard: strings that also end on a beam remnant
        for k_ in KIND:
            row["att_" + k_] = 0.0         # hadron pT shared by the string's input pT in this cone, by parton kind
        kind_in = np.full(n_input, 6)
        Ein = P[1:n_input + 1, 0]
        kind_in[(cls == 0) & (Ein >= ESOFT)] = 0
        kind_in[(cls == 0) & (Ein < ESOFT)] = 1
        kind_in[cls == 1] = 2
        kind_in[cls == 3] = 3
        kind_in[cls == 2] = 4
        kind_in[cls == 4] = 5
        share = {}
        # the model's own input in the cone, by class (iColored: + partners, remnants; Colorless: + fake ends)
        iin = I.dr(jeta, jphi, ieta, iphi) < R
        for k_, c_ in enumerate(I.CLASSES):
            row["in_" + c_] = float(ipt[iin & (cls == k_)].sum())
        for p_ in PRIM:
            row["had_" + p_] = 0.0
        for c_ in CONTENT:
            row["had_" + c_] = 0.0
        row["had_corr"] = 0.0          # each hadron scaled by its string's E(input partons) / E(primary hadrons)
        seen = set()
        for k, i in enumerate(fidx[inc]):
            pt_i = fpt[inc][k]
            s = hk.get(i)
            if s is None:
                continue
            pr = hprim[i]
            row["had_" + ("s81" if pr == 81 else "s82" if pr == 82 else "s8384" if pr in (83, 84) else "s85")] += pt_i
            fl = sinfo[s][3]
            row["had_corr"] += pt_i * (sinfo[s][0] / sinfo[s][1] if sinfo[s][1] > 0 else 1.0)
            for c_ in CONTENT:
                if fl[c_]:
                    row["had_" + c_] += pt_i
            row["had_cat_" + fl["cat"]] += pt_i
            if s not in share:                 # the string's input pT inside this cone, by kind
                rs = np.array(sinfo[s][5], int)
                w = np.zeros(len(KIND))
                if len(rs):
                    m_ = iin[rs]
                    np.add.at(w, kind_in[rs][m_], ipt[rs][m_])
                share[s] = w / w.sum() if w.sum() > 0 else np.eye(len(KIND))[KIND.index("nocone")]
            for k_, f_ in zip(KIND, share[s]):
                row["att_" + k_] += pt_i * f_
            if fl["cat"] == "hard" and fl["remnant"]:
                row["had_hard_remnant"] += pt_i
            seen.add(s)
        for s in seen:
            E_in, E_h, mass, fl, pst, rows_s = sinfo[s]
            # where the string's input energy sits relative to this jet: in the cone, the away hemisphere,
            # forward (|eta| > 2, beam direction), or elsewhere (near side, outside the cone)
            Ei = P[[r + 1 for r in rows_s], 0] if rows_s else np.zeros(0)
            if len(rows_s):
                re_, rp_ = ieta[rows_s], iphi[rows_s]
                dphi = np.abs((rp_ - jphi + np.pi) % (2 * np.pi) - np.pi)
                inc_ = I.dr(jeta, jphi, re_, rp_) < R
                fwd_ = ~inc_ & (np.abs(re_) > 2.0)
                away_ = ~inc_ & ~fwd_ & (dphi > np.pi / 2)
                near_ = ~inc_ & ~fwd_ & ~away_
                geo = [float(Ei[m].sum()) for m in (inc_, away_, fwd_, near_)]
            else:
                geo = [0.0] * 4
            srows.append((jpt, E_in, E_h, mass, pst, fl["recoil"], fl["partner"], fl["remnant"], fl["fake"], *geo))
        jrows.append(row)
    gain = np.array([v[1] - v[0] for v in sinfo.values()])
    ev_row = {"n_strings": len(sinfo), "n_mini": sum(1 for v in sinfo.values() if v[4] in (81, 82)),
              "n_mini1": sum(1 for v in sinfo.values() if v[4] == 81),
              "E_gain": float(gain[gain > 0].sum()), "E_loss": float(-gain[gain < 0].sum())}
    return jrows, srows, ev_row


def one(args):
    path, sample, seed = args
    d = I.read(path)
    py = C.pythia()                # Check:event = off (as Colorless; iColored's replay is unaffected)
    ev = py.event
    rng = np.random.default_rng(seed)
    out = {m: {"jets": [], "strings": [], "events": []} for m in ("icol", "clns")}
    reproduced = 0
    for u in range(d["n"]):
        par = d["par"][d["po"][u]:d["po"][u + 1]]
        jets = jets_of(par)
        # iColored replay from the stored input
        inp = d["inp"][d["io"][u]:d["io"][u + 1]]
        cls = classify_icolored(par, inp)
        ev.reset()
        for r in inp:
            ev.append(int(r[0]), 23, int(r[1]), int(r[2]), r[4], r[5], r[6], r[3], r[7])
        py.rndm.init(int(d["seed"][u]) % 900000000 + 1)
        if py.next():
            j, s, e = analyse(ev, len(inp), cls, jets, par)
            for x in j:
                x["has_medium"] = int(d["has_medium"][u])
            out["icol"]["jets"] += j; out["icol"]["strings"] += s; out["icol"]["events"].append(e)
            hp_s, hid_s, _ = I.hadrons_of(d, u)
            fin = [ev[i].id() for i in range(ev.size()) if ev[i].isFinal() and abs(ev[i].eta()) < d["eta_max"]]
            reproduced += int(len(fin) == len(hid_s) and np.array_equal(np.array(fin), hid_s))
        # Colorless without the shift (emulated) on the positive partons
        stp = par[:, 2].astype(int)
        q = par[np.isin(stp, (0, 1000, 22, 1))]
        isphot = q[:, 1] == 22
        qq = q[~isphot]
        pid, col, acol, p = C.colorless_strings(qq[:, 1], qq[:, [3, 4, 5, 6]], rng, shift=False)
        ccls = np.full(len(pid), 4)                       # appended rows: fake ends
        ccls[:len(qq)] = np.where(np.isin(qq[:, 2].astype(int), (0, 1000)), 0, 1)
        ev.reset()
        for k in range(len(pid)):
            m = py.particleData.m0(int(pid[k]))
            ev.append(int(pid[k]), 23, int(col[k]), int(acol[k]), p[k, 1], p[k, 2], p[k, 3],
                      np.sqrt((p[k, 1:] ** 2).sum() + m * m), m)
        nin = len(pid)
        for r in q[isphot]:
            ev.append(22, 23, 0, 0, r[4], r[5], r[6], r[3], 0.0)
        ccls = np.concatenate([ccls, np.zeros(int(isphot.sum()), int)])
        py.rndm.init(int(rng.integers(1, 900000000)))
        if py.next():
            j, s, e = analyse(ev, nin + int(isphot.sum()), ccls, jets, par)
            for x in j:
                x["has_medium"] = int(d["has_medium"][u])
            out["clns"]["jets"] += j; out["clns"]["strings"] += s; out["clns"]["events"].append(e)
    return sample, out, reproduced, d["n"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--auau", nargs="+", required=True, help="globs of Au+Au iColored files with hadronization_input/")
    ap.add_argument("--pp", nargs="+", required=True, help="globs of p+p (pp_ref) files with hadronization_input/")
    ap.add_argument("--max-files", type=int, default=0, help="per sample (0: all)")
    ap.add_argument("-j", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--soft-e", type=float, default=ESOFT, dest="soft_e",
                    help="lab-frame energy [GeV] below which a shower parton is soft (string categories; default 2)")
    a = ap.parse_args(argv)
    globals()["ESOFT"] = a.soft_e      # forked workers inherit it
    tasks = []
    for sample, globs in (("auau", a.auau), ("pp", a.pp)):
        fs = sorted(f for g in globs for f in glob.glob(g))
        if a.max_files:
            fs = fs[: a.max_files]
        tasks += [(f, sample, 1000 + k) for k, f in enumerate(fs)]
    res = {s: {m: {"jets": [], "strings": [], "events": []} for m in ("icol", "clns")} for s in ("auau", "pp")}
    rep = {"auau": [0, 0], "pp": [0, 0]}
    with ProcessPoolExecutor(max_workers=a.j) as ex:
        for sample, out, r, n in ex.map(one, tasks):
            rep[sample][0] += r; rep[sample][1] += n
            for m in out:
                for k in out[m]:
                    res[sample][m][k] += out[m][k]
    save = {}
    for s in res:
        for m in res[s]:
            J = res[s][m]["jets"]
            if J:
                for k in J[0]:
                    save[f"{s}_{m}_jet_{k}"] = np.array([x[k] for x in J])
            S = np.array(res[s][m]["strings"], float).reshape(-1, 13)   # + E_in in cone, away, forward, near
            save[f"{s}_{m}_strings"] = S
            E = res[s][m]["events"]
            for k in ("n_strings", "n_mini", "n_mini1", "E_gain", "E_loss"):
                save[f"{s}_{m}_ev_{k}"] = np.array([x[k] for x in E])
    save["reproduced"] = np.array([rep["auau"][0], rep["auau"][1], rep["pp"][0], rep["pp"][1]])
    np.savez_compressed(a.out, **save)
    print(f"string_cone_diag.py: iColored replay reproduced the stored hadrons in {rep['auau'][0]}/{rep['auau'][1]} "
          f"Au+Au and {rep['pp'][0]}/{rep['pp'][1]} p+p events -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
