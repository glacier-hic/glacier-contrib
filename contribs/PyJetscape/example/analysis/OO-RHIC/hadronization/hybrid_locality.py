#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hadronization/hybrid_locality.py

How local HybridHadronization's colour closures are: from a job log with <JetHadronization><debug_string_pt> (every
string hadron above the threshold at |eta| < 1 logs its string's input partons, "HybridStringDebug ... partons
type:pid:pT:eta:phi", type q shower / t thermal / f fake / x other), per string (deduplicated within an event and
sample) the thermal partons' pT and their distance to the string's hardest shower parton (delta-eta, delta-phi,
delta-R), and the strings' composition.  Hybrid picks a string's thermal partner as the nearest parton in space-time
position (findcloserepl), with no momentum criterion; this measures how far that is in momentum space.
Optionally (--jet-frag) the hadron classes around the leading parton jet: positive hadrons above --hpt by class
(811 shower-shower recombination, 812 shower-thermal recombination, 821 string without, 822 string with a thermal
parton), in |delta-eta| and delta-R to the jet axis.

    python hybrid_locality.py LOG [LOG ...] [--jet-frag 'DIR/*_hadrons_jet_frag.h5'] [--pass pos]
Model results, not vetted.
"""

from __future__ import annotations

import argparse
import glob
import re
import sys
from pathlib import Path

import numpy as np

LINE = re.compile(r"HybridStringDebug pass (\w+) event (\d+) sample (\d+) hadron (-?\d+) pt (\S+) eta (\S+) phi (\S+)"
                  r".* partons(.*)$")


def dphi(a, b):
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def strings(logs, which):
    """{(log, event, sample, partons tuple)}: the distinct strings of the logged hadrons."""
    out = {}
    for lg in logs:
        with open(lg, errors="replace") as f:
            for line in f:
                m = LINE.search(re.sub(r"\x1b\[[0-9;]*m", "", line))   # JSINFO's colour codes
                if not m or m.group(1) != which:
                    continue
                ps = []
                for tok in m.group(8).split():
                    t = tok.split(":")
                    if len(t) == 5:
                        ps.append((t[0], int(t[1]), float(t[2]), float(t[3]), float(t[4])))
                key = (lg, int(m.group(2)), int(m.group(3)), tuple(ps))
                out.setdefault(key, []).append(float(m.group(5)))
    return out


def summarize(S, label):
    rows, comp = [], {"q only": 0, "with t": 0, "with f": 0}
    n = 0
    for (lg, ev, smp, ps), hpts in S.items():
        q = [p for p in ps if p[0] == "q"]
        t = [p for p in ps if p[0] == "t"]
        n += 1
        comp["with t" if t else ("with f" if any(p[0] == "f" for p in ps) else "q only")] += 1
        if not q or not t:
            continue
        lead = max(q, key=lambda p: p[2])
        for p in t:
            de, dp = p[3] - lead[3], dphi(p[4], lead[4])
            rows.append((lead[2], p[2], de, dp, np.hypot(de, dp), len(t), len(q)))
    R = np.array(rows).reshape(-1, 7)
    print(f"\n{label}: {n} distinct strings with a logged hadron; " + ", ".join(f"{k} {v}" for k, v in comp.items()))
    if not len(R):
        return R
    print(f"  thermal partons on those strings: {len(R)}; per string with thermal partons: median "
          f"{np.median(R[:, 5]):.0f} thermal, {np.median(R[:, 6]):.0f} shower partons")
    print(f"  thermal parton pT [GeV]: median {np.median(R[:, 1]):.2f}, 90 % below {np.percentile(R[:, 1], 90):.2f}")
    for nm, j in (("|delta-eta|", 2), ("delta-phi", 3), ("delta-R", 4)):
        v = np.abs(R[:, j])
        print(f"  {nm:12s} to the string's hardest shower parton: median {np.median(v):.2f}, 68 % below "
              f"{np.percentile(v, 68):.2f}, 90 % below {np.percentile(v, 90):.2f}; share < 0.4: {np.mean(v < 0.4):.2f}, "
              f"> 1: {np.mean(v > 1):.2f}")
    for lo, hi in ((0, 3), (3, 6), (6, 100)):
        s = (R[:, 0] >= lo) & (R[:, 0] < hi)
        if s.sum():
            print(f"    hardest shower parton {lo}-{hi} GeV: {int(s.sum())} thermal partons, delta-R median "
                  f"{np.median(R[s, 4]):.2f}, share < 0.4 {np.mean(R[s, 4] < 0.4):.2f}, |delta-eta| median "
                  f"{np.median(np.abs(R[s, 2])):.2f}")
    return R


def classes(globs, hpt, jeta=0.6):
    """Positive hadrons above hpt by Hybrid class around the leading parton jet (anti-kT R = 0.4, |eta| < jeta)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import icolored_diag as I
    from string_cone_diag import jets_of
    files = sorted(sum((glob.glob(g) for g in globs), []))
    acc = {}
    nj = 0
    for f in files:
        d = I.read(f)
        for u in range(d["n"]):
            par = d["par"][d["po"][u]:d["po"][u + 1]]
            jets = jets_of(par)
            if not len(jets):
                continue
            jpt, je, jp = jets[np.argmax(jets[:, 0])]
            if abs(je) >= jeta:
                continue
            nj += 1
            a = d["uo"][u]
            ns = d["uo"][u + 1] - a
            s0, s1 = d["so"][a], d["so"][a + ns]
            hp, st = d["hp"][s0:s1].astype(float), d["hst"][s0:s1]
            pt, eta, phi = I.kin(hp)
            ok = (st > 0) & (pt > hpt)
            de = eta - je
            dr = np.hypot(de, dphi(phi, jp))
            for c in np.unique(st[ok]):
                m = ok & (st == c)
                acc.setdefault(int(c), []).append(np.column_stack([np.abs(de[m]), dr[m], np.full(m.sum(), 1.0 / ns)]))
    print(f"\npositive hadrons above {hpt:g} GeV around the leading parton jet ({nj} jets, |eta_jet| < {jeta}), per jet:")
    for c in sorted(acc):
        A = np.vstack(acc[c])
        w = A[:, 2]
        print(f"  class {c}: {w.sum() / max(nj, 1):.3f} per jet; share within delta-R < 0.4: "
              f"{w[A[:, 1] < 0.4].sum() / w.sum():.2f}, |delta-eta| > 1.5: {w[A[:, 0] > 1.5].sum() / w.sum():.2f}, "
              f"near side delta-R < 1.6: {w[A[:, 1] < 1.6].sum() / w.sum():.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--label", default=None)
    ap.add_argument("--pass", dest="which", default="pos", choices=("pos", "neg"))
    ap.add_argument("--jet-frag", nargs="*", default=[])
    ap.add_argument("--hpt", type=float, default=2.0)
    a = ap.parse_args(argv)
    summarize(strings(a.logs, a.which), a.label or ", ".join(Path(x).name for x in a.logs))
    if a.jet_frag:
        classes(a.jet_frag, a.hpt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
