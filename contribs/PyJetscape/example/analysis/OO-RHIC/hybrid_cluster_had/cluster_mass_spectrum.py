"""
hybrid_cluster_had/cluster_mass_spectrum.py -- phase 0 of Hybrid + cluster: the invariant-mass spectrum
of the strings HybridHadronization hands to Pythia after its string repair, from the
``HybridClusterMass`` lines of a run with ``<JetHadronization><debug_cluster_mass>2``
(X-SCAPE branch ``hybrid_cluster_hadro``).

    python cluster_mass_spectrum.py LOG [LOG ...] --label brick --out ../results/hybrid_cluster_had

One line per string of the successful attempt of each pass (sample and event included)::

    HybridClusterMass ev E sample S pass +|- kind K n N m M emax EMAX ends AB [eth ETH pth PTH]

kind 0 = open chain quark .. antiquark, 1 = closed gluon loop, 2 = a line into a junction system;
ends: s shower, t thermal, f fake, - none; eth, pth (134767a8 and later): energy and pT of the
thermal end of a shower-thermal two-parton string (-1 otherwise). Writes ``<label>_strings.npz`` (all strings), a text
table ``<label>_summary.txt`` and ``<label>_mass.png`` (two-parton strings by end type, both passes;
shower-thermal by the hardest parton's energy).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

LINE = re.compile(r"HybridClusterMass ev (\d+) sample (\d+) pass ([+-]) kind (\d) n (\d+) "
                  r"m (\S+) emax (\S+) ends (\S)(\S)(?: eth (\S+) pth (\S+))?")
ANSI = re.compile(r"\x1b\[[0-9;]*m")  # the logger's colour codes
ENDS = {"s": 0, "t": 1, "f": 2, "-": -1}
PAIR_LABELS = ("sh-sh", "sh-th", "th-th", "with fake")
EBINS = (0., 5., 10., 20., np.inf)
MCUTS = (2.0, 3.8, 4.0, 6.0)


def read(paths):
    rows = []
    for p in paths:
        with open(p, errors="replace") as f:
            for line in f:
                m = LINE.search(ANSI.sub("", line))
                if m:
                    ev, sm, ps, kd, n, mm, em, e1, e2, eth, pth = m.groups()
                    rows.append((int(ev), int(sm), 1 if ps == "+" else 0, int(kd), int(n), float(mm),
                                 float(em), ENDS[e1], ENDS[e2], float(eth or -1), float(pth or -1)))
    if not rows:
        sys.exit("no HybridClusterMass lines (run with <debug_cluster_mass>2)")
    a = np.array(rows, dtype=float)
    names = ("event", "sample", "positive", "kind", "n", "m", "emax", "end1", "end2", "eth", "pth")
    return {k: a[:, i] for i, k in enumerate(names)}


def pair_class(d):
    """two-parton open strings: 0 sh-sh, 1 sh-th, 2 th-th, 3 with a fake end; -1 otherwise"""
    c = np.full(len(d["m"]), -1)
    two = (d["kind"] == 0) & (d["n"] == 2)
    fake = (d["end1"] == 2) | (d["end2"] == 2)
    c[two & fake] = 3
    ok = two & ~fake
    c[ok] = (d["end1"][ok] + d["end2"][ok]).astype(int)
    return c


def summary(d, label):
    c = pair_class(d)
    nev = len(np.unique(d["event"] * 1000 + d["sample"]))
    out = [f"{label}: {len(d['m'])} strings in {nev} event samples"]
    for pos in (1, 0):
        sel = d["positive"] == pos
        out.append(f"\n{'positive' if pos else 'negative'} pass: {sel.sum()} strings "
                   f"(two-parton {np.sum(sel & (c >= 0))}, longer chains "
                   f"{np.sum(sel & (d['kind'] == 0) & (d['n'] > 2))}, gluon loops "
                   f"{np.sum(sel & (d['kind'] == 1))}, into junctions {np.sum(sel & (d['kind'] == 2))})")
        out.append(f"  {'class':10s} {'N':>6s} {'per ev':>7s} " +
                   " ".join(f"{'m<' + str(x):>7s}" for x in MCUTS) + f" {'median':>7s}")
        for k, lab in enumerate(PAIR_LABELS):
            m = d["m"][sel & (c == k)]
            fr = [np.mean(m < x) if len(m) else 0. for x in MCUTS]
            out.append(f"  {lab:10s} {len(m):6d} {len(m) / nev:7.2f} " +
                       " ".join(f"{x:7.3f}" for x in fr) +
                       f" {np.median(m) if len(m) else 0.:7.3f}")
        shth = sel & (c == 1)
        hard = shth & (d["emax"] > 10.)
        out.append("  sh-th share below a cluster mass cut (all / hardest parton above 10 GeV): " + "; ".join(
            f"{cut}: {np.mean(d['m'][shth] < cut) if shth.any() else 0:.3f} / "
            f"{np.mean(d['m'][hard] < cut) if hard.any() else 0:.3f}" for cut in (1.5, 2.0, 2.5, 3.8)))
        out.append("  sh-th by the hardest parton's energy [GeV]:")
        for lo, hi in zip(EBINS[:-1], EBINS[1:]):
            s = sel & (c == 1) & (d["emax"] >= lo) & (d["emax"] < hi)
            m = d["m"][s]
            out.append(f"    [{lo:4.0f},{hi:4.0f}) N {len(m):5d}  median "
                       f"{np.median(m) if len(m) else 0.:6.3f}  m<3.8 "
                       f"{np.mean(m < 3.8) if len(m) else 0.:6.3f}")
    return "\n".join(out)


def plot(d, label, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = pair_class(d)
    nev = len(np.unique(d["event"] * 1000 + d["sample"]))
    bins = np.linspace(0., 12., 49)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for i, pos in enumerate((1, 0)):
        sel = d["positive"] == pos
        for k, lab in enumerate(PAIR_LABELS):
            m = d["m"][sel & (c == k)]
            if len(m):
                ax[i].hist(m, bins=bins, weights=np.full(len(m), 1. / nev), histtype="step",
                           lw=1.6, label=f"{lab} ({len(m)})")
        m = d["m"][sel & (d["kind"] == 0) & (d["n"] > 2)]
        if len(m):
            ax[i].hist(m, bins=bins, weights=np.full(len(m), 1. / nev), histtype="step", ls="--",
                       color="gray", label=f"longer chains ({len(m)})")
        ax[i].axvline(3.8, color="k", lw=0.8, ls=":")
        ax[i].set_title(f"{label}: {'positive' if pos else 'negative'} pass, two-parton strings")
        ax[i].set_xlabel("string invariant mass [GeV]")
        ax[i].set_ylabel("strings per event per bin")
        ax[i].legend(fontsize=8)
    sel = (d["positive"] == 1) & (c == 1)
    for lo, hi in zip(EBINS[:-1], EBINS[1:]):
        m = d["m"][sel & (d["emax"] >= lo) & (d["emax"] < hi)]
        if len(m):
            ax[2].hist(m, bins=bins, weights=np.full(len(m), 1. / nev), histtype="step", lw=1.6,
                       label=f"E_max [{lo:.0f},{hi:.0f}) GeV ({len(m)})")
    ax[2].axvline(3.8, color="k", lw=0.8, ls=":")
    ax[2].set_title(f"{label}: positive pass, shower-thermal by hardest parton")
    ax[2].set_xlabel("string invariant mass [GeV]")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs", nargs="+")
    p.add_argument("--label", default="run")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results" / "hybrid_cluster_had"))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = read(a.logs)
    np.savez_compressed(out / f"{a.label}_strings.npz", **d)
    txt = summary(d, a.label)
    (out / f"{a.label}_summary.txt").write_text(txt + "\n")
    plot(d, a.label, out / f"{a.label}_mass.png")
    print(txt)
    print(f"\nwrote {out}/{a.label}_strings.npz, _summary.txt, _mass.png")


if __name__ == "__main__":
    main()
