"""
hybrid_cluster_had/c_benchmark.py -- benchmark C for the hole rules: what the bulk makes of energy on the
same freeze-out surface (iSS primaries, before decays) against what the negative pass makes of its holes.

    python c_benchmark.py LABEL=DIR [LABEL=DIR ...] [--out ../results/hybrid_cluster_had/benchmark]

Each DIR is a run_prod_oo_isr.py output of a job run with --bulk-hadrons 1 --keep-primaries 1 and, for the
jet hadrons, <pythia_decays>off and <scale_negative_hadrons>0 (so the negative hadrons are primaries with
the energy the negative pass gave them). From ``*_hadrons_bulk_bg_primary.h5`` (iSS primaries) and
``*_hadrons_jet_frag.h5`` (jet hadrons): energy per primary hadron in the lab (all, and |y| < 0.5 with the
mean transverse mass there), and the species mix (pi, K, other mesons, baryons), for the bulk and for the
negative hadrons by status class (-811 recombination, -821/-822 strings, -831/-832 negative clusters).
The fluid rest frame is not available from these files. Model results.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def load(f):
    import h5py
    import hdf5plugin  # noqa: F401
    with h5py.File(f) as h:
        g = h["hadrons"]
        pid = g["pid"][:]
        p = g["p"][:].astype(float)
        st = g["pstat"][:] if "pstat" in g else np.zeros(len(pid), int)
        nev = len(g["sample_offsets"][:]) - 1
    return pid, st, p, nev


def species(pid):
    a = np.abs(pid)
    pi = np.isin(a, (211, 111))
    k = np.isin(a, (321, 311, 130, 310))
    bar = (a // 1000) % 10 != 0  # baryon: a non-zero thousands digit (10213 etc. are mesons)
    other = ~(pi | k | bar)
    return {"pi": pi, "K": k, "other mesons": other, "baryons": bar}


def describe(pid, p, label):
    e = p[:, 0]
    pz = p[:, 3]
    y = 0.5 * np.log(np.maximum(e + pz, 1e-12) / np.maximum(e - pz, 1e-12))
    mid = np.abs(y) < 0.5
    mt = np.sqrt(np.maximum(e ** 2 - pz ** 2, 0.))
    sp = species(pid)
    n = len(pid)
    s = (f"{label:34s} N {n:7d}  <E> {e.mean() if n else 0:.3f}  |y|<0.5: N {mid.sum():6d} <E> "
         f"{e[mid].mean() if mid.any() else 0:.3f} <mT> {mt[mid].mean() if mid.any() else 0:.3f}  mix ")
    s += " ".join(f"{k} {v.mean() if n else 0:.3f}" for k, v in sp.items())
    mes = ~sp["baryons"]
    if mes.any():
        s += f"  | mesons only: <E> {e[mes].mean():.3f}, |y|<0.5 <E> {e[mes & mid].mean() if (mes & mid).any() else 0:.3f}"
    return s


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results" / "hybrid_cluster_had" / "benchmark"))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    txt = ["energy per primary hadron [GeV, lab]; species shares"]
    for r in a.runs:
        lab, d = r.split("=", 1)
        d = Path(d)
        bulk = sorted(d.glob("*_hadrons_bulk_bg_primary.h5"))
        jet = sorted(d.glob("*_hadrons_jet_frag.h5"))
        txt.append(f"\n--- {lab} ({d})")
        if bulk:
            pid, st, pp, nev = load(bulk[0])
            txt.append(describe(pid, pp, f"iSS primaries ({nev} samples)"))
        if jet:
            pid, st, pp, nev = load(jet[0])
            neg = st < 0
            txt.append(describe(pid[neg], pp[neg], f"negative hadrons, all ({nev} ev)"))
            for cls in (-811, -821, -822, -831, -832):
                m = st == cls
                if m.any():
                    txt.append(describe(pid[m], pp[m], f"  status {cls}"))
            pos = st > 0
            txt.append(describe(pid[pos], pp[pos], "positive hadrons, all"))
    (out / "benchmark_summary.txt").write_text("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
