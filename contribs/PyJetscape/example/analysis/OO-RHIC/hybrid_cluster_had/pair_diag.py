"""
hybrid_cluster_had/pair_diag.py -- round 3: the same shower-thermal pairs as a cluster and as a Pythia
string, from the ``HybridPairDiag`` lines of runs with ``<debug_cluster_pairs> N`` (X-SCAPE
hybrid_cluster_hadro): per bin of pair mass and shower-parton energy, for the isotropic cluster, the
cluster with direction memory (smear 0.78) and the string, decays off and on: the leading hadron's
z = E / E_pair (mean, share above 0.5 and 0.7), hadrons per pair (photons and leptons not counted; pi0
kept stable), primary species (decays off), the cluster channel's (m1 + m2) / M, failures.

    python pair_diag.py LOG [LOG ...] [--out ../results/hybrid_cluster_had/pairdiag/pair_diag.txt]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

NUM = r"(-?[0-9.]+(?:e[+-]?[0-9]+)?)"
LINE = re.compile(r"HybridPairDiag (\S+) decays (\S+) M (\S+) Esh (\S+) n (\d+) fail (\d+) z " + NUM +
                  r" z>0.5 " + NUM + r" z>0.7 " + NUM + r" nhad " + NUM + r" pi " + NUM + r" K " + NUM +
                  r" vec " + NUM + r" other " + NUM + r" bar " + NUM + r" mratio " + NUM)
ANSI = re.compile(r"\x1b\[[0-9;]*m")
MB = ("[0,1)", "[1,2)", "[2,3)", "[3,3.8)")
EB = ("<5", "5-10", "10-20", ">20")
METH = ("cluster_iso", "cluster_dir", "string")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs", nargs="+")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results" / "hybrid_cluster_had" /
                                        "pairdiag" / "pair_diag.txt"))
    a = p.parse_args()
    acc = {}
    for log in a.logs:
        for l in open(log, errors="replace"):
            m = LINE.search(ANSI.sub("", l))
            if not m:
                continue
            meth, dec, mb, eb = m.group(1), m.group(2), m.group(3), m.group(4)
            n, fail = int(m.group(5)), int(m.group(6))
            v = [float(x) for x in m.groups()[6:]]  # z z5 z7 nhad pi K vec other bar mratio
            t = acc.setdefault((meth, dec, mb, eb), [0, 0] + [0.] * 10)
            t[0] += n
            t[1] += fail
            for i in range(10):
                w = n * (v[3] if 4 <= i <= 8 else 1.)  # species shares weighted by hadron count
                t[2 + i] += w * v[i]
    out = ["round 3 pair diagnostic: the same pairs as cluster (iso / dir 0.78) and as a Pythia string",
           "columns: n pairs x repetitions, failures, <z_lead>, z>0.5, z>0.7, hadrons per pair, "
           "species pi/K/vec/other/baryon (shares of hadrons), (m1+m2)/M"]
    for dec in ("off", "on"):
        out.append(f"\n=== decays {dec}")
        for mb in MB:
            for eb in EB:
                rows = [(meth, acc.get((meth, dec, mb, eb))) for meth in METH]
                if not any(r for _, r in rows):
                    continue
                out.append(f"  M {mb:8s} Esh {eb:6s}")
                for meth, t in rows:
                    if not t or t[0] == 0:
                        out.append(f"    {meth:12s} n 0 fail {t[1] if t else 0}")
                        continue
                    n = t[0]
                    nh = t[2 + 3]
                    sp = [t[2 + i] / max(nh, 1e-12) for i in range(4, 9)]
                    out.append(f"    {meth:12s} n {n:7d} fail {t[1]:5d}  z {t[2] / n:.3f}  z>0.5 {t[3] / n:.3f}  "
                               f"z>0.7 {t[4] / n:.3f}  nhad {nh / n:.2f}  pi/K/vec/oth/bar "
                               + "/".join(f"{x:.2f}" for x in sp)
                               + (f"  (m1+m2)/M {t[11] / n:.3f}" if meth != "string" else ""))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
