"""
hybrid_cluster_had/cluster_checks.py -- the identity and conservation checks of Hybrid + cluster
(X-SCAPE branch ``hybrid_cluster_hadro``) on hadron output files.

    # 1. identity: the same hadrons, bit for bit (ASCII final-state hadrons or the drivers' HDF5)
    python cluster_checks.py identity REF.dat NEW.dat
    python cluster_checks.py identity REF_hadrons_jet_frag.h5 NEW_hadrons_jet_frag.h5

    # 2. the cluster pairs in an ASCII file of a run with <cluster_step>1, <pythia_decays>off and
    #    <reco_hadrons_in_pythia>0 (then the two hadrons of a cluster are consecutive lines):
    #    pair mass below cluster_mmax, net charge and strangeness of a light q-qbar pair
    python cluster_checks.py pairs RUN_final_state_hadrons.dat --mmax 3.8

The per-cluster check against the two partons themselves (four-momentum, charge, strangeness) is done
inside HybridHadronization and printed in its run summary ("checks per cluster").
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys

import numpy as np

CLUSTER_STATUS = 832
QCHARGE3 = {1: -1, 2: 2, 3: -1, 4: 2, 5: -1}


def _ascii_hadrons(path):
    """per event: list of (pid, status, E, px, py, pz)"""
    events, cur = [], None
    with open(path) as f:
        for line in f:
            if line.startswith("#"):
                if "Event" in line:
                    cur = []
                    events.append(cur)
                continue
            x = line.split()
            cur.append((int(x[1]), int(x[2]), *map(float, x[3:7])))
    return events


def identity(ref, new):
    if ref.endswith(".h5"):
        import h5py
        try:
            import hdf5plugin  # noqa: F401  (the drivers' compression filters)
        except ImportError:
            pass
        with h5py.File(ref) as fr, h5py.File(new) as fn:
            keys = sorted(k for k in fr["hadrons"])
            same = True
            for k in keys:
                a, b = fr["hadrons"][k][:], fn["hadrons"][k][:]
                eq = a.shape == b.shape and np.array_equal(a, b)
                same &= eq
                print(f"  hadrons/{k:15s} {a.shape} {'same' if eq else 'DIFFERENT'}")
    else:
        h = [hashlib.sha256(open(p, "rb").read()).hexdigest() for p in (ref, new)]
        same = h[0] == h[1]
        print(f"  sha256 {h[0][:16]}  {ref}\n  sha256 {h[1][:16]}  {new}")
    print("IDENTICAL" if same else "DIFFERENT")
    return 0 if same else 1


def _content(pid):
    a = abs(pid)
    n2, n3 = (a // 100) % 10, (a // 10) % 10
    if n2 == n3:
        return n2, n2
    q, qb = (n2, n3) if n2 % 2 == 0 else (n3, n2)
    return (qb, q) if pid < 0 else (q, qb)


def pairs(path, mmax):
    events = _ascii_hadrons(path)
    npair, odd, bad_m, bad_q = 0, 0, 0, 0
    masses, charges, strange = [], {}, {}
    for ev in events:
        cl = [h for h in ev if h[1] == CLUSTER_STATUS]
        if len(cl) % 2:
            odd += 1
            continue
        for a, b in zip(cl[0::2], cl[1::2]):
            e = a[2] + b[2]
            p = [a[i] + b[i] for i in (3, 4, 5)]
            m = math.sqrt(max(0., e * e - sum(x * x for x in p)))
            q = 0
            s = 0
            for h in (a, b):
                qq, qb = _content(h[0])
                q += QCHARGE3[qq] - QCHARGE3[qb]
                s += -((qq == 3) - (qb == 3))
            masses.append(m)
            charges[q // 3] = charges.get(q // 3, 0) + 1
            strange[s] = strange.get(s, 0) + 1
            bad_m += m >= mmax
            bad_q += abs(q) > 3 or abs(s) > 1
            npair += 1
    print(f"{len(events)} events, {npair} cluster pairs, events with an odd number of +{CLUSTER_STATUS} "
          f"hadrons {odd}")
    if masses:
        print(f"pair mass {min(masses):.3f} .. {max(masses):.3f} GeV (>= mmax {mmax}: {bad_m})")
    print(f"pair charge {dict(sorted(charges.items()))}, strangeness {dict(sorted(strange.items()))}, "
          f"not a light q-qbar pair: {bad_q}")
    return 0 if (odd == 0 and bad_m == 0 and bad_q == 0) else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("identity")
    i.add_argument("ref")
    i.add_argument("new")
    q = sub.add_parser("pairs")
    q.add_argument("file")
    q.add_argument("--mmax", type=float, default=3.8)
    a = p.parse_args()
    sys.exit(identity(a.ref, a.new) if a.cmd == "identity" else pairs(a.file, a.mmax))


if __name__ == "__main__":
    main()
