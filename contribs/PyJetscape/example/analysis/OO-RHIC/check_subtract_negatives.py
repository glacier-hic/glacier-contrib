#!/usr/bin/env python3
"""
analysis/OO-RHIC/check_subtract_negatives.py -- regression check of oo_analysis_rhic.subtract_negatives (vectorised
over the (jet, negative) pairs of an event) against the loop it replaced (_subtract_negatives_loop).

    python check_subtract_negatives.py              # random events: jets and negatives, frac 1 and 2/3
    python check_subtract_negatives.py FILE.h5 ...  # also real files: charged jets R = 0.2, 0.4 with the
                                                    # files' negative hadrons (pstat < 0), as auau_raa.py

Exits non-zero on any difference above 1e-9 GeV.  Prints the time of both.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oo_analysis_rhic as A  # noqa: E402


def compare(args, frac=1.0, label=""):
    t = time.perf_counter(); a = A._subtract_negatives_loop(*args, frac=frac); t1 = time.perf_counter() - t
    t = time.perf_counter(); b = A.subtract_negatives(*args, frac=frac); t2 = time.perf_counter() - t
    d = float(np.abs(a - b).max()) if len(a) else 0.0
    print(f"{label:40s} {len(a):6d} jets  max |diff| {d:.2e} GeV  loop {t1:7.3f} s  vectorised {t2:7.3f} s")
    return d


def random_case(rng, n_ev=300):
    je = np.sort(rng.integers(0, n_ev, 4000)); nj = len(je)
    jeta, jphi = rng.uniform(-1, 1, nj), rng.uniform(-np.pi, np.pi, nj)
    jpt = rng.exponential(20, nj) + 5
    jx, jy = jpt * np.cos(jphi), jpt * np.sin(jphi)
    nn = 30000
    ev = rng.integers(0, n_ev + 20, nn)                  # some events without jets, some jets without negatives
    pt, eta, phi = rng.exponential(1, nn), rng.uniform(-1.5, 1.5, nn), rng.uniform(-np.pi, np.pi, nn)
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    neg = np.column_stack([ev, np.sqrt(px ** 2 + py ** 2 + pz ** 2), px, py, pz])
    rng.shuffle(neg)                                      # unsorted events, as built from samples
    return je, jeta, jphi, jx, jy, neg


def file_cases(path):
    import h5py
    import hdf5plugin  # noqa: F401
    import oo_bias as B
    with h5py.File(path) as h:
        n = int(h.attrs["nunits_written"]); r = B.read_hadrons(h, n)
    pa, pid, pst, so, uo = r["p"], r["pid"], r["pstat"], r["sample_offsets"], r["unit_offsets"]
    ns = int(uo[n]); ev = np.repeat(np.arange(ns), np.diff(so[: ns + 1]).astype(int))
    pt, eta, _ = A._kin(pa)
    ch = np.isin(np.abs(pid), B.charged_ids()) & (pt > A.CONST_PTMIN) & (np.abs(eta) < 1.0)
    neg = np.column_stack([ev[ch & (pst < 0)], pa[ch & (pst < 0)]])
    for R in (0.2, 0.4):
        je, _, jeta, jphi, jx, jy = A._jets(pa[ch & (pst >= 0)], ev[ch & (pst >= 0)], ns, R, None, ptmin=4.0, full=True)
        yield R, (je, jeta, jphi, jx, jy, neg, R)


def main(argv):
    worst = 0.0
    rng = np.random.default_rng(1)
    for R in (0.2, 0.4):
        case = random_case(rng)
        for frac in (1.0, 2.0 / 3.0):
            worst = max(worst, compare((*case, R), frac, f"random, R = {R}, frac = {frac:.3f}"))
    for p in argv:
        for R, args in file_cases(p):
            worst = max(worst, compare(args, 1.0, f"{Path(p).name[:30]}, R = {R}"))
    print("OK" if worst <= 1e-9 else f"FAIL: max |diff| {worst:.2e} GeV")
    return 0 if worst <= 1e-9 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
