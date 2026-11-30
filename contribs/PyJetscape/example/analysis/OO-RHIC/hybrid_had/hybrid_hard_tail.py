#!/usr/bin/env python3
"""
analysis/OO-RHIC/hybrid_had/hybrid_hard_tail.py -- Hybrid's hard tail at mid-rapidity: charged hadrons (|eta| < 1)
with z = pT / pTHat above 0.8, 1 and 1.5, per pTHat window, sign (positive / negative pass) and HybridHadronization
class (811 reco sh-sh, 812 reco sh-th, 821 strings, 822 strings with a thermal parton; negative: the negative
pass), per 1000 fragmentation samples (unweighted, every sample of a window counts the same).

A hadron far above its event's pTHat has no parton to come from.  The original negative pass made such negative
hadrons (Pythia's ministring collapse, see README); with the thermal-parton sampler corrected (X-SCAPE
71575ff1) positive class-812 hadrons appear instead: decay products of baryons that Hybrid's stringprep() forms
from the three partons of a junction whose legs are shared with other junctions, without a kinematic check
(its mass: the three partons' invariant mass), once thermal partons on those legs move with their cells.

    python hybrid_hard_tail.py ~/prod/AuAu-RHIC_runs/hybrid/run1p_c_fix ~/prod/AuAu-RHIC_runs/hybrid/run1p_c_fix2

Model results, not vetted.
"""
from __future__ import annotations

import argparse
import collections
import glob
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import _paths  # noqa: E402,F401
import oo_bias as B  # noqa: E402

ZCUTS = (0.8, 1.0, 1.5)


def scan_file(path):
    """(counts {(window, zcut, class): n}, samples {window: n}, the hadrons above the last cut)."""
    import h5py
    import hdf5plugin  # noqa: F401
    counts, nsamp, hard = collections.Counter(), collections.Counter(), []
    with h5py.File(path) as h:
        n = int(h.attrs["nunits_written"])
        p = h["hadrons/p"][:].astype(float)
        pid, pst = h["hadrons/pid"][:], h["hadrons/pstat"][:]
        uo, so = h["hadrons/unit_offsets"][:n + 1], h["hadrons/sample_offsets"][:]
        pthat, win, bins = h["units/pthat"][:n], h["units/pthat_bin"][:n], h.attrs["pthat_bins"]
    pt = np.hypot(p[:, 1], p[:, 2])
    pa = np.sqrt(pt ** 2 + p[:, 3] ** 2)
    eta = 0.5 * np.log(np.clip(pa + p[:, 3], 1e-12, None) / np.clip(pa - p[:, 3], 1e-12, None))
    sel = np.isin(np.abs(pid), B.charged_ids()) & (np.abs(eta) < 1.0)
    for u in range(n):
        w = f"{bins[win[u]][0]:g}-{bins[win[u]][1]:g}"
        nsamp[w] += int(uo[u + 1] - uo[u])
        a, b = so[uo[u]], so[uo[u + 1]]
        m = sel[a:b]
        z = pt[a:b][m] / pthat[u]
        cls = pst[a:b][m]
        for zc in ZCUTS:
            for c, k in zip(*np.unique(cls[z > zc], return_counts=True)):
                counts[(w, zc, int(c))] += int(k)
        for i in np.nonzero(z > ZCUTS[-1])[0]:
            hard.append((w, float(pthat[u]), float(pt[a:b][m][i]), int(cls[i])))
    return counts, nsamp, hard


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+", help="directories with *_hadrons_jet_frag.h5 (Hybrid, in the job)")
    ap.add_argument("-j", type=int, default=12, help="processes")
    a = ap.parse_args(argv)
    for d in a.dirs:
        files = sorted(glob.glob(str(Path(d).expanduser() / "*_hadrons_jet_frag.h5")))
        tot, ns, hard = collections.Counter(), collections.Counter(), []
        with ProcessPoolExecutor(a.j) as ex:
            for c, n, h in ex.map(scan_file, files):
                tot.update(c)
                ns.update(n)
                hard += h
        print(f"== {d}: {len(files)} files, samples per window {dict(ns)}")
        print("   charged hadrons |eta| < 1 above z = pT/pTHat, per 1000 samples: positive, negative | by class")
        for w in sorted(ns, key=lambda s: float(s.split("-")[0])):
            for zc in ZCUTS:
                row = {c: v / ns[w] * 1e3 for (ww, z, c), v in tot.items() if ww == w and z == zc}
                pos = sum(v for c, v in row.items() if c > 0)
                neg = sum(v for c, v in row.items() if c < 0)
                print(f"   {w:6s} z > {zc:<3g}: {pos:6.2f} {neg:6.2f} | "
                      + " ".join(f"{c}:{v:.2f}" for c, v in sorted(row.items())))
        hard.sort(key=lambda t: -t[2] / t[1])
        print(f"   z > {ZCUTS[-1]:g}: {len(hard)} hadrons; largest (window, pTHat, pT, class):",
              [(w, round(ph, 1), round(pt, 1), c) for w, ph, pt, c in hard[:8]])
    return 0


if __name__ == "__main__":
    sys.exit(main())
