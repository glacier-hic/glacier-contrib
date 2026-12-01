#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/failed_events.py

Events in which an iColored variant lost a fragmentation sample (Pythia could not hadronize, also with soft end
partons; the sample is written without hadrons): a sample of the variant is empty while the reference module (Hybrid)
has hadrons in that event, or the file's audit units/colour_failed_samples > 0 (js-contrib e21fe4d and later).
Per the analysis rule (2026-11-30) such events are left out whole (jet hadrons and medium part) of every module in a
comparison with iColored.

    python failed_events.py --ref 'T3F_hs_e2/OO_isr_seed{s}_hadrons_jet_frag.h5' \
        --variant IB='MOD_E2/IB_seed{s}_hadrons_jet_frag.h5' --variant HF=... --seeds seeds.txt --base DIR --out failed.txt
Writes 'SEED UNIT VARIANTS' lines (the union) and prints the counts per variant and pTHat window.
Model code, not vetted.
"""

from __future__ import annotations

import argparse
import os

import numpy as np


def sample_counts(f, n):
    uo, so = f["hadrons/unit_offsets"][: n + 1], f["hadrons/sample_offsets"][:]
    c = np.diff(so[: uo[-1] + 1])
    return [c[uo[u]:uo[u + 1]] for u in range(n)]


def main(argv=None):
    import h5py
    import hdf5plugin  # noqa: F401
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--variant", action="append", required=True, help="NAME=pattern with {s}")
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    seeds = [int(x) for x in open(a.seeds).read().split()]
    variants = dict(v.split("=", 1) for v in a.variant)
    rows = {}
    stat = {k: np.zeros(7, int) for k in variants}
    tot = np.zeros(7, int)
    missing = {k: 0 for k in variants}
    for s in seeds:
        with h5py.File(os.path.join(a.base, a.ref.format(s=s))) as R:
            n = int(R.attrs["nunits_written"])
            pb = R["units/pthat_bin"][:n].astype(int)
            ref_has = np.array([c.sum() > 0 for c in sample_counts(R, n)])
        tot += np.bincount(pb, minlength=7)
        for k, pat in variants.items():
            p = os.path.join(a.base, pat.format(s=s))
            if not os.path.exists(p):
                missing[k] += 1
                continue
            with h5py.File(p) as V:
                if int(V.attrs["nunits_written"]) != n:
                    raise SystemExit(f"{p}: {int(V.attrs['nunits_written'])} units, reference {n}")
                cv = sample_counts(V, n)
                aud = V["units/colour_failed_samples"][:n] if "colour_failed_samples" in V["units"] else np.zeros(n)
            bad = np.array([((c == 0).any() and ref_has[u]) or aud[u] > 0 for u, c in enumerate(cv)])
            for u in np.where(bad)[0]:
                rows.setdefault((s, int(u)), []).append(k)
            stat[k] += np.bincount(pb[bad], minlength=7)
    with open(a.out, "w") as f:
        f.write("# seed unit variants  (events with a failed fragmentation sample; failed_events.py)\n")
        for (s, u), ks in sorted(rows.items()):
            f.write(f"{s} {u} {','.join(ks)}\n")
    print(f"failed_events.py: {len(seeds)} seeds, events per window {tot.tolist()}")
    for k in variants:
        fr = stat[k] / np.maximum(tot, 1)
        print(f"  {k}: {stat[k].sum()} events ({stat[k].sum() / tot.sum():.4%}); per window {stat[k].tolist()} = "
              + " ".join(f"{x:.2%}" for x in fr) + (f"; files missing {missing[k]}" if missing[k] else ""))
    print(f"  union: {len(rows)} events ({len(rows) / tot.sum():.4%}) -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
