#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/combine_returns.py

One return file for a model that shares its holes and soft (deposited) partons with a file already returned: the
partners (-841) from PARTNER.npz (return_job.py --sources partner), the holes (-842) and the soft partons (+843) with
their stats from BASE.npz (the Hybrid file of the same events), copied unchanged. The medium part of the two models
then shares its sampling noise hadron for hadron.

    python combine_returns.py PARTNER.npz BASE.npz --out OUT.npz

Stats per (unit, sample): req/plan/removed partner, clipped and widened from PARTNER; req/plan/removed hole from BASE;
the leftover columns (left_*) are NaN (no single return saw both).  The per-cell cap acted on the partners alone in
PARTNER (as with --share-event-sources), not on partners + holes + soft together.
Model code, not vetted.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("partner")
    ap.add_argument("base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--own", default="partner", help="sources taken from the first file (partner or partner,soft); the "
                                                       "rest from BASE")
    a = ap.parse_args(argv)
    P, B = np.load(a.partner), np.load(a.base)
    src = sorted(P["sources"].tolist()) if "sources" in P.files else None
    own = sorted(a.own.split(","))
    if src != own:
        sys.exit(f"combine_returns.py: {a.partner} was returned with sources {src}, not {own}")
    if int(P["n_return"]) != int(B["n_return"]):
        sys.exit(f"combine_returns.py: n_return {int(P['n_return'])} vs {int(B['n_return'])}")
    for k in ("cs2", "cap", "width", "calibrate", "rest_frame_norm"):
        if k in P.files and k in B.files and not np.array_equal(P[k], B[k]):
            sys.exit(f"combine_returns.py: kernel setting {k} differs ({P[k]} vs {B[k]})")
    sp, sb = P["stats"], B["stats"]
    keys = sorted({(int(r[0]), int(r[1])) for r in sp} | {(int(r[0]), int(r[1])) for r in sb})
    ip = {(int(r[0]), int(r[1])): r for r in sp}
    ib = {(int(r[0]), int(r[1])): r for r in sb}
    st = np.full((len(keys), 15), np.nan)
    for i, k in enumerate(keys):
        st[i, :2] = k
        st[i, [2, 3, 6, 7, 8]] = ip[k][[2, 3, 6, 7, 8]] if k in ip else 0.0
        st[i, [4, 5, 9]] = ib[k][[4, 5, 9]] if k in ib else 0.0
    pu = np.unique(P["partner"][:, 0]) if len(P["partner"]) else np.zeros(0)
    bu = np.unique(sb[:, 0]) if len(sb) else np.zeros(0)
    if len(pu) and pu.max() > bu.max():
        sys.exit("combine_returns.py: the partner file has units beyond the base file's")
    np.savez_compressed(
        a.out, partner=P["partner"], hole=B["hole"], soft=(P if "soft" in own else B)["soft"],
        dipole_pos=np.zeros((0, 8)), dipole_neg=np.zeros((0, 8)), dipole=False,
        soft_stats=(P if "soft" in own else B)["soft_stats"], soft_stats_cols=B["soft_stats_cols"],
        stats=st, stats_cols=B["stats_cols"], bias=P["bias"], calib=P["calib"],
        n_return=P["n_return"], cs2=P["cs2"], cap=P["cap"], width=P["width"], calibrate=P["calibrate"],
        rest_frame_norm=P["rest_frame_norm"], eta_s_max=P["eta_s_max"],
        cell_thin_eref=P["cell_thin_eref"] if "cell_thin_eref" in P.files else -1.0,   # -1: return_job --fast (E_REF 0.02 inside)
        hole_soft_cell_thin_eref=B["cell_thin_eref"] if "cell_thin_eref" in B.files else -1.0,
        share_event_sources=False, sources=np.array(["partner", "hole", "soft"]),
        combined_from=np.array([a.partner, a.base]), hadron_cols=B["hadron_cols"])
    print(f"combine_returns.py: {a.out}: partners {len(P['partner'])} rows, holes {len(B['hole'])}, soft "
          f"{len((P if 'soft' in own else B)['soft'])} (own {','.join(own)}); "
          f"{len(keys)} (unit, sample) rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
