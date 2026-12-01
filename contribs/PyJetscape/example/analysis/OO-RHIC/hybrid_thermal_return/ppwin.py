"""
example/analysis/OO-RHIC/hybrid_thermal_return/ppwin.py

pTHat windows across files generated with different window lists (the 7-40 GeV p+p sets and their 5-7 / 40-55 / 55-80
extension): every window is identified by its edges (the file attribute pthat_bins), not by its index in the file.
Weight per window sigma_w / N_w as star_ppi.window_weights: sigma_w the mean over the files that generated window w of
each file's final sigma_gen in it (the last event's units/sigma_gen of that window), N_w all events of window w.
Model code, not vetted.
"""

from __future__ import annotations

import glob

import numpy as np


def expand(patterns):
    """file list from one or more globs (a list, or one string with several globs separated by commas)."""
    if isinstance(patterns, str):
        patterns = patterns.split(",")
    out = []
    for p in patterns:
        out += sorted(glob.glob(p.strip()))
    return out


def table(files):
    """-> (windows: sorted list of (lo, hi), weight per global window (array), {file: local bin -> global index array})"""
    import h5py
    import hdf5plugin  # noqa: F401
    sig, cnt, local = {}, {}, {}
    for f in files:
        with h5py.File(f) as h:
            edges = [tuple(map(float, e)) for e in np.asarray(h.attrs["pthat_bins"])]
            n = int(h.attrs["nunits_written"])
            pb = h["units/pthat_bin"][:n].astype(int)
            sg = h["units/sigma_gen"][:n]
        local[f] = edges
        for b in np.unique(pb):
            sig.setdefault(edges[b], []).append(float(sg[pb == b][-1]))
            cnt[edges[b]] = cnt.get(edges[b], 0) + int((pb == b).sum())
    windows = sorted(cnt)
    gi = {w: i for i, w in enumerate(windows)}
    weight = np.array([np.mean(sig[w]) / cnt[w] for w in windows])
    lmap = {f: np.array([gi.get(e, -1) for e in local[f]]) for f in files}
    return windows, weight, lmap
