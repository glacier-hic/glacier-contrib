"""pT-hat windows for the analyses: the windows' cross sections pooled over production files,
event weights for windows that may overlap, and weighted sums with their errors per error group
(the events sharing a reused hydro event) and per event."""

from __future__ import annotations

import numpy as np


def pooled_window_sigma(files):
    """The pT-hat windows of a set of production files -> (windows, sigma, index).
    ``files``: per file (its windows as (lo, hi) pairs, Pythia's cross section per window, its
    accepted events per window), in file order.  ``windows``: the union, sorted; ``sigma``:
    per window sum_f sigma_f N_f / sum_f N_f (N_f the file's accepted events); ``index``: per
    file the position of each of its windows in ``windows``."""
    wl = sorted({w for bins, _, _ in files for w in bins})
    sig_n, nacc = np.zeros(len(wl)), np.zeros(len(wl))
    index = []
    for bins, sig, na in files:
        g = np.array([wl.index(w) for w in bins])
        sig_n[g] += sig * na
        nacc[g] += na
        index.append(g)
    return wl, sig_n / np.maximum(nacc, 1), index


def stitch_pieces(wins, win, pthat, sigma, extra=()):
    """Weights for samples whose pTHat windows may overlap (narrow windows inside wide ones).
    Every window is cut at all window edges (and at ``extra``), into pieces j.  A window k with
    N_k events estimates the piece's cross section as sigma_k n_kj / N_k (n_kj of its events
    fall in j); the windows covering j are combined weighted by n_kj, and each event in j gets
    sigma_j / n_j (n_j = all events in j).  Without overlaps every event keeps sigma_k / N_k
    exactly.  ``wins``: the windows; ``win``, ``pthat``: per event its window index and pTHat;
    ``sigma``: per window.  Returns the weights, the piece index per event, the pieces, per
    event the rule group (the widest window containing its piece), the rule groups' windows and
    their indices in ``wins``."""
    wins = [tuple(map(float, w)) for w in wins]
    cuts = sorted({x for w in wins for x in w} | {float(x) for x in extra
                                                    if any(lo < x < hi for lo, hi in wins)})
    pieces = [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if any(lo <= a and b <= hi for lo, hi in wins)]
    pl = np.array([a for a, _ in pieces])
    j = np.clip(np.searchsorted(pl, pthat, side="right") - 1, 0, len(pieces) - 1)
    # an event's piece must lie inside its own window (pTHat exactly on an edge)
    lo_w = np.array([wins[k][0] for k in win]); hi_w = np.array([wins[k][1] for k in win])
    j = np.where(np.array([pieces[x][0] for x in j]) < lo_w, j + 1, j)
    j = np.where(np.array([pieces[x][1] for x in j]) > hi_w, j - 1, j)
    nk = np.bincount(win, minlength=len(wins)).astype(float)
    nkj = np.zeros((len(wins), len(pieces)))
    np.add.at(nkj, (win, j), 1.0)
    est = sigma[:, None] * nkj / np.maximum(nk, 1)[:, None]          # window k's estimate of sigma_j
    nj = nkj.sum(0)
    sig_j = np.where(nj > 0, (nkj * est).sum(0) / np.maximum(nj, 1), 0.0)
    w = (sig_j / np.maximum(nj, 1))[j]
    wide = [k for k, (lo, hi) in enumerate(wins)
            if not any((l2 <= lo and hi <= h2) and (l2, h2) != (lo, hi) for l2, h2 in wins)]
    group_of_piece = np.array([next(g for g in wide if wins[g][0] <= a and b <= wins[g][1]) for a, b in pieces])
    return w, j, pieces, group_of_piece[j], [wins[g] for g in wide], wide


def error_groups(keys):
    """Dense error-group ids of per-event keys (rows, e.g. (file, medium)) -> (ids, number of
    groups): events with equal keys form one group."""
    _, gidx = np.unique(keys, axis=0, return_inverse=True)
    gidx = gidx.ravel()
    return gidx, int(gidx.max()) + 1 if len(gidx) else 0


def grouped_sum(x, gidx, ng):
    """Column sums of weighted per-event rows ``x`` (events x bins) -> (sum, error per error
    group, error per event): the contributions summed per group (``gidx``, ``ng`` groups: the
    events sharing one reused medium), then added in quadrature over the groups; with one event
    per group both errors are the per-event one."""
    ev = np.sqrt((x ** 2).sum(0))
    if ng == len(x):
        return x.sum(0), ev, ev
    g = np.zeros((ng, x.shape[1])); np.add.at(g, gidx, x)
    return x.sum(0), np.sqrt((g ** 2).sum(0)), ev
