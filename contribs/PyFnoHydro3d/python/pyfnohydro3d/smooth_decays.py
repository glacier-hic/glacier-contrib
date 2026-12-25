"""
pyfnohydro3d.smooth_decays -- the resonance decays of iSS's SMASH hadron list as one linear
response: the mean hadrons in (group, pT, y, phi) bins per primary, tabulated for primaries of a
few masses, so that :mod:`pyfnohydro3d.smooth_iss` can decay a smooth spectrum.

    table = load_table(iss_tables, cache)      # made once (seconds), then read
    table["response"][node, j, k, group, ipt, dy + reach, dphi]   # j, k: the primary's pT, y

The decays are iSS's (particle_decay.cpp with ``decay_smash_list`` 1): two-body isotropic,
three-body flat in phase space, Breit-Wigner masses for the unstable daughters of channels closed
at the pole masses; what iSS keeps stable stays (eta, Sigma0).  Every species of the list is
decayed by Monte Carlo from fixed primary pT and fixed rapidities within a bin.  At one velocity
field the primary spectrum of a species depends on its mass only, so the 400 species reduce to
``MASS_NODES``: pi, K and N have their own node; the others are interpolated in the mass
(four-point, of spectrum x exp(mT / T0)) and added up with their spin degeneracies.
"""

from __future__ import annotations

import hashlib
import os
from multiprocessing import get_context
from pathlib import Path

import numpy as np

__all__ = ["load_table", "make_table", "HadronList", "PT_EDGES", "MASS_NODES", "GROUPS"]

PT_EDGES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0)
#: the first three are pi, K, N themselves; the others interpolate the rest of the list
MASS_NODES = np.array([0.138, 0.494, 0.938, 0.548, 0.7, 0.85, 1.0, 1.2, 1.5, 1.85, 2.3])
_INTERPOLATED = np.arange(3, len(MASS_NODES))
_OWN_NODE = {211: 0, 111: 0, 321: 1, 311: 1, 2212: 2, 2112: 2}
GROUPS = ("pi+-", "pi0", "K+-", "K0", "p", "n", "other")
_GROUP = {211: 0, 111: 1, 321: 2, 311: 3, 2212: 4, 2112: 5}
_OTHER = 6
#: how far in rapidity a daughter can be from its primary
REACH = 4.5
#: primaries above the last pT edge still feed the bins: two more bins, up to these multiples of it
_FEED_ABOVE = (1.25, 1.625)  # 5 and 6.5 GeV for 4
_T0 = 0.2
#: independent pieces of the Monte Carlo, each with its own seed (the table does not depend on
#: the number of processes)
_CHUNKS = 48
#: raise when the table's contents change
_VERSION = 2

LIST_FILE, CHOSEN_FILE = "pdg-SMASH.dat", "chosen_particles_SMASH.dat"


class HadronList:
    """iSS's hadron table with the decay channels; antibaryons added with conjugated channels."""

    def __init__(self, tables):
        tables = Path(tables)
        self.data = {}
        lines = (tables / LIST_FILE).read_text(encoding="utf8").split("\n")
        i = 0
        while i < len(lines):
            a = lines[i].split()
            if len(a) < 12:
                i += 1
                continue
            channels = []
            for j in range(int(a[-1])):
                b = lines[i + 1 + j].split()
                n = int(b[1])
                channels.append((n, float(b[2]), [int(x) for x in b[3:3 + max(n, 1)]]))
            baryon = int(a[-7])
            self.data[int(a[0])] = {
                "m": float(a[-10]), "w": float(a[-9]), "g": int(a[-8]), "B": baryon,
                "neutral": baryon == 0 and int(a[-6]) == 0 and int(a[-2]) == 0,
                "channels": channels, "stable": channels[0][0] == 1}
            i += 1 + len(channels)
        for pid, r in list(self.data.items()):
            if r["B"] == 1:
                conj = [(n, br, [d if self.data[d]["neutral"] else -d for d in ds])
                        for n, br, ds in r["channels"]]
                self.data[-pid] = dict(r, B=-1, channels=conj)
        chosen = [int(x) for x in (tables / CHOSEN_FILE).read_text().split()]
        #: the species iSS samples (no photon)
        self.chosen = [c for c in chosen if c in self.data and c != 22]
        many = [c for c in self.chosen
                for n, br, _ in self.data[c]["channels"] if br > 0 and n > 3]
        if many:
            raise ValueError(f"decays to more than three particles are not covered: {many}")
        self._lightest = {}

    def __getitem__(self, pid):
        return self.data[pid]

    def broad(self, pid):
        """Whether its mass may move off the pole: unstable, with a width."""
        return not self.data[pid]["stable"] and self.data[pid]["w"] > 1e-10

    def lowest(self, pid):
        """The lowest mass it can have as a daughter: the pole, or its lightest channel."""
        return self.lightest(pid) if self.broad(pid) else self.data[pid]["m"]

    def lightest(self, pid):
        if pid not in self._lightest:
            r = self.data[pid]
            self._lightest[pid] = r["m"]
            if not r["stable"]:
                sums = [sum(self.lowest(d) for d in ds)
                        for n, br, ds in r["channels"] if br > 0 and n > 1]
                if sums:
                    self._lightest[pid] = min(sums)
        return self._lightest[pid]


def _breit_wigner(rng, m, w, lo, hi):
    a, b = (np.arctan2(x - m, w / 2) for x in (lo, hi))
    return m + w / 2 * np.tan(a + np.maximum(b - a, 0) * rng.random(len(lo)))


def _boost(p, M, mother):
    """p (E, x, y, z) from the rest frame of the mothers (mass M, momenta ``mother``)."""
    E = mother[0]
    pv = (p[1:] * mother[1:]).sum(0)
    f = pv / (M * (E + M)) + p[0] / M
    return np.vstack([E / M * p[0] + pv / M, p[1:] + f * mother[1:]])


def _directions(rng, n):
    c = 2 * rng.random(n) - 1
    f = 2 * np.pi * rng.random(n)
    s = np.sqrt(1 - c * c)
    return np.array([s * np.cos(f), s * np.sin(f), c])


def _two_body(rng, M, ms):
    q2 = (M ** 2 - (ms[0] + ms[1]) ** 2) * (M ** 2 - (ms[0] - ms[1]) ** 2)
    q = np.sqrt(np.maximum(q2, 0)) / 2 / M
    u = _directions(rng, len(M)) * q
    return [np.vstack([np.sqrt(q * q + ms[0] ** 2), u]),
            np.vstack([np.sqrt(q * q + ms[1] ** 2), -u])]


def _three_body(rng, M, ms):
    """Flat in the Dalitz plane, by rejection."""
    free = M - ms.sum(0)
    e1, e2, c12 = (np.zeros(len(M)) for _ in range(3))
    J = np.arange(len(M))
    for _ in range(500):
        a = free[J] * rng.random(len(J)) + ms[0, J]
        b = free[J] * rng.random(len(J)) + ms[1, J]
        e3 = M[J] - a - b
        p1, p2 = np.sqrt(a * a - ms[0, J] ** 2), np.sqrt(b * b - ms[1, J] ** 2)
        c = (e3 ** 2 - p1 ** 2 - p2 ** 2 - ms[2, J] ** 2) / np.maximum(2 * p1 * p2, 1e-30)
        good = (e3 > 0) & (np.abs(c) <= 1)
        e1[J[good]], e2[J[good]], c12[J[good]] = a[good], b[good], c[good]
        J = J[~good]
        if not len(J):
            break
    e1[J], e2[J] = ms[0, J], ms[1, J]                       # at threshold: all at rest
    p1 = np.sqrt(np.maximum(e1 ** 2 - ms[0] ** 2, 0))
    p2 = np.sqrt(np.maximum(e2 ** 2 - ms[1] ** 2, 0))
    u = _directions(rng, len(M))
    v = np.cross(u.T, _directions(rng, len(M)).T).T
    v /= np.linalg.norm(v, axis=0)
    a = u * p1
    b = p2 * (c12 * u + np.sqrt(1 - c12 ** 2) * v)
    return [np.vstack([np.sqrt((x * x).sum(0) + mm ** 2), x]) for x, mm in zip((a, b, -a - b), ms)]


def _decay(rng, hadrons, pid, M, P):
    """One decay of every particle of species ``pid`` (masses M, momenta P (4, n)) -> a list of
    (daughter pid, masses, momenta, index of the mother)."""
    channels = [c for c in hadrons[pid]["channels"] if c[1] > 0 and c[0] in (2, 3)]
    br = np.array([c[1] for c in channels])
    lows = np.array([sum(hadrons.lowest(d) for d in c[2]) for c in channels])
    # the channel by its branching ratio; one closed at this mass is drawn again from the open ones
    W = br * (lows[None] < M[:, None] - 1e-9)
    total = W.sum(1)
    first = rng.choice(len(channels), len(M), p=br / br.sum())
    cum = np.cumsum(W, 1) / np.maximum(total, 1e-99)[:, None]
    again = (cum < rng.random(len(M))[:, None]).sum(1).clip(0, len(channels) - 1)
    pick = np.where(W[np.arange(len(M)), first] > 0, first, again)
    out = []
    for k, (n, _, daughters) in enumerate(channels):
        I = np.nonzero((total > 0) & (pick == k))[0]
        if not len(I):
            continue
        Mi, Pi = M[I], P[:, I]
        pole = np.array([hadrons[d]["m"] for d in daughters])
        low = np.array([hadrons.lowest(d) for d in daughters])
        broad = np.array([hadrons.broad(d) for d in daughters])
        ms = np.repeat(pole[:, None], len(I), 1)
        closed = pole.sum() >= Mi                           # at the pole masses
        for _ in range(200):
            J = np.nonzero(closed)[0]
            if not len(J):
                break
            for a, d in enumerate(daughters):
                if broad[a]:
                    ms[a, J] = _breit_wigner(rng, pole[a], hadrons[d]["w"],
                                             np.full(len(J), low[a]),
                                             Mi[J] - (low.sum() - low[a]))
            closed[J] = ms[:, J].sum(0) >= Mi[J]
        J = np.nonzero(closed)[0]
        if len(J):
            room = (Mi[J] - low.sum()) / 2 / max(1, broad.sum())
            ms[:, J] = low[:, None] + room * broad[:, None]
        for a, p in enumerate((_two_body if n == 2 else _three_body)(rng, Mi, ms)):
            out.append((daughters[a], ms[a], _boost(p, Mi, Pi), I))
    return out


def _mass_weights(m, q):
    """How much a species of mass m and pT q takes from each node's spectrum, (node, pT)."""
    x = MASS_NODES[_INTERPOLATED]
    k = np.clip(np.searchsorted(x, m) - 2, 0, len(x) - 4)
    w = np.zeros(len(MASS_NODES))
    for a in range(k, k + 4):
        w[_INTERPOLATED[a]] = np.prod([(m - x[b]) / (x[a] - x[b])
                                       for b in range(k, k + 4) if b != a])
    mT = np.sqrt(MASS_NODES[:, None] ** 2 + q ** 2)
    return w[:, None] * np.exp((mT - np.sqrt(m * m + q * q)) / _T0)


def _pt_nodes(pt_edges):
    """Two Gauss points per primary pT bin, and their weights for int pT dpT."""
    edges = np.r_[pt_edges, np.asarray(_FEED_ABOVE) * pt_edges[-1]]
    g, w = np.polynomial.legendre.leggauss(2)
    half = np.diff(edges)[:, None] / 2
    q = ((edges[:-1] + edges[1:])[:, None] / 2 + half * g).ravel()
    return q, q * (half * w).ravel()


def _y_nodes(dy, y_points):
    """Gauss points of a primary rapidity bin (from its centre) and their weights for int dy."""
    g, w = np.polynomial.legendre.leggauss(int(y_points))
    return g * dy / 2, w * dy / 2


def _reach(dy):
    """The table's rapidity shifts to either side, in bins."""
    return int(np.ceil(REACH / dy - 1e-9))


def _response(args):
    """The table's part from some of the species."""
    tables, pids, seed, samples, pt_edges, dy, nphi, y_points = args
    hadrons, rng = HadronList(tables), np.random.default_rng(seed)
    pt_edges = np.asarray(pt_edges)
    npt, (Q, WQ), (Y, WY) = len(pt_edges) - 1, _pt_nodes(pt_edges), _y_nodes(dy, y_points)
    reach = _reach(dy)
    shape = (len(Q), len(Y), len(GROUPS), npt, 2 * reach + 1, nphi)
    dphi = 2 * np.pi / nphi
    K = np.zeros((len(MASS_NODES),) + shape, dtype=np.float32)
    for pid in pids:
        r = hadrons[pid]
        j = np.repeat(np.arange(len(Q) * len(Y)), samples)   # the primaries, by pT and y node
        n, q, y = len(j), Q[j // len(Y)], Y[j % len(Y)]
        f = dphi * (rng.random(n) - 0.5)
        mT = np.sqrt(q * q + r["m"] ** 2)
        P = np.vstack([mT * np.cosh(y), q * np.cos(f), q * np.sin(f), mT * np.sinh(y)])
        pool = [(pid, np.full(n, r["m"]), P, j)]
        H = np.zeros(shape)
        while pool:                                          # the heaviest species first
            pool.sort(key=lambda t: hadrons[t[0]]["m"])
            d = pool[-1][0]
            same = [t for t in pool if t[0] == d]
            pool = [t for t in pool if t[0] != d]
            M = np.concatenate([t[1] for t in same])
            P = np.concatenate([t[2] for t in same], 1)
            J = np.concatenate([t[3] for t in same])
            if not (hadrons[d]["stable"] or r["stable"]):
                pool += [(a, b, c, J[I]) for a, b, c, I in _decay(rng, hadrons, d, M, P)]
                continue
            if d == pid:                                     # not decayed: its own pT bin
                ip = np.minimum(J // len(Y) // 2, npt)
            else:
                ip = np.searchsorted(pt_edges, np.hypot(P[1], P[2]), "right") - 1
            yy = np.arctanh(np.clip(P[3] / P[0], -1 + 1e-12, 1 - 1e-12))
            iy = np.floor(yy / dy + 0.5).astype(int) + reach
            jf = np.floor(np.arctan2(P[2], P[1]) / dphi + 0.5).astype(int) % nphi
            ok = (ip < npt) & (iy >= 0) & (iy <= 2 * reach)
            np.add.at(H, (J[ok] // len(Y), J[ok] % len(Y), _GROUP.get(abs(d), _OTHER), ip[ok],
                          iy[ok], jf[ok]), 1.0 / samples)
        if abs(pid) in _OWN_NODE:
            w = np.zeros((len(MASS_NODES), len(Q)))
            w[_OWN_NODE[abs(pid)]] = 1
        else:
            w = _mass_weights(r["m"], Q)
        c = r["g"] * (WQ * w)[:, :, None] * WY
        K += c[..., None, None, None, None].astype(np.float32) * H[None].astype(np.float32)
    return K


def make_table(tables, *, pt_edges=PT_EDGES, dy=0.5, nphi=32, y_points=3, samples=4000,
               workers=None):
    """The response (mass node, primary pT node, primary y node, group, pT bin, rapidity
    shift, phi shift).
    ``samples`` decays per species and node; the same result for any number of ``workers``
    (default: the CPUs, at most 12)."""
    chosen = HadronList(tables).chosen
    jobs = [(str(tables), chosen[a::_CHUNKS], a, int(samples), tuple(pt_edges), dy, nphi, y_points)
            for a in range(_CHUNKS)]
    workers = workers or min(12, os.cpu_count() or 1)
    if workers == 1:
        return sum(map(_response, jobs))
    # spawn: the caller may hold CUDA or OpenMP threads, which do not survive a fork.  imap, not
    # imap_unordered: float32 sums in a fixed order
    with get_context("spawn").Pool(workers) as pool:
        return sum(pool.imap(_response, jobs))


def load_table(tables, cache, *, pt_edges=PT_EDGES, dy=0.5, nphi=32, y_points=3, samples=4000,
               workers=None):
    """:func:`make_table`'s response, kept in the directory ``cache`` under a hash of the hadron
    list and the settings -> {"response", "pt_nodes", "y_nodes"}."""
    h = hashlib.sha256(repr((_VERSION, tuple(float(p) for p in pt_edges), float(dy), int(nphi),
                             int(y_points), int(samples), MASS_NODES.tolist(), _reach(dy))).encode())
    for f in (LIST_FILE, CHOSEN_FILE):
        h.update((Path(tables) / f).read_bytes())
    path = Path(cache) / f"smooth_decays_{h.hexdigest()[:16]}.npy"
    if not path.exists():
        K = make_table(tables, pt_edges=pt_edges, dy=dy, nphi=nphi, y_points=y_points,
                       samples=samples, workers=workers)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npy")
        np.save(tmp, K)
        os.replace(tmp, path)
    return {"response": np.load(path), "pt_nodes": _pt_nodes(np.asarray(pt_edges))[0],
            "y_nodes": _y_nodes(dy, y_points)[0]}
