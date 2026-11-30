"""
python/jetscape/thermal_return.py -- return medium partons to the fluid as thermal hadrons (hybrid_thermal_return).

HybridHadronization takes thermal partons from the fluid's freeze-out surface (string ends, recombination
partners), and LBT leaves holes. Instead of hadronizing them in a negative Pythia pass, each one is returned as
thermal hadrons removed from the surface around it: the cells near the parton are sampled by iSS with weights equal
to the removed fraction, and those hadrons are subtracted.

Steps (one event, one fragmentation sample):

1. Blocks: the surface cells grouped into iSS's correlated-sampling blocks (dtau, dx, deta; x and y share dx), so
   the removed fraction is constant inside each block (with correlated sampling a block-constant thinning removes
   hadrons only). Block lab energy from the cells (ideal fluid, iSS's comoving volume with the tau factor) times
   ``e_scale`` (0.95: the sampled hadrons' share of it), and the block's energy-weighted centre (tau, x, y, eta_s).
2. Kernel per parton: Gaussian in the distance between the block centre and the parton's surface position, widths
   ``sigma_t`` (x and y), ``max(sigma_eta_fm / tau, eta_cell)`` in eta_s, ``sigma_tau``; holes widened in quadrature by
   the sound horizon c_s (t_surface - t_created) when ``cs2`` > 0. The fractions of one parton are normalised so
   that they remove its lab energy: f_pb = E_p w_pb / sum_b w_pb E_b. Summed per block; where the sum exceeds
   ``cap`` the kernels of the partons feeding that block are widened (x ``widen`` per round) and the rest clipped.
3. One iSS call per source (partners, holes) on the cells with ds x (that source's share of the block fraction):
   the removed hadrons. With ``decay`` the undecayed primaries are taken from iSS and decayed by Pythia with
   Hybrid's settings (limitTau0, tau0Max 10 mm), so the removed hadrons carry Hybrid's stable list.
4. Leftover: the partons' four-momentum minus the removed hadrons', per event.

Status: -841 returned partners, -842 returned LBT holes. Model code, not vetted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SURF = {c: i for i, c in enumerate(("tau", "x", "y", "eta", "ds0", "ds1", "ds2", "ds3", "u0", "u1", "u2", "u3",
                                    "e", "T", "P"))}
STATUS = {"partner": -841, "hole": -842, "soft": 843}


@dataclass
class KernelSettings:
    block: tuple = (0.5, 1.0, 0.5)          # iSS correlated-sampling block (dtau [fm/c], dx [fm], deta)
    sigma_t: float = 1.0                    # transverse width [fm]
    sigma_eta_fm: float = 1.0               # eta_s width = max(sigma_eta_fm / tau, eta_cell)
    sigma_tau: float = 0.5                  # [fm/c]
    cs2: float = 0.0                        # holes: widen by c_s * (t_surface - t_created) if > 0
    e_scale: float = 0.95                   # sampled hadron energy / ideal-fluid cell energy
    cap: float = 0.3                        # maximum removed fraction per block
    widen: float = 1.5                      # kernel factor per capping round
    max_rounds: int = 6
    reach: float = 3.5                      # blocks beyond reach * sigma are ignored
    rest_frame_norm: bool = False           # normalise on the energy in the local rest frame instead


def cell_lab_energy(cells):
    """Ideal-fluid lab energy through each cell, iSS's convention:
    V = tau (u0 ds0 + u1 ds1 + u2 ds2 + u3 ds3 / tau), dE = (e + P) u^t V - P dsigma_t."""
    tau, eta = cells[:, SURF["tau"]], cells[:, SURF["eta"]]
    d0, d1, d2, d3 = (cells[:, SURF[f"ds{i}"]] for i in range(4))
    u0, u1, u2, u3 = (cells[:, SURF[f"u{i}"]] for i in range(4))
    e, P = cells[:, SURF["e"]], cells[:, SURF["P"]]
    V = tau * (u0 * d0 + u1 * d1 + u2 * d2 + u3 * d3 / tau)
    ut = np.cosh(eta) * u0 + np.sinh(eta) * u3
    dst = tau * (np.cosh(eta) * d0 - np.sinh(eta) * d3 / tau)
    return (e + P) * ut * V - P * dst, e * V


@dataclass
class Blocks:
    """The surface cells grouped into correlated-sampling blocks."""
    cells: np.ndarray
    of_cell: np.ndarray       # block index of every cell
    centre: np.ndarray        # (nb, 4) energy-weighted tau, x, y, eta
    energy: np.ndarray        # (nb,) lab energy x e_scale (only positive-energy cells)
    energy_rest: np.ndarray   # (nb,) comoving energy sum(e V)
    eta_cell: float

    @classmethod
    def build(cls, cells, ks: KernelSettings, eta_cell=None, cell_scale=None):
        """eta_cell: the hydro's eta_s grid spacing (eta_cell_from_music); default the block's deta.
        cell_scale: per-cell sampled/lab energy factor (calibrate_scale) in place of ks.e_scale."""
        cells = np.asarray(cells, np.float64)
        dtau, dx, deta = ks.block
        key = np.stack([np.floor(cells[:, SURF["tau"]] / dtau), np.floor(cells[:, SURF["x"]] / dx),
                        np.floor(cells[:, SURF["y"]] / dx), np.floor(cells[:, SURF["eta"]] / deta)], 1).astype(np.int64)
        _, of_cell = np.unique(key, axis=0, return_inverse=True)
        of_cell = of_cell.ravel()
        nb = int(of_cell.max()) + 1
        elab, erest = cell_lab_energy(cells)
        w = np.clip(elab, 0.0, None)
        E = np.bincount(of_cell, weights=w, minlength=nb)
        Es = (np.bincount(of_cell, weights=w * cell_scale, minlength=nb) if cell_scale is not None
              else E * ks.e_scale)
        cen = np.stack([np.bincount(of_cell, weights=w * cells[:, SURF[c]], minlength=nb) for c in
                        ("tau", "x", "y", "eta")], 1) / np.maximum(E, 1e-30)[:, None]
        eta_cell = float(eta_cell) if eta_cell else deta
        return cls(cells, of_cell, cen, Es,
                   np.bincount(of_cell, weights=np.clip(erest, 0.0, None), minlength=nb), eta_cell)


CALIB_ETA = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 1e9)
CALIB_TAU = (0.0, 2.0, 1e9)


def calibrate_scale(core, iss, cells, seed=7, n_samples=5, default=0.95):
    """Per-cell sampled/lab energy factor from iSS itself: the cells grouped in |eta_s| (CALIB_ETA) x tau (CALIB_TAU)
    regions, each region sampled alone (n_samples) and its sampled energy divided by its lab energy (positive
    cells). Regions with no lab energy get `default`. Returns (cell_scale, table rows (eta_lo, tau_lo, n, lab, ratio))."""
    cells = np.asarray(cells, np.float64)
    elab = np.clip(cell_lab_energy(cells)[0], 0.0, None)
    ae, tau = np.abs(cells[:, SURF["eta"]]), cells[:, SURF["tau"]]
    scale = np.full(len(cells), default)
    table = []
    for i in range(len(CALIB_ETA) - 1):
        for j in range(len(CALIB_TAU) - 1):
            m = (ae >= CALIB_ETA[i]) & (ae < CALIB_ETA[i + 1]) & (tau >= CALIB_TAU[j]) & (tau < CALIB_TAU[j + 1])
            lab = float(elab[m].sum())
            r = default
            if m.sum() and lab > 0:
                h = core.soft_sample_cells(iss, np.ascontiguousarray(cells[m].astype(np.float32)),
                                           int(seed) + 31 * i + j, int(n_samples))
                r = float(np.asarray(h["p"], float)[:, 0].sum()) / n_samples / lab if len(h["pid"]) else default
            scale[m] = r
            table.append((CALIB_ETA[i], CALIB_TAU[j], int(m.sum()), lab, r))
    return scale, table


def eta_cell_from_music(music_input):
    """MUSIC's eta_s grid spacing, Eta_grid_size / Grid_size_in_eta, from a music_input text (None if absent)."""
    vals = {}
    for ln in str(music_input).splitlines():
        parts = ln.split()
        if len(parts) >= 2 and parts[0] in ("Eta_grid_size", "Grid_size_in_eta"):
            vals[parts[0]] = float(parts[1])
    if len(vals) == 2 and vals["Grid_size_in_eta"] > 0:
        return vals["Eta_grid_size"] / vals["Grid_size_in_eta"]
    return None


def surface_position(t, x, y, z):
    """Lab (t, x, y, z) -> (tau, x, y, eta_s)."""
    t = np.asarray(t, float)
    z = np.asarray(z, float)
    tau = np.sqrt(np.clip(t * t - z * z, 1e-12, None))
    eta = 0.5 * np.log(np.clip(t + z, 1e-12, None) / np.clip(t - z, 1e-12, None))
    return np.stack([tau, np.asarray(x, float), np.asarray(y, float), eta], 1)


@dataclass
class ReturnResult:
    fraction: dict              # source -> (nb,) removed fraction per block
    requested: dict             # source -> requested energy (sum of the partons' E)
    planned: dict               # source -> energy the fractions remove (sum_b f_b E_b)
    clipped: float              # energy lost to the cap after the widening rounds
    widened: int                # partons whose kernel was widened
    rounds: int
    extra: dict = field(default_factory=dict)


def kernel_fractions(blocks: Blocks, partons: dict, ks: KernelSettings):
    """partons: source -> dict(E, pos (n, 4) tau x y eta, sig_extra (n,) [fm] or None).
    Returns ReturnResult with the per-block fractions per source (capped)."""
    nb = len(blocks.energy)
    Eb = blocks.energy_rest if ks.rest_frame_norm else blocks.energy
    cen = blocks.centre
    per_src = {}
    scale = {}
    for src, p in partons.items():
        n = len(p["E"])
        scale[src] = np.ones(n)
    widened = set()
    rounds = 0
    while True:
        total = np.zeros(nb)
        contrib = {}
        for src, p in partons.items():
            rows = []
            for i in range(len(p["E"])):
                tau, x, y, eta = p["pos"][i]
                s = scale[src][i]
                ext = 0.0 if p.get("sig_extra") is None else float(p["sig_extra"][i])
                st = np.hypot(ks.sigma_t, ext) * s
                se = max(ks.sigma_eta_fm / max(tau, 1e-6), blocks.eta_cell) * s
                if ext > 0:
                    se = np.hypot(se, ext / max(tau, 1e-6))
                sta = np.hypot(ks.sigma_tau, ext) * s
                d2 = (((cen[:, 1] - x) ** 2 + (cen[:, 2] - y) ** 2) / st ** 2 + (cen[:, 3] - eta) ** 2 / se ** 2
                      + (cen[:, 0] - tau) ** 2 / sta ** 2)
                near = np.flatnonzero(d2 < ks.reach ** 2)
                w = np.exp(-0.5 * d2[near])
                norm = float((w * Eb[near]).sum())
                if norm <= 0 or len(near) == 0:
                    rows.append((near, np.zeros(len(near))))
                    continue
                f = p["E"][i] * w / norm
                rows.append((near, f))
                np.add.at(total, near, f)
            contrib[src] = rows
        over = total > ks.cap
        if not over.any() or rounds >= ks.max_rounds:
            break
        rounds += 1
        for src, rows in contrib.items():
            for i, (near, f) in enumerate(rows):
                if len(near) and over[near].any():
                    scale[src][i] *= ks.widen
                    widened.add((src, i))
    # clip, sharing the cap among the sources in proportion
    capped = np.minimum(total, ks.cap)
    k = np.divide(capped, total, out=np.zeros(nb), where=total > 0)
    res_frac, planned, requested = {}, {}, {}
    for src, rows in contrib.items():
        fb = np.zeros(nb)
        for near, f in rows:
            np.add.at(fb, near, f)
        res_frac[src] = fb * k
        planned[src] = float((res_frac[src] * Eb).sum())
        requested[src] = float(np.sum(partons[src]["E"]))
    clipped = float(((total - capped) * Eb).sum())
    return ReturnResult(res_frac, requested, planned, clipped, len(widened), rounds)


def weighted_cells(blocks: Blocks, frac_block):
    """The cells of the blocks with a removed fraction, ds x that fraction (float32, iSS's layout)."""
    fc = frac_block[blocks.of_cell]
    sel = fc > 0
    out = blocks.cells[sel].copy()
    out[:, SURF["ds0"]:SURF["ds3"] + 1] *= fc[sel, None]
    return out.astype(np.float32)


class PythiaDecayer:
    """Hybrid's decays (HadronLevel:Decay on, ParticleDecays:limitTau0 on, tau0Max 10 mm) on a hadron list."""

    def __init__(self, tau0max=10.0, seed=1):
        import pythia8
        p = pythia8.Pythia("", False)
        for s in ("ProcessLevel:all = off", "HadronLevel:Decay = on", "ParticleDecays:limitTau0 = on",
                  f"ParticleDecays:tau0Max = {tau0max}", "Random:setSeed = on", f"Random:seed = {int(seed)}",
                  "Next:numberShowEvent = 0", "Print:quiet = on", "Check:event = off"):
            p.readString(s)
        p.init()
        self.p = p

    def reseed(self, seed):
        self.p.rndm.init(int(seed) % 900000000 + 1)

    def decay(self, pid, p4):
        """pid (n,), p4 (n, 4) [E, px, py, pz] -> final (pid, p4) after the decays."""
        if len(pid) == 0:
            return np.zeros(0, np.int64), np.zeros((0, 4))
        ev = self.p.event
        ev.reset()
        pdata = self.p.particleData
        for q, m in zip(np.asarray(pid, int), np.asarray(p4, float)):
            mass = float(np.sqrt(max(m[0] ** 2 - m[1] ** 2 - m[2] ** 2 - m[3] ** 2, 0.0)))
            if not pdata.isParticle(int(q)):
                mass = mass
            ev.append(int(q), 81, 0, 0, float(m[1]), float(m[2]), float(m[3]), float(m[0]), mass)
        self.p.forceHadronLevel(False)
        out_pid, out_p = [], []
        for i in range(ev.size()):
            if ev[i].isFinal():
                out_pid.append(ev[i].id())
                out_p.append((ev[i].e(), ev[i].px(), ev[i].py(), ev[i].pz()))
        return np.asarray(out_pid, np.int64), np.asarray(out_p, float).reshape(-1, 4)


def sample_removed(core, iss, blocks, res: ReturnResult, seed, n_samples=1, decayer=None, seed_index=None):
    """One iSS call per source on its weighted cells -> {source: dict(pid, p (n, 4), sample (n,))}. With a decayer the
    iSS primaries (undecayed; <keep_primaries> must be on in iSS's XML block) are decayed by Pythia. seed_index:
    {source: j} overrides the per-source seed index (default: the source's position in sorted order), e.g. to give
    two sources a common iSS seed. The sampled hadrons are the same whether they are removed (partners, holes) or
    added (T3's soft partons, +843); the sign is the caller's."""
    out = {}
    for j, (src, fb) in enumerate(sorted(res.fraction.items())):
        if seed_index and src in seed_index:
            j = seed_index[src]
        cells = weighted_cells(blocks, fb)
        if len(cells) == 0:
            out[src] = {"pid": np.zeros(0, np.int64), "p": np.zeros((0, 4)), "sample": np.zeros(0, np.int64)}
            continue
        s = int(seed) * 2 + j
        h = core.soft_sample_cells(iss, np.ascontiguousarray(cells), s, int(n_samples))
        if decayer is not None:
            prim = core.soft_primaries_numpy(iss)
            if prim is None or len(prim["sample_counts"]) != n_samples:
                raise RuntimeError("thermal_return: no iSS primaries (set <keep_primaries> in iSS's XML block)")
            cnt = np.asarray(prim["sample_counts"], int)
            samp = np.repeat(np.arange(len(cnt)), cnt)
            pids, ps, ss = [], [], []
            for k in range(len(cnt)):
                m = samp == k
                decayer.reseed(s * 1009 + k)
                q, p4 = decayer.decay(np.asarray(prim["pid"])[m], np.asarray(prim["p"], float)[m])
                pids.append(q)
                ps.append(p4)
                ss.append(np.full(len(q), k))
            out[src] = {"pid": np.concatenate(pids), "p": np.concatenate(ps), "sample": np.concatenate(ss)}
        else:
            cnt = np.asarray(h["sample_counts"], int)
            out[src] = {"pid": np.asarray(h["pid"], np.int64), "p": np.asarray(h["p"], float),
                        "sample": np.repeat(np.arange(len(cnt)), cnt)}
    return out
