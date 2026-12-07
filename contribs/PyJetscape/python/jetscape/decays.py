"""
python/jetscape/decays.py

Decays of stored hadrons with history, for base-level hadron files (decay-history plan,
Phase A step 2; X-SCAPE/js-contrib branch decay_hist_hepmc3).

Base-level files keep strong resonances decayed and pi0, eta, Sigma0, K0 and everything
that decays weakly undecayed.  This module takes such hadrons to any further decay level
and records who came from whom:

    from jetscape.decays import Decayer, decay_seed
    dec = Decayer("standard")                      # stable: c*tau > 10 mm
    out = dec.decay(pid, p, x=x, pstat=pstat, seed=decay_seed(unit_seed, sample))
    out["final"]      # the hadrons stable at that level (pid, pstat, p, x, parent, origin)
    out["decayed"]    # the hadrons that decayed (pid, pstat, p, x, x_decay, parent, origin)

Levels (``Decayer(level, stable=...)``):

    "base"           no decays: the input as stored (tested)
    "standard"       every hadron with c*tau0 < 10 mm decays, the LHC / Rivet convention
                     (pi0, eta, Sigma0, K0 -> K0S/K0L decay; K0S, Lambda, Sigma+-, Xi, Omega,
                     pi+-, K+-, K0L stay) (tested)
    "pi0_stable"     "standard" with pi0 stable (implemented, untested)
    "alice_primary"  ALICE's primary-particle definition uses c*tau > 1 cm, the same
                     threshold as "standard"; an alias kept for the name (implemented,
                     untested)

``stable=[pid, ...]`` adds species that stay undecayed on top of any level.  Only "base"
and "standard" are covered by the tests; the others are labelled implemented but untested
(``TESTED_LEVELS``).

Arrays and units are those of the hadron files (hadron_array.py): p = (E, px, py, pz) in
GeV, x = (t, x, y, z) in fm.  Per input row, its decay products and their parents:

    final   pid, pstat (n,) int32; p, x (n, 4) float64;
            parent (n,) int32: row in "decayed" of the hadron it came from, -1 = an input
            row that did not decay; origin (n,) int64: the input row it descends from
    decayed same fields plus x_decay (n, 4): where it decayed; parent -1 = an input row

Products inherit their input row's pstat, so holes (negative pstat) stay holes through
every decay, and four-momentum is conserved in each decay.  Masses: an input hadron keeps
its own mass sqrt(E^2 - p^2) when that is within 10 % of the PDG mass (iSS's isospin-
averaged 0.138 GeV pi0 is kept); otherwise (e.g. after keep_bits rounding) it gets the
PDG mass with E recomputed from p, and ``out["n_mass_reset"]`` counts those.

Backends: the mechanics (hand hadrons to Pythia, decay, read the products back) run
either in C++ (pyjetscape_core.HadronDecayer, src/bind_decays.cc, on libJetScape's
Pythia; picked automatically where the core is importable) or on Pythia's Python module
(conda's ``pythia8``, or PyPI's ``pythia8mc``, the ``pythia`` extra), so a reader-only
install works on any machine.  Both take the same steps: with the same Pythia version,
settings, seed and input order they give the same output.  Only the hadrons that decay at
the chosen level are handed to Pythia.

Every hadron is decayed in its own Pythia event with its own seed, hadron_seeds(sample
seed, pid, momentum), on a SplitMix64 random engine (the same in both backends; reseeding
costs nanoseconds).  A hadron's decay therefore depends only on itself and the sample seed:
identical hadrons decay identically, so the two legs of correlated sampling (iSS's
common seeds) keep their correlation through the decays, and a subset of an event (a
selection, the jet part) decays as in the whole.

Cost (GB10, 5e5 hadrons of which 1.7e5 decay at "standard"): C++ backend 0.45 s with
decay vertices, 0.43 s without (2.6 / 2.5 us per decayed hadron); Python backend 3.7 /
2.5 s (22 / 14 us).  The backends give bit-identical output (tests/test_decays.py).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["LEVELS", "TESTED_LEVELS", "Decayer", "decay_seed", "hadron_seeds",
           "level_settings"]

FM_TO_MM = 1e-12  # Pythia's vertices are in mm, the hadron files' in fm


@dataclass(frozen=True)
class _Level:
    tau0_max_mm: float | None  # None: no decays at all
    stable: tuple = ()         # pids kept stable on top of the tau0 rule
    note: str = ""


LEVELS = {
    "base": _Level(None, (), "no decays: the hadrons as stored"),
    "standard": _Level(10.0, (), "stable if c*tau0 > 10 mm (LHC / Rivet convention)"),
    "pi0_stable": _Level(10.0, (111,), "standard with pi0 stable"),
    "alice_primary": _Level(10.0, (), "ALICE primaries: c*tau > 1 cm, same as standard"),
    # standard plus the weak decays of Lambda, Sigma+-, Xi, Omega and K0S (c*tau 24-87 mm), with
    # their decay vertices: Pythia's own default stable set (pi+-, K+-, K0L, mu, n stay)
    "weak": _Level(1000.0, (), "stable if c*tau0 > 1 m: standard plus the weak decays of "
                   "Lambda, Sigma+-, Xi, Omega and K0S"),
}
TESTED_LEVELS = ("base", "standard")

# Pythia's seeds lie in 1 ... 900 000 000
_SEED_MAX = 900_000_000


def decay_seed(unit_seed: int, sample: int = 0, stream: int = 0) -> int:
    """The decay seed of one sample of one unit: a SplitMix64 mix of the unit's seed (the
    hadron file's units/seed), the sample index and a stream index (several independent
    decays of one sample), mapped to Pythia's range 1 ... 9e8.  Distinct from the seeds
    that made the hadrons, deterministic, and independent of how many units a job has."""
    mask = (1 << 64) - 1
    z = (int(unit_seed) * 0x9E3779B97F4A7C15 + int(sample) * 0xBF58476D1CE4E5B9
         + int(stream) * 0x94D049BB133111EB + 0xD1B54A32D192ED03) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    z ^= z >> 31
    return int(z % (_SEED_MAX - 1)) + 1


def hadron_seeds(seed: int, pid, p) -> np.ndarray:
    """One Pythia seed per hadron: a SplitMix64 mix of the sample's ``seed`` with the hadron's
    pid and the float32 bits of its four-momentum (E, px, py, pz), mapped to 1 ... 9e8.  A
    hadron's decay then depends only on itself and the sample seed, not on the other hadrons
    or their order: identical hadrons decay identically (the two legs of correlated sampling
    keep their correlation through the decays), and a subset of an event (a selection, the
    jet part of an event) decays as in the whole."""
    pid = np.asarray(pid, dtype=np.int64)
    bits = np.ascontiguousarray(np.asarray(p, dtype=np.float32).reshape(-1, 4)).view(np.uint32)
    with np.errstate(over="ignore"):
        z = np.full(len(pid), int(seed) & ((1 << 64) - 1), dtype=np.uint64)
        z = z * np.uint64(0x9E3779B97F4A7C15) + (pid.astype(np.uint64) ^ np.uint64(0xD1B54A32D192ED03))
        for c in range(4):
            z = z ^ bits[:, c].astype(np.uint64)
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            z = z ^ (z >> np.uint64(31))
    return (z % np.uint64(_SEED_MAX - 1)).astype(np.int64) + 1


def level_settings(level: str, stable=()) -> list[str]:
    """The Pythia settings of a decay level (also for the C++ backend and for records)."""
    lv = _level(level)
    if lv.tau0_max_mm is None:
        return []
    s = ["ProcessLevel:all = off", "HadronLevel:Decay = on",
         "ParticleDecays:limitTau0 = on",
         f"ParticleDecays:tau0Max = {lv.tau0_max_mm:g}",
         "Print:quiet = on", "Next:numberCount = 0"]
    for pid in sorted({abs(int(q)) for q in (*lv.stable, *stable)}):
        s.append(f"{pid}:mayDecay = off")
    return s


def _level(level: str) -> _Level:
    try:
        return LEVELS[level]
    except KeyError:
        raise ValueError(f"unknown decay level {level!r}; known: {', '.join(LEVELS)}") from None


def _pythia_module():
    """Pythia's Python module: conda-forge's pythia8, else PyPI's pythia8mc (the same
    bindings under another name), else None."""
    for name in ("pythia8", "pythia8mc"):
        try:
            return __import__(name)
        except ImportError:
            continue
    return None


def _pythia_xmldoc() -> str:
    """The xmldoc of the Python module's own Pythia: conda's pythia8 and PyPI's pythia8mc
    both install it under <prefix>/share/Pythia8/xmldoc.  Used instead of PYTHIA8DATA, which
    may point at another Pythia's (the Mac wheel's import sets it to its bundled 8.310);
    "" (PYTHIA8DATA or Pythia's default) when the directory is not there."""
    import os
    import sys
    d = os.path.join(sys.prefix, "share", "Pythia8", "xmldoc")
    return d if os.path.isfile(os.path.join(d, "Index.xml")) else ""


_MASK64 = (1 << 64) - 1


def _splitmix_engine_class(pythia8):
    """Pythia RndmEngine running SplitMix64, reseeded per hadron by setting ``s`` (a few ns,
    where Pythia's own Rndm.init costs ~40 us).  The C++ backend has the same engine
    (src/bind_decays.cc), so both draw identical numbers: flat() = the top 53 bits of the
    next SplitMix64 output, zero skipped."""

    class SplitMixEngine(pythia8.RndmEngine):
        def __init__(self):
            pythia8.RndmEngine.__init__(self)
            self.s = 0

        def flat(self):
            while True:
                self.s = (self.s + 0x9E3779B97F4A7C15) & _MASK64
                z = self.s
                z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
                z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
                z ^= z >> 31
                u = (z >> 11) * (1.0 / (1 << 53))
                if u > 0.0:
                    return u

    return SplitMixEngine


class _PythiaBackend:
    """Decays on the pythia8 Python module: one Pythia instance, decays only."""

    name = "pythia8"

    def __init__(self, settings: list[str], tau0_max_mm: float):
        self._tau0_max = tau0_max_mm
        pythia8 = _pythia_module()
        if pythia8 is None:  # pragma: no cover - environment dependent
            raise ImportError("jetscape.decays needs Pythia's Python module: pip install "
                              "pythia8mc (the 'pythia' extra; imports as pythia8mc) or "
                              "conda's pythia8 (imports as pythia8); on Linux aarch64, "
                              "where there is no wheel, use the production container; or "
                              "read base-level files as stored: decay_to=None (scripts "
                              "--decay-to stored, notebooks DECAY_TO=stored)")
        # Pythia reads PYTHIA8DATA before its argument, so point it at the module's own
        # xmldoc while constructing (the old value is restored right after)
        import os
        xml = _pythia_xmldoc()
        old = os.environ.get("PYTHIA8DATA")
        if xml:
            os.environ["PYTHIA8DATA"] = xml
        try:
            self._py = pythia8.Pythia(xml, False)
            self._engine = _splitmix_engine_class(pythia8)()      # kept: Pythia holds a pointer
            self._py.setRndmEnginePtr(self._engine)
        finally:
            if xml:
                if old is None:
                    os.environ.pop("PYTHIA8DATA", None)
                else:
                    os.environ["PYTHIA8DATA"] = old
        for s in settings:
            if not self._py.readString(s):
                raise ValueError(f"Pythia rejected the setting {s!r}")
        if not self._py.init():
            raise RuntimeError("Pythia's initialization for decays failed")
        pd = self._py.particleData
        self.version = self._py.parm("Pythia:versionNumber")
        self._pd = pd

    def decays(self, pid: int) -> bool:
        """Whether Pythia decays this species under the current settings."""
        pd = self._pd
        if not pd.isParticle(pid):  # unknown to Pythia (e.g. nuclei): left as is
            return False
        return bool(pd.canDecay(pid) and pd.mayDecay(pid)
                    and pd.tau0(pid) <= self._tau0_max)

    def m0(self, pid: int) -> float:
        return float(self._pd.m0(pid))

    def run(self, pid, p, m, x, seeds, vertices=True):
        """Decay rows (all of which decay at this level), each in its own Pythia event with
        its own seed (``seeds``, one per row).  Returns the record as arrays: rows 0 ... n-1
        are the inputs in order, then the products, mother = record row (inputs -1).  With
        vertices=False no lifetimes are drawn and no vertices read (positions None)."""
        py, ev = self._py, self._py.event
        n = len(pid)
        tau0 = self._pd.tau0
        width = 15 if vertices else 7
        inputs, prods = [], []

        def row(q, mother):
            r = (q.id(), mother, q.isFinal(), q.e(), q.px(), q.py(), q.pz())
            if vertices:
                r += (q.tProd(), q.xProd(), q.yProd(), q.zProd(),
                      q.tDec(), q.xDec(), q.yDec(), q.zDec())
            return r

        eng = self._engine
        for i in range(n):
            eng.s = int(seeds[i]) & _MASK64          # this hadron's own random stream
            ev.reset()
            k = ev.append(int(pid[i]), 81, 0, 0, float(p[i, 1]), float(p[i, 2]),
                          float(p[i, 3]), float(p[i, 0]), float(m[i]))
            if vertices:
                q = ev[k]
                q.vProd(x[i, 1] * FM_TO_MM, x[i, 2] * FM_TO_MM, x[i, 3] * FM_TO_MM,
                        x[i, 0] * FM_TO_MM)
                q.tau(tau0(int(pid[i])) * py.rndm.exp())
            if not py.next():
                raise RuntimeError(f"Pythia failed to decay a {int(pid[i])}")
            inputs.append(row(ev[1], -1))
            base = n + len(prods)
            for j in range(2, ev.size()):
                q = ev[j]
                m1 = q.mother1()
                prods.append(row(q, i if m1 == 1 else base + m1 - 2))
        a = np.array(inputs + prods, dtype=np.float64).reshape(-1, width)
        rec_pid = a[:, 0].astype(np.int32)
        rec_mother = a[:, 1].astype(np.int64)
        rec_final = a[:, 2] > 0.5
        rec_p = a[:, 3:7]
        if not vertices:
            return rec_pid, rec_mother, rec_final, rec_p, None, None
        return rec_pid, rec_mother, rec_final, rec_p, a[:, 7:11] / FM_TO_MM, a[:, 11:15] / FM_TO_MM


class _CoreBackend:
    """Decays on pyjetscape_core.HadronDecayer (C++, libJetScape's Pythia): the same
    steps as _PythiaBackend, without a Python call per particle."""

    name = "core"

    def __init__(self, settings: list[str], tau0_max_mm: float, core):
        self._d = core.HadronDecayer(list(settings), float(tau0_max_mm))
        self.version = self._d.version

    def decays(self, pid: int) -> bool:
        return bool(self._d.decays(int(pid)))

    def m0(self, pid: int) -> float:
        return float(self._d.m0(int(pid)))

    def run(self, pid, p, m, x, seeds, vertices=True):
        r = self._d.run(np.ascontiguousarray(pid, np.int32), np.ascontiguousarray(p),
                        np.ascontiguousarray(m), np.ascontiguousarray(x),
                        np.ascontiguousarray(seeds, np.int64), bool(vertices))
        r_pid, r_mot, r_fin, r_p, r_x, r_xd = r
        return (np.asarray(r_pid, np.int32), np.asarray(r_mot, np.int64),
                np.asarray(r_fin, bool), r_p, r_x, r_xd)


def _core_module():
    """pyjetscape_core when it is importable and has HadronDecayer, else None."""
    try:
        from . import pyjetscape_core as core
    except ImportError:
        return None
    return core if hasattr(core, "HadronDecayer") else None


class Decayer:
    """Decays stored hadrons to a level, with history.  See the module docstring.

    backend: "auto" (the C++ core when importable, else the pythia8 module), "core",
    "pythia8", or a module object with HadronDecayer (e.g. a core built elsewhere)."""

    def __init__(self, level: str = "standard", stable=(), backend: str = "auto"):
        self.level = level
        lv = _level(level)
        self.tested = level in TESTED_LEVELS and not stable
        self.stable = tuple(sorted({abs(int(q)) for q in (*lv.stable, *stable)}))
        self.settings = level_settings(level, stable)
        self._backend = None
        if lv.tau0_max_mm is not None:
            if not isinstance(backend, str):
                self._backend = _CoreBackend(self.settings, lv.tau0_max_mm, backend)
            elif backend in ("auto", "core"):
                core = _core_module()
                if core is not None:
                    self._backend = _CoreBackend(self.settings, lv.tau0_max_mm, core)
                elif backend == "core":
                    raise ImportError("backend='core' needs pyjetscape_core with "
                                      "HadronDecayer (a build of this js-contrib version)")
                else:
                    self._backend = _PythiaBackend(self.settings, lv.tau0_max_mm)
            elif backend == "pythia8":
                self._backend = _PythiaBackend(self.settings, lv.tau0_max_mm)
            else:
                raise ValueError(f"unknown backend {backend!r} (auto, core, pythia8)")
        self._decays_cache: dict[int, bool] = {}

    @property
    def backend(self) -> str:
        return self._backend.name if self._backend else "none"

    @property
    def pythia_version(self):
        return self._backend.version if self._backend else None

    def info(self) -> dict:
        """What to record next to decayed results (backend, Pythia version, settings)."""
        return {"decay_level": self.level, "decay_stable_extra": list(self.stable),
                "decay_tested": self.tested, "decay_backend": self.backend,
                "decay_pythia_version": self.pythia_version,
                "decay_settings": list(self.settings)}

    def _species_decays(self, pid: int) -> bool:
        a = abs(int(pid))
        r = self._decays_cache.get(a)
        if r is None:
            r = a not in self.stable and self._backend.decays(int(pid))
            self._decays_cache[a] = r
        return r

    def decay(self, pid, p, x=None, pstat=None, seed: int = 1, vertices: bool = True) -> dict:
        """Decay one sample's hadrons.  pid (n,), p (n, 4) [E, px, py, pz] GeV, x (n, 4)
        [t, x, y, z] fm or None (= the origin), pstat (n,) or None.  vertices=False skips
        the lifetimes and decay vertices (about twice as fast): products then take their
        input row's position and x_decay is NaN.  The two modes draw random numbers
        differently, so one seed gives different (equally valid) decays in each.  Returns {"final", "decayed",
        "n_mass_reset", **info()}."""
        pid = np.asarray(pid, dtype=np.int32)
        p = np.asarray(p, dtype=np.float64).reshape(-1, 4)
        n = len(pid)
        x = np.zeros((n, 4)) if x is None else np.asarray(x, dtype=np.float64).reshape(-1, 4)
        pstat = (np.zeros(n, np.int32) if pstat is None
                 else np.asarray(pstat, dtype=np.int32))
        if len(p) != n or len(x) != n or len(pstat) != n:
            raise ValueError("pid, p, x and pstat must have the same length")

        if self._backend is None or n == 0:
            mask = np.zeros(n, bool)
        else:
            uniq = np.unique(pid)
            dec = np.array([self._species_decays(q) for q in uniq], bool)
            mask = np.isin(pid, uniq[dec])
        keep = np.flatnonzero(~mask)
        go = np.flatnonzero(mask)

        final = {"pid": pid[keep], "pstat": pstat[keep], "p": p[keep], "x": x[keep],
                 "parent": np.full(len(keep), -1, np.int32), "origin": keep.astype(np.int64)}
        decayed = {"pid": np.zeros(0, np.int32), "pstat": np.zeros(0, np.int32),
                   "p": np.zeros((0, 4)), "x": np.zeros((0, 4)), "x_decay": np.zeros((0, 4)),
                   "parent": np.zeros(0, np.int32), "origin": np.zeros(0, np.int64)}
        n_reset = 0
        if len(go):
            gp = p[go].copy()
            m2 = gp[:, 0] ** 2 - np.sum(gp[:, 1:] ** 2, axis=1)
            m0 = np.array([self._backend.m0(int(q)) for q in pid[go]])
            m = np.sqrt(np.clip(m2, 0.0, None))
            bad = ~(np.abs(m - m0) <= 0.1 * m0)
            if bad.any():
                n_reset = int(bad.sum())
                m[bad] = m0[bad]
                gp[bad, 0] = np.sqrt(np.sum(gp[bad, 1:] ** 2, axis=1) + m0[bad] ** 2)
            seeds = hadron_seeds(seed, pid[go], p[go])     # from the momenta as given
            r_pid, r_mot, r_fin, r_p, r_x, r_xd = self._backend.run(pid[go], gp, m, x[go], seeds,
                                                                    vertices)
            nr = len(r_pid)
            # root input row of every record entry (mothers precede their daughters)
            anc = np.arange(nr)
            while True:  # follow mothers up to the inputs (a few steps)
                up = r_mot[anc]
                if not (up >= 0).any():
                    break
                anc = np.where(up >= 0, up, anc)
            root = go[anc]
            if r_x is None:  # no vertices: products sit at their input row's position
                r_x = x[root]
                r_xd = np.full((nr, 4), np.nan)
            dec_rows = np.flatnonzero(~r_fin)
            fin_rows = np.flatnonzero(r_fin)
            to_dec = np.full(nr, -1, np.int64)
            to_dec[dec_rows] = np.arange(len(dec_rows))
            par = lambda rows: np.where(r_mot[rows] >= 0, to_dec[np.maximum(r_mot[rows], 0)],
                                        -1).astype(np.int32)
            decayed = {"pid": r_pid[dec_rows], "pstat": pstat[root[dec_rows]],
                       "p": r_p[dec_rows], "x": r_x[dec_rows], "x_decay": r_xd[dec_rows],
                       "parent": par(dec_rows), "origin": root[dec_rows]}
            fin_par = par(fin_rows)
            final = {k: np.concatenate([final[k], v]) for k, v in (
                ("pid", r_pid[fin_rows]), ("pstat", pstat[root[fin_rows]]),
                ("p", r_p[fin_rows]), ("x", r_x[fin_rows]), ("parent", fin_par),
                ("origin", root[fin_rows]))}
            final["pid"] = final["pid"].astype(np.int32)
            final["pstat"] = final["pstat"].astype(np.int32)
        return {"final": final, "decayed": decayed, "n_mass_reset": n_reset, **self.info()}
