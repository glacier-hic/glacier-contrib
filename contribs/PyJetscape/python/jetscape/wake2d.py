"""
jetscape.wake2d -- the eta response of the 2+1D wake: weights for the moment legs.

run_prod_wake_2d.py runs, per jet event, 2+1D jet legs whose droplets are weighted by powers
of u = eta_d - eta_c (eta_c the event's energy-weighted mean droplet rapidity).  In linear
response on a boost-invariant background the legs give the eta_s moments of the 3D wake
about eta_c at every transverse point (G(k), the response to a longitudinal mode k, is even
in k):

    M0 = A - bg                                  (exact)
    M1 = B+ - B-                                 (exact)
    M2 = (C - bg) + sigma_r^2 M0                 (calibrated: sigma_r the hydro's spreading)
    M2 = C - bg                                  (solver: leg C ran X-SCAPE's linearized
                                                  eta-momentum solver)
    M3 = (D+ - D-) + 3 sigma_r^2 M1              (--moments 3)

and the eta_s distribution is rebuilt with one Gram-Charlier basis per event around eta_c, a
Gaussian g of variance sigma^2 = sigma_r^2 + eta_var (eta_var: the droplets' energy-weighted
variance), x = u / sigma, He_n the Hermite polynomials:

    dT(eta_s) = g(u) [ M0 + a1 He1(x) + a2 He2(x) / 2 + a3 He3(x) / 6 ],
    a1 = M1 / sigma,  a2 = M2 / sigma^2 - M0,  a3 = M3 / sigma^3 - 3 M1 / sigma

i.e. dT = sum_n M_n w_n(eta_s) with the weights of :func:`gram_charlier_weights`.  The
rebuild is linear in the moment fields, so it acts on each leg's emission alone: a hadron of
leg L made at eta_s (atanh(z / t) of its production point; the decay products keep their
primary's, iSS decay_vertex_at_production) carries the weight :func:`leg_weight` (L, eta_s),
the background's hadrons the subtracted ones.  The weighted sum over all files of an event is
its eta-resolved wake; with iSS's correlated sampling, sample k of every leg pairs with
sample k of the background, and the weighted differences are low-noise.

    from jetscape.wake2d import Wake2D
    with Wake2D(stem) as w:                       # <stem>_hadrons_<tag>.h5
        for e in w.events():
            for k in range(w.n_samples(e)):
                ev = w.event(e, k)                # ev["wake"]: pid, p, x, eta_s, weight, tag
                ...                               # ev["frag"]: the jet's hadrons (unweighted)

Each weight is per unit eta_s: summing the weights of an event's wake hadrons in a bin gives
the eta-resolved wake's yield there (the boost-invariant sampling window must cover the
weights' support, eta_c +- 3 sigma, plus the thermal spread; run_prod_wake_2d.py samples
|y| < Y + 2).
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

#: the hydro's longitudinal spreading (the calibrated route; with the exact kernel moments,
#: run_prod_wake_2d.py's default, the kernel's own width is in leg C already): 0.20, what
#: X-SCAPE's ideal second-moment solver gives in two 0-10 % Au+Au PGun events (pi+ wake rms
#: 0.53 / 0.48 against 0.49 / 0.44 without it), until validation step 2 calibrates it.  The
#: 3D scan's 0.38 - 0.41 is the wake energy's whole rms (droplets' spread and kernel
#: included), not this.
SIGMA_R_DEFAULT = 0.20

#: hadron file tag of each leg -> (moment, sign): how the leg enters the moments
LEG_MOMENTS = {
    "bulk_jet": (0, +1),
    "bulk_jet_m1p": (1, +1),
    "bulk_jet_m1m": (1, -1),
    "bulk_jet_m2": (2, +1),
    "bulk_jet_m3p": (3, +1),
    "bulk_jet_m3m": (3, -1),
    "bulk_jet_m2s": (2, +1),     # leg C with X-SCAPE's second-moment solver (--m2 both)
}
LEG_TAGS = tuple(LEG_MOMENTS)


def hermite(n, x):
    """The probabilists' Hermite polynomial He_n(x), n <= 3."""
    x = np.asarray(x, dtype=np.float64)
    if n == 0:
        return np.ones_like(x)
    if n == 1:
        return x
    if n == 2:
        return x * x - 1.0
    if n == 3:
        return x * x * x - 3.0 * x
    raise ValueError("hermite: n <= 3")


def gram_charlier_weights(eta_s, eta_c, sigma2, n_max=2):
    """The weights w_0 .. w_{n_max} with dT(eta_s) = sum_n M_n w_n(eta_s) (see the module
    docstring): -> list of arrays (per unit eta_s)."""
    if not sigma2 > 0:
        raise ValueError(f"gram_charlier_weights: sigma^2 must be > 0, got {sigma2}")
    s = math.sqrt(sigma2)
    u = np.asarray(eta_s, dtype=np.float64) - eta_c
    x = u / s
    g = np.exp(-0.5 * x * x) / (s * math.sqrt(2.0 * math.pi))
    he2, he3 = hermite(2, x), hermite(3, x)
    w = [g * (1.0 - 0.5 * he2),
         g * (x / s - (0.5 * he3 / s if n_max >= 3 else 0.0)),
         g * 0.5 * he2 / sigma2]
    if n_max >= 3:
        w.append(g * he3 / (6.0 * s * sigma2))
    return w[:n_max + 1]


def leg_coefficients(tag, sigma_r=SIGMA_R_DEFAULT, n_max=2, m2="calibrated"):
    """How the hadrons of ``tag`` enter the rebuild: {n: c} with weight sum_n c w_n.  The
    background's are minus the legs it is subtracted from (A and C; B+ - B- and D+ - D-
    need none).  ``m2`` 'calibrated': M2 = (C - bg) + sigma_r^2 M0; 'solver' (leg C ran
    X-SCAPE's second-moment solver): M2 = C - bg, sigma_r then only the basis width (and
    the hydro term of M3)."""
    if m2 not in ("calibrated", "solver"):
        raise ValueError(f"leg_coefficients: m2 is 'calibrated' or 'solver', not {m2!r}")
    r2 = sigma_r * sigma_r
    m2_r2 = 0.0 if m2 == "solver" else r2
    if tag == "bulk_bg":
        return {0: -1.0, 2: -(1.0 + m2_r2)}
    if tag not in LEG_MOMENTS:
        raise ValueError(f"leg_coefficients: unknown tag {tag!r}")
    n, sign = LEG_MOMENTS[tag]
    if n > n_max:
        raise ValueError(f"leg_coefficients: {tag} is moment {n} > n_max {n_max}")
    if n == 0:
        return {0: 1.0, 2: m2_r2}                   # M0, and M2's sigma_r^2 M0
    if n == 1:                                      # M1, and M3's 3 sigma_r^2 M1
        return {1: float(sign), **({3: 3.0 * r2 * sign} if n_max >= 3 else {})}
    return {n: float(sign)}


def leg_weight(tag, eta_s, eta_c, eta_var, sigma_r=SIGMA_R_DEFAULT, n_max=2,
               m2="calibrated"):
    """The weight of hadrons of leg ``tag`` (or 'bulk_bg') made at ``eta_s`` in an event
    with ``eta_c`` and droplet variance ``eta_var`` (``m2``: see leg_coefficients)."""
    sigma2 = sigma_r * sigma_r + max(float(eta_var), 0.0)
    w = gram_charlier_weights(eta_s, eta_c, sigma2, n_max)
    out = np.zeros_like(np.asarray(eta_s, dtype=np.float64))
    for n, c in leg_coefficients(tag, sigma_r, n_max, m2).items():
        out = out + c * w[n]
    return out


def eta_s_of(x):
    """The space-time rapidity of production points x = (t, x, y, z)."""
    x = np.asarray(x, dtype=np.float64).reshape(-1, 4)
    t, z = x[:, 0], x[:, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(t > 0, z / np.where(t > 0, t, 1.0), 0.0)
    return np.arctanh(np.clip(r, -1 + 1e-15, 1 - 1e-15))


#: the columns of a surface cell (particlize_h5.SURFACE_COLUMNS) the replication changes
_ETA, _DS = 3, slice(4, 8)


def replicate_2d_surface(cells, tag, eta_c, eta_var, sigma_r=SIGMA_R_DEFAULT, n_max=2,
                         n_sigma=8.0, n_eta=161, m2="calibrated"):
    """A boost-invariant leg's surface (N, 32) (particlize_h5.SURFACE_COLUMNS, eta = 0) as an
    eta_s-resolved one: its cells at n_eta values of eta_s in eta_c +- n_sigma sigma, each
    with d sigma_mu times leg_weight(tag, eta_s) d eta_s (the Milne components of u and d
    sigma do not depend on eta_s on a boost-invariant surface).  A smooth Cooper-Frye
    integral over it (e.g. liquefier_frame_test/smooth_cf.py) is the leg's part of the
    rebuilt wake without sampling noise; the sum over the legs and the background is the
    wake.  Each part holds the whole bulk (~40 times the wake), so the weights' moments must
    vanish to ~1e-5 on the grid for the bulk to cancel: hence the wide default range (8
    sigma: the Gaussian's tail is then ~1e-14).  -> (N * n_eta, 32) float64."""
    cells = np.asarray(cells, dtype=np.float64).reshape(-1, 32)
    sigma = math.sqrt(sigma_r * sigma_r + max(float(eta_var), 0.0))
    eta = np.linspace(eta_c - n_sigma * sigma, eta_c + n_sigma * sigma, int(n_eta))
    deta = eta[1] - eta[0]
    w = leg_weight(tag, eta, eta_c, eta_var, sigma_r, n_max, m2) * deta
    out = np.repeat(cells[None, :, :], len(eta), axis=0)
    out[:, :, _ETA] = eta[:, None]
    out[:, :, _DS] *= w[:, None, None]
    return out.reshape(-1, 32)


def fold_2d(spectra, delta, tag, y, eta_c, eta_var, sigma_r=SIGMA_R_DEFAULT, n_max=2,
            n_sigma=8.0, n_eta=321, m2="calibrated"):
    """A boost-invariant leg's part of the rebuilt wake from its emission per unit eta_s:
    ``spectra`` (len(delta), ...) at y - eta_s = ``delta`` (ascending), folded with the leg's
    weights, wake(y) = int d eta_s leg_weight(tag, eta_s) spectra(y - eta_s), on ``y`` ->
    (len(y), ...).  The same discrete weights for every leg, so the bulk (in every part)
    cancels in the sum; outside ``delta`` the emission is taken as 0."""
    spectra = np.asarray(spectra, dtype=np.float64)
    delta = np.asarray(delta, dtype=np.float64)
    sigma = math.sqrt(sigma_r * sigma_r + max(float(eta_var), 0.0))
    eta = np.linspace(eta_c - n_sigma * sigma, eta_c + n_sigma * sigma, int(n_eta))
    w = leg_weight(tag, eta, eta_c, eta_var, sigma_r, n_max, m2) * (eta[1] - eta[0])
    flat = spectra.reshape(len(delta), -1)
    out = np.zeros((len(y), flat.shape[1]))
    for e_k, w_k in zip(eta, w):
        d = np.asarray(y, dtype=np.float64) - e_k
        idx = np.clip(np.searchsorted(delta, d) - 1, 0, len(delta) - 2)
        f = (d - delta[idx]) / (delta[idx + 1] - delta[idx])
        inside = (d >= delta[0]) & (d <= delta[-1])
        val = (1.0 - f)[:, None] * flat[idx] + f[:, None] * flat[idx + 1]
        out += w_k * np.where(inside[:, None], val, 0.0)
    return out.reshape((len(y),) + spectra.shape[1:])


class Wake2D:
    """The hadron files of one run_prod_wake_2d.py job, combined per event with the weights.

    ``stem``: the job's output stem (``<stem>_hadrons_<tag>.h5``).  ``sigma_r``: the
    longitudinal response width (default :data:`SIGMA_R_DEFAULT`)."""

    def __init__(self, stem, sigma_r=SIGMA_R_DEFAULT, m2=None):
        from .hadrons_h5 import HadronFile

        self.stem, self.sigma_r = stem, float(sigma_r)
        self.files = {}
        for tag in ("bulk_bg", "jet_frag") + LEG_TAGS:
            path = f"{stem}_hadrons_{tag}.h5"
            if os.path.exists(path):
                self.files[tag] = HadronFile(path, decay_to=None)   # as stored (legs combined linearly)
        for need in ("bulk_bg", "bulk_jet", "bulk_jet_m1p", "bulk_jet_m1m", "bulk_jet_m2"):
            if need not in self.files:
                raise FileNotFoundError(f"Wake2D: {stem}_hadrons_{need}.h5 is missing")
        self.n_max = 3 if "bulk_jet_m3p" in self.files else 2
        self.units = self.files["bulk_jet"].units
        attrs = self.files["bulk_jet"].attrs
        if not attrs.get("decay_vertex_at_production", False):
            import warnings
            warnings.warn("Wake2D: the files were not made with decay_vertex_at_production: "
                          "the decay products' eta_s is their decay vertex's", RuntimeWarning)
        self.legs_attr = json.loads(attrs["wake_2d_legs"]) if "wake_2d_legs" in attrs else None
        made = attrs.get("wake_2d_m2", "calibrated")
        made = made.decode() if isinstance(made, bytes) else str(made)
        # the route: the files' own, or (made with --m2 both) the one asked for
        if m2 is None:
            m2 = "calibrated" if made == "both" else made
        if made != "both" and m2 != made:
            raise ValueError(f"Wake2D: {stem} was made with --m2 {made}, not {m2}")
        self.m2 = m2
        # leg C: bulk_jet_m2 (calibrated, or the solver with --m2 solver), bulk_jet_m2s
        # (the solver with --m2 both)
        drop = ("bulk_jet_m2" if m2 == "solver" and "bulk_jet_m2s" in self.files
                else "bulk_jet_m2s")
        self.legs = [t for t in LEG_TAGS if t in self.files and t != drop]

    def close(self):
        for f in self.files.values():
            f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def events(self):
        """The recorded event numbers (units/unit of bulk_jet)."""
        return [int(u) for u in self.units["unit"]]

    def info(self, event):
        """The event's units/ row of bulk_jet (eta_c, eta_var, bg_unit, pthat, ...)."""
        i = self.files["bulk_jet"].unit_index(event)
        return {k: (v[i].item() if hasattr(v[i], "item") else v[i])
                for k, v in self.units.items()}

    def n_samples(self, event):
        return self.files["bulk_jet"].n_samples(event)

    def event(self, event, k=0):
        """Sample ``k`` of ``event``: ``wake`` (every leg's and the background's hadrons with
        their weights: pid, p, x, eta_s, weight, tag index into ``tags``) and ``frag`` (the
        jet's hadrons, fragmentation k mod F, unweighted), and the event's info."""
        info = self.info(event)
        eta_c, eta_var = float(info["eta_c"]), float(info["eta_var"])
        bg_unit = int(info["bg_unit"])
        tags = ["bulk_bg"] + self.legs
        parts = {k2: [] for k2 in ("pid", "p", "x", "eta_s", "weight", "tag")}
        for it, tag in enumerate(tags):
            f = self.files[tag]
            unit = bg_unit if tag == "bulk_bg" else event
            ev = f.sample_event(unit, k % f.n_samples(unit))
            es = eta_s_of(ev["x"])
            parts["pid"].append(np.asarray(ev["pid"]))
            parts["p"].append(np.asarray(ev["p"], dtype=np.float64).reshape(-1, 4))
            parts["x"].append(np.asarray(ev["x"], dtype=np.float64).reshape(-1, 4))
            parts["eta_s"].append(es)
            parts["weight"].append(leg_weight(tag, es, eta_c, eta_var, self.sigma_r, self.n_max,
                                              self.m2))
            parts["tag"].append(np.full(len(es), it, dtype=np.int8))
        wake = {k2: np.concatenate(v) for k2, v in parts.items()}
        out = {"wake": wake, "tags": tags, "info": info}
        if "jet_frag" in self.files:
            f = self.files["jet_frag"]
            out["frag"] = f.sample_event(event, k % f.n_samples(event))
        return out
