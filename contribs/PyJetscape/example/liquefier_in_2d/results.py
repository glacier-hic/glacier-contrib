"""
results.py -- loading and reducing the liquefier_in_2d validation (make_data.sh output) for
the notebook liquefier_in_2d_results.ipynb and for compare.py.

    import results as R
    cases = R.find_cases("/data/liquefier_in_2d")       # {case: [stem, ...]}
    d = R.load_case(cases["gluon40_y0"])                # moments, maps, smooth hadrons, info
    R.criteria(R.load_all(cases))                       # the pass / fail table

Everything is per event; means and errors (standard error over events) with R.me.  The hadron
observables come from the smooth Cooper-Frye spectra (no sampling noise): "charged" =
2 (pi+ + K+ + p) direct hadrons, against dphi to the parton and Delta y = y - y_gun.
"""
from __future__ import annotations

import glob
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXAMPLE, "..", "python"))
sys.path.insert(0, HERE)
_spec = importlib.util.spec_from_file_location(
    "_replay", os.path.join(EXAMPLE, "liquefier_frame_test", "liquefier_replay.py"))
lr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lr)

PT_BINS = (0.5, 1.0, 2.0, 4.0)
SPECIES_NAMES = ("pi+", "K+", "p")
ROUTES = ("3D", "2D calibrated", "2D solver")
COL = {"3D": "#222222", "2D calibrated": "#1f77b4", "2D solver": "#d62728"}
#: the validation's pass criteria (README): (key, tolerance, cases it applies to)
CRITERIA = {
    "M0 (tau >= 4)": 0.05,
    "M1 (y != 0 cases)": 0.10,
    "M2 calibrated": 0.10,
    "near yield": 0.05,
    "away yield": 0.05,
    "dphi peak": 0.05,
    "near Delta-y rms": 0.10,
}


def me(a, axis=0):
    """Mean and standard error over events (NaN-aware)."""
    a = np.asarray(a, dtype=np.float64)
    n = np.sum(np.isfinite(a), axis=axis)
    m = np.nanmean(a, axis=axis)
    s = np.nanstd(a, axis=axis, ddof=1) if a.shape[axis] > 1 else np.zeros_like(m)
    return m, s / np.sqrt(np.maximum(n - 1, 1))


#: the event axis of PythiaGun events: the leading anti-kT jet of the event's fragments
JET_R, JET_ETA_MAX, JET_PT_MIN = 0.4, 1.0, 10.0


def event_axes(stem, refresh=False):
    """Per event of a job: the axis the wake is measured against -> dict of arrays phi, y
    (NaN: no axis, the event is skipped), kind, and the cross-check axis phi_parton,
    y_parton.  A gun job: the gun's direction (gun_phi, gun_y).  A PythiaGun job: the leading
    anti-kT (R = 0.4) jet of the event's fragments (<stem>_hadrons_jet_frag.h5, sample 0, all
    hadrons but neutrinos with pT > 0.2 GeV) at |eta| < 1 with pT > 10 GeV, its rapidity as y;
    the leading parton is the hardest shower initiator.  Cached in <stem>_axes.npz."""
    import h5py
    cache = stem + "_axes.npz"
    with h5py.File(stem + "_surfaces.h5", "r") as f:
        ev = {k: f["events"][k][:] for k in f["events"]}
    n = len(ev["event"])
    if "gun_phi" in ev and "gun_y" in ev:
        return {"phi": ev["gun_phi"][:n], "y": ev["gun_y"][:n], "kind": "gun",
                "phi_parton": ev["gun_phi"][:n], "y_parton": ev["gun_y"][:n],
                "pt": ev.get("gun_pt", np.full(n, np.nan))[:n]}
    if os.path.exists(cache) and not refresh:
        z = np.load(cache)
        if len(z["phi"]) == n:
            return {k: (z[k] if k != "kind" else str(z[k])) for k in z.files}
    import fastjet
    from jetscape.hadrons_h5 import HadronFile
    out = {k: np.full(n, np.nan) for k in ("phi", "y", "pt", "phi_parton", "y_parton",
                                            "pt_parton")}
    jd = fastjet.JetDefinition(fastjet.antikt_algorithm, JET_R)
    with HadronFile(stem + "_hadrons_jet_frag.h5") as hf:
        for e in range(n):
            h = hf.sample_event(e, 0)
            p = np.asarray(h["p"], np.float64).reshape(-1, 4)
            pid = np.abs(np.asarray(h["pid"]))
            keep = ~np.isin(pid, (12, 14, 16)) & (np.hypot(p[:, 1], p[:, 2]) > 0.2)
            parts = [fastjet.PseudoJet(float(q[1]), float(q[2]), float(q[3]), float(q[0]))
                     for q in p[keep]]
            if parts:
                cs = fastjet.ClusterSequence(parts, jd)
                jets = [j for j in fastjet.sorted_by_pt(cs.inclusive_jets(JET_PT_MIN))
                        if abs(j.eta()) < JET_ETA_MAX]
                if jets:
                    j = jets[0]
                    out["phi"][e] = j.phi_std()
                    out["y"][e] = j.rap()
                    out["pt"][e] = j.pt()
            ini = hf.initiators(e) if hf.has_initiators else None
            if ini is not None and len(ini):
                ini = np.asarray(ini)
                pt = np.hypot(ini[:, 3], ini[:, 4])
                k = int(np.argmax(np.where(ini[:, 2] >= 0, pt, -1)))
                E, pz = ini[k, 6], ini[k, 5]
                out["phi_parton"][e] = np.arctan2(ini[k, 4], ini[k, 3])
                out["y_parton"][e] = 0.5 * np.log((E + pz) / (E - pz)) if E > abs(pz) else np.nan
                out["pt_parton"][e] = pt[k]
    np.savez(cache, kind="leading jet (anti-kT R 0.4, |eta| < 1, pT > 10 GeV)", **out)
    out["kind"] = "leading jet"
    return out


def find_cases(out):
    """{case: [stems]} of a make_data.sh output directory (cases with every stage done)."""
    cases = {}
    for surf in sorted(glob.glob(os.path.join(out, "*", "wake_2d_seed*_surfaces.h5"))):
        stem = surf[: -len("_surfaces.h5")]
        if os.path.exists(stem + "_ref3d.h5") and os.path.exists(stem + "_smooth2d.npz"):
            cases.setdefault(os.path.basename(os.path.dirname(stem)), []).append(stem)
    return cases


def pressure():
    return lr.pressure_of()


def fluid_2d(stem, sigma_r):
    """The 2D legs' moments at the stored taus: sums over the plane (events, ntau) and maps
    (events, ntau, nx, ny) of M0, M1, M2 calibrated (M2c), C - bg (C), M2 solver (M2s)."""
    import h5py
    P = pressure()
    with h5py.File(stem + "_surfaces.h5", "r") as f:
        taus = f["fields"].attrs["tau"][:]
        F = {t: f[f"fields/{t}"][:] for t in f["fields"]}
    nx = F["bulk_bg"].shape[2]
    dx = 0.2

    def T(a):
        e, vx, vy = (a[..., c].astype(np.float64) for c in range(3))
        g2 = 1.0 / (1.0 - np.clip(vx * vx + vy * vy, 0, 1 - 1e-12))
        p = P(e)
        return (e + p) * g2 - p

    bg = T(F["bulk_bg"])
    d = {k: (T(F[k]) - bg) * taus[None, :, None, None] for k in F if k != "bulk_bg"}
    maps = {"M0": d["bulk_jet"], "M1": d["bulk_jet_m1p"] - d["bulk_jet_m1m"],
            "M2c": d["bulk_jet_m2"] + sigma_r ** 2 * d["bulk_jet"], "C": d["bulk_jet_m2"]}
    if "bulk_jet_m2s" in d:
        maps["M2s"] = d["bulk_jet_m2s"]
    sums = {k: v.sum(axis=(2, 3)) * dx * dx for k, v in maps.items()}
    return taus, sums, maps, dx, nx


def aggregate(W, ys, pts, dphi, y0):
    """Per event the smooth hadron observables of W (events, y, species, pT, dphi): dN/ddphi
    at |Delta y| < 1 per pT bin (dphi0..3) and dSum pT/ddphi (dphi_pt); dN/dDelta y at
    pT > 0.5 GeV over all, near (|dphi| < pi/2) and away dphi (deta, deta_near, deta_away) on
    the grid "dy"; near-side identified spectra at |Delta y| < 1 (spec_near: events, species,
    pT)."""
    dy = ys[1] - ys[0]
    dpt = pts[1] - pts[0]
    dph = dphi[1] - dphi[0]
    dyg = np.arange(-3.0, 3.0 + 1e-9, dy)
    inner = np.abs(dyg) < 1.0
    near = np.abs(dphi) < np.pi / 2

    def on_dy(v, e):                       # v (y, ...) of event e -> (dyg, ...)
        flat = v.reshape(len(ys), -1)
        out = np.stack([np.interp(dyg, ys - y0[e], flat[:, k], left=np.nan, right=np.nan)
                        for k in range(flat.shape[1])], axis=1)
        return out.reshape((len(dyg),) + v.shape[1:])

    r = {k: [] for k in [f"dphi{j}" for j in range(len(PT_BINS))]
         + ["dphi_pt", "deta", "deta_near", "deta_away", "spec_near"]}
    for e in range(len(W)):
        ch = 2.0 * W[e].sum(axis=1)                              # (y, pT, dphi)
        c_dy = on_dy(ch, e)                                      # (dyg, pT, dphi)
        win = np.nansum(np.where(inner[:, None, None], c_dy, 0), axis=0) * dy    # (pT, dphi)
        for j in range(len(PT_BINS)):
            hi = PT_BINS[j + 1] if j + 1 < len(PT_BINS) else 1e9
            m = (pts >= PT_BINS[j]) & (pts < hi)
            r[f"dphi{j}"].append((win[m] * pts[m][:, None]).sum(0) * dpt)
        r["dphi_pt"].append((win * (pts ** 2)[:, None]).sum(0) * dpt)
        m = pts > 0.5
        base = c_dy[:, m] * pts[m][None, :, None] * dpt          # (dyg, pT, dphi)
        r["deta"].append(base.sum((1, 2)) * dph)
        r["deta_near"].append(base[..., near].sum((1, 2)) * dph)
        r["deta_away"].append(base[..., ~near].sum((1, 2)) * dph)
        sp = on_dy(2.0 * W[e][..., near].sum(-1) * dph, e)      # (dyg, species, pT)
        r["spec_near"].append(np.nansum(np.where(inner[:, None, None], sp, 0), axis=0) * dy)
    out = {k: np.array(v) for k, v in r.items()}
    out["dy"] = dyg
    return out


def load_case(stems, sigma_r=None):
    """Everything of one case (one or more jobs): info, 3D and 2D moments, maps, smooth hadron
    observables per route."""
    import h5py
    from jetscape import wake2d
    sigma_r = wake2d.SIGMA_R_DEFAULT if sigma_r is None else sigma_r
    d = {"stems": stems, "sigma_r": sigma_r, "info": [], "M3": {0: [], 1: [], 2: []},
         "maps3": [], "S2": [], "maps2": [], "W": {r: [] for r in ROUTES}}
    for stem in stems:
        with h5py.File(stem + "_surfaces.h5", "r") as f:
            ev = {k: f["events"][k][:] for k in f["events"]}
            d["moments_legs"] = int(f.attrs.get("wake_2d_moments", 2))
        ax = event_axes(stem)
        d["axis_kind"] = ax["kind"]
        inf = [{k: float(ev[k][j]) for k in ("gun_pt", "eta_c", "eta_var", "n_droplets",
                                              "e_droplets", "pthat") if k in ev}
               for j in range(len(ev["event"]))]
        for j, x in enumerate(inf):
            x.update(gun_phi=float(ax["phi"][j]), gun_y=float(ax["y"][j]),
                     axis_pt=float(ax["pt"][j]), phi_parton=float(ax["phi_parton"][j]),
                     y_parton=float(ax["y_parton"][j]))
        d["info"] += inf
        with h5py.File(stem + "_ref3d.h5", "r") as f:
            d["tau3"] = f["curves/tau"][:]
            for m in range(3):
                d["M3"][m].append(f[f"curves/M{m}"][:])
            d["tau_maps"] = f["maps/tau"][:]
            d["maps3"].append(np.stack([f[f"maps/M{m}"][:] for m in range(3)], axis=2))
            d["W"]["3D"].append(f["smooth/wake"][:])
            d["ys"], d["pts"] = f["smooth/y"][:], f["smooth/pt"][:]
        taus2, s2, maps2, dx, nx = fluid_2d(stem, sigma_r)
        d["taus2"], d["dx"], d["nx"] = taus2, dx, nx
        d["S2"].append(s2)
        d["maps2"].append(maps2)
        z = np.load(stem + "_smooth2d.npz")
        d["dphi"] = z["dphi"]
        for r in ("calibrated", "solver"):
            if f"wake_{r}" in z:
                d["W"][f"2D {r}"].append(z[f"wake_{r}"])
    good = np.array([np.isfinite(x["gun_phi"]) and np.isfinite(x["gun_y"]) for x in d["info"]])
    d["n_skipped"] = int((~good).sum())
    nt = min(x.shape[1] for x in d["M3"][0])
    d["tau3"] = d["tau3"][:nt]
    d["M3"] = {m: np.concatenate([x[:, :nt] for x in v]) for m, v in d["M3"].items()}
    d["maps3"] = np.concatenate(d["maps3"])
    d["S2"] = {k: np.concatenate([s[k] for s in d["S2"]]) for k in d["S2"][0]}
    d["maps2"] = {k: np.concatenate([m[k] for m in d["maps2"]]) for k in d["maps2"][0]}
    # events without an axis (PythiaGun: no leading jet in the acceptance) are left out
    d["M3"] = {m: v[good] for m, v in d["M3"].items()}
    d["maps3"] = d["maps3"][good]
    d["S2"] = {k: v[good] for k, v in d["S2"].items()}
    d["maps2"] = {k: v[good] for k, v in d["maps2"].items()}
    d["info"] = [x for x, g in zip(d["info"], good) if g]
    y0 = np.array([x["gun_y"] for x in d["info"]])
    d["phis"] = np.array([x["gun_phi"] for x in d["info"]])
    d["W"] = {r: np.concatenate(v)[good] for r, v in d["W"].items() if v}
    d["H"] = {r: aggregate(W, d["ys"], d["pts"], d["dphi"], y0) for r, W in d["W"].items()}
    d["n_ev"] = len(d["info"])
    return d


def load_all(cases, sigma_r=None):
    return {c: load_case(s, sigma_r) for c, s in cases.items()}


def moment_ratios(d):
    """2D / 3D of the moments summed over the plane, at the 2D fields' taus: {name: array}.
    M1 is taken with the sign of each event's eta_c, so that events at forward and backward
    rapidity (PythiaGun) add up instead of cancelling; for the gun cases at fixed y (eta_c of
    one sign) the ratio is unchanged."""
    k3 = [int(np.argmin(np.abs(d["tau3"] - t))) for t in d["taus2"]]
    sgn = np.sign([x.get("eta_c", 1.0) for x in d["info"]])[:, None]
    sgn[sgn == 0] = 1.0
    out = {}
    for name, key, m in (("M0", "M0", 0), ("M1", "M1", 1), ("M2 calibrated", "M2c", 2),
                         ("M2 solver", "M2s", 2)):
        if key not in d["S2"]:
            continue
        f = sgn if m == 1 else 1.0
        num = (f * d["S2"][key]).mean(0)
        den = (f * d["M3"][m]).mean(0)[k3]
        out[name] = num / np.where(den != 0, den, np.nan)
    return out


def sigma_r2(d):
    """The sigma_r^2 3D asks for at the maps' taus, (M2_3D - (C - bg)) / M0, in the excess
    and the depletion: {region: array}."""
    out = {}
    for region, sel in (("excess", 1), ("depletion", -1)):
        v = []
        for k, t in enumerate(d["tau_maps"]):
            k2 = int(np.argmin(np.abs(d["taus2"] - t)))
            mask = (sel * d["maps3"][:, k, 0]) > 0
            num = np.where(mask, d["maps3"][:, k, 2] - d["maps2"]["C"][:, k2], 0).sum()
            den = np.where(mask, d["maps3"][:, k, 0], 0).sum()
            v.append(num / den if den else np.nan)
        out[region] = np.array(v)
    return out


def hadron_numbers(d):
    """Per route: near / away yields, Delta y rms (near, away), dphi peak (1 < pT < 2 GeV)."""
    out = {}
    dyg = None
    for r, h in d["H"].items():
        dyg = h["dy"]
        dy = dyg[1] - dyg[0]
        s = np.abs(dyg) < 2.5
        res = {}
        for side in ("near", "away"):
            m, _ = me(h[f"deta_{side}"])
            res[f"{side} yield"] = float(np.nansum(m) * dy)
            tot = np.nansum(m[s])
            res[f"{side} Delta-y rms"] = (float(np.sqrt(np.nansum(m[s] * dyg[s] ** 2) / tot))
                                          if tot != 0 and np.nansum(m[s] * dyg[s] ** 2) / tot > 0
                                          else np.nan)
        m, _ = me(h["dphi1"])
        res["dphi peak"] = float(np.nanmax(m))
        out[r] = res
    return out


def criteria(all_data):
    """The pass / fail table (pandas DataFrame): per case and criterion the 2D / 3D ratio
    (calibrated route; the solver in brackets where it differs) and whether it is within the
    tolerance."""
    import pandas as pd
    rows = []
    for case, d in all_data.items():
        mr = moment_ratios(d)
        hn = hadron_numbers(d)
        late = d["taus2"] >= 3.9
        y_nonzero = abs(np.mean([x["gun_y"] for x in d["info"]])) > 0.1 or "dijet" in case
        y_nonzero = y_nonzero or "pythia" in case       # |y| < 1 per event
        vals = {"M0 (tau >= 4)": np.nanmean(mr["M0"][late]),
                "M1 (y != 0 cases)": np.nanmean(mr["M1"][late]) if y_nonzero else np.nan,
                "M2 calibrated": np.nanmean(mr["M2 calibrated"][late])}
        for k in ("near yield", "away yield", "dphi peak", "near Delta-y rms"):
            vals[k] = hn["2D calibrated"][k] / hn["3D"][k] if hn["3D"][k] else np.nan
        row = {"case": case, "events": d["n_ev"]}
        for k, v in vals.items():
            tol = CRITERIA[k]
            row[k] = (f"{v:.3f} {'pass' if abs(v - 1) <= tol else 'FAIL'}"
                      if np.isfinite(v) else "-")
        if "M2 solver" in mr:
            row["M2 solver (info)"] = f"{np.nanmean(mr['M2 solver'][late]):.3f}"
        rows.append(row)
    return pd.DataFrame(rows).set_index("case")
