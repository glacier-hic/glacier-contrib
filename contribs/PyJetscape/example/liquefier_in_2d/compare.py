#!/usr/bin/env python3
"""
compare.py -- the 2+1D moment legs against their 3D reference: figures and numbers.

    python compare.py [CASE=]OUT/gluon_y0/wake_2d_seed0001 [...] [-o OUT/figs] [--sigma-r 0.2]

Each argument is a run_prod_wake_2d.py job (--write-surfaces --write-fields, --m2 both) whose
ref3d.py output sits next to it (<stem>_ref3d.h5, <stem>_ref3d_hadrons_*.h5).  Jobs of one case
(same gun) are grouped by giving them the same CASE= prefix (default: the job's directory
name).  Per case:

fig1_moments   the eta_s moments of the wake's energy (tau T^{tau tau}, ideal part) about eta_c,
               summed over the plane, against tau: 3D (line) and 2D (points; M0 = A - bg, M1 =
               B+ - B-, M2 = (C - bg) + sigma_r^2 M0 calibrated, C_s - bg with the solver), and
               below the sigma_r^2 the 3D M2 asks for, (M2_3D - (C - bg)) / M0, in the excess and
               the depletion
fig2_maps      the moments per transverse cell at tau = 4 fm/c, rotated to the parton along +x
               (the axis: the gun's direction; PythiaGun: the leading jet, results.event_axes)
               and averaged: 3D, 2D, 2D - 3D
fig3_dphi      the wake's direct charged hadrons (2 x (pi+ + K+ + p), smooth Cooper-Frye of jet
               minus background: no sampling noise) against dphi to the parton at |y - y_gun| < 1,
               per pT bin, and dSum pT/ddphi: 3D, 2D calibrated, 2D solver; below 2D - 3D
fig4_deta      the same against Delta y = y - y_gun (pT > 0.5 GeV): all dphi, near side
               (|dphi| < pi/2), away side
fig5_spectra   identified direct wake hadrons on the near side against pT, and 2D / 3D
fig6_sampled   sampled charged hadrons (iSS with decays): the cross-check, as noisy as its
               statistics
fig7_summary   all cases: the 2D / 3D ratios of the moments, yields and widths, the sigma_r^2 3D asks
               for
summary.json   per case: the moments' 2D / 3D ratios at tau = 2, 4, 8, the calibrated sigma_r^2,
               the hadrons' near- and away-side yields and Delta-eta widths

Errors: the standard error over events (each event's oversamples averaged first).  Model results,
not vetted.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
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
DPHI_EDGES = np.linspace(-np.pi, np.pi, 25) + np.pi / 24       # pi/12 bins, one centred on 0
DETA_EDGES = np.linspace(-3.0, 3.0, 25)
COL = {"3D": "#222222", "2D calibrated": "#1f77b4", "2D solver": "#d62728"}
TAUS = (2.0, 4.0, 8.0)


def wrap(dphi):
    return (dphi + np.pi - np.pi / 24) % (2 * np.pi) - np.pi + np.pi / 24


def charged_mask(pid):
    from jetscape.hadrons_h5 import CHARGED
    return np.isin(np.abs(pid), CHARGED)


def kin(p):
    p = np.asarray(p, np.float64).reshape(-1, 4)
    pt = np.hypot(p[:, 1], p[:, 2])
    pabs = np.sqrt(pt ** 2 + p[:, 3] ** 2)
    eta = 0.5 * np.log(np.clip(pabs + p[:, 3], 1e-300, None) / np.clip(pabs - p[:, 3], 1e-300, None))
    return pt, eta, np.arctan2(p[:, 2], p[:, 1])


class Hists:
    """Per event: dN/ddphi per pT bin (|deta| < 1), dSum pT/ddphi, dN/ddeta (all, near, away)."""

    def __init__(self):
        self.rows = []

    def add(self, pid, p, w, phi0, y0, n_samples):
        m = charged_mask(pid)
        pt, eta, phi = kin(p)
        pt, eta, phi, w = pt[m], eta[m], phi[m], np.asarray(w, np.float64)[m]
        dphi, deta = wrap(phi - phi0), eta - y0
        dw = np.diff(DPHI_EDGES)
        de = np.diff(DETA_EDGES)
        inn = np.abs(deta) < 1.0
        row = {}
        for j in range(len(PT_BINS)):
            lo = PT_BINS[j]
            hi = PT_BINS[j + 1] if j + 1 < len(PT_BINS) else 1e9
            s = inn & (pt >= lo) & (pt < hi)
            row[f"dphi{j}"] = np.histogram(dphi[s], DPHI_EDGES, weights=w[s])[0] / dw
        row["dphi_pt"] = np.histogram(dphi[inn], DPHI_EDGES, weights=(w * pt)[inn])[0] / dw
        near = np.abs(dphi) < np.pi / 2
        for name, s in (("deta", pt > 0.5), ("deta_near", (pt > 0.5) & near),
                        ("deta_away", (pt > 0.5) & ~near)):
            row[name] = np.histogram(deta[s], DETA_EDGES, weights=w[s])[0] / de
        self.rows.append({k: v / n_samples for k, v in row.items()})

    def mean_err(self, key):
        a = np.array([r[key] for r in self.rows])
        return a.mean(0), a.std(0, ddof=1) / np.sqrt(max(len(a) - 1, 1)) if len(a) > 1 else 0 * a[0]


def hadrons_3d(stem, info, H):
    from jetscape.hadrons_h5 import HadronFile
    fj = HadronFile(stem + "_ref3d_hadrons_bulk_jet.h5")
    fb = HadronFile(stem + "_ref3d_hadrons_bulk_bg.h5")
    for e in [int(u) for u in fj.units["unit"]]:
        ns = fj.n_samples(e)
        pid, p, w = [], [], []
        for k in range(ns):
            j, b = fj.sample_event(e, k), fb.sample_event(e, k)
            pid += [j["pid"], b["pid"]]
            p += [j["p"], b["p"]]
            w += [np.ones(len(j["pid"])), -np.ones(len(b["pid"]))]
        if not np.isfinite(info[e]["gun_phi"]):
            continue                                    # no event axis
        H.add(np.concatenate(pid), np.concatenate(p), np.concatenate(w),
              info[e]["gun_phi"], info[e]["gun_y"], ns)
    fj.close()
    fb.close()


def hadrons_2d(stem, m2, sigma_r, H, axes):
    from jetscape.wake2d import Wake2D
    with Wake2D(stem, sigma_r=sigma_r, m2=m2) as w:
        for e in w.events():
            if not np.isfinite(axes["phi"][e]):
                continue                                # no event axis
            ns = w.n_samples(e)
            pid, p, wt = [], [], []
            for k in range(ns):
                ev = w.event(e, k)["wake"]
                pid.append(ev["pid"])
                p.append(ev["p"])
                wt.append(ev["weight"])
            H.add(np.concatenate(pid), np.concatenate(p), np.concatenate(wt),
                  float(axes["phi"][e]), float(axes["y"][e]), ns)


def fluid_2d(stem, sigma_r):
    """Per event, at the fields' taus: the 2D moments summed over the plane, and the maps."""
    import h5py
    pressure = lr.pressure_of()
    with h5py.File(stem + "_surfaces.h5", "r") as f:
        taus = f["fields"].attrs["tau"][:]
        F = {t: f[f"fields/{t}"][:] for t in f["fields"]}
        grid_attrs = dict(f.attrs)
    # MUSIC's grid: cell centres -size/2 + i d (the 2D XML's +-15 fm in 0.2)
    nx = F["bulk_bg"].shape[2]
    dx = 0.2 if "x_step" not in grid_attrs else float(grid_attrs["x_step"])

    def T(a):
        e, vx, vy = (a[..., c].astype(np.float64) for c in range(3))
        g2 = 1.0 / (1.0 - np.clip(vx * vx + vy * vy, 0, 1 - 1e-12))
        p = pressure(e)
        return (e + p) * g2 - p

    bg = T(F["bulk_bg"])
    d = {k: (T(F[k]) - bg) * taus[None, :, None, None] for k in F if k != "bulk_bg"}
    maps = {"M0": d["bulk_jet"], "M1": d["bulk_jet_m1p"] - d["bulk_jet_m1m"],
            "M2c": d["bulk_jet_m2"] + sigma_r ** 2 * d["bulk_jet"], "C": d["bulk_jet_m2"]}
    if "bulk_jet_m2s" in d:
        maps["M2s"] = d["bulk_jet_m2s"]
    sums = {k: v.sum(axis=(2, 3)) * dx * dx for k, v in maps.items()}
    return taus, sums, maps, dx, nx


def rotate(maps, phis):
    """Each event's maps (events, ..., nx, ny), indexed [ix, iy] on a grid centred on the
    origin (the gun's vertex), rotated so that the parton (at phi) points along +x."""
    from scipy.ndimage import map_coordinates
    maps = np.asarray(maps, np.float64)
    nx, ny = maps.shape[-2:]
    ix = np.arange(nx) - 0.5 * (nx - 1)
    iy = np.arange(ny) - 0.5 * (ny - 1)
    X, Y = np.meshgrid(ix, iy, indexing="ij")
    out = np.empty_like(maps)
    for i, phi in enumerate(phis):
        c, s = np.cos(phi), np.sin(phi)
        sx = X * c - Y * s + 0.5 * (nx - 1)          # the source cell of target (x', y')
        sy = X * s + Y * c + 0.5 * (ny - 1)
        flat = maps[i].reshape(-1, nx, ny)
        res = np.array([map_coordinates(m, [sx, sy], order=1, mode="constant") for m in flat])
        out[i] = res.reshape(maps[i].shape)
    return out


def fig7_summary(summary, out, plt):
    """Across the cases: the 2D / 3D ratios of the fluid moments (tau = 4 and 8 fm/c), the
    near- and away-side hadron yields and Delta y widths, and the sigma_r^2 3D asks for."""
    cases = [c for c in summary if isinstance(summary[c], dict) and "events" in summary[c]]
    if not cases:
        return
    x = np.arange(len(cases))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    marks = {"2D calibrated": "o", "2D solver": "s"}
    for k, (key, lab, it) in enumerate((("M0_2D calibrated", "M0", None),
                                        ("M2_2D calibrated", "M2 calibrated", None),
                                        ("M2_2D solver", "M2 solver", None))):
        for jt, (tau_i, ls) in enumerate(((1, "-"), (2, ":"))):
            v = [summary[c]["moments_2d_over_3d"].get(key, [np.nan] * 3)[tau_i] for c in cases]
            ax[0].plot(x + 0.08 * (k - 1), v, marker="os^"[k], ls=ls, lw=0.8,
                       label=f"{lab}, tau = {(4, 8)[jt]} fm/c")
    ax[0].axhline(1, color="#999", lw=0.7)
    ax[0].set_ylabel("2D / 3D")
    ax[0].set_title("fluid moments (sum over the plane)", fontsize=9)
    for route, mk in marks.items():
        for key, lab, ls in (("near_yield", "near yield", "-"), ("away_yield", "away yield", "--"),
                             ("near_dy_rms", "near Delta y rms", ":"),
                             ("away_dy_rms", "away Delta y rms", "-.")):
            v = [(summary[c][key].get(route) or np.nan) / (summary[c][key].get("3D") or np.nan)
                 for c in cases]
            ax[1].plot(x, v, marker=mk, ls=ls, lw=0.8, label=f"{lab} ({route})")
    ax[1].axhline(1, color="#999", lw=0.7)
    ax[1].set_ylim(0, 2.5)                          # (two separated wakes go far beyond)
    ax[1].set_ylabel("2D / 3D")
    ax[1].set_title("hadrons (smooth Cooper-Frye, direct charged, pT > 0.5 GeV)", fontsize=9)
    for region, mk in (("excess", "o"), ("depletion", "v")):
        for jt, ls in ((1, "-"), (2, ":")):
            v = [summary[c]["sigma_r2_from_3d"][region][jt] for c in cases]
            ax[2].plot(x, v, marker=mk, ls=ls, lw=0.8, label=f"{region}, tau = {(2, 4, 8)[jt]} fm/c")
    ax[2].axhline(summary["sigma_r"] ** 2, color="#1f77b4", ls="--", lw=0.8,
                  label=f"used: {summary['sigma_r']:g}^2")
    ax[2].set_ylabel("sigma_r^2")
    ax[2].set_title("the hydro's spreading 3D asks for: (M2_3D - (C - bg)) / M0", fontsize=9)
    for a_ in ax:
        a_.set_xticks(x)
        a_.set_xticklabels(cases, rotation=35, ha="right", fontsize=7.5)
        a_.legend(fontsize=6)
    fig.suptitle("The 2D moment legs against their 3D reference, all cases (Au+Au 200 GeV 0-10 %)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig7_summary.png"), dpi=130)
    plt.close(fig)


def main(argv=None):
    import h5py
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("items", nargs="+", help="[CASE=]STEM ...")
    p.add_argument("-o", "--out", default=None)
    p.add_argument("--sigma-r", type=float, default=None, dest="sigma_r",
                   help="the calibrated route's sigma_r (default jetscape.wake2d's)")
    a, extra = p.parse_known_args(argv)
    from jetscape import wake2d
    sigma_r = wake2d.SIGMA_R_DEFAULT if a.sigma_r is None else a.sigma_r
    # cases: NAME=STEM (repeat the name to group jobs); a plain stem is its own case,
    # named by its directory
    cases = {}
    for item in list(a.items) + extra:
        name, _, stem = item.rpartition("=")
        name = name or os.path.basename(os.path.dirname(os.path.abspath(stem)))
        cases.setdefault(name, []).append(stem)
    items = [s_ for v in cases.values() for s_ in v]
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(items[-1])), "figs")
    os.makedirs(out, exist_ok=True)
    summary = {"sigma_r": sigma_r}
    for case, stems in cases.items():
        print(f"compare: case {case}: {len(stems)} job(s)")
        info, c3, m3, mp3, mp2, phis, f2s, sm3, sm2 = [], [], {}, [], [], [], [], [], {}
        H = {"3D": Hists(), "2D calibrated": Hists(), "2D solver": Hists()}
        for stem in stems:
            with h5py.File(stem + "_surfaces.h5", "r") as f:
                ev = {k: f["events"][k][:] for k in f["events"]}
            import results
            axes = results.event_axes(stem)          # gun direction or leading jet
            inf = [{"gun_phi": float(axes["phi"][j]), "gun_y": float(axes["y"][j]),
                    **{k: float(ev[k][j]) for k in ("eta_c", "eta_var") if k in ev}}
                   for j in range(len(ev["event"]))]
            with h5py.File(stem + "_ref3d.h5", "r") as f:
                tau3 = f["curves/tau"][:]
                for m in range(3):
                    m3.setdefault(m, []).append(f[f"curves/M{m}"][:])
                mt = f["maps/tau"][:]
                mp3.append(np.stack([f[f"maps/M{m}"][:] for m in range(3)], axis=2))
                sm3.append(f["smooth/wake"][:])
                ys = f["smooth/y"][:]
                pts = f["smooth/pt"][:]
            taus2, s2, maps2, dx, nx = fluid_2d(stem, sigma_r)
            f2s.append(s2)
            mp2.append(maps2)
            phis += [x["gun_phi"] for x in inf]
            info += inf
            hadrons_3d(stem, {j: x for j, x in enumerate(inf)}, H["3D"])
            hadrons_2d(stem, "calibrated", sigma_r, H["2D calibrated"], axes)
            try:
                hadrons_2d(stem, "solver", sigma_r, H["2D solver"], axes)
            except (FileNotFoundError, ValueError):
                H.pop("2D solver", None)
            # the noise-free 2D fold, both routes (smooth2d.py), on the 3D output's grids
            npz = f"{stem}_smooth2d.npz"
            if not os.path.exists(npz):
                import smooth2d
                smooth2d.main([stem, "--sigma-r", str(sigma_r),
                               f"--y-range={ys[0]:g},{ys[-1]:g}", "--dy", f"{ys[1] - ys[0]:g}"])
            z = np.load(npz)
            for route in ("calibrated", "solver"):
                if f"wake_{route}" in z:
                    sm2.setdefault(route, []).append(z[f"wake_{route}"])
            dphi_grid = z["dphi"]
        M3 = {m: np.concatenate(v) for m, v in m3.items()}
        S2 = {k: np.concatenate([s[k] for s in f2s]) for k in f2s[0]}
        n_ev = len(info)

        # ── fig1: moments against tau ────────────────────────────────────────────
        fig, ax = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True)
        cs = {}
        for j, (m, lab) in enumerate(((0, "M0"), (1, "M1"), (2, "M2"))):
            ntau = min(x.shape[1] for x in m3[m])
            v = np.concatenate([x[:, :ntau] for x in m3[m]])
            mean, err = v.mean(0), v.std(0, ddof=1) / np.sqrt(max(n_ev - 1, 1))
            ax[0, j].plot(tau3[:ntau], mean, color=COL["3D"], label="3D")
            ax[0, j].fill_between(tau3[:ntau], mean - err, mean + err, color=COL["3D"], alpha=0.2)
            keys = {0: [("M0", "2D calibrated")], 1: [("M1", "2D calibrated")],
                    2: [("M2c", "2D calibrated")] + ([("M2s", "2D solver")] if "M2s" in S2 else [])}[m]
            for key, route in keys:
                v2 = S2[key]
                ax[0, j].errorbar(taus2, v2.mean(0), yerr=v2.std(0, ddof=1) / np.sqrt(max(n_ev - 1, 1)),
                                  fmt="o", color=COL[route], label=route + (" (M0, M1 exact)" if m < 2 else ""))
                k3 = [int(np.argmin(np.abs(tau3 - t))) for t in taus2]
                cs[f"{lab}_{route}"] = [float(v2[:, i].mean() / v.mean(0)[k]) for i, k in enumerate(k3)]
            ax[0, j].set_title(f"{lab}: sum over the plane of the eta_s moment of tau T^tautau", fontsize=8)
            ax[0, j].set_ylabel(f"{lab} [GeV]", fontsize=8)
            ax[0, j].axhline(0, color="#999", lw=0.7)
        ax[0, 0].legend(fontsize=7)
        # the calibrated sigma_r^2 from 3D, excess and depletion (maps at the stored taus)
        MP3 = np.concatenate(mp3)                     # (events, taus, 3, nx, ny)
        C2 = np.concatenate([x["C"] for x in mp2])    # (events, taus, nx, ny)
        M02 = np.concatenate([x["M0"] for x in mp2])
        sig = {}
        for region, sel in (("excess", 1), ("depletion", -1)):
            vals = []
            for k, t in enumerate(mt):
                k2 = int(np.argmin(np.abs(taus2 - t)))
                mask = (sel * MP3[:, k, 0]) > 0
                num = np.where(mask, MP3[:, k, 2] - C2[:, k2], 0).sum()
                den = np.where(mask, MP3[:, k, 0], 0).sum()
                vals.append(num / den if den else np.nan)
            sig[region] = vals
            ax[1, 0].plot(mt, vals, "o-", label=region)
        ax[1, 0].axhline(sigma_r ** 2, color=COL["2D calibrated"], ls="--", lw=0.8,
                         label=f"sigma_r^2 used ({sigma_r:g}^2)")
        ax[1, 0].set_title("sigma_r^2 the 3D M2 asks for: (M2_3D - (C - bg)) / M0", fontsize=8)
        ax[1, 0].legend(fontsize=7)
        for j in (1, 2):
            ax[1, j].axis("off")
        txt = "2D / 3D at tau = " + ", ".join(f"{t:g}" for t in taus2) + "\n" + "\n".join(
            f"{k}: " + ", ".join(f"{x:.3f}" for x in v) for k, v in cs.items())
        ax[1, 1].text(0, 1, txt, va="top", fontsize=8, family="monospace")
        for x in ax[1]:
            x.set_xlabel("tau [fm/c]")
        fig.suptitle(f"{case}: eta_s moments of the wake about eta_c, 2D legs against 3D "
                     f"({n_ev} events)", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"{case}_fig1_moments.png"), dpi=130)
        plt.close(fig)

        # ── fig2: maps at tau = 4 ───────────────────────────────────────────────
        k3 = int(np.argmin(np.abs(mt - 4.0)))
        k2 = int(np.argmin(np.abs(taus2 - 4.0)))
        good = np.array([np.isfinite(x["gun_phi"]) for x in info])    # events with an axis
        n_h = int(good.sum())               # the events in the axis-dependent figures
        jet_axis = "leading" in str(axes["kind"])
        ax_name, y_name = ("the leading jet", "y_jet") if jet_axis else ("the parton", "y_gun")
        skipped = f", {n_ev - n_h} without a jet left out" if n_h < n_ev else ""
        phis_g = np.asarray(phis)[good]
        r3 = rotate(MP3[good][:, k3], phis_g).mean(0)                     # (3, nx, ny)
        twod = {"M0": M02[:, k2], "M1": np.concatenate([x["M1"] for x in mp2])[:, k2],
                "M2 solver": (np.concatenate([x["M2s"] for x in mp2])[:, k2]
                              if "M2s" in mp2[0] else None),
                "M2 calibrated": np.concatenate([x["M2c"] for x in mp2])[:, k2]}
        rows = [("M0", 0, "M0"), ("M1", 1, "M1"), ("M2 calibrated", 2, "M2 calibrated")]
        if twod["M2 solver"] is not None:
            rows.append(("M2 solver", 2, "M2 solver"))
        ext = 0.5 * nx * dx
        fig, ax = plt.subplots(len(rows), 3, figsize=(11, 3.2 * len(rows)))
        win = slice(int(nx / 2 - 6 / dx), int(nx / 2 + 6 / dx))
        for r, (lab, m, key) in enumerate(rows):
            r2 = rotate(twod[key][good], phis_g).mean(0)
            v3 = r3[m]
            lim = np.abs(v3[win, win]).max() or 1.0
            for c, (img, t) in enumerate(((v3, "3D"), (r2, "2D " + key), (r2 - v3, "2D - 3D"))):
                im = ax[r, c].imshow(img[win, win].T, origin="lower", cmap="RdBu_r", vmin=-lim,
                                     vmax=lim, extent=(-6, 6, -6, 6))
                ax[r, c].set_title(f"{lab}: {t}", fontsize=8)
                plt.colorbar(im, ax=ax[r, c], fraction=0.046)
        fig.suptitle(f"{case}: moments per cell at tau = {mt[k3]:g} fm/c [GeV/fm^2], {ax_name[4:]} along "
                     f"+x, mean of {n_h} events{skipped} (ext +-{ext:g} fm grid, +-6 fm shown)", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"{case}_fig2_maps.png"), dpi=120)
        plt.close(fig)

        # ── fig3-5: hadrons without sampling noise (smooth Cooper-Frye) ──────────
        # "charged" = 2 (pi+ + K+ + p): the direct hadrons and their antiparticles
        W = {"3D": np.concatenate(sm3)[good]}
        for r, v in sm2.items():
            W[f"2D {r}"] = np.concatenate(v)[good]
        y0 = np.array([x["gun_y"] for x in info])[good]
        dy = ys[1] - ys[0]
        dpt = pts[1] - pts[0]
        dph = dphi_grid[1] - dphi_grid[0]
        dyg = np.arange(-3.0, 3.0 + 1e-9, dy)                  # common Delta-y grid

        def per_dy(Wr, fn):
            """fn(W_event (y, species, pT, dphi)) -> (y, ...) per event, on the Delta-y grid"""
            out_ = []
            for e in range(len(Wr)):
                v = fn(Wr[e])
                yy = ys - y0[e]
                out_.append(np.stack([np.interp(dyg, yy, v[:, k], left=np.nan, right=np.nan)
                                      for k in range(v.shape[1])], axis=1)
                            if v.ndim == 2 else np.interp(dyg, yy, v, left=np.nan, right=np.nan))
            return np.array(out_)

        def charged(w):                                         # (y, pT, dphi)
            return 2.0 * w.sum(axis=1)

        def ptbin(lo, hi):
            m = (pts >= lo) & (pts < hi)
            return m

        res = {}
        for lab, Wr in W.items():
            r = {}
            for j in range(len(PT_BINS)):
                lo = PT_BINS[j]
                hi = PT_BINS[j + 1] if j + 1 < len(PT_BINS) else 1e9
                m = ptbin(lo, hi)
                # dN/ddphi at |Delta y| < 1: sum over y and pT bin of dN/(dy pT dpT dphi) pT dpT dy
                v = per_dy(Wr, lambda w, m=m: (charged(w)[:, m, :] * pts[m][None, :, None]).sum(1) * dpt)
                r[f"dphi{j}"] = np.nansum(np.where(np.abs(dyg)[None, :, None] < 1, v, 0), axis=1) * dy
            v = per_dy(Wr, lambda w: (charged(w) * (pts ** 2)[None, :, None]).sum(1) * dpt)
            r["dphi_pt"] = np.nansum(np.where(np.abs(dyg)[None, :, None] < 1, v, 0), axis=1) * dy
            m = pts > 0.5
            near = np.abs(dphi_grid) < np.pi / 2
            for name, sel in (("deta", np.ones_like(near)), ("deta_near", near),
                              ("deta_away", ~near)):
                r[name] = per_dy(Wr, lambda w, sel=sel: (charged(w)[:, m][:, :, sel]
                                                         * pts[m][None, :, None]).sum((1, 2))
                                 * dpt * dph)
            # identified pT spectra, near side, |Delta y| < 1 (per species, x 2 for antiparticles)
            r["spec_near"] = np.array([
                np.nansum(np.where(np.abs(dyg)[:, None] < 1,
                                   per_dy(Wr[e:e + 1], lambda w, k=k: 2.0 * w[:, k][:, :, near].sum(-1)
                                          * dph)[0], 0), axis=0) * dy
                for e in range(len(Wr)) for k in range(len(SPECIES_NAMES))]).reshape(
                    len(Wr), len(SPECIES_NAMES), len(pts))
            res[lab] = r

        def me(a):
            a = np.asarray(a)
            return np.nanmean(a, 0), (np.nanstd(a, 0, ddof=1) / np.sqrt(max(len(a) - 1, 1))
                                      if len(a) > 1 else 0 * a[0])

        colr = {"3D": COL["3D"], "2D calibrated": COL["2D calibrated"], "2D solver": COL["2D solver"]}
        keys = [f"dphi{j}" for j in range(len(PT_BINS))] + ["dphi_pt"]
        titles = [(f"{PT_BINS[j]:g} < pT < {PT_BINS[j + 1]:g} GeV: dN/ddphi" if j + 1 < len(PT_BINS)
                   else f"pT > {PT_BINS[j]:g} GeV: dN/ddphi")
                  for j in range(len(PT_BINS))] + ["all pT: dSum pT/ddphi [GeV]"]
        for fig_name, ks, ts, x, xl, note in (
                ("fig3_dphi", keys, titles, dphi_grid, f"dphi to {ax_name}", f"|y - {y_name}| < 1"),
                ("fig4_deta", ["deta", "deta_near", "deta_away"],
                 ["pT > 0.5 GeV, all dphi", "near side |dphi| < pi/2", "away side |dphi| > pi/2"],
                 dyg, f"Delta y = y - {y_name}", "pT > 0.5 GeV")):
            fig, ax = plt.subplots(2, len(ks), figsize=(3.2 * len(ks), 5.6), sharex="col",
                                   gridspec_kw=dict(height_ratios=(2, 1.2)))
            for j, k in enumerate(ks):
                m3d, e3d = me(res["3D"][k])
                for lab in res:
                    m_, e_ = me(res[lab][k])
                    ax[0, j].errorbar(x, m_, yerr=e_, fmt="o-", ms=2.5, lw=1.0, color=colr[lab],
                                      label=lab, capsize=0)
                    if lab != "3D":
                        ax[1, j].step(x, m_ - m3d, where="mid", color=colr[lab], lw=1.0)
                        ax[1, j].fill_between(x, m_ - m3d - e_, m_ - m3d + e_, step="mid",
                                              color=colr[lab], alpha=0.3)
                ax[0, j].set_title(ts[j], fontsize=8)
                for r_ in (0, 1):
                    ax[r_, j].axhline(0, color="#999", lw=0.7)
                ax[1, j].set_xlabel(xl, fontsize=8)
                ax[1, j].set_ylabel("2D - 3D", fontsize=8)
            ax[0, 0].set_ylabel("(1/N_ev) dN/dx, direct charged (2 x (pi+ + K+ + p))", fontsize=7.5)
            ax[0, 0].legend(fontsize=7)
            fig.suptitle(f"{case}: the wake's direct hadrons without sampling noise (smooth Cooper-Frye, "
                         f"jet - background), {note}: 3D reference against the 2D rebuild "
                         f"({n_h} events{skipped}, errors over events)", fontsize=9)
            fig.tight_layout()
            fig.savefig(os.path.join(out, f"{case}_{fig_name}.png"), dpi=130)
            plt.close(fig)

        fig, ax = plt.subplots(2, len(SPECIES_NAMES), figsize=(4 * len(SPECIES_NAMES), 6),
                               sharex=True, gridspec_kw=dict(height_ratios=(2, 1.2)))
        for k, sp in enumerate(SPECIES_NAMES):
            m3d, _ = me(res["3D"]["spec_near"][:, k])
            for lab in res:
                m_, e_ = me(res[lab]["spec_near"][:, k])
                ax[0, k].plot(pts, m_, color=colr[lab], label=lab)
                if lab != "3D":
                    ax[1, k].plot(pts, np.where(np.abs(m3d) > 0, m_ / m3d, np.nan), color=colr[lab])
            ax[0, k].set_title(f"{sp} (+ antiparticle), near side, |y - {y_name}| < 1", fontsize=8)
            ax[0, k].set_yscale("symlog", linthresh=1e-4)
            ax[1, k].set_ylim(0, 2)
            ax[1, k].axhline(1, color="#999", lw=0.7)
            ax[1, k].set_xlabel("pT [GeV]")
            ax[1, k].set_ylabel("2D / 3D", fontsize=8)
        ax[0, 0].set_ylabel("dN/(pT dpT) [GeV^-2]", fontsize=8)
        ax[0, 0].legend(fontsize=7)
        fig.suptitle(f"{case}: identified direct wake hadrons, smooth Cooper-Frye ({n_h} events)",
                     fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"{case}_fig5_spectra.png"), dpi=130)
        plt.close(fig)

        # ── fig6: sampled hadrons (iSS, decays), the cross-check ─────────────────
        c = 0.5 * (DPHI_EDGES[1:] + DPHI_EDGES[:-1])
        ce = 0.5 * (DETA_EDGES[1:] + DETA_EDGES[:-1])
        fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
        for lab, h in H.items():
            for j, (k, x, t) in enumerate((("dphi1", c, "1 < pT < 2 GeV, |deta| < 1"),
                                           ("dphi_pt", c, "dSum pT/ddphi, |deta| < 1"),
                                           ("deta_near", ce, "near side, pT > 0.5"),
                                           ("deta_away", ce, "away side, pT > 0.5"))):
                m_, e_ = h.mean_err(k)
                ax[j].errorbar(x, m_, yerr=e_, fmt="o-", ms=2, lw=0.9, color=colr[lab], label=lab)
                ax[j].set_title(t, fontsize=8)
                ax[j].axhline(0, color="#999", lw=0.7)
        ax[0].legend(fontsize=7)
        fig.suptitle(f"{case}: sampled charged hadrons (iSS with decays, jet - background, "
                     f"{n_h} events): the cross-check, noisy at these statistics", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"{case}_fig6_sampled.png"), dpi=120)
        plt.close(fig)

        def rms(lab, key):
            m_, _ = me(res[lab][key])
            s_ = np.isfinite(m_) & (np.abs(dyg) < 2.5)
            tot = np.sum(m_[s_])                      # (the depletion: negative)
            return float(np.sqrt(np.sum(m_[s_] * dyg[s_] ** 2) / tot)) if tot != 0 else None

        summary[case] = {
            "events": n_ev, "events_with_axis": n_h, "moments_2d_over_3d": cs, "sigma_r2_from_3d": sig,
            "near_yield": {lab: float(np.nansum(me(res[lab]["deta_near"])[0]) * dy) for lab in res},
            "away_yield": {lab: float(np.nansum(me(res[lab]["deta_away"])[0]) * dy) for lab in res},
            "near_dy_rms": {lab: rms(lab, "deta_near") for lab in res},
            "away_dy_rms": {lab: rms(lab, "deta_away") for lab in res}}
        print(json.dumps(summary[case], indent=1))
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    fig7_summary(summary, out, plt)
    print(f"compare: -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
