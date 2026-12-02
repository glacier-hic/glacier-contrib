#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/return_job.py

Phases 3-4 of the thermal return for one job (seed): from the job's stored surfaces (<stem>_particlize.h5 of an
R2 run, --reuse-particlize) and its medium export (<stem>_hybrid_medium.h5), per event and fragmentation sample the
hadrons removed from the surface for
  partners: the thermal partons Hybrid's positive pass used (string and recombination partners; kind 3, its
            recombination extra partons, with them)                                    -> status -841
  holes:    LBT's holes, at the surface position Hybrid free-streams them to            -> status -842
with jetscape.thermal_return (block kernel, cap, one iSS call per source, Hybrid's Pythia decays). Writes
<stem>_return.npz: per (unit, sample) the removed hadrons of each source (n_return samples each, weight 1/n_return),
the requested / planned / removed energies, the leftover four-momentum, and the partners' momentum in their cell's
rest frame along the jet (the rest-frame bias).

    python return_job.py R2_DIR/OO_isr_seedS_particlize.h5 [--n-return 1] [--cs2 0.2] [--out OUT.npz]
Model code, not vetted.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import surface_thinning as S  # noqa: E402  (rp: config paths)


def setup_iss(workdir, music_input, n_samples, block):
    from jetscape import hadronizer as hz
    from jetscape import pyjetscape_core as core
    root = ET.parse(os.path.join(S.rp.CONFIG, "hadronize.xml")).getroot()
    hz.configure_hadronize_xml(root, xscape=S.rp.XSCAPE, seed=1, n_events=1, oversample=n_samples,
                               keep_primaries=n_samples, correlated=True, correlated_block=block)
    ET.ElementTree(root).write(os.path.join(workdir, "job.xml"))
    S.rp._absolute_parent_paths(S.rp.MAIN_XML, os.path.join(workdir, "jetscape_main.xml"), S.rp.BUILD)
    with open(os.path.join(workdir, "music_input"), "w") as fh:
        fh.write(music_input)
    os.chdir(workdir)
    js = core.JetScapePerEvent()
    js.SetXMLMainFileName("jetscape_main.xml")
    js.SetXMLUserFileName("job.xml")
    js.Init()
    iss = core.create_module("iSS")
    iss.Init()
    return core, iss, js


def leading_jet_axis(partons):
    """Unit 3-vector of the leading anti-kT R = 0.4 jet of the positive partons (None without one)."""
    sys.path.insert(0, str(HERE.parent / "hadronization"))
    from string_cone_diag import jets_of
    jets = jets_of(partons)
    if not len(jets):
        return None
    pt, eta, phi = jets[np.argmax(jets[:, 0])]
    v = np.array([np.cos(phi), np.sin(phi), np.sinh(eta)])
    return v / np.linalg.norm(v)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("particlize", help="<stem>_particlize.h5 of an R2 run (surfaces); the medium export next to it")
    ap.add_argument("--n-return", type=int, default=1, dest="n_return", help="return samples per fragmentation sample")
    ap.add_argument("--cs2", type=float, default=0.2, help="holes: c_s^2 for the sound-horizon widening (0: off)")
    ap.add_argument("--cap", type=float, default=0.3)
    ap.add_argument("--width", type=float, default=1.0, help="factor on the kernel widths")
    ap.add_argument("--rest-frame-norm", action="store_true", dest="rest_frame_norm")
    ap.add_argument("--calibrate", action="store_true",
                    help="per-region sampled/lab energy factor from iSS (thermal_return.calibrate_scale) instead of x0.95")
    ap.add_argument("--eta-s-max", type=float, default=0.0, dest="eta_s_max",
                    help="return only partners and holes with |eta_s| below this at their surface position (0: all)")
    ap.add_argument("--soft-seed-as-hole", action="store_true", dest="soft_seed_as_hole",
                    help="T3 check: the soft partons' iSS call takes the holes' seed (identical weights cancel exactly)")
    ap.add_argument("--dipole", action="store_true",
                    help="also the momentum part: per returned or deposited parton a velocity shift du = sign p*/W of its "
                         "kernel region, sampled as extra +844 / -844 hadrons (thermal_return.dipole_field)")
    ap.add_argument("--dipole-width", type=float, default=1.0, dest="dipole_width",
                    help="factor on the kernel widths for the momentum part only (larger: smaller du)")
    ap.add_argument("--share-event-sources", action="store_true", dest="share_event_sources",
                    help="return the holes and the deposited (soft) partons once per event and use those hadrons for "
                         "every fragmentation sample (they are the same partons in every sample; only the partners "
                         "differ): about 1/3 fewer iSS calls with n_frag 2; the samples' medium parts are then fully "
                         "correlated. The holes' and soft partons' lists are checked to be identical across samples")
    ap.add_argument("--fast", action="store_true",
                    help="the validated speed-ups (return_opt_handover): E_REF 0.02 importance thinning, FAST_BLOCKS, "
                         "KERNEL_CACHE, BATCH; the thinning generator reseeded from each (event, sample) return seed, "
                         "so a rerun reproduces the file")
    ap.add_argument("--sources", default="partner,hole,soft",
                    help="comma list of the sources to return (partner, hole, soft); e.g. partner: only the partners, "
                         "the others left out of the kernel, the stats and the leftover (combine_returns.py; RTX local)")
    ap.add_argument("--seed", type=int, default=841)
    ap.add_argument("--max-units", type=int, default=0, dest="max_units")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    srcs = set(a.sources.split(","))
    if not srcs <= {"partner", "hole", "soft"}:
        sys.exit(f"return_job.py: --sources {a.sources}: only partner, hole, soft")
    if a.out:
        a.out = os.path.abspath(a.out)       # setup_iss changes the working directory
    import h5py
    import hdf5plugin  # noqa: F401
    from jetscape import thermal_return as TR
    if a.fast:
        TR.E_REF, TR.FAST_BLOCKS, TR.KERNEL_CACHE, TR.BATCH = 0.02, True, {}, True
    from jetscape.particlize_h5 import ParticlizeFile
    src = os.path.abspath(a.particlize)
    stem = src.replace("_particlize.h5", "")
    pf = ParticlizeFile(src)
    with h5py.File(stem + "_hybrid_medium.h5") as f:
        th = f["thermal"][:]
        ho = f["holes"][:]
        so = f["soft"][:] if "soft" in f else np.zeros((0, 20))   # T3 (<deposit_soft_ecut>)
    with h5py.File(stem + "_hadrons_jet_frag.h5") as f:
        n_units = int(f.attrs["nunits_written"])
        po = f["partons/offsets"][: n_units + 1]
        par = f["partons/data"][: po[-1]]
    ev_bg = np.asarray(pf.events("bg_unit"))
    ks = TR.KernelSettings(cap=a.cap, cs2=a.cs2, rest_frame_norm=a.rest_frame_norm,
                           sigma_t=1.0 * a.width, sigma_eta_fm=1.0 * a.width, sigma_tau=0.5 * a.width)
    work = tempfile.mkdtemp(prefix="ret_")
    core, iss, js = setup_iss(work, pf.music_input(), a.n_return, ",".join(map(str, ks.block)))
    dec = TR.PythiaDecayer()
    eta_cell = TR.eta_cell_from_music(pf.music_input())
    cs = np.sqrt(a.cs2) if a.cs2 > 0 else 0.0
    out_rows = {"partner": [], "hole": [], "soft": [], "dipole_pos": [], "dipole_neg": []}   # (unit, sample, return sample, pid, E, px, py, pz)
    dip_stats, dip_du = [], []
    soft_stats = []
    stats = []
    bias = []
    calib = []
    blocks = None
    cur_bg = -1
    t0 = time.time()
    units = range(n_units if not a.max_units else min(n_units, a.max_units))
    for u in units:
        bgu = int(ev_bg[u])
        if bgu != cur_bg:
            cells = np.array(pf.surface_unit("bg", bgu), np.float64)
            cscale = None
            if a.calibrate:
                cscale, tab = TR.calibrate_scale(core, iss, cells)
                calib.extend([(bgu, *row) for row in tab])
            blocks = TR.Blocks.build(cells, ks, eta_cell, cell_scale=cscale)
            # cell kd-tree for the rest-frame boost (tau, x, y, eta scaled ~ block sizes)
            from scipy.spatial import cKDTree
            scl = np.array([1 / ks.block[0], 1 / ks.block[1], 1 / ks.block[1], 1 / ks.block[2]])
            tree = cKDTree(cells[:, :4] * scl)
            cur_bg = bgu
        axis = leading_jet_axis(par[po[u]:po[u + 1]])
        if getattr(TR, 'KERNEL_CACHE', None) is not None:
            TR.KERNEL_CACHE.clear()        # the cache serves the samples of one event
        thu = th[th[:, 0] == u]
        hou = ho[ho[:, 0] == u]
        sou = so[so[:, 0] == u]
        shared = None                      # --share-event-sources: the first sample's hole / soft return
        for smp in (np.unique(np.concatenate([thu[:, 1], hou[:, 1], sou[:, 1]])).astype(int)
                    if len(thu) + len(hou) + len(sou) else []):
            tp = thu[thu[:, 1] == smp]
            hp = hou[hou[:, 1] == smp]
            sp = sou[sou[:, 1] == smp]
            if a.eta_s_max > 0:
                tp = tp[np.abs(TR.surface_position(tp[:, 8], tp[:, 9], tp[:, 10], tp[:, 11])[:, 3]) < a.eta_s_max]
                hp = hp[np.abs(TR.surface_position(hp[:, 11], hp[:, 12], hp[:, 13], hp[:, 14])[:, 3]) < a.eta_s_max]
            partons = {}
            if len(tp):
                # thermal: cols unit sample kind pid E px py pz t x y z mass status
                partons["partner"] = {"E": tp[:, 4], "pos": TR.surface_position(tp[:, 8], tp[:, 9], tp[:, 10], tp[:, 11]),
                                      "sig_extra": None}
            if len(hp):
                # holes: cols unit sample pid E px py pz t0 x0 y0 z0 t x y z mass
                ext = cs * np.clip(hp[:, 11] - hp[:, 7], 0, None) if cs > 0 else None
                partons["hole"] = {"E": hp[:, 3], "pos": TR.surface_position(hp[:, 11], hp[:, 12], hp[:, 13], hp[:, 14]),
                                   "sig_extra": ext}
            if len(sp):
                # soft partons (T3): the holes' rule (surface position, sound-horizon widening), added as +843
                ext = cs * np.clip(sp[:, 11] - sp[:, 7], 0, None) if cs > 0 else None
                partons["soft"] = {"E": sp[:, 3], "pos": TR.surface_position(sp[:, 11], sp[:, 12], sp[:, 13], sp[:, 14]),
                                   "sig_extra": ext}
            reuse = a.share_event_sources and shared is not None
            if reuse:
                # the same holes and soft partons as the first sample (checked); only the partners are returned here
                h0, s0 = shared["hp"], shared["sp"]
                if not (np.array_equal(h0[:, 2:], hp[:, 2:]) and np.array_equal(s0[:, 2:], sp[:, 2:])):
                    sys.exit(f"return_job.py: unit {u}: --share-event-sources, but sample {smp}'s holes or soft "
                             "partons differ from the first sample's")
                run_partons = {k: v for k, v in partons.items() if k == "partner"}
            else:
                run_partons = partons
            run_partons = {k: v for k, v in run_partons.items() if k in srcs}
            res = TR.kernel_fractions(blocks, run_partons, ks)
            seed = (a.seed * 1000003 + u * 101 + int(smp)) % 2000000000
            if a.fast:
                TR._THIN_RNG = np.random.default_rng(seed + 7919)   # reproducible thinning per (event, sample)
            sidx = {"soft": sorted(res.fraction).index("hole")} if (a.soft_seed_as_hole and "hole" in res.fraction) else None
            rem = (TR.sample_removed_batched if getattr(TR, 'BATCH', False) else TR.sample_removed)(core, iss, blocks, res, seed, a.n_return, dec, seed_index=sidx)
            if a.share_event_sources:
                if reuse:
                    for k in ("hole", "soft"):
                        if k in shared["rem"]:
                            rem[k] = shared["rem"][k]
                            res.requested[k] = shared["req"][k]
                            res.planned[k] = shared["plan"][k]
                else:
                    shared = {"hp": hp, "sp": sp, "rem": {k: rem[k] for k in ("hole", "soft") if k in rem},
                              "req": dict(res.requested), "plan": dict(res.planned)}
            if len(sp) and "soft" in srcs:
                r = rem.get("soft")
                pin = sp[:, 3:7].sum(0)
                pout = r["p"].sum(0) / a.n_return if r is not None and len(r["pid"]) else np.zeros(4)
                soft_stats.append([u, smp, res.requested.get("soft", 0.0), res.planned.get("soft", 0.0), pout[0],
                                   *(pin - pout)])
                if r is not None and len(r["pid"]):
                    out_rows["soft"].append(np.column_stack([np.full(len(r["pid"]), u), np.full(len(r["pid"]), smp),
                                                             r["sample"], r["pid"], r["p"]]))
            if a.dipole:
                dp = {}
                if len(tp):
                    dp["partner"] = {**partons["partner"], "P": tp[:, 4:8], "sign": -1.0}
                if len(hp):
                    dp["hole"] = {**partons["hole"], "P": hp[:, 3:7], "sign": -1.0}
                if len(sp):
                    dp["soft"] = {**partons["soft"], "P": sp[:, 3:7], "sign": 1.0}
                fld = TR.dipole_field(blocks, dp, ks, width=a.dipole_width)
                dip = TR.sample_dipole(core, iss, blocks, fld, seed, a.n_return, dec)
                for key in ("pos", "neg"):
                    r = dip[key]
                    if len(r["pid"]):
                        out_rows[f"dipole_{key}"].append(np.column_stack([np.full(len(r["pid"]), u), np.full(len(r["pid"]), smp),
                                                                         r["sample"], r["pid"], r["p"]]))
                # momentum ledger: signed partons (soft +, partners and holes -) against the signed hadrons
                S = (sp[:, 3:7].sum(0) if len(sp) else 0) - (tp[:, 4:8].sum(0) if len(tp) else 0) - (hp[:, 3:7].sum(0) if len(hp) else 0)
                Hs = sum((rem[k]["p"].sum(0) if k in rem and len(rem[k]["pid"]) else np.zeros(4)) * (1 if k == "soft" else -1)
                         for k in ("partner", "hole", "soft")) / a.n_return
                Hd = (dip["pos"]["p"].sum(0) - dip["neg"]["p"].sum(0)) / a.n_return
                lb, la = S - Hs, S - Hs - Hd
                ax = axis if axis is not None else np.zeros(3)
                dip_stats.append([u, smp, *lb, *la, float(lb[1:] @ ax), float(la[1:] @ ax), dip["n_primaries"],
                                  dip["n_clipped"], dip["w_abs_mean"], len(fld.du), *Hd, fld.dropped])
                dip_du.append(np.column_stack([np.full(len(fld.du), u), np.full(len(fld.du), smp), fld.du, fld.W_region,
                                               np.linalg.norm(fld.p_star, axis=1) if len(fld.p_star) else np.zeros(0)]))
            p_in = np.zeros(4)
            p_out = np.zeros(4)
            for srcn, rows in (("partner", tp), ("hole", hp)):
                if not len(rows) or srcn not in srcs:
                    continue
                cols = slice(4, 8) if srcn == "partner" else slice(3, 7)
                p_in += rows[:, cols].sum(0)
                r = rem.get(srcn)
                if r is not None and len(r["pid"]):
                    p_out += r["p"].sum(0) / a.n_return
                    out_rows[srcn].append(np.column_stack([np.full(len(r["pid"]), u), np.full(len(r["pid"]), smp),
                                                           r["sample"], r["pid"], r["p"]]))
            lo = p_in - p_out
            stats.append([u, smp, res.requested.get("partner", 0.0), res.planned.get("partner", 0.0),
                          res.requested.get("hole", 0.0), res.planned.get("hole", 0.0), res.clipped, res.widened,
                          *(rem["partner"]["p"][:, 0].sum() / a.n_return if "partner" in rem else 0.0,),
                          *(rem["hole"]["p"][:, 0].sum() / a.n_return if "hole" in rem else 0.0,),
                          *lo, float(lo[1:] @ axis) if axis is not None else np.nan])
            # rest-frame bias of the partners: boost into the nearest cell's rest frame, component along the jet
            if len(tp) and axis is not None:
                pos = TR.surface_position(tp[:, 8], tp[:, 9], tp[:, 10], tp[:, 11])
                _, idx = tree.query(pos * scl)
                c = cells[idx]
                eta = c[:, 3]
                u0, u3 = c[:, 8], c[:, 11]
                ut = np.cosh(eta) * u0 + np.sinh(eta) * u3
                uz = np.sinh(eta) * u0 + np.cosh(eta) * u3
                U = np.stack([ut, c[:, 9], c[:, 10], uz], 1)
                U /= np.sqrt(np.clip(U[:, 0] ** 2 - (U[:, 1:] ** 2).sum(1), 1e-12, None))[:, None]
                P = tp[:, 4:8]
                g = U[:, 0]
                bvec = U[:, 1:] / g[:, None]
                bp = (bvec * P[:, 1:]).sum(1)
                b2 = (bvec ** 2).sum(1)
                gam2 = np.where(b2 > 0, (g - 1) / np.maximum(b2, 1e-30), 0.0)
                pstar = P[:, 1:] + (gam2 * bp - g * P[:, 0])[:, None] * bvec
                bias.append(np.column_stack([np.full(len(tp), u), tp[:, 2], pstar @ axis,
                                             np.linalg.norm(pstar, axis=1), tp[:, 4]]))
    print(f"return_job.py: {os.path.basename(stem)}: {len(units)} units in {time.time() - t0:.0f} s")
    out = a.out or stem + "_return.npz"
    np.savez_compressed(
        out, partner=np.concatenate(out_rows["partner"]) if out_rows["partner"] else np.zeros((0, 8)),
        hole=np.concatenate(out_rows["hole"]) if out_rows["hole"] else np.zeros((0, 8)),
        soft=np.concatenate(out_rows["soft"]) if out_rows["soft"] else np.zeros((0, 8)),
        dipole_pos=np.concatenate(out_rows["dipole_pos"]) if out_rows["dipole_pos"] else np.zeros((0, 8)),
        dipole_neg=np.concatenate(out_rows["dipole_neg"]) if out_rows["dipole_neg"] else np.zeros((0, 8)),
        dipole=a.dipole, dipole_width=a.dipole_width, share_event_sources=a.share_event_sources, sources=np.array(sorted(srcs)),
        dipole_stats=np.array(dip_stats, float).reshape(-1, 21),
        dipole_stats_cols=np.array(["unit", "sample", "left0_E", "left0_px", "left0_py", "left0_pz", "left1_E", "left1_px",
                                    "left1_py", "left1_pz", "left0_along_jet", "left1_along_jet", "n_primaries",
                                    "n_clipped", "w_abs_mean", "n_partons", "dip_E", "dip_px", "dip_py", "dip_pz",
                                    "dropped_share"]),
        dipole_du=np.concatenate(dip_du) if dip_du else np.zeros((0, 5)),
        dipole_du_cols=np.array(["unit", "sample", "du_abs", "W_region", "pstar_abs"]),
        soft_stats=np.array(soft_stats, float).reshape(-1, 9),
        soft_stats_cols=np.array(["unit", "sample", "req_soft", "plan_soft", "added_E", "left_E", "left_px",
                                  "left_py", "left_pz"]),
        stats=np.array(stats, float).reshape(-1, 15), bias=np.concatenate(bias) if bias else np.zeros((0, 5)),
        calib=np.array(calib, float).reshape(-1, 6), calibrate=a.calibrate,
        eta_s_max=a.eta_s_max, n_return=a.n_return, cs2=a.cs2, cap=a.cap, width=a.width, rest_frame_norm=a.rest_frame_norm,
        stats_cols=np.array(["unit", "sample", "req_partner", "plan_partner", "req_hole", "plan_hole", "clipped",
                             "widened", "removed_partner_E", "removed_hole_E", "left_E", "left_px", "left_py",
                             "left_pz", "left_along_jet"]),
        hadron_cols=np.array(["unit", "sample", "return_sample", "pid", "E", "px", "py", "pz"]),
        bias_cols=np.array(["unit", "kind", "pstar_along_jet", "pstar_abs", "E_lab"]))
    print("  ->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
