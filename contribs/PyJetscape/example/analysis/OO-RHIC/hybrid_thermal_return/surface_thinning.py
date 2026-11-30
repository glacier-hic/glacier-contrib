#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/surface_thinning.py

Phase 0 checks for the thermal return, on one stored freeze-out surface (a <stem>_particlize.h5 of run_prod_oo_isr.py,
leg "bg"), with iSS through core.soft_sample_cells and correlated sampling (as hadronize.py --correlated):

1. the cell convention: summed comoving energy sum(e V) with iSS's comoving volume
   V = tau (u0 ds0 + u1 ds1 + u2 ds2 + u3 ds3 / tau) (iSS emissionfunction.cpp, iSS.cpp), and the ideal-fluid lab energy
   sum[(e + P) u^t V - P dsigma_t] (u^t = cosh(eta) u0 + sinh(eta) u3, dsigma_t = tau (cosh(eta) ds0 - sinh(eta) ds3 / tau)),
   against the energy of the sampled hadrons (decayed; decays conserve it);
2. thinning: every ds scaled by (1 - eps) (uniform); a local reduction constant inside each correlated-sampling block;
   the removed part sampled alone (every ds scaled by the removed fraction). Hadrons are matched sample by sample on
   (pid, momentum); "removed" = in the base but not the thinned sample, "added" = the reverse.

    python surface_thinning.py FILE_particlize.h5 [--unit 0] [--oversample 20] [--block 0.5,1.0,0.5] [--eps 0.1]
Model checks, not physics results.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EX = HERE.parents[2]                      # .../PyJetscape/example
sys.path.insert(0, str(EX / "prod_AuAu_0_10"))
import run_prod as rp  # noqa: E402  (also puts PyJetscape/python on sys.path)

COL = {c: i for i, c in enumerate(("tau", "x", "y", "eta", "ds0", "ds1", "ds2", "ds3", "u0", "u1", "u2", "u3",
                                   "e", "T", "P"))}


def setup(workdir, seed, oversample, block, music_input):
    from jetscape import hadronizer as hz
    from jetscape import pyjetscape_core as core
    root = ET.parse(os.path.join(rp.CONFIG, "hadronize.xml")).getroot()
    hz.configure_hadronize_xml(root, xscape=rp.XSCAPE, seed=seed, n_events=1, oversample=oversample,
                               keep_primaries=0, correlated=True, correlated_block=block)
    job = os.path.join(workdir, "job.xml")
    ET.ElementTree(root).write(job)
    main = os.path.join(workdir, "jetscape_main.xml")
    rp._absolute_parent_paths(rp.MAIN_XML, main, rp.BUILD)
    with open(os.path.join(workdir, "music_input"), "w") as fh:   # iSS reads MUSIC's parameters from it
        fh.write(music_input)
    os.chdir(workdir)
    js = core.JetScapePerEvent()
    js.SetXMLMainFileName(main)
    js.SetXMLUserFileName(job)
    js.Init()
    iss = core.create_module("iSS")
    iss.Init()
    iss_block = root.find("SoftParticlization/iSS")
    decays = (iss_block.findtext("Perform_resonance_decays") or "").strip()
    return core, iss, js, decays, ET.tostring(iss_block, encoding="unicode")


def sample(core, iss, cells, seed, n):
    t0 = time.time()
    h = core.soft_sample_cells(iss, np.ascontiguousarray(cells, np.float32), int(seed), int(n))
    dt = time.time() - t0
    counts = np.asarray(h["sample_counts"], int)
    samp = np.repeat(np.arange(len(counts)), counts)
    return {"pid": np.asarray(h["pid"]), "p": np.asarray(h["p"], float), "s": samp, "n": len(counts), "dt": dt}


def keyset(h):
    """Per sample, a Counter of (pid, rounded momentum)."""
    out = [Counter() for _ in range(h["n"])]
    q = np.round(h["p"][:, 0:4], 4)                                       # E, px, py, pz
    for s, pid, k in zip(h["s"], h["pid"], map(tuple, q)):
        out[s][(int(pid), k)] += 1
    return out


def diff(base, thin):
    """Removed (in base, not in thin) and added hadrons, summed over samples: (n_removed, n_added, E_removed)."""
    kb, kt = keyset(base), keyset(thin)
    nr = na = 0
    er = 0.0
    for b, t in zip(kb, kt):
        rem = b - t
        add = t - b
        nr += sum(rem.values())
        na += sum(add.values())
        for (pid, p), c in rem.items():
            er += c * float(p[0])                                         # E
    return nr, na, er


def per_sample(h):
    return len(h["pid"]) / h["n"], float(h["p"][:, 0].sum()) / h["n"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("particlize")
    ap.add_argument("--unit", type=int, default=0, help="bg surface unit (hydro event) in the file")
    ap.add_argument("--oversample", type=int, default=20)
    ap.add_argument("--block", default="0.5,1.0,0.5", help="correlated-sampling block DTAU,DX,DETA")
    ap.add_argument("--eps", type=float, default=0.1, help="uniform reduction")
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args(argv)
    from jetscape.particlize_h5 import ParticlizeFile
    pf = ParticlizeFile(os.path.abspath(a.particlize))
    cells = np.array(pf.surface_unit("bg", a.unit), np.float64)
    print(f"{a.particlize}: bg unit {a.unit}, {len(cells)} cells; T median {np.median(cells[:, COL['T']]):.4f} GeV "
          f"(range {cells[:, COL['T']].min():.4f}-{cells[:, COL['T']].max():.4f})")
    work = tempfile.mkdtemp(prefix="thin_")
    core, iss, js, decays, iss_xml = setup(work, a.seed, a.oversample, a.block, pf.music_input())
    print(f"iSS block: Perform_resonance_decays={decays!r}; correlated, block {a.block}")

    # 1. the cell convention
    tau, eta = cells[:, COL["tau"]], cells[:, COL["eta"]]
    d0, d1, d2, d3 = (cells[:, COL[f"ds{i}"]] for i in range(4))
    u0, u1, u2, u3 = (cells[:, COL[f"u{i}"]] for i in range(4))
    e, P = cells[:, COL["e"]], cells[:, COL["P"]]
    V = tau * (u0 * d0 + u1 * d1 + u2 * d2 + u3 * d3 / tau)
    V_notau = u0 * d0 + u1 * d1 + u2 * d2 + u3 * d3
    ut = np.cosh(eta) * u0 + np.sinh(eta) * u3
    dst = tau * (np.cosh(eta) * d0 - np.sinh(eta) * d3 / tau)
    E_lab = float(((e + P) * ut * V - P * dst).sum())
    base = sample(core, iss, cells, a.seed, a.oversample)
    n_b, E_b = per_sample(base)
    print(f"\n1. convention: sum(e V) {float((e * V).sum()):.1f} GeV (without the tau factor: {float((e * V_notau).sum()):.1f});"
          f" ideal-fluid lab energy {E_lab:.1f} GeV;\n   sampled hadrons per sample: {n_b:.1f}, energy {E_b:.1f} GeV "
          f"(ratio to the lab estimate {E_b / E_lab:.3f}); negative V cells {int((V < 0).sum())}; "
          f"{base['dt']:.2f} s per call ({a.oversample} samples)")

    # 2a. uniform thinning
    c_u = cells.copy()
    c_u[:, COL["ds0"]:COL["ds3"] + 1] *= (1 - a.eps)
    thin = sample(core, iss, c_u, a.seed, a.oversample)
    nr, na, er = diff(base, thin)
    print(f"\n2a. every ds x {1 - a.eps:g}: per sample {per_sample(thin)[0]:.1f} hadrons (base {n_b:.1f}); removed "
          f"{nr / a.oversample:.1f}, added {na / a.oversample:.1f} per sample (expected removal {a.eps * n_b:.1f})")

    # 2b. block-constant local reduction around a point: blocks of the correlated sampling
    dtau, dx, deta = (float(v) for v in a.block.split(","))
    ib = np.stack([np.floor(tau / dtau), np.floor(cells[:, COL["x"]] / dx), np.floor(cells[:, COL["y"]] / dx),
                   np.floor(eta / deta)], 1).astype(np.int64)
    rng = np.random.default_rng(7)
    near = (np.hypot(cells[:, COL["x"]] - 2.0, cells[:, COL["y"]] - 1.0) < 3.0) & (np.abs(eta) < 1.0)
    blocks = {tuple(b) for b in ib[near]}
    fac = {b: rng.uniform(0.2, 0.9) for b in blocks}               # removed fraction per block, constant inside
    r = np.array([fac.get(tuple(b), 0.0) for b in ib])
    c_l = cells.copy()
    c_l[:, COL["ds0"]:COL["ds3"] + 1] *= (1 - r)[:, None]
    loc = sample(core, iss, c_l, a.seed, a.oversample)
    nr_l, na_l, er_l = diff(base, loc)
    c_r = cells.copy()
    c_r[:, COL["ds0"]:COL["ds3"] + 1] *= r[:, None]
    keep = r > 0
    alone = sample(core, iss, c_r[keep], a.seed + 1, a.oversample)
    n_a, E_a = per_sample(alone)
    print(f"\n2b. block-constant reduction (removed fraction 0.2-0.9 per block) in {len(blocks)} blocks, "
          f"{int(keep.sum())} cells:\n    removed {nr_l / a.oversample:.1f} hadrons / {er_l / a.oversample:.1f} GeV per "
          f"sample, added {na_l / a.oversample:.2f}")
    print(f"2c. the removed part sampled alone (ds x fraction, other seed): {n_a:.1f} hadrons / {E_a:.1f} GeV per sample")
    # 2d. a reduction that is NOT constant inside the blocks, for comparison
    r2 = np.where(near, rng.uniform(0.2, 0.9, len(cells)), 0.0)
    c_v = cells.copy()
    c_v[:, COL["ds0"]:COL["ds3"] + 1] *= (1 - r2)[:, None]
    var = sample(core, iss, c_v, a.seed, a.oversample)
    nr_v, na_v, _ = diff(base, var)
    print(f"2d. the same region, the fraction varying cell by cell: removed {nr_v / a.oversample:.1f}, added "
          f"{na_v / a.oversample:.1f} per sample")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
