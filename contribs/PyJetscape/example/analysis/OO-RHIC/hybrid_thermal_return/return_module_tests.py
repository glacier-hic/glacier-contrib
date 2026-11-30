#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/return_module_tests.py

Tests of jetscape.thermal_return on one stored surface (particlize file, leg bg), with test partons placed on the
surface (positions of random cells near mid-rapidity, energies as given):
  removed energy against requested (mean over samples), linear in amplitude, the cap respected, no hadrons added
  (the thinned surface against the full one, correlated sampling), reproducible seeds, and the species after
  Hybrid's decays (pi0, eta, Sigma0 decayed, K0 -> K0S/K0L).

    python return_module_tests.py FILE_particlize.h5 [--unit 0] [--n 40] [--e 2.0] [--samples 20]
Model checks, not physics results.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import surface_thinning as S  # noqa: E402  (setup(), keyset/diff)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("particlize")
    ap.add_argument("--unit", type=int, default=0)
    ap.add_argument("--n", type=int, default=40, help="test partons")
    ap.add_argument("--e", type=float, default=2.0, help="energy per test parton [GeV]")
    ap.add_argument("--samples", type=int, default=20)
    a = ap.parse_args(argv)
    from jetscape import thermal_return as TR
    from jetscape.particlize_h5 import ParticlizeFile
    pf = ParticlizeFile(os.path.abspath(a.particlize))
    cells = np.array(pf.surface_unit("bg", a.unit), np.float64)
    work = tempfile.mkdtemp(prefix="tr_")
    # iSS with correlated sampling and the primaries kept (for the Pythia decays)
    import xml.etree.ElementTree as ET
    from jetscape import hadronizer as hz
    from jetscape import pyjetscape_core as core
    root = ET.parse(os.path.join(S.rp.CONFIG, "hadronize.xml")).getroot()
    hz.configure_hadronize_xml(root, xscape=S.rp.XSCAPE, seed=1, n_events=1, oversample=a.samples,
                               keep_primaries=a.samples, correlated=True, correlated_block="0.5,1.0,0.5")
    ET.ElementTree(root).write(os.path.join(work, "job.xml"))
    S.rp._absolute_parent_paths(S.rp.MAIN_XML, os.path.join(work, "jetscape_main.xml"), S.rp.BUILD)
    with open(os.path.join(work, "music_input"), "w") as fh:
        fh.write(pf.music_input())
    os.chdir(work)
    js = core.JetScapePerEvent()
    js.SetXMLMainFileName("jetscape_main.xml")
    js.SetXMLUserFileName("job.xml")
    js.Init()
    iss = core.create_module("iSS")
    iss.Init()

    ks = TR.KernelSettings()
    blocks = TR.Blocks.build(cells, ks, TR.eta_cell_from_music(pf.music_input()))
    print(f"surface unit {a.unit}: {len(cells)} cells, {len(blocks.energy)} blocks, eta cell {blocks.eta_cell:.3f}, "
          f"block energy sum {blocks.energy.sum():.0f} GeV (x {ks.e_scale})")
    rng = np.random.default_rng(3)
    w = np.clip(TR.cell_lab_energy(cells)[0], 0, None) * (np.abs(cells[:, TR.SURF["eta"]]) < 1)
    pick = rng.choice(len(cells), a.n, p=w / w.sum())
    pos = cells[pick][:, [TR.SURF["tau"], TR.SURF["x"], TR.SURF["y"], TR.SURF["eta"]]]

    def run(amp, seed, decayer=None):
        res = TR.kernel_fractions(blocks, {"partner": {"E": np.full(a.n, a.e * amp), "pos": pos}}, ks)
        out = TR.sample_removed(core, iss, blocks, res, seed, a.samples, decayer)["partner"]
        E = out["p"][:, 0].sum() / a.samples
        return res, out, E

    for amp in (1.0, 2.0):
        res, out, E = run(amp, 11)
        print(f"amplitude {amp:g}: requested {res.requested['partner']:.1f} GeV, planned {res.planned['partner']:.1f}, "
              f"removed (iSS, decayed by iSS) {E:.1f} GeV per sample; max block fraction "
              f"{res.fraction['partner'].max():.3f} (cap {ks.cap}), widened {res.widened}, rounds {res.rounds}, "
              f"clipped {res.clipped:.2f} GeV")
    res2, out2, E2 = run(1.0, 11)
    same = len(out2["pid"]) == len(out["pid"]) if False else None
    resA, outA, _ = run(1.0, 11)
    resB, outB, _ = run(1.0, 11)
    print("reproducible seeds:", np.array_equal(outA["pid"], outB["pid"]) and np.allclose(outA["p"], outB["p"]))
    # no hadrons added: thinning the full surface by the block fractions against the full surface
    base = S.sample(core, iss, cells, 7, a.samples)
    fb = resA.fraction["partner"][blocks.of_cell]
    thin = cells.copy()
    thin[:, TR.SURF["ds0"]:TR.SURF["ds3"] + 1] *= (1 - fb)[:, None]
    th = S.sample(core, iss, thin, 7, a.samples)
    nr, na, er = S.diff(base, th)
    print(f"thinned full surface: removed {nr / a.samples:.1f} hadrons / {er / a.samples:.1f} GeV per sample, added "
          f"{na / a.samples:.2f}; direct removed sample: {len(outA['pid']) / a.samples:.1f} hadrons / "
          f"{outA['p'][:, 0].sum() / a.samples:.1f} GeV")
    # Hybrid's decays on the iSS primaries
    dec = TR.PythiaDecayer()
    resD, outD, ED = run(1.0, 11, dec)
    check = {111: "pi0", 221: "eta", 3212: "Sigma0", 311: "K0", 310: "K0S", 130: "K0L", 3122: "Lambda"}
    pi = set(np.abs(outD["pid"]).tolist())
    print(f"with Pythia decays: removed {ED:.1f} GeV per sample; present: " +
          ", ".join(f"{v} {k in pi}" for k, v in check.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
