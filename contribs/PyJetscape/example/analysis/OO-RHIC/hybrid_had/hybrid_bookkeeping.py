#!/usr/bin/env python3
"""
analysis/OO-RHIC/hybrid_had/hybrid_bookkeeping.py -- Hybrid's two passes in the cone of parton jets, partons in and
hadrons out, from jobs run with <JetHadronization><debug_bookkeeping>1 (X-SCAPE hybrid_hadronization).

Hybrid's negative pass hadronizes, besides the holes (stored partons with pstat -1), every thermal parton the positive
pass used (its "thermal hole", so the borrowed medium partons cancel in positive - negative) and the recombination
extras.  The log lists them per event and sample (HybridNegInput kind h/t/x, reco 1 = the thermal parton went into
recombination, 0 = string end).  Per parton jet (anti-kT R = 0.4 of the stored positive partons, 5-12 GeV, |eta| < 0.6,
events with a medium), per unit of the cone's positive parton pT:

  partons in:  positive pass = shower partons (1) + thermal partons used; negative pass = holes + thermal holes + extras
  hadrons out: positive and negative hadrons in the cone (both from the job's *_hadrons_jet_frag.h5)

and, over all samples, the mid-rapidity yields: charged hadrons at |eta| < 1 by pT, positive, negative and net; N_ch
with pT > 0.2 GeV and the energy of all hadrons at |eta| < 1 (had_compare.py's per-event definitions).

The thermal partons enter both passes identically, so at parton level they cancel in the cone; whether they cancel at
hadron level is what out/in per pass shows.  Also: the thermal partons' distance to the jet axis, and the masses of the
baryons stringprep() forms from junctions (HybridJunctionBaryon).

    python hybrid_bookkeeping.py ~/prod/AuAu-RHIC_runs/hybrid/diag_bookkeeping [-j 8]

Model results, not vetted.
"""
from __future__ import annotations

import argparse
import collections
import glob
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hadronization"))
sys.path.insert(0, str(HERE.parent))

NEG = re.compile(r"HybridNegInput event (\d+) sample (\d+) kind (\w) reco (\d) fake (\d) id (-?\d+) p (\S+) (\S+) (\S+) (\S+)")
JB = re.compile(r"HybridJunctionBaryon pass (\w+) event (\d+) sample (\d+) n (\d+) thermal (\d+) shth (\d+) id (-?\d+) "
                r"m (\S+) p (\S+) (\S+) (\S+) (\S+)")
ANSI = re.compile(r"\x1b\[[0-9;]*m")
KINDS = ("h", "t_reco", "t_str", "x")
JLO, JHI, R, JETA = 5.0, 12.0, 0.4, 0.6
DRBINS = np.array([0, 0.2, 0.4, 0.8, 1.2, 2.0, 4.0, 1e9])
YBINS = np.array([0, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 1e9])   # pT bins of the mid-rapidity yields


def parse_log(path):
    neg = collections.defaultdict(list)   # (event, sample) -> rows kind, E, px, py, pz
    jb = []
    if not Path(path).exists():   # no <debug_bookkeeping> log: the yields only
        return {}, jb
    with open(path, errors="replace") as f:
        for line in f:
            line = ANSI.sub("", line)
            if "HybridNegInput" in line:
                m = NEG.search(line)
                if m:
                    ev, s, k, reco = int(m[1]), int(m[2]), m[3], int(m[4])
                    kind = {"h": 0, "x": 3}.get(k, 1 if reco else 2)
                    neg[(ev, s)].append((kind, float(m[7]), float(m[8]), float(m[9]), float(m[10])))
            elif "HybridJunctionBaryon" in line:
                m = JB.search(line)
                if m:
                    jb.append((m[1], int(m[2]), int(m[3]), int(m[4]), int(m[5]), int(m[6]), int(m[7]),
                               float(m[8]), float(m[9]), float(m[10]), float(m[11]), float(m[12])))
    return {k: np.array(v) for k, v in neg.items()}, jb


def one(h5):
    import icolored_diag as I
    from string_cone_diag import jets_of
    log = Path(h5).parent / ("run_seed" + re.search(r"seed(\d+)", Path(h5).name)[1] + ".log")
    neg, jb = parse_log(log)
    d = I.read(h5)
    acc = collections.Counter()
    # mid-rapidity yields over all samples: charged hadrons at |eta| < 1 by pT, positive and negative; N_ch (pT > 0.2)
    # and the energy of all hadrons at |eta| < 1, as had_compare.py's per-event bookkeeping
    import _paths  # noqa: F401
    import oo_bias as B
    hp = d["hp"].astype(float)
    hpt, heta, _ = I.kin(hp)
    mid = np.abs(heta) < 1.0
    chm = mid & np.isin(np.abs(d["hid"]), B.charged_ids())
    ypos = np.histogram(hpt[chm & (d["hst"] > 0)], YBINS)[0].astype(float)
    yneg = np.histogram(hpt[chm & (d["hst"] < 0)], YBINS)[0].astype(float)
    acc["y_samples"] = int(d["uo"][d["n"]])
    acc["y_epos"] = hp[mid & (d["hst"] > 0), 0].sum()
    acc["y_eneg"] = hp[mid & (d["hst"] < 0), 0].sum()
    drh = np.zeros((3, len(DRBINS) - 1))   # thermal pT (reco, str) and holes by dR to the jet axis, per jet
    check = []
    for u in range(d["n"]):
        par = d["par"][d["po"][u]:d["po"][u + 1]]
        a = d["uo"][u]
        ns = int(d["uo"][u + 1] - a)
        # the log's holes against the stored ones (event index = unit index when no event was skipped)
        nh_store = int((par[:, 2] == -1).sum())
        for s in range(ns):
            rows = neg.get((u, s))
            nh_log = 0 if rows is None else int((rows[:, 0] == 0).sum())
            check.append(nh_log == nh_store)
        if not d["has_medium"][u]:
            continue
        jets = jets_of(par)
        if not len(jets):
            continue
        ppt, peta, pphi = I.kin(par[:, 3:7])
        for jpt, je, jp in jets:
            if not (JLO <= jpt < JHI and abs(je) < JETA):
                continue
            acc["jets"] += 1
            pin = I.dr(je, jp, peta, pphi) < R
            acc["shower"] += ppt[pin & (par[:, 2] >= 0)].sum()
            acc["holes_stored"] += ppt[pin & (par[:, 2] == -1)].sum()
            for s in range(ns):
                s0, s1 = d["so"][a + s], d["so"][a + s + 1]
                hp, st = d["hp"][s0:s1].astype(float), d["hst"][s0:s1]
                pt, eta, phi = I.kin(hp)
                inc = I.dr(je, jp, eta, phi) < R
                acc["had_pos"] += pt[inc & (st > 0)].sum() / ns
                acc["had_neg"] += pt[inc & (st < 0)].sum() / ns
                for c in (811, 812, 821, 822):
                    acc[f"had_{c}"] += pt[inc & (st == c)].sum() / ns
                    acc[f"had_{-c}"] += pt[inc & (st == -c)].sum() / ns
                rows = neg.get((u, s))
                if rows is None:
                    continue
                tpt, teta, tphi = I.kin(rows[:, 1:5])
                tdr = I.dr(je, jp, teta, tphi)
                for k, name in enumerate(KINDS):
                    m = rows[:, 0] == k
                    acc[f"in_{name}"] += tpt[m & (tdr < R)].sum() / ns
                    acc[f"all_{name}"] += tpt[m].sum() / ns
                for k in (0, 1, 2):
                    m = rows[:, 0] == k
                    drh[k] += np.histogram(tdr[m], DRBINS, weights=tpt[m])[0] / ns
    return acc, drh, jb, (int(np.sum(check)), len(check)), np.array([ypos, yneg])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("-j", type=int, default=8)
    a = ap.parse_args(argv)
    for d in a.dirs:
        files = sorted(glob.glob(str(Path(d).expanduser() / "*_hadrons_jet_frag.h5")))
        acc, drh, jb, ok, tot = collections.Counter(), np.zeros((3, len(DRBINS) - 1)), [], 0, 0
        yl = np.zeros((2, len(YBINS) - 1))
        with ProcessPoolExecutor(a.j) as ex:
            for c, h, j, (o, t), y in ex.map(one, files):
                acc.update(c)
                yl += y
                drh += h
                jb += j
                ok += o
                tot += t
        sh = max(acc["shower"], 1e-9)
        f = lambda k: acc[k] / sh  # noqa: E731
        print(f"== {d}: {len(files)} files, {acc['jets']} parton jets {JLO:g}-{JHI:g} GeV (R = {R}, |eta| < {JETA}); "
              f"samples whose logged hole count equals the stored one: {ok}/{tot}")
        print("   per unit of the cone's shower-parton pT")
        T = f("in_t_reco") + f("in_t_str")
        print(f"   partons in the cone: holes {f('in_h'):.3f} (stored {f('holes_stored'):.3f}), thermal partons used "
              f"{T:.3f} (recombination {f('in_t_reco'):.3f}, string ends {f('in_t_str'):.3f}), extras {f('in_x'):.3f}")
        pin, nin = 1 + T, f("in_h") + T + f("in_x")
        print(f"   positive pass: partons in {pin:.3f} -> hadrons {f('had_pos'):.3f} (out/in {f('had_pos') / pin:.3f})")
        print(f"   negative pass: partons in {nin:.3f} -> hadrons {f('had_neg'):.3f} (out/in {f('had_neg') / max(nin, 1e-9):.3f})")
        print(f"   net: partons {pin - nin:.3f} (= 1 - holes - extras), hadrons {f('had_pos') - f('had_neg'):.3f}")
        print("   hadrons by class: " + " ".join(f"{c}:{f(f'had_{c}'):.3f}" for c in (811, 812, 821, 822, -811, -812, -821, -822)))
        nj = max(acc["jets"], 1)
        print("   per jet, all directions (GeV): holes {:.2f}, thermal used {:.2f} (reco {:.2f}, str {:.2f}), extras {:.2f}".format(
            acc["all_h"] / nj, (acc["all_t_reco"] + acc["all_t_str"]) / nj, acc["all_t_reco"] / nj, acc["all_t_str"] / nj,
            acc["all_x"] / nj))
        lab = [f"{DRBINS[i]:g}-{DRBINS[i + 1]:g}" for i in range(len(DRBINS) - 1)]
        for k, name in ((0, "holes"), (1, "thermal reco"), (2, "thermal str")):
            print(f"   pT per jet by dR to the jet axis, {name:12s}: " + " ".join(f"{l}:{v / nj:.2f}" for l, v in zip(lab, drh[k])))
        ns = max(acc["y_samples"], 1)
        print(f"   mid-rapidity, per sample ({acc['y_samples']} samples): charged hadrons at |eta| < 1 by pT (GeV), "
              "positive / negative / net")
        for i in range(len(YBINS) - 1):
            print(f"     {YBINS[i]:g}-{YBINS[i + 1]:g}: {yl[0, i] / ns:7.2f} {yl[1, i] / ns:7.2f} {(yl[0, i] - yl[1, i]) / ns:7.2f}")
        p2, n2 = yl[0, 1:].sum() / ns, yl[1, 1:].sum() / ns
        print(f"     N_ch (pT > 0.2): {p2:.2f} / {n2:.2f} / {p2 - n2:.2f}; energy of all hadrons at |eta| < 1: "
              f"{acc['y_epos'] / ns:.1f} / {acc['y_eneg'] / ns:.1f} / {(acc['y_epos'] - acc['y_eneg']) / ns:.1f} GeV")
        if jb:
            J = np.array([r[7] for r in jb])
            pos = np.array([r[0] == "pos" for r in jb])
            pt = np.array([np.hypot(r[9], r[10]) for r in jb])
            nth = np.array([r[4] for r in jb])
            print(f"   junction baryons: {len(jb)} ({pos.sum()} positive pass), thermal constituents 0/1/2/3: "
                  + "/".join(str(int((nth == k).sum())) for k in range(4)))
            for lo in (1.5, 2, 3, 5, 10):
                m = J > lo
                print(f"     mass > {lo:4g} GeV: {m.sum():6d} ({m.mean():.3f}), their pT mean {pt[m].mean() if m.any() else 0:.2f} GeV")
            print("     mass quantiles 10/50/90/99 %: " + " ".join(f"{q:.2f}" for q in np.quantile(J, [0.1, 0.5, 0.9, 0.99])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
