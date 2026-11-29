"""
hybrid_cluster_had/compare_auau.py -- Au+Au run 1' (part b) with HybridHadronization: campaigns of
run_prod_oo_isr.py jobs (one directory each, ``OO_isr_seed<S>_hadrons_jet_frag.h5`` with n_frag samples
per event, ``run_seed<S>.log``) compared per event.

    python compare_auau.py LABEL=DIR [LABEL=DIR ...] --ref LABEL [--paired LABEL ...] [--seeds 967001-967008]
        [--out ../results/hybrid_cluster_had/auau]

* Per event (the samples of an event averaged): positive, negative, positive minus negative hadrons (all,
  charged) and the jet hadrons' E_pos - E_neg; the pT spectrum of positive minus negative.
* Against the reference: campaigns named with --paired share the reference's seeds and events (the same
  hard events, showers and media; only the hadronization differs), so they get the error of the per-event
  difference; the others (e.g. GB10 against the Mac) are compared with independent errors.
* From the job logs (run summaries): the negative hadrons' energy factor (pooled over the passes: mean,
  min, max, share above 1.2), fake partons of the negative pass, retries, failures, and with
  <debug_cluster_mass> the per-pass energy account, the string-mass summary (positive pass), the hole
  pairs, the dropped pairs and the clusters, averaged over the jobs (weighted by events).

Writes ``auau_summary.txt`` and ``auau_ptspec.png``. Model results.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_partner import ANSI, CHARGED  # noqa: E402

PT_BINS = np.array([0., 0.5, 1., 1.5, 2., 3., 4., 6., 8., 12., 20., 40.])
NUM = r"(-?[0-9.]+(?:e[+-]?[0-9]+)?)"


def seeds_of(d, sel):
    out = []
    for j in sorted(Path(d).glob("OO_isr_seed*.json")):
        s = int(re.search(r"seed(\d+)", j.name).group(1))
        h = j.with_name(f"OO_isr_seed{s}_hadrons_jet_frag.h5")
        if h.exists() and (sel is None or s in sel):
            out.append(s)
    return out


def load_events(d, seeds):
    """{(seed, unit): (row of per-event numbers, pT histogram of pos - neg)}, samples averaged"""
    import h5py
    import hdf5plugin  # noqa: F401
    res = {}
    for s in seeds:
        with h5py.File(Path(d) / f"OO_isr_seed{s}_hadrons_jet_frag.h5") as f:
            h = f["hadrons"]
            pid, st, p = h["pid"][:], h["pstat"][:], h["p"][:]
            so, uo = h["sample_offsets"][:], h["unit_offsets"][:]
        ch = np.isin(np.abs(pid), list(CHARGED))
        pt = np.hypot(p[:, 1], p[:, 2])
        for u in range(len(uo) - 1):
            rows, hs = [], []
            for k in range(uo[u], uo[u + 1]):
                a, b = so[k], so[k + 1]
                sp, sn = st[a:b] > 0, st[a:b] < 0
                c = ch[a:b]
                rows.append((sp.sum(), sn.sum(), sp.sum() - sn.sum(), (sp & c).sum() - (sn & c).sum(),
                             p[a:b, 0][sp].sum() - p[a:b, 0][sn].sum()))
                hs.append(np.histogram(pt[a:b], PT_BINS, weights=np.sign(st[a:b]))[0])
            res[(s, u)] = (np.mean(rows, axis=0), np.mean(hs, axis=0))
    return res


def job_summaries(d, seeds):
    """pooled numbers from the run summaries of the jobs"""
    agg = {"passes": 0, "fsum": 0., "fmin": 1e9, "fmax": 0., "fabove": 0, "fnone": 0, "events": 0,
           "fakes_neg": 0, "retries": 0, "failed": 0, "failed_neg": 0, "jobs": 0}
    acc = {"+": {}, "-": {}}
    lines = {}
    for s in seeds:
        log = Path(d) / f"run_seed{s}.log"
        if not log.exists():
            continue
        agg["jobs"] += 1
        ev = 0
        for l in open(log, errors="replace"):
            if "HybridHadronization:" not in l:
                continue
            l = ANSI.sub("", l).split("HybridHadronization:", 1)[1].strip()
            m = re.search(r"summary: (\d+) events, not hadronized (\d+) \(negative partons (\d+)\), retries (\d+), "
                          r"fake partons (\d+) .*positive pass (\d+)", l)
            if m:
                ev, nh, nhn, rt, fk, fkp = map(int, m.groups())
                agg["events"] += ev
                agg["failed"] += nh
                agg["failed_neg"] += nhn
                agg["retries"] += rt
                agg["fakes_neg"] += fk - fkp
            m = re.search(r"energy factor .*?: (\d+) negative passes, mean " + NUM + ", min " + NUM + ", max " + NUM +
                          r", above 1.2 in (\d+); none \(factor < 0\) in (\d+)", l)
            if m:
                n = int(m.group(1))
                agg["passes"] += n
                agg["fsum"] += n * float(m.group(2))
                agg["fmin"] = min(agg["fmin"], float(m.group(3)))
                agg["fmax"] = max(agg["fmax"], float(m.group(4)))
                agg["fabove"] += int(m.group(5))
                agg["fnone"] += int(m.group(6))
            m = re.search(r"energy account, ([+-]) pass, GeV per event, mean \(rms\); (.*)", l)
            if m:
                for k, v, r in re.findall(r"([^;]+?) " + NUM + r" \(rms " + NUM + r"\)", m.group(2)):
                    acc[m.group(1)].setdefault(k.strip(), []).append((ev, float(v)))
            for key in ("two-parton sh-th:", "two-parton th-th:", "two-parton sh-sh:", "two-parton fake:",
                        "hole pairs", "dropped thermal", "cluster step (all", "string masses (+"):
                if l.startswith(key) or key in l[:40]:
                    lines.setdefault(key, []).append((s, l))
    return agg, acc, lines


def weighted(acc_terms):
    out = {}
    for k, vals in acc_terms.items():
        w = np.array([e for e, _ in vals], float)
        v = np.array([x for _, x in vals], float)
        out[k] = (w * v).sum() / max(w.sum(), 1)
    return out


def sum_line_numbers(entries, pattern, n):
    """sum the n numbers that pattern captures over the jobs' lines"""
    tot = np.zeros(n)
    for _, l in entries:
        m = re.search(pattern, l)
        if m:
            tot += np.array([float(x) for x in m.groups()[:n]])
    return tot


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("campaigns", nargs="+", help="LABEL=DIR")
    p.add_argument("--ref", required=True)
    p.add_argument("--paired", nargs="*", default=[])
    p.add_argument("--seeds", default=None, help="e.g. 967001-967008 (default: all complete seeds)")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results" / "hybrid_cluster_had" / "auau"))
    a = p.parse_args()
    sel = None
    if a.seeds:
        lo, hi = map(int, a.seeds.split("-"))
        sel = set(range(lo, hi + 1))
    camps = dict(c.split("=", 1) for c in a.campaigns)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data, summ = {}, {}
    for lab, d in camps.items():
        seeds = seeds_of(d, sel)
        data[lab] = load_events(d, seeds)
        summ[lab] = job_summaries(d, seeds) + (seeds,)
    txt = []
    ref = data[a.ref]
    cols = ("positive", "negative", "pos-neg", "pos-neg charged", "E_pos-E_neg [GeV]")
    txt.append("per event (n_frag samples averaged): mean +- error of the mean; difference to the reference "
               f"({a.ref}): paired (same events) or independent errors")
    for lab, ev in data.items():
        keys = sorted(ev)
        x = np.array([ev[k][0] for k in keys])
        seeds = summ[lab][3]
        txt.append(f"\n  {lab}: {len(seeds)} seeds ({min(seeds) if seeds else '-'}-{max(seeds) if seeds else '-'}), "
                   f"{len(keys)} events")
        for i, c in enumerate(cols):
            m, e = x[:, i].mean(), x[:, i].std(ddof=1) / np.sqrt(len(x))
            line = f"    {c:20s} {m:9.3f} +- {e:6.3f}"
            if lab != a.ref:
                rk = sorted(ref)
                rx = np.array([ref[k][0] for k in rk])
                rm = rx[:, i].mean()
                if lab in a.paired:
                    common = sorted(set(keys) & set(rk))
                    d = np.array([ev[k][0][i] - ref[k][0][i] for k in common])
                    dm, de = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
                    tag = f"paired, {len(common)} events"
                else:
                    dm = m - rm
                    de = np.hypot(e, rx[:, i].std(ddof=1) / np.sqrt(len(rx)))
                    tag = "independent"
                line += f"   diff {dm:+8.3f} +- {de:6.3f} ({dm / rm * 100:+.2f} +- {de / abs(rm) * 100:.2f} %, {tag})"
            txt.append(line)
    txt.append("\nrun summaries (pooled over the jobs)")
    for lab, (agg, acc, lines, seeds) in summ.items():
        if agg["passes"]:
            txt.append(f"  {lab}: energy factor {agg['fsum'] / agg['passes']:.4f} [{agg['fmin']:.3f}, {agg['fmax']:.3f}], "
                       f"above 1.2 in {agg['fabove']}/{agg['passes']} ({agg['fabove'] / agg['passes'] * 100:.2f} %), "
                       f"none {agg['fnone']}; fake partons neg {agg['fakes_neg'] / max(agg['events'], 1):.2f} per event "
                       f"(the summary's events count the samples); retries {agg['retries']}; failed "
                       f"{agg['failed']}+{agg['failed_neg']}; {agg['jobs']} jobs")
        for sign in "+-":
            w = weighted(acc[sign])
            if w:
                keys = ("in: partons", "in: thermal used", "lbt holes", "thermal holes", "pre-Pythia hadrons",
                        "Pythia partons: fake", "dropped", "out", "D recombination", "out - in")
                txt.append(f"    energy account {sign} pass [GeV per sample, job means weighted]: " +
                           "; ".join(f"{k} {w[k]:.2f}" for k in keys if k in w))
        if "two-parton sh-th:" in lines:
            for key in ("two-parton sh-th:", "two-parton th-th:", "two-parton sh-sh:"):
                ent = [e for e in lines.get(key, [])][0::2]  # each job prints the + pass first
                n = sum_line_numbers(ent, key.replace("(", r"\(") + r" (\d+), m < 2 / 3.8 / 4 / 6 GeV: " +
                                     NUM + " / " + NUM + " / " + NUM + " / " + NUM + ", median " + NUM, 1)[0]
                fr = np.zeros(4)
                med = 0.
                for _, l in ent:
                    m = re.search(r": (\d+), m < 2 / 3.8 / 4 / 6 GeV: " + NUM + " / " + NUM + " / " + NUM + " / " + NUM +
                                  ", median " + NUM, l)
                    if m:
                        k = int(m.group(1))
                        fr += k * np.array([float(m.group(i)) for i in range(2, 6)])
                        med += k * float(m.group(6))
                if n:
                    txt.append(f"    + pass {key[:-1]}: {n / max(agg['events'], 1):.2f} per sample, m < 2 / 3.8 / 4 / 6 GeV "
                               + " / ".join(f"{x / n:.3f}" for x in fr) + f", median (job-weighted) {med / n:.3f} GeV")
        if "cluster step (all" in lines:
            n = sum_line_numbers(lines["cluster step (all"],
                                 r"candidates (\d+) .*?decayed (\d+) .*?above mmax (\d+), below the two-meson threshold "
                                 r"(\d+).*?(?:below the lightest window \(strings\) (\d+), one meson (\d+), two mesons (\d+))?$", 3)
            m2 = sum_line_numbers(lines["cluster step (all"],
                                  r"below the lightest window \(strings\) (\d+), one meson (\d+), two mesons (\d+)", 3)
            tot = n[0]
            txt.append(f"    + pass clusters (all jobs): candidates {int(n[0])}, made {int(n[1])}, above cluster_mmax {int(n[2])}"
                       + (f"; light rule: strings below the window {int(m2[0])} ({m2[0] / max(tot, 1):.3f}), one meson "
                          f"{int(m2[1])} ({m2[1] / max(tot, 1):.3f}), two mesons {int(m2[2])} ({m2[2] / max(tot, 1):.3f}), "
                          f"strings above mmax {n[2] / max(tot, 1):.3f}" if m2.sum() else ""))
        if "hole pairs" in lines:
            hp = sum_line_numbers(lines["hole pairs"], r"holes thermal (\d+) LBT (\d+), gluon holes (\d+)", 3)
            pr = sum_line_numbers(lines["hole pairs"], r"th-th (\d+) .*?decayed (\d+), above mmax (\d+)\); th-lbt (\d+) "
                                  r".*?decayed (\d+), above mmax (\d+)\); lbt-lbt (\d+) .*?decayed (\d+), above mmax (\d+)", 9)
            lw = sum_line_numbers(lines["hole pairs"], r"below the two-meson threshold (\d+), light rule: below the lightest "
                                  r"window (\d+), one meson (\d+)", 3)
            npairs = pr[0] + pr[3] + pr[6]
            dec = pr[1] + pr[4] + pr[7]
            txt.append(f"    - pass hole pairs (all jobs): holes thermal {int(hp[0])} LBT {int(hp[1])} gluon {int(hp[2])}; "
                       f"pairs th-th {int(pr[0])} th-lbt {int(pr[3])} lbt-lbt {int(pr[6])}; made {int(dec)}"
                       + (f"; light rule: below the window {lw[1] / max(npairs, 1):.3f}, one meson {lw[2] / max(npairs, 1):.3f}, "
                          f"two mesons {(dec - lw[2]) / max(npairs, 1):.3f}, above mmax {(pr[2] + pr[5] + pr[8]) / max(npairs, 1):.3f}"
                          if lw.sum() else ""))
    # pT spectra
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ptc = 0.5 * (PT_BINS[1:] + PT_BINS[:-1])
    rk = sorted(ref)
    rh = np.array([ref[k][1] for k in rk]) / np.diff(PT_BINS)
    txt.append("\npos-neg dN/dpT per event, pT bins " + " ".join(f"{x:g}" for x in PT_BINS))
    for lab, ev in data.items():
        keys = sorted(ev)
        hh = np.array([ev[k][1] for k in keys]) / np.diff(PT_BINS)
        y, e = hh.mean(0), hh.std(0, ddof=1) / np.sqrt(len(hh))
        ax[0].errorbar(ptc, y, e, xerr=0.5 * np.diff(PT_BINS), fmt="o", ms=3, label=lab)
        line = f"  {lab:14s} " + " ".join(f"{v:.4g}" for v in y)
        if lab != a.ref:
            if lab in a.paired:
                common = sorted(set(keys) & set(rk))
                num = np.array([ev[k][1] for k in common]) / np.diff(PT_BINS)
                den = np.array([ref[k][1] for k in common]) / np.diff(PT_BINS)
                r = num.mean(0) / np.where(den.mean(0) == 0, np.nan, den.mean(0))
                d = num - den
                re_ = d.std(0, ddof=1) / np.sqrt(len(d)) / np.abs(np.where(den.mean(0) == 0, np.nan, den.mean(0)))
            else:
                r = y / np.where(rh.mean(0) == 0, np.nan, rh.mean(0))
                re_ = np.abs(r) * np.hypot(e / np.where(y == 0, np.nan, y),
                                           rh.std(0, ddof=1) / np.sqrt(len(rh)) / np.where(rh.mean(0) == 0, np.nan, rh.mean(0)))
            ax[1].errorbar(ptc, r, re_, fmt="o", ms=3, label=f"{lab} / {a.ref}")
            line += "   ratio " + " ".join(f"{x:.3f}+-{y_:.3f}" for x, y_ in zip(r, re_))
        txt.append(line)
    ax[0].set_xscale("log")
    ax[0].set_yscale("symlog", linthresh=1e-2)
    ax[0].set_xlabel("pT [GeV]")
    ax[0].set_ylabel("positive - negative dN/dpT per event")
    ax[0].legend(fontsize=8)
    ax[1].axhline(1, color="k", lw=0.8)
    ax[1].set_xscale("log")
    ax[1].set_ylim(0., 2.)
    ax[1].set_xlabel("pT [GeV]")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "auau_ptspec.png", dpi=100)
    (out / "auau_summary.txt").write_text("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
