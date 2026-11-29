"""
hybrid_cluster_had/compare_phase3.py -- phase 3 of Hybrid + cluster: configurations of the negative pass
compared at fixed seeds, from the output of ``run_phase3.sh``. The first NAME is the reference.

    python compare_phase3.py OUTDIR REF NAME [NAME ...] [--out ../results/hybrid_cluster_had/phase3]

Per setup (brick, O+O) and configuration: positive, negative and positive minus negative hadrons per
event (all and charged) and the jet hadrons' energy E_pos - E_neg per event, each against the reference
with the error of the per-event difference (the runs share the seeds; the error is valid whether or
not the events are correlated); the pT spectrum of positive minus negative and its ratio to the
reference; from the run summaries the negative hadrons' energy factor, the fake partons of the negative
pass (all fakes minus those of the positive pass), retries, and the lines of the phase 3 steps.

Writes ``phase3_summary.txt`` and ``phase3_<setup>.png``. Model results.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_partner import ANSI, PT_BINS, charge, hadrons_brick, hadrons_oo  # noqa: E402

SETUPS = ("brick", "oo")


def run_summary(log):
    s = {}
    lines = [ANSI.sub("", l) for l in open(log, errors="replace") if "HybridHadronization:" in l]
    for l in lines:
        m = re.search(r"summary: (\d+) events, not hadronized (\d+) \(negative partons (\d+)\), retries (\d+), "
                      r"fake partons (\d+) .*positive pass (\d+)", l)
        if m:
            ev, nh, nhn, rt, fk, fkp = map(int, m.groups())
            s.update(events=ev, failed=nh, failed_neg=nhn, retries=rt, fakes_neg=fk - fkp)
        m = re.search(r"energy factor \((\S+ ?\S*), all samples\): (\d+) negative passes, mean (\S+), min (\S+), "
                      r"max (\S+), above 1.2 in (\d+); none \(factor < 0\) in (\d+)", l)
        if m:
            s.update(factor_applied=m.group(1), factor_n=int(m.group(2)), factor_mean=float(m.group(3)),
                     factor_min=float(m.group(4)), factor_max=float(m.group(5)),
                     factor_above=int(m.group(6)), factor_none=int(m.group(7)))
        m = re.search(r"energy account, ([+-]) pass, GeV per event, mean \(rms\); (.*)", l)
        if m:
            terms = dict((k.strip(), (float(v), float(r))) for k, v, r in
                         re.findall(r"([^;]+?) (-?[0-9.e+-]+) \(rms (-?[0-9.e+-]+)\)", m.group(2)))
            s["acc" + m.group(1)] = terms
    s["steps"] = [l.split("HybridHadronization:", 1)[1].strip() for l in lines
                  if any(k in l for k in ("dropped thermal", "negative clusters'", "hole pairs", "cluster step (all"))]
    return s


def per_event(evs):
    """per event: positive, negative, pos-neg (all, charged), E_pos - E_neg"""
    rows = []
    for a in evs:
        st = a[:, 1]
        ch = charge(a[:, 0]) != 0
        pos, neg = st > 0, st < 0
        rows.append((pos.sum(), neg.sum(), pos.sum() - neg.sum(), (pos & ch).sum() - (neg & ch).sum(),
                     a[pos, 2].sum() - a[neg, 2].sum()))
    return np.array(rows, dtype=float)


def spectrum(evs):
    a = np.concatenate(evs)
    pt = np.hypot(a[:, 3], a[:, 4])
    w = np.sign(a[:, 1])
    h, _ = np.histogram(pt, PT_BINS, weights=w)
    h2, _ = np.histogram(pt, PT_BINS, weights=w ** 2)
    n = len(evs) * np.diff(PT_BINS)
    return h / n, np.sqrt(h2) / n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("outdir")
    p.add_argument("names", nargs="+")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results" /
                                        "hybrid_cluster_had" / "phase3"))
    a = p.parse_args()
    D, out = Path(a.outdir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    txt = []
    cols = ("positive", "negative", "pos-neg", "pos-neg charged", "E_pos-E_neg [GeV]")
    for setup in SETUPS:
        runs = {}
        for n in a.names:
            log = D / f"{setup}_{n}.log"
            if not log.exists():
                continue
            evs = (hadrons_brick(D / f"brick_{n}_final_state_hadrons.dat") if setup == "brick"
                   else hadrons_oo(D / f"oo_{n}"))
            runs[n] = (run_summary(log), per_event(evs), spectrum(evs))
        if not runs:
            continue
        ref = a.names[0]
        nev = len(runs[ref][1])
        txt.append(f"\n================ {setup}: {nev} events, reference {ref} ================")
        txt.append("per event (mean +- error of the mean); difference to the reference +- error of the "
                   "per-event difference (relative)")
        for n, (s, pe, sp) in runs.items():
            txt.append(f"  {n}")
            for k, c in enumerate(cols):
                m, e = pe[:, k].mean(), pe[:, k].std(ddof=1) / np.sqrt(len(pe))
                line = f"    {c:20s} {m:9.3f} +- {e:6.3f}"
                if n != ref and len(pe) == len(runs[ref][1]):
                    d = pe[:, k] - runs[ref][1][:, k]
                    dm, de = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
                    rm = runs[ref][1][:, k].mean()
                    line += f"   diff {dm:+8.3f} +- {de:6.3f} ({dm / rm * 100:+.2f} +- {de / abs(rm) * 100:.2f} %)"
                txt.append(line)
        txt.append("  run summary: negative hadrons' energy factor (mean, min, max, passes above 1.2), fake "
                   "partons in the negative pass, retries, not hadronized")
        for n, (s, pe, sp) in runs.items():
            if "factor_mean" in s:
                txt.append(f"  {n:10s} factor ({s['factor_applied']}) {s['factor_mean']:.4f} "
                           f"[{s['factor_min']:.3f}, {s['factor_max']:.3f}] above 1.2 "
                           f"{s['factor_above']}/{s['factor_n']} ({s['factor_above'] / max(s['factor_n'], 1):.3f}); "
                           f"fakes neg {s['fakes_neg']} ({s['fakes_neg'] / s['events']:.2f}/ev); "
                           f"retries {s['retries']}; failed {s['failed']}+{s['failed_neg']}")
            for l in s["steps"]:
                txt.append(f"  {n:10s} {l}")
            for sign in "+-":
                acc = s.get("acc" + sign)
                if acc:
                    keys = ("in: partons", "in: thermal used", "pre-Pythia hadrons", "Pythia partons: fake",
                            "dropped", "out", "D recombination", "out - in")
                    txt.append(f"  {n:10s} energy account {sign} pass [GeV/event, mean (rms)]: " + "; ".join(
                        f"{k} {acc[k][0]:.2f} ({acc[k][1]:.2f})" for k in keys if k in acc))
        txt.append("  pos-neg dN/dpT per event, pT bins " + " ".join(f"{x:g}" for x in PT_BINS))
        for n, (s, pe, sp) in runs.items():
            r = ""
            if n != ref:
                r = "  ratio to ref " + " ".join(
                    f"{x:.3f}" if y != 0 else "-" for x, y in zip(sp[0] / np.where(runs[ref][2][0] == 0, 1,
                                                                                   runs[ref][2][0]), runs[ref][2][0]))
            txt.append(f"  {n:10s} " + " ".join(f"{v:.4g}" for v in sp[0]) + r)
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        ptc = 0.5 * (PT_BINS[1:] + PT_BINS[:-1])
        for n, (s, pe, sp) in runs.items():
            ax[0].errorbar(ptc, sp[0], sp[1], xerr=0.5 * np.diff(PT_BINS), fmt="o", ms=3, label=n)
            if n != ref:
                rr = runs[ref][2]
                ok = rr[0] > 0
                ratio = sp[0][ok] / rr[0][ok]
                err = ratio * np.sqrt((sp[1][ok] / np.where(sp[0][ok] == 0, 1, sp[0][ok])) ** 2 +
                                      (rr[1][ok] / rr[0][ok]) ** 2)
                ax[1].errorbar(ptc[ok], ratio, err, fmt="o", ms=3, label=f"{n} / {ref}")
        ax[0].set_xscale("log")
        ax[0].set_yscale("log")
        ax[0].set_xlabel("pT [GeV]")
        ax[0].set_ylabel("positive - negative dN/dpT per event")
        ax[0].set_title(setup)
        ax[0].legend(fontsize=8)
        ax[1].axhline(1, color="k", lw=0.8)
        ax[1].set_xscale("log")
        ax[1].set_ylim(0.5, 1.5)
        ax[1].set_xlabel("pT [GeV]")
        ax[1].set_title(f"{setup}: ratio to {ref} (errors uncorrelated)")
        ax[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"phase3_{setup}.png", dpi=100)
    (out / "phase3_summary.txt").write_text("\n".join(txt) + "\n")
    print("\n".join(txt))
    print(f"\nwrote {out}/phase3_summary.txt, phase3_<setup>.png")


if __name__ == "__main__":
    main()
