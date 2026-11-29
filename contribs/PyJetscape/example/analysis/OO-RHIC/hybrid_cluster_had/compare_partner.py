"""
hybrid_cluster_had/compare_partner.py -- phase 2 of Hybrid + cluster: the three partner choices of the
string repair (``<cluster_partner>`` nearest | min_mass | comoving) compared at fixed seeds, from the
output of ``run_partner_compare.sh``.

    python compare_partner.py OUTDIR [--out ../results/hybrid_cluster_had/partner] [--mmax 3.8]

For each setup (brick, O+O) and option:

* the phase 0 mass spectrum of the strings (diagnostic runs, cluster step off): two-parton strings by
  end type, the shower-thermal ones by the hardest parton's energy, the share below ``--mmax``;
* the chosen partners: energy and pT of the thermal ends of shower-thermal two-parton strings and of
  all thermal partons in the positive pass's strings, next to all sampled thermal partons
  (``HybridThermalHist`` lines);
* with the cluster step on: yields per event and pT spectra of the cluster hadrons (pstat +832), of all
  positive jet hadrons and of positive minus negative, and the run summaries (retries, failures,
  clusters, the partner statistics).

Writes ``partner_summary.txt`` and ``partner_<setup>.png`` to ``--out``. Model results; the errors are
Poisson errors of the counts.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cluster_mass_spectrum import EBINS, pair_class, read as read_strings  # noqa: E402

OPTIONS = ("nearest", "min_mass", "comoving")
SETUPS = ("brick", "oo")
CLUSTER = 832
ANSI = re.compile(r"\x1b\[[0-9;]*m")
#: charge of the stable charged hadrons and leptons for positive codes
CHARGED = {211: 1, 321: 1, 2212: 1, 11: -1, 13: -1, 3222: 1, 3112: -1, 3312: -1, 3334: -1}
PT_BINS = np.array([0., 0.5, 1., 1.5, 2., 3., 4., 6., 8., 12., 20., 40.])


def thermal_hists(log):
    """{(kind, var): counts} from the HybridThermalHist lines (50 bins, 0..5 GeV)"""
    out = {}
    for line in open(log, errors="replace"):
        if "HybridThermalHist" in line:
            x = ANSI.sub("", line).split("HybridThermalHist", 1)[1].split()
            out[(x[0], x[1])] = np.array(x[x.index("counts") + 1:], dtype=float)
    return out


def summary_lines(log):
    keep = ("summary:", "cluster step (all", "partner choice", "thermal partons in the positive",
            "cluster hadrons")
    return [ANSI.sub("", l).split("HybridHadronization:", 1)[1].strip()
            for l in open(log, errors="replace")
            if "HybridHadronization:" in l and any(k in l for k in keep)]


def hadrons_brick(path):
    """per event: arrays pid, pstat, E, px, py, pz"""
    evs, cur = [], None
    for line in open(path):
        if line.startswith("#"):
            if "Event" in line:
                cur = []
                evs.append(cur)
            continue
        x = line.split()
        cur.append([float(v) for v in x[1:7]])
    return [np.array(e).reshape(-1, 6) for e in evs]


def hadrons_oo(directory):
    import h5py
    import hdf5plugin  # noqa: F401
    f = next(Path(directory).glob("*_hadrons_jet_frag.h5"))
    with h5py.File(f) as h:
        pid, st, p = h["hadrons/pid"][:], h["hadrons/pstat"][:], h["hadrons/p"][:]
        off = h["hadrons/sample_offsets"][:]
    a = np.column_stack([pid, st, p]).astype(float)
    return [a[off[i]:off[i + 1]] for i in range(len(off) - 1)]


def charge(pid):
    return np.array([np.sign(p) * CHARGED.get(abs(int(p)), 0) for p in pid])


def hadron_stats(evs):
    a = np.concatenate(evs) if evs else np.zeros((0, 6))
    nev = len(evs)
    st = a[:, 1]
    pt = np.hypot(a[:, 3], a[:, 4])
    ch = charge(a[:, 0]) != 0
    res = {"nev": nev}
    for name, sel, w in (("cluster", st == CLUSTER, 1.), ("positive", st > 0, 1.),
                         ("pos_minus_neg", np.ones(len(st), bool), np.sign(st))):
        ww = np.broadcast_to(w, st.shape)[sel]
        res[name] = (ww.sum() / nev, np.sqrt(np.sum(ww ** 2)) / nev)
        res[name + "_ch"] = ((ww * ch[sel]).sum() / nev, np.sqrt(np.sum((ww * ch[sel]) ** 2)) / nev)
        h, _ = np.histogram(pt[sel], PT_BINS, weights=ww)
        h2, _ = np.histogram(pt[sel], PT_BINS, weights=ww ** 2)
        res[name + "_pt"] = (h / nev / np.diff(PT_BINS), np.sqrt(h2) / nev / np.diff(PT_BINS))
        res[name + "_meanpt"] = (pt[sel] * ww).sum() / max(ww.sum(), 1e-30)
    return res


def mass_table(d, mmax):
    c = pair_class(d)
    nev = len(np.unique(d["event"] * 1000 + d["sample"]))
    pos = d["positive"] == 1
    rows = {"nev": nev}
    for k, lab in enumerate(("sh-sh", "sh-th", "th-th")):
        m = d["m"][pos & (c == k)]
        rows[lab] = (len(m) / nev, np.mean(m < mmax) if len(m) else 0., np.median(m) if len(m) else 0.)
    rows["ebins"] = []
    for lo, hi in zip(EBINS[:-1], EBINS[1:]):
        m = d["m"][pos & (c == 1) & (d["emax"] >= lo) & (d["emax"] < hi)]
        rows["ebins"].append((lo, hi, len(m) / nev, np.median(m) if len(m) else 0.,
                              np.mean(m < mmax) if len(m) else 0.))
    return rows


def hist_mean(h):
    x = (np.arange(50) + 0.5) * 0.1
    return (h * x).sum() / max(h.sum(), 1e-30)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("outdir")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results" /
                                        "hybrid_cluster_had" / "partner"))
    p.add_argument("--mmax", type=float, default=3.8)
    a = p.parse_args()
    D = Path(a.outdir)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    txt = []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for setup in SETUPS:
        txt.append(f"\n================ {setup} ================")
        masses, therm, had = {}, {}, {}
        for o in OPTIONS:
            dlog, olog = D / f"{setup}_{o}_diag.log", D / f"{setup}_{o}_on.log"
            if not dlog.exists() or not olog.exists():
                txt.append(f"{o}: missing logs")
                continue
            d = read_strings([dlog])
            masses[o] = (d, mass_table(d, a.mmax))
            therm[o] = thermal_hists(dlog)
            evs = (hadrons_brick(D / f"brick_{o}_on_final_state_hadrons.dat") if setup == "brick"
                   else hadrons_oo(D / f"oo_{o}_on"))
            had[o] = hadron_stats(evs)
            txt.append(f"\n--- {o}")
            txt += ["  diag: " + l for l in summary_lines(dlog)]
            txt += ["  on:   " + l for l in summary_lines(olog)]
        if not masses:
            continue
        # mass table
        txt.append(f"\nphase 0, positive pass (cluster step off), {masses[OPTIONS[0]][1]['nev']} events: "
                   f"per event, share below {a.mmax} GeV, median [GeV]")
        txt.append(f"  {'option':9s} " + "  ".join(f"{c:>24s}" for c in ("sh-sh", "sh-th", "th-th")))
        for o, (d, t) in masses.items():
            txt.append(f"  {o:9s} " + "  ".join(f"{t[c][0]:7.2f} {t[c][1]:7.3f} {t[c][2]:7.3f}  "
                                                for c in ("sh-sh", "sh-th", "th-th")))
        txt.append("  sh-th by the hardest parton's energy: per event / median / share below mmax")
        for o, (d, t) in masses.items():
            txt.append(f"  {o:9s} " + "  ".join(f"[{lo:.0f},{hi:.0f}) {n:5.2f} {md:5.2f} {fr:5.3f}"
                                                for lo, hi, n, md, fr in t["ebins"]))
        # partners
        txt.append("\nthermal partons: mean energy / mean pT [GeV] (histograms 0..5 GeV)")
        for o, h in therm.items():
            row = []
            for k in ("sampled", "shth_end", "in_strings"):
                if (k, "E") in h:
                    row.append(f"{k} {hist_mean(h[(k, 'E')]):.3f} / {hist_mean(h[(k, 'pT')]):.3f} "
                               f"(N {int(h[(k, 'E')].sum())})")
            txt.append(f"  {o:9s} " + "; ".join(row))
        # hadrons
        txt.append(f"\ncluster step on, {had[OPTIONS[0]]['nev']} events: hadrons per event "
                   "(all / charged), mean pT [GeV]")
        for o, r in had.items():
            txt.append(f"  {o:9s} " + "; ".join(
                f"{n} {r[n][0]:.2f}+-{r[n][1]:.2f} / {r[n + '_ch'][0]:.2f}+-{r[n + '_ch'][1]:.2f} "
                f"<pT> {r[n + '_meanpt']:.3f}" for n in ("cluster", "positive", "pos_minus_neg")))
        txt.append("  pT bins: " + " ".join(f"{x:g}" for x in PT_BINS))
        for n in ("cluster", "pos_minus_neg"):
            for o, r in had.items():
                txt.append(f"  {n:13s} {o:9s} dN/dpT " + " ".join(f"{v:.3g}" for v in r[n + "_pt"][0]))
        # plots
        fig, ax = plt.subplots(2, 3, figsize=(16, 9))
        bins = np.linspace(0., 12., 49)
        for o, (d, t) in masses.items():
            c = pair_class(d)
            sel = (d["positive"] == 1) & (c == 1)
            ax[0, 0].hist(d["m"][sel], bins=bins, weights=np.full(sel.sum(), 1. / t["nev"]),
                          histtype="step", lw=1.6, label=o)
            for j, (lo, hi) in enumerate(((0., 5.), (10., np.inf))):
                s2 = sel & (d["emax"] >= lo) & (d["emax"] < hi)
                ax[0, 1].hist(d["m"][s2], bins=bins, weights=np.full(s2.sum(), 1. / t["nev"]),
                              histtype="step", lw=1.6, ls=("-", "--")[j],
                              label=f"{o}, E_max [{lo:.0f},{hi:.0f})")
        ax[0, 0].set_title(f"{setup}: shower-thermal two-parton strings (+ pass)")
        ax[0, 1].set_title(f"{setup}: the same by hardest parton energy")
        for x in ax[0, :2]:
            x.axvline(a.mmax, color="k", lw=0.8, ls=":")
            x.set_xlabel("string mass [GeV]")
            x.set_ylabel("per event per bin")
            x.legend(fontsize=8)
        xc = (np.arange(50) + 0.5) * 0.1
        first = True
        for o, h in therm.items():
            if ("shth_end", "E") not in h:
                continue
            if first and ("sampled", "E") in h:
                s = h[("sampled", "E")]
                ax[0, 2].step(xc, s / max(s.sum(), 1) / 0.1, where="mid", color="k", label="all sampled")
                first = False
            s = h[("shth_end", "E")]
            ax[0, 2].step(xc, s / max(s.sum(), 1) / 0.1, where="mid", label=f"{o}: shower-thermal ends")
        ax[0, 2].set_yscale("log")
        ax[0, 2].set_title(f"{setup}: thermal partner energy (normalised)")
        ax[0, 2].set_xlabel("E [GeV]")
        ax[0, 2].legend(fontsize=8)
        ptc = 0.5 * (PT_BINS[1:] + PT_BINS[:-1])
        for j, n in enumerate(("cluster", "positive", "pos_minus_neg")):
            for o, r in had.items():
                y, e = r[n + "_pt"]
                ax[1, j].errorbar(ptc, y, e, xerr=0.5 * np.diff(PT_BINS), fmt="o", ms=3, label=o)
            ax[1, j].set_xscale("log")
            ax[1, j].set_yscale("symlog", linthresh=1e-3)
            ax[1, j].set_title(f"{setup}, cluster step on: {n} hadrons")
            ax[1, j].set_xlabel("pT [GeV]")
            ax[1, j].set_ylabel("dN/dpT per event")
            ax[1, j].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"partner_{setup}.png", dpi=100)
    (out / "partner_summary.txt").write_text("\n".join(txt) + "\n")
    print("\n".join(txt))
    print(f"\nwrote {out}/partner_summary.txt, partner_<setup>.png")


if __name__ == "__main__":
    main()
