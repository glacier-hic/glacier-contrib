#!/usr/bin/env python3
"""
example/analysis/OO-RHIC/hybrid_thermal_return/stageD_tables.py

Stage D tables (GB10, pTHat 20-22 GeV, central Au+Au, seeds 967001-967004): the iColored surface closure (IB main,
IA, IC variants) against Hybrid with deposition (H), Hybrid without recombination (HR), Colorless with deposition (D)
and iColored as is with deposition (F), from models_compare.py (groups stageD, stageD_null, stageD_pp) and models_z.py
(--multi stageD, stageD_pp), plus the colour audits per event of the iColored files (beam ends, fallbacks).

    python stageD_tables.py BASE            # reads BASE/results/stageD*.json, writes BASE/results/stageD_tables.md

Model results, not vetted.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

MEDIUM = ("-841", "-842", "843")       # return classes: partners, holes, deposited partons
PP_OF = {"H": "PH", "HR": "PHR", "D": "PPC", "F": "PPE", "IB": "PPE", "IA": "PPE", "IC": "PPE"}
LABEL = {"H": "Hybrid + dep. 2 GeV", "HR": "Hybrid, no recombination", "D": "Colorless + dep.",
         "F": "iColored as is + dep.", "IB": "iColored surface B (main)", "IA": "iColored surface A (bridge)",
         "IC": "iColored surface C (reconnect)"}


def mv(o, k):
    return np.asarray(o[k][0], float), np.asarray(o[k][1], float)


def fmt(m, e, d=2):
    return f"{m:.{d}f} ± {e:.{d}f}"


def jet_medium(o):
    """Net charged |eta|<1 spectra of the jet part (module hadrons) and the medium part (returns)."""
    spec, _ = mv(o, "spec")
    med = np.zeros_like(spec)
    for c in MEDIUM:
        if f"cls{c}" in o:
            med += np.asarray(o[f"cls{c}"][0], float)
    return spec - med, med


def audit_events(base, v, seeds):
    """Per-event colour audits of an iColored file (MOD/<v>_seed<s>_hadrons_jet_frag.h5)."""
    import h5py
    import hdf5plugin  # noqa: F401
    rows = {}
    for s in seeds:
        p = os.path.join(base, f"MOD/{v}_seed{s}_hadrons_jet_frag.h5")
        if not os.path.exists(p):
            return None
        with h5py.File(p) as f:
            n = int(f.attrs["nunits_written"])
            for k in f["units"]:
                if k.startswith("colour_"):
                    rows.setdefault(k[7:], []).append(f[f"units/{k}"][:n].astype(float))
    return {k: np.concatenate(x) for k, x in rows.items()}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    base = argv[0]
    R = os.path.join(base, "results")
    real = json.load(open(os.path.join(R, "stageD.json")))
    null = json.load(open(os.path.join(R, "stageD_null.json")))
    pp = json.load(open(os.path.join(R, "stageD_pp.json")))
    z = json.load(open(os.path.join(R, "stageD_z.json")))["models"]
    zpp = json.load(open(os.path.join(R, "stageD_ppz.json")))["models"]
    edges = np.array(real["pt_edges"])
    hi3 = edges[:-1] >= 3.0
    pp14 = (edges[:-1] >= 1.0) & (edges[1:] <= 4.0)
    seeds = real["seeds"]
    V = [v for v in ("H", "HR", "D", "F", "IB", "IA", "IC") if v in real["variants"]]
    L = [f"# Stage D tables (GB10, pTHat 20-22 GeV, central Au+Au 200 GeV, seeds {seeds[0]}-{seeds[-1]}, "
         f"{real['events']} events, n_frag 2)", "",
         "Net = positive minus negative hadrons, charged, |eta| < 1, per event; errors are standard errors over events. "
         "Jet part = the module's own hadrons; medium part = the surface returns (-841 partners, -842 holes, "
         "+843 deposited partons). Model results, not vetted.", ""]

    # --- table 1: overview
    L += ["## Overview", "",
          "| variant | net charged | jet part | medium part | net E [GeV] | partners / event (GeV) | net above 3 GeV | "
          "ratio to p+p above 3 GeV | net p/π 1-4 GeV | null test (truth 0) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for v in V:
        o = real["variants"][v]
        m, e = mv(o, "net_ch_mid")
        jet, med = jet_medium(o)
        E = mv(o, "netE")
        sp, se = mv(o, "spec")
        y3 = sp[hi3].sum()
        y3e = np.sqrt((se[hi3] ** 2).sum())
        ppo = pp["variants"].get(PP_OF[v])
        r3 = ""
        if ppo:
            ps, pe = mv(ppo, "spec")
            p3, p3e = ps[hi3].sum(), np.sqrt((pe[hi3] ** 2).sum())
            r = y3 / p3
            r3 = fmt(r, r * np.hypot(y3e / max(y3, 1e-12), p3e / max(p3, 1e-12)))
        pr, pi = np.asarray(o["spec_p"][0])[pp14].sum(), np.asarray(o["spec_pi"][0])[pp14].sum()
        part = o.get("partners_n")
        pe_ = o.get("partners_E")
        if v in ("IB", "IA", "IC"):
            A = audit_events(base, v, seeds)
            part = [A["surface_partners"].mean(), A["surface_partners"].std() / np.sqrt(len(A["surface_partners"]))]
            pe_ = [A["surface_partner_energy"].mean(), 0]
        elif v in ("D", "F"):
            part, pe_ = [0, 0], [0, 0]
        nv = null["variants"].get(v)
        nt = fmt(*mv(nv, "net_ch_mid")) if nv else "not run"
        L.append(f"| {v}: {LABEL[v]} | {fmt(m, e)} | {jet.sum():.2f} | {med.sum():.2f} | {E[0]:.1f} ± {E[1]:.1f} | "
                 f"{part[0]:.2f} ({pe_[0]:.1f}) | {fmt(y3, y3e, 3)} | {r3} | {pr / pi if pi else float('nan'):.3f} | {nt} |")
    L.append("")

    # --- table 2: colour closure of the iColored variants, beam ends prominent
    L += ["## iColored colour closure per event (beam ends first)", "",
          "Medium end: an open colour line of a surviving parton whose other end is a deposited parton or a hole. Beam "
          "end: any other open line (no remnants in these runs). F (as is) cannot tell them apart; its input has the "
          "same open lines as IB's, so IB's split applies to F's events too.", "",
          "| variant | beam ends | medium ends | joined pairs (medium) | thermal partners | partner E [GeV] | "
          "within-shower joins (fallback chain) | cross-shower joins | soft end partons | medium ends to fallbacks | "
          "events with a cross-shower join or soft end | retries |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in ("F", "IB", "IA", "IC"):
        A = audit_events(base, v, seeds)
        if A is None:
            L.append(f"| {v} | missing |")
            continue
        fb = ((A["reconnected_cross"] > 0) | (A["fakes"] > 0)).mean()
        g = lambda k: A[k].mean() if k in A else float("nan")      # noqa: E731
        if v == "F":   # no medium/beam split, no partners: every open end goes to the fallback chain
            head = (f"| (as IB) | (as IB); open ends {g('unpaired_col') + g('unpaired_acol'):.2f} | - | 0 | 0 | ")
            unc = "all"
        else:
            head = (f"| {g('beam_ends'):.2f} | {g('medium_ends'):.2f} | {g('bridged'):.2f} | "
                    f"{g('surface_partners'):.2f} | {g('surface_partner_energy'):.2f} | ")
            unc = f"{g('medium_unclosed'):.3f}"
        L.append(f"| {v}: {LABEL[v]} " + head + f"{g('reconnected'):.2f} | {g('reconnected_cross'):.2f} | "
                 f"{g('fakes'):.2f} | {unc} | {100 * fb:.0f} % | {g('retries'):.3f} |")
    L.append("")

    # --- table 3: spectra
    bins = [f"{edges[i]:g}-{edges[i + 1]:g}" for i in range(len(edges) - 1)]
    L += ["## Net charged |eta| < 1 per event in pT bins [GeV]: total / jet part / medium part", "",
          "| variant | " + " | ".join(bins) + " |", "|---|" + "---|" * len(bins)]
    for v in V:
        o = real["variants"][v]
        sp, se = mv(o, "spec")
        jet, med = jet_medium(o)
        L.append(f"| {v} total | " + " | ".join(f"{a:.3f} ± {b:.3f}" for a, b in zip(sp, se)) + " |")
        L.append(f"| {v} jet | " + " | ".join(f"{a:.3f}" for a in jet) + " |")
        L.append(f"| {v} medium | " + " | ".join(f"{a:.3f}" for a in med) + " |")
    for k, o in pp["variants"].items():
        sp, se = mv(o, "spec")
        L.append(f"| p+p {k} | " + " | ".join(f"{a:.3f} ± {b:.3f}" for a, b in zip(sp, se)) + " |")
    L.append("")

    # --- table 4: chemistry
    L += ["## Net p/π and K/π (charged, |eta| < 1) in pT bins", "", "| variant | ratio | " + " | ".join(bins[2:9]) + " |",
          "|---|---|" + "---|" * 7]
    for v in V + list(pp["variants"]):
        o = (real["variants"].get(v) or pp["variants"][v])
        pi = np.asarray(o["spec_pi"][0])
        for nm in ("p", "K"):
            x = np.asarray(o[f"spec_{nm}"][0])
            L.append(f"| {v} | {nm}/π | " + " | ".join(f"{x[i] / pi[i]:.3f}" if pi[i] else "-" for i in range(2, 9)) + " |")
    L.append("")

    # --- table 5: leading-hadron momentum fraction
    L += ["## Leading charged hadron within ΔR < 0.4 of the leading parton (models_z.py)", "",
          "| variant | parton pT | n | <z_lead> | P(z_lead > 0.6) | f_cone |", "|---|---|---|---|---|---|"]
    for src in (z, zpp):
        for name, d in src.items():
            for pb, x in d.items():
                if x["n_partons"]:
                    L.append(f"| {name} | {pb} | {x['n_partons']} | {fmt(*x['zlead_mean'], 3)} | "
                             f"{fmt(*x['zlead_gt06'], 3)} | {fmt(*x['fcone'], 3)} |")
    L.append("")

    # --- table 6: null test per bin
    L += ["## Null test (holes and positive copies; truth 0): net charged |eta| < 1 per event", "",
          "| variant | total | " + " | ".join(bins[:9]) + " |", "|---|---|" + "---|" * 9]
    for v, o in null["variants"].items():
        sp, se = mv(o, "spec")
        L.append(f"| {v} | {fmt(*mv(o, 'net_ch_mid'))} | " + " | ".join(f"{a:.3f}" for a in sp[:9]) + " |")
    L.append("")
    out = os.path.join(R, "stageD_tables.md")
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
