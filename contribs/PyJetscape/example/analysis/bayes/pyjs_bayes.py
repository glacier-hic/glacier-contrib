#!/usr/bin/env python3
"""pyjs_bayes.py -- PyJetscape <-> GPBayesTools-HIC: design points as user XMLs, their R_AA as emulator input.

The calibration is described by a spec (spec_hard_2d.yaml): the parameters with the XML elements each one
sets, the settings fixed for every point, how a point is run, and the observables with the data.

    python pyjs_bayes.py design  spec.yaml --npoints 120 --seed 1 --out DESIGN      # Latin hypercube -> points + XMLs
    python pyjs_bayes.py design  spec.yaml --npoints 30 --seed 2 --set validation --out DESIGN
    python pyjs_bayes.py xml     spec.yaml --points batch2.tsv --set b2 --out DESIGN  # any points (active learning)
    python pyjs_bayes.py collect spec.yaml --out DESIGN [--set main --set b2]          # results -> training pickles
    python pyjs_bayes.py expdata spec.yaml --out DESIGN                                # data -> exp pickle + covariance

Outputs in DESIGN (GPBayesTools-HIC's formats, https://github.com/Hendrik1704/GPBayesTools-HIC):
    parameters.txt                    the parameter file (name: label, min, max) for Design, EmulatorBAND, Chain
    <set>.tsv                         the points of a set (design-space values; ln-scaled parameters as ln)
    <set>/parameter_NNN               one file per point ("name value" lines), as GPBayesTools' Design writes
    xml/<set>_NNN.xml                 the user XML of each point (base XML + fixed settings + the point)
    commands_<set>.sh                 run_validation.sh and auau_raa.py for every point
    training_<group>.pkl              {"<i>": {"parameter": theta, "obs": [[values], [stat errors]]}} per group
    training_index.json               which point is which key, and the observables of every group
    expdata.pkl, expdata_cov.npy      the data in the groups' order, and its full covariance
    obs_index.json                    one entry per element of the observable vector (group, model, bin, data)

GPBayesTools' Chain builds a diagonal covariance from expdata.pkl; use_full_covariance() puts the full one in.
The tool needs numpy and PyYAML (and scipy for design); it does not import GPBayesTools.  Model results, not vetted.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import pickle
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

FRAME_DTAU = 0.1   # free streaming's frames are joined to MUSIC's every 0.1 fm/c ((taus - tauj) / ntau)


# ---------------------------------------------------------------------------------------------- the spec

class Spec:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.dir = self.path.parent
        d = yaml.safe_load(self.path.read_text())
        self.name = d["name"]
        self.base_xml = self._p(d["base_xml"])
        self.fixed = d.get("fixed") or {}
        self.params = d["parameters"]
        for p in self.params:
            p.setdefault("scale", "lin")
            if p["scale"] not in ("lin", "ln"):
                sys.exit(f"{p['name']}: scale is lin or ln, not {p['scale']}")
            if not p["min"] < p["max"]:
                sys.exit(f"{p['name']}: min must be below max")
        self.names = [p["name"] for p in self.params]
        self.run = d.get("run") or {}
        self.observables = d.get("observables") or []
        self.groups = list(dict.fromkeys(o["group"] for o in self.observables))

    def _p(self, rel):
        return (self.dir / rel).resolve()

    @property
    def lo(self):
        return np.array([p["min"] for p in self.params], float)

    @property
    def hi(self):
        return np.array([p["max"] for p in self.params], float)

    def xml_values(self, theta):
        """Design-space point -> {xml path: value} (ln-scaled parameters exponentiated)."""
        out = {}
        for p, v in zip(self.params, theta):
            val = math.exp(v) if p["scale"] == "ln" else float(v)
            for path in p["xml"]:
                out[path] = val
        return out


def write_parameter_file(spec, out):
    """GPBayesTools-HIC's parameter file: 'name: label, min, max' (labels without commas)."""
    lines = [f"# {spec.name}: {spec.path.name}; ln-scaled parameters are given as ln(value)"]
    for p in spec.params:
        lines.append(f"{p['name']}: {p.get('label', p['name']).replace(',', ' ')}, {p['min']}, {p['max']}")
    (out / "parameters.txt").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------------------------- XML

def set_path(root, path, value):
    """Set <jetscape>/path (text) or path@attr (attribute); create missing elements for text."""
    path, _, attr = path.partition("@")
    node = root.find(path)
    if node is None:
        if attr:
            raise KeyError(f"{path}: element missing for attribute {attr}")
        node = root
        for tag in path.split("/"):
            nxt = node.find(tag)
            node = nxt if nxt is not None else ET.SubElement(node, tag)
    if attr:
        node.set(attr, _fmt(value))
    else:
        node.text = f" {_fmt(value)} "


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def snap_free_streaming(root, notes):
    """If taus moved: keep free streaming's frames 0.1 fm/c apart (taus = tauj + k * 0.1, ntau = k) and
    MUSIC's tau0 = taus.  Returns the taus used (None without free streaming)."""
    pre = root.find("Preequilibrium")
    fs = root.find("Preequilibrium/FreestreamMilne")
    if pre is None or fs is None or pre.find("taus") is None:
        return None
    tauj = float(pre.findtext("tauj", "0"))
    taus = float(pre.findtext("taus"))
    k = max(1, round((taus - tauj) / FRAME_DTAU))
    snapped = tauj + k * FRAME_DTAU
    if abs(snapped - taus) > 1e-9:
        notes.append(f"taus {taus:.4g} -> {snapped:.4g} (frames {FRAME_DTAU} fm/c apart)")
    set_path(root, "Preequilibrium/taus", round(snapped, 6))
    set_path(root, "Preequilibrium/FreestreamMilne/ntau", k)
    music = root.find("Hydro/MUSIC")
    if music is not None and music.find("Initial_time_tau_0") is not None:
        set_path(root, "Hydro/MUSIC/Initial_time_tau_0", round(snapped, 6))
    return snapped


def point_xml(spec, theta):
    root = copy.deepcopy(ET.parse(spec.base_xml).getroot())
    for path, val in spec.fixed.items():
        set_path(root, path, val)
    for path, val in spec.xml_values(theta).items():
        set_path(root, path, val)
    notes = []
    snapped = snap_free_streaming(root, notes)
    theta = np.array(theta, float)
    for i, p in enumerate(spec.params):          # record the taus actually used
        if snapped is not None and "Preequilibrium/taus" in p["xml"]:
            theta[i] = math.log(snapped) if p["scale"] == "ln" else snapped
    return root, theta, notes


# ---------------------------------------------------------------------------------------------- points

def read_points(path):
    rows = [l.rstrip("\n").split("\t") for l in Path(path).read_text().splitlines() if l and not l.startswith("#")]
    head, body = rows[0], rows[1:]
    if head[0] != "point":
        sys.exit(f"{path}: first column must be 'point'")
    return head[1:], [r[0] for r in body], np.array([[float(x) for x in r[1:]] for r in body])


def write_points(path, names, ids, arr):
    lines = ["\t".join(["point"] + names)]
    lines += ["\t".join([i] + [f"{v:.8g}" for v in row]) for i, row in zip(ids, arr)]
    Path(path).write_text("\n".join(lines) + "\n")


def latin_hypercube(spec, n, seed):
    from scipy.stats import qmc
    u = qmc.LatinHypercube(d=len(spec.params), optimization="random-cd", seed=seed).random(n)
    return spec.lo + (spec.hi - spec.lo) * u


def emit_set(spec, out, set_name, arr):
    """Points -> <set>.tsv, <set>/parameter_NNN, xml/<set>_NNN.xml, commands_<set>.sh."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "xml").mkdir(exist_ok=True)
    (out / set_name).mkdir(exist_ok=True)
    write_parameter_file(spec, out)
    width = max(3, len(str(len(arr) - 1)))
    ids, used = [], []
    for i, theta in enumerate(arr):
        if np.any(theta < spec.lo) or np.any(theta > spec.hi):
            print(f"warning: {set_name} point {i} outside the prior box", file=sys.stderr)
        pid = f"{set_name}_{i:0{width}d}"
        root, theta_used, notes = point_xml(spec, theta)
        ET.ElementTree(root).write(out / "xml" / f"{pid}.xml", encoding="unicode", xml_declaration=True)
        (out / set_name / f"parameter_{i:0{width}d}").write_text(
            "".join(f"{n} {v:.8g}\n" for n, v in zip(spec.names, theta_used)))
        for n in notes:
            print(f"{pid}: {n}")
        ids.append(pid)
        used.append(theta_used)
    write_points(out / f"{set_name}.tsv", spec.names, ids, np.array(used))
    write_commands(spec, out, set_name, ids)
    print(f"{set_name}: {len(ids)} points -> {out}/{set_name}.tsv, xml/, commands_{set_name}.sh")


def write_commands(spec, out, set_name, ids):
    r = spec.run
    vdir = spec._p(r.get("validation_dir", "../AuAu-RHIC"))
    medium = r.get("medium", "2d")
    parts = " ".join(r.get("parts", ["a", "b", "c"]))
    vopts = " ".join(r.get("validation_options", []))
    dopts = " ".join(r.get("driver_options", []))
    sub = "run1_2d" if medium == "2d" else "run1"
    lines = ["#!/usr/bin/env bash",
             f"# {spec.name}, set {set_name}: run every point, then its R_AA (auau_raa.py -> results/).",
             "# Set DOUT (output root of the samples) and PP19_ROOT (the p+p reference) first.  Finished",
             "# jobs are skipped when a line runs again.  Model results, not vetted.",
             "set -euo pipefail",
             ': "${DOUT:?set DOUT}" "${PP19_ROOT:?set PP19_ROOT}"',
             f"cd {vdir}"]
    for pid in ids:
        xmlp = (out / "xml" / f"{pid}.xml").resolve()
        lines.append(f"./run_validation.sh --medium {medium} --out \"$DOUT/{pid}\" {vopts} {parts} "
                     f"-- --user-xml {xmlp} {dopts}".rstrip())
        lines.append(f"python auau_raa.py --medium {medium} --auau-glob \"$DOUT/{pid}/{sub}/*/*_hadrons_jet_frag.h5\" "
                     f"--tag bayes_{spec.name}_{pid}")
    p = out / f"commands_{set_name}.sh"
    p.write_text("\n".join(lines) + "\n")
    p.chmod(0o755)


# ---------------------------------------------------------------------------------------------- model output

def _bin_index(raa, key, lo, hi):
    """Index of the bin [lo, hi] of raa/<key> (auau_raa.py's JSON), None if it has no such bin."""
    if key not in raa:
        return None
    e = raa[key]["edges"]
    for i in range(len(e) - 1):
        if abs(e[i] - lo) < 1e-6 and abs(e[i + 1] - hi) < 1e-6:
            return i
    return None


def results_path(spec, out, pid):
    vdir = spec._p((spec.run or {}).get("validation_dir", "../AuAu-RHIC"))
    return vdir / "results" / f"auau_raa_bayes_{spec.name}_{pid}.json"


def collect(spec, out, sets, data_bins):
    """Results of every point of the sets -> training_<group>.pkl (only bins that also have data)."""
    per_group = {g: {} for g in spec.groups}
    index = {"spec": str(spec.path), "parameters": spec.names, "points": {}, "groups": {}}
    k = 0
    for s in sets:
        _, ids, arr = read_points(out / f"{s}.tsv")
        for pid, theta in zip(ids, arr):
            f = results_path(spec, out, pid)
            if not f.exists():
                print(f"{pid}: no {f.name} -- skipped")
                continue
            raa = json.loads(f.read_text())["raa"]
            vecs, bad = {g: ([], []) for g in spec.groups}, []
            for g, key, lo, hi in data_bins.order:          # the data's order: model and data line up
                i = _bin_index(raa, key, lo, hi)
                if i is None:
                    bad.append(f"{key} {lo}-{hi} missing")
                    continue
                v, e = raa[key]["raa"][i], raa[key]["err"][i]
                if not (v is not None and e is not None and np.isfinite(v) and np.isfinite(e) and e > 0):
                    bad.append(f"{key} {lo}-{hi}: {v} +- {e}")
                vecs[g][0].append(v)
                vecs[g][1].append(e)
            if bad:
                print(f"{pid}: {', '.join(bad[:4])}{' ...' if len(bad) > 4 else ''} -- skipped")
                continue
            for g, (v, e) in vecs.items():
                per_group[g][str(k)] = {"parameter": np.array(theta, float), "obs": np.array([v, e], float)}
            index["points"][str(k)] = pid
            k += 1
    for g, d in per_group.items():
        with open(out / f"training_{g}.pkl", "wb") as fp:
            pickle.dump(d, fp)
        rel = np.array([np.max(np.abs(x["obs"][1] / x["obs"][0])) for x in d.values()]) if d else np.array([])
        index["groups"][g] = [{"model": m, "lo": lo, "hi": hi} for (gg, m, lo, hi) in data_bins.order if gg == g]
        if len(rel):
            print(f"training_{g}.pkl: {len(d)} points x {len(index['groups'][g])} observables; max rel. stat. error "
                  f"per point: median {np.median(rel):.3f}, max {rel.max():.3f}"
                  + ("  <- above GPBayesTools' default cut 0.1: pass max_rel_uncertainty_data" if rel.max() > 0.1 else ""))
    (out / "training_index.json").write_text(json.dumps(index, indent=1))


# ---------------------------------------------------------------------------------------------- data

def data_points(o, base):
    """The data of one observable entry -> list of dicts lo, hi, value, uncorr, corr (fully), length."""
    d = json.loads(base._p(o["data"]["file"]).read_text())
    kind = o["data"]["kind"]
    sym = lambda p, k: 0.5 * (p.get(k + "_hi", 0.0) + p.get(k + "_lo", 0.0))
    pts = []
    if kind == "phenix_pi0":
        for p in d["points"]:
            pts.append(dict(lo=p["lo"], hi=p["hi"], value=p["value"], uncorr=p["stat"], corr=0.0, length=p["syst_B"]))
    elif kind == "star_pion":
        for p in d["pion"]["points"]:
            pts.append(dict(lo=p["lo"], hi=p["hi"], value=p["value"], uncorr=p["stat"], corr=0.0, length=p["syst"]))
    elif kind == "star_hadron":
        for p in d["hadron"]["centrality"][o["data"]["centrality"]]:
            pts.append(dict(lo=p["lo"], hi=p["hi"], value=p["value"], uncorr=p["stat_syst"], corr=0.0, length=0.0))
    elif kind == "star_chjet":
        for p in d["centrality"][o["data"]["centrality"]][o["data"]["R"]]:
            if o["data"].get("unbiased_only") and p.get("kind") != "unbiased":
                continue
            pts.append(dict(lo=p["lo"], hi=p["hi"], value=p["value"], uncorr=sym(p, "stat"),
                            corr=sym(p, "sys_corr"), length=sym(p, "sys_shape")))
    else:
        sys.exit(f"unknown data kind {kind}")
    return pts


class DataBins:
    """The (model key, lo, hi) bins that have data, in the order of the observable vector."""
    def __init__(self, spec):
        self.order, self.points = [], {}
        for g in spec.groups:
            for o in spec.observables:
                if o["group"] != g:
                    continue
                lo_pt, hi_pt = o.get("pt", (-1e9, 1e9))
                for p in data_points(o, spec):
                    if lo_pt - 1e-9 <= p["lo"] and p["hi"] <= hi_pt + 1e-9:
                        key = (o["model"], p["lo"], p["hi"])
                        self.order.append((g, o["model"], p["lo"], p["hi"]))
                        self.points[key] = (o, p)

    def __contains__(self, key):
        return key in self.points


def covariance(spec, bins):
    n = len(bins.order)
    cov = np.zeros((n, n))
    val = np.zeros(n)
    blocks = {}
    for i, (g, m, lo, hi) in enumerate(bins.order):
        blocks.setdefault(m, []).append(i)
    for m, idx in blocks.items():
        o = bins.points[(m, bins.order[idx[0]][2], bins.order[idx[0]][3])][0]
        pts = [bins.points[(m, bins.order[i][2], bins.order[i][3])][1] for i in idx]
        v = np.array([p["value"] for p in pts])
        un = np.array([p["uncorr"] for p in pts])
        co = np.array([p["corr"] for p in pts]) + o.get("norm", 0.0) * v
        le = np.array([p["length"] for p in pts])
        x = np.array([0.5 * (p["lo"] + p["hi"]) for p in pts])
        x = (x - x.min()) / (x.max() - x.min()) if len(x) > 1 else np.zeros_like(x)
        ell = o.get("corr_length", 0.2)
        if ell is None:
            rho = np.ones((len(x), len(x)))
        elif ell == 0:
            rho = np.eye(len(x))
        else:
            rho = np.exp(-(np.abs(x[:, None] - x[None, :]) / ell) ** 1.9)
        c = np.diag(un ** 2) + np.outer(co, co) + rho * np.outer(le, le)
        ix = np.ix_(idx, idx)
        cov[ix] = c
        val[idx] = v
    return val, cov


def expdata(spec, out):
    bins = DataBins(spec)
    val, cov = covariance(spec, bins)
    err = np.sqrt(np.diag(cov))
    with open(out / "expdata.pkl", "wb") as fp:
        pickle.dump({"0": {"obs": np.array([val, err])}}, fp)
    np.save(out / "expdata_cov.npy", cov)
    (out / "obs_index.json").write_text(json.dumps(
        [{"group": g, "model": m, "lo": lo, "hi": hi, "data": float(v), "err": float(e)}
         for (g, m, lo, hi), v, e in zip(bins.order, val, err)], indent=1))
    np.linalg.cholesky(cov)            # fails loudly if the covariance is not positive definite
    print(f"expdata.pkl, expdata_cov.npy: {len(val)} observables in groups {', '.join(spec.groups)}")
    return bins


def use_full_covariance(chain, design_dir):
    """Give a GPBayesTools-HIC Chain the full data covariance (its reader builds a diagonal one)."""
    cov = np.load(Path(design_dir) / "expdata_cov.npy")
    if cov.shape != chain.expdata_cov.shape:
        raise ValueError(f"covariance {cov.shape} vs the chain's {chain.expdata_cov.shape}")
    chain.expdata_cov = cov
    return chain


# ---------------------------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("design", "xml", "collect", "expdata"):
        s = sub.add_parser(name)
        s.add_argument("spec")
        s.add_argument("--out", required=True, help="the design directory")
        if name == "design":
            s.add_argument("--npoints", type=int, required=True)
            s.add_argument("--seed", type=int, required=True)
            s.add_argument("--set", default="main", dest="set_name")
        if name == "xml":
            s.add_argument("--points", required=True, help="TSV: point, then one column per parameter (spec order)")
            s.add_argument("--set", required=True, dest="set_name")
        if name == "collect":
            s.add_argument("--set", action="append", default=None, dest="sets",
                           help="point sets to collect (default: main)")
    a = ap.parse_args(argv)
    spec = Spec(a.spec)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "design":
        emit_set(spec, out, a.set_name, latin_hypercube(spec, a.npoints, a.seed))
    elif a.cmd == "xml":
        names, _, arr = read_points(a.points)
        if names != spec.names:
            sys.exit(f"{a.points}: columns {names}, the spec has {spec.names}")
        emit_set(spec, out, a.set_name, arr)
    elif a.cmd == "collect":
        collect(spec, out, a.sets or ["main"], DataBins(spec))
    elif a.cmd == "expdata":
        expdata(spec, out)


if __name__ == "__main__":
    main()
