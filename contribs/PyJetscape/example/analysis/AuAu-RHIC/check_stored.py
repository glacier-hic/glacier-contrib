#!/usr/bin/env python3
"""
analysis/AuAu-RHIC/check_stored.py -- compare a job made again (run_validation.sh, the same part and seed)
with the stored file of that job, dataset group by dataset group, and replay the stored hadronization.

    python check_stored.py NEW_hadrons_jet_frag.h5 STORED_hadrons_jet_frag.h5 [--build DIR] [--replay|--no-replay]

What "identical" means.  Everything before the hadronization (partons, initiators, the per-event records)
repeats bit for bit for the same seed and settings, in the same build environment.  The hadrons repeat when
the job also has the stored file's identifier: the drivers (run_prod_jet_single.py, run_prod_vacuum.py)
seed Colorless per event from the job's file identifier, a new random UUID per run unless --file-uuid
gives one (seed_scheme production_file).

- NEW made with --file-uuid STORED (the same source_uuid): a plain comparison, every dataset group must be
  identical (hadrons and units/seed included); the attributes that legitimately differ (host, paths, wall
  time, the reuse record) are listed.
- NEW made without it (another source_uuid): the hadrons and units/seed differ by construction; the replay
  hadronizes the NEW file's partons on this build with the STORED file's hadronization settings and seeds,
  which must give the STORED hadrons exactly (for files made elsewhere, or before --file-uuid).

Groups: partons (kinematics: every column but col/acol; colour: col, acol), initiators, units, hadrons, the
replay.  Exit status 1 if anything that should repeat differs (the colour columns are reported only: LBT's
colour tags are off by default since hadronization_fixes, and Colorless does not read them).  Files made in
another build environment (another machine or container) are not reproduced: the Pythia event sequences
diverge there.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np


def datasets(f, pre=""):
    out = {}
    for k, v in f.items():
        if isinstance(v, h5py.Group):
            out.update(datasets(v, pre + k + "/"))
        else:
            out[pre + k] = v
    return out


def same(x, y):
    return x.shape == y.shape and np.array_equal(x, y, equal_nan=x.dtype.kind == "f")


def compare(new, old, same_uuid=False):
    """{group: (identical, detail)} for the dataset groups."""
    A, B = datasets(new), datasets(old)
    res = {}
    only = sorted(set(A) ^ set(B))
    if only:
        res["layout"] = (False, "only in one file: " + ", ".join(only[:8]))
    if "partons/data" in A and "partons/data" in B:
        pa, pb = A["partons/data"][()], B["partons/data"][()]
        if pa.shape != pb.shape:
            res["partons"] = (False, f"shapes {pa.shape} {pb.shape}")
        else:
            kin = [c for c in range(pa.shape[1]) if c not in (12, 13)]
            res["partons (kinematics, status, positions)"] = (same(pa[:, kin], pb[:, kin]) and
                                                              same(A["partons/offsets"][()], B["partons/offsets"][()]), "")
            dc = (pa[:, 12] != pb[:, 12]) | (pa[:, 13] != pb[:, 13])
            res["partons (colour tags col, acol)"] = (not dc.any(), f"{int(dc.sum())} of {len(pa)} rows differ" if dc.any() else "")
    for grp in ("initiators",):
        ks = [k for k in A if k.startswith(grp + "/") and k in B]
        if ks:
            bad = [k for k in ks if not same(A[k][()], B[k][()])]
            res[grp] = (not bad, ", ".join(bad))
    ks = [k for k in A if k.startswith("units/") and k in B and (same_uuid or k != "units/seed")]
    bad = [k for k in ks if not same(A[k][()], B[k][()])]
    res[f"units ({len(ks)} datasets{'' if same_uuid else ', without seed'})"] = (not bad, ", ".join(bad[:8]))
    ks = [k for k in A if k.startswith("hadrons/") and k in B]
    bad = [k for k in ks if not same(A[k][()], B[k][()])]
    if same_uuid:
        res[f"hadrons ({len(ks)} datasets, the same file identifier)"] = (not bad, ", ".join(bad))
    else:
        res["hadrons (plain rerun)"] = (not bad, "differ as expected: new file identifier, new Colorless "
                                        "seeds (rerun with -- --file-uuid STORED for a plain comparison)" if bad else "")
    return res


def attr_diff(new, old):
    """The root attributes that differ (names only)."""
    a, b = dict(new.attrs), dict(old.attrs)
    def eq(x, y):
        try:
            return bool(np.array_equal(np.asarray(x), np.asarray(y)))
        except Exception:
            return str(x) == str(y)
    return sorted(k for k in set(a) | set(b) if k not in a or k not in b or not eq(a[k], b[k]))


def replay(new_path, old_path, build, tree, work):
    """Hadronize NEW's partons with OLD's settings and seeds; compare with OLD's hadrons -> (ok, detail)."""
    sys.path.insert(0, os.path.join(tree, "external_packages/js-contrib/contribs/PyJetscape/python"))
    os.environ["JETSCAPE_BUILD"] = build
    from jetscape import hadronizer as hz
    from jetscape import pyjetscape_core as core
    from jetscape.hadrons_h5 import pseudorapidity
    f, g = h5py.File(old_path, "r"), h5py.File(new_path, "r")
    a = f.attrs
    had = a["hadronize_xml"]
    had = had if isinstance(had, str) else had.decode()
    os.makedirs(work, exist_ok=True)
    os.chdir(work)
    user = os.path.join(work, "user.xml")      # the recorded <JetHadronization> block alone: Colorless reads only it
    Path(user).write_text("<jetscape>\n<nEvents>1</nEvents>\n" + had + "\n</jetscape>\n")
    js = core.JetScapePerEvent()
    js.SetXMLMainFileName(os.path.join(tree, "config/jetscape_main.xml"))
    js.SetXMLUserFileName(user)
    js.Init()
    n_task = core.next_task_number()
    colorless = core.create_module("ColorlessHadronization")
    colorless.Init()
    core.set_next_task_number(n_task)
    h = hz.Hadronizer(core, colorless=colorless, base_seed=int(a["base_seed"]), prod=hz.uuid_key(str(a["source_uuid"])))
    eta_max = float(a["eta_max"]) if a.get("eta_max") is not None else None
    P, PO = g["partons/data"][:], g["partons/offsets"][:]
    so, uo = f["hadrons/sample_offsets"][:], f["hadrons/unit_offsets"][:]
    hp, hid, hst, hx = f["hadrons/p"][:], f["hadrons/pid"][:], f["hadrons/pstat"][:], f["hadrons/x"][:]
    useed = f["units/seed"][:]
    nbad = nseed = nsamp = 0
    for u in range(len(PO) - 1):
        partons = np.ascontiguousarray(P[PO[u]:PO[u + 1]], dtype=np.float64)
        for s in range(uo[u + 1] - uo[u]):
            seed = h.seed("jet_frag", u, s)
            nseed += s == 0 and seed != useed[u]
            k = uo[u] + s
            a0, a1 = so[k], so[k + 1]
            if not len(partons):
                ok = a1 == a0
            else:
                out = core.hadronize_partons(colorless, partons, int(seed))
                p = np.asarray(out["p"], dtype=np.float64).reshape(-1, 4)
                m = np.ones(len(p), bool) if eta_max is None else np.abs(pseudorapidity(p)) < eta_max
                ok = (m.sum() == a1 - a0 and np.array_equal(np.asarray(out["pid"])[m], hid[a0:a1])
                      and np.array_equal(np.asarray(out["pstat"])[m], hst[a0:a1])
                      and np.array_equal(p[m].astype(np.float32), hp[a0:a1])
                      and np.array_equal(np.asarray(out["x"], dtype=np.float64).reshape(-1, 4)[m].astype(np.float32),
                                         hx[a0:a1]))
            nsamp += 1
            nbad += not ok
    return (nbad == 0 and nseed == 0,
            f"{nsamp} samples, {nbad} differ; seeds from the stored source_uuid "
            + ("all equal the stored units/seed" if not nseed else f"{nseed} differ from units/seed"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("new")
    ap.add_argument("stored")
    ap.add_argument("--build", default=os.environ.get("XSCAPE_BUILD") or os.environ.get("JETSCAPE_BUILD"),
                    help="X-SCAPE build tree for the replay (default $XSCAPE_BUILD, else $JETSCAPE_BUILD)")
    ap.add_argument("--no-replay", action="store_true", dest="no_replay",
                    help="no replay (default: replay only when the file identifiers differ)")
    ap.add_argument("--replay", action="store_true", help="replay also with the same file identifier")
    ap.add_argument("--work", default=None, help="working directory of the replay (default next to NEW)")
    a = ap.parse_args(argv)
    new, old = os.path.abspath(a.new), os.path.abspath(a.stored)
    fn, fo = h5py.File(new, "r"), h5py.File(old, "r")
    same_uuid = str(fn.attrs.get("source_uuid", "")) == str(fo.attrs.get("source_uuid", "x"))
    print(("the same file identifier (--file-uuid): plain comparison" if same_uuid else
           "other file identifiers: the hadrons are checked by the replay"))
    res = compare(fn, fo, same_uuid)
    print("attributes that differ:", ", ".join(attr_diff(fn, fo)) or "none")
    if not a.no_replay and (a.replay or not same_uuid):
        if not a.build:
            sys.exit("check_stored.py: the replay needs --build (or --no-replay)")
        tree = str(Path(a.build).resolve().parent)
        res["replay (stored seeds on the new partons)"] = replay(
            new, old, os.path.abspath(a.build), tree, a.work or os.path.join(os.path.dirname(new), "replay_work"))
    reported_only = ("partons (colour tags col, acol)", "hadrons (plain rerun)", "layout")
    fail = False
    for k, (ok, detail) in res.items():
        print(f"{'identical' if ok else 'DIFFERS  '}  {k}" + (f": {detail}" if detail else ""))
        fail |= (not ok) and k not in reported_only
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
