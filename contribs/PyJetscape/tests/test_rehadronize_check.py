"""
tests/test_rehadronize_check.py

rehadronize_jets.py --check compares like with like: the regenerated hadrons go through a
HadronH5Writer with the stored file's selection and precision before the comparison, so files
with an eta cut, charged-only selection or rounded momenta are checked too.  compare_check
alone, without Pythia: "regenerated" full-precision events against a stored file made from
them with a cut and rounding (equal), and with one stored momentum changed (caught).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from jetscape.hadrons_h5 import (CHARGED, HadronFile, HadronH5Writer,  # noqa: E402
                                 hadron_precision, hadron_selection, pseudorapidity)

OO = ROOT / "example" / "prod_OO_isr"
SEL = dict(keep_bits={"p": 12, "x": 8}, eta_max=1.5, charged_only=True, positions=True)


def _load():
    spec = importlib.util.spec_from_file_location("_t_rehad_jets", OO / "rehadronize_jets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _events(n=4, seed=3):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        k = int(rng.integers(30, 80))
        pid = rng.choice([211, -211, 111, 321, -321, 2212, 22, 130], k).astype(np.int32)
        p3 = rng.normal(0, 2.0, (k, 3))
        p = np.column_stack([np.sqrt((p3 ** 2).sum(1) + 0.14 ** 2), p3])
        out.append({"pid": pid, "pstat": np.zeros(k, np.int32), "p": p, "x": np.zeros((k, 4))})
    return out


def _store(path, events, tamper_unit=None):
    w = HadronH5Writer(str(path), tag="jet_frag", n_samples=1, attrs={"source": "x"}, **SEL)
    for u, d in enumerate(events):
        d = {k: np.array(v) for k, v in d.items()}
        if u == tamper_unit:
            keep = (np.isin(np.abs(d["pid"]), list(CHARGED))
                    & (np.abs(pseudorapidity(d["p"])) < SEL["eta_max"]))
            d["p"][int(np.flatnonzero(keep)[0]), 1] *= 1.01
        w.append_unit([d], unit=u, seed=100 + u)
    w.close(complete=True)


def _check(rj, stored, events, tmp_path):
    sel, prec = hadron_selection(str(stored)), hadron_precision(str(stored))
    assert sel["eta_max"] == 1.5 and sel["charged_only"] and prec["p"] == 12
    path = tmp_path / f"check_{stored.stem}.h5"
    cw = HadronH5Writer(str(path), tag="jet_frag", n_samples=1, keep_bits=prec,
                        eta_max=sel["eta_max"], charged_only=sel["charged_only"],
                        positions=sel["positions"])
    checked = []
    for u, d in enumerate(events):                       # the full-precision "regenerated" events
        cw.append_unit([d], unit=u, seed=100 + u)
        checked.append((u, 100 + u, len(d["pid"]), ""))
    with HadronFile(str(stored)) as hf:
        return rj.compare_check(hf, cw, str(path), checked)


def test_check_matches_through_the_files_selection_and_precision(tmp_path):
    rj = _load()
    ev = _events()
    _store(tmp_path / "stored.h5", ev)
    assert _check(rj, tmp_path / "stored.h5", ev, tmp_path) == 0


def test_check_catches_a_changed_stored_momentum(tmp_path, capsys):
    rj = _load()
    ev = _events()
    _store(tmp_path / "tampered.h5", ev, tamper_unit=2)
    assert _check(rj, tmp_path / "tampered.h5", ev, tmp_path) == 1
    assert "unit 2:" in capsys.readouterr().out
