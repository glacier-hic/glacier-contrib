"""
pyfnohydro3d.eos -- the equation of state of a hydro-evolution file: MUSIC's hotQCD table
(e, P, s, T), found as pyglacier finds it (``pyglacier.pair_file.find_eos_table``).

The production files store only e, vx, vy, vz; the surface finder and iSS need T, P and s
too, so they are filled from the EoS the production ran with: the file's ``eos`` attribute,
else the ``<EOS>`` of its MUSIC XML (``prod_user_xml``).  The same table for MUSIC's and the
FNO's evolution (a prediction file keeps the source file's attributes).
"""

from __future__ import annotations

import re

import numpy as np

__all__ = ["HotQcdEos", "file_eos_id"]


def _str(v):
    return v.decode() if isinstance(v, bytes) else str(v)


def file_eos_id(attrs) -> str:
    """The MUSIC ``EOS_to_use`` of a hydro-evolution file: its ``eos`` attribute, else the
    ``<EOS>`` element of the production's user XML (``prod_user_xml``)."""
    v = _str(attrs.get("eos", "")).strip()
    if v:
        return v
    m = re.search(r"<EOS>\s*(\d+)\s*</EOS>", _str(attrs.get("prod_user_xml", "")))
    if m:
        return m.group(1)
    raise ValueError("the file names no EoS (no 'eos' attribute, no <EOS> in prod_user_xml): "
                     "pass eos= or eos_table=")


class HotQcdEos:
    """MUSIC's hotQCD table: ``T(e)``, ``P(e)``, ``s(e)``, linear in the table (float64).

    e below the table's first point gives its lowest values (cells outside the fluid)."""

    def __init__(self, table_path):
        t = np.fromfile(str(table_path), dtype="<f8").reshape(-1, 4)    # e, P, s, T
        t = t[np.argsort(t[:, 0])]
        self.path = str(table_path)
        self.e, self._P, self._s, self._T = (np.ascontiguousarray(c) for c in t.T)

    @classmethod
    def from_attrs(cls, attrs, *, eos=None, eos_table=None):
        """The table of a file's EoS: ``eos_table`` (a table or its directory),
        $MUSIC_EOS_TABLE, the production's build (``prod_build``), then this install's
        build -- pyglacier's search order."""
        from pyglacier.pair_file import find_eos_table
        eos = str(eos) if eos is not None else file_eos_id(attrs)
        look = {"eos": eos}
        if attrs.get("prod_build"):
            look["prod_build"] = _str(attrs["prod_build"])
        tab = cls(find_eos_table(look, eos_table))
        tab.eos_id = eos
        return tab

    def T(self, e):
        return np.interp(np.asarray(e, dtype=np.float64), self.e, self._T)

    def P(self, e):
        return np.interp(np.asarray(e, dtype=np.float64), self.e, self._P)

    def s(self, e):
        return np.interp(np.asarray(e, dtype=np.float64), self.e, self._s)

    def e_of_T(self, T):
        """The energy density at temperature ``T`` [GeV] (T rises with e in the table)."""
        return float(np.interp(float(T), self._T, self.e))

    def __repr__(self):
        return f"<HotQcdEos EOS {getattr(self, 'eos_id', '?')}: {self.path}>"
