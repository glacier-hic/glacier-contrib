# PyFnoHydro3d

`PyFnoHydro3d`: a 3+1D hydro module (a Python `FluidDynamics`) whose evolution comes from a
hydro-evolution file, MUSIC's production file or a prediction of glacier-ml-fno's 3+1D FNO
(`workflow_torch/predict.py`), and whose freeze-out surface is built by X-SCAPE's
SurfaceFinder. It is the hadronic validation of the FNO: a MUSIC event and its FNO
prediction go through the same freeze-out and hadronization, so their hadrons differ only
through the predicted (e, v).

```bash
pip install -e .               # in a clone of glacier-contrib (pyglacier with its compiled core first)
```

```python
from pyfnohydro3d import PyFnoHydro3d, EvolutionFile, HotQcdEos, surface_summary

evo = EvolutionFile("AuAu_0_10_v1_test_0001.h5")       # or AuAu_0_10_v1_test_0001_MV_s2_best.h5
eos = HotQcdEos.from_attrs(evo.attrs)                   # MUSIC's hotQCD table (EOS 91 here)
hydro = PyFnoHydro3d()
hydro.load(evo.event(0), evo.grid, eos)                 # bulk_info: e, T, P, s, vx, vy, vz
surface = hydro.surface(T_sw=0.15)                      # (N, 32), SURFACE_CELL_COLUMNS: what iSS reads
print(surface_summary(surface, evo.event(0), evo.grid, eos))
```

| file | what |
|---|---|
| [`python/pyfnohydro3d/hydro.py`](python/pyfnohydro3d/hydro.py) | `PyFnoHydro3d` (`load`, `surface`), `limit_speed` |
| [`python/pyfnohydro3d/eos.py`](python/pyfnohydro3d/eos.py) | `HotQcdEos`: T, P, s from e with the production's EoS (the file's `eos`, else the `<EOS>` of its MUSIC XML) |
| [`python/pyfnohydro3d/evolution.py`](python/pyfnohydro3d/evolution.py) | `EvolutionFile`: one event at a time from glacier's hydro-evolution layout |
| [`python/pyfnohydro3d/surface.py`](python/pyfnohydro3d/surface.py) | `surface_summary`: energy through the surface against the energy at τ<sub>0</sub>, per η<sub>s</sub> window; the open edges |
| [`example/surface_from_file.py`](example/surface_from_file.py) | surfaces of several files side by side, saved as `.npz` with their summaries |
| [`tests/test_pyfnohydro3d.py`](tests/test_pyfnohydro3d.py) | the EoS lookup, the file, the speed limit and the surface of a small fireball |

## What is the same for MUSIC and the FNO

- **The EoS:** the production's hotQCD table fills T, P and s; the files store e, vx, vy, vz.
- **No viscous stress, no charges:** the stored fields hold neither, so the surface is ideal
  (π<sup>μν</sup>, Π zero) and nB, nQ, nS, μ are zero. X-SCAPE's SurfaceFinder leaves the three
  densities unset (garbage that iSS would read); `surface` zeroes them.
- **The speed limit:** cells at or past the speed of light (lab |v| > 1 − 10<sup>−6</sup>) are
  boosted into the local Bjorken frame (by −η<sub>s</sub> along z), their speed there capped at
  0.9 and boosted back. MUSIC reaches 0.88 in that frame and 0.99999 in the lab at the η edges,
  so no MUSIC cell is changed; an FNO prediction has about 0.1 % of its hot cells past c, near
  the η edges. A lab-frame cap instead (`frame="lab"`) would give them γ ≈ 700 against
  Bjorken's cosh η ≈ 60 there.
- **The lattice:** by default the stored grid's own (dτ, dx, dη<sub>s</sub>), so the Cornelius
  cubes are the grid cells. The grid must be symmetric about x = y = η<sub>s</sub> = 0.

## Checks (AuAu_0_10_v1 test file 0001, event 0, T_sw = 150 MeV)

| | MUSIC | FNO MV_s2 best |
|---|---|---|
| surface cells | 493,232 | 497,825 |
| energy through the surface / at τ<sub>0</sub> (T > T_sw) | 1.027 | 1.14 |
| energy through the surface, \|η<sub>s</sub>\| < 1 / 1–3 / 3–4 / > 4 [GeV] | 2063 / 9546 / 10426 / 6784 | 2092 / 9644 / 10784 / 9526 |
| hot cells on the η edges / in the last frame | 2238 / 0 | 988 / 0 |
| cells past c, changed (hot) | 0 | 2,142,289 (1,632) |

The surface closes in τ; only matter at the η edges (±4.84, MUSIC ran to ±6) leaves the grid.
MUSIC's surface carries the energy of the hot region at τ<sub>0</sub> to 3 % (ideal T<sup>μν</sup>
on a viscous evolution). The FNO's agrees with MUSIC's to 1.5 % per unit of η<sub>s</sub> up to
|η<sub>s</sub>| = 3 and 3.4 % at 3–4; the excess at |η<sub>s</sub>| > 4 is the grid edge, where
the network has no neighbours, the Fourier layers wrap and vz → tanh η<sub>s</sub> ≈ 1.
Mid-rapidity hadrons come from |η<sub>s</sub>| < 4. On the GB10 a surface takes 30 s and 2 GB.
