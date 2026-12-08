"""The parton shower as a space-time graph.

Moved to PyJetscape as `jetscape.showers`, so the MUSIC pair writer can store showers without
importing FastHydro (which imports jetscape).  Re-exported here so existing imports keep
working.

Importing the `jetscape` *package* loads `pyjetscape_core` (and torch through `fno_hydro`),
which `import fasthydro` promises not to do.  So in the js-contrib tree the module file is
loaded directly; an installed PyJetscape, or one already imported, is used as it is.
"""

import importlib.util as _ilu
import pathlib as _pl
import sys as _sys


def _load():
    for name in ("pyglacier.showers", "jetscape.showers"):   # one module object per process
        if name in _sys.modules:
            return _sys.modules[name]
    # contribs/FastHydro/python/fasthydro/showers.py -> contribs/PyJetscape/python/jetscape/
    # (js-contrib up to v1.9), or GLACIER's glacier/python/python/pyglacier/ (js-contrib in
    # glacier/external/xscape/external_packages/js-contrib)
    # (GLACIER's first: in a glacier tree js-contrib's own copy is not the one in use)
    contribs = _pl.Path(__file__).resolve().parents[3]
    src = contribs.parents[4] / "python" / "python" / "pyglacier" / "showers.py"
    if not src.is_file():
        src = contribs / "PyJetscape" / "python" / "jetscape" / "showers.py"
    if not src.is_file():
        import jetscape.showers as mod
        return mod
    name = "fasthydro._jetscape_showers"
    if name not in _sys.modules:
        spec = _ilu.spec_from_file_location(name, src)
        mod = _ilu.module_from_spec(spec)
        _sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return _sys.modules[name]


_mod = _load()
__all__ = list(_mod.__all__)
globals().update({k: getattr(_mod, k) for k in __all__})
