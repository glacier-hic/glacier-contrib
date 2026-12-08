"""Put pyglacier and FastHydro on sys.path without an install step.

Mirrors run_music_leg.py's _import_jetscape: try the checkout layout first, then let a real
installation win if one is present.
"""
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_contribs = os.path.dirname(os.path.dirname(_here))          # .../contribs
# GLACIER: js-contrib in glacier/external/xscape/external_packages/js-contrib, pyglacier in
# glacier/python
_glacier = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(_contribs)))))

for _p in (os.path.join(_contribs, "FastHydro", "python"),
           os.path.join(_contribs, "PyJetscape", "python"),          # js-contrib up to v1.9
           os.path.join(_glacier, "python")):                        # inserted last: wins
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import pyglacier  # noqa: F401
except ImportError as exc:                                    # pragma: no cover
    raise SystemExit(
        f"cannot import pyglacier ({exc}).\n"
        "Build its core in a glacier checkout (tools/glacier build --preset cuda|metal|cpu)\n"
        "and use the interpreter it was built against."
    ) from exc
