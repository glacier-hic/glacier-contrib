"""jetscape.prod -- what the production drivers of contribs/PyJetscape/example share (from
js-contrib v1.9): options (their command-line options and checks), bulk (the hydro grid and medium),
hard (pTHat windows, triggers, guns), xmledit (job-XML editing, --xml-set), hadronization (the
in-job and re-hadronization blocks).  The drivers import these modules; none loads another by its
file path.

XSCAPE, BUILD and MAIN_XML are the drivers' defaults (jetscape.paths: $XSCAPE, $JETSCAPE_BUILD,
else the tree this package is in), looked up when used, so that importing jetscape.prod needs no
X-SCAPE tree.
"""
from __future__ import annotations

from .. import paths as _paths

_PATHS = {"XSCAPE": _paths.xscape_root, "BUILD": _paths.build_dir, "MAIN_XML": _paths.main_xml}


def __getattr__(name):
    if name in _PATHS:
        return str(_PATHS[name]())
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
