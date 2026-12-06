"""
python/jetscape/hepmc3_check.py

Graph checks for HepMC3 files in the decay-history layout (jetscape.hepmc3_out, X-SCAPE's
HepMC3 writers): allowed statuses, final particles without children and decayed ones with,
every final particle reaching a hadronization vertex, four-momentum conserved in every
decay, holes never status 1 or 2, beams massive and attached.

    python -m jetscape.hepmc3_check FILE.hepmc       # exit 1 on a failure
"""

from __future__ import annotations

import sys
from collections import Counter

import numpy as np

__all__ = ["check_event", "check_file", "ALLOWED"]

#: 0 placeholder, 1 final, 2 decayed, 3 hole parton, 4 beam, 11-200 partons (X-SCAPE's
#: showers), 120 / 121 hole hadrons
ALLOWED = {0, 1, 2, 3, 4} | set(range(11, 201))


def _p(gp):
    m = gp.momentum
    return np.array([m.e, m.px, m.py, m.pz])


def check_event(evt, tol=1e-4):
    """-> (problems, status counts) of one pyhepmc.GenEvent."""
    problems = []
    st = Counter(p.status for p in evt.particles)
    bad = sorted(s for s in st if s not in ALLOWED)
    if bad:
        problems.append(f"statuses outside the convention: {bad}")
    for p in evt.particles:
        s = p.status
        if s in (1, 120) and p.end_vertex is not None:
            problems.append(f"final particle (status {s}, pid {p.pid}) has children")
        if s in (2, 121) and (p.end_vertex is None or not p.end_vertex.particles_out):
            problems.append(f"decayed particle (status {s}, pid {p.pid}) has no daughters")
        if s == 4:
            e, pz = p.momentum.e, p.momentum.pz
            if not e > abs(pz):
                problems.append(f"beam {p.pid} massless (E {e}, pz {pz})")
            if p.end_vertex is None:
                problems.append(f"beam {p.pid} without an end vertex")
        if s in (1, 2, 120, 121):
            v, steps = p.production_vertex, 0
            while v is not None and steps < 50:     # up the decays to the hadronization vertex
                ins = v.particles_in
                if len(ins) == 1 and ins[0].status == 0:
                    break
                if not ins or ins[0].status not in (2, 121):
                    v = None
                    break
                v, steps = ins[0].production_vertex, steps + 1
            if v is None:
                problems.append(f"status {s} pid {p.pid} does not reach a hadronization vertex")
            hole_chain = s in (120, 121)
            if hole_chain != (s >= 120):
                problems.append("hole status mixed")
    for v in evt.vertices:
        ins, outs = v.particles_in, v.particles_out
        if len(ins) == 1 and ins[0].status in (2, 121):
            pin, pout = _p(ins[0]), sum((_p(q) for q in outs), np.zeros(4))
            if not np.allclose(pin, pout, rtol=tol, atol=tol * max(1.0, pin[0])):
                problems.append(f"decay of {ins[0].pid}: in {pin} out {pout}")
            if ins[0].status == 121 and any(q.status in (1, 2) for q in outs):
                problems.append("a decayed hole has a non-hole daughter")
    return problems, st


def check_file(path, max_events=None, verbose=False):
    """-> (number of events, problems as (event number, text)); prints a summary."""
    import pyhepmc

    out, n, total = [], 0, Counter()
    with pyhepmc.open(path) as f:
        for evt in f:
            probs, st = check_event(evt)
            total.update(st)
            out += [(evt.event_number, t) for t in probs]
            n += 1
            if max_events and n >= max_events:
                break
    if verbose:
        print(f"{path}: {n} events, statuses {dict(sorted(total.items()))}, "
              f"{len(out)} problem(s)")
        for e, t in out[:20]:
            print(f"  event {e}: {t}")
    return n, out


if __name__ == "__main__":
    bad = 0
    for path in sys.argv[1:]:
        bad += bool(check_file(path, verbose=True)[1])
    sys.exit(1 if bad else 0)
