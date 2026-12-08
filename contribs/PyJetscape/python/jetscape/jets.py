"""Jets of particle arrays for the analyses: anti-kT per event (FastJet), the medium's holes and
their subtraction in the jet cone, the hard partons and the quark/gluon tag of a jet, and the
leading-track requirement.  FastJet and awkward are imported only when jets are clustered."""

from __future__ import annotations

import numpy as np

from .kinematics import delta_phi, pt_eta_phi


def antikt(p, ev, n, R, ptmin=1.0, full=False):
    """anti-kT jets per event of the particles ``p`` (rows E, px, py, pz) with event index
    ``ev`` (``n`` events) -> (event, pt, eta, phi) per jet, with ``full`` also (px, py)."""
    import awkward as ak
    import fastjet
    cnt = np.bincount(ev, minlength=n)
    parts = ak.zip({"px": ak.unflatten(p[:, 1], cnt), "py": ak.unflatten(p[:, 2], cnt),
                    "pz": ak.unflatten(p[:, 3], cnt), "E": ak.unflatten(p[:, 0], cnt)})
    js = fastjet.ClusterSequence(parts, fastjet.JetDefinition(fastjet.antikt_algorithm, R)).inclusive_jets(min_pt=ptmin)
    nj = ak.to_numpy(ak.num(js))
    if not nj.sum():
        z = np.zeros(0)
        return (z.astype(int), z, z, z, z, z) if full else (z.astype(int), z, z, z)
    jx, jy, jz, jE = (ak.to_numpy(ak.flatten(js[k])) for k in ("px", "py", "pz", "E"))
    pt, eta, phi = pt_eta_phi(np.stack([jE, jx, jy, jz], axis=1))
    if full:
        return np.repeat(np.arange(n), nj), pt, eta, phi, jx, jy
    return np.repeat(np.arange(n), nj), pt, eta, phi


def hard_partons(h, n):
    """Per event the outgoing partons of the hard scattering of an open jet file ``h``
    (initiators/, pstat 1000: the showers' initiators after ISR) -> rows (event, pid, eta,
    phi)."""
    if "initiators" not in h:
        return np.zeros((0, 4))
    off = h["initiators/offsets"][: n + 1]
    d = h["initiators/data"][: off[-1]]
    ev = np.repeat(np.arange(n), np.diff(off))
    m = d[:, 2] == 1000
    px, py, pz = d[m, 3], d[m, 4], d[m, 5]
    pt = np.hypot(px, py)
    return np.stack([ev[m], d[m, 1], np.arcsinh(pz / np.maximum(pt, 1e-9)), np.arctan2(py, px)], axis=1)


def jet_flavour(je, jeta, jphi, hard, R):
    """Per jet 1 (quark or antiquark) or 2 (gluon) from the nearest hard outgoing parton
    (:func:`hard_partons`) of its event within dR < R; 0 when none is that close."""
    fl = np.zeros(len(je), int)
    if not len(je) or not len(hard):
        return fl
    for i in range(len(je)):
        hp = hard[hard[:, 0] == je[i]]
        if not len(hp):
            continue
        dr = np.hypot(hp[:, 2] - jeta[i], delta_phi(hp[:, 3], jphi[i]))
        k = np.argmin(dr)
        if dr[k] < R:
            fl[i] = 2 if int(hp[k, 1]) == 21 else 1
    return fl


def negative_partons(h, n):
    """Per event the medium's holes (partons/, pstat -1) of an open jet file ``h`` and the
    copies of their colour partners (hadronization_input/ entries with the hole's
    three-momentum) -> rows (event, E, px, py, pz).  iColored hadronizes the recoils and the
    partners but drops the holes, so the jet's hadrons hold recoil + partner; subtracting
    hole + partner in the cone leaves recoil - hole (JETSCAPE's balance)."""
    if "partons/data" not in h:
        return np.zeros((0, 5))
    po = h["partons/offsets"][: n + 1]
    pdat = h["partons/data"][: po[-1]]
    hole = pdat[:, 2] == -1
    if not hole.any():
        return np.zeros((0, 5))
    pev = np.repeat(np.arange(n), np.diff(po))
    rows = [np.column_stack([pev[hole], pdat[hole][:, 3:7]])]
    if "hadronization_input/data" in h:
        ho = h["hadronization_input/offsets"][: n + 1]
        hdat = h["hadronization_input/data"][: ho[-1]]
        for e in np.unique(pev[hole]):
            hp = hdat[ho[e]:ho[e + 1], 3:7]                            # E, px, py, pz
            for hrow in pdat[(pev == e) & hole]:
                j = np.flatnonzero(np.abs(hp[:, 1:4] - hrow[4:7]).sum(1) < 1e-6)
                if len(j):
                    rows.append(np.concatenate([[e], hp[j[0]]])[None, :])
    return np.concatenate(rows)


#: the charged fraction of a hole's / partner's momentum for charged jets (isospin-symmetric
#: hadronization: about 2/3 of the energy goes into charged hadrons)
CHARGED_FRAC = 2.0 / 3.0


def subtract_negatives(je, jeta, jphi, jx, jy, neg, R, frac=1.0):
    """pT of each jet after subtracting ``frac`` x the transverse momenta of the event's
    negative partons (holes + partner copies, :func:`negative_partons`) or negative hadrons
    inside dR < R of the jet axis.  ``neg``: rows (event, E, px, py, pz).  Vectorised over the
    (jet, negative) pairs of the same event: the sum a loop over the jets gives, at a cost
    linear in the pairs."""
    if not len(neg) or not len(je):
        return np.hypot(jx, jy)
    nev = neg[:, 0].astype(np.int64)
    o = np.argsort(nev, kind="stable")
    nev, nx, ny = nev[o], neg[o, 2], neg[o, 3]
    _, neta, nphi = pt_eta_phi(neg[o, 1:5])
    je = np.asarray(je, dtype=np.int64)
    first = np.searchsorted(nev, je, "left")
    cnt = np.searchsorted(nev, je, "right") - first
    jj = np.repeat(np.arange(len(je)), cnt)                               # jet of each pair
    kk = np.repeat(first - np.cumsum(cnt) + cnt, cnt) + np.arange(cnt.sum())   # negative of each pair
    inside = np.hypot(neta[kk] - jeta[jj], delta_phi(nphi[kk], jphi[jj])) < R
    sx = np.bincount(jj[inside], nx[kk[inside]], len(je))
    sy = np.bincount(jj[inside], ny[kk[inside]], len(je))
    return np.hypot(jx - frac * sx, jy - frac * sy)


def has_leading_track(je, jeta, jphi, ev_c, pt_c, eta_c, phi_c, R, lead):
    """Whether a particle above ``lead`` GeV (rows: event ``ev_c``, ``pt_c``, ``eta_c``,
    ``phi_c``; typically the charged hadrons of the same sample) lies within dR < R of each
    jet axis (jets: event ``je``, ``jeta``, ``jphi``)."""
    hi = pt_c > lead
    ok = np.zeros(len(je), bool)
    if not hi.any() or not len(je):
        return ok
    ev, eta, phi = ev_c[hi].astype(np.int64), eta_c[hi], phi_c[hi]
    o = np.argsort(ev, kind="stable"); ev, eta, phi = ev[o], eta[o], phi[o]
    first = np.searchsorted(ev, je, "left"); cnt = np.searchsorted(ev, je, "right") - first
    jj = np.repeat(np.arange(len(je)), cnt)
    kk = np.repeat(first - np.cumsum(cnt) + cnt, cnt) + np.arange(cnt.sum())
    inside = np.hypot(eta[kk] - jeta[jj], delta_phi(phi[kk], jphi[jj])) < R
    ok[np.unique(jj[inside])] = True
    return ok
