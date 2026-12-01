#!/usr/bin/env python3
"""
example/prod_OO_isr/rehadronize_icolored.py

Hadronize the jets of a jet_frag file again with our iCOLORED (X-SCAPE iColoredHadronization: Lund strings
along the stored colour tags), from the final partons the file stored (partons/), without beam remnants (or with the job's real ones,
--beam-ends stored):
iColored's stored-parton path (pyjetscape hadronize_partons -> HadronizePartons), which closes every open
colour line with <colour_closure> (fake: a soft end parton of 1 GeV along the beam, E = |p| = 1 GeV, not
sqrt(s)/6; reconnect: open ends joined within a shower by smallest invariant mass, then partners on the
holes' momenta, then joined across showers, then fakes).  The companion of rehadronize_colorless.py: the same
partons, here for files without hadronization_input/ (e.g. run_prod_jet_single.py, run_prod_vacuum.py).

    python rehadronize_icolored.py IN_hadrons_jet_frag.h5 --out OUT_hadrons_jet_frag.h5 --colour-closure fake

iColored's <JetHadronization> is the O+O production's (run_prod_oo_isr.py's job XML: decays on with
tau0 < 10 mm, colour_duplicates fail, reseed per event), with --colour-closure and --colour-duplicates.
Holes (pstat -1) are not hadronized (iColored drops them; their tags only steer the closure); the output keeps
partons/ for a parton-level hole subtraction.  The closure's partner copies (reconnect, thermal) are
partons on the holes' momenta with flipped colour, made inside iColored: not stored, but reconstructable
from partons/ (one per hole whose colour line is open).  Every parton is massless, E = |p| (as in the job).

Output: a jet_frag file (jetscape.hadrons_h5) with one sample per event, the source's units/ event record,
initiators/ and partons/, the cross sections and parton cut, rehadronized_from / hadronization = icolored,
and units/colour_* (the per-event colour audit).  Seeds: jetscape.hadronizer's per-unit scheme from --seed
and the source's file name (as rehadronize_colorless.py).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROD = os.path.join(os.path.dirname(HERE), "prod_AuAu_0_10")
_spec = importlib.util.spec_from_file_location("_run_prod", os.path.join(PROD, "run_prod.py"))
rp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rp)                 # also puts PyJetscape/python on sys.path

#: event-record columns carried over (when the source has them)
UNIT_KEYS = ("pthat", "pthat_bin", "event_weight", "parton_pt_lead", "parton_pt_sub", "parton_y_lead",
             "parton_y_sub", "glauber_b", "glauber_ncoll", "glauber_npart", "has_medium", "tau0_music",
             "sigma_gen", "sigma_err", "hydro_event", "hydro_ran", "reuse_index")
#: file attributes carried over
#: the O+O production's iColored block (run_prod_oo_isr.py job XMLs, e.g. B1 auau_med: jet_hadronization_xml),
#: without store_input; <colour_closure> and <colour_duplicates> from the command line
ICOLORED_XML = """<JetHadronization>
  <name>iColored</name>
  <take_recoil>1</take_recoil>
  <eCMforHadronization>200</eCMforHadronization>
  <reco_Mlevelmax>1</reco_Mlevelmax>
  <reco_Blevelmax>1</reco_Blevelmax>
  <reco_goldstone>0</reco_goldstone>
  <thermreco_distmax>5.0</thermreco_distmax>
  <shower_recofactor>1.0</shower_recofactor>
  <thermal_recofactor>1.0</thermal_recofactor>
  <recobias_t>0</recobias_t>
  <hydro_Tc>0.16</hydro_Tc>
  <eta_max_boost_inv>2.0</eta_max_boost_inv>
  <had_postprop>0.0</had_postprop>
  <part_prop>0.0</part_prop>
  <pythia_decays>on</pythia_decays>
  <tau0Max>10.0</tau0Max>
  <weak_decays>deprecated</weak_decays>
  <colour_duplicates>fail</colour_duplicates>
  <LinesToRead>
    Init:showProcesses = off
  </LinesToRead>
  <reco_hadrons_in_pythia>1</reco_hadrons_in_pythia>
  <additional_pythia_particles>0</additional_pythia_particles>
  <colour_closure>fake</colour_closure>
  <reseed_per_event>1</reseed_per_event>
</JetHadronization>"""
#: the per-event colour audit (jet_hadronization_colour_audit), stored as units/colour_<key>
AUDIT_KEYS = ("partons", "holes", "hole_energy", "unpaired_col", "unpaired_acol", "duplicate_tags",
              "relabelled_tags", "reconnected", "reconnected_cross", "partners", "partner_energy", "fakes",
              "fake_energy", "retries", "reseeded", "failed", "failed_samples", "reseeded_samples",
              "stranded_deposited", "stranded_hadrons", "end_partners", "end_partner_energy",
              "anchor_debris_E", "anchor_E", "anchor_back_E", "anchor_back_pz", "anchor_kept_frac", "anchor_debris_n")
#: stranded_deposited / stranded_hadrons: survivors taken off a string Pythia could not fragment (--stranded),
#: deposited through the surface (surface closures) or made into one hadron each (all samples of the event)
#: reseeded / failed: fragmentation sample 0 (its seeds tried, no hadrons); failed_samples / reseeded_samples: over
#: every sample of the event (samples written with no hadrons, samples that needed another seed)
#: ... and with a surface closure
SURFACE_AUDIT_KEYS = ("deposited", "deposited_energy", "medium_ends", "beam_ends", "bridged", "bridged_cross",
                      "surface_partners", "surface_partner_energy", "medium_unclosed", "tagged_missing")
#: other seeds tried when Pythia cannot fragment an event
MAX_RESEED = 5
ATTR_KEYS = ("pthat_bins", "pthat_bin_sigma_gen", "pthat_bin_sigma_err", "pthat_bin_n_accepted",
             "pthat_bin_sigma_gen_raw", "pthat_bin_sigma_err_raw", "pthat_bin_acceptance", "pthat_bin_n_tried",
             "pthat_bin_n_kept", "pthat_bin_seeds", "parton_ymax", "parton_y_mode", "prod_user_xml",
             "prod_hard", "system", "eloss", "prod_seed", "subtract_hard_momentum", "hard_pair_string_veto",
             "reuse")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("jet_frag", help="a <stem>_hadrons_jet_frag.h5 with partons/")
    p.add_argument("--out", required=True, help="the new jet_frag file")
    p.add_argument("--colour-closure", default="fake", dest="closure",
                   choices=("none", "fake", "reconnect", "reconnect_global", "thermal", "surface", "surface_bridge",
                            "reconnect_surface"),
                   help="iColored <colour_closure> (default fake). surface, surface_bridge, reconnect_surface: the "
                        "surface closure (stage D; needs --surface-from): the partons a Hybrid deposition run took out "
                        "are not hadronized, and every colour line of a surviving parton that ends in the medium (on a "
                        "deposited parton or a hole) gets a thermal partner sampled on the event's freeze-out surface "
                        "(HybridHadronization's sampler, thermal_partons_sample) near the parton's exit point; "
                        "surface_bridge first joins lines that run through deposited gluons back to a surviving "
                        "parton, reconnect_surface first joins medium ends within a shower by smallest mass.  Beam "
                        "ends keep reconnect's chain.  The partners are written as 'thermal' (kind 1) to "
                        "<out stem>_hybrid_medium.h5 with the deposition run's holes, soft and kept, and its surfaces "
                        "are linked as <out stem>_particlize.h5, so return_job.py returns them (-841)")
    p.add_argument("--surface-from", default=None, dest="surface_from", metavar="STEM",
                   help="surface closures: the Hybrid deposition run with the same events (<deposit_soft_ecut>, "
                        "--hybrid-medium-export, --reuse-particlize): STEM_hybrid_medium.h5 (soft: deposited, kept: "
                        "exit points) and STEM_particlize.h5 (surfaces).  The input jet_frag is a run with LBT colour "
                        "tags and identical kinematics (checked per event: pTHat, and every deposited / kept row "
                        "matched to exactly one stored parton)")
    p.add_argument("--surface-null", action="store_true", dest="surface_null",
                   help="surface closures, null test: the input partons become LBT's holes and a positive copy of "
                        "each with its hole's colour tags (Hybrid's <null_test_holes>); --surface-from is the Hybrid "
                        "null deposition run")
    p.add_argument("--remnant-shower", default="new", choices=("new", "beam"), dest="remnant_shower",
                   help="--beam-ends stored: the remnant rows' shower index: new (default, one more shower) or beam "
                        "(-1, as the job's iColored has them: always to Pythia, counted as remnants)")
    p.add_argument("--remnant-medium-ends", default="end", choices=("end", "chain"), dest="remnant_medium_ends",
                   help="--beam-ends stored with a surface closure: a remnant line whose partner was deposited or is "
                        "a hole gets a medium end like any other (end, default), or is closed as in R (chain): its tag "
                        "on the remnant is replaced by a fresh one, so the line is an ordinary open beam end for the "
                        "reconnect chain and nothing is borrowed for it")
    p.add_argument("--surface-partner", default="thermal", choices=("thermal", "spectator", "beam", "none"),
                   dest="surface_partner",
                   help="surface closures, what a medium end is tied to: thermal (default, closure B: the nearest "
                        "unused thermal parton of the conjugate kind); spectator: a parton at the parton's exit "
                        "point, at rest in the exit cell's frame (kept table velocity; lab rest outside the fluid) "
                        "with energy --spectator-energy, light flavour u or d at random, borrowed from the fluid "
                        "(exported as a partner, returned); beam: a beam-like parton (d / dbar, E = |pz| = sqrt(s)/6 "
                        "on the parton's side), not borrowed (not exported); none: no partner, the medium ends go to "
                        "the reconnect chain like the beam ends (iColored as is, with the surface bookkeeping)")
    p.add_argument("--spectator-energy", type=float, default=5.0, dest="spectator_energy",
                   help="--surface-partner spectator: its energy in the exit cell's rest frame [GeV]")
    p.add_argument("--spectator-mode", default="massive", choices=("massive", "massless"), dest="spectator_mode",
                   help="massive (default): a quark of mass E_end at rest in the cell frame (p = E_end u); massless: "
                        "energy E_end in the cell frame, pointing away from the parton's own direction there")
    p.add_argument("--anchor-side-y", type=float, default=None, dest="anchor_side_y",
                   help="anchored string (implies --surface-partner spectator, local test): the spectator ends are "
                        "anchors, neither borrowed nor returned; the hadrons of an anchored string with rapidity "
                        "along the string axis (string rest frame, along its non-anchor partons) below this are "
                        "dropped as debris; the energy handed back (debris minus anchors) is recorded per event "
                        "(units/colour_anchor_*), not returned")
    p.add_argument("--anchor-frame", default="anchor", choices=("anchor", "string"), dest="anchor_frame",
                   help="--anchor-side-y: the rapidity is measured in the anchors' rest frame (default; the exit "
                        "cell's) or in the string's rest frame")
    p.add_argument("--end-hadron-back", action="store_true", dest="end_hadron_back",
                   help="with --surface-partner spectator (local test, A2R): the hadron holding each spectator end "
                        "(iColored <end_hadron_back>) is taken out and handed back to the fluid: its four-momentum "
                        "becomes a soft row at the end's exit point (returned +1); the end itself stays borrowed "
                        "(-1). Per end: <out stem>_endback.npz (hadron, end, hadron - end)")
    p.add_argument("--drag", type=float, default=None,
                   help="surface closures (local test): every surviving parton loses this momentum [GeV] along its "
                        "direction before fragmentation, deposited at its exit point (soft row, returned +1); "
                        "deposited whole if its rest-frame energy would fall below 2 GeV")
    p.add_argument("--drag-kappa", type=float, default=None, dest="drag_kappa",
                   help="instead of --drag: Delta = kappa [GeV/fm] * L, L = --drag-shell / |cos theta| (parton against "
                        "the surface normal, cell rest frame), capped at --drag-lmax; Delta = 0 for partons never in "
                        "the fluid")
    p.add_argument("--drag-shell", type=float, default=1.0, dest="drag_shell")
    p.add_argument("--drag-lmax", type=float, default=4.0, dest="drag_lmax")
    p.add_argument("--drag-ecut", type=float, default=2.0, dest="drag_ecut",
                   help="--drag: a parton whose rest-frame energy falls below this is deposited whole (the deposition "
                        "run's <deposit_soft_ecut>; default 2 GeV)")
    p.add_argument("--stranded", default="auto", choices=("auto", "off"),
                   help="a sample Pythia cannot fragment after every reseed (a survivor on a string below threshold): "
                        "auto (default) takes the survivors of the lightest colour singlet of the failed record off "
                        "the string and hadronizes the rest again (up to 3 times); with a surface closure they are "
                        "deposited (added to the soft export of that sample, returned through the surface), "
                        "otherwise each becomes one hadron with its three-momentum (pi+, pi-, pi0 by flavour). "
                        "off: the sample is written without hadrons, as before")
    p.add_argument("--thermal-seed", type=int, default=None, dest="thermal_seed",
                   help="surface closures: base seed of the thermal partons (one sampling per hydro run and "
                        "fragmentation sample; default from the source's prod_seed attribute or 1)")
    p.add_argument("--colour-duplicates", default="fail", dest="duplicates", choices=("fail", "relabel"),
                   help="iColored <colour_duplicates> (default fail, as in production)")
    p.add_argument("--beam-ends", default="none", dest="beam_ends", choices=("none", "sqrts6", "stored"),
                   help="sqrts6: before iColored, end every open colour line of the kept partons (pstat >= 0) whose "
                        "tag is not on a hole with a remnant-like beam parton (dbar for an open colour, d for an open "
                        "anticolour; (0, 0, +-sqrt(s)/6), E = sqrt(s)/6, massless, sign from the open parton's pz; own "
                        "shower index), as Colorless's / Colored's fake remnants; the holes' lines are left to "
                        "--colour-closure.  Recorded in units/beam_ends, units/beam_end_energy, units/open_tags_before. "
                        "partons/ stores the original partons (without the beam ends).  stored: the job's real beam "
                        "remnants instead (files with hadronization_input/, run_prod_oo_isr.py), so iColored sees the "
                        "job's input before its closure and --colour-closure can be varied; see stored_remnants")
    p.add_argument("--strip-tags", default="none", dest="strip_tags", choices=("none", "recoils", "medium"),
                   help="test of LBT's colour flow (offline stand-in for <Eloss><Lbt><colour_tags> 0, whose partons "
                        "the stored file does not mark): in events with units/has_medium, forget the colour tags of "
                        "recoils: the recoils (pstat 1); medium: every shower parton (pstat 0 and 1; not PythiaIsrGun's "
                        "pstat 1000 partons, not the --beam-ends stored remnants).  The two bracket the partons LBT "
                        "handled.  Each such quark gets a new colour tag, antiquark a new anticolour, gluon both (open "
                        "ends that --colour-closure joins); their holes (pstat -1) lose their tags, so the closure makes "
                        "no medium partners for them.  Default none.  Counted in units/stripped_partons")
    p.add_argument("--deposit-soft", type=float, default=None, dest="deposit_soft", metavar="E",
                   help="offline stand-in for the two-stage hydro's liquefier (which deposits every hole and every "
                        "parton softer than e_threshold in the fluid frame into MUSIC_2): in events with "
                        "units/has_medium, drop the shower partons (pstat 0 and 1, quarks and gluons; not "
                        "PythiaIsrGun's pstat 1000, not the --beam-ends stored remnants) with lab-frame energy below E "
                        "GeV, and forget the holes' colour tags, so no medium partners are made.  The lines the dropped "
                        "partons and the holes leave open go to --colour-closure.  The fluid's response (the wake) is "
                        "not modelled.  partons/ keeps the originals.  Counted in units/deposited_partons, "
                        "units/deposited_energy.  Default none")
    p.add_argument("--thermal-ends", action="store_true", dest="thermal_ends",
                   help="in events with units/has_medium, close every colour line still open before iColored's "
                        "closure (after --deposit-soft: the lines of the dropped partons and of the holes) with a soft "
                        "thermal-like partner near the parton that carries the open tag, as HybridHadronization ends "
                        "its strings on nearby thermal partons: massless d (open anticolour) or dbar (open colour), pT "
                        "from a Gamma(2, 0.4 GeV) distribution, eta and phi offsets from Laplace distributions with "
                        "scales 1.05 and 0.85 (medians 0.67 GeV, 0.73 and 0.59, as Hybrid's partners: "
                        "hadronization/hybrid_locality.py).  Only lines carried by partons within the medium's "
                        "rapidity range |eta| <= --thermal-ends-etamax get a partner, placed within that range; lines of "
                        "forward partons are left to --colour-closure.  The partners are taken from the medium: they are also "
                        "written to partons/ with pstat -2, so analyses can subtract them.  Counted in "
                        "units/thermal_ends, units/thermal_end_energy.  Default off")
    p.add_argument("--thermal-ends-etamax", type=float, default=3.0, dest="te_etamax",
                   help="--thermal-ends: the medium's rapidity range |eta| (default 3)")
    p.add_argument("--seed", type=int, default=1, help="base seed of the fragmentation (default 1)")
    p.add_argument("--n-frag", type=int, default=1, dest="n_frag",
                   help="fragmentations per event (oversamples of the same partons; default 1). Sample 0 has the "
                        "seeds of a 1-sample run (identical result); sample j uses seed indices 100 j + retry. The "
                        "colour audit is sample 0's; analyses average the samples per event")
    p.add_argument("--store-input", action="store_true", dest="store_input",
                   help="also store sample 0's Pythia input per event (hadronization_input/: the partons with "
                        "beam ends, the closure's partners and soft ends) and the iColored block "
                        "(jet_hadronization_xml), so negative_hadrons.py can hadronize this closure's holes + "
                        "partner copies")
    p.add_argument("--build", default=rp.BUILD)
    p.add_argument("--main-xml", default=rp.MAIN_XML, dest="main_xml")
    p.add_argument("--workdir", default=None, help="scratch directory (default: next to --out)")
    p.add_argument("--force", action="store_true", help="overwrite --out")
    return p.parse_args(argv)


def add_beam_ends(p, ecm):
    """The partons p (N, 14) plus one beam parton per open colour line of the kept partons whose tag is not on a
    hole; returns (partons for iColored, number of ends, their energy, open tags before)."""
    keep = p[:, 2] >= 0
    col, acol = p[keep, 12].astype(np.int64), p[keep, 13].astype(np.int64)
    holes = p[p[:, 2] == -1]
    hole_tags = set(holes[:, 12].astype(np.int64)) | set(holes[:, 13].astype(np.int64))
    cs, acs = set(col[col != 0]), set(acol[acol != 0])
    open_col = [c for c in cs if c not in acs]
    open_acol = [t for t in acs if t not in cs]
    e = ecm / 6.0
    shower = (p[:, 0].max() + 1) if len(p) else 0
    rows = []
    kp = p[keep]
    for tag, is_col in [(c, True) for c in open_col] + [(t, False) for t in open_acol]:
        if tag in hole_tags:
            continue
        src = kp[(kp[:, 12] == tag) if is_col else (kp[:, 13] == tag)][0]
        sz = 1.0 if src[6] >= 0 else -1.0
        r = np.zeros(14)
        r[0], r[2], r[3], r[6] = shower, 0, e, sz * e
        if is_col:            # open colour c: an antiquark (dbar) carries acol c
            r[1], r[12], r[13] = -1, 0, tag
        else:                 # open anticolour a: a quark (d) carries col a
            r[1], r[12], r[13] = 1, tag, 0
        rows.append(r)
    out = np.vstack([p] + rows) if rows else p
    return out, len(rows), len(rows) * e, len(open_col) + len(open_acol)


def strip_tags(p_had, n_own, pstat_orig, mode):
    """--strip-tags: p_had (N, 14; the first n_own rows are the stored partons, with pstat_orig their pstat as
    stored, the rest beam ends or remnants) with the selected partons' colour flow forgotten: new open tags for
    the shower partons of mode (recoils: pstat 1; medium: pstat 0 and 1), no tags on the holes.  Returns
    (partons, number of partons that got new tags)."""
    q = p_had.copy()
    own = np.zeros(len(q), bool)
    own[:n_own] = True
    sel = own.copy()
    sel[:n_own] &= (pstat_orig == 1) if mode == "recoils" else np.isin(pstat_orig, (0, 1))
    pid = q[:, 1].astype(np.int64)
    sel &= (pid == 21) | ((np.abs(pid) >= 1) & (np.abs(pid) <= 6))
    hole = own.copy()
    hole[:n_own] &= pstat_orig == -1
    q[hole, 12:14] = 0
    tag = int(max(q[:, 12].max(initial=0), q[:, 13].max(initial=0))) + 1
    for i in np.flatnonzero(sel):
        q[i, 12:14] = 0
        if pid[i] == 21 or pid[i] > 0:
            q[i, 12] = tag; tag += 1
        if pid[i] == 21 or pid[i] < 0:
            q[i, 13] = tag; tag += 1
    return q, int(sel.sum())


def deposit_soft(p_had, n_own, pstat_orig, ecut):
    """--deposit-soft: p_had (N, 14; the first n_own rows the stored partons, pstat_orig their pstat as stored, the
    rest beam ends or remnants) without the shower partons (pstat 0, 1; quarks and gluons) below ecut GeV and with
    the holes' tags removed (the liquefier takes every hole; no partners).  Returns (partons, number dropped, their
    energy)."""
    q = p_had.copy()
    own = np.zeros(len(q), bool)
    own[:n_own] = True
    pid = q[:, 1].astype(np.int64)
    qg = (pid == 21) | ((np.abs(pid) >= 1) & (np.abs(pid) <= 6))
    drop = own.copy()
    drop[:n_own] &= np.isin(pstat_orig, (0, 1))
    drop &= qg & (q[:, 3] < ecut)
    hole = own.copy()
    hole[:n_own] &= pstat_orig == -1
    q[hole, 12:14] = 0
    return q[~drop], int(drop.sum()), float(q[drop, 3].sum())


TE_PT_THETA, TE_ETA_B, TE_PHI_B = 0.4, 1.05, 0.85   # --thermal-ends: Gamma(2, theta) pT; Laplace eta, phi scales


def thermal_ends(p_had, rng, etamax=3.0):
    """--thermal-ends: p_had (N, 14) plus one soft thermal-like partner per open colour tag of its partons with
    pstat >= 0 (an antiquark for an open colour, a quark for an open anticolour), placed near the parton carrying
    the tag, both within |eta| <= etamax (the medium; tags of partons outside are left open for the closure).
    Returns (partons for iColored, the partner rows)."""
    from collections import Counter
    kp = p_had[p_had[:, 2] >= 0]
    col, acol = kp[:, 12].astype(np.int64), kp[:, 13].astype(np.int64)
    cc, ca = Counter(int(c) for c in col if c), Counter(int(t) for t in acol if t)
    ends = ([(c, True) for c in sorted(cc) for _ in range(cc[c] - ca.get(c, 0))]
            + [(t, False) for t in sorted(ca) for _ in range(ca[t] - cc.get(t, 0))])
    rows = []
    for tag, is_col in ends:
        src = kp[(kp[:, 12] == tag) if is_col else (kp[:, 13] == tag)][0]
        pt0 = float(np.hypot(src[4], src[5]))
        eta0 = float(np.arcsinh(src[6] / pt0)) if pt0 > 1e-9 else float(np.sign(src[6]) * 99.0)
        if abs(eta0) > etamax:
            continue
        phi0 = float(np.arctan2(src[5], src[4]))
        pt = rng.gamma(2.0, TE_PT_THETA)
        for _ in range(50):                        # the medium's range: resample the eta offset
            eta = eta0 + rng.laplace(0.0, TE_ETA_B)
            if abs(eta) <= etamax:
                break
        eta = float(np.clip(eta, -etamax, etamax))
        phi = phi0 + rng.laplace(0.0, TE_PHI_B)
        r = np.zeros(14)
        r[0], r[2] = src[0], 0
        r[4], r[5], r[6] = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
        r[3] = pt * np.cosh(eta)
        r[7:11] = src[7:11]
        if is_col:
            r[1], r[12], r[13] = -1, 0, tag
        else:
            r[1], r[12], r[13] = 1, tag, 0
        rows.append(r)
    te = np.array(rows).reshape(-1, 14)
    return (np.vstack([p_had, te]) if len(te) else p_had), te


def stored_remnants(p, inp, exclude=None):
    """The job's beam remnants from its stored Pythia input inp (hadronization_input/ of a run_prod_oo_isr.py
    file: what iColored handed Pythia AFTER its colour closure), as parton rows to add to the stored partons p
    (N, 14).  inp = the jet partons (pstat >= 0, matched by momentum; the closure may have retagged them), the
    closure's partner copies (on the holes' momenta), the remnants and the colour-balancing parton (the rest:
    massless, along the beam).  The partons as stored plus these rows are iColored's input before the closure:
    open colour lines are the holes' and the few the job's closure also had to close with partners or ends
    (returned: open tags not on a hole, informational).
    Returns (rows, number of remnants, their energy, open tags before the closure, open tags not on a hole)."""
    P = np.asarray(inp["p"], float).reshape(-1, 4)
    key = lambda x: tuple(np.round(x, 6))                     # noqa: E731
    kept = {key(r[4:7]) for r in p[p[:, 2] >= 0]}
    holes = p[p[:, 2] == -1]
    on_hole = {key(r[4:7]) for r in holes}
    # the closure's 1 GeV soft end partons (a job event that needed the fake fallback): E = |p| = 1 along the beam
    fake = (np.abs(P[:, 0] - 1.0) < 1e-9) & (np.hypot(P[:, 1], P[:, 2]) < 1e-9)
    # exclude: momenta (k, 3) taken out before (models_prestep --mode deposit_*: <input>.removed.npz) -- they are
    # still in the stored input but are deposited partons, not remnants
    gone = {key(q) for q in exclude} if exclude is not None and len(exclude) else set()
    rem = np.array([key(q[1:4]) not in kept and key(q[1:4]) not in on_hole and key(q[1:4]) not in gone for q in P],
                   bool) & ~fake
    shower = (p[:, 0].max() + 1) if len(p) else 0
    rows = np.zeros((int(rem.sum()), 14))
    rows[:, 0], rows[:, 1], rows[:, 2] = shower, np.asarray(inp["pid"])[rem], 0
    rows[:, 3:7] = P[rem]
    rows[:, 12], rows[:, 13] = np.asarray(inp["col"])[rem], np.asarray(inp["acol"])[rem]
    allp = np.vstack([p[p[:, 2] >= 0], rows]) if len(rows) else p[p[:, 2] >= 0]
    from collections import Counter
    cc = Counter(int(c) for c in allp[:, 12] if c); ca = Counter(int(t) for t in allp[:, 13] if t)
    open_t = [c for c in cc if cc[c] > ca.get(c, 0)] + [t for t in ca if ca[t] > cc.get(t, 0)]
    hole_tags = set(holes[:, 12].astype(int)) | set(holes[:, 13].astype(int))
    return rows, len(rows), float(P[rem, 0].sum()), len(open_t), sum(t not in hole_tags for t in open_t)


SOFT_COLS = 20   # hybrid_medium soft / kept: unit sample pid E px py pz t0 x0 y0 z0 t x y z mass Estar vx vy vz


def match_rows(p, rows, cand):
    """Index into p (N, 14 FINAL_PARTON_COLUMNS) of each medium-export row (pid, E, px, py, pz, t0, x0, y0, z0 against
    pid, E, px, py, pz, t, x, y, z), among the rows cand; -1 if none, -2 if more than one (models_prestep.match)."""
    key_p = np.column_stack([p[:, 1], p[:, 3:11]])
    key_s = np.column_stack([rows[:, 2], rows[:, 3:7], rows[:, 7:11]])
    idx = np.full(len(rows), -1)
    ci = np.flatnonzero(cand)
    for k, r in enumerate(key_s):
        d = np.abs(key_p[ci] - r).max(axis=1)
        hit = ci[d <= 1e-6 * np.maximum(1.0, np.abs(r).max())]
        idx[k] = hit[0] if len(hit) == 1 else (-1 if len(hit) == 0 else -2)
    return idx


#: a stranded survivor made into one hadron: the hadron for its flavour (up-type quark -> pi+, down-type -> pi-,
#: gluon -> pi0, antiquarks conjugate), with the parton's three-momentum
STRANDED_HADRON = {1: -211, 2: 211, 3: -211, 4: 211, 5: -211, 21: 111}
M_HADRON = {211: 0.13957, 111: 0.134977}


def stranded_rows(inp, p_had, eligible):
    """The rows of p_had (where eligible) on the lightest colour singlet of the last Pythia input (the
    record that could not be fragmented, iColored <store_input>), traced along the colour lines."""
    pid, col, acol, P = (np.asarray(inp[k]) for k in ("pid", "col", "acol", "p"))
    if not len(pid):
        return []
    at_acol = {int(t): q for q, t in enumerate(acol) if t > 0}
    seen = np.zeros(len(pid), bool)
    chains = []
    starts = [q for q in range(len(pid)) if col[q] > 0 and acol[q] == 0] + list(range(len(pid)))
    for q0 in starts:
        if seen[q0] or col[q0] == 0:
            continue
        ch, q = [], q0
        while q is not None and not seen[q]:
            seen[q] = True
            ch.append(q)
            q = at_acol.get(int(col[q])) if col[q] > 0 else None
        chains.append(ch)
    el = np.where(eligible)[0]
    best, best_m = [], np.inf
    for ch in chains:
        rows = []
        for q in ch:
            d = np.abs(p_had[el, 4:7] - P[q, 1:4]).sum(1)
            if len(d) and d.min() < 1e-6 * max(np.abs(P[q, 1:4]).sum(), 1e-9):
                rows.append(int(el[int(np.argmin(d))]))
        if not rows:
            continue
        s4 = P[ch].sum(0)
        m = np.sqrt(max(s4[0] ** 2 - (s4[1:] ** 2).sum(), 0.0))
        if m < best_m:
            best, best_m = rows, m
    return sorted(set(best))


def spectator_list(p_had, rem, kept_u, mode, e_end, rng, ecm=200.0, beam=False, v_over=None):
    """--surface-partner spectator / beam: a candidate quark and antiquark at the exit point of every surviving
    parton (distance 0, so the closure ties that parton's medium ends to them), in the thermal-list format."""
    surv = np.where((p_had[:, 2] >= 0) & (rem == 0))[0]
    k0 = kept_u[kept_u[:, 1] == 0] if len(kept_u) else np.zeros((0, 20))
    pid, P, X = [], [], []
    for k in surv:
        q = p_had[k]
        v = np.zeros(3)
        if v_over is not None and k in v_over:     # a remnant whose partner was deposited: that exit cell
            v = v_over[k]
        elif len(k0):
            d = np.abs(k0[:, 3:7] - q[3:7]).sum(1)
            j = int(np.argmin(d))
            if d[j] < 1e-6 * max(q[3], 1e-9):
                v = k0[j, 17:20].astype(float)
        for kind in (1, -1):
            if beam:
                f, e = 1, ecm / 6.0
                p4 = np.array([e, 0.0, 0.0, e if q[6] >= 0 else -e])
            else:
                f = int(rng.integers(1, 3))
                v2 = min(float(v @ v), 0.999999)
                g = 1.0 / np.sqrt(1.0 - v2)
                if mode == "massive":
                    p4 = e_end * np.r_[g, g * v]
                else:   # massless, in the cell frame opposite to the parton's direction there
                    pq = q[4:7]
                    vp = v @ pq
                    pstar = pq + ((g - 1) * vp / v2 if v2 > 0 else 0.0) * v - g * q[3] * v
                    n = -pstar / max(np.sqrt(pstar @ pstar), 1e-12)
                    ps = e_end * n
                    vps = v @ ps
                    plab = ps + ((g - 1) * vps / v2 if v2 > 0 else 0.0) * v + g * e_end * v
                    p4 = np.r_[g * (e_end + vps), plab]
            pid.append(kind * f)
            P.append(p4)
            X.append(q[7:11])
    return {"pid": np.asarray(pid, np.int32), "p": np.asarray(P, float).reshape(-1, 4),
            "x": np.asarray(X, float).reshape(-1, 4)}


def _boost_to(v, p4):
    """p4 (E, px, py, pz) into the frame moving with velocity v (3,)."""
    v2 = float(v @ v)
    if v2 <= 0:
        return np.asarray(p4, float)
    g = 1.0 / np.sqrt(1.0 - min(v2, 0.999999))
    vp = float(v @ p4[1:])
    return np.r_[g * (p4[0] - vp), p4[1:] + ((g - 1) * vp / v2 - g * p4[0]) * v]


def drag_apply(p_had, rem, kept_u, fixed, kappa, shell, lmax, cells, tree, ecut=2.0):
    """--drag / --drag-kappa: before fragmentation every surviving parton loses Delta along its own direction
    (massless, on shell); Delta goes to the fluid as a soft row at the exit point (the four-momentum Delta (1, n));
    if the parton's rest-frame energy (lab energy outside the fluid) would fall below ecut, it is deposited whole.
    Delta = fixed, or kappa * L with L = shell / |cos theta| (theta: parton direction against the surface normal of
    the nearest freeze-out cell, both in the cell rest frame), capped at lmax; partons not in the kept table (never
    in the fluid): Delta = 0 with the rule. Returns (partons, removed, soft rows without sample, per-parton stats)."""
    q, r = p_had.copy(), rem.copy()
    k0 = kept_u[kept_u[:, 1] == 0] if len(kept_u) else np.zeros((0, 20))
    soft, stats = [], []
    for k in np.where((q[:, 2] >= 0) & (r == 0))[0]:
        pv = q[k, 4:7].copy()
        pa = float(np.sqrt(pv @ pv))
        if pa <= 0:
            continue
        n = pv / pa
        x = q[k, 7:11].copy()
        kr = None
        if len(k0):
            d = np.abs(k0[:, 11:15] - x).sum(1)
            j = int(np.argmin(d))
            if d[j] < 1e-6 * max(np.abs(x).sum(), 1.0):
                kr = k0[j]
        v = kr[17:20].astype(float) if kr is not None else np.zeros(3)
        cos_t, L = np.nan, np.nan
        if fixed is not None:
            delta = fixed
        elif kr is None:
            delta = 0.0
        else:
            t, z = x[0], x[3]
            tau = np.sqrt(max(t * t - z * z, 1e-12))
            eta = np.arctanh(np.clip(z / max(t, 1e-12), -0.999999, 0.999999))
            _, ic = tree.query([tau, x[1], x[2], tau * eta])
            c = cells[ic]
            d0, d1, d2, d3 = c[4], c[5], c[6], c[7]
            nt = np.cosh(eta) * d0 - np.sinh(eta) * d3 / tau
            nz = -np.sinh(eta) * d0 + np.cosh(eta) * d3 / tau
            N = np.array([nt, -d1, -d2, -nz])                      # contravariant normal (lab)
            ns = _boost_to(v, N)[1:]
            ps = _boost_to(v, np.r_[pa, pv])[1:]
            nn, pn = np.sqrt(ns @ ns), np.sqrt(ps @ ps)
            cos_t = float(ns @ ps / (nn * pn)) if nn > 1e-9 * max(abs(N[0]), 1e-12) and pn > 0 else 0.0
            L = min(shell / max(abs(cos_t), 1e-12), lmax)
            delta = kappa * L
        if delta <= 0:
            stats.append([k, 0.0, L, cos_t, 0, int(kr is not None), pa])
            continue
        p_new = max(pa - delta, 0.0)
        e_after = _boost_to(v, np.r_[p_new, n * p_new])[0] if kr is not None else p_new
        whole = e_after < ecut
        if whole:                     # deposited whole: its own row (the kept row if it has one)
            row = kr.copy() if kr is not None else np.r_[0, 0, q[k, 1], q[k, 3:7], x, x, 0.0, q[k, 3], 0, 0, 0]
            r[k] = 1
            dep = pa
        else:
            dp4 = np.r_[delta, n * delta]
            row = np.r_[0, 0, 21, dp4, x, x, 0.0, _boost_to(v, dp4)[0], v]
            q[k, 4:7] = n * p_new
            q[k, 3] = p_new
            dep = delta
        soft.append(row)
        stats.append([k, dep, L, cos_t, int(whole), int(kr is not None), pa])
    return q, r, soft, np.asarray(stats, float).reshape(-1, 7)


def surface_input(p, soft_u, kept_u, null=False):
    """The surface closure's input for one event: p (N, 14) the stored tagged partons (with null: LBT's holes and a
    positive copy of each with its hole's tags); soft_u / kept_u the deposition run's rows of this event, sample 0
    (the selection is the same in every sample, checked).  Returns (partons with t, x, y, z = the exit point for the
    kept ones, removed flags)."""
    q = p.copy()
    if null:
        h = q[q[:, 2] == -1]
        c = h.copy()
        c[:, 2] = 0
        q = np.vstack([h, c])
    removed = np.zeros(len(q), np.int32)
    cand = q[:, 2] >= 0
    for name, rows in (("soft", soft_u), ("kept", kept_u)):
        r0 = rows[rows[:, 1] == 0]
        for smp in np.unique(rows[:, 1]):
            if smp and not np.array_equal(rows[rows[:, 1] == smp][:, 2:], r0[:, 2:]):
                raise ValueError(f"the {name} rows of samples 0 and {int(smp)} differ")
        idx = match_rows(q, r0, cand)
        if (idx < 0).any() or len(np.unique(idx)) != len(idx):
            raise ValueError(f"{int((idx == -1).sum())} {name} rows without a parton, {int((idx == -2).sum())} "
                             f"ambiguous, {len(idx) - len(np.unique(idx))} matched twice")
        if name == "soft":
            removed[idx] = 1
        else:
            q[idx, 7:11] = r0[:, 11:15]          # the exit point (t, x, y, z where it leaves the fluid)
        cand[idx] = False
    return q, removed


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.anchor_side_y is not None:
        a.surface_partner = "spectator"
    import h5py
    import hdf5plugin  # noqa: F401
    from jetscape import hadronizer as hz
    from jetscape import pyjetscape_core as core

    src, out = os.path.abspath(a.jet_frag), os.path.abspath(a.out)
    if os.path.exists(out) and not a.force:
        sys.exit(f"rehadronize_icolored.py: {out} exists (--force to overwrite)")
    with h5py.File(src) as h:
        if "partons/data" not in h:
            sys.exit(f"rehadronize_icolored.py: {src} has no partons/ (run with --store-partons)")
        n = int(h.attrs["nunits_written"])
        po = h["partons/offsets"][: n + 1]
        par = h["partons/data"][: po[-1]].astype(np.float64)
        io = h["initiators/offsets"][: n + 1] if "initiators/offsets" in h else None
        ini = h["initiators/data"][: io[-1]].astype(np.float64) if io is not None else None
        units = {k: h[f"units/{k}"][:n] for k in UNIT_KEYS if f"units/{k}" in h}
        attrs = {k: h.attrs[k] for k in ATTR_KEYS if k in h.attrs}
        ecm = hz.collision_ecm(str(h.attrs.get("prod_user_xml", "")))
        unit_ids = h["units/unit"][:n] if "units/unit" in h else np.arange(n)
        ev_src = h["units/event"][:n] if "units/event" in h else np.arange(n)
        jh_stored = str(h.attrs.get("jet_hadronization_xml", ""))
    if a.strip_tags != "none" and "has_medium" not in units:
        sys.exit(f"rehadronize_icolored.py: --strip-tags needs units/has_medium in {src}")
    if a.thermal_ends and "has_medium" not in units:
        sys.exit(f"rehadronize_icolored.py: --thermal-ends needs units/has_medium in {src}")
    if a.deposit_soft is not None and ("has_medium" not in units or a.strip_tags != "none"):
        sys.exit(f"rehadronize_icolored.py: --deposit-soft needs units/has_medium in {src} and no --strip-tags")
    hf_in = None
    removed_in = None
    if a.beam_ends == "stored" and os.path.exists(src + ".removed.npz"):   # a prestep input: its deposited partons
        removed_in = np.asarray(np.load(src + ".removed.npz")["removed"], float)
    if a.beam_ends == "stored":
        from jetscape.hadrons_h5 import HadronFile
        hf_in = HadronFile(src)
        if not hf_in.has_hadronization_input:
            sys.exit(f"rehadronize_icolored.py: --beam-ends stored needs hadronization_input/ in {src}")
        try:                                     # the job's own eCMforHadronization, as close to the job as possible
            ecm = float(ET.fromstring(jh_stored).findtext("eCMforHadronization").strip())
        except (ET.ParseError, AttributeError, ValueError):
            pass

    surf = a.closure in ("surface", "surface_bridge", "reconnect_surface")
    n_out, src_of = n, np.arange(n)          # output unit -> source (tagged) unit; differs only with a surface run
    stranded_soft = []
    endback_rows = []
    drag_rows, drag_trees = [], {}
    audit_keys = AUDIT_KEYS + (SURFACE_AUDIT_KEYS if surf else ())
    if surf:
        if not a.surface_from:
            sys.exit("rehadronize_icolored.py: --colour-closure " + a.closure + " needs --surface-from")
        if a.strip_tags != "none" or a.deposit_soft is not None or a.thermal_ends or a.beam_ends == "sqrts6":
            sys.exit("rehadronize_icolored.py: the surface closures go without --strip-tags, --deposit-soft, "
                     "--thermal-ends, --beam-ends sqrts6")
        from jetscape.particlize_h5 import ParticlizeFile
        no_medium = a.surface_from == "none"      # p+p check: no deposition run, no fluid, no medium export
        sstem = os.path.abspath(a.surface_from) if not no_medium else None
    if surf and no_medium:
        med = {"holes": np.zeros((0, 16)), "soft": np.zeros((0, 20)), "kept": np.zeros((0, 20)),
               "thermal": np.zeros((0, 14))}
        med_attrs, med_root = {}, {}
        n_out, src_of = n, np.arange(n)
        pfile, ev_bg, t_fo = None, np.zeros(n, int), 0.15
        tseed = a.thermal_seed if a.thermal_seed is not None else int(attrs.get("prod_seed", 1) or 1)
        thermal_cache, partner_rows, stranded_soft, endback_rows = {}, [], [], []
        drag_rows, drag_trees = [], {}
    elif surf:
        with h5py.File(sstem + "_hybrid_medium.h5") as f:
            med = {k: f[k][:] for k in f}
            med_attrs = {k: dict(f[k].attrs) for k in f}
            med_root = dict(f.attrs)
        with h5py.File(sstem + "_hadrons_jet_frag.h5") as f:
            n_dep = int(f.attrs["nunits_written"])
            pth_dep = f["units/pthat"][:n_dep]
            ev_dep = f["units/event"][:n_dep] if "units/event" in f else np.arange(n_dep)
            units_dep = {k: f[f"units/{k}"][:n_dep] for k in UNIT_KEYS if f"units/{k}" in f}
        # the tagged events paired with the deposition run's by event number (a tagged run can lack an event its
        # in-job iColored could not hadronize); the output follows the deposition run's units, so the medium
        # export and the linked surfaces stay aligned; a unit without a tagged event is written empty and flagged
        # (units/colour_tagged_missing), its medium rows dropped
        if n_dep == n and np.array_equal(ev_dep, ev_src):
            src_of = np.arange(n)
        else:
            pos = {int(e): q for q, e in enumerate(ev_src)}
            src_of = np.array([pos.get(int(e), -1) for e in ev_dep])
            n_extra = n - int((src_of >= 0).sum())
            print(f"rehadronize_icolored.py: {src} has {n} events, {sstem} {n_dep}: paired by event number, "
                  f"{int((src_of < 0).sum())} without a tagged event (written empty), {n_extra} tagged events "
                  f"not in the deposition run (dropped)", file=sys.stderr)
        ok = src_of >= 0
        if not np.allclose(pth_dep[ok], units["pthat"][src_of[ok]]):
            sys.exit(f"rehadronize_icolored.py: {sstem} has other events than {src} (pTHat per event differs)")
        n_out = n_dep
        pfile = ParticlizeFile(sstem + "_particlize.h5")
        ev_bg = np.asarray(pfile.events("bg_unit"))
        with h5py.File(sstem + "_particlize.h5") as f:
            t_fo = float(np.float32(f.attrs["T_fo"]))       # Hybrid's Tc: the hydro's (float) freeze-out T
        tseed = a.thermal_seed if a.thermal_seed is not None else int(attrs.get("prod_seed", 1) or 1)
        thermal_cache = {}
        partner_rows = []
        stranded_soft = []                   # --stranded: survivors deposited (soft rows, the failing sample)
        endback_rows = []                    # --end-hadron-back: per end (unit, sample, pid, n, hadron, end, diff, ...)
        drag_rows, drag_trees = [], {}       # --drag / --drag-kappa: per parton (unit, row, deposit, L, cos, whole, fluid, p)

    had = ET.fromstring(ICOLORED_XML)
    had.find("colour_closure").text = a.closure
    had.find("colour_duplicates").text = a.duplicates
    if a.end_hadron_back:
        if a.surface_partner != "spectator":
            sys.exit("rehadronize_icolored.py: --end-hadron-back needs --surface-partner spectator")
        ET.SubElement(had, "end_hadron_back").text = "1"
    if a.anchor_side_y is not None:
        ET.SubElement(had, "anchor_side_y").text = f"{a.anchor_side_y:g}"
        ET.SubElement(had, "anchor_frame").text = "1" if a.anchor_frame == "anchor" else "0"
    if a.store_input or a.stranded != "off":     # --stranded needs the record of the failed attempt
        ET.SubElement(had, "store_input").text = "1"
    if ecm:
        had.find("eCMforHadronization").text = f"{ecm:g}"
    had_text = ET.tostring(had, encoding="unicode")

    workdir = os.path.abspath(a.workdir or (os.path.splitext(out)[0] + "_work"))
    os.makedirs(workdir, exist_ok=True)
    job_xml = os.path.join(workdir, "rehad_job.xml")
    with open(job_xml, "w") as f:
        # no automatic task list: iColored is only a module here (it would ask for <Hard><ISR>)
        f.write("<jetscape><enableAutomaticTaskListDetermination>false</enableAutomaticTaskListDetermination>"
                "<nEvents>1</nEvents><debug>off</debug><remark>off</remark><vlevel>0</vlevel>"
                "<Random><seed>1</seed></Random>" + had_text + "</jetscape>")
    main_xml = os.path.join(workdir, "jetscape_main.xml")
    rp._absolute_parent_paths(a.main_xml, main_xml, a.build)
    cwd = os.getcwd()
    os.chdir(workdir)
    try:
        jetscape = core.JetScapePerEvent()           # reads the XML only; iColored runs on given partons
        jetscape.SetXMLMainFileName(main_xml)
        jetscape.SetXMLUserFileName(job_xml)
        jetscape.Init()
        icolored = core.create_module("iColoredHadronization")
        icolored.Init()
        import uuid
        key = hz.uuid_key(str(uuid.uuid5(uuid.NAMESPACE_URL, os.path.basename(src))))   # reproducible per source
        h = hz.Hadronizer(core, colorless=icolored, base_seed=a.seed, prod=key)   # hadronize_partons dispatches
        meta = {**attrs, "source": os.path.basename(src), "rehadronized_from": src, "hadronization": "icolored", "colour_closure": a.closure, "beam_ends": a.beam_ends, "strip_tags": a.strip_tags, "deposit_soft": float(a.deposit_soft or 0.0), "thermal_ends": int(a.thermal_ends),
                "hadronize_xml": had_text, "base_seed": a.seed, "seed_scheme": "production_file",
                "hadrons_only": True, "legs": ["jet"], "music_input": "", "x_had": "none", "n_frag": a.n_frag,
                **hz.tag_attrs("jet_frag", core, {}),
                **({"jet_hadronization_xml": had_text, "hadronization_input_stored": True} if a.store_input else {})}
        h.open("jet_frag", out, n_samples=a.n_frag, attrs=meta, keep_bits={"p": None, "x": None},
               eta_max=None, charged_only=False, positions=False, initiators=ini is not None, partons=True,
               **({"hadronization_input": True} if a.store_input else {}))
        n_neg = n_pos = 0
        audits = []
        try:
            for i in range(n_out):
                ti = int(src_of[i])               # the tagged event of output unit i (-1: none)
                if ti < 0:                        # a deposition-run event the tagged run lacks: empty, flagged
                    sc = {k: (v[i].item() if hasattr(v[i], "item") else v[i]) for k, v in units_dep.items()}
                    w = h.writers["jet_frag"]
                    kw = {"partons": np.zeros((0, 14))} if getattr(w, "_par", None) is not None else {}
                    if a.store_input:
                        kw["hadronization_input"] = np.zeros((0, 8))
                    ini0 = np.zeros((0, ini.shape[1])) if ini is not None else None
                    w.append_unit([hz._empty_hadrons() for _ in range(a.n_frag)], ini0, **kw, unit=i, event=i,
                                  seed=0, n_partons=0, **sc)
                    audits.append([1.0 if k_ == "tagged_missing" else 0.0 for k_ in audit_keys])
                    continue
                p_i = par[po[ti]: po[ti + 1]].copy()
                pstat_i = p_i[:, 2].copy()          # as stored (PythiaIsrGun's 1000 kept apart for --strip-tags)
                p_i[p_i[:, 2] == 1000, 2] = 0     # PythiaIsrGun's label (iColored takes every pstat >= 0 anyway)
                ini_i = ini[io[ti]: io[ti + 1]] if ini is not None else None
                sc = {k: (v[ti].item() if hasattr(v[ti], "item") else v[ti]) for k, v in units.items()}
                # Pythia can fail to fragment a configuration (e.g. a ministring below threshold); iColored
                # then throws (with closure fake it does not retry itself).  Retry with up to MAX_RESEED other
                # seeds (h.seed of sample 1, 2, ...), counted per event in units/colour_reseeded; duplicate
                # colour tags are not retried.
                # If every seed fails (a configuration Pythia cannot fragment, e.g. a massless charm quark on a
                # string with a collinear 1 GeV fake end: below the two-hadron threshold), the event is written
                # with no hadrons (its partons kept) and counted in units/colour_failed.
                if a.beam_ends == "sqrts6":
                    p_had, nb, eb, n_open = add_beam_ends(p_i, ecm or 200.0)
                    sc = {**sc, "beam_ends": nb, "beam_end_energy": eb, "open_tags_before": n_open}
                elif a.beam_ends == "stored":
                    rows, nb, eb, n_open, n_bad = stored_remnants(
                        p_i, hf_in.hadronization_input(int(unit_ids[ti])),
                        removed_in[removed_in[:, 0] == int(unit_ids[ti]), 3:6] if removed_in is not None else None)
                    if a.remnant_shower == "beam" and len(rows):
                        rows[:, 0] = -1                  # as the job's iColored: shower -1 = beam remnants
                    p_had = np.vstack([p_i, rows]) if len(rows) else p_i
                    sc = {**sc, "beam_ends": nb, "beam_end_energy": eb, "open_tags_before": n_open,
                          "open_tags_not_holes": n_bad}
                else:
                    p_had = p_i
                if a.strip_tags != "none":
                    ns = 0
                    if int(units["has_medium"][ti]):
                        p_had, ns = strip_tags(p_had, len(p_i), pstat_i, a.strip_tags)
                    sc = {**sc, "stripped_partons": ns}
                if a.deposit_soft is not None:
                    nd, ed = 0, 0.0
                    if int(units["has_medium"][ti]):
                        p_had, nd, ed = deposit_soft(p_had, len(p_i), pstat_i, a.deposit_soft)
                    sc = {**sc, "deposited_partons": nd, "deposited_energy": ed}
                te = np.zeros((0, 14))
                rem_i = None
                spec = None
                if surf:
                    bgu = int(ev_bg[i])
                    try:
                        p_had, rem_i = surface_input(p_had if a.beam_ends == "stored" else p_i,
                                                     med["soft"][med["soft"][:, 0] == i],
                                                     med["kept"][med["kept"][:, 0] == i], null=a.surface_null)
                    except ValueError as err:
                        sys.exit(f"rehadronize_icolored.py: unit {i}: {err}")
                    if a.beam_ends == "stored" and not a.surface_null:   # lines to remnants / remnants' partner gone
                        nrem = int(a.beam_ends == "stored") and len(rows)
                        isr = np.zeros(len(p_had), bool)
                        if nrem:
                            isr[len(p_had) - nrem:] = True
                        alive = (p_had[:, 2] >= 0) & (rem_i == 0) & ~isr
                        gone = ((p_had[:, 2] == -1) | (rem_i == 1)) & ~isr
                        rc = set(p_had[isr, 12].astype(int)) - {0}
                        ra = set(p_had[isr, 13].astype(int)) - {0}
                        jc, ja = set(p_had[alive, 12].astype(int)) - {0}, set(p_had[alive, 13].astype(int)) - {0}
                        gc, ga = set(p_had[gone, 12].astype(int)) - {0}, set(p_had[gone, 13].astype(int)) - {0}
                        med_tags = gc | ga        # as the closure: any tag of a deposited parton or a hole
                        sc = {**sc, "lines_to_remnants": len(rc & ja) + len(ra & jc),
                              "remnant_lines_to_medium": len(rc & med_tags) + len(ra & med_tags)}
                        n_retag = 0
                        if a.remnant_medium_ends == "chain":   # remnant lines into the medium: fresh tags, no end
                            fresh = int(np.abs(p_had[:, 12:14]).max()) + 1000
                            for rr in np.where(isr)[0]:
                                if int(p_had[rr, 12]) in med_tags:
                                    p_had[rr, 12] = fresh; fresh += 1; n_retag += 1
                                if int(p_had[rr, 13]) in med_tags:
                                    p_had[rr, 13] = fresh; fresh += 1; n_retag += 1
                        sc = {**sc, "remnant_lines_retagged": n_retag}
                    v_rem = {}
                    if a.beam_ends == "stored" and not a.surface_null and nrem:
                        # a remnant line whose partner was deposited ends in the fluid there: the remnant is put at
                        # that partner's exit point (soft table) with its cell velocity, so its medium end sits there
                        so_u = med["soft"][(med["soft"][:, 0] == i) & (med["soft"][:, 1] == 0)]
                        gone_rows = np.where(rem_i == 1)[0]
                        for rr in np.where(isr)[0]:
                            tags = {int(p_had[rr, 12]), int(p_had[rr, 13])} - {0}
                            for kk in gone_rows:
                                if not ({int(p_had[kk, 12]), int(p_had[kk, 13])} & tags) or not len(so_u):
                                    continue
                                d = np.abs(so_u[:, 3:7] - p_had[kk, 3:7]).sum(1)
                                jj = int(np.argmin(d))
                                if d[jj] < 1e-6 * max(p_had[kk, 3], 1e-9):
                                    p_had[rr, 7:11] = so_u[jj, 11:15]
                                    v_rem[int(rr)] = so_u[jj, 17:20].astype(float)
                                    break
                        # a remnant line that ends on a hole: the hole's position at Tc (holes table), the flow of the
                        # nearest freeze-out cell there
                        ho_u = med["holes"][(med["holes"][:, 0] == i) & (med["holes"][:, 1] == 0)]
                        hole_rows = np.where((p_had[:, 2] == -1) & ~isr)[0]
                        for rr in np.where(isr)[0]:
                            if int(rr) in v_rem or not len(ho_u) or pfile is None:
                                continue
                            tags = {int(p_had[rr, 12]), int(p_had[rr, 13])} - {0}
                            for kk in hole_rows:
                                if not ({int(p_had[kk, 12]), int(p_had[kk, 13])} & tags):
                                    continue
                                d = np.abs(ho_u[:, 3:7] - p_had[kk, 3:7]).sum(1)
                                jj = int(np.argmin(d))
                                if d[jj] >= 1e-6 * max(abs(p_had[kk, 3]), 1e-9):
                                    continue
                                xe = ho_u[jj, 11:15].astype(float)
                                if bgu not in drag_trees:
                                    drag_trees.clear()
                                    cc = np.asarray(pfile.surface_unit("bg", bgu), float)
                                    from scipy.spatial import cKDTree
                                    drag_trees[bgu] = (cc, cKDTree(np.c_[cc[:, 0], cc[:, 1], cc[:, 2], cc[:, 0] * cc[:, 3]]))
                                cc, tr = drag_trees[bgu]
                                tau = np.sqrt(max(xe[0] ** 2 - xe[3] ** 2, 1e-12))
                                eta = np.arctanh(np.clip(xe[3] / max(xe[0], 1e-12), -0.999999, 0.999999))
                                _, ic = tr.query([tau, xe[1], xe[2], tau * eta])
                                c = cc[ic]
                                ut = np.cosh(eta) * c[8] + np.sinh(eta) * c[11]
                                uz = np.sinh(eta) * c[8] + np.cosh(eta) * c[11]
                                p_had[rr, 7:11] = xe
                                v_rem[int(rr)] = np.array([c[9], c[10], uz]) / ut
                                break
                        sc = {**sc, "remnants_moved_to_exit": len(v_rem)}
                    if a.surface_partner == "none":     # R: no partner, medium ends to the reconnect chain
                        spec = {"pid": np.zeros(0, np.int32), "p": np.zeros((0, 4)), "x": np.zeros((0, 4))}
                    elif a.surface_partner != "thermal":   # per-event candidates at the survivors' exit points
                        spec = spectator_list(p_had, rem_i, med["kept"][med["kept"][:, 0] == i], a.spectator_mode,
                                              a.spectator_energy,
                                              np.random.default_rng(int(h.seed("jet_frag", i, 77777))),
                                              ecm or 200.0, a.surface_partner == "beam", v_over=v_rem)
                    if a.drag is not None or a.drag_kappa is not None:   # drag before fragmentation (local test)
                        if pfile is None:
                            drag_trees[bgu] = (None, None)
                        if bgu not in drag_trees:
                            drag_trees.clear()
                            cc = np.asarray(pfile.surface_unit("bg", bgu), float)
                            from scipy.spatial import cKDTree
                            drag_trees[bgu] = (cc, cKDTree(np.c_[cc[:, 0], cc[:, 1], cc[:, 2], cc[:, 0] * cc[:, 3]]))
                        cc, tr = drag_trees[bgu]
                        p_had, rem_i, dsoft, dst = drag_apply(p_had, rem_i, med["kept"][med["kept"][:, 0] == i],
                                                              a.drag, a.drag_kappa, a.drag_shell, a.drag_lmax, cc, tr,
                                                              ecut=a.drag_ecut)
                        for jj in range(a.n_frag):
                            for row in dsoft:
                                rr = np.asarray(row, float).copy()
                                rr[0], rr[1] = i, jj
                                stranded_soft.append(rr)
                        if len(dst):
                            drag_rows.append(np.c_[np.full(len(dst), i), dst])
                    if a.surface_null:
                        p_i = p_had.copy()               # partons/: the null input (holes and copies)
                if a.thermal_ends:
                    if int(units["has_medium"][ti]):
                        p_had, te = thermal_ends(p_had, np.random.default_rng(int(h.seed("jet_frag", i, 99999))), a.te_etamax)
                    sc = {**sc, "thermal_ends": len(te), "thermal_end_energy": float(te[:, 3].sum())}
                w = h.writers["jet_frag"]
                p_store = p_i
                if len(te):                        # --thermal-ends: the partners, taken from the medium, as pstat -2
                    te_s = te.copy(); te_s[:, 2] = -2
                    p_store = np.vstack([p_i, te_s])
                kw = {"partons": p_store} if getattr(w, "_par", None) is not None else {}   # partons/: the originals
                frags, seed, k0, failed, aud = [], None, 0, 0, {}
                failed_all, reseeded_all, n_str_dep, n_str_had = 0, 0, 0, 0
                n_spec, e_spec = 0, 0.0
                anc_E = anc_A = anc_back = anc_back_pz = anc_kept = anc_ndeb = 0.0
                for j in range(a.n_frag):
                    f_j, fail_j = None, 0
                    pr_last = np.zeros((0, 14))
                    for k in range(MAX_RESEED + 1):
                        seed_k = int(h.seed("jet_frag", i, 100 * j + k))
                        if os.environ.get("JS_STRING_DIAG"):   # local string diagnostic: the key of this call
                            os.environ["JS_SD_KEY"] = f"{i} {j} {k}"
                        try:
                            if surf:
                                if spec is None and (bgu, j) not in thermal_cache:
                                    if len(thermal_cache) > 8:
                                        thermal_cache.clear()
                                    cells = np.asarray(pfile.surface_unit("bg", bgu), np.float32)
                                    thermal_cache[(bgu, j)] = core.thermal_partons_sample(
                                        cells, int((tseed * 1000003 + bgu * 1009 + j) % 4000000000), t_fo)
                                th_j = thermal_cache[(bgu, j)] if spec is None else spec
                                f_j = core.hadronize_partons_surface(icolored, p_had, rem_i, th_j, seed_k)
                                pr = f_j.pop("partners")
                                n_spec += len(pr) if spec is not None else 0
                                e_spec += float(pr[:, 5].sum()) if (spec is not None and len(pr)) else 0.0
                                pr_last = pr
                                if len(pr) and a.surface_partner != "beam" and a.anchor_side_y is None:
                                    partner_rows.append(np.column_stack([
                                        np.full(len(pr), i), np.full(len(pr), j), np.ones(len(pr)), pr[:, 0],
                                        pr[:, 5:9], pr[:, 10:14], pr[:, 9], np.zeros(len(pr))]))
                                break
                            f_j = core.hadronize_partons(icolored, p_had, seed_k) if len(p_had) else hz._empty_hadrons()
                            break
                        except RuntimeError as err:
                            print(f"rehadronize_icolored.py: unit {i}, sample {j}, seed {k}: {err}", file=sys.stderr)
                            if "Pythia could not hadronize" not in str(err):
                                raise
                            if k == MAX_RESEED:
                                fail_j = 1
                                f_j = hz._empty_hadrons()
                    if fail_j and a.stranded != "off":
                        # --stranded: take the survivors of the lightest colour singlet of the failed record off
                        # the string (this sample only) and hadronize the rest again
                        p_j, rem_j, extra = p_had, rem_i, []
                        for r in range(3):
                            try:
                                inp = core.hadronization_input_numpy(icolored)
                            except Exception:   # noqa: BLE001
                                break
                            elig = (p_j[:, 2] >= 0) & ((rem_j == 0) if rem_j is not None else True)
                            rows = stranded_rows(inp, p_j, elig)
                            if not rows:
                                break
                            dep, had = [], []
                            for rr in rows:
                                km = None
                                if surf:            # its exit row (kept table, this sample) becomes a soft row
                                    kt = med["kept"]
                                    kt = kt[(kt[:, 0] == i) & (kt[:, 1] == j)]
                                    if len(kt):
                                        d = np.abs(kt[:, 3:7] - p_j[rr, 3:7]).sum(1)
                                        if d.min() < 1e-6 * max(p_j[rr, 3], 1e-9):
                                            km = kt[int(np.argmin(d))]
                                (dep if km is not None else had).append((rr, km))
                            if dep:
                                rem_j = rem_j.copy()
                                for rr, km in dep:
                                    rem_j[rr] = 1
                                    extra.append(("soft", km))
                            for rr, _ in had:
                                q = p_j[rr]
                                hid = STRANDED_HADRON.get(abs(int(q[1])), 111) * (1 if q[1] > 0 or q[1] == 21 else -1)
                                hid = 111 if abs(hid) == 111 else hid
                                m = M_HADRON[abs(hid)]
                                extra.append(("hadron", (hid, np.r_[np.sqrt(m * m + (q[4:7] ** 2).sum()), q[4:7]],
                                                         np.r_[q[7:11]], m)))
                            if had:
                                keep = np.ones(len(p_j), bool)
                                keep[[rr for rr, _ in had]] = False
                                p_j = p_j[keep]
                                rem_j = rem_j[keep] if rem_j is not None else None
                            seed_k = int(h.seed("jet_frag", i, 100 * j + 50 + r))
                            try:
                                if surf:
                                    th_j = thermal_cache[(bgu, j)] if spec is None else spectator_list(
                                        p_j, rem_j, med["kept"][med["kept"][:, 0] == i], a.spectator_mode,
                                        a.spectator_energy, np.random.default_rng(int(h.seed("jet_frag", i, 77777))),
                                        ecm or 200.0, a.surface_partner == "beam")
                                    f_j = core.hadronize_partons_surface(icolored, p_j, rem_j, th_j, seed_k)
                                    pr = f_j.pop("partners")
                                    pr_last = pr
                                    if len(pr) and a.surface_partner != "beam" and a.anchor_side_y is None:
                                        partner_rows.append(np.column_stack([
                                            np.full(len(pr), i), np.full(len(pr), j), np.ones(len(pr)), pr[:, 0],
                                            pr[:, 5:9], pr[:, 10:14], pr[:, 9], np.zeros(len(pr))]))
                                else:
                                    f_j = (core.hadronize_partons(icolored, p_j, seed_k) if len(p_j)
                                           else hz._empty_hadrons())
                                fail_j = 0
                                break
                            except RuntimeError as err:
                                print(f"rehadronize_icolored.py: unit {i}, sample {j}, stranded {r}: {err}",
                                      file=sys.stderr)
                                if "Pythia could not hadronize" not in str(err):
                                    raise
                        if fail_j:
                            f_j = hz._empty_hadrons()
                        else:
                            for kind, x in extra:
                                if kind == "soft":
                                    km = x.copy()
                                    stranded_soft.append(km)
                                    n_str_dep += 1
                                else:
                                    hid, p4, x4, m = x
                                    f_j = {"pid": np.r_[np.asarray(f_j["pid"]), hid].astype(np.int32),
                                           "pstat": np.r_[np.asarray(f_j["pstat"]), 0].astype(np.int32),
                                           "p": np.vstack([np.asarray(f_j["p"]).reshape(-1, 4), p4]).astype(np.float32),
                                           "x": np.vstack([np.asarray(f_j["x"]).reshape(-1, 4), x4]).astype(np.float32),
                                           **({"mass": np.r_[np.asarray(f_j["mass"]), m].astype(np.float32)}
                                              if "mass" in f_j else {})}
                                    n_str_had += 1
                    if a.end_hadron_back and not fail_j and len(f_j["pid"]):
                        pst = np.asarray(f_j["pstat"]).astype(np.int64)
                        mk = pst <= -800000000
                        if mk.any():
                            P4 = np.asarray(f_j["p"], float).reshape(-1, 4)
                            X4 = np.asarray(f_j["x"], float).reshape(-1, 4)
                            pid0 = -pst[mk] - 800000000 - 10000000
                            keys = [tuple(np.round(x, 5)) for x in X4[mk]]
                            ends = pr_last if len(pr_last) else np.zeros((0, 14))
                            kt = med["kept"]
                            kt = kt[(kt[:, 0] == i) & (kt[:, 1] == 0)]
                            for key in dict.fromkeys(keys):
                                sel = np.array([k_ == key for k_ in keys])
                                h4 = P4[mk][sel].sum(0)
                                xe = np.array(key)
                                e4 = np.zeros(4)
                                if len(ends):
                                    d = np.abs(ends[:, 10:14] - xe).sum(1)
                                    jj = int(np.argmin(d))
                                    if d[jj] < 1e-3:
                                        e4 = ends[jj, 5:9]
                                q = p_had[(np.abs(p_had[:, 7:11] - xe).sum(1) < 1e-3) & (p_had[:, 2] >= 0)]
                                nq = q[0, 4:7] / max(np.sqrt((q[0, 4:7] ** 2).sum()), 1e-12) if len(q) else np.zeros(3)
                                v = np.zeros(3)
                                if len(kt):
                                    dk = np.abs(kt[:, 11:15] - xe).sum(1)
                                    if dk.min() < 1e-3:
                                        v = kt[int(np.argmin(dk)), 17:20].astype(float)
                                v2 = min(float(v @ v), 0.999999)
                                g = 1.0 / np.sqrt(1.0 - v2)
                                estar = g * (h4[0] - v @ h4[1:])
                                m = np.sqrt(max(h4[0] ** 2 - (h4[1:] ** 2).sum(), 0.0))
                                stranded_soft.append(np.r_[i, j, int(pid0[sel][0]), h4, xe, xe, m, estar, v])
                                endback_rows.append(np.r_[i, j, int(pid0[sel][0]), int(sel.sum()), h4, e4, h4 - e4,
                                                          (h4[1:] - e4[1:]) @ nq, np.hypot(h4[1], h4[2]),
                                                          0.5 * np.log(max(h4[0] + h4[3], 1e-12) / max(h4[0] - h4[3], 1e-12)),
                                                          estar])
                            f_j = {k_: (np.asarray(v_)[~mk] if hasattr(v_, "__len__") and len(v_) == len(mk) else v_)
                                   for k_, v_ in f_j.items()}
                    if a.anchor_side_y is not None and not fail_j and len(f_j["pid"]):
                        pst = np.asarray(f_j["pstat"])
                        deb = pst == -9
                        P4 = np.asarray(f_j["p"], float).reshape(-1, 4)
                        d4 = P4[deb].sum(0)
                        a4 = pr_last[:, 5:9].sum(0) if len(pr_last) else np.zeros(4)
                        surv = (p_had[:, 2] >= 0) & ((rem_i == 0) if rem_i is not None else True)
                        anc_E += d4[0] / a.n_frag
                        anc_A += a4[0] / a.n_frag
                        anc_back += (d4[0] - a4[0]) / a.n_frag
                        anc_back_pz += (d4[3] - a4[3]) / a.n_frag
                        anc_kept += P4[~deb, 0].sum() / max(p_had[surv, 3].sum(), 1e-9) / a.n_frag
                        anc_ndeb += int(deb.sum()) / a.n_frag
                        f_j = {k_: (np.asarray(v_)[~deb] if hasattr(v_, "__len__") and len(v_) == len(deb) else v_)
                               for k_, v_ in f_j.items()}
                    failed_all += fail_j
                    reseeded_all += int(k > 0)
                    if j == 0:                     # sample 0: the seed, retries and colour audit of the event
                        seed, k0, failed = seed_k, k, fail_j
                        aud = {} if fail_j else dict(core.jet_hadronization_colour_audit(icolored))
                        if a.store_input:          # sample 0's Pythia input (empty if it failed)
                            kw["hadronization_input"] = (np.zeros((0, 8)) if fail_j or not len(p_had)
                                                         else core.hadronization_input_numpy(icolored))
                    frags.append(f_j)
                w.append_unit(frags, ini_i, **kw, unit=i, event=i, seed=seed, n_partons=len(p_i), **sc)
                aud["reseeded"] = k0
                aud["failed"] = failed
                aud["failed_samples"] = failed_all
                aud["reseeded_samples"] = reseeded_all
                aud["stranded_deposited"] = n_str_dep
                aud["stranded_hadrons"] = n_str_had
                aud["end_partners"] = n_spec / max(a.n_frag, 1)
                aud["end_partner_energy"] = e_spec / max(a.n_frag, 1)
                aud.update({"anchor_debris_E": anc_E, "anchor_E": anc_A, "anchor_back_E": anc_back,
                            "anchor_back_pz": anc_back_pz, "anchor_kept_frac": anc_kept, "anchor_debris_n": anc_ndeb})
                audits.append([float(aud.get(k_, 0)) for k_ in audit_keys])
                ps = np.asarray(frags[0]["pstat"]) if len(frags[0]["pid"]) else np.zeros(0)
                n_neg += int((ps == -1).sum()); n_pos += int((ps != -1).sum())
            h.set_attrs({"nevents": n_out, "complete_job": True})
        finally:
            h.close(complete=True)
    finally:
        os.chdir(cwd)
    A = np.array(audits).reshape(-1, len(audit_keys))
    with h5py.File(out, "a") as f:                     # the colour audit per event, next to the event record
        for k, col in zip(audit_keys, A.T):
            f.create_dataset(f"units/colour_{k}", data=col)
        f.attrs["colour_audit_mean"] = json.dumps({k: float(c.mean()) for k, c in zip(audit_keys, A.T)})
    m = dict(zip(audit_keys, A.mean(0)))
    if surf and not no_medium:
        # the partners in Hybrid's medium format, with the deposition run's holes, soft and kept; its surfaces
        # linked next to it, so return_job.py returns partners (-841), holes (-842) and soft (+843)
        ostem = out.replace("_hadrons_jet_frag.h5", "")
        th = np.vstack(partner_rows) if partner_rows else np.zeros((0, 14))
        with h5py.File(ostem + "_hybrid_medium.h5", "w") as f:
            for k, v in med_root.items():
                f.attrs[k] = v
            f.attrs["jet_frag"] = os.path.basename(out)
            f.attrs["surface_closure"] = (f"iColored <colour_closure> {a.closure} on {src}; holes, soft, kept from "
                                          f"{sstem}_hybrid_medium.h5; thermal = the surface partners (kind 1)")
            miss = np.where(src_of < 0)[0]
            for k, v in med.items():
                if k != "thermal" and len(miss) and v.ndim == 2 and len(v):
                    v = v[~np.isin(v[:, 0], miss)]
                if k == "soft" and stranded_soft:     # --stranded: the survivors deposited in a failing sample
                    v = np.vstack([v, np.asarray(stranded_soft, dtype=v.dtype)])
                d = f.create_dataset(k, data=th if k == "thermal" else v)
                for ak, av in med_attrs[k].items():
                    d.attrs[ak] = av
        if a.drag is not None or a.drag_kappa is not None:
            np.savez(ostem + "_drag.npz", rows=np.vstack(drag_rows) if drag_rows else np.zeros((0, 8)),
                     cols=np.array(["unit", "row", "deposit_E", "L", "cos_theta", "whole", "in_fluid", "p_before"]))
        if a.end_hadron_back:
            np.savez(ostem + "_endback.npz", rows=np.asarray(endback_rows, float).reshape(-1, 20),
                     cols=np.array(["unit", "sample", "primary_pid", "n_final", "hE", "hpx", "hpy", "hpz", "eE", "epx",
                                    "epy", "epz", "dE", "dpx", "dpy", "dpz", "dp_along_parton", "h_pt", "h_y", "h_Estar"]))
        link = ostem + "_particlize.h5"
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(sstem + "_particlize.h5", link)
        print(f"rehadronize_icolored.py: surface closure {a.closure}: per event removed {m['deposited']:.1f} "
              f"({m['deposited_energy']:.1f} GeV), medium ends {m['medium_ends']:.2f}, beam ends {m['beam_ends']:.2f}, "
              f"medium pairs joined {m['bridged']:.2f} (across showers {m['bridged_cross']:.2f}), thermal partners "
              f"{m['surface_partners']:.2f} ({m['surface_partner_energy']:.2f} GeV), medium ends to fallbacks "
              f"{m['medium_unclosed']:.3f}; -> {ostem}_hybrid_medium.h5")
    print(f"rehadronize_icolored.py: {os.path.basename(src)} -> {out}: {n} events, "
          f"{n_pos / max(n, 1):.1f} hadrons per event; closure {a.closure}: open ends "
          f"{m['unpaired_col'] + m['unpaired_acol']:.1f}, reconnected {m['reconnected']:.1f} "
          f"(+{m['reconnected_cross']:.1f} across showers), partners {m['partners']:.1f} ({m['partner_energy']:.1f} GeV), "
          f"fakes {m['fakes']:.1f} ({m['fake_energy']:.1f} GeV), retries {m['retries']:.2f}, duplicate tags "
          f"{m['duplicate_tags']:.2f}, events reseeded {int((A[:, AUDIT_KEYS.index('reseeded')] > 0).sum())}, failed (no hadrons) {int(A[:, AUDIT_KEYS.index('failed')].sum())} (sample 0; all samples: {int(A[:, AUDIT_KEYS.index('failed_samples')].sum())} of {n * a.n_frag} without hadrons, {int(A[:, AUDIT_KEYS.index('reseeded_samples')].sum())} reseeded), holes {m['holes']:.1f} ({m['hole_energy']:.1f} GeV, not hadronized) per event")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
