"""jetscape.prod.hadronization -- the hadronization blocks of the production drivers: the
in-job ColorlessHadronization of the vacuum and one-stage drivers (hadronize_blocks), and the
re-hadronizers' minimal user XML (user_xml).  Until GLACIER step 4(c) in
example/prod_AuAu_0_10_jet/run_prod_vacuum.py and prod_OO_isr/rehadronize_jets.py."""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET

from . import xmledit

#: the hadronization XML of the examples' config/ (every driver's default --hadronize-xml)
HADRONIZE_XML_NAME = "hadronize.xml"

def hadronize_blocks(a, ecm: float):
    """--hadronize-xml's <JetHadronization> with eCMforHadronization = ``ecm`` -> (the block
    as recorded, the <jetscape> document the module reads, the file's own value)."""
    from jetscape import hadronizer as hz

    root = ET.parse(a.hadronize_xml).getroot()
    had = root.find("JetHadronization")
    if had is None:
        sys.exit(f"run_prod_vacuum.py: {a.hadronize_xml} has no <JetHadronization>")
    if (xmledit.text(had, "name") or "").lower() != "colorless":
        sys.exit(f"run_prod_vacuum.py: {a.hadronize_xml}: <JetHadronization><name> must be "
                 "colorless")
    was = hz.set_hadronization_ecm(root, ecm)
    try:
        hz.apply_decay_level(had, getattr(a, "decay_level", "legacy"))
    except ValueError as err:
        sys.exit(f"run_prod_vacuum.py: {err}")
    text = ET.tostring(had, encoding="unicode")
    return text, "<jetscape>" + text + "</jetscape>", was


def user_xml(jet_hadronization_xml, decays, lines=(), decay_level=None):
    """A user XML with only the job's effective <JetHadronization>, plus extra Pythia
    lines appended to its <LinesToRead> (and with decay_level "base" the base level's,
    jetscape.hadronizer.apply_decay_level)."""
    root = ET.fromstring("<jetscape><enableAutomaticTaskListDetermination>false"
                         "</enableAutomaticTaskListDetermination><nEvents>1</nEvents>"
                         "<vlevel>0</vlevel><Random><seed>1</seed></Random></jetscape>")
    for w in ("JetScapeWriterAscii", "JetScapeWriterAsciiGZ", "JetScapeWriterHepMC",
              "JetScapeWriterFinalStatePartonsAscii", "JetScapeWriterFinalStateHadronsAscii"):
        ET.SubElement(root, w).text = "off"
    jh = ET.fromstring(jet_hadronization_xml)
    for tag in ("reseed_per_event", "store_input"):   # the seed comes with every event
        if jh.find(tag) is not None:
            jh.remove(jh.find(tag))
    if decays is not None:
        w = jh.find("weak_decays")
        if w is None:
            w = ET.SubElement(jh, "weak_decays")
        w.text = decays
    if lines:
        n = jh.find("LinesToRead")
        if n is None:
            n = ET.SubElement(jh, "LinesToRead")
        old = [s.strip() for s in (n.text or "").splitlines() if s.strip()]
        n.text = "\n" + "".join(f"  {s}\n" for s in old + [s.strip() for s in lines])
    from jetscape import hadronizer as hz
    hz.apply_decay_level(jh, decay_level)
    root.append(jh)
    return root
