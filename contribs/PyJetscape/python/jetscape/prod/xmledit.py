"""jetscape.prod.xmledit -- editing the drivers' job XMLs: an element's text, set a value
(creating missing elements), --xml-set PATH=VALUE with its checks.  Until GLACIER step 4(c) in
example/prod_AuAu_0_10_jet/run_prod_jet.py (_text, _set, _set_text, _xml_path, apply_xml_set,
check_xml_set); set_xml_paths is run_prod_jet_single.py's apply_xml_set."""

from __future__ import annotations

import xml.etree.ElementTree as ET

def text(node, path):
    n = node.find(path)
    return None if n is None or n.text is None else n.text.strip()


def set_value(parent, tag, value):
    n = parent.find(tag)
    if n is None:
        n = ET.SubElement(parent, tag)
    n.text = f" {value} "
    return n


def xml_path(root, path, create):
    """The element at PATH below root ('A/B[2]/C'): a tag without an index must be unique among
    its siblings; create: make missing plain steps.  -> (element, None) or (None, problem)."""
    node = root
    for step in path.strip().strip("/").split("/"):
        tag, idx = step, None
        if step.endswith("]") and "[" in step:
            tag, idx = step[:-1].split("[", 1)
            if not idx.isdigit() or int(idx) < 1:
                return None, f"{path}: bad index in {step!r}"
            idx = int(idx)
        kids = node.findall(tag)
        if idx is not None:
            if idx > len(kids):
                return None, f"{path}: <{tag}> occurs {len(kids)} time(s), no [{idx}]"
            node = kids[idx - 1]
        elif len(kids) > 1:
            return None, (f"{path}: <{tag}> occurs {len(kids)} times there; give its index "
                          f"({tag}[1] ... {tag}[{len(kids)}])")
        elif kids:
            node = kids[0]
        elif create:
            node = ET.SubElement(node, tag)
        else:
            return None, f"{path}: no such element"
    return node, None


def apply_xml_set(root, settings):
    """--xml-set PATH=VALUE on the user XML (before the driver's own settings) -> (problems,
    the settings applied, for check_xml_set)."""
    problems, applied = [], []
    for s in settings:
        if "=" not in s:
            problems.append(f"--xml-set {s!r}: need PATH=VALUE")
            continue
        path, value = (x.strip() for x in s.split("=", 1))
        node, why = xml_path(root, path, create=True)
        if why:
            problems.append(f"--xml-set {why}")
        elif len(node):
            problems.append(f"--xml-set {path}: <{node.tag}> has child elements, not a value")
        else:
            node.text = f" {value} "
            applied.append(s)
    return problems, applied


def check_xml_set(root, settings):
    """After the driver's settings: every --xml-set value is still in the job XML (the driver
    sets some elements itself: those are refused) -> problems."""
    problems = []
    for s in settings:
        if "=" not in s:
            continue
        path, value = (x.strip() for x in s.split("=", 1))
        node, _ = xml_path(root, path, create=False)
        got = None if node is None or node.text is None else node.text.strip()
        if got != value:
            problems.append(f"--xml-set {path}={value}: the driver sets this element itself "
                            f"(job XML: {got!r}); use its command-line option instead")
    return problems


def set_text(parent, tag, value):
    """As set_value, without the padding (for strings compared or used as paths verbatim)."""
    n = set_value(parent, tag, value)
    n.text = str(value)
    return n


def set_xml_paths(root, settings) -> None:
    for s in settings:
        path, value = s.split("=", 1)
        node = root.find(path.strip())
        if node is None:                             # create the missing elements
            node = root
            for tag in path.strip().split("/"):
                node = node.find(tag) if node.find(tag) is not None else ET.SubElement(node, tag)
        node.text = f" {value.strip()} "
