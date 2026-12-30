"""Turn a catalyst description into model inputs (only things known before testing it)."""
import re
import numpy as np
from pymatgen.core import Element

METALS = ("Li Be Na Mg Al K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Sr Y Zr Nb Mo Ru Rh Pd Ag Cd In Sn Sb "
          "Ba La Ce Pr Nd Sm Eu Gd Tb Dy Er Yb Hf Ta W Re Os Ir Pt Au Pb Bi").split()
NONMETALS = "B C N O F Si P S Se Te".split()
ELEMENTS = METALS + NONMETALS
EL = re.compile("(" + "|".join(sorted(ELEMENTS, key=len, reverse=True)) + r")(\d*\.?\d*)|(\()|(\))(\d*\.?\d*)")

# abbreviations that would otherwise be read as elements (N+F in "NF", B in "LDH (B12)" ...)
ABBREV = re.compile(r"MIL-\d+|ZIF-?\d*|AEMWE|CNFMPO|NASSM|SSM|DMOF|MOFDC|MOFs?|LDH|EHEA|HEAs?|HEO|HENPs?|HEMG|HEPs?|LSC|LMO|"
                    r"SSFS|NESSP|NESS|mKB\d+|NRs?\b|NSs\b|PNSs|HNCs|NPs?\b|NSG|NFs?\b|NWs?|NTs?|NCs?\b|SACs?|SAD|SAs?\b|ASs\b|PBA|NCNTs?|CNTs?|NCNFs?|CNFs?|CQD|GQDs|"
                    r"MXene|rGO|RGO|\bGO\b|EBP|OLC|\bKB\b|\bCFP\b|\bCC\b|\bCP\b|\bCF\b|\bGP\b|\bFTO\b|\bHBNs\b|\bANS\b|\bNS\b|PNC|\bNG\b")
SUPPORT = {"C", "G", "N-C", "NC", ""}


def _formula(text):
    """Element amounts in one formula fragment, handling (..)n groups."""
    stack = [{}]
    for m in EL.finditer(text):
        el, n, open_, close, mult = m.groups()
        if el:
            stack[-1][el] = stack[-1].get(el, 0) + float(n.strip(".") or 1)
        elif open_:
            stack.append({})
        elif close and len(stack) > 1:
            grp = stack.pop()
            for k, v in grp.items():
                stack[-1][k] = stack[-1].get(k, 0) + v * float(mult.strip(".") or 1)
    while len(stack) > 1:
        grp = stack.pop()
        for k, v in grp.items():
            stack[-1][k] = stack[-1].get(k, 0) + v
    return stack[0]


def _share(m):
    others = re.findall(r"[A-Z][a-z]?", m[3])
    each = (100 - int(m[2])) / len(others)
    return m[1] + m[2] + "".join(f"{e}{each:g}" for e in others)


def _parse(s):
    for word, symbol in (("phosphide", " P "), ("sulfide", " S "), ("selenide", " Se "), ("oxide", " O ")):
        s = s.replace(word, symbol)
    s = re.sub(r"\b[A-Za-z]*[a-z]{4,}[A-Za-z]*", " ", s)          # ordinary words: Nanoporous, Carbon ...
    s = ABBREV.sub(" ", s)
    s = re.sub(r"\b([A-Z][a-z]?)(\d{2})\(((?:[A-Z][a-z]?){2,})\)(?![\d.])", _share, s)
    total = {}
    for part in re.split(r"\|\||//|/|@|\bon\b", s):
        part = part.strip()
        if part in SUPPORT:
            continue
        if re.match(r"^\d+\.?\d*[A-Z]", part) and re.search(r"-\d+\.?\d*[A-Z]", part):   # 40Fe-60Mn
            part = "".join(b + a for a, b in re.findall(r"(\d+\.?\d*)([A-Z][a-z]?)", part))
        part = re.sub(r"-\d+\.?\d*[A-Za-z]{0,3}(?![a-z0-9])", " ", part)      # sample codes: -24h, -82
        for k, v in _formula(part).items():
            total[k] = total.get(k, 0) + v
    return total


def parse_composition(name):
    s = str(name)
    s = re.sub(r"\d+\.?\d*\s*(wt|at)?\s*%", " ", s)
    s = re.sub(r"\((HEA-|C-)[^()]*\)|\([^()]*-free\)|\(w/o[^()]*\)", " ", s)     # sample labels
    notes = r"\(([^()]*[\s,=][^()]*)\)"
    comp = _parse(re.sub(notes + r"|\((lit\.|precursor)\)", " ", s))
    if not set(comp) & set(METALS):                       # formula only given inside the brackets
        comp = _parse(" ".join(re.findall(notes, s))) or comp
    return comp


def _props(el):
    e = Element(el)
    g = e.group
    d = 0 if g < 3 or g > 12 else min(g - 2 if g < 11 else 10, 10)
    return dict(X=e.X, radius=float(e.atomic_radius or np.nan), Z=e.Z, group=g, row=e.row, d=d)


PROPS = {el: _props(el) for el in METALS}
NOBLE = {"Ru", "Rh", "Pd", "Ag", "Os", "Ir", "Pt", "Au"}
SYNTHESIS = dict(hydrothermal="hydrothermal|solvothermal", electrodeposition="electrodepos|electroplat",
                 thermal="anneal|calcin|pyroly|carboni", phosphidation="phosphi", sulfidation="sulfur|sulfid|sulphur",
                 nitridation="nitrid|ammonia", melting="melt|cast|sinter", vapour="sputter|cvd|vapor|vapour|laser deposition",
                 reduction="reduction|polyol", dealloying="dealloy|etch|anodiz", milling="ball mill|mechanical alloy",
                 rapid="joule|shock|laser|microwave|plasma|flame", solgel="sol-gel|sol gel", commercial="commercial")


def featurize(name, material_class, medium, conc, seawater, temperature, substrate, synthesis, loading):
    comp = parse_composition(name)
    metals = {k: v for k, v in comp.items() if k in METALS and v > 0}
    total = sum(metals.values())
    frac = {k: v / total for k, v in metals.items()} if total else {}
    f = {f"frac_{m}": frac.get(m, 0.0) for m in METALS}
    for x in NONMETALS:
        f[f"{x}_per_metal"] = min(comp.get(x, 0) / total, 10) if total else float(x in comp)
    f["n_metals"] = len(frac)
    f["mixing_entropy"] = -sum(v * np.log(v) for v in frac.values())
    f["noble_fraction"] = sum(v for k, v in frac.items() if k in NOBLE)
    for p in ("X", "radius", "Z", "group", "row", "d"):
        vals = np.array([PROPS[k][p] for k in frac])
        w = np.array(list(frac.values()))
        mean = float((w * vals).sum()) if len(w) else np.nan
        f[f"{p}_mean"] = mean
        f[f"{p}_std"] = float(np.sqrt((w * (vals - mean) ** 2).sum())) if len(w) else np.nan
    f["class"] = material_class
    f["medium"] = medium
    f["substrate"] = substrate
    f["conc_M"] = conc
    f["seawater"] = seawater
    f["temperature_C"] = temperature
    f["mass_loading"] = loading
    for k, rx in SYNTHESIS.items():
        f[f"syn_{k}"] = int(bool(re.search(rx, str(synthesis).lower())))
    return f
