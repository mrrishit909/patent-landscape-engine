"""The simulated technology field: electric-vehicle battery packs. A hidden ontology of 48 concepts in six areas, each with
three ways of saying it (often sharing no word with each other), ten assignees with their own focus, 4,000 patents from 2008
to 2025 in families, 600 papers, a citation network, and a planted white space: sodium-ion cells with thermal management,
busy in the papers since 2021 and nearly empty in the patents.

Everything a model sees is text. The concept behind each phrase is the hidden truth that judges retrieval: a document
"discloses" an element of an invention when it mentions that element's concept in any wording.
"""
import functools
import hashlib

import numpy as np

AREAS = {
    "cooling": [("cold plate", "coolant channel plate", "liquid heat-exchange panel"), ("immersion cooling", "dielectric fluid bath", "submerged cell cooling"),
                ("phase change material", "latent heat wax layer", "PCM thermal buffer"), ("heat pipe", "capillary wick conduit", "two-phase vapor chamber"),
                ("thermal interface pad", "gap filler compound", "conductive elastomer sheet"), ("refrigerant loop", "chiller circuit", "compressor-driven coolant cycle"),
                ("air cooling duct", "forced convection channel", "fan-driven airflow passage"), ("coolant flow controller", "variable pump valve", "flow modulating actuator")],
    "chemistry": [("silicon anode", "Si-dominant negative electrode", "silicon-carbon composite"), ("LFP cathode", "lithium iron phosphate electrode", "olivine phosphate positive"),
                  ("solid electrolyte", "ceramic ion conductor", "sulfide glass separator"), ("sodium-ion cell", "Na-ion battery cell", "sodium layered oxide chemistry"),
                  ("electrolyte additive", "film-forming additive", "SEI stabilizing agent"), ("nickel-rich cathode", "NMC811 electrode", "high-nickel layered oxide"),
                  ("lithium metal anode", "anode-free plating", "metallic lithium foil"), ("aqueous binder", "water-based binder", "carboxymethyl cellulose binder")],
    "bms": [("state of charge estimation", "SOC estimation", "remaining capacity calculation"), ("Kalman filter", "recursive state observer", "extended Kalman estimator"),
            ("cell balancing", "charge equalization circuit", "passive bleed resistor"), ("impedance spectroscopy", "AC impedance measurement", "EIS diagnostic"),
            ("state of health model", "capacity fade predictor", "degradation estimator"), ("wireless cell monitoring", "radio cell sensor", "cable-free voltage tap"),
            ("fast charging protocol", "high-rate charge profile", "multi-stage constant current charging"), ("insulation monitoring", "isolation resistance detector", "ground fault sensing")],
    "mechanical": [("cell-to-pack structure", "moduleless pack", "direct cell integration"), ("busbar", "current collector bar", "laminated conductor strip"),
                   ("crash structure", "impact absorbing frame", "deformation zone beam"), ("pack enclosure", "battery housing", "sealed tray"),
                   ("cylindrical cell", "4680 format can", "round jelly-roll"), ("pouch cell", "laminated film cell", "soft-case cell"),
                   ("compression pad", "swelling accommodation foam", "expansion absorber"), ("structural adhesive", "bonding resin", "epoxy joint")],
    "safety": [("thermal runaway detection", "off-gas sensing", "early venting alarm"), ("vent valve", "pressure relief port", "burst membrane"),
               ("fire suppression", "extinguishing agent release", "flame quenching system"), ("thermal barrier", "mica insulation sheet", "aerogel firewall"),
               ("propagation prevention", "cell-to-cell isolation", "runaway containment"), ("current interrupt device", "fusible link", "overcurrent breaker"),
               ("temperature sensor array", "distributed thermistor network", "fiber optic temperature sensing"), ("hydrogen sensor", "H2 gas detector", "hydrogen concentration monitor")],
    "manufacturing": [("laser welding", "beam welding", "photon joining"), ("electrode coating", "slurry casting", "wet film deposition"),
                      ("dry electrode process", "solvent-free electrode", "powder calendering"), ("formation cycling", "initial charge conditioning", "SEI formation step"),
                      ("calendering", "roll pressing", "electrode densification"), ("inline inspection", "optical defect detection", "machine vision inspection"),
                      ("electrode stacking", "Z-fold lamination", "sheet stacking"), ("electrolyte filling", "vacuum filling", "electrolyte injection")],
}
AREA_NAMES = list(AREAS)
CONCEPTS = [c for a in AREA_NAMES for c in AREAS[a]]            # concept id = index; forms[0] is the canonical wording
AREA_OF = [k for k, a in enumerate(AREA_NAMES) for _ in AREAS[a]]
N_CONCEPTS = len(CONCEPTS)
GAP = [CONCEPTS.index(c) for c in CONCEPTS if c[0] in ("sodium-ion cell",)] + [CONCEPTS.index(c) for c in CONCEPTS if c[0] in ("immersion cooling", "phase change material", "cold plate")]

ASSIGNEES = [("Voltaris Energy", {"chemistry": 3, "manufacturing": 2}), ("Kestrel Motors", {"mechanical": 3, "cooling": 2, "safety": 1}),
             ("Nordcell AB", {"manufacturing": 3, "chemistry": 2}), ("Hanjin Battery", {"chemistry": 2, "safety": 2, "manufacturing": 1}),
             ("Lumen Mobility", {"bms": 3, "cooling": 1}), ("Ferro Power Systems", {"safety": 3, "mechanical": 1}),
             ("Aurora Cells", {"chemistry": 3, "bms": 1}), ("Tidewater Automotive", {"cooling": 3, "mechanical": 2}),
             ("Granite Labs", {"bms": 2, "safety": 2}), ("Pinecrest University", {"chemistry": 2, "bms": 1, "cooling": 1})]
CPC = {"cooling": "H01M10/613", "chemistry": "H01M4/00", "bms": "H02J7/00", "mechanical": "H01M50/20", "safety": "H01M10/48", "manufacturing": "H01M4/04"}

RELATIONS = ["configured to regulate the temperature of the cells", "disposed between adjacent cells", "coupled to the controller", "arranged along the pack floor",
             "in thermal contact with the cell array", "operable during charging", "positioned beneath the module", "connected in series with the cells",
             "adapted to limit heat transfer", "integrated into the housing wall"]
FILLER = ["The arrangement reduces cost and assembly time.", "Embodiments may be used in passenger vehicles and buses.", "Other variations will be apparent to a skilled reader.",
          "The figures are schematic and not to scale.", "Test results show improved cycle life over a baseline pack.", "The controller may be implemented in firmware.",
          "Materials are selected for automotive temperature ranges.", "The design supports high-volume production."]


def h(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def a_(w):
    return ("an " if w[0].lower() in "aeiou" else "a ") + w


def say(r, c, canonical_p=0.45):
    forms = CONCEPTS[c]
    return forms[0] if r.random() < canonical_p else forms[1 + r.integers(2)]


def concept_set(r, focus, k):
    """k concepts biased to an assignee's areas, mostly from one or two areas (real claims cluster)."""
    w = np.array([1.0 + 3.0 * focus.get(AREA_NAMES[AREA_OF[c]], 0) for c in range(N_CONCEPTS)])
    main = r.choice(len(AREA_NAMES), p=np.array([1 + focus.get(a, 0) for a in AREA_NAMES]) / sum(1 + focus.get(a, 0) for a in AREA_NAMES))
    w = w * np.where(np.array(AREA_OF) == main, 4.0, 1.0)
    return [int(x) for x in r.choice(N_CONCEPTS, k, replace=False, p=w / w.sum())]


def claim_text(r, concepts, preamble="A battery system"):
    els = [f"{a_(say(r, c))} {RELATIONS[r.integers(len(RELATIONS))]}" for c in concepts[:-1]]
    return f"{preamble} comprising: " + "; ".join(els) + f"; wherein the system further comprises {a_(say(r, concepts[-1]))}."


def document(r, concepts, extra, title_prefix="Battery pack with"):
    """Claims carry the core concepts; the description mentions them again in other words, plus extra concepts."""
    title = f"{title_prefix} {say(r, concepts[0], 0.8)} and {say(r, concepts[1], 0.8)}"
    claims = [claim_text(r, concepts)]
    if len(concepts) > 3 and r.random() < 0.6:
        claims.append(f"The system of claim 1, wherein the {say(r, concepts[1])} includes {a_(say(r, extra[0] if extra else concepts[2]))}.")
    sents = []
    for c in concepts + extra:
        for _ in range(1 + r.integers(2)):
            sents.append(f"In one embodiment {a_(say(r, c))} is provided {RELATIONS[r.integers(len(RELATIONS))]}.")
    sents += list(r.choice(FILLER, 2, replace=False))
    r.shuffle(sents)
    return title, claims, " ".join(sents)


@functools.lru_cache(maxsize=4)
def corpus(seed=13, n_patents=4000, n_papers=600):
    r = np.random.default_rng(seed)
    docs = []
    years = np.arange(2008, 2026)
    yw = np.linspace(1, 3, len(years))
    for i in range(n_patents):
        a = int(r.choice(len(ASSIGNEES), p=np.array([3, 3, 2, 2, 2, 2, 1.5, 2, 1.5, 1]) / 20))
        focus = ASSIGNEES[a][1]
        k = int(r.integers(3, 6))
        cs = concept_set(r, focus, k)
        if any(c == GAP[0] for c in cs) and any(c in GAP[1:] for c in cs) and r.random() < 0.85:     # the white space stays nearly empty
            cs = [c for c in cs if c != GAP[0]] + [int(r.choice([c for c in range(N_CONCEPTS) if AREA_OF[c] == 1 and c != GAP[0]]))]
        extra = [int(x) for x in r.choice([c for c in range(N_CONCEPTS) if c not in cs], int(r.integers(0, 3)), replace=False)]
        year = int(r.choice(years, p=yw / yw.sum()))
        title, claims, desc = document(r, cs, extra)
        docs.append({"kind": "patent", "number": f"US{10_400_000 + i * 37 + int(r.integers(30))}", "assignee": a, "year": year, "concepts": cs, "extra": extra,
                     "title": title, "claims": claims, "description": desc, "cpc": sorted({CPC[AREA_NAMES[AREA_OF[c]]] for c in cs})})
    # families: about a fifth are continuations that reuse a parent's concepts with one swapped
    for i in range(n_patents):
        if r.random() < 0.2:
            p = int(r.integers(n_patents))
            if p != i and docs[p]["year"] <= docs[i]["year"]:
                docs[i]["family_of"] = p
    for i in range(n_papers):
        gap_paper = r.random() < 0.18 and i % 1 == 0
        year = int(r.integers(2021, 2026)) if gap_paper else int(r.choice(years, p=yw / yw.sum()))
        cs = ([GAP[0]] + [int(x) for x in r.choice(GAP[1:], 2, replace=False)] + concept_set(r, {}, 1)) if gap_paper else concept_set(r, {}, int(r.integers(3, 5)))
        cs = list(dict.fromkeys(cs))
        title, _, desc = document(r, cs, [], title_prefix="A study of")
        docs.append({"kind": "paper", "number": f"NPL-{2000 + i}", "assignee": None, "year": year, "concepts": cs, "extra": [], "title": title, "claims": [], "description": desc,
                     "cpc": sorted({CPC[AREA_NAMES[AREA_OF[c]]] for c in cs}), "gap": gap_paper})
    # citations: later patents cite earlier documents sharing concepts, own assignee more often, popular ones more often
    disclosed = [set(d["concepts"]) | set(d["extra"]) for d in docs]
    order = sorted(range(len(docs)), key=lambda j: docs[j]["year"])
    indeg = np.ones(len(docs))
    cites = []
    for i in range(n_patents):
        d = docs[i]
        earlier = np.array([j for j in order if docs[j]["year"] < d["year"]])
        if not len(earlier):
            continue
        overlap = np.array([len(disclosed[i] & disclosed[j]) for j in earlier], dtype=float)
        same = np.array([docs[j]["assignee"] == d["assignee"] for j in earlier], dtype=float)
        w = (overlap ** 2 + 0.05) * (1 + 2 * same) * np.sqrt(indeg[earlier])
        n = min(len(earlier), int(r.integers(2, 9)))
        for j in r.choice(earlier, n, replace=False, p=w / w.sum()):
            cites.append((i, int(j)))
            indeg[j] += 1
    return {"docs": docs, "citations": cites, "disclosed": disclosed}


def inventions(seed, n, corpus_docs, start=0, canonical_p=0.3):
    """Benchmark inventions: an existing patent's concepts with one or two swapped, written in other words and another
    template. -> list of {id, title, claim, concepts}."""
    r = np.random.default_rng(seed + 7)
    rw = np.random.default_rng(seed + 11)              # wording has its own stream, so canonical and paraphrased runs share the concepts
    pats = [d for d in corpus_docs if d["kind"] == "patent"]
    out = []
    for q in range(start, start + n):
        base = pats[int(r.integers(len(pats)))]["concepts"]
        cs = list(base)
        for _ in range(int(r.integers(1, 3))):
            cs[int(r.integers(len(cs)))] = int(r.choice([c for c in range(N_CONCEPTS) if c not in cs]))
        cs = list(dict.fromkeys(cs))
        if len(cs) < 3:
            cs.append(int(r.choice([c for c in range(N_CONCEPTS) if c not in cs])))
        w = [say(rw, c, canonical_p) for c in cs]
        els = [f"{a_(w[i])} that {['works with', 'is mounted to', 'is controlled by', 'cooperates with'][rw.integers(4)]} the pack" for i, c in enumerate(cs[:-1])]
        claim = "An energy storage apparatus comprising: " + "; ".join(els) + f"; and {a_(w[-1])}."
        out.append({"id": f"INV-{q:04d}", "title": f"Proposed pack using {w[0]}", "claim": claim, "concepts": cs})
    return out


def demo_invention(seed=13):
    """The demo's proposed invention: sodium-ion cells cooled by immersion with off-gas sensing and a vent, in the white space."""
    r = np.random.default_rng(seed + 99)
    names = ["sodium-ion cell", "immersion cooling", "thermal runaway detection", "vent valve"]
    cs = [next(i for i, c in enumerate(CONCEPTS) if c[0] == n) for n in names]
    claim = ("An energy storage apparatus comprising: a plurality of Na-ion battery cells arranged in a tray; a dielectric fluid bath in which the cells are "
             "submerged; an early venting alarm that monitors the gas above the fluid; and a burst membrane in the lid of the tray.")
    return {"id": "INV-DEMO", "title": "Submerged sodium-ion pack with off-gas venting", "claim": claim, "concepts": cs}


def truth_gain(disclosed, concepts):
    """Graded relevance of a document to an invention: the share of its elements disclosed, squared (all four = 1, three = 0.56)."""
    return (len(disclosed & set(concepts)) / len(concepts)) ** 2
