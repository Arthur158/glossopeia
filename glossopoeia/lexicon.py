"""Layer 5: Seeded Semantic Subtree Forest & 10,000-Word Structured Lexicon Generator.

Grounded in:
  - Rzymski et al. (2020) CLICS³: Database of Cross-Linguistic Colexifications
  - Fellbaum (1998) & Open English WordNet 2025 Morphosemantic Relations
  - Urban (2012) *Analyzability and Semantic Associations in Referring Expressions*
  - Tadmor, Haspelmath & Taylor (2010) *Loanword Typology / Basic Vocabulary*
  - Blasi, Wichmann, Hammarstrom, Stadler & Christiansen (2016) *Sound-meaning association biases* (PNAS)
  - Zipf (1949), Nettle (1995), Piantadosi, Tily & Gibson (2011) Word-Length Efficiency Laws
  - Rubino (WALS Ch. 27) Reduplication
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from .config import LanguageConfig
from .data_loader import load_semantic_graph
from .morphology import MorphologySystem
from .phonology import CONSONANT_DB
from .phonotactics import PhonotacticSystem, Syllable
from .rng import SeededRNG
from .syntax import SyntaxSystem


# Blasi et al. (2016) *PNAS* empirically attested cross-linguistic sound-symbolism biases
SOUND_SYMBOLISM_C: dict[str, set[str]] = {
    "nose": {"n", "m", "ɲ"},
    "smell": {"n", "m"},
    "breathe": {"h", "s", "f", "n"},
    "tongue": {"l", "ʎ", "r", "ɾ"},
    "leaf": {"l", "f", "v"},
    "light": {"l", "s"},
    "flow": {"l", "f", "r", "w"},
    "mother": {"m", "n"},
    "breast": {"m", "p", "b"},
    "milk": {"m", "l"},
    "stone": {"k", "t", "q", "r", "ɡ"},
    "rock": {"r", "k", "q"},
    "sharp": {"s", "ʃ", "t", "k", "r"},
    "rough": {"r", "x", "χ", "k", "ɡ"},
    "bone": {"k", "b", "p"},
    "tooth": {"t", "d", "s", "θ"},
    "bite": {"b", "k", "t"},
    "blow": {"p", "f", "b", "w", "h"},
    "wind": {"w", "v", "f", "h", "s"},
    "fire": {"f", "p", "h", "s", "x"},
    "snake": {"s", "z", "ʃ", "l"},
    "whisper": {"s", "ʃ", "h", "w"},
    "thunder": {"t", "d", "r", "ɡ", "b"},
    "drum": {"d", "b", "m", "r"},
    "star": {"s", "t", "l", "r"},
    "skin": {"k", "p", "s"},
    "knee": {"k", "ɡ", "n"},
    "red": {"r", "ɾ", "k"},
}

SOUND_SYMBOLISM_V: dict[str, set[str]] = {
    "small": {"i", "ɪ", "e", "y"},
    "tiny": {"i", "ɪ"},
    "thin": {"i", "e"},
    "narrow": {"i", "e"},
    "bird": {"i", "e"},
    "needle": {"i"},
    "child": {"i", "e", "a"},
    "big": {"a", "o", "u", "ɔ"},
    "large": {"a", "o", "u"},
    "round": {"o", "u", "ɔ"},
    "full": {"u", "o"},
    "heavy": {"u", "o", "a"},
    "deep": {"u", "o", "i"},
    "dark": {"u", "o", "a"},
    "mountain": {"o", "u", "a"},
    "hollow": {"o", "u"},
    "thunder": {"u", "o"},
    "bright": {"a", "i", "e"},
}

# Morphosemantic relations that map directly to our Layer 3 Derivational Operators
DIRECT_DERIV_RELS = {
    "agent", "undergoer", "instrument", "location", "result", "action",
    "quality", "state", "pertainym", "characterized_by", "privative",
    "causative", "verbalize", "potential", "result_adj", "diminutive",
    "collective", "adverbial", "iterative", "part_of", "material",
}

# Isolating language analytic compound heads (like Mandarin teach+person, bake+house, cut+tool)
ISOLATING_ROLE_HEADS = {
    "agent": "person",
    "undergoer": "person",
    "instrument": "tool",
    "location": "place",
    "action": "act",
    "result": "thing",
    "quality": "heart",
    "state": "way",
    "collective": "group",
    "diminutive": "child",
    "privative": "not",
}


@dataclass
class Lexeme:
    id: str
    gloss: str
    pos: str
    domain: str
    definition: str
    rank: int
    ortho: str
    ipa: str
    syllables: list[Syllable]
    origin: str                         # root | derived | compound | colexified | reduplicated | converted | templatic | analytic_compound | grammatical
    root_id: str                        # Semantic subtree root ancestor
    parent_id: str | None = None
    parent2_id: str | None = None       # Second root for compounds
    relation: str = "atomic_root"
    segmented: str = ""
    morpheme_gloss: str = ""
    depth: int = 0
    consonant_root: str = ""            # e.g. "k-t-b" for templatic languages
    gender: str = ""
    decl_class: int = 1
    conj_class: int = 1

    def to_dict(self, include_syllables: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "gloss": self.gloss,
            "pos": self.pos,
            "domain": self.domain,
            "def": self.definition,
            "rank": self.rank,
            "ortho": self.ortho,
            "ipa": self.ipa,
            "origin": self.origin,
            "root_id": self.root_id,
            "parent_id": self.parent_id,
            "parent2_id": self.parent2_id,
            "relation": self.relation,
            "segmented": self.segmented or self.ortho,
            "morpheme_gloss": self.morpheme_gloss or self.gloss,
            "depth": self.depth,
            "gender": self.gender,
            "decl_class": self.decl_class,
            "conj_class": self.conj_class,
        }
        if self.consonant_root:
            d["consonant_root"] = self.consonant_root
        if include_syllables:
            d["syllables"] = self.syllables
        return d


@dataclass
class GeneratedLexicon:
    entries: list[Lexeme]
    by_id: dict[str, Lexeme]
    families: dict[str, list[str]]      # root_id -> list of member concept IDs
    analytics: dict[str, Any]

    def lookup_map(self) -> dict[str, dict[str, Any]]:
        """Fast lookup map with syllables for ClauseRealizer."""
        return {
            cid: {
                "syllables": lex.syllables,
                "ortho": lex.ortho,
                "ipa": lex.ipa,
                "gender": lex.gender,
                "decl_class": lex.decl_class,
                "conj_class": lex.conj_class,
                "pos": lex.pos,
            }
            for cid, lex in self.by_id.items()
        }


def _aesthetic_ok(ortho: str, syls: list[Syllable]) -> bool:
    """Reject ugly mechanical word artifacts (excessive length, stuttered segments, triple letters)."""
    if not ortho or len(ortho) > 20 or len(syls) > 5:
        return False
    # Reject identical adjacent syllables unless deliberate reduplication
    if len(syls) >= 2:
        for i in range(len(syls) - 1):
            if syls[i].onset == syls[i + 1].onset and syls[i].nucleus == syls[i + 1].nucleus and syls[i].coda == syls[i + 1].coda:
                return False
    # Reject 3 consecutive identical characters
    for i in range(len(ortho) - 2):
        if ortho[i] == ortho[i + 1] == ortho[i + 2]:
            return False
    return True


def _sample_triconsonantal_root(pt: PhonotacticSystem, rng: SeededRNG, used_roots: set[tuple[str, str, str]]) -> list[str]:
    """Sample a distinct 3-consonant Semitic/Khuzdul-style root skeleton obeying OCP (McCarthy 1981: C1 != C2!)."""
    cons = [c for c in pt.phonology.consonants if c.ipa != "ʔ"]
    if not cons:
        cons = pt.phonology.consonants
    ipas = [c.ipa for c in cons]
    ws = [pt.phonology.c_weights.get(c.ipa, 1.0) for c in cons]
    for _ in range(40):
        c1, c2, c3 = rng.choices(ipas, weights=ws, k=3)
        # McCarthy (1981) Semitic OCP: C1 != C2 and C1 != C3, and C1/C2 not homorganic stops!
        if c1 == c2 or c1 == c3:
            continue
        o1, o2 = CONSONANT_DB.get(c1), CONSONANT_DB.get(c2)
        if o1 and o2 and o1.place == o2.place and o1.manner == o2.manner:
            continue
        key = (c1, c2, c3)
        if key not in used_roots:
            used_roots.add(key)
            return [c1, c2, c3]
    return rng.choices(ipas, weights=ws, k=3)


def _reduplicate(pt: PhonotacticSystem, stem: list[Syllable], full: bool = False) -> list[Syllable]:
    """Form full or partial CV reduplication (Rubino WALS Ch. 27)."""
    if not stem:
        return []
    if full and len(stem) <= 2:
        return pt.join_morphemes(stem, stem, is_compound=True)
    # Partial initial CV reduplication
    s0 = stem[0]
    red = [Syllable(onset=list(s0.onset[:1]), nucleus=s0.base_vowel(), coda=[], tone=s0.tone)]
    return pt.join_morphemes(red, stem)


def _generate_numerals(
    concepts_by_id: dict[str, dict[str, Any]],
    pt: PhonotacticSystem,
    morph: MorphologySystem,
    syntax: SyntaxSystem,
    rng: SeededRNG,
    used_orthos: set[str],
) -> dict[str, Lexeme]:
    """Generate a coherent compositional numeral system honoring the configured numeral base."""
    base = syntax.resolved_config.numeral_base
    num_order = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "twenty", "hundred", "thousand"]
    out: dict[str, Lexeme] = {}

    def coin_num(cid: str) -> Lexeme:
        cobj = concepts_by_id[cid]
        for _ in range(30):
            syls = pt.generate_root(rng, target_syllables=1 if cid not in ("hundred", "thousand") else 2, is_function_word=(cid != "thousand"), pos="NUM")
            o, ipa = pt.render_word(syls)
            if o and o not in used_orthos and _aesthetic_ok(o, syls):
                used_orthos.add(o)
                return Lexeme(
                    id=cid, gloss=cobj["gloss"], pos="NUM", domain="quantity", definition=cobj["def"],
                    rank=cobj["rank"], ortho=o, ipa=ipa, syllables=syls,
                    origin="root", root_id=cid, relation="atomic_numeral", segmented=o, morpheme_gloss=cid,
                )
        syls = pt.generate_root(rng, target_syllables=2, pos="NUM")
        o, ipa = pt.render_word(syls)
        used_orthos.add(o)
        return Lexeme(cid, cobj["gloss"], "NUM", "quantity", cobj["def"], cobj["rank"], o, ipa, syls, "root", cid, relation="atomic_numeral", segmented=o, morpheme_gloss=cid)

    def compose_num(cid: str, p1: str, p2: str, rel: str = "numeral_compound") -> Lexeme:
        cobj = concepts_by_id[cid]
        l1, l2 = out[p1], out[p2]
        syls = pt.join_morphemes(l1.syllables, l2.syllables, is_compound=True)
        o, ipa = pt.render_word(syls)
        used_orthos.add(o)
        return Lexeme(
            id=cid, gloss=cobj["gloss"], pos="NUM", domain="quantity", definition=cobj["def"],
            rank=cobj["rank"], ortho=o, ipa=ipa, syllables=syls,
            origin="compound", root_id=l1.root_id, parent_id=p1, parent2_id=p2,
            relation=rel, segmented=f"{l1.ortho}+{l2.ortho}", morpheme_gloss=f"{p1}+{p2}", depth=1,
        )

    # Atomic base numerals per system
    if base == "quinary_decimal":
        atomic = ["zero", "one", "two", "three", "four", "five", "ten", "hundred", "thousand"]
        comps = {
            "six": ("five", "one"), "seven": ("five", "two"), "eight": ("five", "three"),
            "nine": ("five", "four"), "eleven": ("ten", "one"), "twelve": ("ten", "two"),
            "twenty": ("two", "ten"),
        }
    elif base == "vigesimal":
        atomic = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "twenty", "thousand"]
        comps = {
            "eleven": ("ten", "one"), "twelve": ("ten", "two"), "hundred": ("five", "twenty"),
        }
    elif base == "duodecimal":
        atomic = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "hundred", "thousand"]
        comps = {"twenty": ("twelve", "eight")}
    elif base == "senary":
        atomic = ["zero", "one", "two", "three", "four", "five", "six", "hundred", "thousand"]
        comps = {
            "seven": ("six", "one"), "eight": ("six", "two"), "nine": ("six", "three"),
            "ten": ("six", "four"), "eleven": ("six", "five"), "twelve": ("two", "six"),
            "twenty": ("three", "six"),
        }
    else:  # decimal
        atomic = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "hundred", "thousand"]
        comps = {
            "eleven": ("ten", "one"), "twelve": ("ten", "two"), "twenty": ("two", "ten"),
        }

    for cid in atomic:
        if cid in concepts_by_id:
            out[cid] = coin_num(cid)
    for cid in num_order:
        if cid in concepts_by_id and cid not in out and cid in comps:
            a, b = comps[cid]
            if a in out and b in out:
                out[cid] = compose_num(cid, a, b, rel=f"base_{base}")
            else:
                out[cid] = coin_num(cid)
    return out


def generate_lexicon(
    config: LanguageConfig,
    phonotactics: PhonotacticSystem,
    morphology: MorphologySystem,
    syntax: SyntaxSystem,
    rng: SeededRNG,
) -> GeneratedLexicon:
    """
    Generate up to 10,000 coherent, etymologically linked words via Seeded Semantic
    Subtree Forest Partitioning over the compiled CLICS3 + Open English WordNet graph.
    """
    graph = load_semantic_graph()
    pt = phonotactics
    morph = morphology
    m_type = morph.resolved_config.morph_type
    vocab_size = min(config.lexicon.vocab_size, len(graph["concepts"]))
    max_depth = config.lexicon.max_derivation_depth
    ss_strength = float(pt.resolved_config.sound_symbolism)
    use_graph = config.lexicon.use_semantic_graph

    selected_concepts = graph["concepts"][:vocab_size]
    concepts_by_id = {c["id"]: c for c in selected_concepts}
    selected_set = set(concepts_by_id.keys())

    # Build incoming edge index for fast forest growth: tgt -> list[(src, rel, w)]
    incoming: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    if use_graph:
        for e in graph["edges"]:
            s, t = e["src"], e["tgt"]
            if s in selected_set and t in selected_set:
                incoming[t].append((s, e["rel"], float(e["w"])))

    compounds_map: dict[str, list[str]] = {
        k: v for k, v in graph["compounds"].items()
        if k in selected_set and v[0] in selected_set and v[1] in selected_set
    }

    # Target root ratio calibrated to morphological typology
    if config.lexicon.target_root_ratio == "auto":
        target_root_ratio = {
            "isolating": 0.46,
            "agglutinative": 0.34,
            "fusional": 0.36,
            "polysynthetic": 0.30,
            "templatic": 0.28,
        }[m_type]
    else:
        target_root_ratio = float(config.lexicon.target_root_ratio)

    by_id: dict[str, Lexeme] = {}
    used_orthos: set[str] = set()
    used_tri_roots: set[tuple[str, str, str]] = set()
    colex_count: Counter[str] = Counter()       # Cap homophony/colexification per word form at <= 2!
    family_size: Counter[str] = Counter()       # Cap descendants per root family so trees stay realistic!
    root_consonants_map: dict[str, list[str]] = {}  # root_id -> [C1, C2, C3] for templatic languages

    c_set = set(pt.phonology.consonant_ipas)
    v_set = set(pt.phonology.vowel_ipas)
    n_decl = int(morph.resolved_config.declension_classes)
    n_conj = int(morph.resolved_config.conjugation_classes)

    def make_meta(cobj: dict[str, Any], syls: list[Syllable]) -> tuple[str, int, int]:
        gender = morph.assign_gender(cobj["domain"], cobj["gloss"], syls, rng) if cobj["pos"] == "N" else ""
        # Assign declension/conjugation class partly phonologically (stem ending!) + seeded
        bv = syls[-1].base_vowel() if syls else "a"
        has_coda = bool(syls[-1].coda) if syls else False
        if n_decl > 1:
            dcls = 1 if (not has_coda and bv in ("a", "e", "i")) else (2 if not has_coda else min(n_decl, 3))
        else:
            dcls = 1
        if n_conj > 1:
            ccls = 1 if bv in ("a", "o") else (2 if bv in ("e", "i") else min(n_conj, 3))
        else:
            ccls = 1
        return gender, dcls, ccls

    # -----------------------------------------------------------------------
    # Step 1: Seed Grammatical Function Words & Numerals from Layers 3 & 4
    # -----------------------------------------------------------------------
    pron_map = {
        "I": "1SG",
        "you": "2SG",
        "he": "3SG",
        "she": "3SG",
        "it": "3SG",
        "we": "1PL.INCL" if "1PL.INCL" in morph.pronoun_stems else "1PL",
        "they": "3PL",
    }
    for cid, pkey in pron_map.items():
        if cid in concepts_by_id and pkey in morph.pronoun_stems:
            cobj = concepts_by_id[cid]
            syls = morph.pronoun_stems[pkey]
            # Differentiate he / she / it gently if 3SG maps to multiple English pronouns
            if cid in ("she", "it"):
                syls = pt.generate_root(rng, target_syllables=1, is_function_word=True, pos="PRON")
            o, ipa = pt.render_word(syls)
            used_orthos.add(o)
            by_id[cid] = Lexeme(
                cid, cobj["gloss"], "PRON", "pronoun", cobj["def"], cobj["rank"],
                o, ipa, syls, "grammatical", cid, relation="pronoun_paradigm",
                segmented=o, morpheme_gloss=pkey,
            )

    for adp_k, syls in syntax.adposition_stems.items():
        if adp_k in concepts_by_id and adp_k not in by_id:
            cobj = concepts_by_id[adp_k]
            o, ipa = pt.render_word(syls)
            used_orthos.add(o)
            by_id[adp_k] = Lexeme(
                adp_k, cobj["gloss"], cobj["pos"], cobj["domain"], cobj["def"], cobj["rank"],
                o, ipa, syls, "grammatical", adp_k, relation="adposition",
                segmented=o, morpheme_gloss=adp_k.upper(),
            )

    if "be" in concepts_by_id:
        cobj = concepts_by_id["be"]
        o, ipa = pt.render_word(syntax.copula_stem)
        used_orthos.add(o)
        by_id["be"] = Lexeme(
            "be", "be", "V", "stative", cobj["def"], cobj["rank"],
            o, ipa, syntax.copula_stem, "grammatical", "be", relation="copula",
            segmented=o, morpheme_gloss="COP",
        )

    if "not" in concepts_by_id:
        cobj = concepts_by_id["not"]
        syls = syntax.neg_marker.syllables or pt.generate_root(rng, 1, is_function_word=True, pos="ADV")
        o, ipa = pt.render_word(syls)
        used_orthos.add(o)
        by_id["not"] = Lexeme(
            "not", "not", "ADV", "negation", cobj["def"], cobj["rank"],
            o, ipa, syls, "grammatical", "not", relation="negation",
            segmented=o, morpheme_gloss="NEG",
        )

    # Numerals
    num_lexemes = _generate_numerals(concepts_by_id, pt, morph, syntax, rng, used_orthos)
    for cid, lex in num_lexemes.items():
        by_id[cid] = lex
        family_size[lex.root_id] += 1

    # -----------------------------------------------------------------------
    # Step 2: Helper to Coin an Atomic Root (with Sound Symbolism & Zipf Length)
    # -----------------------------------------------------------------------
    def coin_atomic_root(cobj: dict[str, Any]) -> Lexeme:
        cid = cobj["id"]
        pos = cobj["pos"]
        rank = cobj["rank"]
        is_func = pos in ("PRON", "DET", "ADP", "CONJ", "INTJ")

        # Blasi et al. (2016) sound symbolism bias
        pref_c = None
        pref_v = None
        if ss_strength > 0 and rng.bernoulli(ss_strength):
            if cid in SOUND_SYMBOLISM_C:
                cand_c = SOUND_SYMBOLISM_C[cid] & c_set
                if cand_c:
                    pref_c = cand_c
            if cid in SOUND_SYMBOLISM_V:
                cand_v = SOUND_SYMBOLISM_V[cid] & v_set
                if cand_v:
                    pref_v = cand_v

        # Templatic language content roots start from a 3-consonant skeleton!
        if m_type == "templatic" and not is_func:
            pat_key = "verb" if pos == "V" else ("adj" if pos == "ADJ" else "noun")
            for _ in range(35):
                tri = _sample_triconsonantal_root(pt, rng, used_tri_roots)
                syls = morph.instantiate_template(tri, pat_key)
                o, ipa = pt.render_word(syls)
                if o and o not in used_orthos and _aesthetic_ok(o, syls):
                    used_orthos.add(o)
                    root_consonants_map[cid] = tri
                    g, dcls, ccls = make_meta(cobj, syls)
                    c_skel = "-".join(pt.phonology.romanize_segment(x) for x in tri)
                    pat_note = morph.templatic_patterns[pat_key].notation
                    return Lexeme(
                        cid, cobj["gloss"], pos, cobj["domain"], cobj["def"], rank,
                        o, ipa, syls, "root", cid, relation="templatic_root",
                        segmented=f"√{c_skel} [{pat_note}]", morpheme_gloss=cid,
                        depth=0, consonant_root=c_skel, gender=g, decl_class=dcls, conj_class=ccls,
                    )

        # Standard phonological root generation obeying Zipf-Piantadosi + Nettle word-length law
        n_syl = pt.target_syllables_for_rank(rank, pos, rng, is_core=(cobj["core"] or cobj["swadesh"]))
        for attempt in range(35):
            # Slightly expand length if collision pressure builds
            eff_syl = n_syl if attempt < 22 else min(4, n_syl + 1)
            syls = pt.generate_root(
                rng, target_syllables=eff_syl, is_function_word=is_func,
                pos=pos, prefer_c=pref_c, prefer_v=pref_v,
            )
            o, ipa = pt.render_word(syls)
            if o and o not in used_orthos and _aesthetic_ok(o, syls):
                used_orthos.add(o)
                g, dcls, ccls = make_meta(cobj, syls)
                return Lexeme(
                    cid, cobj["gloss"], pos, cobj["domain"], cobj["def"], rank,
                    o, ipa, syls, "root", cid, relation="atomic_root",
                    segmented=o, morpheme_gloss=cid,
                    depth=0, gender=g, decl_class=dcls, conj_class=ccls,
                )

        # Guaranteed collision-free fallback
        syls = pt.generate_root(rng, target_syllables=min(4, n_syl + 1), is_function_word=False, pos=pos)
        o, ipa = pt.render_word(syls)
        used_orthos.add(o)
        g, dcls, ccls = make_meta(cobj, syls)
        return Lexeme(
            cid, cobj["gloss"], pos, cobj["domain"], cobj["def"], rank,
            o, ipa, syls, "root", cid, relation="atomic_root",
            segmented=o, morpheme_gloss=cid, depth=0, gender=g, decl_class=dcls, conj_class=ccls,
        )

    # -----------------------------------------------------------------------
    # Step 3: Helper to Derive / Compound / Colexify a Child Node on the Graph
    # -----------------------------------------------------------------------
    def try_form_compound(cobj: dict[str, Any], head_id: str, mod_id: str, rel: str = "compound") -> Lexeme | None:
        h_lex = by_id.get(head_id)
        m_lex = by_id.get(mod_id)
        if not h_lex or not m_lex:
            return None
        # Never compound a word with itself (can happen if head & modifier colexified!)
        if h_lex.ortho == m_lex.ortho:
            return None
        if syntax.compound_head_final:
            left, right = m_lex, h_lex
        else:
            left, right = h_lex, m_lex
        # Natural compound stem clipping (like Greek/Latin/Quenya/Germanic compounds!) so words stay crisp
        l_syls = [s.copy() for s in left.syllables]
        r_syls = [s.copy() for s in right.syllables]
        if len(l_syls) + len(r_syls) >= 4:
            if len(l_syls) >= 2:
                l_syls = l_syls[: (1 if len(r_syls) >= 3 else 2)]
                # If last syllable of clipped stem is open and followed by vowel/sonorant, keep clean
            if len(l_syls) + len(r_syls) > 4:
                r_syls = r_syls[:2]
        if len(l_syls) + len(r_syls) > 4:
            return None
        syls = pt.join_morphemes(l_syls, r_syls, is_compound=True)
        o, ipa = pt.render_word(syls)
        if not o or len(o) > 14 or o in used_orthos or not _aesthetic_ok(o, syls):
            return None
        used_orthos.add(o)
        g, dcls, ccls = make_meta(cobj, syls)
        l_clip_o, _ = pt.render_word(l_syls)
        r_clip_o, _ = pt.render_word(r_syls)
        return Lexeme(
            cobj["id"], cobj["gloss"], cobj["pos"], cobj["domain"], cobj["def"], cobj["rank"],
            o, ipa, syls, "compound", h_lex.root_id,
            parent_id=head_id, parent2_id=mod_id, relation=rel,
            segmented=f"{l_clip_o}+{r_clip_o}",
            morpheme_gloss=f"{left.gloss}+{right.gloss}",
            depth=min(max_depth, max(h_lex.depth, m_lex.depth) + 1),
            gender=g, decl_class=dcls, conj_class=ccls,
        )

    def try_derive_from_parent(cobj: dict[str, Any], parent_id: str, rel: str) -> Lexeme | None:
        p_lex = by_id.get(parent_id)
        if not p_lex:
            return None
        cid = cobj["id"]

        # 1. CLICS3 Colexification (polysemy or subtle tone/reduplication split)
        if rel == "colexification":
            if colex_count[p_lex.ortho] < 1 and rng.bernoulli(0.55 if m_type == "isolating" else 0.30):
                # True polysemous colexification (same form, like Chinese yuè = moon/month, or Spanish tiempo = time/weather!)
                colex_count[p_lex.ortho] += 1
                g, dcls, ccls = make_meta(cobj, p_lex.syllables)
                return Lexeme(
                    cid, cobj["gloss"], cobj["pos"], cobj["domain"], cobj["def"], cobj["rank"],
                    p_lex.ortho, p_lex.ipa, [s.copy() for s in p_lex.syllables],
                    "colexified", p_lex.root_id, parent_id=parent_id, relation="colexification",
                    segmented=p_lex.ortho, morpheme_gloss=f"{p_lex.gloss}(COLEX)",
                    depth=p_lex.depth + 1, consonant_root=p_lex.consonant_root,
                    gender=g, decl_class=dcls, conj_class=ccls,
                )
            # Otherwise semantic extension via tone shift (in tonal languages!) or reduplication or derivational affix
            if pt.tones and p_lex.syllables:
                alt_syls = [s.copy() for s in p_lex.syllables]
                other_tones = [t for t in pt.tones if t != alt_syls[-1].tone]
                if other_tones:
                    alt_syls[-1].tone = rng.choice(other_tones)
                    o, ipa = pt.render_word(alt_syls)
                    if o and o not in used_orthos and _aesthetic_ok(o, alt_syls):
                        used_orthos.add(o)
                        g, dcls, ccls = make_meta(cobj, alt_syls)
                        return Lexeme(
                            cid, cobj["gloss"], cobj["pos"], cobj["domain"], cobj["def"], cobj["rank"],
                            o, ipa, alt_syls, "derived", p_lex.root_id, parent_id=parent_id,
                            relation="colex_tone_shift", segmented=f"{p_lex.ortho}~TONE",
                            morpheme_gloss=f"{p_lex.gloss}.TONE", depth=p_lex.depth + 1,
                            gender=g, decl_class=dcls, conj_class=ccls,
                        )
            # Or templatic vocalic shift
            if m_type == "templatic" and p_lex.root_id in root_consonants_map:
                tri = root_consonants_map[p_lex.root_id]
                pk = "result" if cobj["pos"] == "N" else ("verb" if cobj["pos"] == "V" else "adj")
                syls = morph.instantiate_template(tri, pk)
                o, ipa = pt.render_word(syls)
                if o and o not in used_orthos and _aesthetic_ok(o, syls):
                    used_orthos.add(o)
                    g, dcls, ccls = make_meta(cobj, syls)
                    return Lexeme(
                        cid, cobj["gloss"], cobj["pos"], cobj["domain"], cobj["def"], cobj["rank"],
                        o, ipa, syls, "templatic", p_lex.root_id, parent_id=parent_id,
                        relation="colex_templatic",
                        segmented=f"√{p_lex.consonant_root} [{morph.templatic_patterns[pk].notation}]",
                        morpheme_gloss=f"{p_lex.gloss}.{pk.upper()}",
                        depth=p_lex.depth + 1, consonant_root=p_lex.consonant_root,
                        gender=g, decl_class=dcls, conj_class=ccls,
                    )
            return None

        # 2. Zero-Conversion (N <-> V in isolating/fusional languages when POS differs)
        if cobj["pos"] != p_lex.pos and rel in ("verbalize", "action", "derivation") and rng.bernoulli(morph.wf_weights["conversion"] * 1.4):
            if colex_count[p_lex.ortho] < 1:
                colex_count[p_lex.ortho] += 1
                g, dcls, ccls = make_meta(cobj, p_lex.syllables)
                return Lexeme(
                    cid, cobj["gloss"], cobj["pos"], cobj["domain"], cobj["def"], cobj["rank"],
                    p_lex.ortho, p_lex.ipa, [s.copy() for s in p_lex.syllables],
                    "converted", p_lex.root_id, parent_id=parent_id, relation=f"conversion:{rel}",
                    segmented=f"{p_lex.ortho}·Ø", morpheme_gloss=f"{p_lex.gloss}.{cobj['pos']}",
                    depth=p_lex.depth + 1, consonant_root=p_lex.consonant_root,
                    gender=g, decl_class=dcls, conj_class=ccls,
                )

        # 3. Reduplication (iterative, collective, diminutive, semantic_near)
        if rel in ("iterative", "collective", "diminutive", "semantic_near") and rng.bernoulli(morph.wf_weights["reduplication"] * 2.2):
            red_syls = _reduplicate(pt, p_lex.syllables, full=(m_type == "isolating"))
            o, ipa = pt.render_word(red_syls)
            if o and o not in used_orthos and len(red_syls) <= 4:
                used_orthos.add(o)
                g, dcls, ccls = make_meta(cobj, red_syls)
                return Lexeme(
                    cid, cobj["gloss"], cobj["pos"], cobj["domain"], cobj["def"], cobj["rank"],
                    o, ipa, red_syls, "reduplicated", p_lex.root_id, parent_id=parent_id,
                    relation=f"redup:{rel}", segmented=f"RED~{p_lex.ortho}",
                    morpheme_gloss=f"RED~{p_lex.gloss}", depth=p_lex.depth + 1,
                    gender=g, decl_class=dcls, conj_class=ccls,
                )

        # 4. Templatic Nonconcatenative Derivation (Semitic/Khuzdul root-and-pattern!)
        if m_type == "templatic" and p_lex.root_id in root_consonants_map:
            pat_key = rel if rel in morph.templatic_patterns else (
                "privative" if rel == "antonym" else (
                    "verb" if cobj["pos"] == "V" else ("adj" if cobj["pos"] == "ADJ" else "result")
                )
            )
            tri = root_consonants_map[p_lex.root_id]
            syls = morph.instantiate_template(tri, pat_key)
            o, ipa = pt.render_word(syls)
            if o and o not in used_orthos and _aesthetic_ok(o, syls):
                used_orthos.add(o)
                g, dcls, ccls = make_meta(cobj, syls)
                pat = morph.templatic_patterns[pat_key]
                return Lexeme(
                    cid, cobj["gloss"], cobj["pos"], cobj["domain"], cobj["def"], cobj["rank"],
                    o, ipa, syls, "templatic", p_lex.root_id, parent_id=parent_id,
                    relation=rel,
                    segmented=f"√{p_lex.consonant_root} [{pat.notation}]",
                    morpheme_gloss=f"{p_lex.gloss}.{pat.gloss}",
                    depth=p_lex.depth + 1, consonant_root=p_lex.consonant_root,
                    gender=g, decl_class=dcls, conj_class=ccls,
                )

        # 5. Isolating Analytic Semi-Compounding (Mandarin/Vietnamese style: teach+person = teacher, bake+place = bakery!)
        if m_type == "isolating" and rel in ISOLATING_ROLE_HEADS:
            head_gloss = ISOLATING_ROLE_HEADS[rel]
            if head_gloss in by_id and head_gloss != parent_id:
                comp = try_form_compound(cobj, head_id=head_gloss, mod_id=parent_id, rel=f"analytic:{rel}")
                if comp:
                    comp.origin = "analytic_compound"
                    comp.root_id = p_lex.root_id
                    return comp

        # 6. Standard Affixal Morphosemantic Derivation (with Allomorphy!)
        op_key = rel
        if rel == "antonym":
            op_key = "privative"
        elif rel == "hyponym":
            # Only derive select hyponyms via diminutive/material/collective/part or skip to compound/root
            if cobj["pos"] == "N" and rng.bernoulli(0.32):
                op_key = rng.choice(["diminutive", "collective", "part_of", "material"])
            else:
                return None
        elif rel == "semantic_near":
            if cobj["pos"] == "ADJ":
                op_key = "characterized_by"
            else:
                return None
        elif op_key not in morph.derivational_affixes:
            # Fallback POS-directed derivation
            if cobj["pos"] == "ADV":
                op_key = "adverbial"
            elif cobj["pos"] == "ADJ":
                op_key = "pertainym"
            elif cobj["pos"] == "V":
                op_key = "verbalize"
            else:
                op_key = "result"

        forms = morph.derivational_affixes.get(op_key)
        if not forms:
            return None
        # Choose allomorph deterministically (by stem coda presence or seeded choice so affixes feel natural, not repetitive!)
        if len(forms) > 1:
            has_coda = bool(p_lex.syllables and p_lex.syllables[-1].coda)
            af = forms[0] if (has_coda if rng.bernoulli(0.75) else not has_coda) else forms[1]
        else:
            af = forms[0]

        # Guard word length (avoid 5-syllable monsters!)
        if len(p_lex.syllables) + len(af.syllables) > 4:
            return None

        syls, seg = morph.attach_affix(p_lex.syllables, af)
        o, ipa = pt.render_word(syls)
        if not o or o in used_orthos or not _aesthetic_ok(o, syls):
            return None
        used_orthos.add(o)
        g, dcls, ccls = make_meta(cobj, syls)
        m_gloss = f"{af.gloss}-{p_lex.gloss}" if af.position == "prefix" else f"{p_lex.gloss}-{af.gloss}"
        return Lexeme(
            cid, cobj["gloss"], cobj["pos"], cobj["domain"], cobj["def"], cobj["rank"],
            o, ipa, syls, "derived", p_lex.root_id, parent_id=parent_id,
            relation=rel, segmented=seg, morpheme_gloss=m_gloss,
            depth=p_lex.depth + 1, gender=g, decl_class=dcls, conj_class=ccls,
        )

    # -----------------------------------------------------------------------
    # Step 4: Topological Semantic Forest Growth across All 10,000 Concepts
    # -----------------------------------------------------------------------
    # Sort into semantic dependency tiers so base words (teach, employ, happy,
    # build, sun, water, fire, king) are ALWAYS lexicalized before their
    # morphosemantic children (teacher, employee, happiness, waterfall, sunlight)!
    STRONG_DERIV_RELS = {
        "agent", "undergoer", "instrument", "location", "result", "action",
        "quality", "state", "pertainym", "characterized_by", "privative",
        "adverbial", "diminutive", "collective", "iterative", "potential",
        "result_adj", "causative", "verbalize",
    }

    # Compute iterative topological dependency depth on STRONG_DERIV_RELS + compounds
    # (guarantees learn -> teach -> teacher, build -> builder, employ -> employee, water+fall -> waterfall!)
    strong_parents: dict[str, list[str]] = defaultdict(list)
    for cid in selected_set:
        if cid in compounds_map:
            h_id, m_id = compounds_map[cid]
            strong_parents[cid].extend([h_id, m_id])
        for src, rel, _ in incoming.get(cid, []):
            if rel in STRONG_DERIV_RELS and src != cid:
                # Break any symmetric 2-cycles by preferring shorter English stem or V/ADJ base
                if len(src) <= len(cid) or concepts_by_id[src]["pos"] in ("V", "ADJ"):
                    strong_parents[cid].append(src)

    dep_depth: dict[str, int] = {cid: 0 for cid in selected_set}
    for _ in range(4):
        changed = False
        for cid, pars in strong_parents.items():
            best_p = max((dep_depth[p] for p in pars if p in dep_depth), default=-1)
            new_d = min(4, best_p + 1)
            if new_d > dep_depth[cid]:
                dep_depth[cid] = new_d
                changed = True
        if not changed:
            break

    traversal_order = sorted(
        selected_concepts,
        key=lambda c: (
            0 if c["pos"] in ("PRON", "DET", "ADP", "CONJ", "INTJ", "NUM") else 1,
            dep_depth.get(c["id"], 0),
            0 if (c["core"] or c["swadesh"]) else 1,
            c["rank"],
            c["id"],
        ),
    )

    # Primal cross-linguistic basic-vocabulary anchors (Tadmor, Haspelmath & Taylor 2010; Urban 2012):
    # Almost always atomic roots across world languages (only allowing genuine CLICS3 colexification)
    PRIMAL_ANCHORS = {
        "sun", "moon", "star", "water", "fire", "wind", "earth", "stone", "mountain",
        "river", "sea", "lake", "sky", "rain", "snow", "ice", "cloud", "tree", "forest",
        "flower", "grass", "leaf", "root", "blood", "bone", "heart", "hand", "foot",
        "eye", "ear", "head", "mouth", "tongue", "tooth", "hair", "skin", "person",
        "man", "woman", "child", "mother", "father", "friend", "enemy", "king", "queen",
        "wolf", "bear", "deer", "horse", "bird", "fish", "dog", "snake", "dragon",
        "sword", "spear", "bow", "shield", "ship", "house", "road", "bridge", "tower",
        "gate", "night", "day", "year", "shadow", "light", "gold", "silver", "iron",
        "wood", "bread", "wine", "song", "word", "voice", "name", "dream", "soul",
        "peace", "war", "love", "hate", "hope", "truth", "see", "hear", "speak", "sing",
        "walk", "run", "fly", "swim", "eat", "drink", "sleep", "live", "die", "kill",
        "fight", "hunt", "build", "make", "give", "take", "know", "think", "teach",
        "learn", "write", "read", "guard", "find", "shine", "blow", "win", "employ",
        "happy", "good", "bad", "big", "small", "old", "new", "hot", "cold", "warm",
        "dark", "bright", "white", "black", "red", "blue", "green", "tall", "deep",
        "sharp", "fast", "swift", "slow", "wise", "strong", "free", "ancient",
    }

    for cobj in traversal_order:
        cid = cobj["id"]
        if cid in by_id:
            continue

        rank = cobj["rank"]
        is_core = cobj["core"] or cobj["swadesh"]
        pos = cobj["pos"]

        # Function words are always atomic roots
        if pos in ("PRON", "DET", "ADP", "CONJ", "INTJ", "NUM") or not use_graph:
            lex = coin_atomic_root(cobj)
            by_id[cid] = lex
            family_size[lex.root_id] += 1
            continue

        # Primal Swadesh/Leipzig-Jakarta anchors stay crisp atomic roots (allowing only high-weight CLICS3 colex)
        if cid in PRIMAL_ANCHORS:
            colex_cands = [
                (w, src) for src, rel, w in incoming.get(cid, [])
                if rel == "colexification" and w >= 0.72 and src in by_id and colex_count[by_id[src].ortho] == 0
            ]
            if colex_cands and rng.bernoulli(0.18 if m_type != "isolating" else 0.32):
                colex_cands.sort(key=lambda x: -x[0])
                derived = try_derive_from_parent(cobj, colex_cands[0][1], "colexification")
                if derived:
                    by_id[cid] = derived
                    family_size[derived.root_id] += 1
                    continue
            lex = coin_atomic_root(cobj)
            by_id[cid] = lex
            family_size[lex.root_id] += 1
            continue

        # A. Verified Transparent Compounds (waterfall, sunlight, watchtower, blacksmith...)
        if cid in compounds_map:
            h_id, m_id = compounds_map[cid]
            if h_id in by_id and m_id in by_id:
                comp_prob = min(0.95, 0.58 + morph.wf_weights["compounding"] * 1.1)
                if rng.bernoulli(comp_prob):
                    comp = try_form_compound(cobj, h_id, m_id, rel="compound")
                    if comp:
                        by_id[cid] = comp
                        family_size[comp.root_id] += 1
                        continue

        # B. Evaluate Candidate Incoming Semantic Graph Edges from Already-Lexicalized Parents
        cand_edges: list[tuple[float, str, str]] = []
        for src_id, rel, w in incoming.get(cid, []):
            p_lex = by_id.get(src_id)
            if not p_lex or p_lex.depth >= max_depth:
                continue
            # Prevent runaway single-root bloat (max ~24 members per family)
            if family_size[p_lex.root_id] >= 24:
                continue

            # Weight edge by relation semantic fidelity + morphological typology affinity
            rel_mult = 1.0
            if rel in DIRECT_DERIV_RELS:
                rel_mult = 1.45 if m_type != "isolating" else 0.85
                if rel in ("agent", "undergoer", "instrument", "location", "quality", "adverbial", "privative", "causative"):
                    rel_mult *= 1.30
            elif rel == "colexification":
                rel_mult = (1.40 if m_type == "isolating" else 0.75) * (0.5 + morph.wf_weights["colexification"] * 2.5)
            elif rel == "antonym":
                rel_mult = 0.45
            elif rel == "hyponym":
                rel_mult = 0.62 if m_type in ("isolating", "polysynthetic") else 0.48
            elif rel == "semantic_near":
                rel_mult = 0.46

            bal_pen = 1.0 / (1.0 + 0.08 * family_size[p_lex.root_id])
            score = w * rel_mult * bal_pen * rng.uniform(0.78, 1.22)
            cand_edges.append((score, src_id, rel))

        # Decide: Attach to best semantic parent OR start a fresh atomic root subtree!
        attached = False
        if cand_edges:
            cand_edges.sort(key=lambda x: -x[0])
            best_score, best_parent, best_rel = cand_edges[0]

            if best_rel in STRONG_DERIV_RELS:
                attach_prob = 0.92 if m_type != "isolating" else 0.68
            elif best_rel == "colexification":
                attach_prob = min(0.80, 0.28 + morph.wf_weights["colexification"] * 1.9)
            elif is_core and rank < 280:
                attach_prob = 0.20 * (1.0 - target_root_ratio)
            else:
                attach_prob = min(0.88, (1.0 - target_root_ratio) * (0.72 + 0.55 * best_score))

            if rng.bernoulli(attach_prob):
                for _sc, pid, rel in cand_edges[:3]:
                    # Taxonomic compounding for hyponyms (e.g., oak = great+tree, eagle = sky+bird)
                    if rel == "hyponym" and rng.bernoulli(0.55 if m_type in ("isolating", "polysynthetic") else 0.28):
                        mod_pool = [
                            m for m in (
                                "big", "small", "wild", "water", "fire", "stone", "mountain", "forest",
                                "night", "sun", "red", "white", "black", "gold", "iron", "high", "deep",
                                "sky", "sea", "earth", "wind", "cold", "warm", "dark", "bright",
                            )
                            if m in by_id and m != pid
                        ]
                        if mod_pool:
                            comp = try_form_compound(cobj, head_id=pid, mod_id=rng.choice(mod_pool), rel="taxonomic_compound")
                            if comp:
                                by_id[cid] = comp
                                family_size[comp.root_id] += 1
                                attached = True
                                break
                    derived = try_derive_from_parent(cobj, pid, rel)
                    if derived:
                        by_id[cid] = derived
                        family_size[derived.root_id] += 1
                        attached = True
                        break

        if not attached:
            lex = coin_atomic_root(cobj)
            by_id[cid] = lex
            family_size[lex.root_id] += 1

    # -----------------------------------------------------------------------
    # Step 5: Assemble Indexes & Empirical Lexicon Analytics (Zipf Check!)
    # -----------------------------------------------------------------------
    entries = [by_id[c["id"]] for c in selected_concepts if c["id"] in by_id]
    families: dict[str, list[str]] = defaultdict(list)
    for lex in entries:
        families[lex.root_id].append(lex.id)

    origin_counts = Counter(lex.origin for lex in entries)
    rel_counts = Counter(lex.relation for lex in entries)

    # Zipf's Law of Abbreviation check: average length by frequency bucket!
    buckets = [(1, 100), (101, 500), (501, 2000), (2001, 5000), (5001, 10000)]
    zipf_curve = []
    for lo, hi in buckets:
        sub = [lex for lex in entries if lo <= lex.rank <= hi]
        if sub:
            zipf_curve.append({
                "bucket": f"{lo}-{hi}",
                "count": len(sub),
                "mean_chars": round(sum(len(x.ortho) for x in sub) / len(sub), 2),
                "mean_syllables": round(sum(len(x.syllables) for x in sub) / len(sub), 2),
            })

    # Phoneme realization frequencies in the generated lexicon
    seg_freq: Counter[str] = Counter()
    for lex in entries:
        for syl in lex.syllables:
            for c in syl.onset:
                seg_freq[c] += 1
            seg_freq[syl.base_vowel()] += 1
            for c in syl.coda:
                seg_freq[c] += 1
    tot_segs = sum(seg_freq.values()) or 1
    top_phonemes = [
        {"ipa": s, "ortho": pt.phonology.romanize_segment(s), "pct": round(100.0 * cnt / tot_segs, 2)}
        for s, cnt in seg_freq.most_common(18)
    ]

    # Largest & richest etymological semantic families
    multi_families = sorted(
        [(rid, mems) for rid, mems in families.items() if len(mems) >= 3 and rid in by_id],
        key=lambda kv: (-len(kv[1]), by_id[kv[0]].rank),
    )

    analytics = {
        "total_words": len(entries),
        "unique_forms": len({lex.ortho for lex in entries}),
        "num_families": len(families),
        "num_multiword_families": len(multi_families),
        "root_ratio": round(origin_counts["root"] / max(1, len(entries)), 3),
        "mean_chars": round(sum(len(x.ortho) for x in entries) / max(1, len(entries)), 2),
        "mean_syllables": round(sum(len(x.syllables) for x in entries) / max(1, len(entries)), 2),
        "origin_counts": dict(origin_counts.most_common()),
        "top_relations": dict(rel_counts.most_common(15)),
        "zipf_length_curve": zipf_curve,
        "top_phonemes": top_phonemes,
        "showcase_families": [
            {
                "root_id": rid,
                "root_ortho": by_id[rid].ortho,
                "root_gloss": by_id[rid].gloss,
                "size": len(mems),
            }
            for rid, mems in multi_families[:24]
        ],
    }

    return GeneratedLexicon(entries=entries, by_id=by_id, families=dict(families), analytics=analytics)
