"""Layer 3: Morphological Typology, Declension, Conjugation, Derivational Semantics & Templatic Patterns.

Grounded in:
  - Bickel & Nichols (2005, 2007); WALS Ch. 20-26 (Synthesis, Fusion, Exponence, Locus, Affix Position)
  - Nichols (1986) Head-Marking and Dependent-Marking Grammar
  - Aronoff (1994) Morphology by Itself & Stump (2001) Inflectional Morphology (Thematic Stems)
  - Haspelmath & Sims (2010) Understanding Morphology (Ablaut, Umlaut, Gradation, Subtractive, Suprasegmental)
  - Dryer (WALS Ch. 33A) Coding of Nominal Plurality (Stem Change vs. Affixation)
  - Blake (2001) Case Hierarchy & Iggesen (WALS Ch. 49) Number of Cases
  - Comrie (WALS Ch. 98) & Dixon (1994) Morphosyntactic Alignment
  - Bybee (1985) Morphology: Semantic Relevance Hierarchy & Frequency-Driven Irregularity
  - Corbett (1991, 2000) Gender & Number
  - Dahl (1985) Tense & Aspect; Aikhenvald (2004) Evidentiality
  - Stekauer, Valera & Kortvelyessy (2012) Word-Formation in the World's Languages
  - McCarthy (1981) & McCarthy & Prince (1990) Nonconcatenative Templatic Morphology & Broken Plurals
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import LanguageConfig, MorphologyConfig
from .phonology import CONSONANT_DB
from .phonotactics import PhonotacticSystem, Syllable
from .rng import SeededRNG


# Blake (2001) Case Hierarchy tails after core alignment cases
PERIPHERAL_CASE_HIERARCHY = [
    "GEN", "DAT", "LOC", "INS", "ABL", "ALL", "COM", "VOC", "INESS", "ELAT", "ILLAT", "TRANSL"
]

CASE_FULL_NAMES = {
    "NOM": "Nominative",
    "ACC": "Accusative",
    "ABS": "Absolutive",
    "ERG": "Ergative",
    "INT": "Intransitive",
    "AGT": "Agentive",
    "PAT": "Patientive",
    "DIR": "Direct",
    "OBV": "Obviative",
    "GEN": "Genitive",
    "DAT": "Dative",
    "LOC": "Locative",
    "INS": "Instrumental",
    "ABL": "Ablative",
    "ALL": "Allative",
    "COM": "Comitative",
    "VOC": "Vocative",
    "INESS": "Inessive",
    "ELAT": "Elative",
    "ILLAT": "Illative",
    "TRANSL": "Translative",
}

DERIVATIONAL_OPERATORS: list[tuple[str, str, str, str]] = [
    # (key, leipzig_gloss, description, typical_pos_out)
    ("agent", "AGT", "One who performs the verb (like -er / -or)", "N"),
    ("undergoer", "PAT", "One who undergoes or receives the verb (like -ee)", "N"),
    ("instrument", "INS.N", "Tool or means for performing the verb", "N"),
    ("location", "LOC.N", "Place associated with action or entity (like -ery / -dom)", "N"),
    ("result", "RES", "Result or product of an action", "N"),
    ("action", "NMLZ", "Action or event nominalization (like -tion / -ment)", "N"),
    ("quality", "QUAL", "Abstract quality from adjective (like -ness / -ity)", "N"),
    ("state", "STAT", "State, office, or condition (like -hood / -ship)", "N"),
    ("pertainym", "REL", "Relational adjective (like -al / -ic: sun -> solar)", "ADJ"),
    ("characterized_by", "PROP", "Characterized by / full of (like -ful / -y)", "ADJ"),
    ("privative", "PRIV", "Absence or negation (like un- / -less)", "ADJ"),
    ("causative", "CAUS", "Cause to become / verbalizer (like -ize / -en)", "V"),
    ("verbalize", "VBLZ", "Derive verb from noun", "V"),
    ("potential", "POT", "Capable of being verbed (like -able)", "ADJ"),
    ("result_adj", "RES.ADJ", "Participial / resultative adjective", "ADJ"),
    ("diminutive", "DIM", "Small, young, or endearing (like -let / -ling)", "N"),
    ("augmentative", "AUG", "Large, intense, or mighty (like Italian -one / Spanish -azo)", "N"),
    ("collective", "COLL", "Group, set, or grove of entities", "N"),
    ("adverbial", "ADVZ", "Manner adverb from adjective (like -ly)", "ADV"),
    ("iterative", "ITER", "Repeated or renewed action (like re-)", "V"),
    ("part_of", "PART", "Component or part derived from whole", "N"),
    ("material", "MAT", "Substance or material relation", "N"),
]

DOMAIN_TO_BANTU_CLASS = {
    "person": "HUM", "pronoun": "HUM", "society": "HUM",
    "animal": "ANIM", "body": "ANIM",
    "plant": "PLANT", "nature": "PLANT", "food": "PLANT", "substance": "PLANT",
    "artifact": "TOOL", "possession": "TOOL",
    "place": "PLACE", "space_time": "PLACE", "time": "PLACE",
}


STEM_MUTATION_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "thematic_replacement": {
        "name": "Thematic Vowel Replacement",
        "desc": "Inflectional endings replace stem-final vowels or tuck into open codas (Latin, Spanish, Russian, Quenya).",
        "citation": "Aronoff (1994); Stump (2001)",
    },
    "ablaut": {
        "name": "Vocalic Ablaut (Apophony)",
        "desc": "Internal root-vowel grade shifts mark tense, aspect, or voice without adding syllables (PIE, English sing/sang/sung, Greek).",
        "citation": "Haspelmath & Sims (2010); Bickel & Nichols (2007)",
    },
    "umlaut": {
        "name": "Umlaut / i-Affection",
        "desc": "Regressive vowel fronting marks plural or oblique forms on existing syllables (German Gast/Gäste, Sindarin aran/erain).",
        "citation": "Dryer (WALS Ch. 33A); Haspelmath & Sims (2010)",
    },
    "consonant_gradation": {
        "name": "Stem Consonant Gradation",
        "desc": "Medial or final stem consonants weaken, palatalize, or fortite across cases (Finnish kukka/kukan, sota/sodan, Irish).",
        "citation": "Haspelmath & Sims (2010); Bickel & Nichols (2005)",
    },
    "initial_mutation": {
        "name": "Initial Consonant Mutation",
        "desc": "Word-initial consonants lenite or nasalize in grammatical contexts (Welsh, Irish, Sindarin pen→ben, calen→galen).",
        "citation": "Haspelmath & Sims (2010)",
    },
    "vowel_length_shift": {
        "name": "Quantity-Grade Vowel Length",
        "desc": "Existing stem vowels lengthen or shorten to mark number, aspect, or tense (Estonian quantity grades, Dinka lèc/lèec).",
        "citation": "Dryer (WALS Ch. 33A); Bickel & Nichols (2007)",
    },
    "tone_shift": {
        "name": "Suprasegmental Tone Inflection",
        "desc": "Pitch/tone contour shifts on existing syllables encode grammatical distinctions (Mixtec, Zapotec, Igbo, Nuer).",
        "citation": "Bickel & Nichols (WALS Ch. 20A)",
    },
    "subtractive": {
        "name": "Subtractive Truncation",
        "desc": "Final unstressed vowel or coda drops to form a shorter inflected cell (Russian gen.pl kníga→kníg, French, Murle).",
        "citation": "Haspelmath & Sims (2010); Martin (1988)",
    },
    "broken_plural": {
        "name": "Broken Plurals & Vocalic Transfixes",
        "desc": "Consonant roots re-interleave into new internal vowel patterns for plural, imperfective, or passive (Arabic, Khuzdul).",
        "citation": "McCarthy & Prince (1990)",
    },
    "infix": {
        "name": "Post-Onset Infixation (<um> / <in>)",
        "desc": "A VC morpheme inserts directly after the initial onset consonant (Tagalog sulat → s<um>ulat, basa → b<in>asa, Bontok, Khasi).",
        "citation": "Yu (2007) *A Natural History of Infixation*",
    },
    "circumfix": {
        "name": "Simultaneous Circumfixation (ge-...-t / ke-...-an)",
        "desc": "A discontinuous prefix+suffix wraps both edges of a stem together (German ge-mach-t, Indonesian ke-raja-an, Georgian me-p'ur-e).",
        "citation": "Bauer (2003); Haspelmath & Sims (2010)",
    },
    "partial_reduplication": {
        "name": "Partial Reduplication (C₁V~ / C₁e~ / ~VC)",
        "desc": "Copies a single light CV, fixed-vowel Ce, heavy CVC, or final VC template onto the stem (Tagalog ba~basa, Greek le~loipa, Ilokano, Samoan).",
        "citation": "Rubino (WALS Ch. 27); McCarthy & Prince (1995)",
    },
}

VALENCY_OPERATOR_META: dict[str, dict[str, str]] = {
    "CAUS": {
        "name": "Causative",
        "delta": "+1",
        "role_shift": "Adds a Causer subject; original subject becomes Causee object (eat → feed, die → kill).",
        "citation": "Comrie (1985); Dixon & Aikhenvald (2000)",
    },
    "APPL": {
        "name": "Applicative",
        "delta": "+1",
        "role_shift": "Promotes an oblique beneficiary, goal, or instrument directly to Direct Object with no adposition (run → run-for).",
        "citation": "Peterson (2007); Dixon & Aikhenvald (2000)",
    },
    "PASS": {
        "name": "Passive",
        "delta": "-1",
        "role_shift": "Promotes Patient to Subject; demotes Agent to optional oblique (INS/ABL) phrase.",
        "citation": "Keenan & Dryer (2007); Dixon & Aikhenvald (2000)",
    },
    "ANTIP": {
        "name": "Antipassive",
        "delta": "-1",
        "role_shift": "Detransitivizes ergative clauses: Agent shifts ERG → ABS; Patient demotes to oblique/INS (Dyirbal, Inuit, Chukchi).",
        "citation": "Polinsky (2017); Dixon (1994)",
    },
    "RECP": {
        "name": "Reciprocal",
        "delta": "-1",
        "role_shift": "Plural subject acts mutually on itself (see → see-each-other, strike → fight, give → trade).",
        "citation": "Nedjalkov (2007); Dixon & Aikhenvald (2000)",
    },
    "ANTICAUS": {
        "name": "Anticausative / Middle",
        "delta": "-1",
        "role_shift": "Suppresses external Agent so Patient undergoes change spontaneously (break → shatter/break-by-itself).",
        "citation": "Haspelmath (1993)",
    },
    "REFL": {
        "name": "Reflexive",
        "delta": "-1",
        "role_shift": "Subject acts upon itself directly on the verb stem (wash → bathe-oneself, hide → hide-oneself).",
        "citation": "Geniušienė (1987); Dixon & Aikhenvald (2000)",
    },
}


@dataclass
class AffixForm:
    syllables: list[Syllable]
    position: str            # "suffix", "prefix", "infix", "circumfix", "reduplication", "particle_pre", "particle_post", "mutation", "zero"
    gloss: str
    ortho: str = ""
    ipa: str = ""
    mode: str = "concat"     # "concat" | "replace_vowel" | "coda_c" | "infix" | "circumfix" | "partial_reduplication" |
                             # "ablaut" | "umlaut" | "consonant_gradation" | "initial_mutation" | "vowel_length" |
                             # "tone_shift" | "subtractive" | "broken_plural" | "zero"
    mutation_param: str = ""
    secondary_mode: str = "" # Optional compact ending stacked with a stem mutation or circumfix suffix ("coda_c", "replace_vowel", "concat")
    secondary_param: str = ""
    prefix_syllables: list[Syllable] = field(default_factory=list)  # Prefix half for circumfixes (e.g. ge- in ge-...-t)


@dataclass
class TemplaticPattern:
    """Semitic-style root-and-pattern vocalic template interleaved with C1, C2, C3."""
    name: str
    gloss: str
    prefix: list[Syllable]
    v1: str
    v2: str
    v3: str                  # optional final vowel
    geminate_c2: bool = False
    suffix: list[Syllable] = field(default_factory=list)
    notation: str = ""


@dataclass
class MorphologySystem:
    phonotactics: PhonotacticSystem
    resolved_config: MorphologyConfig
    cases: list[str]
    numbers: list[str]
    genders: list[str]
    tenses: list[str]
    aspects: list[str]
    moods: list[str]
    evidentials: list[str]
    voices: list[str]
    persons: list[str]       # e.g. ["1SG", "2SG", "3SG", "1PL.INCL", "1PL.EXCL", "2PL", "3PL"]

    # Nominal inflectional markers
    number_affixes: dict[str, AffixForm]
    case_affixes: dict[str, AffixForm]
    # For fusional languages: declension_class -> (number, case) -> AffixForm
    fusional_noun_paradigms: dict[int, dict[tuple[str, str], AffixForm]]
    gender_markers: dict[str, AffixForm]
    definite_marker: AffixForm | None
    indefinite_marker: AffixForm | None

    # Verbal inflectional markers (ordered by Bybee 1985 Relevance Hierarchy!)
    voice_affixes: dict[str, AffixForm]
    aspect_affixes: dict[str, AffixForm]
    tense_affixes: dict[str, AffixForm]
    mood_affixes: dict[str, AffixForm]
    evidential_affixes: dict[str, AffixForm]
    subject_affixes: dict[str, AffixForm]
    object_affixes: dict[str, AffixForm]
    # For fusional languages: conj_class -> (tense, person) -> AffixForm
    fusional_verb_paradigms: dict[int, dict[tuple[str, str], AffixForm]]
    irregular_verbs: dict[str, dict[str, list[Syllable]]]   # gloss -> {"PAST": syls, "PRS": syls}

    # Derivational operators (with optional 2nd allomorph to eliminate robotic affix spam!)
    derivational_affixes: dict[str, list[AffixForm]]
    templatic_patterns: dict[str, TemplaticPattern]

    # Word formation normalized strategy weights
    wf_weights: dict[str, float]

    # Personal pronouns: person -> Syllable list
    pronoun_stems: dict[str, list[Syllable]]
    # Possessive affixes/clitics for head-marked possession
    possessive_affixes: dict[str, AffixForm]

    # Agreeing article paradigms, suppletion & phonologically conditioned stem allomorphy
    definite_paradigm: dict[tuple[str, str, str], AffixForm] = field(default_factory=dict)
    indefinite_paradigm: dict[tuple[str, str], AffixForm] = field(default_factory=dict)
    suppletive_pronouns: dict[tuple[str, str], list[Syllable]] = field(default_factory=dict)
    irregular_plurals: dict[str, list[Syllable]] = field(default_factory=dict)
    suppletive_comparatives: dict[str, dict[str, list[Syllable]]] = field(default_factory=dict)
    open_stem_allomorphs: dict[str, AffixForm] = field(default_factory=dict)
    # Gender-conditioned case declension & verbal gender/class agreement + natural syncretism (Baerman et al. 2005)
    gender_case_overrides: dict[tuple[str, str, str], AffixForm] = field(default_factory=dict)
    verb_gender_affixes: dict[str, AffixForm] = field(default_factory=dict)
    syncretism_notes: list[str] = field(default_factory=list)
    # Haspelmath (1993) Valency Orientation ("causative_dominant" | "anticausative_dominant" | "mixed_equipollent")
    valency_orientation: str = "causative_dominant"

    def derive_valency_verb(
        self,
        stem: list[Syllable],
        base_gloss: str,
        voice: str,
    ) -> tuple[list[Syllable], str, str] | None:
        """
        Derive a new lexical verb stem by applying this language's exact grammatical valency marker
        (`CAUS`, `APPL`, `RECP`, `ANTICAUS`, `REFL`, `PASS`, `ANTIP`) directly to `stem`!
        Returns `(new_syllables, segmented_ortho, morpheme_gloss)` or `None` if voice is unavailable.
        """
        if not stem or voice not in self.voice_affixes:
            return None
        af = self.voice_affixes[voice]
        if af.mode == "zero" or af.position == "zero":
            return None
        stem_o, _ = self.phonotactics.render_word(stem)
        state: dict[str, Any] = {
            "seg_stem": stem_o,
            "pre_particles": [],
            "post_particles": [],
            "seg_pre": [],
            "seg_post": [],
            "seg_pre_mut": [],
            "seg_muts": [],
            "gloss_pre": [],
            "gloss_post": [],
            "gloss_muts": [],
        }
        cur = self._apply_inflection_marker([s.copy() for s in stem], af, voice, state, is_verb=True)
        # Analytic particle valency: fuse particle + stem into lexicalized compound verb stem if short
        if state["pre_particles"] or state["post_particles"]:
            if af.syllables:
                if af.position == "particle_pre":
                    cur = self.phonotactics.join_morphemes(af.syllables, stem, is_compound=True)
                    seg = f"{af.ortho}-{stem_o}"
                    m_gloss = f"{voice}-{base_gloss}"
                else:
                    cur = self.phonotactics.join_morphemes(stem, af.syllables, is_compound=True)
                    seg = f"{stem_o}-{af.ortho}"
                    m_gloss = f"{base_gloss}-{voice}"
                return cur, seg, m_gloss
            return None

        core_seg = state["seg_stem"]
        if state["seg_pre_mut"]:
            core_seg = "~".join(state["seg_pre_mut"]) + "~" + core_seg
        if state["seg_muts"]:
            core_seg = core_seg + "~" + "~".join(state["seg_muts"])
        seg = "-".join([*state["seg_pre"], core_seg, *state["seg_post"]])
        core_gloss = base_gloss
        if state.get("gloss_infixes"):
            core_gloss = core_gloss + "".join(f"<{g}>" for g in state["gloss_infixes"])
        if state.get("gloss_redup_pre"):
            core_gloss = "~".join(state["gloss_redup_pre"]) + "~" + core_gloss
        if state.get("gloss_redup_post"):
            core_gloss = core_gloss + "~" + "~".join(state["gloss_redup_post"])
        if state["gloss_muts"]:
            core_gloss = core_gloss + "\\" + "\\".join(state["gloss_muts"])
        m_gloss = "-".join([*state["gloss_pre"], core_gloss, *state["gloss_post"]])
        return cur, seg, m_gloss

    def normalize_person(self, person: str, gender: str = "") -> str:
        """Map canonical person keys (3SG, 3SG.M, 3SG.F, 3SG.N, 1PL...) onto this language's actual `persons` list."""
        if person in self.persons:
            return person
        # Clusivity mapping
        if person == "1PL":
            return "1PL.INCL" if "1PL.INCL" in self.persons else (self.persons[0] if self.persons else "1PL")
        if person in ("1PL.INCL", "1PL.EXCL"):
            return "1PL" if "1PL" in self.persons else (self.persons[0] if self.persons else "1PL")
        # Gendered 3SG mapping
        if person == "3SG" or person.startswith("3SG."):
            req_g = gender or (person.split(".", 1)[1] if "." in person else "")
            if req_g and f"3SG.{req_g}" in self.persons:
                return f"3SG.{req_g}"
            # Map M/F -> ANIM/HUM and N -> INAN gracefully across gender systems!
            if req_g in ("M", "F"):
                for cand in ("3SG.HUM", "3SG.ANIM", "3SG.M", "3SG"):
                    if cand in self.persons:
                        return cand
            elif req_g == "N":
                for cand in ("3SG.N", "3SG.INAN", "3SG.M", "3SG"):
                    if cand in self.persons:
                        return cand
            if "3SG" in self.persons:
                return "3SG"
            for p in self.persons:
                if p.startswith("3SG"):
                    return p
        return self.persons[0] if self.persons else "3SG"

    def get_definite_article(self, gender: str = "", number: str = "SG", case: str = "NOM") -> AffixForm | None:
        """Look up the agreeing definite article/affix for (gender, number, case) honoring `article_agreement`."""
        if not self.definite_marker:
            return None
        agr = self.resolved_config.article_agreement
        if agr == "invariant" or not self.definite_paradigm:
            return self.definite_marker
        eff_g = gender if gender in self.genders else (self.genders[0] if self.genders else "")
        eff_n = number if number in self.numbers else (self.numbers[0] if self.numbers else "SG")
        eff_c = case if case in self.cases else (self.cases[0] if self.cases else "NOM")
        # Try exact match, then gracefully back off across dimensions
        for key in (
            (eff_g, eff_n, eff_c),
            (eff_g, eff_n, ""),
            ("", eff_n, eff_c),
            ("", eff_n, ""),
            (eff_g, "", ""),
        ):
            if key in self.definite_paradigm:
                return self.definite_paradigm[key]
        return self.definite_marker

    def get_indefinite_article(self, gender: str = "", case: str = "NOM") -> AffixForm | None:
        """Look up the agreeing indefinite article for (gender, case)."""
        if not self.indefinite_marker:
            return None
        if not self.indefinite_paradigm:
            return self.indefinite_marker
        eff_g = gender if gender in self.genders else (self.genders[0] if self.genders else "")
        eff_c = case if case in self.cases else (self.cases[0] if self.cases else "NOM")
        for key in ((eff_g, eff_c), (eff_g, ""), ("", eff_c)):
            if key in self.indefinite_paradigm:
                return self.indefinite_paradigm[key]
        return self.indefinite_marker

    def attach_affix(self, stem: list[Syllable], affix: AffixForm) -> tuple[list[Syllable], str]:
        """Attach an AffixForm (prefix, suffix, infix, circumfix, or partial reduplication) to a stem."""
        if affix.position == "zero":
            o, _ = self.phonotactics.render_word(stem)
            return [s.copy() for s in stem], o
        if affix.position == "infix" or affix.mode == "infix":
            joined, seg, ok = self.phonotactics.apply_infix(stem, affix.syllables)
            if ok:
                return joined, seg
            o_s, _ = self.phonotactics.render_word(stem)
            return [s.copy() for s in stem], o_s
        if affix.position == "circumfix" or affix.mode == "circumfix":
            joined, pre_o, suf_o, ok = self.phonotactics.apply_circumfix(
                stem,
                affix.prefix_syllables,
                affix.syllables,
                suf_mode=affix.secondary_mode or "concat",
                suf_param=affix.secondary_param,
            )
            o_s, _ = self.phonotactics.render_word(stem)
            if ok:
                seg = f"{pre_o}-{o_s}-{suf_o}" if suf_o else f"{pre_o}-{o_s}"
                return joined, seg
            return [s.copy() for s in stem], o_s
        if affix.position == "reduplication" or affix.mode == "partial_reduplication":
            joined, red_o, side, ok = self.phonotactics.apply_partial_reduplication(
                stem, pattern=affix.mutation_param or "cv_pre", fixed_v=affix.secondary_param
            )
            o_s, _ = self.phonotactics.render_word(stem)
            if ok:
                seg = f"{o_s}~{red_o}" if side == "suf" else f"{red_o}~{o_s}"
                return joined, seg
            return [s.copy() for s in stem], o_s
        if not affix.syllables:
            o, _ = self.phonotactics.render_word(stem)
            return [s.copy() for s in stem], o
        if affix.position == "prefix":
            joined = self.phonotactics.join_morphemes(affix.syllables, stem)
            o_s, _ = self.phonotactics.render_word(stem)
            return joined, f"{affix.ortho}-{o_s}"
        if affix.position == "suffix":
            joined = self.phonotactics.join_morphemes(stem, affix.syllables)
            o_s, _ = self.phonotactics.render_word(stem)
            # Compute harmonized suffix spelling for transparent morpheme segmentation
            h_aff = [s.copy() for s in affix.syllables]
            if self.phonotactics.resolved_config.vowel_harmony != "none":
                hc = self.phonotactics.determine_harmony_class(stem)
                if hc:
                    for s in h_aff:
                        s.nucleus = self.phonotactics.harmonize_nucleus(s.nucleus, hc)
            o_a, _ = self.phonotactics.render_word(h_aff)
            return joined, f"{o_s}-{o_a}"
        # Free particle (pre or post) — handled at phrase level, return stem untouched here
        o_s, _ = self.phonotactics.render_word(stem)
        return [s.copy() for s in stem], o_s

    def instantiate_template(self, root_consonants: list[str], pattern_key: str) -> list[Syllable]:
        """Interleave a 2- or 3-consonant Semitic-style root into a vocalic transfix template."""
        pat = self.templatic_patterns.get(pattern_key) or self.templatic_patterns["noun"]
        c = list(root_consonants)
        while len(c) < 3:
            c.append(c[-1] if c else "r")
        c1, c2, c3 = c[0], c[1], c[2]

        syls: list[Syllable] = []
        if pat.prefix:
            # e.g., ma-C1C2uC3 -> [maC1, C2uC3]
            p0 = pat.prefix[0].copy()
            if not p0.coda and [c1] in self.phonotactics.valid_codas:
                p0.coda = [c1]
                syls.append(p0)
                syls.append(Syllable(onset=[c2], nucleus=pat.v2, coda=[c3] if [c3] in self.phonotactics.valid_codas else []))
            else:
                syls.append(p0)
                syls.append(Syllable(onset=[c1], nucleus=pat.v1, coda=[]))
                syls.append(Syllable(onset=[c2], nucleus=pat.v2, coda=[c3] if [c3] in self.phonotactics.valid_codas else []))
        else:
            if pat.geminate_c2 and [c2] in self.phonotactics.valid_codas:
                syls.append(Syllable(onset=[c1], nucleus=pat.v1, coda=[c2]))
                syls.append(Syllable(onset=[c2], nucleus=pat.v2, coda=[c3] if [c3] in self.phonotactics.valid_codas else []))
            elif pat.v2 == "":
                # Compact CvCC / CvC1C2
                syls.append(Syllable(onset=[c1], nucleus=pat.v1, coda=[c2] if [c2] in self.phonotactics.valid_codas else []))
                if pat.v3:
                    syls.append(Syllable(onset=[c3], nucleus=pat.v3, coda=[]))
                else:
                    syls[-1].coda = [c2] if [c2] in self.phonotactics.valid_codas else []
            else:
                syls.append(Syllable(onset=[c1], nucleus=pat.v1, coda=[]))
                if pat.v3:
                    syls.append(Syllable(onset=[c2], nucleus=pat.v2, coda=[]))
                    syls.append(Syllable(onset=[c3], nucleus=pat.v3, coda=[]))
                else:
                    coda3 = [c3] if [c3] in self.phonotactics.valid_codas else []
                    syls.append(Syllable(onset=[c2], nucleus=pat.v2, coda=coda3))
                    if not coda3:
                        syls.append(Syllable(onset=[c3], nucleus=self.phonotactics.epenthetic_vowel, coda=[]))

        if pat.suffix:
            syls = self.phonotactics.join_morphemes(syls, pat.suffix)
        return self.phonotactics.apply_phonological_rules(syls)

    def assign_gender(self, domain: str, gloss: str, stem_syls: list[Syllable], rng: SeededRNG) -> str:
        gs = self.resolved_config.gender_system
        if gs == "none":
            return ""
        if gs == "anim_inanim":
            return "ANIM" if domain in ("person", "animal", "body", "pronoun", "society") else "INAN"
        if gs == "human_anim_inanim":
            if domain in ("person", "pronoun", "society"):
                return "HUM"
            if domain in ("animal", "body"):
                return "ANIM"
            return "INAN"
        if gs == "noun_classes_6":
            return DOMAIN_TO_BANTU_CLASS.get(domain, "ABSTR")
        if gs in ("masc_fem", "masc_fem_neut"):
            # Semantic core + phonological stem-ending assignment (Corbett 1991!)
            if gloss in ("woman", "mother", "wife", "daughter", "sister", "queen", "girl", "grandmother"):
                return "F"
            if gloss in ("man", "father", "husband", "son", "brother", "king", "boy", "grandfather"):
                return "M"
            if gs == "masc_fem_neut" and domain in ("abstract", "state", "quality", "time", "quantity", "cognition"):
                return "N"
            bv = stem_syls[-1].base_vowel() if stem_syls else "a"
            has_coda = bool(stem_syls[-1].coda) if stem_syls else False
            if bv in ("a", "i", "e") and not has_coda:
                return "F"
            if gs == "masc_fem_neut" and bv in ("u", "o") and not has_coda:
                return "N"
            return "M" if rng.bernoulli(0.55) else ("N" if gs == "masc_fem_neut" and rng.bernoulli(0.45) else "F")
        return ""

    def _apply_inflection_marker(
        self,
        cur: list[Syllable],
        af: AffixForm | None,
        label: str,
        state: dict[str, Any],
        is_verb: bool = False,
    ) -> list[Syllable]:
        """
        Unified inflection applicator supporting:
          - Pure concatenative prefixing/suffixing (`concat`)
          - Sub-syllabic single-consonant coda endings (`coda_c`: ZERO added syllables on open stems)
          - Thematic-vowel-replacing endings (`replace_vowel`: keeps word length constant)
          - Internal stem mutations (`ablaut`, `umlaut`, `consonant_gradation`, `initial_mutation`,
            `vowel_length`, `tone_shift`, `subtractive`, `broken_plural`) — plus optional secondary ending!
          - Free analytic particles (`particle_pre`, `particle_post`)
        """
        if not af or af.position == "zero" or af.mode == "zero":
            return cur
        pt = self.phonotactics

        if af.position == "particle_pre":
            state["pre_particles"].append((af.ortho, af.ipa, label))
            return cur
        if af.position == "particle_post":
            state["post_particles"].append((af.ortho, af.ipa, label))
            return cur

        # True Post-Onset Infixation (Tagalog s<um>ulat, b<in>asa; Leipzig Rule 4C: <>!)
        if af.position == "infix" or af.mode == "infix":
            new_cur, inf_seg, ok = pt.apply_infix(cur, af.syllables)
            if ok:
                if not state["seg_pre"] and not state["seg_post"] and not state["seg_muts"]:
                    state["seg_stem"] = inf_seg
                else:
                    state["seg_stem"] = f"{state['seg_stem']}<{af.ortho.strip('<>')}>"
                state.setdefault("gloss_infixes", []).append(label)
                return new_cur
            return cur

        # Simultaneous Circumfixation (German ge-mach-t, Indonesian ke-raja-an; Leipzig Rule 4B!)
        if af.position == "circumfix" or af.mode == "circumfix":
            new_cur, pre_o, suf_o, ok = pt.apply_circumfix(
                cur,
                af.prefix_syllables,
                af.syllables,
                suf_mode=af.secondary_mode or "concat",
                suf_param=af.secondary_param,
            )
            if ok:
                if pre_o:
                    state["seg_pre"].insert(0, pre_o)
                    state["gloss_pre"].insert(0, label)
                if suf_o:
                    state["seg_post"].append(suf_o)
                    state["gloss_post"].append(label)
                return new_cur
            return cur

        # Partial Reduplication (Tagalog ba~basa, Greek le~loipa, Ilokano kal~kalding, Chamorro tara~ra; Leipzig Rule 4E: ~!)
        if af.position == "reduplication" or af.mode == "partial_reduplication":
            new_cur, red_o, side, ok = pt.apply_partial_reduplication(
                cur, pattern=af.mutation_param or "cv_pre", fixed_v=af.secondary_param
            )
            if ok:
                if side == "suf":
                    state["seg_stem"] = f"{state['seg_stem']}~{red_o}"
                    state.setdefault("gloss_redup_post", []).append(label)
                else:
                    state["seg_stem"] = f"{red_o}~{state['seg_stem']}"
                    state.setdefault("gloss_redup_pre", []).append(label)
                return new_cur
            return cur

        def _apply_segmental_ending(
            syls: list[Syllable],
            end_mode: str,
            end_param: str,
            end_syls: list[Syllable],
            end_pos: str,
            add_gloss: bool,
        ) -> list[Syllable]:
            if end_mode == "coda_c" and end_param:
                new_syls, seg_c = pt.attach_coda_consonant(syls, end_param)
                state["seg_post"].append(seg_c)
                if add_gloss:
                    state["gloss_post"].append(label)
                return new_syls
            if end_mode == "replace_vowel" and end_syls and not state["seg_post"]:
                new_syls, disp_stem, seg_a = pt.attach_replacing_suffix(syls, end_syls)
                if not state["seg_pre"] and not state["seg_muts"]:
                    state["seg_stem"] = disp_stem
                state["seg_post"].append(seg_a)
                if add_gloss:
                    state["gloss_post"].append(label)
                return new_syls
            if not end_syls:
                return syls
            if end_pos == "prefix":
                new_syls = pt.join_morphemes(end_syls, syls)
                o_p, _ = pt.render_word(end_syls)
                if is_verb:
                    state["seg_pre"].insert(0, o_p)
                    if add_gloss:
                        state["gloss_pre"].insert(0, label)
                else:
                    state["seg_pre"].append(o_p)
                    if add_gloss:
                        state["gloss_pre"].append(label)
                return new_syls
            # Default concatenative suffix with vowel harmony segmentation
            h_aff = [s.copy() for s in end_syls]
            if pt.resolved_config.vowel_harmony != "none":
                hc = pt.determine_harmony_class(syls)
                if hc:
                    for s in h_aff:
                        s.nucleus = pt.harmonize_nucleus(s.nucleus, hc)
            o_a, _ = pt.render_word(h_aff)
            new_syls = pt.join_morphemes(syls, end_syls)
            state["seg_post"].append(o_a)
            if add_gloss:
                state["gloss_post"].append(label)
            return new_syls

        # Non-concatenative / internal stem mutation modes!
        mut_tags = {
            "ablaut": "ABL",
            "umlaut": "UML",
            "consonant_gradation": "GRD",
            "initial_mutation": "MUT",
            "vowel_length": "LEN",
            "tone_shift": "TONE",
            "subtractive": "SUB",
            "broken_plural": "BRK",
        }
        if af.position == "mutation" or af.mode in mut_tags:
            changed = False
            new_cur = cur
            if af.mode == "ablaut":
                new_cur, changed = pt.apply_ablaut(cur, grade=af.mutation_param or "1")
            elif af.mode == "umlaut":
                new_cur, changed = pt.apply_umlaut(cur)
            elif af.mode == "consonant_gradation":
                new_cur, changed = pt.apply_consonant_gradation(cur, direction=af.mutation_param or "weaken")
            elif af.mode == "initial_mutation":
                new_cur, changed = pt.apply_initial_mutation(cur, mutation_type=af.mutation_param or "lenite")
            elif af.mode == "vowel_length":
                new_cur, changed = pt.apply_vowel_length_shift(cur, direction=af.mutation_param or "lengthen")
            elif af.mode == "tone_shift":
                new_cur, changed = pt.apply_tone_shift(cur, target_tone=af.mutation_param)
            elif af.mode == "subtractive":
                new_cur, changed = pt.apply_subtractive(cur)
            elif af.mode == "broken_plural":
                pat_key = af.mutation_param or "broken_plural"
                if pat_key in self.templatic_patterns and len(cur) >= 1:
                    skel = pt.extract_consonant_skeleton(cur)
                    cand = self.instantiate_template(skel, pat_key)
                    if cand:
                        new_cur = cand
                        changed = True

            if changed:
                cur = new_cur
                tag = mut_tags.get(af.mode, "MUT")
                if af.mode == "initial_mutation":
                    state["seg_pre_mut"].append(tag)
                else:
                    state["seg_muts"].append(tag)
                # If paired with a compact secondary ending (e.g. German umlaut+-er or Ablaut+-s!), apply it too!
                if af.secondary_mode:
                    cur = _apply_segmental_ending(
                        cur, af.secondary_mode, af.secondary_param, af.syllables, "suffix", add_gloss=False
                    )
                state["gloss_muts"].append(label)
                return cur

            # Mutation couldn't alter this specific stem (e.g., subtractive on tiny open monosyllable):
            # Apply secondary ending or compact fallback syllable gracefully so the cell stays marked!
            if af.secondary_mode:
                return _apply_segmental_ending(
                    cur, af.secondary_mode, af.secondary_param, af.syllables, "suffix", add_gloss=True
                )
            if af.syllables:
                return _apply_segmental_ending(cur, "replace_vowel", "", af.syllables, "suffix", add_gloss=True)
            return cur

        # Standard / compact segmental affix (concat, coda_c, replace_vowel)
        return _apply_segmental_ending(cur, af.mode, af.mutation_param, af.syllables, af.position, add_gloss=True)

    def _finalize_inflection(
        self,
        cur: list[Syllable],
        gloss: str,
        state: dict[str, Any],
    ) -> dict[str, Any]:
        word_ortho, word_ipa = self.phonotactics.render_word(cur)
        core_seg = state["seg_stem"]
        if state["seg_pre_mut"]:
            core_seg = "~".join(state["seg_pre_mut"]) + "~" + core_seg
        if state["seg_muts"]:
            core_seg = core_seg + "~" + "~".join(state["seg_muts"])
        seg_word = "-".join([*state["seg_pre"], core_seg, *state["seg_post"]])

        core_gloss = gloss
        if state.get("gloss_infixes"):
            # Official Leipzig Glossing Rule 4C: angle brackets `<...>` for infixes!
            core_gloss = core_gloss + "".join(f"<{g}>" for g in state["gloss_infixes"])
        if state.get("gloss_redup_pre"):
            # Official Leipzig Glossing Rule 4E: tilde `~` for reduplication!
            core_gloss = "~".join(state["gloss_redup_pre"]) + "~" + core_gloss
        if state.get("gloss_redup_post"):
            core_gloss = core_gloss + "~" + "~".join(state["gloss_redup_post"])
        if state["gloss_muts"]:
            # Official Leipzig Glossing Rule 4D: backslash `\` for non-linear stem modification!
            core_gloss = core_gloss + "\\" + "\\".join(state["gloss_muts"])
        gloss_word = "-".join([*state["gloss_pre"], core_gloss, *state["gloss_post"]])

        pre_p = state["pre_particles"]
        post_p = state["post_particles"]
        full_ortho_parts = [p[0] for p in pre_p] + [word_ortho] + [p[0] for p in post_p]
        full_ipa_parts = [p[1].strip("/") for p in pre_p] + [word_ipa.strip("/")] + [p[1].strip("/") for p in post_p]
        full_seg_parts = [p[0] for p in pre_p] + [seg_word] + [p[0] for p in post_p]
        full_gloss_parts = [p[2] for p in pre_p] + [gloss_word] + [p[2] for p in post_p]

        full_ipa = "/" + " ".join(full_ipa_parts) + "/"
        return {
            "ortho": " ".join(full_ortho_parts),
            "ipa": full_ipa,
            "phonetic_ipa": self.phonotactics.apply_allophony_to_ipa_phrase(full_ipa),
            "segmented": " ".join(full_seg_parts),
            "gloss": " ".join(full_gloss_parts),
        }

    def inflect_noun(
        self,
        stem: list[Syllable],
        gloss: str,
        case: str = "NOM",
        number: str = "SG",
        definite: bool = False,
        decl_class: int = 1,
        gender: str = "",
        possessor: str = "",
        skip_article: bool = False,
        is_modifier: bool = False,
    ) -> dict[str, Any]:
        """
        Inflect a noun (or agreeing modifier: adjective/demonstrative/numeral) for Gender/Class,
        Number, Case, Definiteness, and Head-Marked Possession, blending compact affixes with
        stem modifications, phonologically conditioned V/C allomorphy, and irregular plurals.
        """
        eff_num = number if number in self.numbers else (self.numbers[0] if self.numbers else "SG")

        # Suppletive / irregular plural stem check (e.g. person->people, child->children!)
        used_irreg_pl = False
        base_stem = stem
        if not is_modifier and eff_num == "PL" and gloss in self.irregular_plurals:
            base_stem = self.irregular_plurals[gloss]
            used_irreg_pl = True

        cur = [s.copy() for s in base_stem]
        stem_ortho, _ = self.phonotactics.render_word(base_stem)
        state: dict[str, Any] = {
            "seg_stem": stem_ortho,
            "pre_particles": [],
            "post_particles": [],
            "seg_pre": [],
            "seg_post": [],
            "seg_pre_mut": [],
            "seg_muts": [],
            "gloss_pre": [],
            "gloss_post": [],
            "gloss_muts": ["PL"] if used_irreg_pl else [],
        }

        # Map requested canonical case to this language's actual case inventory
        eff_case = case
        if eff_case not in self.cases and self.cases:
            fallback = {
                "NOM": self.cases[0],
                "ABS": self.cases[0],
                "ACC": self.cases[1] if len(self.cases) > 1 else self.cases[0],
                "ERG": self.cases[1] if len(self.cases) > 1 else self.cases[0],
            }
            eff_case = fallback.get(case, self.cases[0])

        stem_is_open = bool(cur and not cur[-1].coda)

        # Gender / Noun Class agreement:
        #   - Bantu 6-class prefix on both nouns AND agreeing modifiers
        #   - Sex/animacy gender marker on agreeing modifiers (singular & plural adjectives/demonstratives!)
        if gender and gender in self.gender_markers:
            if self.resolved_config.gender_system == "noun_classes_6":
                cur = self._apply_inflection_marker(cur, self.gender_markers[gender], gender, state)
            elif is_modifier and self.resolved_config.gender_system != "none":
                # Keep unmarked default gender (first gender e.g. M/ANIM) clean when non-fusional, mark contrasting genders!
                if gender != self.genders[0] or self.resolved_config.morph_type == "fusional":
                    cur = self._apply_inflection_marker(cur, self.gender_markers[gender], gender, state)

        # Fusional portmanteau Case × Number paradigm vs Agglutinative/Templatic/Analytic
        # (including gender-conditioned case variants & Neuter NOM=ACC syncretism!)
        g_ovr = self.gender_case_overrides.get((gender, eff_num, eff_case)) if (gender and not is_modifier) else None
        if self.resolved_config.morph_type == "fusional" and self.cases and decl_class in self.fusional_noun_paradigms:
            lookup_num = self.numbers[0] if used_irreg_pl else eff_num
            # Indo-European Neuter / Inanimate NOM=ACC syncretism
            if not is_modifier and gender in ("N", "INAN") and eff_case == "ACC" and "NOM" in self.cases:
                af = self.fusional_noun_paradigms[decl_class].get((lookup_num, "NOM"))
            elif g_ovr is not None and not used_irreg_pl:
                af = g_ovr
            else:
                af = self.fusional_noun_paradigms[decl_class].get((lookup_num, eff_case))
            if af:
                lbl = eff_case if used_irreg_pl else (f"{eff_case}.{eff_num}" if len(self.numbers) > 1 else eff_case)
                cur = self._apply_inflection_marker(cur, af, lbl, state)
        else:
            # Number marker (closer to stem than Case, Greenberg Universal 39!)
            if not used_irreg_pl and eff_num != "SG" and eff_num in self.number_affixes:
                num_af = self.open_stem_allomorphs.get(f"NUM:{eff_num}", self.number_affixes[eff_num]) if stem_is_open else self.number_affixes[eff_num]
                cur = self._apply_inflection_marker(cur, num_af, eff_num, state)
            # Case marker (with optional gender-conditioned override OR V-stem vs C-stem allomorphy!)
            if g_ovr is not None:
                cur = self._apply_inflection_marker(cur, g_ovr, eff_case, state)
            elif eff_case in self.case_affixes:
                cur_open = bool(cur and not cur[-1].coda)
                cs_af = self.open_stem_allomorphs.get(f"CASE:{eff_case}", self.case_affixes[eff_case]) if cur_open else self.case_affixes[eff_case]
                cur = self._apply_inflection_marker(cur, cs_af, eff_case, state)

        # Head-marked possessive affix (e.g. house-1SG.POSS "my house")
        if possessor:
            p_norm = self.normalize_person(possessor)
            if p_norm in self.possessive_affixes:
                cur = self._apply_inflection_marker(cur, self.possessive_affixes[p_norm], f"{p_norm}.POSS", state)

        # Definiteness (bound affixal definites attach directly here; standalone articles may be placed at NP edge when skip_article=True)
        if not skip_article and definite and self.definite_marker:
            def_af = self.get_definite_article(gender=gender, number=eff_num, case=eff_case)
            if def_af:
                lbl = "DEF"
                if self.resolved_config.article_agreement != "invariant":
                    parts_l = ["DEF"]
                    if gender and "gender" in self.resolved_config.article_agreement:
                        parts_l.append(gender)
                    if eff_num != "SG" and "number" in self.resolved_config.article_agreement:
                        parts_l.append(eff_num)
                    if "case" in self.resolved_config.article_agreement and self.cases:
                        parts_l.append(eff_case)
                    lbl = ".".join(parts_l)
                cur = self._apply_inflection_marker(cur, def_af, lbl, state)

        return self._finalize_inflection(cur, gloss, state)

    def inflect_verb(
        self,
        stem: list[Syllable],
        gloss: str,
        subject: str = "3SG",
        obj: str = "",
        tense: str = "PRS",
        aspect: str = "PFV",
        mood: str = "IND",
        evidential: str = "",
        voice: str = "ACT",
        conj_class: int = 1,
        negated_affix: AffixForm | None = None,
        question_affix: AffixForm | None = None,
        subject_gender: str = "",
    ) -> dict[str, Any]:
        """
        Inflect a verb obeying Bybee's (1985) Semantic Relevance Hierarchy:
          ROOT + VALENCY/VOICE + ASPECT + TENSE + MOOD + EVIDENTIAL + OBJECT + SUBJECT (+ GENDER/CLASS)
        with support for internal stem ablaut, vocalic transfixes, consonant mutation,
        suprasegmentals, thematic vowel replacement, compact affixes, and verbal gender agreement.
        """
        eff_g = subject_gender or (subject.split(".", 1)[1] if subject.startswith("3SG.") else "")
        eff_subj = self.normalize_person(subject, gender=eff_g)
        if (not eff_g or eff_g not in self.verb_gender_affixes) and eff_subj.startswith("3SG."):
            eff_g = eff_subj.split(".", 1)[1]
        eff_obj = self.normalize_person(obj) if obj else ""

        # Suppletive irregular stem check (Bybee 1985 frequency-driven irregularity — including present-tense "be" am/is/are!)
        base_stem = stem
        if gloss in self.irregular_verbs:
            irreg_tbl = self.irregular_verbs[gloss]
            prs_key = f"PRS.{eff_subj}"
            base_3sg = "PRS.3SG" if eff_subj.startswith("3SG") else ""
            if tense in ("PRS", "NPST", "NFUT") and prs_key in irreg_tbl:
                base_stem = irreg_tbl[prs_key]
            elif tense in ("PRS", "NPST", "NFUT") and base_3sg and base_3sg in irreg_tbl:
                base_stem = irreg_tbl[base_3sg]
            elif tense in ("PRS", "NPST", "NFUT") and "PL" in eff_subj and "PRS.PL" in irreg_tbl:
                base_stem = irreg_tbl["PRS.PL"]
            elif tense in irreg_tbl:
                base_stem = irreg_tbl[tense]

        cur = [s.copy() for s in base_stem]
        stem_ortho, _ = self.phonotactics.render_word(base_stem)
        state: dict[str, Any] = {
            "seg_stem": stem_ortho,
            "pre_particles": [],
            "post_particles": [],
            "seg_pre": [],
            "seg_post": [],
            "seg_pre_mut": [],
            "seg_muts": [],
            "gloss_pre": [],
            "gloss_post": [],
            "gloss_muts": [],
        }

        # Normalize requested TAME values to this language's actual categories
        eff_tense = tense if tense in self.tenses else (self.tenses[0] if self.tenses else "")
        if tense == "PST" and "REC.PST" in self.tenses:
            eff_tense = "REC.PST"
        elif tense == "PRS" and "NPST" in self.tenses:
            eff_tense = "NPST"
        elif tense == "PRS" and "NFUT" in self.tenses:
            eff_tense = "NFUT"
        elif tense == "PST" and "NFUT" in self.tenses:
            eff_tense = "NFUT"

        eff_aspect = aspect if aspect in self.aspects else ""
        eff_mood = mood if mood in self.moods else ""
        eff_evid = evidential if evidential in self.evidentials else (self.evidentials[0] if self.evidentials and evidential else "")
        eff_voice = voice if voice in self.voices else ""

        # 1. Valency / Voice (closest to verb root per Bybee 1985!)
        if eff_voice and eff_voice != "ACT" and eff_voice in self.voice_affixes:
            cur = self._apply_inflection_marker(cur, self.voice_affixes[eff_voice], eff_voice, state, is_verb=True)

        # 2. Aspect
        if eff_aspect and eff_aspect in self.aspect_affixes:
            cur = self._apply_inflection_marker(cur, self.aspect_affixes[eff_aspect], eff_aspect, state, is_verb=True)

        # 3. Tense × Person (portmanteau/ablaut-structured in fusional, separate in agglutinative/templatic/analytic)
        v_g_agr = self.resolved_config.verb_gender_agreement
        is_past_tense = eff_tense in ("PST", "REC.PST", "REM.PST") or (not self.tenses and tense == "PST")
        used_gendered_cell = False

        if (
            self.resolved_config.morph_type == "fusional"
            and self.resolved_config.verb_agreement != "none"
            and conj_class in self.fusional_verb_paradigms
            and (eff_tense or "PRS", eff_subj) in self.fusional_verb_paradigms[conj_class]
        ):
            t_key = eff_tense or "PRS"
            af = self.fusional_verb_paradigms[conj_class][(t_key, eff_subj)]
            cur = self._apply_inflection_marker(cur, af, f"{t_key}.{eff_subj}", state, is_verb=True)
            if eff_subj.startswith("3SG.") and v_g_agr in ("third_person", "past_only"):
                used_gendered_cell = True
            if eff_mood and eff_mood != "IND" and eff_mood in self.mood_affixes:
                cur = self._apply_inflection_marker(cur, self.mood_affixes[eff_mood], eff_mood, state, is_verb=True)
            if eff_evid and eff_evid in self.evidential_affixes:
                cur = self._apply_inflection_marker(cur, self.evidential_affixes[eff_evid], eff_evid, state, is_verb=True)
        else:
            if eff_tense and eff_tense in self.tense_affixes:
                cur = self._apply_inflection_marker(cur, self.tense_affixes[eff_tense], eff_tense, state, is_verb=True)
            if eff_mood and eff_mood != "IND" and eff_mood in self.mood_affixes:
                cur = self._apply_inflection_marker(cur, self.mood_affixes[eff_mood], eff_mood, state, is_verb=True)
            if eff_evid and eff_evid in self.evidential_affixes:
                cur = self._apply_inflection_marker(cur, self.evidential_affixes[eff_evid], eff_evid, state, is_verb=True)
            if self.resolved_config.verb_agreement == "polypersonal" and eff_obj and eff_obj in self.object_affixes:
                cur = self._apply_inflection_marker(cur, self.object_affixes[eff_obj], f"{eff_obj}.OBJ", state, is_verb=True)
            if self.resolved_config.verb_agreement in ("subject_only", "polypersonal") and eff_subj in self.subject_affixes:
                cur = self._apply_inflection_marker(cur, self.subject_affixes[eff_subj], eff_subj, state, is_verb=True)
                if eff_subj.startswith("3SG.") and v_g_agr == "third_person":
                    used_gendered_cell = True

        # 4. Verbal Gender / Noun-Class Agreement (Bantu class prefixes, Slavic past-only M/F/N, Semitic fallback!)
        if self.resolved_config.verb_agreement != "none" and eff_g and eff_g in self.verb_gender_affixes:
            if v_g_agr == "all_classes" and eff_subj.startswith("3"):
                cur = self._apply_inflection_marker(cur, self.verb_gender_affixes[eff_g], eff_g, state, is_verb=True)
            elif v_g_agr == "past_only" and is_past_tense and eff_subj.startswith("3SG") and not used_gendered_cell:
                cur = self._apply_inflection_marker(cur, self.verb_gender_affixes[eff_g], eff_g, state, is_verb=True)
            elif v_g_agr == "third_person" and eff_subj.startswith("3SG") and not used_gendered_cell and self.genders and eff_g != self.genders[0]:
                cur = self._apply_inflection_marker(cur, self.verb_gender_affixes[eff_g], eff_g, state, is_verb=True)

        # Optional verbal negation / polar question affixes
        if negated_affix:
            cur = self._apply_inflection_marker(cur, negated_affix, "NEG", state, is_verb=True)
        if question_affix:
            cur = self._apply_inflection_marker(cur, question_affix, "Q", state, is_verb=True)

        return self._finalize_inflection(cur, gloss, state)

    def to_summary_dict(self) -> dict[str, Any]:
        cfg = self.resolved_config
        mod_rate = float(cfg.stem_modification_rate) if cfg.stem_modification_rate != "auto" else 0.0
        muts = list(cfg.stem_mutations) if (isinstance(cfg.stem_mutations, list) and mod_rate > 0.0) else []
        return {
            "morph_type": cfg.morph_type,
            "inflection_strategy": cfg.inflection_strategy,
            "stem_modification_rate": mod_rate,
            "stem_mutations": muts,
            "stem_mutation_rules": [
                {"key": mk, **STEM_MUTATION_DESCRIPTIONS[mk]}
                for mk in muts
                if mk in STEM_MUTATION_DESCRIPTIONS
            ],
            "affix_position": cfg.affix_position,
            "locus_of_marking": cfg.locus_of_marking,
            "fusion_degree": cfg.fusion_degree,
            "alignment": cfg.alignment,
            "number_system": cfg.number_system,
            "numbers": self.numbers,
            "gender_system": cfg.gender_system,
            "genders": self.genders,
            "case_count": len(self.cases),
            "cases": [{"code": c, "name": CASE_FULL_NAMES.get(c, c), "marker": self.case_affixes[c].ortho if c in self.case_affixes else "Ø"} for c in self.cases],
            "definiteness": cfg.definiteness,
            "article_agreement": cfg.article_agreement,
            "stem_allomorphy": cfg.stem_allomorphy,
            "definite_marker": self.definite_marker.ortho if self.definite_marker else None,
            "definite_paradigm": {
                ".".join(p for p in k if p) or "BASE": (
                    ("-" + af.ortho if af.position == "suffix" else af.ortho + "-" if af.position == "prefix" else af.ortho)
                )
                for k, af in list(self.definite_paradigm.items())[:12]
            },
            "indefinite_marker": self.indefinite_marker.ortho if self.indefinite_marker else None,
            "declension_classes": cfg.declension_classes,
            "verb_agreement": cfg.verb_agreement,
            "gendered_pronouns": cfg.gendered_pronouns,
            "verb_gender_agreement": cfg.verb_gender_agreement,
            "syncretism_notes": list(self.syncretism_notes),
            "clusivity": cfg.clusivity,
            "tense_system": cfg.tense_system,
            "tenses": self.tenses,
            "aspect_system": cfg.aspect_system,
            "aspects": self.aspects,
            "mood_system": cfg.mood_system,
            "moods": self.moods,
            "evidentiality": cfg.evidentiality,
            "evidentials": self.evidentials,
            "voice_system": cfg.voice_system,
            "voices": self.voices,
            "valency_orientation": self.valency_orientation,
            "valency_operators": [
                {
                    "code": vc,
                    **VALENCY_OPERATOR_META[vc],
                    "marker": (
                        f"~{self.voice_affixes[vc].ortho}" if self.voice_affixes[vc].position == "mutation"
                        else ("-" + self.voice_affixes[vc].ortho if self.voice_affixes[vc].position == "suffix"
                              else (self.voice_affixes[vc].ortho + "-" if self.voice_affixes[vc].position == "prefix"
                                    else self.voice_affixes[vc].ortho))
                    ),
                    "mode": self.voice_affixes[vc].mode,
                }
                for vc in self.voices
                if vc != "ACT" and vc in VALENCY_OPERATOR_META and vc in self.voice_affixes
            ],
            "conjugation_classes": cfg.conjugation_classes,
            "irregular_core_verbs": sorted(self.irregular_verbs.keys()),
            "irregular_plurals": {k: self.phonotactics.render_word(v)[0] for k, v in self.irregular_plurals.items()},
            "suppletive_comparatives": {
                k: {deg: self.phonotactics.render_word(syls)[0] for deg, syls in dmap.items()}
                for k, dmap in self.suppletive_comparatives.items()
            },
            "word_formation_weights": {k: round(v, 3) for k, v in self.wf_weights.items()},
            "derivational_operators": [
                {
                    "key": k,
                    "gloss": gl,
                    "description": desc,
                    "pos_out": pout,
                    "forms": [
                        {
                            "ortho": (
                                af.ortho if af.position in ("infix", "circumfix", "reduplication", "mutation")
                                else ("-" + af.ortho if af.position == "suffix" else af.ortho + "-" if af.position == "prefix" else af.ortho)
                            ),
                            "ipa": af.ipa,
                            "position": af.position,
                        }
                        for af in self.derivational_affixes.get(k, [])
                    ],
                }
                for k, gl, desc, pout in DERIVATIONAL_OPERATORS
            ],
            "templatic_patterns": {
                k: {"notation": p.notation, "gloss": p.gloss}
                for k, p in self.templatic_patterns.items()
            },
        }


def _make_affix(
    pt: PhonotacticSystem,
    rng: SeededRNG,
    position: str,
    gloss: str,
    used_orthos: set[str],
    short: bool = True,
) -> AffixForm:
    if position == "zero":
        return AffixForm(syllables=[], position="zero", gloss=gloss, ortho="Ø", ipa="/Ø/", mode="zero")
    for _ in range(30):
        syls = pt.generate_affix(rng, short=short)
        o, ipa = pt.render_word(syls)
        sig = pt.harmony_signature(syls)
        if o and o not in used_orthos and sig not in used_orthos and len(o) <= (5 if short else 7):
            used_orthos.add(o)
            used_orthos.add(sig)
            return AffixForm(syllables=syls, position=position, gloss=gloss, ortho=o, ipa=ipa, mode="concat")
    syls = pt.generate_affix(rng, short=False)
    o, ipa = pt.render_word(syls)
    return AffixForm(syllables=syls, position=position, gloss=gloss, ortho=o, ipa=ipa, mode="concat")


def _make_compact_affix(
    pt: PhonotacticSystem,
    rng: SeededRNG,
    position: str,
    gloss: str,
    used_sigs: set[str],
    allow_coda_c: bool = True,
    prefer_thematic: bool = False,
    allow_replace_vowel: bool = True,
) -> AffixForm:
    """Create a Zipf-compact inflectional affix (-C coda, thematic-replacing -V/-VC, or crisp CV)."""
    if position == "zero":
        return AffixForm(syllables=[], position="zero", gloss=gloss, ortho="Ø", ipa="/Ø/", mode="zero")
    if position in ("particle_pre", "particle_post"):
        return _make_affix(pt, rng, position, gloss, used_sigs, short=True)

    for _ in range(36):
        syls, mode, param = pt.generate_compact_affix(
            rng, position=position, allow_coda_c=allow_coda_c, prefer_thematic=prefer_thematic
        )
        if mode == "replace_vowel" and not allow_replace_vowel:
            mode = "concat"
        if mode == "coda_c":
            o = pt.phonology.romanize_segment(param)
            ipa = f"/{param}/"
            sig = f"C:{param}"
        else:
            o, ipa = pt.render_word(syls)
            sig = f"S:{pt.harmony_signature(syls)}"
        if o and sig not in used_sigs and o not in used_sigs and len(o) <= 4:
            used_sigs.add(sig)
            used_sigs.add(o)
            return AffixForm(
                syllables=syls, position=position, gloss=gloss,
                ortho=o, ipa=ipa, mode=mode, mutation_param=param,
            )
    return _make_affix(pt, rng, position, gloss, used_sigs, short=True)


def _make_mutation_affix(
    pt: PhonotacticSystem,
    rng: SeededRNG,
    mode: str,
    param: str,
    gloss: str,
    sec_af: AffixForm | None = None,
) -> AffixForm:
    """Create a non-concatenative internal stem-mutation marker (optionally combined with a compact ending)."""
    labels = {
        "ablaut": f"~ABL{param or '1'}",
        "umlaut": "~UML",
        "consonant_gradation": "~GRD",
        "initial_mutation": "NAS~" if param == "nasalize" else "LEN~",
        "vowel_length": "~Vː" if param != "shorten" else "~V̆",
        "tone_shift": f"~T({param})" if param else "~TONE",
        "subtractive": "-Ø(trunc)",
        "broken_plural": (
            "C1uC2ūC3" if param == "broken_plural"
            else ("C1aC2āC3" if param == "broken_dual"
                  else ("C1uC2iC3" if param == "verb_pass"
                        else ("C1aC2C2aC3" if param == "verb_caus"
                              else ("taC1āC2aC3" if param == "verb_recp" else "C1aC2uC3"))))
        ),
    }
    base_o = labels.get(mode, "~MUT")
    if sec_af and sec_af.position != "zero" and sec_af.mode != "zero":
        combo_o = f"{base_o}+-{sec_af.ortho}"
        return AffixForm(
            syllables=list(sec_af.syllables),
            position="mutation",
            gloss=gloss,
            ortho=combo_o,
            ipa=f"/{combo_o}/",
            mode=mode,
            mutation_param=param,
            secondary_mode=sec_af.mode,
            secondary_param=sec_af.mutation_param,
        )
    # Pure zero-affix stem mutation + tiny silent fallback syllable ONLY if stem can't undergo mutation
    fb_syls = pt.generate_affix(rng, short=True)
    return AffixForm(
        syllables=fb_syls,
        position="mutation",
        gloss=gloss,
        ortho=base_o,
        ipa=f"/{base_o}/",
        mode=mode,
        mutation_param=param,
    )


def _make_infix_affix(
    pt: PhonotacticSystem,
    rng: SeededRNG,
    gloss: str,
    used_sigs: set[str],
) -> AffixForm:
    """Create a crisp VC post-onset infix (`<um>`, `<in>`, `<al>`, `<ar>` — Tagalog/Austronesian style!)."""
    sonorants = [c.ipa for c in pt.phonology.consonants if c.manner in ("nasal", "lateral", "trill", "tap") and c.ipa != "ŋ"]
    if not sonorants:
        sonorants = [c.ipa for c in pt.phonology.consonants if c.ipa != "ʔ" and c.laryngeal == "plain"]
    v_pool = [v.ipa for v in pt.phonology.vowels if v.ipa in ("u", "i", "a", "e", "o")] or pt.phonology.vowel_ipas
    tone = rng.choices(pt.tones, weights=pt.tone_weights, k=1)[0] if pt.tones else ""

    for _ in range(30):
        v = rng.choice(v_pool)
        c = rng.choice(sonorants)
        syl = Syllable(onset=[], nucleus=v, coda=[c], tone=tone)
        o_raw = pt.phonology.romanize_segment(v) + pt.phonology.romanize_segment(c)
        sig = f"INF:{o_raw}"
        if o_raw and sig not in used_sigs:
            used_sigs.add(sig)
            return AffixForm(
                syllables=[syl],
                position="infix",
                gloss=gloss,
                ortho=f"<{o_raw}>",
                ipa=f"/<{v}{c}>/",
                mode="infix",
                mutation_param=f"{v}{c}",
            )
    v, c = v_pool[0], sonorants[0]
    o_raw = pt.phonology.romanize_segment(v) + pt.phonology.romanize_segment(c)
    return AffixForm([Syllable([], v, [c], tone)], "infix", gloss, f"<{o_raw}>", f"/<{v}{c}>/", mode="infix")


def _make_circumfix_affix(
    pt: PhonotacticSystem,
    rng: SeededRNG,
    gloss: str,
    used_sigs: set[str],
    compact_suffix: bool = True,
) -> AffixForm:
    """Create a simultaneous circumfix (`ge-...-t`, `ke-...-an`, `me-...-e` — German/Indonesian/Georgian style!)."""
    # Crisp CV prefix half
    c_pool = [c.ipa for c in pt.phonology.consonants if c.ipa != "ʔ" and c.laryngeal == "plain" and c.secondary == "none"] or pt.phonology.consonant_ipas
    v_pool = pt.phonology.vowel_ipas
    tone = rng.choices(pt.tones, weights=pt.tone_weights, k=1)[0] if pt.tones else ""
    pre_syls = [Syllable(onset=[rng.choice(c_pool)], nucleus=rng.choice(v_pool), coda=[], tone=tone)]
    pre_o, pre_ipa = pt.render_word(pre_syls)

    # Compact suffix half (either -C coda like German ge-...-t or short VC/V like Indonesian ke-...-an)
    if compact_suffix and pt.resolved_config.coda_restriction != "none_open":
        suf_syls, suf_mode, suf_param = pt.generate_compact_affix(rng, position="suffix", allow_coda_c=True, prefer_thematic=False)
        if suf_mode == "coda_c":
            suf_o = pt.phonology.romanize_segment(suf_param)
            suf_ipa = suf_param
        else:
            suf_o, suf_ipa_raw = pt.render_word(suf_syls)
            suf_ipa = suf_ipa_raw.strip("/")
    else:
        suf_syls = pt.generate_affix(rng, short=True)
        suf_mode = "concat"
        suf_param = ""
        suf_o, suf_ipa_raw = pt.render_word(suf_syls)
        suf_ipa = suf_ipa_raw.strip("/")

    label_o = f"{pre_o}-...-{suf_o}"
    label_ipa = f"/{pre_ipa.strip('/')}-...-{suf_ipa}/"
    used_sigs.add(f"CIRC:{label_o}")
    return AffixForm(
        syllables=suf_syls,
        position="circumfix",
        gloss=gloss,
        ortho=label_o,
        ipa=label_ipa,
        mode="circumfix",
        secondary_mode=suf_mode,
        secondary_param=suf_param,
        prefix_syllables=pre_syls,
    )


def _make_redup_affix(
    pt: PhonotacticSystem,
    rng: SeededRNG,
    gloss: str,
    pattern: str = "cv_pre",
) -> AffixForm:
    """Create a partial-reduplication template marker (`C₁V~`, `C₁e~`, `C₁VC₂~`, `~VC` — Tagalog/Greek/Ilokano/Samoan)."""
    fv = ""
    if pattern == "cv_fixed_e":
        v_set = set(pt.phonology.vowel_ipas)
        fv = next((v for v in ("e", "i", "a", "ə") if v in v_set), pt.phonology.vowels[0].ipa)
        fv_o = pt.phonology.romanize_segment(fv)
        disp = f"C₁{fv_o}~"
    elif pattern == "cvc_pre":
        disp = "C₁VC₂~"
    elif pattern == "vc_suf":
        disp = "~VC"
    else:
        disp = "C₁V~"
    return AffixForm(
        syllables=[],
        position="reduplication",
        gloss=gloss,
        ortho=disp,
        ipa=f"/{disp}/",
        mode="partial_reduplication",
        mutation_param=pattern,
        secondary_param=fv,
    )


def _pick_affix_pos(affix_position: str, rng: SeededRNG, is_analytic: bool = False) -> str:
    if is_analytic:
        return "particle_pre" if affix_position in ("weakly_prefixing", "strongly_prefixing") else "particle_post"
    probs = {
        "strongly_suffixing": 0.94,
        "weakly_suffixing": 0.76,
        "mixed": 0.52,
        "weakly_prefixing": 0.25,
        "strongly_prefixing": 0.08,
    }
    return "suffix" if rng.bernoulli(probs.get(affix_position, 0.78)) else "prefix"


def generate_morphology(
    config: LanguageConfig,
    phonotactics: PhonotacticSystem,
    rng: SeededRNG,
    word_order_hint: str = "auto",
) -> MorphologySystem:
    """Build Layer 3 morphological system calibrated by WALS priors + Blake/Bybee/Corbett universals."""
    root_rng = rng
    rng = root_rng.fork("resolve")
    m = config.morphology.model_copy(deep=True)
    pt = phonotactics
    tone = pt.resolved_config.tone
    vh = pt.resolved_config.vowel_harmony

    # 1. Resolve Morphological Type (conditioned on Tone / Vowel Harmony!)
    if m.morph_type == "auto":
        if tone in ("contour", "three_level") and pt.resolved_config.syllable_complexity == "simple":
            m.morph_type = rng.weighted_choice({"isolating": 0.60, "fusional": 0.20, "agglutinative": 0.20})
        elif vh != "none":
            m.morph_type = rng.weighted_choice({"agglutinative": 0.50, "fusional": 0.32, "polysynthetic": 0.18})
        else:
            m.morph_type = rng.weighted_choice({
                "fusional": 0.36,
                "agglutinative": 0.28,
                "isolating": 0.18,
                "polysynthetic": 0.10,
                "templatic": 0.08,
            })

    # Resolve Inflection Strategy (Bickel & Nichols 2005/2007; WALS 20A/33A; Aronoff 1994)
    if m.inflection_strategy == "auto":
        if m.morph_type == "isolating":
            if tone != "none" and rng.bernoulli(0.28):
                m.inflection_strategy = "suprasegmental"
            else:
                m.inflection_strategy = "analytic"
        elif m.morph_type == "templatic":
            m.inflection_strategy = rng.weighted_choice({
                "internal_mutation": 0.72,
                "mixed_fusional": 0.28,
            })
        elif m.morph_type == "fusional":
            if tone != "none" and rng.bernoulli(0.24):
                m.inflection_strategy = "suprasegmental"
            else:
                m.inflection_strategy = rng.weighted_choice({
                    "mixed_fusional": 0.44,
                    "internal_mutation": 0.30,
                    "stem_replacing": 0.26,
                })
        elif m.morph_type == "agglutinative":
            m.inflection_strategy = rng.weighted_choice({
                "compact_affixal": 0.42,
                "stem_replacing": 0.34,
                "mixed_fusional": 0.24,
            })
        else:  # polysynthetic
            m.inflection_strategy = rng.weighted_choice({
                "compact_affixal": 0.65,
                "mixed_fusional": 0.35,
            })

    # Resolve Stem Modification Rate (0.0 = pure affixing/suffixing .. 1.0 = heavy internal syllable variation)
    if m.stem_modification_rate == "auto":
        m.stem_modification_rate = {
            "analytic": 0.0,
            "compact_affixal": 0.25,
            "stem_replacing": 0.40,
            "mixed_fusional": 0.55,
            "internal_mutation": 0.74,
            "suprasegmental": 0.72,
        }[m.inflection_strategy]
    else:
        m.stem_modification_rate = max(0.0, min(1.0, float(m.stem_modification_rate)))

    # Resolve Active Stem Mutations (conditioned on phonology inventory + inflection strategy!)
    if m.stem_mutations == "auto":
        has_len = bool(pt.phonology.long_vowels)
        has_tone = len(pt.tones) >= 2
        can_sub = pt.resolved_config.coda_restriction != "none_open"
        muts: list[str] = []
        if float(m.stem_modification_rate) <= 0.0:
            muts = []
        elif m.inflection_strategy == "analytic":
            if has_len and rng.bernoulli(0.25):
                muts.append("vowel_length_shift")
        elif m.inflection_strategy == "suprasegmental":
            if has_tone:
                muts.append("tone_shift")
            if has_len:
                muts.append("vowel_length_shift")
            if not muts:
                muts.extend(["ablaut", "thematic_replacement"])
            elif rng.bernoulli(0.50):
                muts.append("thematic_replacement")
        elif m.inflection_strategy == "internal_mutation":
            if m.morph_type == "templatic":
                muts.extend(["broken_plural", "ablaut", "thematic_replacement"])
            else:
                muts.extend(["umlaut", "ablaut", rng.choice(["initial_mutation", "consonant_gradation"])])
                if can_sub and rng.bernoulli(0.45):
                    muts.append("subtractive")
                muts.append("thematic_replacement")
        elif m.inflection_strategy == "mixed_fusional":
            muts.append("thematic_replacement")
            muts.append(rng.choice(["ablaut", "umlaut"]))
            if rng.bernoulli(0.70):
                muts.append(rng.choice(["consonant_gradation", "initial_mutation", "umlaut", "ablaut"]))
            if can_sub and rng.bernoulli(0.50):
                muts.append("subtractive")
            if has_len and rng.bernoulli(0.35):
                muts.append("vowel_length_shift")
            if rng.bernoulli(0.28):
                muts.append(rng.choice(["circumfix", "partial_reduplication"]))
        elif m.inflection_strategy == "stem_replacing":
            muts.append("thematic_replacement")
            if rng.bernoulli(0.82):
                muts.append(rng.choice(["consonant_gradation", "umlaut", "ablaut"]))
            if has_len and rng.bernoulli(0.45):
                muts.append("vowel_length_shift")
            if rng.bernoulli(0.24):
                muts.append(rng.choice(["circumfix", "partial_reduplication", "infix"]))
        else:  # compact_affixal
            muts.append("thematic_replacement")
            if rng.bernoulli(0.78):
                muts.append(rng.choice(["consonant_gradation", "ablaut", "vowel_length_shift" if has_len else "umlaut"]))
            if rng.bernoulli(0.32):
                muts.append(rng.choice(["infix", "circumfix", "partial_reduplication"]))
        seen_m: set[str] = set()
        m.stem_mutations = [x for x in muts if not (x in seen_m or seen_m.add(x))]
    elif float(m.stem_modification_rate) <= 0.0:
        m.stem_mutations = []

    # Affix Position (WALS 26A strongly favors suffixing globally, especially in OV languages!)
    if m.affix_position == "auto":
        if word_order_hint in ("SOV", "OVS", "OSV"):
            m.affix_position = rng.weighted_choice({
                "strongly_suffixing": 0.68,
                "weakly_suffixing": 0.20,
                "mixed": 0.09,
                "weakly_prefixing": 0.03,
            })
        elif word_order_hint in ("VSO", "VOS"):
            m.affix_position = rng.weighted_choice({
                "strongly_prefixing": 0.28,
                "weakly_prefixing": 0.34,
                "mixed": 0.24,
                "weakly_suffixing": 0.14,
            })
        else:
            # WALS 26A empirical global distribution!
            m.affix_position = rng.weighted_choice({
                "strongly_suffixing": 0.44,
                "weakly_suffixing": 0.22,
                "mixed": 0.16,
                "weakly_prefixing": 0.11,
                "strongly_prefixing": 0.07,
            })

    if m.locus_of_marking == "auto":
        m.locus_of_marking = {
            "isolating": "zero",
            "agglutinative": rng.weighted_choice({"dependent": 0.55, "double": 0.28, "head": 0.17}),
            "fusional": rng.weighted_choice({"dependent": 0.50, "double": 0.35, "head": 0.15}),
            "polysynthetic": rng.weighted_choice({"head": 0.72, "double": 0.28}),
            "templatic": rng.weighted_choice({"double": 0.55, "dependent": 0.30, "head": 0.15}),
        }[m.morph_type]

    if m.fusion_degree == "auto":
        m.fusion_degree = {
            "isolating": "analytic",
            "agglutinative": "concatenative",
            "fusional": "fusional_portmanteau",
            "polysynthetic": "concatenative",
            "templatic": "nonlinear_templatic",
        }[m.morph_type]

    # 2. Nominal Categories (Number, Gender, Alignment, Cases, Definiteness)
    if m.number_system == "auto":
        if m.morph_type == "isolating":
            m.number_system = rng.weighted_choice({"none": 0.55, "sg_pl": 0.45})
        else:
            m.number_system = rng.weighted_choice({
                "sg_pl": 0.66,
                "sg_du_pl": 0.18,
                "none": 0.08,
                "singulative_collective": 0.05,
                "sg_du_tr_pl": 0.03,
            })

    if m.gender_system == "auto":
        # WALS 30A: ~56% no gender, ~20% 2 genders, ~10% 3 genders, ~14% 4+/noun classes
        if m.morph_type == "isolating":
            m.gender_system = "none"
        else:
            m.gender_system = rng.weighted_choice({
                "none": 0.48,
                "masc_fem": 0.18,
                "masc_fem_neut": 0.12,
                "anim_inanim": 0.12,
                "human_anim_inanim": 0.06,
                "noun_classes_6": 0.04,
            })

    if m.alignment == "auto":
        # WALS 98A empirical distribution
        m.alignment = rng.weighted_choice({
            "nominative_accusative": 0.62,
            "ergative_absolutive": 0.22,
            "active_stative": 0.08,
            "tripartite": 0.04,
            "direct_inverse": 0.04,
        })

    if m.case_count == "auto":
        if m.cases != "auto":
            m.case_count = len(m.cases)
        elif m.morph_type == "isolating":
            m.case_count = 0
        elif m.locus_of_marking == "head":
            m.case_count = rng.weighted_choice({0: 0.45, 2: 0.25, 3: 0.15, 4: 0.15})
        elif m.morph_type == "agglutinative":
            m.case_count = rng.weighted_choice({0: 0.10, 4: 0.22, 6: 0.30, 8: 0.22, 10: 0.16})
        elif m.morph_type == "fusional":
            m.case_count = rng.weighted_choice({0: 0.15, 3: 0.22, 4: 0.25, 6: 0.28, 7: 0.10})
        elif m.morph_type == "templatic":
            m.case_count = rng.weighted_choice({0: 0.25, 3: 0.65, 4: 0.10})
        else:
            m.case_count = rng.weighted_choice({0: 0.35, 3: 0.30, 5: 0.35})

    if m.cases == "auto":
        cc = int(m.case_count)
        if cc <= 0:
            cases: list[str] = []
        else:
            # Core cases per Alignment (Blake 2001 + Comrie WALS 98A)
            core_by_align = {
                "nominative_accusative": ["NOM", "ACC"],
                "ergative_absolutive": ["ABS", "ERG"],
                "tripartite": ["INT", "ERG", "ACC"],
                "active_stative": ["AGT", "PAT"],
                "direct_inverse": ["DIR", "OBV"],
            }[m.alignment]
            if cc == 1:
                cases = [core_by_align[0], core_by_align[1]]
            else:
                cases = list(core_by_align[:cc])
                for periph in PERIPHERAL_CASE_HIERARCHY:
                    if len(cases) >= cc:
                        break
                    cases.append(periph)
        m.cases = cases
        m.case_count = len(cases)
    else:
        cases = list(m.cases)
        m.case_count = len(cases)

    if m.definiteness == "auto":
        # WALS Ch. 37A-38A: ~45% have NO definite article at all; the rest split across pre/post/prefix/suffix/def+indef!
        m.definiteness = rng.weighted_choice({
            "none": 0.45,
            "def_article": 0.16,
            "def_article_post": 0.07,
            "def_indef_articles": 0.12,
            "affixal_def_suffix": 0.12,
            "affixal_def_prefix": 0.08,
        })

    if m.article_agreement == "auto":
        if m.definiteness == "none":
            m.article_agreement = "invariant"
        elif m.gender_system != "none" and m.morph_type == "fusional":
            m.article_agreement = rng.weighted_choice({
                "gender_number": 0.45,
                "case_gender_number": 0.35,
                "number": 0.10,
                "invariant": 0.10,
            })
        elif m.gender_system != "none":
            m.article_agreement = rng.weighted_choice({
                "gender_number": 0.50,
                "number": 0.22,
                "invariant": 0.28,
            })
        elif m.number_system != "none":
            m.article_agreement = rng.weighted_choice({
                "number": 0.52,
                "invariant": 0.48,
            })
        else:
            m.article_agreement = "invariant"

    if m.stem_allomorphy == "auto":
        # Phonologically conditioned open-vs-closed stem allomorphy (Quenya -r/-i, Turkish -I/-yI):
        # common in agglutinative & fusional languages, absent in isolating!
        m.stem_allomorphy = m.morph_type in ("agglutinative", "fusional") and rng.bernoulli(0.55)

    if m.declension_classes == "auto":
        m.declension_classes = rng.choice([2, 3]) if (m.morph_type == "fusional" and len(cases) >= 2) else 1

    # 3. Verbal Categories (Bybee 1985; Dahl 1985; Aikhenvald 2004)
    if m.verb_agreement == "auto":
        if m.morph_type == "isolating":
            m.verb_agreement = "none"
        elif m.morph_type == "polysynthetic" or m.locus_of_marking == "head":
            m.verb_agreement = rng.weighted_choice({"polypersonal": 0.72, "subject_only": 0.28})
        else:
            m.verb_agreement = rng.weighted_choice({"subject_only": 0.62, "polypersonal": 0.22, "none": 0.16})

    if m.gendered_pronouns == "auto":
        # Siewierska (WALS 44A): ~75% of gendered languages (and ~15% of genderless like English!) distinguish 3SG.M/F(/N) pronouns
        if m.gender_system != "none":
            m.gendered_pronouns = rng.bernoulli(0.75)
        else:
            m.gendered_pronouns = rng.bernoulli(0.15)

    if m.verb_gender_agreement == "auto":
        if m.verb_agreement == "none" or m.gender_system == "none":
            m.verb_gender_agreement = "none"
        elif m.gender_system == "noun_classes_6":
            m.verb_gender_agreement = rng.weighted_choice({"all_classes": 0.78, "none": 0.22})
        elif m.morph_type == "templatic":
            m.verb_gender_agreement = rng.weighted_choice({"third_person": 0.72, "none": 0.28})
        elif m.morph_type == "fusional":
            m.verb_gender_agreement = rng.weighted_choice({
                "none": 0.48,
                "past_only": 0.28,
                "third_person": 0.18,
                "all_classes": 0.06,
            })
        else:
            m.verb_gender_agreement = rng.weighted_choice({
                "none": 0.60,
                "third_person": 0.20,
                "all_classes": 0.14,
                "past_only": 0.06,
            })
    elif m.verb_agreement == "none" or m.gender_system == "none":
        m.verb_gender_agreement = "none"

    if m.clusivity == "auto":
        # WALS 39A: ~35% of world languages distinguish 1PL inclusive vs exclusive!
        m.clusivity = rng.bernoulli(0.35)

    if m.tense_system == "auto":
        if m.morph_type == "isolating":
            m.tense_system = rng.weighted_choice({"none": 0.55, "past_nonpast": 0.25, "past_pres_fut": 0.20})
        else:
            m.tense_system = rng.weighted_choice({
                "past_pres_fut": 0.36,
                "past_nonpast": 0.28,
                "future_nonfuture": 0.14,
                "none": 0.12,
                "remoteness_past": 0.10,
            })

    if m.aspect_system == "auto":
        m.aspect_system = rng.weighted_choice({
            "pfv_ipfv": 0.42,
            "prog_perf": 0.24,
            "rich_aspect": 0.22,
            "none": 0.12,
        })

    if m.mood_system == "auto":
        m.mood_system = rng.weighted_choice({
            "ind_imp": 0.38,
            "ind_imp_sbjv": 0.34,
            "ind_imp_opt_cond": 0.28,
        })

    if m.evidentiality == "auto":
        # WALS 77A: ~55% none, ~25% 2-way, ~14% 3-way, ~6% 4-way
        m.evidentiality = rng.weighted_choice({
            "none": 0.54,
            "direct_indirect": 0.24,
            "three_way": 0.15,
            "four_way": 0.07,
        })

    if m.voice_system == "auto":
        if m.alignment == "ergative_absolutive":
            m.voice_system = rng.weighted_choice({"antipassive": 0.42, "rich_valency": 0.32, "passive_causative": 0.16, "active_only": 0.10})
        else:
            m.voice_system = rng.weighted_choice({"passive": 0.34, "passive_causative": 0.36, "rich_valency": 0.18, "active_only": 0.12})

    if m.conjugation_classes == "auto":
        m.conjugation_classes = rng.choice([2, 3]) if m.morph_type == "fusional" else 1

    if m.irregular_core_verbs == "auto":
        m.irregular_core_verbs = m.morph_type in ("fusional", "templatic") or rng.bernoulli(0.35)

    # Word-Formation strategy rates calibrated to morphological typology!
    defaults_wf = {
        "isolating":     {"derivation": 0.15, "compounding": 0.42, "colexification": 0.24, "reduplication": 0.10, "conversion": 0.09},
        "agglutinative": {"derivation": 0.56, "compounding": 0.20, "colexification": 0.12, "reduplication": 0.07, "conversion": 0.05},
        "fusional":      {"derivation": 0.54, "compounding": 0.18, "colexification": 0.14, "reduplication": 0.04, "conversion": 0.10},
        "polysynthetic": {"derivation": 0.58, "compounding": 0.22, "colexification": 0.10, "reduplication": 0.07, "conversion": 0.03},
        "templatic":     {"derivation": 0.64, "compounding": 0.12, "colexification": 0.14, "reduplication": 0.05, "conversion": 0.05},
    }[m.morph_type]

    if m.derivation_rate == "auto":
        m.derivation_rate = defaults_wf["derivation"]
    if m.compounding_rate == "auto":
        m.compounding_rate = defaults_wf["compounding"]
    if m.colexification_rate == "auto":
        m.colexification_rate = defaults_wf["colexification"]
    if m.reduplication_rate == "auto":
        m.reduplication_rate = defaults_wf["reduplication"]
    if m.conversion_rate == "auto":
        m.conversion_rate = defaults_wf["conversion"]

    wf_raw = {
        "derivation": float(m.derivation_rate),
        "compounding": float(m.compounding_rate),
        "colexification": float(m.colexification_rate),
        "reduplication": float(m.reduplication_rate),
        "conversion": float(m.conversion_rate),
    }
    wf_tot = sum(wf_raw.values()) or 1.0
    wf_weights = {k: v / wf_tot for k, v in wf_raw.items()}

    # -----------------------------------------------------------------------
    # 4. Instantiate Concrete Morphological Paradigms & Affix Inventories
    # -----------------------------------------------------------------------
    rng = root_rng.fork("build")
    numbers = {
        "none": ["SG"],
        "sg_pl": ["SG", "PL"],
        "sg_du_pl": ["SG", "DU", "PL"],
        "sg_du_tr_pl": ["SG", "DU", "TR", "PL"],
        "singulative_collective": ["SGV", "COLL"],
    }[m.number_system]

    genders = {
        "none": [],
        "masc_fem": ["M", "F"],
        "masc_fem_neut": ["M", "F", "N"],
        "anim_inanim": ["ANIM", "INAN"],
        "human_anim_inanim": ["HUM", "ANIM", "INAN"],
        "noun_classes_6": ["HUM", "ANIM", "PLANT", "TOOL", "PLACE", "ABSTR"],
    }[m.gender_system]

    tenses = {
        "none": [],
        "past_nonpast": ["NPST", "PST"],
        "future_nonfuture": ["NFUT", "FUT"],
        "past_pres_fut": ["PRS", "PST", "FUT"],
        "remoteness_past": ["PRS", "REC.PST", "REM.PST", "FUT"],
    }[m.tense_system]

    aspects = {
        "none": [],
        "pfv_ipfv": ["PFV", "IPFV"],
        "prog_perf": ["PROG", "PERF"],
        "rich_aspect": ["PFV", "IPFV", "PROG", "HAB", "PERF"],
    }[m.aspect_system]

    moods = {
        "ind_imp": ["IND", "IMP"],
        "ind_imp_sbjv": ["IND", "IMP", "SBJV"],
        "ind_imp_opt_cond": ["IND", "IMP", "OPT", "COND"],
    }[m.mood_system]

    evidentials = {
        "none": [],
        "direct_indirect": ["DIR", "IND.EV"],
        "three_way": ["VIS", "INFR", "REP"],
        "four_way": ["VIS", "NVIS", "INFR", "REP"],
    }[m.evidentiality]

    voices = {
        "active_only": ["ACT"],
        "passive": ["ACT", "PASS", "ANTICAUS", "RECP"],
        "antipassive": ["ACT", "ANTIP", "CAUS", "RECP"],
        "passive_causative": (
            ["ACT", "PASS", "CAUS", "APPL", "ANTICAUS", "RECP"]
            if (m.morph_type in ("agglutinative", "polysynthetic") or m.locus_of_marking in ("head", "double"))
            else ["ACT", "PASS", "CAUS", "ANTICAUS", "RECP"]
        ),
        "rich_valency": ["ACT", "PASS", "ANTIP", "CAUS", "APPL", "RECP", "ANTICAUS", "REFL"],
    }[m.voice_system]

    # Haspelmath (1993) Causative vs Anticausative orientation for inchoative/causative verb pairs
    if "CAUS" in voices and "ANTICAUS" in voices:
        valency_orientation = rng.weighted_choice({
            "causative_dominant": 0.42 if m.morph_type in ("agglutinative", "polysynthetic", "templatic") else 0.28,
            "anticausative_dominant": 0.40 if m.morph_type == "fusional" else 0.22,
            "mixed_equipollent": 0.36,
        })
    elif "CAUS" in voices:
        valency_orientation = "causative_dominant"
    elif "ANTICAUS" in voices:
        valency_orientation = "anticausative_dominant"
    else:
        valency_orientation = "mixed_equipollent"

    if m.gendered_pronouns:
        if m.gender_system == "masc_fem":
            p3_keys = ["3SG.M", "3SG.F"]
        elif m.gender_system in ("masc_fem_neut", "none"):
            p3_keys = ["3SG.M", "3SG.F", "3SG.N"]
        elif m.gender_system == "anim_inanim":
            p3_keys = ["3SG.ANIM", "3SG.INAN"]
        else:  # human_anim_inanim / noun_classes_6
            p3_keys = ["3SG.HUM", "3SG.ANIM", "3SG.INAN"]
    else:
        p3_keys = ["3SG"]

    persons = (
        ["1SG", "2SG", *p3_keys, "1PL.INCL", "1PL.EXCL", "2PL", "3PL"]
        if m.clusivity
        else ["1SG", "2SG", *p3_keys, "1PL", "2PL", "3PL"]
    )
    syncretism_notes: list[str] = []

    is_analytic = m.morph_type == "isolating" and m.inflection_strategy == "analytic"
    strat = m.inflection_strategy
    mod_rate = float(m.stem_modification_rate)
    mut_set = set(m.stem_mutations) if (isinstance(m.stem_mutations, list) and mod_rate > 0.0) else set()
    allow_replace = "thematic_replacement" in mut_set or strat in ("stem_replacing", "mixed_fusional", "internal_mutation")
    prefer_thematic = strat in ("stem_replacing", "mixed_fusional", "internal_mutation")

    used_nominal: set[str] = set()
    used_verbal: set[str] = set()
    used_deriv: set[str] = set()

    # Helper: pick next distinct tone for suprasegmental markers
    tone_pool = list(pt.tones) if len(pt.tones) >= 2 else []
    tone_cursor = 0

    def next_tone() -> str:
        nonlocal tone_cursor
        if not tone_pool:
            return ""
        t_val = tone_pool[tone_cursor % len(tone_pool)]
        tone_cursor += 1
        return t_val

    # -----------------------------------------------------------------------
    # 4a. Nominal Number & Case Inflection (blending suffixes & existing-syllable variation!)
    # -----------------------------------------------------------------------
    number_affixes: dict[str, AffixForm] = {}
    for idx, num in enumerate(numbers):
        if idx == 0 and m.number_system != "singulative_collective":
            number_affixes[num] = AffixForm([], "zero", num, "Ø", "/Ø/", mode="zero")
            continue

        # Decide whether this number uses internal syllable variation or a compact suffix/particle
        if "broken_plural" in mut_set and m.morph_type == "templatic" and num in ("PL", "DU", "COLL"):
            pat_k = "broken_dual" if num == "DU" else "broken_plural"
            number_affixes[num] = _make_mutation_affix(pt, rng, "broken_plural", pat_k, num)
        elif "partial_reduplication" in mut_set and num in ("PL", "COLL") and (is_analytic or mod_rate >= 0.35):
            r_pat = "cvc_pre" if (pt.resolved_config.coda_restriction != "none_open" and rng.bernoulli(0.40)) else ("vc_suf" if rng.bernoulli(0.25) else "cv_pre")
            number_affixes[num] = _make_redup_affix(pt, rng, num, pattern=r_pat)
        elif "infix" in mut_set and num in ("PL", "COLL") and mod_rate >= 0.50 and not is_analytic:
            number_affixes[num] = _make_infix_affix(pt, rng, num, used_nominal)
        elif "umlaut" in mut_set and num in ("PL", "COLL") and (strat in ("internal_mutation", "mixed_fusional") or mod_rate >= 0.45):
            number_affixes[num] = _make_mutation_affix(pt, rng, "umlaut", "", num)
        elif "tone_shift" in mut_set and tone_pool and (strat == "suprasegmental" or mod_rate >= 0.55):
            number_affixes[num] = _make_mutation_affix(pt, rng, "tone_shift", next_tone(), num)
        elif "vowel_length_shift" in mut_set and pt.phonology.long_vowels and (
            num == "DU" or (num == "PL" and (strat == "suprasegmental" or (is_analytic and mod_rate > 0.0)))
        ):
            number_affixes[num] = _make_mutation_affix(pt, rng, "vowel_length", "lengthen", num)
        elif is_analytic:
            pos = _pick_affix_pos(m.affix_position, rng, is_analytic=True)
            number_affixes[num] = _make_affix(pt, rng, pos, num, used_nominal, short=True)
        else:
            pos = _pick_affix_pos(m.affix_position, rng, is_analytic=False)
            number_affixes[num] = _make_compact_affix(
                pt, rng, pos, num, used_nominal,
                allow_coda_c=True, prefer_thematic=prefer_thematic, allow_replace_vowel=allow_replace,
            )

    # Case affixes (used by agglutinative, templatic, polysynthetic, and fallback)
    case_affixes: dict[str, AffixForm] = {}
    used_case_mut = False
    for idx, cs in enumerate(cases):
        if idx == 0 and m.morph_type not in ("fusional", "templatic"):
            # Nominative / Absolutive is universally zero-marked (Greenberg Universal 38!)
            case_affixes[cs] = AffixForm([], "zero", cs, "Ø", "/Ø/", mode="zero")
            continue

        # Semitic/Templatic: Classical Arabic-style ultra-short 1-vowel case endings (-u, -a, -i)!
        if m.morph_type == "templatic" and idx < 3:
            v_pool = pt.phonology.vowel_ipas
            v_c = v_pool[idx % len(v_pool)]
            syls_c = [Syllable(onset=[], nucleus=v_c, coda=[])]
            o_c, ipa_c = pt.render_word(syls_c)
            case_affixes[cs] = AffixForm(syls_c, "suffix", cs, o_c, ipa_c, mode="replace_vowel")
            continue

        # Selectively apply internal stem variation to 1–2 core oblique cases when mod_rate > 0!
        if cs in ("ACC", "ERG") and not used_case_mut and mod_rate >= 0.45 and "initial_mutation" in mut_set:
            case_affixes[cs] = _make_mutation_affix(pt, rng, "initial_mutation", "lenite", cs)
            used_case_mut = True
        elif cs == "GEN" and mod_rate >= 0.25 and "consonant_gradation" in mut_set:
            # Classic Finnish *kukka -> kukan* / *sota -> sodan*: weak consonant grade + crisp coda -n/-s (or pure gradation if high mod_rate)!
            if mod_rate >= 0.60:
                case_affixes[cs] = _make_mutation_affix(pt, rng, "consonant_gradation", "weaken", cs)
            else:
                sec = _make_compact_affix(pt, rng, "suffix", cs, used_nominal, allow_coda_c=True, prefer_thematic=True, allow_replace_vowel=allow_replace)
                case_affixes[cs] = _make_mutation_affix(pt, rng, "consonant_gradation", "weaken", cs, sec_af=sec)
            used_case_mut = True
        elif cs in ("GEN", "ACC", "ERG") and not used_case_mut and "tone_shift" in mut_set and tone_pool and mod_rate >= 0.50:
            case_affixes[cs] = _make_mutation_affix(pt, rng, "tone_shift", next_tone(), cs)
            used_case_mut = True
        elif cs == "DAT" and "subtractive" in mut_set and mod_rate >= 0.55:
            case_affixes[cs] = _make_mutation_affix(pt, rng, "subtractive", "", cs)
        else:
            pos = "suffix" if m.affix_position in ("strongly_suffixing", "weakly_suffixing", "mixed") else "prefix"
            case_affixes[cs] = _make_compact_affix(
                pt, rng, pos, cs, used_nominal,
                allow_coda_c=True, prefer_thematic=prefer_thematic, allow_replace_vowel=allow_replace,
            )

    # Fusional Noun Declension Classes (Case × Number portmanteaux blending stem mutations & compact suffixes!)
    fusional_noun_paradigms: dict[int, dict[tuple[str, str], AffixForm]] = {}
    if m.morph_type == "fusional" and cases:
        pos = "suffix" if m.affix_position != "strongly_prefixing" else "prefix"
        for dcls in range(1, int(m.declension_classes) + 1):
            cls_used: set[str] = set()
            table: dict[tuple[str, str], AffixForm] = {}
            for n_idx, num in enumerate(numbers):
                is_pl = n_idx > 0
                for c_idx, cs in enumerate(cases):
                    lbl = f"{cs}.{num}"
                    # 1. NOM.SG / ABS.SG: unmarked bare stem (or clean thematic ending on class 3)
                    if not is_pl and c_idx == 0 and (dcls <= 2 or rng.bernoulli(0.55)):
                        table[(num, cs)] = AffixForm([], "zero", lbl, "Ø", "/Ø/", mode="zero")
                        continue
                    # 2. NOM.PL: Sindarin/Germanic umlaut OR tone/length shift OR compact -C/-V suffix!
                    if is_pl and c_idx == 0:
                        if "umlaut" in mut_set and mod_rate >= 0.35:
                            table[(num, cs)] = _make_mutation_affix(pt, rng, "umlaut", "", lbl)
                            continue
                        if "tone_shift" in mut_set and tone_pool and mod_rate >= 0.45:
                            table[(num, cs)] = _make_mutation_affix(pt, rng, "tone_shift", next_tone(), lbl)
                            continue
                        if "vowel_length_shift" in mut_set and pt.phonology.long_vowels and mod_rate >= 0.45:
                            table[(num, cs)] = _make_mutation_affix(pt, rng, "vowel_length", "lengthen", lbl)
                            continue
                    # 3. ACC.SG / ERG.SG: Celtic initial lenition OR gradation OR compact suffix!
                    if not is_pl and c_idx == 1:
                        if "initial_mutation" in mut_set and mod_rate >= 0.45:
                            table[(num, cs)] = _make_mutation_affix(pt, rng, "initial_mutation", "lenite", lbl)
                            continue
                        if "consonant_gradation" in mut_set and mod_rate >= 0.45:
                            table[(num, cs)] = _make_mutation_affix(pt, rng, "consonant_gradation", "weaken", lbl)
                            continue
                    # 4. GEN.SG: Gradation/length or compact -s/-r/-is suffix
                    if not is_pl and cs == "GEN":
                        if "consonant_gradation" in mut_set and mod_rate >= 0.30 and dcls != 2:
                            sec = _make_compact_affix(pt, rng, pos, lbl, cls_used, allow_coda_c=True, prefer_thematic=True, allow_replace_vowel=allow_replace)
                            table[(num, cs)] = _make_mutation_affix(pt, rng, "consonant_gradation", "weaken", lbl, sec_af=sec)
                            continue
                        if "vowel_length_shift" in mut_set and pt.phonology.long_vowels and mod_rate >= 0.60:
                            table[(num, cs)] = _make_mutation_affix(pt, rng, "vowel_length", "lengthen", lbl)
                            continue
                    # 5. GEN.PL (Russian *kníga -> kníg* subtractive!)
                    if is_pl and cs == "GEN" and "subtractive" in mut_set and mod_rate >= 0.35 and dcls != 2:
                        table[(num, cs)] = _make_mutation_affix(pt, rng, "subtractive", "", lbl)
                        continue
                    # 6. Other Plural oblique cells: optionally pair umlaut/initial_mutation with compact coda/ending (German *Männern* / Sindarin style!)
                    if is_pl and "umlaut" in mut_set and mod_rate >= 0.50 and c_idx in (1, 2):
                        sec = _make_compact_affix(pt, rng, pos, lbl, cls_used, allow_coda_c=True, prefer_thematic=False, allow_replace_vowel=False)
                        table[(num, cs)] = _make_mutation_affix(pt, rng, "umlaut", "", lbl, sec_af=sec)
                        continue
                    if is_pl and "initial_mutation" in mut_set and mod_rate >= 0.60 and c_idx == 1:
                        sec = _make_compact_affix(pt, rng, pos, lbl, cls_used, allow_coda_c=True, prefer_thematic=True, allow_replace_vowel=allow_replace)
                        table[(num, cs)] = _make_mutation_affix(pt, rng, "initial_mutation", "lenite", lbl, sec_af=sec)
                        continue

                    # Default: crisp thematic-vowel-replacing or single-coda suffix (keeps words compact!)
                    cand_af = _make_compact_affix(
                        pt, rng, pos, lbl, cls_used,
                        allow_coda_c=True, prefer_thematic=prefer_thematic, allow_replace_vowel=allow_replace,
                    )
                    # Avoid accidental SG/PL coda syncretism (e.g. -s vs -is on an -i stem!)
                    if is_pl and (numbers[0], cs) in table:
                        sg_af = table[(numbers[0], cs)]
                        sg_tail = sg_af.mutation_param if sg_af.mode == "coda_c" else (sg_af.syllables[-1].coda[-1] if sg_af.syllables and sg_af.syllables[-1].coda else "")
                        pl_tail = cand_af.mutation_param if cand_af.mode == "coda_c" else (cand_af.syllables[-1].coda[-1] if cand_af.syllables and cand_af.syllables[-1].coda else "")
                        if sg_tail and sg_tail == pl_tail and (sg_af.mode == "coda_c" or cand_af.mode == "coda_c"):
                            cand_af = _make_compact_affix(
                                pt, rng, pos, lbl, cls_used,
                                allow_coda_c=False, prefer_thematic=prefer_thematic, allow_replace_vowel=allow_replace,
                            )
                    table[(num, cs)] = cand_af

            # Organic Fusional Case Syncretism (Baerman, Brown & Corbett 2005):
            # Real declensions deliberately collapse specific plural/oblique cells (Latin -īs DAT=ABL, NOM.PL=ACC.PL)!
            if len(numbers) > 1 and len(cases) >= 3:
                pl_num = numbers[-1]
                if "NOM" in cases and "ACC" in cases and (pl_num, "NOM") in table and (pl_num, "ACC") in table:
                    if dcls >= 2 or rng.bernoulli(0.55):
                        table[(pl_num, "ACC")] = table[(pl_num, "NOM")]
                        if dcls == 1:
                            syncretism_notes.append(f"Plural NOM = ACC syncretism ({pl_num})")
                if "DAT" in cases and (pl_num, "DAT") in table:
                    for paired in ("ABL", "INS", "LOC"):
                        if paired in cases and (pl_num, paired) in table and rng.bernoulli(0.60):
                            table[(pl_num, paired)] = table[(pl_num, "DAT")]
                            if dcls == 1:
                                syncretism_notes.append(f"Plural DAT = {paired} syncretism (Latin -īs pattern)")
                            break
            fusional_noun_paradigms[dcls] = table

    # Gender / Noun Class markers
    gender_markers: dict[str, AffixForm] = {}
    if m.gender_system == "noun_classes_6":
        for g in genders:
            gender_markers[g] = _make_compact_affix(pt, rng, "prefix", g, used_nominal, allow_coda_c=False)
    elif genders:
        g_pos = "suffix" if m.affix_position != "strongly_prefixing" else "prefix"
        for g in genders:
            gender_markers[g] = _make_compact_affix(pt, rng, g_pos, g, used_nominal, allow_coda_c=True, prefer_thematic=True, allow_replace_vowel=allow_replace)

    # Gender-Conditioned Case Declension Overrides & Neuter Syncretism (Baerman et al. 2005)
    # Gender varies selected oblique cases (e.g. F GEN/DAT) while other cases & plural stay identical across genders!
    gender_case_overrides: dict[tuple[str, str, str], AffixForm] = {}
    if genders and cases:
        if m.morph_type == "fusional" and any(g in ("N", "INAN") for g in genders) and "NOM" in cases and "ACC" in cases:
            syncretism_notes.append("Neuter/Inanimate NOM = ACC syncretism across SG & PL (IE pattern)")
        if m.morph_type == "fusional" or (m.morph_type in ("agglutinative", "templatic") and rng.bernoulli(0.55)):
            g_pos = "suffix" if m.affix_position != "strongly_prefixing" else "prefix"
            sg_num = numbers[0]
            cand_obliques = [c for c in ("GEN", "DAT", "ACC", "LOC", "INS") if c in cases]
            # Preserve internal stem mutations (e.g. Celtic ACC initial lenition) by preferring non-mutation cells!
            if m.morph_type == "fusional" and 1 in fusional_noun_paradigms:
                non_mut = [c for c in cand_obliques if fusional_noun_paradigms[1].get((sg_num, c)) and fusional_noun_paradigms[1][(sg_num, c)].position != "mutation"]
                if non_mut:
                    cand_obliques = non_mut
            if cand_obliques:
                for g in genders[1:3]:  # Vary 1–2 non-default genders; remaining genders/cases stay identical!
                    g_used = set(used_nominal)
                    g_cases = [c for c in cand_obliques if not (g in ("N", "INAN") and c == "ACC")][:2]
                    for ci, cs in enumerate(g_cases):
                        # Classic Feminine GEN.SG = DAT.SG syncretism (Latin rosae / German der!)
                        if g == "F" and cs == "DAT" and (g, sg_num, "GEN") in gender_case_overrides and rng.bernoulli(0.55):
                            gender_case_overrides[(g, sg_num, cs)] = gender_case_overrides[(g, sg_num, "GEN")]
                            syncretism_notes.append("Feminine GEN.SG = DAT.SG syncretism (Latin/German pattern)")
                        else:
                            gender_case_overrides[(g, sg_num, cs)] = _make_compact_affix(
                                pt, rng, g_pos, f"{cs}.{g}", g_used,
                                allow_coda_c=True, prefer_thematic=True, allow_replace_vowel=allow_replace,
                            )

    # Definiteness (pre-article, post-article, prefixal, suffixal, def+indef, or none!)
    # + Etymologically cohesive agreeing article paradigms (e.g. le/la/les, der/die/das/den, -en/-et/-na!)
    definite_marker: AffixForm | None = None
    indefinite_marker: AffixForm | None = None
    definite_paradigm: dict[tuple[str, str, str], AffixForm] = {}
    indefinite_paradigm: dict[tuple[str, str], AffixForm] = {}

    def _derive_article_variant(base_af: AffixForm, pos: str, gloss_lbl: str, used_v: set[str]) -> AffixForm:
        """Vary an article's vowel/coda while keeping its etymological base consonant (le/la/les, der/die/das)."""
        v_pool = pt.phonology.vowel_ipas
        coda_pool = [c[0] for c in pt.valid_codas if len(c) == 1 and c[0] != "ʔ"]
        base_s = base_af.syllables[0] if base_af.syllables else Syllable(onset=[], nucleus=v_pool[0], coda=[])
        onset0 = list(base_s.onset)
        for _ in range(30):
            v_new = rng.choice(v_pool)
            c_new: list[str] = []
            if coda_pool and rng.bernoulli(0.45):
                c_new = [rng.choice(coda_pool)]
            cand_syls = [Syllable(onset=list(onset0), nucleus=v_new, coda=c_new, tone=base_s.tone)]
            o_v, ipa_v = pt.render_word(cand_syls)
            if o_v and o_v not in used_v and len(o_v) <= 4:
                used_v.add(o_v)
                mode_v = "replace_vowel" if (pos == "suffix" and not onset0 and allow_replace) else "concat"
                return AffixForm(cand_syls, pos, gloss_lbl, o_v, ipa_v, mode=mode_v)
        return _make_compact_affix(pt, rng, pos, gloss_lbl, used_v, allow_coda_c=(pos == "suffix"), allow_replace_vowel=allow_replace)

    def_pos: str | None = None
    if m.definiteness == "def_article":
        def_pos = "particle_pre"
    elif m.definiteness == "def_article_post":
        def_pos = "particle_post"
    elif m.definiteness == "def_indef_articles":
        def_pos = "particle_pre"
    elif m.definiteness == "affixal_def_prefix":
        def_pos = "prefix"
    elif m.definiteness == "affixal_def_suffix":
        def_pos = "suffix"
    elif m.definiteness == "affixal_def":
        def_pos = "prefix" if m.morph_type == "templatic" else _pick_affix_pos(m.affix_position, rng)

    if def_pos is not None:
        if def_pos in ("prefix", "suffix"):
            definite_marker = _make_compact_affix(pt, rng, def_pos, "DEF", used_nominal, allow_coda_c=(def_pos == "suffix"), allow_replace_vowel=allow_replace)
        else:
            definite_marker = _make_affix(pt, rng, def_pos, "DEF", used_nominal, short=True)

        # Build agreeing definite article paradigm if article_agreement != "invariant"!
        agr = m.article_agreement
        if agr != "invariant" and definite_marker:
            art_used: set[str] = {definite_marker.ortho}
            g_list = genders if ("gender" in agr and genders) else [""]
            n_list = numbers if ("number" in agr and len(numbers) > 1) else [""]
            c_list = cases[:4] if ("case" in agr and cases) else [""]
            for gi, g in enumerate(g_list):
                for ni, n in enumerate(n_list):
                    for ci, c in enumerate(c_list):
                        if gi == 0 and ni == 0 and ci == 0:
                            definite_paradigm[(g, n, c)] = definite_marker
                        else:
                            definite_paradigm[(g, n, c)] = _derive_article_variant(definite_marker, def_pos, "DEF", art_used)
            used_nominal.update(art_used)

    if m.definiteness == "def_indef_articles":
        indefinite_marker = _make_affix(pt, rng, "particle_pre", "INDF", used_nominal, short=True)
        if m.article_agreement != "invariant" and genders:
            ind_used: set[str] = set(used_nominal)
            c_list = cases[:3] if ("case" in m.article_agreement and cases) else [""]
            for gi, g in enumerate(genders):
                for ci, c in enumerate(c_list):
                    if gi == 0 and ci == 0:
                        indefinite_paradigm[(g, c)] = indefinite_marker
                    else:
                        indefinite_paradigm[(g, c)] = _derive_article_variant(indefinite_marker, "particle_pre", "INDF", ind_used)
            used_nominal.update(ind_used)

    # Phonologically conditioned Open-Stem vs Closed-Stem Allomorphs (Quenya -r/-i, Turkish -yI/-I!)
    open_stem_allomorphs: dict[str, AffixForm] = {}
    if m.stem_allomorphy and m.morph_type in ("agglutinative", "fusional") and pt.resolved_config.coda_restriction != "none_open":
        allo_used = set(used_nominal)
        for num in numbers[1:]:
            base_af = number_affixes.get(num)
            if base_af and base_af.position == "suffix" and base_af.mode != "coda_c":
                # Open-vowel stems get a crisp single-coda consonant plural (Quenya -r after V vs -i after C!)
                open_stem_allomorphs[f"NUM:{num}"] = _make_compact_affix(
                    pt, rng, "suffix", num, allo_used, allow_coda_c=True, prefer_thematic=False, allow_replace_vowel=False
                )
        for cs in cases[1:4]:
            base_af = case_affixes.get(cs)
            if base_af and base_af.position == "suffix" and base_af.mode == "concat":
                open_stem_allomorphs[f"CASE:{cs}"] = _make_compact_affix(
                    pt, rng, "suffix", cs, allo_used, allow_coda_c=True, prefer_thematic=True, allow_replace_vowel=allow_replace
                )

    # -----------------------------------------------------------------------
    # 4b. Verbal Voice, Aspect, Tense, Mood, Evidentiality & Person Agreement
    # -----------------------------------------------------------------------
    voice_affixes: dict[str, AffixForm] = {}
    for vc in voices:
        if vc == "ACT":
            voice_affixes[vc] = AffixForm([], "zero", vc, "Ø", "/Ø/", mode="zero")
        elif vc == "PASS" and m.morph_type == "templatic" and "broken_plural" in mut_set:
            voice_affixes[vc] = _make_mutation_affix(pt, rng, "broken_plural", "verb_pass", vc)
        elif vc == "CAUS" and m.morph_type == "templatic" and "broken_plural" in mut_set:
            voice_affixes[vc] = _make_mutation_affix(pt, rng, "broken_plural", "verb_caus", vc)
        elif vc == "RECP" and m.morph_type == "templatic" and "broken_plural" in mut_set:
            voice_affixes[vc] = _make_mutation_affix(pt, rng, "broken_plural", "verb_recp", vc)
        elif vc == "PASS" and "infix" in mut_set:
            # Tagalog / Austronesian <in> passive/patient-focus infix!
            voice_affixes[vc] = _make_infix_affix(pt, rng, vc, used_verbal)
        elif vc == "PASS" and "circumfix" in mut_set and rng.bernoulli(0.55):
            # German / Dutch ge-...-t passive participle circumfix!
            voice_affixes[vc] = _make_circumfix_affix(pt, rng, vc, used_verbal, compact_suffix=True)
        elif vc == "RECP" and "partial_reduplication" in mut_set and rng.bernoulli(0.55):
            # Austronesian / Oceanic partial reduplication reciprocal!
            voice_affixes[vc] = _make_redup_affix(pt, rng, vc, pattern="cv_pre")
        elif vc == "PASS" and "ablaut" in mut_set and mod_rate >= 0.45:
            voice_affixes[vc] = _make_mutation_affix(pt, rng, "ablaut", "3", vc)
        elif vc == "CAUS" and "ablaut" in mut_set and mod_rate >= 0.55 and rng.bernoulli(0.55):
            voice_affixes[vc] = _make_mutation_affix(pt, rng, "ablaut", "2", vc)
        elif vc == "PASS" and "initial_mutation" in mut_set and mod_rate >= 0.55:
            voice_affixes[vc] = _make_mutation_affix(pt, rng, "initial_mutation", "nasalize", vc)
        elif vc == "ANTICAUS" and "consonant_gradation" in mut_set and mod_rate >= 0.45 and rng.bernoulli(0.45):
            voice_affixes[vc] = _make_mutation_affix(pt, rng, "consonant_gradation", "weaken", vc)
        else:
            pos = _pick_affix_pos(m.affix_position, rng, is_analytic=is_analytic)
            voice_affixes[vc] = _make_compact_affix(pt, rng, pos, vc, used_verbal, allow_coda_c=True, prefer_thematic=prefer_thematic, allow_replace_vowel=allow_replace)

    # Organic middle/reflexive valency syncretism (Spanish se, Russian -sja, French se: REFL = ANTICAUS or RECP!)
    if "REFL" in voice_affixes and "ANTICAUS" in voice_affixes and rng.bernoulli(0.32):
        af_r = voice_affixes["REFL"]
        voice_affixes["ANTICAUS"] = AffixForm(
            [s.copy() for s in af_r.syllables], af_r.position, "ANTICAUS", af_r.ortho, af_r.ipa,
            mode=af_r.mode, mutation_param=af_r.mutation_param,
        )
        syncretism_notes.append("Middle voice syncretism: ANTICAUS = REFL (Romance/Slavic se/-sja pattern)")
    elif "PASS" in voice_affixes and "ANTICAUS" in voice_affixes and rng.bernoulli(0.24):
        af_p = voice_affixes["PASS"]
        voice_affixes["ANTICAUS"] = AffixForm(
            [s.copy() for s in af_p.syllables], af_p.position, "ANTICAUS", af_p.ortho, af_p.ipa,
            mode=af_p.mode, mutation_param=af_p.mutation_param,
        )
        syncretism_notes.append("Medio-passive syncretism: ANTICAUS = PASS (Greek/Nordic -st pattern)")

    aspect_affixes: dict[str, AffixForm] = {}
    for idx, asp in enumerate(aspects):
        if idx == 0 and not is_analytic:
            aspect_affixes[asp] = AffixForm([], "zero", asp, "Ø", "/Ø/", mode="zero")
        elif asp == "IPFV" and m.morph_type == "templatic" and "broken_plural" in mut_set:
            aspect_affixes[asp] = _make_mutation_affix(pt, rng, "broken_plural", "verb_ipfv", asp)
        elif asp == "PERF" and "circumfix" in mut_set:
            # Classic Dutch/German ge-mach-t perfective/past-participle circumfix!
            aspect_affixes[asp] = _make_circumfix_affix(pt, rng, asp, used_verbal, compact_suffix=True)
        elif asp in ("PERF", "IPFV") and "partial_reduplication" in mut_set and m.morph_type == "fusional":
            # Classic Ancient Greek le~loipa / Sanskrit da~dā fixed-vowel reduplication!
            aspect_affixes[asp] = _make_redup_affix(pt, rng, asp, pattern="cv_fixed_e")
        elif asp in ("PROG", "IPFV") and "partial_reduplication" in mut_set and not any(a.mode == "partial_reduplication" and a.mutation_param == "cv_pre" for a in aspect_affixes.values()):
            # Tagalog ba~basa / Austronesian CV~ imperfective/progressive reduplication!
            aspect_affixes[asp] = _make_redup_affix(pt, rng, asp, pattern="cv_pre")
        elif asp == "HAB" and "partial_reduplication" in mut_set:
            # Austronesian / Chamorro final ~VC / ~CV suffixal partial reduplication for habitual!
            aspect_affixes[asp] = _make_redup_affix(pt, rng, asp, pattern="vc_suf")
        elif asp == "PFV" and "infix" in mut_set:
            # Tagalog s<um>ulat / b<in>asa completed-aspect infix!
            aspect_affixes[asp] = _make_infix_affix(pt, rng, asp, used_verbal)
        elif asp in ("IPFV", "PROG", "HAB") and "vowel_length_shift" in mut_set and pt.phonology.long_vowels and mod_rate >= 0.30:
            aspect_affixes[asp] = _make_mutation_affix(pt, rng, "vowel_length", "lengthen", asp)
        elif asp == "PERF" and "ablaut" in mut_set and mod_rate >= 0.45 and not tenses:
            aspect_affixes[asp] = _make_mutation_affix(pt, rng, "ablaut", "1", asp)
        elif "tone_shift" in mut_set and tone_pool and strat == "suprasegmental" and idx == 1:
            aspect_affixes[asp] = _make_mutation_affix(pt, rng, "tone_shift", next_tone(), asp)
        else:
            pos = _pick_affix_pos(m.affix_position, rng, is_analytic=is_analytic)
            aspect_affixes[asp] = _make_compact_affix(pt, rng, pos, asp, used_verbal, allow_coda_c=True, prefer_thematic=prefer_thematic, allow_replace_vowel=allow_replace)

    tense_affixes: dict[str, AffixForm] = {}
    for idx, tn in enumerate(tenses):
        if tn in ("PRS", "NPST", "NFUT") and not is_analytic:
            tense_affixes[tn] = AffixForm([], "zero", tn, "Ø", "/Ø/", mode="zero")
        elif tn in ("PST", "REC.PST") and "infix" in mut_set:
            # Tagalog s<um>ulat past/completed infix!
            tense_affixes[tn] = _make_infix_affix(pt, rng, tn, used_verbal)
        elif tn in ("PST", "REC.PST") and "circumfix" in mut_set and "PERF" not in aspects:
            # German/Dutch ge-mach-t past circumfix!
            tense_affixes[tn] = _make_circumfix_affix(pt, rng, tn, used_verbal, compact_suffix=True)
        elif tn == "FUT" and "partial_reduplication" in mut_set:
            # Tagalog ba~basa future/contemplated CV~ reduplication!
            tense_affixes[tn] = _make_redup_affix(pt, rng, tn, pattern="cv_pre")
        elif tn in ("PST", "REC.PST") and "ablaut" in mut_set and mod_rate >= 0.25:
            # Germanic / PIE / Caucasian strong-verb ablaut for Past tense!
            tense_affixes[tn] = _make_mutation_affix(pt, rng, "ablaut", "1", tn)
        elif tn in ("PST", "REC.PST") and "tone_shift" in mut_set and tone_pool and (strat == "suprasegmental" or mod_rate >= 0.55):
            tense_affixes[tn] = _make_mutation_affix(pt, rng, "tone_shift", next_tone(), tn)
        elif tn in ("PST", "REC.PST") and "initial_mutation" in mut_set and mod_rate >= 0.50:
            tense_affixes[tn] = _make_mutation_affix(pt, rng, "initial_mutation", "lenite", tn)
        elif tn in ("FUT", "REM.PST") and "ablaut" in mut_set and mod_rate >= 0.55:
            tense_affixes[tn] = _make_mutation_affix(pt, rng, "ablaut", "2", tn)
        elif tn in ("FUT", "REM.PST") and "vowel_length_shift" in mut_set and pt.phonology.long_vowels and mod_rate >= 0.35:
            tense_affixes[tn] = _make_mutation_affix(pt, rng, "vowel_length", "lengthen", tn)
        elif tn in ("FUT", "REM.PST") and "tone_shift" in mut_set and tone_pool and strat == "suprasegmental":
            tense_affixes[tn] = _make_mutation_affix(pt, rng, "tone_shift", next_tone(), tn)
        else:
            pos = _pick_affix_pos(m.affix_position, rng, is_analytic=is_analytic)
            tense_affixes[tn] = _make_compact_affix(pt, rng, pos, tn, used_verbal, allow_coda_c=True, prefer_thematic=prefer_thematic, allow_replace_vowel=allow_replace)

    mood_affixes: dict[str, AffixForm] = {}
    for md in moods:
        if md == "IND":
            mood_affixes[md] = AffixForm([], "zero", md, "Ø", "/Ø/", mode="zero")
        elif md == "IMP" and "subtractive" in mut_set and mod_rate >= 0.35:
            # Classic imperative truncation (Latin *dīc!*, German *komm!*, Russian)
            mood_affixes[md] = _make_mutation_affix(pt, rng, "subtractive", "", md)
        elif md in ("SBJV", "OPT") and "umlaut" in mut_set and mod_rate >= 0.55:
            # Classic German *Konjunktiv II* umlaut!
            mood_affixes[md] = _make_mutation_affix(pt, rng, "umlaut", "", md)
        else:
            pos = _pick_affix_pos(m.affix_position, rng, is_analytic=is_analytic)
            mood_affixes[md] = _make_compact_affix(pt, rng, pos, md, used_verbal, allow_coda_c=True, prefer_thematic=prefer_thematic, allow_replace_vowel=allow_replace)

    evidential_affixes: dict[str, AffixForm] = {}
    for idx, ev in enumerate(evidentials):
        # Direct/Visual eyewitness evidential is cross-linguistically unmarked (Aikhenvald 2004)!
        if idx == 0 and not is_analytic:
            evidential_affixes[ev] = AffixForm([], "zero", ev, "Ø", "/Ø/", mode="zero")
        else:
            pos = _pick_affix_pos(m.affix_position, rng, is_analytic=is_analytic)
            evidential_affixes[ev] = _make_compact_affix(pt, rng, pos, ev, used_verbal, allow_coda_c=True, prefer_thematic=prefer_thematic, allow_replace_vowel=allow_replace)

    # Verbal Gender / Noun-Class Agreement Affixes (Semitic 3SG.M/F, Slavic past M/F/N, Bantu class prefixes!)
    verb_gender_affixes: dict[str, AffixForm] = {}
    if m.verb_agreement != "none" and genders and m.verb_gender_agreement != "none":
        if m.gender_system == "noun_classes_6":
            # Bantu echo concord: verb carries the same class prefix as the noun!
            for g in genders:
                if g in gender_markers:
                    verb_gender_affixes[g] = gender_markers[g]
        else:
            vg_pos = "prefix" if (m.verb_gender_agreement == "all_classes" or m.affix_position == "strongly_prefixing") else "suffix"
            vg_used = set(used_verbal)
            for gi, g in enumerate(genders):
                if gi == 0 and m.verb_gender_agreement in ("past_only", "third_person") and rng.bernoulli(0.55):
                    # Slavic masculine past (*pisal* Ø vs *pisala* -a / *pisalo* -o) or Semitic 3SG.M unmarked!
                    verb_gender_affixes[g] = AffixForm([], "zero", g, "Ø", "/Ø/", mode="zero")
                else:
                    verb_gender_affixes[g] = _make_compact_affix(
                        pt, rng, vg_pos, g, vg_used,
                        allow_coda_c=(vg_pos == "suffix"), prefer_thematic=True, allow_replace_vowel=allow_replace,
                    )

    subject_affixes: dict[str, AffixForm] = {}
    object_affixes: dict[str, AffixForm] = {}
    if m.verb_agreement in ("subject_only", "polypersonal"):
        s_pos = "suffix" if m.affix_position in ("strongly_suffixing", "weakly_suffixing", "mixed") else "prefix"
        # Watkins' Law: canonical 3SG is cross-linguistically the most frequent zero-marked person!
        base_3sg_af = (
            AffixForm([], "zero", "3SG", "Ø", "/Ø/", mode="zero")
            if (m.morph_type in ("agglutinative", "templatic", "polysynthetic") and rng.bernoulli(0.75))
            else _make_compact_affix(pt, rng, s_pos, "3SG", used_verbal, allow_coda_c=True, prefer_thematic=True, allow_replace_vowel=allow_replace)
        )
        # First pass for non-3SG persons so 3SG.F can optionally share 2SG (Classical Arabic taktubu syncretism!)
        for prs in persons:
            if not prs.startswith("3SG"):
                subject_affixes[prs] = _make_compact_affix(
                    pt, rng, s_pos, prs, used_verbal,
                    allow_coda_c=True, prefer_thematic=True, allow_replace_vowel=allow_replace,
                )
        # Second pass for 3SG / 3SG.M / 3SG.F / 3SG.N
        seen_first_3sg = False
        for prs in persons:
            if not prs.startswith("3SG"):
                continue
            if not seen_first_3sg:
                subject_affixes[prs] = base_3sg_af
                seen_first_3sg = True
            elif m.verb_gender_agreement == "third_person":
                # Distinct 3SG.F / 3SG.N verb ending (with ~40% Arabic-style 3SG.F = 2SG syncretism!)
                if prs == "3SG.F" and "2SG" in subject_affixes and rng.bernoulli(0.40):
                    subject_affixes[prs] = subject_affixes["2SG"]
                    syncretism_notes.append("Verbal 3SG.F = 2SG syncretism (Arabic taktubu pattern)")
                else:
                    subject_affixes[prs] = _make_compact_affix(
                        pt, rng, s_pos, prs, used_verbal,
                        allow_coda_c=True, prefer_thematic=True, allow_replace_vowel=allow_replace,
                    )
            else:
                # verb_gender_agreement is none / past_only / all_classes -> base 3SG ending is shared!
                subject_affixes[prs] = base_3sg_af
    if m.verb_agreement == "polypersonal":
        o_pos = "prefix" if m.affix_position != "strongly_suffixing" else "suffix"
        base_3sg_obj = (
            AffixForm([], "zero", "3SG.OBJ", "Ø", "/Ø/", mode="zero")
            if rng.bernoulli(0.65)
            else _make_compact_affix(pt, rng, o_pos, "3SG.OBJ", used_verbal, allow_coda_c=True, prefer_thematic=True, allow_replace_vowel=allow_replace)
        )
        for prs in persons:
            if prs.startswith("3SG"):
                object_affixes[prs] = base_3sg_obj
            else:
                object_affixes[prs] = _make_compact_affix(
                    pt, rng, o_pos, f"{prs}.OBJ", used_verbal,
                    allow_coda_c=True, prefer_thematic=True, allow_replace_vowel=allow_replace,
                )

    # Fusional Verb Conjugation Classes: Structured Tense-Stem Alternation × Compact Person Endings
    # + Verbal Gender Agreement (Semitic 3SG.M/F, Slavic Past-Only M/F/N) & Organic Person Syncretism!
    fusional_verb_paradigms: dict[int, dict[tuple[str, str], AffixForm]] = {}
    if m.morph_type == "fusional" and m.verb_agreement != "none":
        v_pos = "suffix" if m.affix_position != "strongly_prefixing" else "prefix"
        t_list = tenses or ["PRS"]
        sync_1pl_3pl = rng.bernoulli(0.45)  # German/Dutch wir=sie gehen syncretism!
        sync_1sg_3sg_pst = (not sync_1pl_3pl) and rng.bernoulli(0.45)  # German/Dutch ich=er sang!
        if sync_1pl_3pl:
            syncretism_notes.append("Verbal 1PL = 3PL syncretism (German/Dutch pattern)")
        elif sync_1sg_3sg_pst:
            syncretism_notes.append("Past-tense 1SG = 3SG syncretism (Germanic strong-verb pattern)")
        if m.verb_gender_agreement == "past_only" and len(p3_keys) > 1:
            syncretism_notes.append("Slavic past-only gender split: 3SG.M/F/N identical in Present/Future, distinct in Past")
        elif m.verb_gender_agreement == "none" and len(p3_keys) > 1:
            syncretism_notes.append("Pronominal gender without verbal gender: distinct 3SG pronouns share one 3SG verb form")

        for ccls in range(1, int(m.conjugation_classes) + 1):
            c_used: set[str] = set()
            base_person_endings: dict[str, AffixForm] = {}
            base_3sg_end = (
                AffixForm([], "zero", "3SG", "Ø", "/Ø/", mode="zero")
                if (ccls == 1 or rng.bernoulli(0.55))
                else _make_compact_affix(pt, rng, v_pos, "3SG", c_used, allow_coda_c=True, prefer_thematic=True, allow_replace_vowel=allow_replace)
            )
            for prs in persons:
                if not prs.startswith("3SG"):
                    base_person_endings[prs] = _make_compact_affix(
                        pt, rng, v_pos, prs, c_used,
                        allow_coda_c=True, prefer_thematic=True, allow_replace_vowel=allow_replace,
                    )
            if sync_1pl_3pl and "3PL" in base_person_endings:
                pl1_k = "1PL" if "1PL" in base_person_endings else ("1PL.INCL" if "1PL.INCL" in base_person_endings else "")
                if pl1_k:
                    base_person_endings["3PL"] = base_person_endings[pl1_k]

            seen_3sg = False
            for prs in persons:
                if not prs.startswith("3SG"):
                    continue
                if not seen_3sg:
                    base_person_endings[prs] = base_3sg_end
                    seen_3sg = True
                elif m.verb_gender_agreement == "third_person":
                    if prs == "3SG.F" and "2SG" in base_person_endings and rng.bernoulli(0.35):
                        base_person_endings[prs] = base_person_endings["2SG"]
                    else:
                        base_person_endings[prs] = _make_compact_affix(
                            pt, rng, v_pos, prs, c_used,
                            allow_coda_c=True, prefer_thematic=True, allow_replace_vowel=allow_replace,
                        )
                else:
                    # none / past_only / all_classes: base (present/future) 3SG ending is shared across genders!
                    base_person_endings[prs] = base_3sg_end

            table: dict[tuple[str, str], AffixForm] = {}
            for t_idx, tn in enumerate(t_list):
                is_unmarked_t = tn in ("PRS", "NPST", "NFUT") or t_idx == 0
                is_past_t = tn in ("PST", "REC.PST", "REM.PST")
                t_mut_mode = ""
                t_mut_param = ""
                # German/Dutch weak-verb circumfix (ge-mach-t) on class 1 vs strong-verb ablaut on class 2+!
                use_pst_circumfix = (
                    tn in ("PST", "REC.PST")
                    and "circumfix" in mut_set
                    and ccls == 1
                    and tn in tense_affixes
                    and tense_affixes[tn].position == "circumfix"
                )
                if not is_unmarked_t and not use_pst_circumfix and mod_rate > 0.0:
                    if tn in ("PST", "REC.PST"):
                        if "ablaut" in mut_set and mod_rate >= 0.25:
                            t_mut_mode, t_mut_param = "ablaut", "1"
                        elif "initial_mutation" in mut_set and mod_rate >= 0.40:
                            t_mut_mode, t_mut_param = "initial_mutation", "lenite"
                        elif "tone_shift" in mut_set and tone_pool:
                            t_mut_mode, t_mut_param = "tone_shift", next_tone()
                        elif "consonant_gradation" in mut_set:
                            t_mut_mode, t_mut_param = "consonant_gradation", "weaken"
                        elif "vowel_length_shift" in mut_set and pt.phonology.long_vowels:
                            t_mut_mode, t_mut_param = "vowel_length", "lengthen"
                    else:  # FUT / REM.PST
                        if "ablaut" in mut_set and mod_rate >= 0.45:
                            t_mut_mode, t_mut_param = "ablaut", "2"
                        elif "vowel_length_shift" in mut_set and pt.phonology.long_vowels and mod_rate >= 0.30:
                            t_mut_mode, t_mut_param = "vowel_length", "lengthen"
                        elif "umlaut" in mut_set and mod_rate >= 0.50:
                            t_mut_mode, t_mut_param = "umlaut", ""
                        elif "tone_shift" in mut_set and tone_pool:
                            t_mut_mode, t_mut_param = "tone_shift", next_tone()
                        elif "consonant_gradation" in mut_set and mod_rate >= 0.45:
                            t_mut_mode, t_mut_param = "consonant_gradation", "fortite"

                shared_3sg_t_af: AffixForm | None = None
                for prs in persons:
                    lbl = f"{tn}.{prs}"
                    # Slavic past-only gender agreement: Past 3SG.<g> takes gender-specific suffix while Present/Future stay identical!
                    if is_past_t and m.verb_gender_agreement == "past_only" and prs.startswith("3SG."):
                        g_code = prs.split(".", 1)[1]
                        g_af = verb_gender_affixes.get(g_code)
                        if g_af is not None:
                            if t_mut_mode:
                                table[(tn, prs)] = (
                                    _make_mutation_affix(pt, rng, t_mut_mode, t_mut_param, lbl)
                                    if g_af.position == "zero"
                                    else _make_mutation_affix(pt, rng, t_mut_mode, t_mut_param, lbl, sec_af=g_af)
                                )
                            else:
                                table[(tn, prs)] = AffixForm(
                                    list(g_af.syllables), g_af.position, lbl, g_af.ortho, g_af.ipa,
                                    mode=g_af.mode, mutation_param=g_af.mutation_param,
                                )
                            continue

                    if is_unmarked_t:
                        p_af = base_person_endings[prs]
                        table[(tn, prs)] = AffixForm(
                            list(p_af.syllables), p_af.position, lbl, p_af.ortho, p_af.ipa,
                            mode=p_af.mode, mutation_param=p_af.mutation_param,
                        )
                    elif use_pst_circumfix:
                        base_c = tense_affixes[tn]
                        p_af = base_person_endings[prs]
                        if p_af.position == "zero" or p_af.mode == "zero":
                            table[(tn, prs)] = AffixForm(
                                list(base_c.syllables), "circumfix", lbl, base_c.ortho, base_c.ipa,
                                mode="circumfix", secondary_mode=base_c.secondary_mode,
                                secondary_param=base_c.secondary_param, prefix_syllables=list(base_c.prefix_syllables),
                            )
                        else:
                            pre_o = base_c.ortho.split("-...-")[0]
                            lbl_o = f"{pre_o}-...-{p_af.ortho}"
                            table[(tn, prs)] = AffixForm(
                                list(p_af.syllables), "circumfix", lbl, lbl_o, f"/{lbl_o}/",
                                mode="circumfix", secondary_mode=p_af.mode,
                                secondary_param=p_af.mutation_param, prefix_syllables=list(base_c.prefix_syllables),
                            )
                    elif t_mut_mode:
                        p_af = base_person_endings[prs]
                        if p_af.position == "zero":
                            table[(tn, prs)] = _make_mutation_affix(pt, rng, t_mut_mode, t_mut_param, lbl)
                        else:
                            table[(tn, prs)] = _make_mutation_affix(pt, rng, t_mut_mode, t_mut_param, lbl, sec_af=p_af)
                    else:
                        # For non-gendered verb agreement, keep all 3SG.* cells identical in suffixal tenses too!
                        if prs.startswith("3SG.") and m.verb_gender_agreement in ("none", "past_only", "all_classes"):
                            if shared_3sg_t_af is None:
                                shared_3sg_t_af = _make_compact_affix(
                                    pt, rng, v_pos, lbl, c_used,
                                    allow_coda_c=True, prefer_thematic=True, allow_replace_vowel=allow_replace,
                                )
                            table[(tn, prs)] = shared_3sg_t_af
                        else:
                            table[(tn, prs)] = _make_compact_affix(
                                pt, rng, v_pos, lbl, c_used,
                                allow_coda_c=True, prefer_thematic=True, allow_replace_vowel=allow_replace,
                            )

                # Apply Germanic 1SG = 3SG past syncretism when selected
                if is_past_t and sync_1sg_3sg_pst and (tn, "1SG") in table and (tn, p3_keys[0]) in table:
                    table[(tn, "1SG")] = table[(tn, p3_keys[0])]
                # Apply 1PL = 3PL syncretism across suffixal non-present tenses too
                if sync_1pl_3pl and (tn, "3PL") in table:
                    pl1_k = "1PL" if (tn, "1PL") in table else ("1PL.INCL" if (tn, "1PL.INCL") in table else "")
                    if pl1_k:
                        table[(tn, "3PL")] = table[(tn, pl1_k)]
            fusional_verb_paradigms[ccls] = table

    # High-frequency suppletive / irregular core verbs, plurals & comparatives (Bybee 1985; Bobaljik 2012!)
    irregular_verbs: dict[str, dict[str, list[Syllable]]] = {}
    irregular_plurals: dict[str, list[Syllable]] = {}
    suppletive_comparatives: dict[str, dict[str, list[Syllable]]] = {}
    if m.irregular_core_verbs:
        for v_gloss in ("be", "go", "come", "give", "see", "do"):
            irregular_verbs[v_gloss] = {
                "PST": pt.generate_root(rng, target_syllables=1, is_function_word=True, pos="V"),
                "FUT": pt.generate_root(rng, target_syllables=1, is_function_word=True, pos="V"),
            }
        # Present-tense copula suppletion ("am / is / are" — universal across IE & many fusional families!)
        irregular_verbs["be"]["PRS.1SG"] = pt.generate_root(rng, target_syllables=1, is_function_word=True, pos="V")
        irregular_verbs["be"]["PRS.3SG"] = pt.generate_root(rng, target_syllables=1, is_function_word=True, pos="V")
        irregular_verbs["be"]["PRS.PL"] = pt.generate_root(rng, target_syllables=1, is_function_word=True, pos="V")

        # Suppletive irregular plurals on 4 ultra-high-frequency human/body nouns (person->people, child->children!)
        if len(numbers) > 1 and m.morph_type in ("fusional", "templatic", "agglutinative"):
            for n_gloss in ("person", "man", "woman", "child"):
                irregular_plurals[n_gloss] = pt.generate_root(rng, target_syllables=1 if pt.bits_per_syllable >= 10 else 2, is_function_word=False, pos="N")

        # Suppletive comparatives & superlatives (Bobaljik 2012: good/better/best, bad/worse/worst!)
        for adj_g in ("good", "bad", "big", "small"):
            suppletive_comparatives[adj_g] = {
                "comp": pt.generate_root(rng, target_syllables=1 if pt.bits_per_syllable >= 10 else 2, pos="ADJ"),
                "sup": pt.generate_root(rng, target_syllables=2, pos="ADJ"),
            }

    # -----------------------------------------------------------------------
    # 5. Derivational Operator Inventory (with Allomorphy for Natural Variety!)
    # -----------------------------------------------------------------------
    derivational_affixes: dict[str, list[AffixForm]] = {}
    multi_allomorph_keys = {
        "agent", "undergoer", "action", "quality", "state", "result",
        "pertainym", "characterized_by", "instrument", "location", "diminutive", "adverbial",
    }
    for key, gl, _desc, _pout in DERIVATIONAL_OPERATORS:
        # User explicit custom affix override
        if key in config.lexicon.custom_affixes:
            raw = config.lexicon.custom_affixes[key].strip()
            pos = "prefix" if raw.endswith("-") else "suffix"
            clean = raw.strip("-")
            c_fallback = pt.phonology.consonants[0].ipa
            v_fallback = pt.phonology.vowels[0].ipa
            syls = [Syllable(onset=[c_fallback], nucleus=v_fallback, coda=[])]
            derivational_affixes[key] = [AffixForm(syls, pos, gl, clean, f"/{clean}/")]
            continue

        # Non-concatenative derivational morphology when active:
        #   - Circumfixes: Indonesian ke-raja-an (location/quality/state), German ge-birg-e (collective), Georgian me-p'ur-e (agent)
        #   - Infixes: Tagalog s<in>ulat (result/instrument), b<um>asa (agent)
        #   - Partial Reduplication: Tagalog/Malay/Samoan C₁V~ / ~VC (iterative, diminutive, collective)
        if "circumfix" in mut_set and key in ("location", "quality", "collective"):
            forms = [_make_circumfix_affix(pt, rng, gl, used_deriv, compact_suffix=(key == "collective"))]
            if key in multi_allomorph_keys and m.morph_type != "isolating":
                pos = _pick_affix_pos(m.affix_position, rng, is_analytic=False)
                forms.append(_make_affix(pt, rng, pos, gl, used_deriv, short=True))
            derivational_affixes[key] = forms
            continue
        if "infix" in mut_set and key in ("result", "instrument", "agent") and (key != "agent" or rng.bernoulli(0.55)):
            forms = [_make_infix_affix(pt, rng, gl, used_deriv)]
            if key in multi_allomorph_keys and m.morph_type != "isolating":
                pos = _pick_affix_pos(m.affix_position, rng, is_analytic=False)
                forms.append(_make_affix(pt, rng, pos, gl, used_deriv, short=True))
            derivational_affixes[key] = forms
            continue
        if "partial_reduplication" in mut_set and key in ("iterative", "diminutive"):
            r_pat = "vc_suf" if (key == "diminutive" and rng.bernoulli(0.55)) else ("cv_fixed_e" if m.morph_type == "fusional" else "cv_pre")
            forms = [_make_redup_affix(pt, rng, gl, pattern=r_pat)]
            derivational_affixes[key] = forms
            continue

        # Privative & iterative strongly favor prefixes even in weakly suffixing languages (cross-linguistic tendency!)
        if key in ("privative", "iterative") and m.affix_position != "strongly_suffixing":
            pos = "prefix" if rng.bernoulli(0.70) else "suffix"
        else:
            pos = _pick_affix_pos(m.affix_position, rng, is_analytic=False)

        forms = [_make_affix(pt, rng, pos, gl, used_deriv, short=(key in ("adverbial", "pertainym", "diminutive", "privative")))]
        # Give major productive derivations a 2nd natural allomorph so the 10k lexicon never feels monotonous!
        if key in multi_allomorph_keys and m.morph_type != "isolating":
            forms.append(_make_affix(pt, rng, pos, gl, used_deriv, short=True))
        derivational_affixes[key] = forms

    # -----------------------------------------------------------------------
    # 6. Nonconcatenative Templatic Patterns (for Semitic/Khuzdul-style languages)
    # -----------------------------------------------------------------------
    templatic_patterns: dict[str, TemplaticPattern] = {}
    vs = pt.phonology.vowel_ipas
    v_a = "a" if "a" in vs else vs[0]
    v_i = "i" if "i" in vs else (vs[1] if len(vs) > 1 else vs[0])
    v_u = "u" if "u" in vs else (vs[-1] if len(vs) > 1 else vs[0])
    v_a_long = (v_a + "ː") if (v_a + "ː") in pt.phonology.long_vowels else v_a
    v_i_long = (v_i + "ː") if (v_i + "ː") in pt.phonology.long_vowels else v_i
    v_u_long = (v_u + "ː") if (v_u + "ː") in pt.phonology.long_vowels else v_u

    c_set = set(pt.phonology.consonant_ipas)
    p_m = "m" if "m" in c_set else pt.phonology.consonants[0].ipa
    p_t = "t" if "t" in c_set else pt.phonology.consonants[min(1, len(pt.phonology.consonants) - 1)].ipa
    p_n = "n" if "n" in c_set else p_m

    pref_ma = [Syllable([p_m], v_a, [])]
    pref_mi = [Syllable([p_m], v_i, [])]
    pref_mu = [Syllable([p_m], v_u, [])]
    pref_ta = [Syllable([p_t], v_a, [])]
    pref_a = [Syllable([], v_a, [])]
    suf_an = [Syllable([], v_a, [p_n] if [p_n] in pt.valid_codas else [])]
    suf_i = [Syllable([], v_i_long, [])]

    pattern_specs = [
        ("verb", "V", [], v_a, v_a, "", False, [], "C1aC2aC3"),
        ("noun", "N", [], v_i, "", v_a, False, [], "C1iC2C3a"),
        ("adj", "ADJ", [], v_a, v_i_long, "", False, [], "C1aC2īC3"),
        ("broken_plural", "PL", [], v_u, v_u_long, "", False, [], "C1uC2ūC3"),
        ("broken_dual", "DU", [], v_a, v_a_long, "", False, [], "C1aC2āC3"),
        ("verb_ipfv", "IPFV", [], v_a, v_u, "", False, [], "C1aC2uC3"),
        ("verb_pass", "PASS", [], v_u, v_i, "", False, [], "C1uC2iC3"),
        ("verb_caus", "CAUS", [], v_a, v_a, "", True, [], "C1aC2C2aC3"),
        ("verb_recp", "RECP", pref_ta, v_a_long, v_a, "", False, [], "taC1āC2aC3"),
        ("agent", "AGT", [], v_a_long, v_i, "", False, [], "C1āC2iC3"),
        ("undergoer", "PAT", pref_ma, "", v_u_long, "", False, [], "maC1C2ūC3"),
        ("instrument", "INS.N", pref_mi, "", v_a_long, "", False, [], "miC1C2āC3"),
        ("location", "LOC.N", pref_ma, "", v_a, "", False, [], "maC1C2aC3"),
        ("action", "NMLZ", pref_ta, "", v_i_long, "", False, [], "taC1C2īC3"),
        ("result", "RES", [], v_i, v_a_long, "", False, [], "C1iC2āC3"),
        ("quality", "QUAL", [], v_u, v_u_long, "", False, [], "C1uC2ūC3"),
        ("state", "STAT", [], v_u, v_a_long, "", False, suf_an, "C1uC2āC3an"),
        ("pertainym", "REL", [], v_a, "", "", False, suf_i, "C1aC2C3ī"),
        ("characterized_by", "PROP", [], v_a, v_u_long, "", False, [], "C1aC2ūC3"),
        ("causative", "CAUS", pref_a, "", v_a, "", False, [], "aC1C2aC3"),
        ("iterative", "ITER", [], v_a, v_a, "", True, [], "C1aC2C2aC3"),
        ("diminutive", "DIM", [], v_u, v_a, v_i, False, [], "C1uC2aC3i"),
        ("augmentative", "AUG", [], v_a, v_a_long, "", True, [], "C1aC2C2āC3"),
        ("collective", "COLL", pref_a, "", v_a_long, "", False, [], "aC1C2āC3"),
        ("privative", "PRIV", pref_mu, "", v_i, "", False, [], "muC1C2iC3"),
        ("adverbial", "ADVZ", [], v_a, v_a, "", False, suf_an, "C1aC2aC3an"),
        ("potential", "POT", pref_ma, "", v_i_long, "", False, [], "maC1C2īC3"),
    ]
    for name, gl, pr, v1, v2, v3, gem, sf, note in pattern_specs:
        templatic_patterns[name] = TemplaticPattern(
            name=name, gloss=gl, prefix=pr, v1=v1, v2=v2, v3=v3, geminate_c2=gem, suffix=sf, notation=note
        )

    # -----------------------------------------------------------------------
    # 7. Pronouns & Possessive Affixes (crisp, natural 1-syllable forms!)
    # -----------------------------------------------------------------------
    pronoun_stems: dict[str, list[Syllable]] = {}
    used_pron: set[str] = set()
    for prs in persons:
        # Cross-linguistically 1SG/2SG strongly favor nasals/coronals (m, n, t, s — Blasi et al. 2016!)
        pref_c = None
        if prs.startswith("1"):
            pref_c = {c for c in ("m", "n", "ɲ") if c in c_set}
        elif prs.startswith("2"):
            pref_c = {c for c in ("t", "s", "k", "n") if c in c_set}
        for _ in range(25):
            syls = pt.generate_root(rng, target_syllables=1, is_function_word=True, pos="PRON", prefer_c=pref_c)
            o, _ = pt.render_word(syls)
            if o and o not in used_pron:
                used_pron.add(o)
                pronoun_stems[prs] = syls
                break
        if prs not in pronoun_stems:
            pronoun_stems[prs] = pt.generate_root(rng, target_syllables=1, is_function_word=True, pos="PRON")

    # Suppletive Oblique / Genitive Pronoun Stems (I/me/my, he/him/his, she/her — Corbett 2005!)
    suppletive_pronouns: dict[tuple[str, str], list[Syllable]] = {}
    if m.irregular_core_verbs and m.morph_type != "isolating":
        for prs in persons:
            if prs.startswith(("1", "2", "3SG")):
                # Neuter/Inanimate 3SG pronoun keeps NOM = OBL syncretism (English it/it, German es/es!)
                if prs in ("3SG.N", "3SG.INAN"):
                    suppletive_pronouns[(prs, "OBL")] = pronoun_stems[prs]
                else:
                    suppletive_pronouns[(prs, "OBL")] = pt.generate_root(rng, target_syllables=1, is_function_word=True, pos="PRON")
                suppletive_pronouns[(prs, "GEN")] = pt.generate_root(rng, target_syllables=1, is_function_word=True, pos="PRON")

    possessive_affixes: dict[str, AffixForm] = {}
    p_pos = "suffix" if m.affix_position in ("strongly_suffixing", "weakly_suffixing", "mixed") else "prefix"
    used_poss: set[str] = set()
    for prs in persons:
        possessive_affixes[prs] = _make_compact_affix(
            pt, rng, p_pos, f"{prs}.POSS", used_poss,
            allow_coda_c=True, prefer_thematic=True, allow_replace_vowel=allow_replace,
        )

    return MorphologySystem(
        phonotactics=pt,
        resolved_config=m,
        cases=cases,
        numbers=numbers,
        genders=genders,
        tenses=tenses,
        aspects=aspects,
        moods=moods,
        evidentials=evidentials,
        voices=voices,
        persons=persons,
        number_affixes=number_affixes,
        case_affixes=case_affixes,
        fusional_noun_paradigms=fusional_noun_paradigms,
        gender_markers=gender_markers,
        definite_marker=definite_marker,
        indefinite_marker=indefinite_marker,
        voice_affixes=voice_affixes,
        aspect_affixes=aspect_affixes,
        tense_affixes=tense_affixes,
        mood_affixes=mood_affixes,
        evidential_affixes=evidential_affixes,
        subject_affixes=subject_affixes,
        object_affixes=object_affixes,
        fusional_verb_paradigms=fusional_verb_paradigms,
        irregular_verbs=irregular_verbs,
        derivational_affixes=derivational_affixes,
        templatic_patterns=templatic_patterns,
        wf_weights=wf_weights,
        pronoun_stems=pronoun_stems,
        possessive_affixes=possessive_affixes,
        definite_paradigm=definite_paradigm,
        indefinite_paradigm=indefinite_paradigm,
        suppletive_pronouns=suppletive_pronouns,
        irregular_plurals=irregular_plurals,
        suppletive_comparatives=suppletive_comparatives,
        open_stem_allomorphs=open_stem_allomorphs,
        gender_case_overrides=gender_case_overrides,
        verb_gender_affixes=verb_gender_affixes,
        syncretism_notes=syncretism_notes,
        valency_orientation=valency_orientation,
    )
