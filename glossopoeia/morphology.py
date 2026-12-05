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
}


@dataclass
class AffixForm:
    syllables: list[Syllable]
    position: str            # "suffix", "prefix", "particle_pre", "particle_post", "mutation", "zero"
    gloss: str
    ortho: str = ""
    ipa: str = ""
    mode: str = "concat"     # "concat" | "replace_vowel" | "coda_c" | "ablaut" | "umlaut" |
                             # "consonant_gradation" | "initial_mutation" | "vowel_length" |
                             # "tone_shift" | "subtractive" | "broken_plural" | "zero"
    mutation_param: str = ""
    secondary_mode: str = "" # Optional compact ending stacked with a stem mutation ("coda_c", "replace_vowel", "concat")
    secondary_param: str = ""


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

    def attach_affix(self, stem: list[Syllable], affix: AffixForm) -> tuple[list[Syllable], str]:
        """Attach an AffixForm to a stem, returning (new_syllables, segmented_ortho_hint)."""
        if affix.position == "zero" or not affix.syllables:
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

        return {
            "ortho": " ".join(full_ortho_parts),
            "ipa": "/" + " ".join(full_ipa_parts) + "/",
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
    ) -> dict[str, Any]:
        """
        Inflect a noun fully for Gender/Class, Number, Case, Definiteness, and Head-Marked Possession,
        blending compact affixes with real-world stem modifications (umlaut, gradation, initial mutation,
        broken plurals, thematic replacement, subtractive truncation, tone/length shifts).
        """
        cur = [s.copy() for s in stem]
        stem_ortho, _ = self.phonotactics.render_word(stem)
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

        eff_num = number if number in self.numbers else (self.numbers[0] if self.numbers else "SG")

        # Noun class prefix (Bantu-style 6 classes)
        if self.resolved_config.gender_system == "noun_classes_6" and gender in self.gender_markers:
            cur = self._apply_inflection_marker(cur, self.gender_markers[gender], gender, state)

        # Fusional portmanteau Case × Number paradigm vs Agglutinative/Templatic/Analytic
        if self.resolved_config.morph_type == "fusional" and self.cases and decl_class in self.fusional_noun_paradigms:
            af = self.fusional_noun_paradigms[decl_class].get((eff_num, eff_case))
            if af:
                lbl = f"{eff_case}.{eff_num}" if len(self.numbers) > 1 else eff_case
                cur = self._apply_inflection_marker(cur, af, lbl, state)
        else:
            # Number marker (closer to stem than Case, Greenberg Universal 39!)
            if eff_num != "SG" and eff_num in self.number_affixes:
                cur = self._apply_inflection_marker(cur, self.number_affixes[eff_num], eff_num, state)
            # Case marker
            if eff_case in self.case_affixes:
                cur = self._apply_inflection_marker(cur, self.case_affixes[eff_case], eff_case, state)

        # Head-marked possessive affix (e.g. house-1SG.POSS "my house")
        if possessor and possessor in self.possessive_affixes:
            cur = self._apply_inflection_marker(cur, self.possessive_affixes[possessor], f"{possessor}.POSS", state)

        # Definiteness
        if definite and self.definite_marker:
            cur = self._apply_inflection_marker(cur, self.definite_marker, "DEF", state)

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
    ) -> dict[str, Any]:
        """
        Inflect a verb obeying Bybee's (1985) Semantic Relevance Hierarchy:
          ROOT + VALENCY/VOICE + ASPECT + TENSE + MOOD + EVIDENTIAL + OBJECT + SUBJECT
        with support for internal stem ablaut, vocalic transfixes, consonant mutation,
        suprasegmentals, thematic vowel replacement, and compact affixes.
        """
        # Suppletive irregular stem check (Bybee 1985 frequency-driven irregularity!)
        base_stem = stem
        if gloss in self.irregular_verbs and tense in self.irregular_verbs[gloss]:
            base_stem = self.irregular_verbs[gloss][tense]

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
        eff_subj = subject if subject in self.persons else (self.persons[0] if self.persons else "3SG")

        # 1. Valency / Voice (closest to verb root per Bybee 1985!)
        if eff_voice and eff_voice != "ACT" and eff_voice in self.voice_affixes:
            cur = self._apply_inflection_marker(cur, self.voice_affixes[eff_voice], eff_voice, state, is_verb=True)

        # 2. Aspect
        if eff_aspect and eff_aspect in self.aspect_affixes:
            cur = self._apply_inflection_marker(cur, self.aspect_affixes[eff_aspect], eff_aspect, state, is_verb=True)

        # 3. Tense × Person (portmanteau/ablaut-structured in fusional, separate in agglutinative/templatic/analytic)
        if (
            self.resolved_config.morph_type == "fusional"
            and self.resolved_config.verb_agreement != "none"
            and conj_class in self.fusional_verb_paradigms
            and (eff_tense or "PRS", eff_subj) in self.fusional_verb_paradigms[conj_class]
        ):
            t_key = eff_tense or "PRS"
            af = self.fusional_verb_paradigms[conj_class][(t_key, eff_subj)]
            cur = self._apply_inflection_marker(cur, af, f"{t_key}.{eff_subj}", state, is_verb=True)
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
            if self.resolved_config.verb_agreement == "polypersonal" and obj and obj in self.object_affixes:
                cur = self._apply_inflection_marker(cur, self.object_affixes[obj], f"{obj}.OBJ", state, is_verb=True)
            if self.resolved_config.verb_agreement in ("subject_only", "polypersonal") and eff_subj in self.subject_affixes:
                cur = self._apply_inflection_marker(cur, self.subject_affixes[eff_subj], eff_subj, state, is_verb=True)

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
            "definite_marker": self.definite_marker.ortho if self.definite_marker else None,
            "indefinite_marker": self.indefinite_marker.ortho if self.indefinite_marker else None,
            "declension_classes": cfg.declension_classes,
            "verb_agreement": cfg.verb_agreement,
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
            "conjugation_classes": cfg.conjugation_classes,
            "irregular_core_verbs": sorted(self.irregular_verbs.keys()),
            "word_formation_weights": {k: round(v, 3) for k, v in self.wf_weights.items()},
            "derivational_operators": [
                {
                    "key": k,
                    "gloss": gl,
                    "description": desc,
                    "pos_out": pout,
                    "forms": [
                        {
                            "ortho": ("-" + af.ortho if af.position == "suffix" else af.ortho + "-" if af.position == "prefix" else af.ortho),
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
        "broken_plural": "C1uC2ūC3" if param == "broken_plural" else ("C1aC2āC3" if param == "broken_dual" else ("C1uC2iC3" if param == "verb_pass" else "C1aC2uC3")),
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
        elif m.inflection_strategy == "stem_replacing":
            muts.append("thematic_replacement")
            if rng.bernoulli(0.82):
                muts.append(rng.choice(["consonant_gradation", "umlaut", "ablaut"]))
            if has_len and rng.bernoulli(0.45):
                muts.append("vowel_length_shift")
        else:  # compact_affixal
            muts.append("thematic_replacement")
            if rng.bernoulli(0.78):
                muts.append(rng.choice(["consonant_gradation", "ablaut", "vowel_length_shift" if has_len else "umlaut"]))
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
        m.definiteness = rng.weighted_choice({
            "none": 0.44,
            "def_article": 0.24,
            "def_indef_articles": 0.18,
            "affixal_def": 0.14,
        })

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
        "passive": ["ACT", "PASS"],
        "antipassive": ["ACT", "ANTIP"],
        "passive_causative": ["ACT", "PASS", "CAUS"],
        "rich_valency": ["ACT", "PASS", "ANTIP", "CAUS", "REFL", "APPL"],
    }[m.voice_system]

    persons = ["1SG", "2SG", "3SG", "1PL.INCL", "1PL.EXCL", "2PL", "3PL"] if m.clusivity else ["1SG", "2SG", "3SG", "1PL", "2PL", "3PL"]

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

    # Definiteness
    definite_marker: AffixForm | None = None
    indefinite_marker: AffixForm | None = None
    if m.definiteness == "def_article":
        definite_marker = _make_affix(pt, rng, "particle_pre", "DEF", used_nominal, short=True)
    elif m.definiteness == "def_indef_articles":
        definite_marker = _make_affix(pt, rng, "particle_pre", "DEF", used_nominal, short=True)
        indefinite_marker = _make_affix(pt, rng, "particle_pre", "INDF", used_nominal, short=True)
    elif m.definiteness == "affixal_def":
        pos = "prefix" if m.morph_type == "templatic" else _pick_affix_pos(m.affix_position, rng)
        definite_marker = _make_compact_affix(pt, rng, pos, "DEF", used_nominal, allow_coda_c=True, allow_replace_vowel=allow_replace)

    # -----------------------------------------------------------------------
    # 4b. Verbal Voice, Aspect, Tense, Mood, Evidentiality & Person Agreement
    # -----------------------------------------------------------------------
    voice_affixes: dict[str, AffixForm] = {}
    for vc in voices:
        if vc == "ACT":
            voice_affixes[vc] = AffixForm([], "zero", vc, "Ø", "/Ø/", mode="zero")
        elif vc == "PASS" and m.morph_type == "templatic" and "broken_plural" in mut_set:
            voice_affixes[vc] = _make_mutation_affix(pt, rng, "broken_plural", "verb_pass", vc)
        elif vc == "PASS" and "ablaut" in mut_set and mod_rate >= 0.45:
            voice_affixes[vc] = _make_mutation_affix(pt, rng, "ablaut", "3", vc)
        elif vc == "PASS" and "initial_mutation" in mut_set and mod_rate >= 0.55:
            voice_affixes[vc] = _make_mutation_affix(pt, rng, "initial_mutation", "nasalize", vc)
        else:
            pos = _pick_affix_pos(m.affix_position, rng, is_analytic=is_analytic)
            voice_affixes[vc] = _make_compact_affix(pt, rng, pos, vc, used_verbal, allow_coda_c=True, prefer_thematic=prefer_thematic, allow_replace_vowel=allow_replace)

    aspect_affixes: dict[str, AffixForm] = {}
    for idx, asp in enumerate(aspects):
        if idx == 0 and not is_analytic:
            aspect_affixes[asp] = AffixForm([], "zero", asp, "Ø", "/Ø/", mode="zero")
        elif asp == "IPFV" and m.morph_type == "templatic" and "broken_plural" in mut_set:
            aspect_affixes[asp] = _make_mutation_affix(pt, rng, "broken_plural", "verb_ipfv", asp)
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

    subject_affixes: dict[str, AffixForm] = {}
    object_affixes: dict[str, AffixForm] = {}
    if m.verb_agreement in ("subject_only", "polypersonal"):
        s_pos = "suffix" if m.affix_position in ("strongly_suffixing", "weakly_suffixing", "mixed") else "prefix"
        for prs in persons:
            # Watkins' Law: 3SG is cross-linguistically the most frequent zero-marked person!
            if prs == "3SG" and m.morph_type in ("agglutinative", "templatic", "polysynthetic") and rng.bernoulli(0.75):
                subject_affixes[prs] = AffixForm([], "zero", prs, "Ø", "/Ø/", mode="zero")
            else:
                subject_affixes[prs] = _make_compact_affix(
                    pt, rng, s_pos, prs, used_verbal,
                    allow_coda_c=True, prefer_thematic=True, allow_replace_vowel=allow_replace,
                )
    if m.verb_agreement == "polypersonal":
        o_pos = "prefix" if m.affix_position != "strongly_suffixing" else "suffix"
        for prs in persons:
            if prs == "3SG" and rng.bernoulli(0.65):
                object_affixes[prs] = AffixForm([], "zero", f"{prs}.OBJ", "Ø", "/Ø/", mode="zero")
            else:
                object_affixes[prs] = _make_compact_affix(
                    pt, rng, o_pos, f"{prs}.OBJ", used_verbal,
                    allow_coda_c=True, prefer_thematic=True, allow_replace_vowel=allow_replace,
                )

    # Fusional Verb Conjugation Classes: Structured Tense-Stem Alternation × Compact Person Endings!
    # (Models Latin/Spanish/Greek/German/Russian/Celtic — compact, recognizable, NEVER random multi-syllable soup!)
    fusional_verb_paradigms: dict[int, dict[tuple[str, str], AffixForm]] = {}
    if m.morph_type == "fusional" and m.verb_agreement != "none":
        v_pos = "suffix" if m.affix_position != "strongly_prefixing" else "prefix"
        t_list = tenses or ["PRS"]
        for ccls in range(1, int(m.conjugation_classes) + 1):
            c_used: set[str] = set()
            # Generate 1 coherent, ultra-compact set of base person endings for this conjugation class!
            base_person_endings: dict[str, AffixForm] = {}
            for prs in persons:
                if prs == "3SG" and (ccls == 1 or rng.bernoulli(0.55)):
                    base_person_endings[prs] = AffixForm([], "zero", prs, "Ø", "/Ø/", mode="zero")
                else:
                    base_person_endings[prs] = _make_compact_affix(
                        pt, rng, v_pos, prs, c_used,
                        allow_coda_c=True, prefer_thematic=True, allow_replace_vowel=allow_replace,
                    )

            table: dict[tuple[str, str], AffixForm] = {}
            for t_idx, tn in enumerate(t_list):
                is_unmarked_t = tn in ("PRS", "NPST", "NFUT") or t_idx == 0
                # Choose this tense's stem-modification mechanism (if mod_rate > 0), else compact distinct endings!
                t_mut_mode = ""
                t_mut_param = ""
                if not is_unmarked_t and mod_rate > 0.0:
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

                for prs in persons:
                    lbl = f"{tn}.{prs}"
                    if is_unmarked_t:
                        p_af = base_person_endings[prs]
                        table[(tn, prs)] = AffixForm(
                            list(p_af.syllables), p_af.position, lbl, p_af.ortho, p_af.ipa,
                            mode=p_af.mode, mutation_param=p_af.mutation_param,
                        )
                    elif t_mut_mode:
                        # Stem-mutated tense + compact person suffix (e.g. speak\PST-2SG = pochas, 3SG = pocha)!
                        p_af = base_person_endings[prs]
                        if p_af.position == "zero":
                            table[(tn, prs)] = _make_mutation_affix(pt, rng, t_mut_mode, t_mut_param, lbl)
                        else:
                            table[(tn, prs)] = _make_mutation_affix(pt, rng, t_mut_mode, t_mut_param, lbl, sec_af=p_af)
                    else:
                        # Suffixal tense×person portmanteau (compact thematic/coda ending!)
                        table[(tn, prs)] = _make_compact_affix(
                            pt, rng, v_pos, lbl, c_used,
                            allow_coda_c=True, prefer_thematic=True, allow_replace_vowel=allow_replace,
                        )
            fusional_verb_paradigms[ccls] = table

    # High-frequency suppletive / irregular core verbs (Bybee 1985!)
    irregular_verbs: dict[str, dict[str, list[Syllable]]] = {}
    if m.irregular_core_verbs:
        for v_gloss in ("be", "go", "come", "give", "see", "do"):
            irregular_verbs[v_gloss] = {
                "PST": pt.generate_root(rng, target_syllables=1, is_function_word=True, pos="V"),
                "FUT": pt.generate_root(rng, target_syllables=1, is_function_word=True, pos="V"),
            }

    # -----------------------------------------------------------------------
    # 5. Derivational Operator Inventory (with Allomorphy for Natural Variety!)
    # -----------------------------------------------------------------------
    derivational_affixes: dict[str, list[AffixForm]] = {}
    multi_allomorph_keys = {"agent", "action", "quality", "pertainym", "characterized_by", "instrument"}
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
    )
