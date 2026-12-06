"""Concise declarative configuration schema and typological presets for Glossopoeia."""

from __future__ import annotations

import json
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


AestheticProfile = Literal[
    "auto",
    "melodic_elvish",
    "celtic_fluid",
    "carved_guttural",
    "harsh_obsidian",
    "tonal_silk",
    "classical_marble",
    "oceanic_breeze",
    "steppe_harmonic",
    "nordic_frost",
    "neutral",
]


class PhonologyConfig(BaseModel):
    """Layer 1: Segment inventory & phonological feature system (PHOIBLE / Maddieson / Dispersion Theory)."""

    consonant_size: Literal["auto", "small", "medium_small", "average", "medium_large", "large"] = "auto"
    laryngeal_series: Literal[
        "auto",
        "plain_voiceless",
        "voiceless_voiced",
        "voiceless_aspirated",
        "three_way_asp",
        "voiceless_ejective",
        "three_way_ejective",
        "four_way_breathy",
    ] = "auto"
    extra_places: list[str] | Literal["auto"] = "auto"  # palatal, postalveolar, retroflex, uvular, pharyngeal, glottal, labial_velar
    fricative_richness: Literal["auto", "minimal", "moderate", "rich"] = "auto"
    affricates: Literal["auto", "none", "sibilant", "rich"] = "auto"
    liquids: Literal["auto", "single", "r_l_pair", "rich"] = "auto"
    secondary_articulation: Literal["auto", "none", "palatalized", "labialized", "emphatic"] = "auto"
    allow_natural_gaps: bool | Literal["auto"] = "auto"  # e.g., missing /p/ or /g/ (Maddieson WALS 5A)

    vowel_system: Literal[
        "auto",
        "3_triangular",
        "4_asymmetric",
        "5_classic",
        "6_central",
        "7_atr_mid",
        "7_front_rounded",
        "8_front_rounded",
        "9_rich",
        "3_vertical",
    ] = "auto"
    vowel_length: bool | Literal["auto"] = "auto"
    vowel_nasality: bool | Literal["auto"] = "auto"
    diphthongs: Literal["auto", "none", "falling", "rich"] = "auto"

    # Optional explicit IPA overrides (if provided, used directly and still validated!)
    custom_consonants: list[str] | None = None
    custom_vowels: list[str] | None = None


class PhonotacticsConfig(BaseModel):
    """Layer 2: Syllable structure, sonority sequencing, prosody, harmony, and sandhi."""

    syllable_complexity: Literal["auto", "simple", "moderate", "complex", "very_complex"] = "auto"
    onset_clusters: Literal["auto", "none", "glide_only", "obstruent_liquid", "sibilant_plus", "free_ssp"] = "auto"
    coda_restriction: Literal["auto", "none_open", "nasals_only", "sonorants_only", "unrestricted", "clusters"] = "auto"
    min_sonority_distance: int | Literal["auto"] = "auto"  # Clements (1990) SSP threshold 1..3
    hiatus_strategy: Literal["auto", "allow", "glide_epenthesis", "vowel_elision", "coalescence"] = "auto"

    stress: Literal[
        "auto", "initial", "penultimate", "ultimate", "antepenultimate", "second", "weight_sensitive", "none"
    ] = "auto"
    tone: Literal["auto", "none", "two_level", "three_level", "contour", "pitch_accent"] = "auto"

    vowel_harmony: Literal["auto", "none", "front_back", "rounding", "atr", "height"] = "auto"
    nasal_assimilation: bool | Literal["auto"] = "auto"
    voicing_assimilation: bool | Literal["auto"] = "auto"
    palatalization: bool | Literal["auto"] = "auto"
    intervocalic_lenition: bool | Literal["auto"] = "auto"
    final_devoicing: bool | Literal["auto"] = "auto"
    unstressed_syncope: bool | Literal["auto"] = "auto"

    orthography: Literal["auto", "classic_diacritic", "digraph_practical", "nordic_celtic", "scholarly_ipa"] = "auto"
    allophony_depth: Literal["auto", "none", "minimal", "moderate", "rich"] = "auto"  # Phonemic /.../ -> surface [...] rules
    positional_asymmetry: Literal["auto", "symmetric", "moderate", "strong"] = "auto"  # Word-initial vs medial vs final constraints
    sound_symbolism: float | Literal["auto"] = "auto"  # 0.0..1.0 (Blasi et al. 2016)


STEM_MUTATION_TYPES = (
    "thematic_replacement",
    "ablaut",
    "umlaut",
    "consonant_gradation",
    "initial_mutation",
    "vowel_length_shift",
    "tone_shift",
    "subtractive",
    "broken_plural",
    "infix",
    "circumfix",
    "partial_reduplication",
)


class MorphologyConfig(BaseModel):
    """Layer 3: Morphological typology, word formation, declension, and conjugation."""

    morph_type: Literal["auto", "isolating", "agglutinative", "fusional", "polysynthetic", "templatic"] = "auto"
    inflection_strategy: Literal[
        "auto",
        "stem_replacing",
        "internal_mutation",
        "mixed_fusional",
        "suprasegmental",
        "compact_affixal",
        "analytic",
    ] = "auto"
    stem_modification_rate: float | Literal["auto"] = "auto"  # 0.0 (pure affixing) .. 1.0 (heavy internal syllable variation)
    stem_mutations: list[str] | Literal["auto"] = "auto"  # Subset of STEM_MUTATION_TYPES
    affix_position: Literal["auto", "strongly_suffixing", "weakly_suffixing", "mixed", "weakly_prefixing", "strongly_prefixing"] = "auto"
    locus_of_marking: Literal["auto", "dependent", "head", "double", "zero"] = "auto"
    fusion_degree: Literal["auto", "analytic", "concatenative", "fusional_portmanteau", "nonlinear_templatic"] = "auto"

    # Nominal declension
    number_system: Literal["auto", "none", "sg_pl", "sg_du_pl", "sg_du_tr_pl", "singulative_collective"] = "auto"
    gender_system: Literal[
        "auto", "none", "masc_fem", "masc_fem_neut", "anim_inanim", "human_anim_inanim", "noun_classes_6"
    ] = "auto"
    case_count: int | Literal["auto"] = "auto"  # 0..12 following Blake (2001) Case Hierarchy
    cases: list[str] | Literal["auto"] = "auto"  # Optional explicit case list
    definiteness: Literal[
        "auto",
        "none",
        "def_article",
        "def_article_post",
        "def_indef_articles",
        "affixal_def",
        "affixal_def_prefix",
        "affixal_def_suffix",
    ] = "auto"
    article_agreement: Literal["auto", "invariant", "number", "gender_number", "case_gender_number"] = "auto"
    stem_allomorphy: bool | Literal["auto"] = "auto"  # Phonologically conditioned V-stem vs C-stem allomorphs (Quenya/Turkish)
    declension_classes: int | Literal["auto"] = "auto"  # 1..3

    # Verbal conjugation & alignment
    alignment: Literal["auto", "nominative_accusative", "ergative_absolutive", "tripartite", "active_stative", "direct_inverse"] = "auto"
    verb_agreement: Literal["auto", "none", "subject_only", "polypersonal"] = "auto"
    gendered_pronouns: bool | Literal["auto"] = "auto"  # Dedicated 3SG.M/F(/N) pronouns (Siewierska, WALS 44A)
    verb_gender_agreement: Literal["auto", "none", "third_person", "past_only", "all_classes"] = "auto"  # Semitic 3SG.M/F, Slavic past M/F/N, Bantu class prefixes
    clusivity: bool | Literal["auto"] = "auto"  # 1PL inclusive vs exclusive (WALS 39A)
    tense_system: Literal["auto", "none", "past_nonpast", "future_nonfuture", "past_pres_fut", "remoteness_past"] = "auto"
    aspect_system: Literal["auto", "none", "pfv_ipfv", "prog_perf", "rich_aspect"] = "auto"
    mood_system: Literal["auto", "ind_imp", "ind_imp_sbjv", "ind_imp_opt_cond"] = "auto"
    evidentiality: Literal["auto", "none", "direct_indirect", "three_way", "four_way"] = "auto"
    voice_system: Literal["auto", "active_only", "passive", "antipassive", "passive_causative", "rich_valency"] = "auto"
    conjugation_classes: int | Literal["auto"] = "auto"  # 1..3
    irregular_core_verbs: bool | Literal["auto"] = "auto"

    # Word formation strategy tendencies (0.0..1.0; normalized automatically)
    derivation_rate: float | Literal["auto"] = "auto"
    compounding_rate: float | Literal["auto"] = "auto"
    colexification_rate: float | Literal["auto"] = "auto"
    reduplication_rate: float | Literal["auto"] = "auto"
    conversion_rate: float | Literal["auto"] = "auto"


class SyntaxConfig(BaseModel):
    """Layer 4: Clause & phrase word order and syntactic grammar (Greenberg / Dryer / WALS)."""

    word_order: Literal["auto", "SOV", "SVO", "VSO", "VOS", "OVS", "OSV", "free"] = "auto"
    word_order_variation: Literal[
        "auto",
        "none",
        "v2_subordinate_sov",     # Dutch / German: V2 main clauses (Adv-V-S-O / [Sub]-V-S-O) + SOV subordinate clauses
        "v2_symmetric",           # Icelandic / Yiddish / Kashmiri: V2 in both main & subordinate clauses
        "main_subordinate_split", # Main vs Subordinate split (SVO→SOV, VSO→SVO, or SOV→SVO extraposition)
        "topic_focus_fronting",   # Hungarian / Russian / Finnish pragmatic fronting (OSV / Focus-V-S)
    ] = "auto"
    adpositions: Literal["auto", "prepositions", "postpositions", "circumpositions", "none"] = "auto"
    genitive_order: Literal["auto", "GN", "NG"] = "auto"
    adjective_order: Literal["auto", "AN", "NA"] = "auto"
    demonstrative_order: Literal["auto", "DemN", "NDem"] = "auto"
    numeral_order: Literal["auto", "NumN", "NNum"] = "auto"
    relclause_order: Literal["auto", "RelN", "NRel"] = "auto"
    auxiliary_order: Literal["auto", "AuxV", "VAux"] = "auto"
    periphrastic_auxiliaries: Literal["auto", "none", "modal_only", "periphrastic_tam", "verbal_brace"] = "auto"
    ditransitive_alignment: Literal["auto", "indirective_dative", "double_object", "secundative"] = "auto"  # WALS 105A (Haspelmath 2005)
    predicative_possession: Literal["auto", "have_verb", "locational_at", "dative_to", "comitative_with"] = "auto"  # WALS 117A (Stassen 2009)
    differential_object_marking: Literal["auto", "none", "animate_only", "definite_only", "animate_and_definite"] = "auto"  # Bossong (1991); Aissen (2003)
    quirky_dative_subjects: bool | Literal["auto"] = "auto"  # Experiencer dative subjects (Icelandic/Russian/German/Georgian)
    numeral_classifiers: Literal["auto", "none", "obligatory"] = "auto"  # WALS 55A (Aikhenvald 2000; Gil 2013)
    negation_strategy: Literal[
        "auto", "preverbal_particle", "postverbal_particle", "verbal_affix", "bipartite", "negative_auxiliary"
    ] = "auto"
    polar_question: Literal[
        "auto", "particle_initial", "particle_final", "verbal_affix", "inversion", "intonation"
    ] = "auto"
    copula_strategy: Literal["auto", "overt", "zero_present", "verbalized_adj"] = "auto"
    possession_marking: Literal["auto", "dependent", "head", "double", "juxtaposition"] = "auto"
    alienable_distinction: bool | Literal["auto"] = "auto"
    pro_drop: bool | Literal["auto"] = "auto"
    adjective_agreement: Literal["auto", "none", "number", "gender_number", "case_number_gender"] = "auto"
    numeral_base: Literal["auto", "decimal", "vigesimal", "duodecimal", "quinary_decimal", "senary"] = "auto"
    # Discourse, Complex Clauses, Information Structure, Split Alignment & External Sandhi
    # (Cristofaro 2003; Haspelmath 1995; Stassen 1985 / WALS 121A; Silverstein 1976; Kaisse 1985)
    subordination_strategy: Literal["auto", "complementizer", "converb_chaining", "nominalized_clause", "paratactic_serial"] = "auto"
    topic_focus_marking: Literal["auto", "none", "topic_particle", "focus_particle", "topic_and_focus"] = "auto"
    comparative_strategy: Literal["auto", "particle_standard", "locational_ablative", "exceed_verb"] = "auto"
    split_ergativity: Literal["auto", "none", "pronoun_split", "tense_aspect_split"] = "auto"
    external_sandhi: Literal["auto", "none", "initial_mutation", "vowel_elision", "voicing_assimilation"] = "auto"


class LexiconConfig(BaseModel):
    """Layer 5: Semantic graph subtree partitioning and 10,000-word lexicon generation."""

    vocab_size: int = Field(default=10000, ge=500, le=10000)
    max_derivation_depth: int = Field(default=2, ge=1, le=3)
    target_root_ratio: float | Literal["auto"] = "auto"  # Fraction of words that start new semantic subtrees
    use_semantic_graph: bool = True
    # Conceptual Metaphor / Cultural Framing (Lakoff & Johnson 1980; Sweetser 1990; Sharifian 2008)
    metaphor_profile: Literal[
        "auto",
        "heart_celestial",   # Emotion in heart, wisdom/destiny in star/sun/light
        "maritime",          # Seafaring metaphors: sea, ship, wave, tide, shore, star
        "pastoral_steppe",   # Steppe/herding metaphors: horse, herd, wind, grass, tent
        "mountain_forest",   # Alpine/woodland metaphors: stone, mountain, tree, root, river
        "liver_earth",       # Emotion in liver (Malay hati / Basque), grounding in earth/seed
        "belly_breath",      # Character in belly (Japanese hara) & spirit in breath/wind
    ] = "auto"
    polarity_flip_rate: float | Literal["auto"] = "auto"  # 0.0..0.8 fraction of antonym pairs derived via UN- with variable direction
    # Per-Language Semantic Worldview & Word-Formation DNA (Berlin & Kay 1969; CLICS3; Urban 2012; Viberg 1983)
    lexical_strategy: Literal[
        "auto",
        "balanced",
        "compounding_heavy",   # High dvandva, bahuvrihi, verb-object & layered compounds (German / Mandarin / Navajo-like)
        "polysemy_heavy",      # Compact roots with rich 2-4 sense polysemy webs & semantic mergers
        "derivation_heavy",    # Deep derivational root families via productive affixes/templates
        "root_rich",           # Higher proportion of atomic roots with distinct nuances
        "kenning_poetic",      # Vivid figurative bahuvrihi, metaphor & ecological coinage
    ] = "auto"
    color_system: Literal[
        "auto",
        "three_term",          # Black/dark, White/light, Red/warm (Berlin & Kay Stage II)
        "five_term_grue",      # Black, White, Red, Yellow, Grue (green=blue) (Stage IIIb/IV)
        "seven_term",          # 7 basic colors; orange/purple/pink/gray compounded
        "eleven_term",         # Full basic 11-color partition
        "blue_split",          # Distinguishes deep blue vs sky/light blue (Russian siniy/goluboy)
    ] = "auto"
    polysemy_density: Literal["auto", "low", "moderate", "high"] = "auto"
    compound_linker: Literal[
        "auto",
        "bare",                # Direct juxtaposition: fire+mountain
        "linking_vowel",       # Greek/Slavic thematic interfix: fire-o-mountain
        "linking_consonant",   # German Fugen-s/-n interfix: fire-s-mountain
        "analytic_of",         # Romance/Semitic construct: mountain OF fire
    ] = "auto"
    semantic_mergers: Literal["auto", "minimal", "moderate", "extensive"] = "auto"
    custom_affixes: dict[str, str] = Field(default_factory=dict)  # Optional user overrides e.g. {"agent": "or"}


class LanguageConfig(BaseModel):
    """Complete concise configuration for generating a language deterministically."""

    name: str | Literal["auto"] = "auto"
    seed: int | str = 42
    preset: str = "auto"
    aesthetic_profile: AestheticProfile = "auto"
    phonology: PhonologyConfig = Field(default_factory=PhonologyConfig)
    phonotactics: PhonotacticsConfig = Field(default_factory=PhonotacticsConfig)
    morphology: MorphologyConfig = Field(default_factory=MorphologyConfig)
    syntax: SyntaxConfig = Field(default_factory=SyntaxConfig)
    lexicon: LexiconConfig = Field(default_factory=LexiconConfig)

    def to_concise_dict(self) -> dict[str, Any]:
        """Serialize to a clean dictionary omitting unset/default noise."""
        data = self.model_dump()
        if not data["phonology"].get("custom_consonants"):
            data["phonology"].pop("custom_consonants", None)
        if not data["phonology"].get("custom_vowels"):
            data["phonology"].pop("custom_vowels", None)
        if not data["lexicon"].get("custom_affixes"):
            data["lexicon"].pop("custom_affixes", None)
        return data

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_concise_dict(), sort_keys=False, allow_unicode=True, width=100)

    def to_json(self) -> str:
        return json.dumps(self.to_concise_dict(), indent=2, ensure_ascii=False)

    @classmethod
    def from_yaml(cls, text: str) -> "LanguageConfig":
        raw = yaml.safe_load(text) or {}
        return cls.model_validate(raw)

    @classmethod
    def from_json(cls, text: str) -> "LanguageConfig":
        raw = json.loads(text)
        return cls.model_validate(raw)


# ---------------------------------------------------------------------------
# Curated Typological Presets (grounded in real-world language families & aesthetics)
# ---------------------------------------------------------------------------

PRESETS: dict[str, dict[str, Any]] = {
    "auto": {
        "label": "Auto-Coherent (WALS & PHOIBLE Sampled)",
        "description": "Fully auto-generated typologically coherent language sampled from empirical PHOIBLE & WALS distributions.",
        "config": {},
    },
    "melodic_elvish": {
        "label": "High Melodic Stem-Inflecting (Finnic / Quenya-like)",
        "description": "Liquid- and nasal-rich melodic phonology, vowel harmony, thematic vowel endings & consonant gradation, rich local case system.",
        "config": {
            "aesthetic_profile": "melodic_elvish",
            "phonology": {
                "consonant_size": "medium_small",
                "laryngeal_series": "voiceless_voiced",
                "extra_places": ["palatal"],
                "fricative_richness": "moderate",
                "affricates": "none",
                "liquids": "rich",
                "secondary_articulation": "none",
                "vowel_system": "5_classic",
                "vowel_length": True,
                "vowel_nasality": False,
                "diphthongs": "falling",
            },
            "phonotactics": {
                "syllable_complexity": "moderate",
                "onset_clusters": "none",
                "coda_restriction": "sonorants_only",
                "hiatus_strategy": "vowel_elision",
                "stress": "penultimate",
                "tone": "none",
                "vowel_harmony": "front_back",
                "nasal_assimilation": True,
                "palatalization": False,
                "intervocalic_lenition": False,
                "orthography": "classic_diacritic",
            },
            "morphology": {
                "morph_type": "agglutinative",
                "inflection_strategy": "stem_replacing",
                "stem_modification_rate": 0.35,
                "stem_mutations": ["thematic_replacement", "consonant_gradation", "vowel_length_shift"],
                "affix_position": "strongly_suffixing",
                "locus_of_marking": "dependent",
                "number_system": "sg_du_pl",
                "gender_system": "none",
                "case_count": 8,
                "definiteness": "affixal_def_suffix",
                "article_agreement": "number",
                "stem_allomorphy": True,
                "alignment": "nominative_accusative",
                "verb_agreement": "subject_only",
                "gendered_pronouns": False,
                "verb_gender_agreement": "none",
                "clusivity": True,
                "tense_system": "past_pres_fut",
                "aspect_system": "pfv_ipfv",
                "mood_system": "ind_imp_opt_cond",
                "evidentiality": "none",
                "voice_system": "passive_causative",
            },
            "syntax": {
                "word_order": "SVO",
                "adpositions": "postpositions",
                "genitive_order": "GN",
                "adjective_order": "AN",
                "demonstrative_order": "DemN",
                "numeral_order": "NumN",
                "relclause_order": "NRel",
                "negation_strategy": "negative_auxiliary",
                "polar_question": "particle_initial",
                "numeral_base": "duodecimal",
                "subordination_strategy": "complementizer",
                "topic_focus_marking": "none",
                "comparative_strategy": "particle_standard",
                "external_sandhi": "vowel_elision",
            },
            "lexicon": {
                "metaphor_profile": "heart_celestial",
            },
        },
    },
    "celtic_sindarin": {
        "label": "Fluid Stem-Mutating VSO (Insular Celtic / Sindarin-like)",
        "description": "Soft intervocalic lenition, i-affection umlaut plurals, initial consonant mutation, ablaut verbs, VSO word order, N-Adj.",
        "config": {
            "aesthetic_profile": "celtic_fluid",
            "phonology": {
                "consonant_size": "average",
                "laryngeal_series": "voiceless_voiced",
                "extra_places": [],
                "fricative_richness": "rich",
                "affricates": "none",
                "liquids": "r_l_pair",
                "secondary_articulation": "none",
                "vowel_system": "7_front_rounded",
                "vowel_length": True,
                "vowel_nasality": False,
                "diphthongs": "falling",
            },
            "phonotactics": {
                "syllable_complexity": "moderate",
                "onset_clusters": "obstruent_liquid",
                "coda_restriction": "sonorants_only",
                "stress": "penultimate",
                "tone": "none",
                "vowel_harmony": "none",
                "intervocalic_lenition": True,
                "nasal_assimilation": True,
                "orthography": "nordic_celtic",
            },
            "morphology": {
                "morph_type": "fusional",
                "inflection_strategy": "internal_mutation",
                "stem_modification_rate": 0.72,
                "stem_mutations": ["umlaut", "initial_mutation", "ablaut", "thematic_replacement"],
                "affix_position": "weakly_suffixing",
                "locus_of_marking": "head",
                "number_system": "sg_pl",
                "gender_system": "masc_fem",
                "case_count": 3,
                "definiteness": "def_article",
                "article_agreement": "gender_number",
                "stem_allomorphy": True,
                "alignment": "nominative_accusative",
                "verb_agreement": "subject_only",
                "gendered_pronouns": True,
                "verb_gender_agreement": "none",
                "clusivity": False,
                "tense_system": "past_pres_fut",
                "aspect_system": "prog_perf",
                "mood_system": "ind_imp_sbjv",
                "evidentiality": "none",
                "voice_system": "passive",
            },
            "syntax": {
                "word_order": "VSO",
                "word_order_variation": "main_subordinate_split",
                "ditransitive_alignment": "indirective_dative",
                "predicative_possession": "locational_at",
                "adpositions": "prepositions",
                "genitive_order": "NG",
                "adjective_order": "NA",
                "demonstrative_order": "NDem",
                "numeral_order": "NumN",
                "relclause_order": "NRel",
                "negation_strategy": "preverbal_particle",
                "polar_question": "particle_initial",
                "numeral_base": "vigesimal",
                "subordination_strategy": "complementizer",
                "topic_focus_marking": "focus_particle",
                "comparative_strategy": "particle_standard",
                "external_sandhi": "initial_mutation",
            },
            "lexicon": {
                "metaphor_profile": "mountain_forest",
            },
        },
    },
    "carved_semitic": {
        "label": "Carved Root-and-Pattern (Semitic / Khuzdul-like)",
        "description": "Triconsonantal roots interleaved with vocalic transfix templates, broken plurals, internal voice/aspect vowels, 3-case declension.",
        "config": {
            "aesthetic_profile": "carved_guttural",
            "phonology": {
                "consonant_size": "medium_large",
                "laryngeal_series": "voiceless_voiced",
                "extra_places": ["uvular", "pharyngeal", "glottal"],
                "fricative_richness": "rich",
                "affricates": "none",
                "liquids": "r_l_pair",
                "secondary_articulation": "emphatic",
                "allow_natural_gaps": True,
                "vowel_system": "3_triangular",
                "vowel_length": True,
                "vowel_nasality": False,
                "diphthongs": "falling",
            },
            "phonotactics": {
                "syllable_complexity": "moderate",
                "onset_clusters": "none",
                "coda_restriction": "unrestricted",
                "stress": "weight_sensitive",
                "tone": "none",
                "vowel_harmony": "none",
                "nasal_assimilation": True,
                "orthography": "classic_diacritic",
            },
            "morphology": {
                "morph_type": "templatic",
                "inflection_strategy": "internal_mutation",
                "stem_modification_rate": 0.75,
                "stem_mutations": ["broken_plural", "ablaut", "thematic_replacement"],
                "affix_position": "mixed",
                "locus_of_marking": "double",
                "number_system": "sg_du_pl",
                "gender_system": "masc_fem",
                "case_count": 3,
                "definiteness": "affixal_def_prefix",
                "article_agreement": "invariant",
                "alignment": "nominative_accusative",
                "verb_agreement": "subject_only",
                "gendered_pronouns": True,
                "verb_gender_agreement": "third_person",
                "tense_system": "none",
                "aspect_system": "pfv_ipfv",
                "mood_system": "ind_imp_sbjv",
                "evidentiality": "none",
                "clusivity": False,
                "voice_system": "passive_causative",
            },
            "syntax": {
                "word_order": "VSO",
                "word_order_variation": "main_subordinate_split",
                "ditransitive_alignment": "indirective_dative",
                "predicative_possession": "locational_at",
                "adpositions": "prepositions",
                "genitive_order": "NG",
                "adjective_order": "NA",
                "demonstrative_order": "DemN",
                "numeral_order": "NumN",
                "relclause_order": "NRel",
                "copula_strategy": "zero_present",
                "possession_marking": "head",
                "differential_object_marking": "definite_only",
                "negation_strategy": "preverbal_particle",
                "numeral_base": "decimal",
                "subordination_strategy": "complementizer",
                "topic_focus_marking": "focus_particle",
                "comparative_strategy": "locational_ablative",
                "external_sandhi": "none",
            },
        },
    },
    "harsh_imperial": {
        "label": "Obsidian Ergative (Caucasian / Black-Speech-like)",
        "description": "Heavy dark vowels, uvulars and ejectives, consonant gradation & ablaut, punchy compact ergative-absolutive SOV grammar.",
        "config": {
            "aesthetic_profile": "harsh_obsidian",
            "phonology": {
                "consonant_size": "large",
                "laryngeal_series": "three_way_ejective",
                "extra_places": ["postalveolar", "uvular", "glottal"],
                "fricative_richness": "rich",
                "affricates": "sibilant",
                "liquids": "r_l_pair",
                "vowel_system": "4_asymmetric",
                "vowel_length": True,
                "diphthongs": "none",
            },
            "phonotactics": {
                "syllable_complexity": "complex",
                "onset_clusters": "obstruent_liquid",
                "coda_restriction": "clusters",
                "stress": "ultimate",
                "tone": "none",
                "vowel_harmony": "none",
                "voicing_assimilation": True,
                "final_devoicing": False,
                "orthography": "digraph_practical",
            },
            "morphology": {
                "morph_type": "agglutinative",
                "inflection_strategy": "compact_affixal",
                "stem_modification_rate": 0.28,
                "stem_mutations": ["consonant_gradation", "ablaut", "thematic_replacement"],
                "affix_position": "strongly_suffixing",
                "locus_of_marking": "dependent",
                "number_system": "sg_pl",
                "gender_system": "anim_inanim",
                "case_count": 7,
                "definiteness": "none",
                "alignment": "ergative_absolutive",
                "verb_agreement": "polypersonal",
                "tense_system": "past_nonpast",
                "aspect_system": "pfv_ipfv",
                "evidentiality": "direct_indirect",
                "voice_system": "antipassive",
            },
            "syntax": {
                "word_order": "SOV",
                "ditransitive_alignment": "secundative",
                "predicative_possession": "locational_at",
                "adpositions": "postpositions",
                "genitive_order": "GN",
                "adjective_order": "NA",
                "demonstrative_order": "DemN",
                "numeral_order": "NumN",
                "relclause_order": "RelN",
                "negation_strategy": "verbal_affix",
                "polar_question": "particle_final",
                "numeral_base": "vigesimal",
                "subordination_strategy": "converb_chaining",
                "topic_focus_marking": "topic_particle",
                "comparative_strategy": "locational_ablative",
                "split_ergativity": "tense_aspect_split",
                "external_sandhi": "voicing_assimilation",
            },
            "lexicon": {
                "metaphor_profile": "pastoral_steppe",
            },
        },
    },
    "tonal_analytic": {
        "label": "Silk Tonal Isolating (Sinitic / SE-Asian-like)",
        "description": "Aspirated consonant series, contour tones, tight CV(N) syllables, SVO word order, heavy compounding & CLICS3 colexification.",
        "config": {
            "aesthetic_profile": "tonal_silk",
            "phonology": {
                "consonant_size": "average",
                "laryngeal_series": "voiceless_aspirated",
                "extra_places": ["postalveolar", "palatal"],
                "fricative_richness": "moderate",
                "affricates": "sibilant",
                "liquids": "single",
                "vowel_system": "6_central",
                "vowel_length": False,
                "diphthongs": "falling",
            },
            "phonotactics": {
                "syllable_complexity": "simple",
                "onset_clusters": "glide_only",
                "coda_restriction": "nasals_only",
                "stress": "none",
                "tone": "contour",
                "vowel_harmony": "none",
                "orthography": "classic_diacritic",
            },
            "morphology": {
                "morph_type": "isolating",
                "inflection_strategy": "analytic",
                "stem_modification_rate": 0.0,
                "stem_mutations": [],
                "affix_position": "mixed",
                "locus_of_marking": "zero",
                "number_system": "none",
                "gender_system": "none",
                "case_count": 0,
                "definiteness": "none",
                "alignment": "nominative_accusative",
                "verb_agreement": "none",
                "tense_system": "none",
                "aspect_system": "rich_aspect",
                "mood_system": "ind_imp",
                "evidentiality": "none",
                "voice_system": "passive",
            },
            "syntax": {
                "word_order": "SVO",
                "adpositions": "prepositions",
                "genitive_order": "GN",
                "adjective_order": "AN",
                "demonstrative_order": "DemN",
                "numeral_order": "NumN",
                "relclause_order": "RelN",
                "negation_strategy": "preverbal_particle",
                "polar_question": "particle_final",
                "numeral_base": "decimal",
                "numeral_classifiers": "obligatory",
                "differential_object_marking": "animate_only",
                "subordination_strategy": "paratactic_serial",
                "topic_focus_marking": "topic_particle",
                "comparative_strategy": "exceed_verb",
                "external_sandhi": "none",
            },
            "lexicon": {
                "metaphor_profile": "belly_breath",
                "lexical_strategy": "polysemy_heavy",
                "color_system": "five_term_grue",
                "polysemy_density": "high",
                "compound_linker": "bare",
                "semantic_mergers": "extensive",
            },
        },
    },
    "classical_fusional": {
        "label": "Marble Classical Fusional (Indo-European / Latin-Slavic-like)",
        "description": "Thematic-vowel replacing case×number endings, strong-verb ablaut grades, subtractive genitive plurals, 3 genders, flexible SOV.",
        "config": {
            "aesthetic_profile": "classical_marble",
            "phonology": {
                "consonant_size": "average",
                "laryngeal_series": "voiceless_voiced",
                "extra_places": ["postalveolar", "palatal"],
                "fricative_richness": "moderate",
                "affricates": "sibilant",
                "liquids": "r_l_pair",
                "vowel_system": "5_classic",
                "vowel_length": True,
                "diphthongs": "falling",
            },
            "phonotactics": {
                "syllable_complexity": "complex",
                "onset_clusters": "sibilant_plus",
                "coda_restriction": "unrestricted",
                "stress": "weight_sensitive",
                "tone": "none",
                "vowel_harmony": "none",
                "nasal_assimilation": True,
                "voicing_assimilation": True,
                "palatalization": True,
                "orthography": "classic_diacritic",
            },
            "morphology": {
                "morph_type": "fusional",
                "inflection_strategy": "mixed_fusional",
                "stem_modification_rate": 0.55,
                "stem_mutations": ["thematic_replacement", "ablaut", "partial_reduplication", "subtractive"],
                "affix_position": "strongly_suffixing",
                "locus_of_marking": "dependent",
                "number_system": "sg_pl",
                "gender_system": "masc_fem_neut",
                "case_count": 6,
                "definiteness": "none",
                "declension_classes": 3,
                "alignment": "nominative_accusative",
                "verb_agreement": "subject_only",
                "gendered_pronouns": True,
                "verb_gender_agreement": "past_only",
                "clusivity": False,
                "tense_system": "past_pres_fut",
                "aspect_system": "pfv_ipfv",
                "mood_system": "ind_imp_sbjv",
                "evidentiality": "none",
                "voice_system": "passive",
                "conjugation_classes": 3,
                "irregular_core_verbs": True,
            },
            "syntax": {
                "word_order": "SOV",
                "word_order_variation": "topic_focus_fronting",
                "ditransitive_alignment": "indirective_dative",
                "predicative_possession": "dative_to",
                "quirky_dative_subjects": True,
                "differential_object_marking": "animate_only",
                "adpositions": "prepositions",
                "genitive_order": "NG",
                "adjective_order": "NA",
                "demonstrative_order": "DemN",
                "numeral_order": "NumN",
                "relclause_order": "NRel",
                "pro_drop": True,
                "adjective_agreement": "case_number_gender",
                "negation_strategy": "preverbal_particle",
                "polar_question": "particle_initial",
                "numeral_base": "decimal",
                "subordination_strategy": "nominalized_clause",
                "topic_focus_marking": "none",
                "comparative_strategy": "locational_ablative",
                "external_sandhi": "vowel_elision",
            },
            "lexicon": {
                "lexical_strategy": "derivation_heavy",
                "color_system": "seven_term",
                "compound_linker": "linking_vowel",
                "polysemy_density": "moderate",
                "semantic_mergers": "moderate",
            },
        },
    },
    "oceanic_island": {
        "label": "Archipelago Open-Syllable (Polynesian / Austronesian-like)",
        "description": "Compact consonant inventory, pure long/short 5-vowel space, strict open CV syllables, vowel-length & reduplication, VSO, clusivity.",
        "config": {
            "aesthetic_profile": "oceanic_breeze",
            "phonology": {
                "consonant_size": "small",
                "laryngeal_series": "plain_voiceless",
                "extra_places": ["glottal"],
                "fricative_richness": "minimal",
                "affricates": "none",
                "liquids": "single",
                "vowel_system": "5_classic",
                "vowel_length": True,
                "diphthongs": "falling",
            },
            "phonotactics": {
                "syllable_complexity": "simple",
                "onset_clusters": "none",
                "coda_restriction": "none_open",
                "hiatus_strategy": "allow",
                "stress": "penultimate",
                "tone": "none",
                "vowel_harmony": "none",
                "orthography": "classic_diacritic",
            },
            "morphology": {
                "morph_type": "isolating",
                "inflection_strategy": "analytic",
                "stem_modification_rate": 0.42,
                "stem_mutations": ["partial_reduplication", "infix", "vowel_length_shift"],
                "affix_position": "weakly_prefixing",
                "locus_of_marking": "dependent",
                "number_system": "sg_du_pl",
                "gender_system": "none",
                "case_count": 0,
                "definiteness": "def_indef_articles",
                "article_agreement": "number",
                "alignment": "ergative_absolutive",
                "verb_agreement": "none",
                "clusivity": True,
                "tense_system": "none",
                "aspect_system": "rich_aspect",
                "mood_system": "ind_imp",
                "evidentiality": "none",
                "reduplication_rate": 0.25,
            },
            "syntax": {
                "word_order": "VSO",
                "word_order_variation": "none",
                "ditransitive_alignment": "secundative",
                "predicative_possession": "comitative_with",
                "adpositions": "prepositions",
                "genitive_order": "NG",
                "adjective_order": "NA",
                "demonstrative_order": "NDem",
                "numeral_order": "NumN",
                "relclause_order": "NRel",
                "alienable_distinction": True,
                "negation_strategy": "preverbal_particle",
                "polar_question": "intonation",
                "numeral_base": "decimal",
                "numeral_classifiers": "obligatory",
                "differential_object_marking": "animate_only",
                "subordination_strategy": "paratactic_serial",
                "topic_focus_marking": "focus_particle",
                "comparative_strategy": "exceed_verb",
                "split_ergativity": "pronoun_split",
                "external_sandhi": "none",
            },
            "lexicon": {
                "metaphor_profile": "maritime",
                "lexical_strategy": "kenning_poetic",
                "color_system": "five_term_grue",
                "polysemy_density": "high",
                "compound_linker": "analytic_of",
                "semantic_mergers": "extensive",
            },
        },
    },
    "polysynthetic_ergative": {
        "label": "Boreal Polysynthetic (Head-Marking / Evidential-Rich)",
        "description": "Head-marking polysynthesis with compact polypersonal S+O indexing, stem quantity alternations, 3-way evidentiality, ATR harmony, SOV.",
        "config": {
            "aesthetic_profile": "steppe_harmonic",
            "phonology": {
                "consonant_size": "medium_small",
                "laryngeal_series": "voiceless_aspirated",
                "extra_places": ["uvular", "palatal"],
                "fricative_richness": "moderate",
                "affricates": "sibilant",
                "liquids": "r_l_pair",
                "vowel_system": "7_atr_mid",
                "vowel_length": True,
                "diphthongs": "none",
            },
            "phonotactics": {
                "syllable_complexity": "moderate",
                "onset_clusters": "none",
                "coda_restriction": "sonorants_only",
                "stress": "penultimate",
                "tone": "none",
                "vowel_harmony": "atr",
                "nasal_assimilation": True,
                "intervocalic_lenition": True,
                "orthography": "classic_diacritic",
            },
            "morphology": {
                "morph_type": "polysynthetic",
                "inflection_strategy": "compact_affixal",
                "stem_modification_rate": 0.22,
                "stem_mutations": ["thematic_replacement", "vowel_length_shift"],
                "affix_position": "strongly_suffixing",
                "locus_of_marking": "head",
                "number_system": "sg_du_pl",
                "gender_system": "human_anim_inanim",
                "case_count": 4,
                "definiteness": "def_article_post",
                "article_agreement": "gender_number",
                "alignment": "ergative_absolutive",
                "verb_agreement": "polypersonal",
                "gendered_pronouns": True,
                "verb_gender_agreement": "all_classes",
                "clusivity": True,
                "tense_system": "remoteness_past",
                "aspect_system": "rich_aspect",
                "mood_system": "ind_imp_opt_cond",
                "evidentiality": "three_way",
                "voice_system": "rich_valency",
            },
            "syntax": {
                "word_order": "SOV",
                "ditransitive_alignment": "secundative",
                "predicative_possession": "locational_at",
                "adpositions": "postpositions",
                "genitive_order": "GN",
                "adjective_order": "NA",
                "demonstrative_order": "DemN",
                "numeral_order": "NNum",
                "relclause_order": "RelN",
                "possession_marking": "head",
                "pro_drop": True,
                "negation_strategy": "verbal_affix",
                "polar_question": "verbal_affix",
                "numeral_base": "quinary_decimal",
                "subordination_strategy": "converb_chaining",
                "topic_focus_marking": "topic_and_focus",
                "comparative_strategy": "locational_ablative",
                "split_ergativity": "pronoun_split",
                "external_sandhi": "none",
            },
            "lexicon": {
                "metaphor_profile": "liver_earth",
            },
        },
    },
    "west_germanic_v2": {
        "label": "North Sea V2 (Dutch / German Asymmetric V2 + SOV Subordinate)",
        "description": "Verb-Second (V2) main clauses (Adv-V-S-O & [Sub]-V-S-O) paired with clause-final SOV subordinate clauses, umlaut plurals, ablaut verbs, agreeing DEF/INDF articles, and Prep+DEF contractions.",
        "config": {
            "aesthetic_profile": "celtic_fluid",
            "phonology": {
                "consonant_size": "average",
                "laryngeal_series": "voiceless_voiced",
                "extra_places": [],
                "fricative_richness": "rich",
                "affricates": "none",
                "liquids": "r_l_pair",
                "secondary_articulation": "none",
                "vowel_system": "7_front_rounded",
                "vowel_length": True,
                "vowel_nasality": False,
                "diphthongs": "falling",
            },
            "phonotactics": {
                "syllable_complexity": "complex",
                "onset_clusters": "obstruent_liquid",
                "coda_restriction": "unrestricted",
                "stress": "initial",
                "tone": "none",
                "vowel_harmony": "none",
                "final_devoicing": True,
                "nasal_assimilation": True,
                "allophony_depth": "rich",
                "positional_asymmetry": "strong",
                "orthography": "nordic_celtic",
            },
            "morphology": {
                "morph_type": "fusional",
                "inflection_strategy": "mixed_fusional",
                "stem_modification_rate": 0.55,
                "stem_mutations": ["umlaut", "ablaut", "circumfix", "thematic_replacement"],
                "affix_position": "strongly_suffixing",
                "locus_of_marking": "dependent",
                "number_system": "sg_pl",
                "gender_system": "masc_fem_neut",
                "case_count": 4,
                "definiteness": "def_indef_articles",
                "article_agreement": "case_gender_number",
                "stem_allomorphy": True,
                "alignment": "nominative_accusative",
                "verb_agreement": "subject_only",
                "gendered_pronouns": True,
                "verb_gender_agreement": "none",
                "clusivity": False,
                "tense_system": "past_pres_fut",
                "aspect_system": "none",
                "mood_system": "ind_imp_sbjv",
                "evidentiality": "none",
                "voice_system": "passive",
                "irregular_core_verbs": True,
            },
            "syntax": {
                "word_order": "SVO",
                "word_order_variation": "v2_subordinate_sov",
                "periphrastic_auxiliaries": "verbal_brace",
                "ditransitive_alignment": "indirective_dative",
                "predicative_possession": "have_verb",
                "quirky_dative_subjects": True,
                "adpositions": "prepositions",
                "genitive_order": "GN",
                "adjective_order": "AN",
                "demonstrative_order": "DemN",
                "numeral_order": "NumN",
                "relclause_order": "NRel",
                "negation_strategy": "postverbal_particle",
                "polar_question": "inversion",
                "copula_strategy": "overt",
                "possession_marking": "dependent",
                "alienable_distinction": False,
                "pro_drop": False,
                "adjective_agreement": "case_number_gender",
                "numeral_base": "decimal",
                "subordination_strategy": "complementizer",
                "topic_focus_marking": "none",
                "comparative_strategy": "particle_standard",
                "external_sandhi": "voicing_assimilation",
            },
            "lexicon": {
                "metaphor_profile": "maritime",
                "lexical_strategy": "compounding_heavy",
                "color_system": "eleven_term",
                "compound_linker": "linking_consonant",
                "polysemy_density": "low",
                "semantic_mergers": "minimal",
            },
        },
    },
}


def apply_preset(config: LanguageConfig) -> LanguageConfig:
    """Merge a named preset beneath any explicit user overrides in `config`."""
    preset_name = config.preset
    if not preset_name or preset_name == "auto" or preset_name not in PRESETS:
        return config
    preset_raw = PRESETS[preset_name]["config"]
    if not preset_raw:
        return config

    merged = config.model_dump()
    # Apply preset values wherever user left "auto" (or default)
    if merged.get("aesthetic_profile") == "auto" and "aesthetic_profile" in preset_raw:
        merged["aesthetic_profile"] = preset_raw["aesthetic_profile"]

    for section in ("phonology", "phonotactics", "morphology", "syntax", "lexicon"):
        p_sec = preset_raw.get(section, {})
        u_sec = merged.get(section, {})
        for k, v in p_sec.items():
            if u_sec.get(k) == "auto":
                u_sec[k] = v
        merged[section] = u_sec

    return LanguageConfig.model_validate(merged)
