"""Layer 4: Syntax, WALS-Conditioned Word Order Typology, Discourse Clauses, Split Ergativity & Leipzig Glosser.

Grounded in:
  - Greenberg (1963) *Some Universals of Grammar with Particular Reference to the Order of Meaningful Elements*
  - Dryer (1992) *The Greenbergian Word Order Correlations* (625-language empirical study & Branching Direction Theory)
  - Dryer & Haspelmath (2013) *WALS Online* Ch. 81-90, 112-116, 121A, 143
  - Nichols (1986) Head-Marking vs. Dependent-Marking Grammar
  - Silverstein (1976) Hierarchy of Features and Ergativity; Dixon (1994)
  - Cristofaro (2003) *Subordination*; Haspelmath (1995) *Converbs*; Aikhenvald (2006) *Serial Verb Constructions*
  - Stassen (1985) *Comparison and Universal Grammar* (WALS 121A)
  - Li & Thompson (1976) Subject & Topic; Lambrecht (1994) Information Structure
  - Kaisse (1985) *Connected Speech* (External Sandhi)
  - Hawkins (1983, 2004) Efficiency and Complexity in Grammars
  - Leipzig Glossing Rules (Comrie, Haspelmath & Bickel 2008)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import LanguageConfig, SyntaxConfig
from .data_loader import load_wals_priors
from .morphology import AffixForm, MorphologySystem
from .phonotactics import PhonotacticSystem, Syllable
from .rng import SeededRNG


@dataclass
class SyntaxSystem:
    resolved_config: SyntaxConfig
    phonotactics: PhonotacticSystem
    morphology: MorphologySystem
    # Syntactic function morphemes / particles
    neg_marker: AffixForm
    neg_marker_post: AffixForm | None        # For bipartite negation (French ne...pas style!)
    question_marker: AffixForm | None
    relativizer: AffixForm                   # Relative clause linker ("that/which")
    genitive_linker: AffixForm               # Analytic possessive / construct linker ("of")
    copula_stem: list[Syllable]
    adposition_stems: dict[str, list[Syllable]]  # e.g. in, on, to, from, with, under, for
    circumposition_post: dict[str, list[Syllable]]  # 2nd half when adpositions == "circumpositions"
    wals_harmony_score: float                # Quantifies Greenberg/Dryer cross-linguistic harmonicity
    harmony_notes: list[str]
    # Discourse, Subordination, Comparatives, Information Structure & Reflexives
    discourse_markers: dict[str, AffixForm] = field(default_factory=dict)
    # Alienable possessive classifier (Nichols 1988; WALS 59A) & Preposition+Article contractions (French du/au, German im)
    alienable_poss_marker: AffixForm | None = None
    prep_article_contractions: dict[tuple[str, str], tuple[str, str]] = field(default_factory=dict)
    # Periphrastic Auxiliaries (have/be/will/must/can) & Non-Finite Verb Forms (INF, PTCP.PST, PTCP.PRS)
    aux_stems: dict[str, list[Syllable]] = field(default_factory=dict)
    nonfinite_affixes: dict[str, AffixForm] = field(default_factory=dict)
    # Existential Verb (Japanese aru / Turkish var / Russian est'), Expletive ("it") & Indefinite Human Subject ("one")
    existential_stem: list[Syllable] = field(default_factory=list)
    expletive_pronoun: AffixForm | None = None
    indefinite_subj: AffixForm | None = None
    # Differential Object Marking (Bossong 1991; Aissen 2003) & Sortal Numeral Classifiers (Aikhenvald 2000; WALS 55A)
    dom_marker: AffixForm | None = None
    numeral_classifiers: dict[str, AffixForm] = field(default_factory=dict)

    @property
    def is_ov(self) -> bool:
        return self.resolved_config.word_order in ("SOV", "OVS", "OSV")

    @property
    def compound_head_final(self) -> bool:
        """Head-final compounds correlate strongly with GN / OV / AN headedness."""
        return self.resolved_config.genitive_order == "GN" or self.is_ov

    def to_summary_dict(self) -> dict[str, Any]:
        cfg = self.resolved_config
        np_template = self._np_template_str()
        clause_template = self._clause_template_str()
        return {
            "word_order": cfg.word_order,
            "word_order_variation": cfg.word_order_variation,
            "adpositions": cfg.adpositions,
            "genitive_order": cfg.genitive_order,
            "adjective_order": cfg.adjective_order,
            "demonstrative_order": cfg.demonstrative_order,
            "numeral_order": cfg.numeral_order,
            "relclause_order": cfg.relclause_order,
            "auxiliary_order": cfg.auxiliary_order,
            "periphrastic_auxiliaries": cfg.periphrastic_auxiliaries,
            "ditransitive_alignment": cfg.ditransitive_alignment,
            "predicative_possession": cfg.predicative_possession,
            "differential_object_marking": cfg.differential_object_marking,
            "dom_marker": (
                self.dom_marker.ortho if self.dom_marker
                else ("ACC (differential)" if cfg.differential_object_marking != "none" and "ACC" in self.morphology.cases else None)
            ),
            "quirky_dative_subjects": cfg.quirky_dative_subjects,
            "numeral_classifiers": cfg.numeral_classifiers,
            "classifier_inventory": {k: af.ortho for k, af in self.numeral_classifiers.items()},
            "existential_verb": self.phonotactics.render_word(self.existential_stem or self.copula_stem)[0],
            "expletive_pronoun": self.expletive_pronoun.ortho if self.expletive_pronoun else None,
            "indefinite_subj": self.indefinite_subj.ortho if self.indefinite_subj else None,
            "auxiliaries": {k: self.phonotactics.render_word(v)[0] for k, v in self.aux_stems.items()},
            "nonfinite_forms": {
                k: (
                    af.ortho if af.position in ("infix", "circumfix", "reduplication", "mutation")
                    else ("-" + af.ortho if af.position == "suffix" else af.ortho + "-" if af.position == "prefix" else af.ortho)
                )
                for k, af in self.nonfinite_affixes.items()
            },
            "negation_strategy": cfg.negation_strategy,
            "negation_form": (
                f"{self.neg_marker.ortho} ... {self.neg_marker_post.ortho}"
                if self.neg_marker_post
                else self.neg_marker.ortho
            ),
            "polar_question": cfg.polar_question,
            "question_form": self.question_marker.ortho if self.question_marker else "Ø (intonation/inversion)",
            "copula_strategy": cfg.copula_strategy,
            "possession_marking": cfg.possession_marking,
            "alienable_distinction": cfg.alienable_distinction,
            "pro_drop": cfg.pro_drop,
            "adjective_agreement": cfg.adjective_agreement,
            "numeral_base": cfg.numeral_base,
            "subordination_strategy": cfg.subordination_strategy,
            "topic_focus_marking": cfg.topic_focus_marking,
            "comparative_strategy": cfg.comparative_strategy,
            "split_ergativity": cfg.split_ergativity,
            "external_sandhi": cfg.external_sandhi,
            "discourse_markers": {k: af.ortho for k, af in self.discourse_markers.items()},
            "alienable_poss_marker": self.alienable_poss_marker.ortho if self.alienable_poss_marker else None,
            "prep_article_contractions": {f"{p}+{a}": v[0] for (p, a), v in list(self.prep_article_contractions.items())[:8]},
            "np_template": np_template,
            "clause_template": clause_template,
            "compound_order": "Modifier + Head" if self.compound_head_final else "Head + Modifier",
            "wals_harmony_score": self.wals_harmony_score,
            "harmony_notes": self.harmony_notes,
        }

    def _np_template_str(self) -> str:
        cfg = self.resolved_config
        pre: list[str] = []
        post: list[str] = []
        if cfg.demonstrative_order == "DemN":
            pre.append("Dem")
        else:
            post.append("Dem")
        num_lbl = "Num+Clf" if cfg.numeral_classifiers == "obligatory" else "Num"
        if cfg.numeral_order == "NumN":
            pre.append(num_lbl)
        else:
            post.append(num_lbl)
        if cfg.genitive_order == "GN":
            pre.append("Gen")
        else:
            post.append("Gen")
        if cfg.adjective_order == "AN":
            pre.append("Adj")
        else:
            post.append("Adj")
        if cfg.relclause_order == "RelN":
            pre.insert(0, "RelClause")
        else:
            post.append("RelClause")
        return " + ".join([*pre, "NOUN", *post])

    def _clause_template_str(self) -> str:
        cfg = self.resolved_config
        wo = cfg.word_order
        base = {
            "SOV": "Subject + Object + Verb",
            "SVO": "Subject + Verb + Object",
            "VSO": "Verb + Subject + Object",
            "VOS": "Verb + Object + Subject",
            "OVS": "Object + Verb + Subject",
            "OSV": "Object + Subject + Verb",
            "free": "Free / Pragmatic (Default SOV with overt Case)",
        }[wo]
        var = cfg.word_order_variation
        if var == "v2_subordinate_sov":
            base = "V2 Main (S-V-O / Adv-V-S-O / [Sub]-V-S-O) + Subordinate SOV"
        elif var == "v2_symmetric":
            base = "Symmetric V2 (S-V-O / Adv-V-S-O in Main & Subordinate)"
        elif var == "main_subordinate_split":
            sub_wo = "SOV" if wo == "SVO" else ("SVO" if wo in ("VSO", "VOS", "SOV") else wo)
            base = f"Main {wo} / Subordinate {sub_wo}"
        elif var == "topic_focus_fronting":
            base = f"{base} + Pragmatic Topic/Focus Fronting"
        adp = {
            "prepositions": "Prep + NP",
            "postpositions": "NP + Postp",
            "circumpositions": "Prep + NP + Postp",
            "none": "Case-marked NP (no adpositions)",
        }[cfg.adpositions]
        return f"{base}  |  Adpositional Phrase: {adp}"


def resolve_word_order_early(config: LanguageConfig, rng: SeededRNG) -> str:
    """Resolve core word order (WALS 81A) upfront so Morphology & Syntax harmonize naturally."""
    if config.syntax.word_order != "auto":
        return config.syntax.word_order
    # Empirical WALS 81A distribution (Dryer 2013: SOV 41%, SVO 35%, VSO 7%, VOS 2%, OVS 1%, OSV 0.5%, Free/No dominant 13.5%)
    return rng.weighted_choice({
        "SOV": 0.41,
        "SVO": 0.35,
        "VSO": 0.09,
        "VOS": 0.03,
        "OVS": 0.015,
        "OSV": 0.01,
        "free": 0.095,
    })


def _sample_from_wals_conditional(
    wals: dict[str, Any],
    table_key: str,
    cond_val: str,
    label_map: dict[str, str],
    rng: SeededRNG,
    fallback: dict[str, float],
) -> str:
    cond_block = wals.get("conditionals", {}).get(table_key, {}).get("table", {}).get(cond_val)
    if not cond_block:
        return rng.weighted_choice(fallback)
    weights: dict[str, float] = {}
    for wals_label, p in cond_block.get("probs", {}).items():
        mapped = label_map.get(wals_label)
        if mapped:
            weights[mapped] = weights.get(mapped, 0.0) + p
    if not weights:
        return rng.weighted_choice(fallback)
    return rng.weighted_choice(weights)


def generate_syntax(
    config: LanguageConfig,
    phonotactics: PhonotacticSystem,
    morphology: MorphologySystem,
    rng: SeededRNG,
    resolved_word_order: str,
) -> SyntaxSystem:
    """Build Layer 4 syntactic profile conditioned on empirical WALS 83A/81A correlations."""
    root_rng = rng
    rng = root_rng.fork("resolve")
    s = config.syntax.model_copy(deep=True)
    s.word_order = resolved_word_order  # type: ignore
    wals = load_wals_priors()
    pt = phonotactics
    morph = morphology

    # Map word order to WALS 83A ("OV" vs "VO") for Dryer (1992) correlation sampling
    if s.word_order in ("SOV", "OVS", "OSV"):
        ov_vo = "OV"
    elif s.word_order in ("SVO", "VSO", "VOS"):
        ov_vo = "VO"
    else:
        ov_vo = "No dominant order"

    # 1. Adpositions (WALS 85A | 83A — strongest Greenbergian correlation, Dryer 1992!)
    if s.adpositions == "auto":
        if len(morph.cases) >= 8 and rng.bernoulli(0.35):
            s.adpositions = "none"
        else:
            s.adpositions = _sample_from_wals_conditional(
                wals, "85A|83A", ov_vo,
                {"Postpositions": "postpositions", "Prepositions": "prepositions", "Inpositions": "circumpositions", "No adpositions": "none"},
                rng,
                {"postpositions": 0.85, "prepositions": 0.12, "circumpositions": 0.03} if ov_vo == "OV" else {"prepositions": 0.85, "postpositions": 0.12, "circumpositions": 0.03},
            )  # type: ignore

    # 2. Genitive-Noun (WALS 86A | 83A — strong correlation!)
    if s.genitive_order == "auto":
        s.genitive_order = _sample_from_wals_conditional(
            wals, "86A|83A", ov_vo,
            {"Genitive-Noun": "GN", "Noun-Genitive": "NG"},
            rng,
            {"GN": 0.85, "NG": 0.15} if ov_vo == "OV" else {"NG": 0.72, "GN": 0.28},
        )  # type: ignore

    # 3. Adjective-Noun (WALS 87A | 83A — famously weaker correlation per Dryer 1992!)
    if s.adjective_order == "auto":
        s.adjective_order = _sample_from_wals_conditional(
            wals, "87A|83A", ov_vo,
            {"Adjective-Noun": "AN", "Noun-Adjective": "NA"},
            rng,
            {"AN": 0.42, "NA": 0.58},
        )  # type: ignore

    # 4. Demonstrative-Noun (WALS 88A | 83A)
    if s.demonstrative_order == "auto":
        s.demonstrative_order = _sample_from_wals_conditional(
            wals, "88A|83A", ov_vo,
            {"Demonstrative-Noun": "DemN", "Noun-Demonstrative": "NDem"},
            rng,
            {"DemN": 0.65, "NDem": 0.35} if ov_vo == "OV" else {"DemN": 0.45, "NDem": 0.55},
        )  # type: ignore

    # 5. Numeral-Noun (WALS 89A | 83A)
    if s.numeral_order == "auto":
        s.numeral_order = _sample_from_wals_conditional(
            wals, "89A|83A", ov_vo,
            {"Numeral-Noun": "NumN", "Noun-Numeral": "NNum"},
            rng,
            {"NumN": 0.52, "NNum": 0.48},
        )  # type: ignore

    # 6. Relative Clause-Noun (WALS 90A | 83A — strong correlation in VO, mixed in OV!)
    if s.relclause_order == "auto":
        s.relclause_order = _sample_from_wals_conditional(
            wals, "90A|83A", ov_vo,
            {"Relative clause-Noun": "RelN", "Noun-Relative clause": "NRel"},
            rng,
            {"RelN": 0.58, "NRel": 0.42} if ov_vo == "OV" else {"NRel": 0.90, "RelN": 0.10},
        )  # type: ignore

    # 7. Auxiliary-Verb (Greenberg Universal 16 / Dryer 1992!)
    if s.auxiliary_order == "auto":
        s.auxiliary_order = ("VAux" if rng.bernoulli(0.84) else "AuxV") if ov_vo == "OV" else ("AuxV" if rng.bernoulli(0.86) else "VAux")

    # 8. Negation Strategy (WALS 112A & 143A)
    if s.negation_strategy == "auto":
        if morph.resolved_config.morph_type == "isolating":
            s.negation_strategy = rng.weighted_choice({"preverbal_particle": 0.62, "postverbal_particle": 0.28, "bipartite": 0.10})
        else:
            s.negation_strategy = rng.weighted_choice({
                "preverbal_particle": 0.32,
                "verbal_affix": 0.34,
                "postverbal_particle": 0.14,
                "negative_auxiliary": 0.11,
                "bipartite": 0.09,
            })

    # 9. Polar Questions (WALS 116A | 83A)
    if s.polar_question == "auto":
        s.polar_question = rng.weighted_choice({
            "particle_final": 0.38 if ov_vo == "OV" else 0.25,
            "particle_initial": 0.18 if ov_vo == "OV" else 0.34,
            "verbal_affix": 0.22 if morph.resolved_config.morph_type != "isolating" else 0.05,
            "intonation": 0.14,
            "inversion": 0.08 if s.word_order == "SVO" else 0.02,
        })

    # 10. Copula, Periphrastic Auxiliaries, Possession, Pro-Drop, Adjective Agreement, Numeral Base
    if s.copula_strategy == "auto":
        s.copula_strategy = rng.weighted_choice({"overt": 0.52, "zero_present": 0.32, "verbalized_adj": 0.16})

    if s.periphrastic_auxiliaries == "auto":
        if s.word_order_variation in ("v2_subordinate_sov", "v2_symmetric"):
            s.periphrastic_auxiliaries = rng.weighted_choice({"verbal_brace": 0.85, "periphrastic_tam": 0.15})
        elif morph.resolved_config.morph_type in ("fusional", "isolating"):
            s.periphrastic_auxiliaries = rng.weighted_choice({"periphrastic_tam": 0.65, "modal_only": 0.25, "none": 0.10})
        else:
            s.periphrastic_auxiliaries = rng.weighted_choice({"modal_only": 0.48, "periphrastic_tam": 0.32, "none": 0.20})

    if s.ditransitive_alignment == "auto":
        # Haspelmath (2005, WALS 105A): ~47% indirective (DAT/to), ~25% double-object, ~28% secundative (with-theme)
        if "DAT" in morph.cases:
            s.ditransitive_alignment = rng.weighted_choice({"indirective_dative": 0.68, "secundative": 0.18, "double_object": 0.14})
        elif morph.resolved_config.morph_type in ("isolating", "polysynthetic"):
            s.ditransitive_alignment = rng.weighted_choice({"double_object": 0.44, "secundative": 0.36, "indirective_dative": 0.20})
        else:
            s.ditransitive_alignment = rng.weighted_choice({"indirective_dative": 0.48, "secundative": 0.28, "double_object": 0.24})

    if s.predicative_possession == "auto":
        # Stassen (2009, WALS 117A): ~28% have-verb, ~34% locational ("at me is"), ~20% dative ("to me is"), ~18% comitative ("I am with")
        if s.word_order_variation in ("v2_subordinate_sov", "v2_symmetric"):
            s.predicative_possession = rng.weighted_choice({"have_verb": 0.78, "dative_to": 0.12, "locational_at": 0.10})
        elif "LOC" in morph.cases or "INESS" in morph.cases:
            s.predicative_possession = rng.weighted_choice({"locational_at": 0.48, "dative_to": 0.24, "have_verb": 0.16, "comitative_with": 0.12})
        elif "DAT" in morph.cases:
            s.predicative_possession = rng.weighted_choice({"dative_to": 0.44, "have_verb": 0.30, "locational_at": 0.16, "comitative_with": 0.10})
        else:
            s.predicative_possession = rng.weighted_choice({"comitative_with": 0.34, "have_verb": 0.30, "locational_at": 0.24, "dative_to": 0.12})

    # Differential Object Marking (Bossong 1991; Aissen 2003)
    if s.differential_object_marking == "auto":
        s.differential_object_marking = rng.weighted_choice({
            "none": 0.64,
            "animate_only": 0.14,
            "definite_only": 0.12,
            "animate_and_definite": 0.10,
        })

    # Experiencer ("Quirky") Dative Subjects (Sigurðsson 2004; Verma & Mohanan 1990)
    if s.quirky_dative_subjects == "auto":
        if "DAT" in morph.cases or morph.resolved_config.morph_type == "fusional" or ov_vo == "OV":
            s.quirky_dative_subjects = rng.bernoulli(0.34)
        else:
            s.quirky_dative_subjects = rng.bernoulli(0.12)

    # Sortal Numeral Classifiers (Aikhenvald 2000; Gil WALS 55A)
    if s.numeral_classifiers == "auto":
        if morph.resolved_config.morph_type == "isolating" or pt.resolved_config.tone != "none" or not morph.cases:
            s.numeral_classifiers = "obligatory" if rng.bernoulli(0.65) else "none"
        else:
            s.numeral_classifiers = "obligatory" if rng.bernoulli(0.16) else "none"

    if s.possession_marking == "auto":
        if morph.resolved_config.locus_of_marking == "head":
            s.possession_marking = "head"
        elif morph.resolved_config.locus_of_marking == "double":
            s.possession_marking = "double"
        elif morph.resolved_config.morph_type == "isolating":
            s.possession_marking = rng.weighted_choice({"juxtaposition": 0.55, "dependent": 0.45})
        else:
            s.possession_marking = rng.weighted_choice({"dependent": 0.55, "head": 0.25, "double": 0.12, "juxtaposition": 0.08})

    if s.alienable_distinction == "auto":
        s.alienable_distinction = rng.bernoulli(0.22)

    if s.pro_drop == "auto":
        s.pro_drop = morph.resolved_config.verb_agreement in ("subject_only", "polypersonal") and rng.bernoulli(0.78)

    if s.adjective_agreement == "auto":
        if morph.resolved_config.morph_type == "isolating":
            s.adjective_agreement = "none"
        elif morph.cases and morph.genders and morph.resolved_config.morph_type == "fusional":
            s.adjective_agreement = rng.weighted_choice({"case_number_gender": 0.65, "gender_number": 0.25, "none": 0.10})
        elif morph.genders:
            s.adjective_agreement = rng.weighted_choice({"gender_number": 0.48, "number": 0.22, "none": 0.30})
        elif len(morph.numbers) > 1:
            s.adjective_agreement = rng.weighted_choice({"number": 0.38, "none": 0.62})
        else:
            s.adjective_agreement = "none"

    if s.numeral_base == "auto":
        # Comrie (WALS 131A): Decimal ~64%, Vigesimal ~16%, Quinary-Decimal ~12%, Duodecimal/Senary ~8%
        s.numeral_base = rng.weighted_choice({
            "decimal": 0.64,
            "vigesimal": 0.16,
            "quinary_decimal": 0.11,
            "duodecimal": 0.06,
            "senary": 0.03,
        })

    # 11. Discourse, Complex Clauses, Information Structure, Split Ergativity & External Sandhi
    if s.subordination_strategy == "auto":
        if morph.resolved_config.morph_type == "isolating":
            s.subordination_strategy = rng.weighted_choice({"paratactic_serial": 0.56, "complementizer": 0.44})
        elif ov_vo == "OV":
            # Cristofaro (2003) & Haspelmath (1995): SOV languages strongly favor converbs & nominalized clauses!
            s.subordination_strategy = rng.weighted_choice({"converb_chaining": 0.48, "nominalized_clause": 0.30, "complementizer": 0.22})
        else:
            s.subordination_strategy = rng.weighted_choice({"complementizer": 0.65, "paratactic_serial": 0.22, "nominalized_clause": 0.13})

    if s.topic_focus_marking == "auto":
        if ov_vo == "OV" or morph.resolved_config.morph_type == "isolating":
            s.topic_focus_marking = rng.weighted_choice({"topic_particle": 0.38, "topic_and_focus": 0.22, "focus_particle": 0.14, "none": 0.26})
        else:
            s.topic_focus_marking = rng.weighted_choice({"none": 0.44, "focus_particle": 0.26, "topic_particle": 0.20, "topic_and_focus": 0.10})

    if s.comparative_strategy == "auto":
        # Stassen (1985; WALS Ch. 121A)
        if morph.resolved_config.morph_type == "isolating":
            s.comparative_strategy = rng.weighted_choice({"exceed_verb": 0.58, "particle_standard": 0.24, "locational_ablative": 0.18})
        elif ov_vo == "OV" or "ABL" in morph.cases or "ELAT" in morph.cases:
            s.comparative_strategy = rng.weighted_choice({"locational_ablative": 0.62, "particle_standard": 0.28, "exceed_verb": 0.10})
        else:
            s.comparative_strategy = rng.weighted_choice({"particle_standard": 0.58, "locational_ablative": 0.24, "exceed_verb": 0.18})

    if s.split_ergativity == "auto":
        # Silverstein (1976) & Dixon (1994): only active in ergative-absolutive systems
        if morph.resolved_config.alignment == "ergative_absolutive":
            s.split_ergativity = rng.weighted_choice({"pronoun_split": 0.36, "tense_aspect_split": 0.30, "none": 0.34})
        else:
            s.split_ergativity = "none"
    elif morph.resolved_config.alignment != "ergative_absolutive":
        s.split_ergativity = "none"

    if s.external_sandhi == "auto":
        muts_list = morph.resolved_config.stem_mutations if isinstance(morph.resolved_config.stem_mutations, list) else []
        if "initial_mutation" in muts_list or pt.resolved_config.intervocalic_lenition:
            s.external_sandhi = rng.weighted_choice({"initial_mutation": 0.46, "vowel_elision": 0.24, "none": 0.30})
        elif pt.resolved_config.voicing_assimilation:
            s.external_sandhi = rng.weighted_choice({"voicing_assimilation": 0.36, "vowel_elision": 0.24, "none": 0.40})
        else:
            s.external_sandhi = rng.weighted_choice({"none": 0.50, "vowel_elision": 0.30, "voicing_assimilation": 0.12, "initial_mutation": 0.08})

    # 12. Clause-Type Word-Order Alternation (Holmberg 2015 Verb-Second; Vikner 1995; Dryer WALS 81B)
    if s.word_order_variation == "auto":
        if s.word_order == "SVO":
            s.word_order_variation = rng.weighted_choice({
                "none": 0.56,
                "v2_subordinate_sov": 0.16,
                "v2_symmetric": 0.08,
                "main_subordinate_split": 0.10,
                "topic_focus_fronting": 0.10,
            })
        elif s.word_order in ("VSO", "VOS"):
            s.word_order_variation = rng.weighted_choice({
                "none": 0.72,
                "main_subordinate_split": 0.20,
                "topic_focus_fronting": 0.08,
            })
        elif s.word_order == "free":
            s.word_order_variation = rng.weighted_choice({
                "topic_focus_fronting": 0.65,
                "none": 0.35,
            })
        else:  # SOV / OVS / OSV
            s.word_order_variation = rng.weighted_choice({
                "none": 0.68,
                "topic_focus_fronting": 0.18,
                "main_subordinate_split": 0.10,
                "v2_subordinate_sov": 0.04,
            })

    # -----------------------------------------------------------------------
    # Generate Crisp Syntactic Function Words & Particles
    # -----------------------------------------------------------------------
    rng = root_rng.fork("build")
    used_syn: set[str] = set()

    def make_particle(gloss: str, pos: str = "particle_pre") -> AffixForm:
        for _ in range(25):
            syls = pt.generate_root(rng, target_syllables=1, is_function_word=True, pos="ADP")
            o, ipa = pt.render_word(syls)
            if o and o not in used_syn:
                used_syn.add(o)
                return AffixForm(syls, pos, gloss, o, ipa)
        syls = pt.generate_root(rng, target_syllables=1, is_function_word=True, pos="ADP")
        o, ipa = pt.render_word(syls)
        return AffixForm(syls, pos, gloss, o, ipa)

    # Negation marker(s)
    neg_post: AffixForm | None = None
    if s.negation_strategy == "verbal_affix":
        n_pos = "suffix" if morph.resolved_config.affix_position in ("strongly_suffixing", "weakly_suffixing", "mixed") else "prefix"
        syls = pt.generate_affix(rng, short=True)
        o, ipa = pt.render_word(syls)
        neg_marker = AffixForm(syls, n_pos, "NEG", o, ipa)
    elif s.negation_strategy == "bipartite":
        neg_marker = make_particle("NEG", "particle_pre")
        neg_post = make_particle("NEG", "particle_post")
    elif s.negation_strategy == "postverbal_particle":
        neg_marker = make_particle("NEG", "particle_post")
    else:
        neg_marker = make_particle("NEG", "particle_pre")

    # Polar question marker
    q_marker: AffixForm | None = None
    if s.polar_question == "particle_initial":
        q_marker = make_particle("Q", "particle_pre")
    elif s.polar_question == "particle_final":
        q_marker = make_particle("Q", "particle_post")
    elif s.polar_question == "verbal_affix":
        q_pos = "suffix" if morph.resolved_config.affix_position != "strongly_prefixing" else "prefix"
        syls = pt.generate_affix(rng, short=True)
        o, ipa = pt.render_word(syls)
        q_marker = AffixForm(syls, q_pos, "Q", o, ipa)

    relativizer = make_particle("REL", "particle_pre")
    genitive_linker = make_particle("OF", "particle_pre")
    copula_stem = pt.generate_root(rng, target_syllables=1, is_function_word=True, pos="V")

    # Periphrastic Auxiliary Verbs (have, be, will, must, can)
    aux_stems: dict[str, list[Syllable]] = {"be": [sy.copy() for sy in copula_stem]}
    for ak in ("have", "will", "must", "can"):
        for _ in range(25):
            a_syl = pt.generate_root(rng, target_syllables=1, is_function_word=True, pos="V")
            ao, _ = pt.render_word(a_syl)
            if ao and ao not in used_syn:
                used_syn.add(ao)
                aux_stems[ak] = a_syl
                break
        if ak not in aux_stems:
            aux_stems[ak] = pt.generate_root(rng, target_syllables=1, is_function_word=True, pos="V")

    # Dedicated Existential Verb (Japanese aru / Turkish var / Spanish hay) vs shared copula
    if rng.bernoulli(0.55):
        existential_stem = pt.generate_root(rng, target_syllables=1, is_function_word=True, pos="V")
    else:
        existential_stem = [sy.copy() for sy in copula_stem]
    # Dummy expletive ("it"/"there" in non-pro-drop Germanic/French) & indefinite human "one" (German man, French on)
    expletive_pronoun = make_particle("EXPL", "particle_pre") if not s.pro_drop else None
    indefinite_subj = make_particle("INDF.SBJ", "particle_pre")

    adp_keys = ["in", "on", "to", "from", "with", "under", "for", "of", "near", "through", "about", "without"]
    adp_stems: dict[str, list[Syllable]] = {}
    circ_post: dict[str, list[Syllable]] = {}
    for k in adp_keys:
        for _ in range(25):
            syls = pt.generate_root(rng, target_syllables=1, is_function_word=True, pos="ADP")
            o, _ = pt.render_word(syls)
            if o not in used_syn:
                used_syn.add(o)
                adp_stems[k] = syls
                break
        if k not in adp_stems:
            adp_stems[k] = pt.generate_root(rng, target_syllables=1, is_function_word=True, pos="ADP")
        if s.adpositions == "circumpositions":
            circ_post[k] = pt.generate_root(rng, target_syllables=1, is_function_word=True, pos="ADP")

    # Discourse, Subordination, Converb, Topic/Focus, Comparative & Reflexive markers
    def make_affix_marker(gloss: str, pos: str = "suffix") -> AffixForm:
        for _ in range(25):
            syls, mode, param = pt.generate_compact_affix(rng, position=pos, allow_coda_c=True, prefer_thematic=False)
            if mode == "coda_c":
                o = pt.phonology.romanize_segment(param)
                ipa = f"/{param}/"
            else:
                o, ipa = pt.render_word(syls)
            if o and o not in used_syn:
                used_syn.add(o)
                return AffixForm(syls, pos, gloss, o, ipa, mode=mode, mutation_param=param)
        syls = pt.generate_affix(rng, short=True)
        o, ipa = pt.render_word(syls)
        return AffixForm(syls, pos, gloss, o, ipa)

    is_iso = morph.resolved_config.morph_type == "isolating"
    aff_dir = "suffix" if morph.resolved_config.affix_position in ("strongly_suffixing", "weakly_suffixing", "mixed") else "prefix"
    top_pos = "particle_post" if ov_vo == "OV" else "particle_pre"

    # Non-Finite Verb Forms (INF, PTCP.PST, PTCP.PRS) for Periphrastic Auxiliaries & the Verbal Brace!
    from .morphology import _make_circumfix_affix, _make_redup_affix
    mut_list = morph.resolved_config.stem_mutations if isinstance(morph.resolved_config.stem_mutations, list) else []
    nonfinite_affixes: dict[str, AffixForm] = {
        "inf": make_particle("INF", "particle_pre") if is_iso else make_affix_marker("INF", aff_dir),
    }
    if "circumfix" in mut_list and not is_iso:
        nonfinite_affixes["ptcp_pst"] = _make_circumfix_affix(pt, rng, "PTCP.PST", used_syn, compact_suffix=True)
    elif is_iso:
        nonfinite_affixes["ptcp_pst"] = make_particle("PTCP.PST", "particle_pre")
    else:
        nonfinite_affixes["ptcp_pst"] = make_affix_marker("PTCP.PST", aff_dir)
    if "partial_reduplication" in mut_list and rng.bernoulli(0.55):
        nonfinite_affixes["ptcp_prs"] = _make_redup_affix(pt, rng, "PTCP.PRS", pattern="cv_pre")
    elif is_iso:
        nonfinite_affixes["ptcp_prs"] = make_particle("PTCP.PRS", "particle_pre")
    else:
        nonfinite_affixes["ptcp_prs"] = make_affix_marker("PTCP.PRS", aff_dir)

    discourse_markers: dict[str, AffixForm] = {
        "comp": make_particle("COMP", "particle_pre"),
        "cond": make_particle("IF", "particle_pre"),
        "caus": make_particle("BECAUSE", "particle_pre"),
        "temp": make_particle("WHEN", "particle_pre"),
        "and": make_particle("AND", "particle_pre"),
        "but": make_particle("BUT", "particle_pre"),
        "or": make_particle("OR", "particle_pre"),
        "cvb_ss": make_particle("CVB.SS", "particle_post") if is_iso else make_affix_marker("CVB.SS", aff_dir),
        "cvb_ds": make_particle("CVB.DS", "particle_post") if is_iso else make_affix_marker("CVB.DS", aff_dir),
        "topic": make_particle("TOP", top_pos),
        "focus": make_particle("FOC", top_pos),
        "comp_deg": make_particle("COMP", "particle_pre") if is_iso else make_affix_marker("COMP", aff_dir),
        "sup_deg": make_particle("SUP", "particle_pre") if is_iso else make_affix_marker("SUP", aff_dir),
        "than": make_particle("THAN", "particle_pre"),
        "exceed": make_particle("EXCEED", "particle_pre"),
        "refl": make_particle("REFL", "particle_pre"),
    }

    # Alienable possessive classifier (Polynesian *tā/tō*, Fijian *no-*, Melanesian — WALS 59A!)
    alienable_poss_marker: AffixForm | None = None
    if s.alienable_distinction:
        alienable_poss_marker = make_particle("POSS.AL", "particle_pre")

    # Differential Object Marker (analytic DOM particle when language has no ACC case: Spanish a, Hebrew et, Persian rā!)
    dom_marker: AffixForm | None = None
    if s.differential_object_marking != "none" and "ACC" not in morph.cases:
        dom_marker = make_particle("DOM", "particle_post" if ov_vo == "OV" else "particle_pre")

    # Sortal Numeral Classifiers (Aikhenvald 2000; WALS 55A: HUM, ANIM, LONG, FLAT, ROUND, GEN)
    numeral_classifiers: dict[str, AffixForm] = {}
    if s.numeral_classifiers == "obligatory":
        for ck in ("HUM", "ANIM", "LONG", "FLAT", "ROUND", "GEN"):
            numeral_classifiers[ck] = make_particle(f"CLF.{ck}", "particle_pre")

    # Preposition + Article Contractions (French de+le->du, à+le->au, German in+dem->im, Spanish de+el->del!)
    prep_article_contractions: dict[tuple[str, str], tuple[str, str]] = {}
    if (
        s.adpositions == "prepositions"
        and morph.resolved_config.definiteness in ("def_article", "def_indef_articles")
        and morph.definite_marker
        and (s.external_sandhi != "none" or morph.resolved_config.morph_type == "fusional")
    ):
        def_forms = list(morph.definite_paradigm.values())[:3] if morph.definite_paradigm else [morph.definite_marker]
        seen_df: set[str] = set()
        unique_defs = [af for af in def_forms if af.ortho and not (af.ortho in seen_df or seen_df.add(af.ortho))]
        for p_key in ("in", "on", "to", "from", "of", "with"):
            if p_key not in adp_stems:
                continue
            p_syl = adp_stems[p_key][0]
            for d_af in unique_defs[:2]:
                if not d_af.syllables:
                    continue
                d_syl = d_af.syllables[0]
                # Fuse prep onset/vowel with article vowel/coda into a single crisp syllable
                # (German in+dem->im, French à+le->au, Portuguese de+o->do, Italian a+la->ala)!
                if p_syl.onset and d_syl.coda:
                    fused = [Syllable(onset=list(p_syl.onset), nucleus=d_syl.nucleus, coda=list(d_syl.coda), tone=p_syl.tone)]
                elif p_syl.onset and d_syl.onset and [d_syl.onset[0]] in pt.valid_codas:
                    fused = [Syllable(onset=list(p_syl.onset), nucleus=p_syl.nucleus, coda=[d_syl.onset[0]], tone=p_syl.tone)]
                elif p_syl.onset and not d_syl.onset and not d_syl.coda:
                    fused = [Syllable(onset=list(p_syl.onset), nucleus=d_syl.nucleus, coda=[], tone=p_syl.tone)]
                elif not p_syl.onset and d_syl.coda:
                    fused = [Syllable(onset=[], nucleus=p_syl.nucleus, coda=list(d_syl.coda), tone=p_syl.tone)]
                elif not p_syl.onset and d_syl.onset:
                    fused = [Syllable(onset=[], nucleus=p_syl.nucleus, coda=[]), Syllable(onset=list(d_syl.onset), nucleus=d_syl.nucleus, coda=[])]
                else:
                    continue
                fo, fipa = pt.render_word(pt.apply_phonological_rules(fused))
                po, _ = pt.render_word(adp_stems[p_key])
                if fo and fo != po and fo != d_af.ortho and len(fo) <= 5:
                    prep_article_contractions[(p_key, d_af.ortho)] = (fo, fipa.strip("/"))

    # -----------------------------------------------------------------------
    # Compute Greenberg / Dryer Word Order Harmony Score (0..100)
    # -----------------------------------------------------------------------
    checks: list[tuple[bool, str]] = []
    if ov_vo == "OV":
        checks.append((s.adpositions in ("postpositions", "none"), "OV + Postpositions (Greenberg Universal 4; Dryer 1992)"))
        checks.append((s.genitive_order == "GN", "OV + Genitive-Noun (Greenberg Universal 2)"))
        checks.append((s.auxiliary_order == "VAux", "OV + Verb-Auxiliary (Greenberg Universal 16)"))
        checks.append((s.relclause_order == "RelN", "OV + Relative-Noun (Dryer 1992 branching harmony)"))
        checks.append((morph.resolved_config.affix_position in ("strongly_suffixing", "weakly_suffixing"), "OV + Suffixing preference (WALS 26A)"))
    elif ov_vo == "VO":
        checks.append((s.adpositions == "prepositions", "VO + Prepositions (Greenberg Universal 3; Dryer 1992)"))
        checks.append((s.genitive_order == "NG", "VO + Noun-Genitive (Dryer 1992)"))
        checks.append((s.auxiliary_order == "AuxV", "VO + Auxiliary-Verb (Greenberg Universal 16)"))
        checks.append((s.relclause_order == "NRel", "VO + Noun-Relative (Dryer 1992)"))
        if s.word_order == "VSO":
            checks.append((s.adjective_order == "NA", "VSO + Noun-Adjective (Greenberg Universal 17)"))
    else:
        checks.append((len(morph.cases) >= 2 or morph.resolved_config.verb_agreement != "none", "Free word order supported by overt Case or Agreement (Greenberg Universal 41)"))

    harmony_hits = sum(1 for ok, _ in checks if ok)
    harmony_score = round(100.0 * (harmony_hits / max(1, len(checks))), 1)
    harmony_notes = [
        ("Harmonic: " if ok else "Disharmonic (attested exception): ") + desc
        for ok, desc in checks
    ]
    if s.word_order_variation == "v2_subordinate_sov":
        harmony_notes.append("Clause Alternation (Holmberg 2015): Asymmetric V2 in main clauses (Adv-V-S-O / [Sub]-V-S-O) + verb-final SOV in subordinate clauses (Dutch/German pattern).")
    elif s.word_order_variation == "v2_symmetric":
        harmony_notes.append("Clause Alternation (Vikner 1995): Symmetric Verb-Second (V2) across both main and subordinate clauses (Icelandic/Yiddish/Kashmiri pattern).")
    elif s.word_order_variation == "main_subordinate_split":
        sub_wo = "SOV" if s.word_order == "SVO" else ("SVO" if s.word_order in ("VSO", "VOS", "SOV") else s.word_order)
        harmony_notes.append(f"Clause Alternation: Main clauses use {s.word_order} while embedded subordinate clauses shift to {sub_wo}.")
    elif s.word_order_variation == "topic_focus_fronting":
        harmony_notes.append("Clause Alternation: Pragmatic topic/focus fronting dynamically reorders highlighted constituents to the left edge.")
    if s.periphrastic_auxiliaries == "verbal_brace":
        harmony_notes.append("Verbal Brace (Satzklammer): Finite auxiliary occupies V2 while non-finite participle/infinitive closes the right edge of main clauses (Dutch/German pattern).")
    elif s.periphrastic_auxiliaries == "periphrastic_tam":
        harmony_notes.append(f"Periphrastic Auxiliaries ({s.auxiliary_order}): Perfect (HAVE+PTCP), Progressive (BE+PTCP), Future (WILL+INF), and Modals (MUST/CAN+INF).")
    harmony_notes.append(
        f"Ditransitives (WALS 105A): `{s.ditransitive_alignment}` · Predicative Possession (WALS 117A): `{s.predicative_possession}`."
    )
    if s.differential_object_marking != "none":
        dom_desc = f"analytic `{dom_marker.ortho}`" if dom_marker else "differential `ACC` vs unmarked base case"
        harmony_notes.append(f"Differential Object Marking (Bossong 1991; Aissen 2003): `{s.differential_object_marking}` via {dom_desc}.")
    if s.quirky_dative_subjects:
        harmony_notes.append("Quirky Dative Subjects (Sigurðsson 2004): Psych/experiencer verbs (love, fear, remember, need...) mark the Experiencer in Dative/to and keep the Stimulus in Nominative/Absolutive.")
    if s.numeral_classifiers == "obligatory":
        harmony_notes.append("Numeral Classifiers (Aikhenvald 2000; WALS 55A): Obligatory 6-class sortal classifiers (HUM, ANIM, LONG, FLAT, ROUND, GEN) accompany counted nouns and suppress redundant plural marking.")

    return SyntaxSystem(
        resolved_config=s,
        phonotactics=pt,
        morphology=morph,
        neg_marker=neg_marker,
        neg_marker_post=neg_post,
        question_marker=q_marker,
        relativizer=relativizer,
        genitive_linker=genitive_linker,
        copula_stem=copula_stem,
        adposition_stems=adp_stems,
        circumposition_post=circ_post,
        wals_harmony_score=harmony_score,
        harmony_notes=harmony_notes,
        discourse_markers=discourse_markers,
        alienable_poss_marker=alienable_poss_marker,
        prep_article_contractions=prep_article_contractions,
        aux_stems=aux_stems,
        nonfinite_affixes=nonfinite_affixes,
        existential_stem=existential_stem,
        expletive_pronoun=expletive_pronoun,
        indefinite_subj=indefinite_subj,
        dom_marker=dom_marker,
        numeral_classifiers=numeral_classifiers,
    )


# ---------------------------------------------------------------------------
# Clause Realizer & Leipzig Interlinear Glosser
# ---------------------------------------------------------------------------

# Body parts & kin terms that receive direct/inalienable possession (Nichols 1988; WALS 59A)
INALIENABLE_NOUNS: set[str] = {
    "heart", "hand", "head", "eye", "blood", "bone", "name", "voice", "face",
    "mouth", "foot", "arm", "leg", "skin", "soul", "spirit", "mind", "shadow",
    "mother", "father", "brother", "sister", "child", "son", "daughter",
    "wife", "husband", "parent", "family", "friend",
}

# Uncountable / abstract nouns that omit singular indefinite articles ("wisdom", "gold", not "a wisdom")
MASS_ABSTRACT_NOUNS: set[str] = {
    "wisdom", "peace", "gold", "water", "truth", "strength", "blood", "fire",
    "air", "rain", "snow", "earth", "light", "darkness", "music", "magic",
    "love", "time", "sand", "salt", "milk", "wine", "honey", "iron", "silver",
    "wood", "stone", "grass", "ice", "wind", "victory", "freedom", "courage",
}

# Psych / Experiencer Verbs that govern Quirky Dative Subjects (Icelandic / Russian / Hindi / German)
EXPERIENCER_VERBS: set[str] = {
    "like", "love", "fear", "remember", "forget", "need", "want",
    "feel", "please", "miss", "dream", "hate", "hope",
}

# Semantic sortal noun sets for Differential Object Marking & Numeral Classifiers (Aikhenvald 2000)
HUMAN_NOUNS: set[str] = {
    "person", "man", "woman", "child", "boy", "girl", "king", "queen", "prince", "princess",
    "friend", "enemy", "warrior", "soldier", "teacher", "student", "hunter", "writer", "singer",
    "traveler", "builder", "leader", "chief", "elder", "priest", "mage", "healer", "smith",
    "mother", "father", "brother", "sister", "son", "daughter", "wife", "husband", "parent",
    "sailor", "guard", "merchant", "farmer", "messenger", "stranger", "guest", "hero", "people",
}
ANIMAL_NOUNS: set[str] = {
    "wolf", "deer", "horse", "bird", "fish", "dog", "cat", "snake", "serpent", "dragon",
    "bear", "lion", "tiger", "fox", "eagle", "hawk", "owl", "crow", "raven", "swan",
    "sheep", "goat", "cow", "bull", "boar", "stag", "hare", "rabbit", "mouse", "frog",
    "spider", "bee", "ant", "butterfly", "whale", "dolphin", "turtle", "beast", "creature", "animal",
}
LONG_NOUNS: set[str] = {
    "river", "stream", "road", "path", "trail", "way", "bridge", "sword", "blade", "knife",
    "spear", "lance", "arrow", "bow", "staff", "stick", "branch", "tree", "rope", "chain",
    "tower", "pillar", "column", "tail", "hair", "bone", "horn", "finger", "arm", "leg",
    "neck", "root", "vine", "needle", "oar", "mast", "beam", "lightning", "ray", "flute",
}
FLAT_NOUNS: set[str] = {
    "leaf", "book", "page", "paper", "letter", "scroll", "map", "shield", "cloth", "coat",
    "cloak", "robe", "flag", "banner", "sail", "lake", "sea", "ocean", "field", "meadow",
    "plain", "valley", "skin", "hide", "wing", "feather", "door", "gate", "wall", "floor",
    "roof", "mirror", "cloud", "shadow", "plank", "board", "blanket", "carpet", "mat", "table",
}
ROUND_NOUNS: set[str] = {
    "sun", "moon", "star", "stone", "rock", "boulder", "pebble", "gem", "jewel", "pearl",
    "eye", "heart", "head", "egg", "apple", "berry", "fruit", "nut", "seed", "grain",
    "wheel", "ring", "coin", "ball", "orb", "sphere", "drop", "tear", "crown", "bowl",
    "cup", "pot", "jar", "bell", "drum", "island", "hill", "mountain", "peak", "shield",
}
ANIMATE_GLOSSES: set[str] = HUMAN_NOUNS | ANIMAL_NOUNS | {"god", "spirit", "ghost", "angel", "demon", "giant"}


def is_animate_noun(gloss: str, domain: str = "", gender: str = "") -> bool:
    """Check whether a noun ranks high on Silverstein's Animacy Hierarchy (for DOM)."""
    g = gloss.lower()
    if g in ANIMATE_GLOSSES:
        return True
    if domain in ("person", "animal", "pronoun", "kinship", "society"):
        return True
    if gender in ("ANIM", "HUM", "M", "F") and g in ANIMATE_GLOSSES:
        return True
    if gender in ("ANIM", "HUM"):
        return True
    return False


def classify_noun_sortal(gloss: str, domain: str = "", gender: str = "") -> str:
    """Map a noun to one of 6 cross-linguistic sortal classifier classes (HUM/ANIM/LONG/FLAT/ROUND/GEN)."""
    g = gloss.lower()
    if g in HUMAN_NOUNS or domain in ("person", "kinship") or gender == "HUM":
        return "HUM"
    if g in ANIMAL_NOUNS or domain == "animal" or gender == "ANIM":
        return "ANIM"
    if g in LONG_NOUNS:
        return "LONG"
    if g in FLAT_NOUNS:
        return "FLAT"
    if g in ROUND_NOUNS:
        return "ROUND"
    return "GEN"


class ClauseRealizer:
    """Realizes structured semantic clauses into full orthography, IPA, segmentation & Leipzig glosses."""

    def __init__(self, syntax: SyntaxSystem, lexicon_lookup: dict[str, Any]):
        self.syn = syntax
        self.morph = syntax.morphology
        self.pt = syntax.phonotactics
        self.lex = lexicon_lookup

    def _entry(self, gloss: str) -> dict[str, Any] | None:
        return self.lex.get(gloss) or self.lex.get(gloss.lower())

    def _stem(self, gloss: str) -> list[Syllable]:
        ent = self._entry(gloss)
        if ent and ent.get("syllables"):
            return ent["syllables"]
        if gloss == "be":
            return self.syn.copula_stem
        if gloss in self.syn.adposition_stems:
            return self.syn.adposition_stems[gloss]
        return [Syllable(onset=[self.pt.phonology.consonants[0].ipa], nucleus=self.pt.phonology.vowels[0].ipa, coda=[])]

    def _word_chunk(self, gloss: str, label: str | None = None) -> dict[str, str]:
        syls = self._stem(gloss)
        o, ipa = self.pt.render_word(syls)
        return {"ortho": o, "ipa": ipa.strip("/"), "seg": o, "gloss": label or gloss}

    def _pronoun_chunk(self, person: str, case: str = "NOM") -> dict[str, str]:
        p_key = self.morph.normalize_person(person)
        if p_key not in self.morph.pronoun_stems:
            p_key = next(iter(self.morph.pronoun_stems))

        # Suppletive oblique / genitive personal pronouns (English I/me/my, he/him/his, she/her, Latin ego/me/mei!)
        sup_p = self.morph.suppletive_pronouns
        if case == "GEN" and (p_key, "GEN") in sup_p:
            o, ipa = self.pt.render_word(sup_p[(p_key, "GEN")])
            return {"ortho": o, "ipa": ipa.strip("/"), "seg": o, "gloss": f"{p_key}.GEN"}
        if case not in ("NOM", "ABS", "INT", "DIR") and (p_key, "OBL") in sup_p:
            o, ipa = self.pt.render_word(sup_p[(p_key, "OBL")])
            return {"ortho": o, "ipa": ipa.strip("/"), "seg": o, "gloss": f"{p_key}.{case}"}

        stem = self.morph.pronoun_stems[p_key]
        inf = self.morph.inflect_noun(stem, p_key, case=case, number="SG", definite=False, decl_class=1, skip_article=True)
        return {
            "ortho": inf["ortho"],
            "ipa": inf["ipa"].strip("/"),
            "seg": inf["segmented"],
            "gloss": inf["gloss"],
        }

    def _article_gloss(self, base: str, gender: str, number: str, case: str) -> str:
        agr = self.morph.resolved_config.article_agreement
        if agr == "invariant":
            return base
        parts = [base]
        if gender and "gender" in agr:
            parts.append(gender)
        if base == "DEF" and number != "SG" and "number" in agr:
            parts.append(number)
        if "case" in agr and self.morph.cases:
            parts.append(case)
        return ".".join(parts)

    def realize_np(
        self,
        noun: str,
        case: str = "NOM",
        number: str = "SG",
        definite: bool = False,
        adjective: str | None = None,
        demonstrative: str | None = None,  # "this" or "that"
        numeral: str | None = None,
        possessor_pron: str | None = None,  # e.g. "1SG" -> "my"
        possessor_np: str | None = None,    # e.g. "king" -> "king's"
        rel_clause: dict[str, str] | None = None,
    ) -> dict[str, str]:
        """Realize a full Noun Phrase respecting NP word order, case, number, gender, possession, alienability & agreeing articles."""
        cfg = self.syn.resolved_config
        mcfg = self.morph.resolved_config
        ent = self._entry(noun)
        stem = self._stem(noun)
        decl_cls = ent.get("decl_class", 1) if ent else 1
        gender = ent.get("gender", "") if ent else ""
        base_case = self.morph.cases[0] if self.morph.cases else "NOM"

        # Standalone articles (pre-NP / post-NP) are placed at the outer NP edge;
        # bound affixal definites (prefix / suffix) attach directly inside inflect_noun!
        is_standalone_art = mcfg.definiteness in ("def_article", "def_article_post", "def_indef_articles")

        # Alienable vs Inalienable Possession (Nichols 1988; Oceanic / Athabaskan / Mayan):
        #   - Inalienable nouns (body parts, kin) take tight direct head-marking when available
        #   - Alienable nouns (book, sword, house...) take an overt POSS.AL classifier/linker!
        is_inalienable = noun in INALIENABLE_NOUNS
        use_head_poss = bool(possessor_pron and (
            cfg.possession_marking in ("head", "double")
            or (cfg.alienable_distinction and is_inalienable and possessor_pron in self.morph.possessive_affixes)
        ))
        head_poss = possessor_pron if use_head_poss else ""

        # Numeral Classifiers (Aikhenvald 2000; WALS 55A): counted nouns take an obligatory
        # sortal classifier and suppress redundant nominal plural marking (Mandarin/Thai/Japanese)!
        use_clf = bool(numeral and cfg.numeral_classifiers == "obligatory" and self.syn.numeral_classifiers)
        eff_number = "SG" if use_clf else number

        n_inf = self.morph.inflect_noun(
            stem=stem,
            gloss=noun,
            case=case,
            number=eff_number,
            definite=(definite and not demonstrative),
            decl_class=decl_cls,
            gender=gender,
            possessor=head_poss,
            skip_article=is_standalone_art,
        )
        n_chunk = {
            "ortho": n_inf["ortho"],
            "ipa": n_inf["ipa"].strip("/"),
            "seg": n_inf["segmented"],
            "gloss": n_inf["gloss"],
        }

        pre: list[dict[str, str]] = []
        post: list[dict[str, str]] = []

        # Demonstrative (with number/gender/case agreement when the language agrees on modifiers!)
        if demonstrative:
            d_stem = self._stem(demonstrative)
            dem_agrees = (
                cfg.adjective_agreement != "none"
                or mcfg.morph_type == "fusional"
                or (len(self.morph.numbers) > 1 and eff_number != "SG")
            )
            if dem_agrees:
                d_case = case if cfg.adjective_agreement == "case_number_gender" else base_case
                d_gender = gender if ("gender" in cfg.adjective_agreement or mcfg.gender_system == "noun_classes_6") else ""
                d_inf = self.morph.inflect_noun(
                    d_stem, demonstrative.upper(), case=d_case, number=eff_number,
                    definite=False, decl_class=decl_cls, gender=d_gender,
                    skip_article=True, is_modifier=bool(d_gender),
                )
                d_chunk = {"ortho": d_inf["ortho"], "ipa": d_inf["ipa"].strip("/"), "seg": d_inf["segmented"], "gloss": d_inf["gloss"]}
            else:
                d_chunk = self._word_chunk(demonstrative, demonstrative.upper())
            if cfg.demonstrative_order == "DemN":
                pre.append(d_chunk)
            else:
                post.append(d_chunk)

        # Numeral (low numerals 1–3 agree in gender/case in inflecting languages, Corbett 2005;
        # obligatory sortal classifier attaches directly to numeral when numeral_classifiers == "obligatory"!)
        if numeral:
            if (
                numeral in ("one", "two", "three")
                and cfg.adjective_agreement in ("gender_number", "case_number_gender")
                and self.morph.genders
            ):
                n_case = case if cfg.adjective_agreement == "case_number_gender" else base_case
                num_inf = self.morph.inflect_noun(
                    self._stem(numeral), numeral, case=n_case, number="SG",
                    definite=False, decl_class=decl_cls, gender=gender,
                    skip_article=True, is_modifier=True,
                )
                num_chunk = {"ortho": num_inf["ortho"], "ipa": num_inf["ipa"].strip("/"), "seg": num_inf["segmented"], "gloss": num_inf["gloss"]}
            else:
                num_chunk = self._word_chunk(numeral, numeral)
            if use_clf:
                sortal_key = classify_noun_sortal(noun, domain=ent.get("domain", "") if ent else "", gender=gender)
                clf_af = self.syn.numeral_classifiers.get(sortal_key) or self.syn.numeral_classifiers.get("GEN")
                if clf_af:
                    clf_c = {"ortho": clf_af.ortho, "ipa": clf_af.ipa.strip("/"), "seg": clf_af.ortho, "gloss": f"CLF.{sortal_key}"}
                    num_chunk = self._join_chunks([num_chunk, clf_c])
            if cfg.numeral_order == "NumN":
                pre.append(num_chunk)
            else:
                post.append(num_chunk)

        # Genitive / Possessor NP or dependent pronoun (+ Alienable POSS.AL classifier!)
        gen_chunk: dict[str, str] | None = None
        if possessor_np:
            p_ent = self._entry(possessor_np)
            p_stem = self._stem(possessor_np)
            if "GEN" in self.morph.cases and cfg.possession_marking in ("dependent", "double"):
                p_inf = self.morph.inflect_noun(
                    p_stem, possessor_np, case="GEN", number="SG", definite=True,
                    decl_class=p_ent.get("decl_class", 1) if p_ent else 1,
                    gender=p_ent.get("gender", "") if p_ent else "",
                )
                gen_chunk = {"ortho": p_inf["ortho"], "ipa": p_inf["ipa"].strip("/"), "seg": p_inf["segmented"], "gloss": p_inf["gloss"]}
            elif cfg.possession_marking == "juxtaposition":
                gen_chunk = self._word_chunk(possessor_np)
            else:
                # Analytic linker "of"
                lk = self.syn.genitive_linker
                pw = self._word_chunk(possessor_np)
                if cfg.genitive_order == "NG":
                    gen_chunk = {
                        "ortho": f"{lk.ortho} {pw['ortho']}",
                        "ipa": f"{lk.ipa.strip('/')} {pw['ipa']}",
                        "seg": f"{lk.ortho} {pw['seg']}",
                        "gloss": f"GEN {pw['gloss']}",
                    }
                else:
                    gen_chunk = {
                        "ortho": f"{pw['ortho']} {lk.ortho}",
                        "ipa": f"{pw['ipa']} {lk.ipa.strip('/')}",
                        "seg": f"{pw['seg']} {lk.ortho}",
                        "gloss": f"{pw['gloss']} GEN",
                    }
        elif possessor_pron and (cfg.possession_marking in ("dependent", "double", "juxtaposition") or (cfg.alienable_distinction and not is_inalienable)):
            if not (cfg.alienable_distinction and is_inalienable and use_head_poss and cfg.possession_marking == "head"):
                p_case = "GEN" if "GEN" in self.morph.cases else base_case
                gen_chunk = self._pronoun_chunk(possessor_pron, case=p_case)

        # Alienable possessive classifier (POSS.AL) on non-body/non-kin possessed nouns!
        if cfg.alienable_distinction and not is_inalienable and (possessor_pron or possessor_np) and self.syn.alienable_poss_marker:
            al_m = self.syn.alienable_poss_marker
            al_c = {"ortho": al_m.ortho, "ipa": al_m.ipa.strip("/"), "seg": al_m.ortho, "gloss": "POSS.AL"}
            if gen_chunk:
                gen_chunk = self._join_chunks([al_c, gen_chunk] if cfg.genitive_order == "NG" else [gen_chunk, al_c])
            else:
                gen_chunk = al_c

        if gen_chunk:
            if cfg.genitive_order == "GN":
                pre.append(gen_chunk)
            else:
                post.append(gen_chunk)

        # Adjective (agrees on BOTH singular & plural for gender_number / case_number_gender!)
        if adjective:
            a_stem = self._stem(adjective)
            if cfg.adjective_agreement == "case_number_gender":
                a_inf = self.morph.inflect_noun(
                    a_stem, adjective, case=case, number=eff_number,
                    definite=False, decl_class=decl_cls, gender=gender,
                    skip_article=True, is_modifier=True,
                )
                a_chunk = {"ortho": a_inf["ortho"], "ipa": a_inf["ipa"].strip("/"), "seg": a_inf["segmented"], "gloss": a_inf["gloss"]}
            elif cfg.adjective_agreement == "gender_number":
                a_inf = self.morph.inflect_noun(
                    a_stem, adjective, case=base_case, number=eff_number,
                    definite=False, decl_class=decl_cls, gender=gender,
                    skip_article=True, is_modifier=True,
                )
                a_chunk = {"ortho": a_inf["ortho"], "ipa": a_inf["ipa"].strip("/"), "seg": a_inf["segmented"], "gloss": a_inf["gloss"]}
            elif cfg.adjective_agreement == "number" and eff_number != "SG":
                a_inf = self.morph.inflect_noun(
                    a_stem, adjective, case=base_case, number=eff_number,
                    definite=False, skip_article=True, is_modifier=True,
                )
                a_chunk = {"ortho": a_inf["ortho"], "ipa": a_inf["ipa"].strip("/"), "seg": a_inf["segmented"], "gloss": a_inf["gloss"]}
            else:
                a_chunk = self._word_chunk(adjective)
            if cfg.adjective_order == "AN":
                pre.append(a_chunk)
            else:
                post.append(a_chunk)

        # Relative Clause (e.g. "who sings" / "that shines")
        if rel_clause:
            if cfg.relclause_order == "RelN":
                pre.insert(0, rel_clause)
            else:
                post.append(rel_clause)

        all_parts = [*pre, n_chunk, *post]

        # Standalone outer-edge articles (`DEF` pre-NP / post-NP, or `INDF` for singular indefinite count nouns!)
        if is_standalone_art:
            if definite and not demonstrative:
                art = self.morph.get_definite_article(gender=gender, number=number, case=case)
                if art and art.position in ("particle_pre", "particle_post"):
                    art_c = {
                        "ortho": art.ortho,
                        "ipa": art.ipa.strip("/"),
                        "seg": art.ortho,
                        "gloss": self._article_gloss("DEF", gender, number, case),
                    }
                    if art.position == "particle_pre":
                        all_parts.insert(0, art_c)
                    else:
                        all_parts.append(art_c)
            elif (
                not definite
                and mcfg.definiteness == "def_indef_articles"
                and number == "SG"
                and noun not in MASS_ABSTRACT_NOUNS
                and not demonstrative
                and not numeral
                and not possessor_pron
                and not possessor_np
            ):
                ind = self.morph.get_indefinite_article(gender=gender, case=case)
                if ind and ind.position in ("particle_pre", "particle_post"):
                    ind_c = {
                        "ortho": ind.ortho,
                        "ipa": ind.ipa.strip("/"),
                        "seg": ind.ortho,
                        "gloss": self._article_gloss("INDF", gender, number, case),
                    }
                    if ind.position == "particle_pre":
                        all_parts.insert(0, ind_c)
                    else:
                        all_parts.append(ind_c)

        return {
            "ortho": " ".join(p["ortho"] for p in all_parts),
            "ipa": " ".join(p["ipa"] for p in all_parts),
            "seg": " ".join(p["seg"] for p in all_parts),
            "gloss": " ".join(p["gloss"] for p in all_parts),
        }

    def realize_pp(self, adposition: str, np_spec: dict[str, Any]) -> dict[str, str]:
        """Realize an Adpositional Phrase (Preposition / Postposition / Circumposition / Pure Case + Prep+DEF contractions!)."""
        cfg = self.syn.resolved_config
        adp_to_case = {
            "in": "INESS" if "INESS" in self.morph.cases else ("LOC" if "LOC" in self.morph.cases else ""),
            "on": "LOC" if "LOC" in self.morph.cases else "",
            "at": "LOC" if "LOC" in self.morph.cases else "",
            "to": "ALL" if "ALL" in self.morph.cases else ("DAT" if "DAT" in self.morph.cases else ""),
            "for": "DAT" if "DAT" in self.morph.cases else "",
            "from": "ELAT" if "ELAT" in self.morph.cases else ("ABL" if "ABL" in self.morph.cases else ""),
            "with": "INS" if "INS" in self.morph.cases else ("COM" if "COM" in self.morph.cases else ""),
        }
        mapped_case = adp_to_case.get(adposition, "")
        # If the language has the exact local case AND uses pure case (or rich local case), use case directly!
        if mapped_case and (cfg.adpositions == "none" or (mapped_case in ("DAT", "INS", "LOC", "ABL", "ALL", "INESS", "ELAT") and len(self.morph.cases) >= 6)):
            spec = dict(np_spec)
            spec["case"] = mapped_case
            return self.realize_np(**spec)

        # Otherwise combine adposition + governed NP
        gov_case = mapped_case or (self.morph.cases[1] if len(self.morph.cases) > 1 else (self.morph.cases[0] if self.morph.cases else "NOM"))
        spec = dict(np_spec)
        spec["case"] = gov_case
        np_chunk = self.realize_np(**spec)

        # Preposition + Definite Article portmanteau contraction (French du/au, German im/zum, Italian nel/al!)
        if cfg.adpositions == "prepositions" and self.syn.prep_article_contractions:
            np_o_toks = np_chunk["ortho"].split()
            np_i_toks = np_chunk["ipa"].split()
            np_s_toks = np_chunk["seg"].split()
            np_g_toks = np_chunk["gloss"].split()
            if np_o_toks and np_g_toks and np_g_toks[0].startswith("DEF"):
                ckey = (adposition, np_o_toks[0])
                if ckey in self.syn.prep_article_contractions:
                    fo, fipa = self.syn.prep_article_contractions[ckey]
                    np_o_toks[0] = fo
                    if np_i_toks:
                        np_i_toks[0] = fipa.strip("/")
                    if np_s_toks:
                        np_s_toks[0] = fo
                    np_g_toks[0] = f"{adposition.upper()}.{np_g_toks[0]}"
                    return {
                        "ortho": " ".join(np_o_toks),
                        "ipa": " ".join(np_i_toks),
                        "seg": " ".join(np_s_toks),
                        "gloss": " ".join(np_g_toks),
                    }

        adp_syls = self.syn.adposition_stems.get(adposition) or self._stem(adposition)
        ao, aipa = self.pt.render_word(adp_syls)
        adp_chunk = {"ortho": ao, "ipa": aipa.strip("/"), "seg": ao, "gloss": adposition.upper()}

        if cfg.adpositions == "postpositions":
            parts = [np_chunk, adp_chunk]
        elif cfg.adpositions == "circumpositions" and adposition in self.syn.circumposition_post:
            po, pipa = self.pt.render_word(self.syn.circumposition_post[adposition])
            post_chunk = {"ortho": po, "ipa": pipa.strip("/"), "seg": po, "gloss": adposition.upper()}
            parts = [adp_chunk, np_chunk, post_chunk]
        else:
            parts = [adp_chunk, np_chunk]

        return {
            "ortho": " ".join(p["ortho"] for p in parts),
            "ipa": " ".join(p["ipa"] for p in parts),
            "seg": " ".join(p["seg"] for p in parts),
            "gloss": " ".join(p["gloss"] for p in parts),
        }

    def _core_cases(
        self,
        transitive: bool,
        active_subject: bool = True,
        subj_is_local: bool = False,
        tense: str = "PRS",
        aspect: str = "PFV",
    ) -> tuple[str, str]:
        """Return (subject_case, object_case) honoring Alignment (WALS 98A) & Silverstein (1976) Split Ergativity."""
        al = self.morph.resolved_config.alignment
        if not self.morph.cases:
            return ("NOM", "ACC")
        if al == "nominative_accusative":
            return ("NOM", "ACC")
        if al == "ergative_absolutive":
            split = self.syn.resolved_config.split_ergativity
            # Silverstein (1976) Animacy-Hierarchy Split: 1st/2nd person pronouns align NOM-ACC!
            if split == "pronoun_split" and subj_is_local and transitive:
                obj_c = "DAT" if "DAT" in self.morph.cases else ("ERG" if "ERG" in self.morph.cases else self.morph.cases[0])
                return ("ABS", obj_c)
            # Dixon (1994) Tense/Aspect Split (Hindi/Georgian): Past/Perfective = ERG-ABS, Non-Past/Imperfective = NOM-ACC!
            if split == "tense_aspect_split" and transitive and tense not in ("PST", "REC.PST", "REM.PST") and aspect != "PERF":
                obj_c = "DAT" if "DAT" in self.morph.cases else (self.morph.cases[1] if len(self.morph.cases) > 1 else self.morph.cases[0])
                return ("ABS", obj_c)
            return ("ERG", "ABS") if transitive else ("ABS", "ABS")
        if al == "tripartite":
            return ("ERG", "ACC") if transitive else ("INT", "ACC")
        if al == "active_stative":
            return ("AGT", "PAT") if (transitive or active_subject) else ("PAT", "PAT")
        if al == "direct_inverse":
            return ("DIR", "OBV")
        return (self.morph.cases[0], self.morph.cases[-1])

    def _apply_external_sandhi(self, ortho: str, ipa: str, seg: str, gloss: str) -> tuple[str, str]:
        """
        Cross-word External Sandhi (Kaisse 1985; Celtic/Sanskrit/French):
          - initial_mutation: DEF / prepositions / genitive linker soften initial consonant of next word
          - vowel_elision: short vowel-final function word elides before vowel-initial word (lu aron -> l'aron)
          - voicing_assimilation: word-final voiceless obstruent voices before voiced obstruent
        """
        mode = self.syn.resolved_config.external_sandhi
        if mode == "none" or not ortho:
            return ortho, ipa
        words = ortho.split()
        glosses = gloss.split()
        if len(words) < 2:
            return ortho, ipa

        vowels_orth = set("aeiouyäëïöüâêîôûáéíóúàèìòùāēīōūæøœ")
        func_triggers = {"DEF", "INDF", "OF", "IN", "ON", "AT", "TO", "FROM", "WITH", "UNDER", "FOR", "NEAR", "THROUGH", "ABOUT", "WITHOUT", "COMP", "IF", "TOP", "FOC", "REL"}

        if mode == "vowel_elision":
            out_w: list[str] = []
            i = 0
            while i < len(words):
                if i + 1 < len(words):
                    w1, w2 = words[i], words[i + 1]
                    g1 = glosses[i].split("-")[0].split(".")[0] if i < len(glosses) else ""
                    if (
                        len(w1) <= 3
                        and len(w1) >= 2
                        and w1[-1].lower() in vowels_orth
                        and w2[0].lower() in vowels_orth
                        and (g1 in func_triggers or len(w1) == 2)
                    ):
                        out_w.append(w1[:-1] + "'" + w2)
                        i += 2
                        continue
                out_w.append(words[i])
                i += 1
            return " ".join(out_w), ipa

        if mode == "initial_mutation":
            # Celtic/Sindarin soft mutation after DEF / prepositions / OF (restricted to letters present in language!)
            valid_orth = set("".join(self.pt.phonology.ortho_map.values()).lower())
            soft_map = {"p": "b", "t": "d", "k": "g", "c": "g", "b": "v", "m": "v", "s": "h", "f": "v"}
            out_w = list(words)
            for i in range(len(out_w) - 1):
                g1 = glosses[i].split("-")[0].split(".")[0] if i < len(glosses) else ""
                if g1 in func_triggers and len(out_w[i + 1]) >= 3:
                    w2 = out_w[i + 1]
                    ch = w2[0].lower()
                    if ch in soft_map and soft_map[ch] in valid_orth and not w2.lower().startswith(("th", "sh", "ch", "ph", "kh", "gh", "dh")):
                        rep = soft_map[ch]
                        out_w[i + 1] = (rep.upper() if w2[0].isupper() else rep) + w2[1:]
            return " ".join(out_w), ipa

        if mode == "voicing_assimilation":
            valid_orth = set("".join(self.pt.phonology.ortho_map.values()).lower())
            voi_map = {"p": "b", "t": "d", "k": "g", "f": "v", "s": "z"}
            voiced_inits = set("bdgvz")
            out_w = list(words)
            for i in range(len(out_w) - 1):
                w1, w2 = out_w[i], out_w[i + 1]
                if len(w1) >= 2 and w1[-1].lower() in voi_map and w2[0].lower() in voiced_inits:
                    rep = voi_map[w1[-1].lower()]
                    if rep in valid_orth:
                        out_w[i] = w1[:-1] + rep
            return " ".join(out_w), ipa

        return ortho, ipa

    def _wrap_info_structure(self, chunk: dict[str, str], kind: str) -> dict[str, str]:
        """Attach Topic (`TOP`) or Focus (`FOC`) particle harmonically to an NP."""
        dm = self.syn.discourse_markers
        if kind not in dm:
            return chunk
        af = dm[kind]
        lbl = "TOP" if kind == "topic" else "FOC"
        mc = {"ortho": af.ortho, "ipa": af.ipa.strip("/"), "seg": af.ortho, "gloss": lbl}
        if af.position == "particle_post" or self.syn.is_ov:
            return self._join_chunks([chunk, mc])
        return self._join_chunks([mc, chunk])

    def _inflect_adjectival_degree(self, adj: str, degree: str = "comp") -> dict[str, str]:
        """Inflect an adjective for Comparative (`COMP`) or Superlative (`SUP`), checking Bobaljik (2012) suppletion first!"""
        key = "comp_deg" if degree == "comp" else "sup_deg"
        lbl = "COMP" if degree == "comp" else "SUP"
        sup_map = self.morph.suppletive_comparatives.get(adj, {})
        if degree in sup_map:
            o_s, ipa_s = self.pt.render_word(sup_map[degree])
            return {"ortho": o_s, "ipa": ipa_s.strip("/"), "seg": o_s, "gloss": f"{adj}\\{lbl}"}
        af = self.syn.discourse_markers.get(key)
        a_stem = self._stem(adj)
        if not af:
            return self._word_chunk(adj)
        if af.position in ("particle_pre", "particle_post"):
            ac = self._word_chunk(adj)
            mc = {"ortho": af.ortho, "ipa": af.ipa.strip("/"), "seg": af.ortho, "gloss": lbl}
            return self._join_chunks([mc, ac] if af.position == "particle_pre" else [ac, mc])
        # Affixal degree marker (-er / -est)
        cur = [s.copy() for s in a_stem]
        stem_o, _ = self.pt.render_word(a_stem)
        st = {
            "seg_stem": stem_o, "pre_particles": [], "post_particles": [],
            "seg_pre": [], "seg_post": [], "seg_pre_mut": [], "seg_muts": [],
            "gloss_pre": [], "gloss_post": [], "gloss_muts": [],
        }
        cur = self.morph._apply_inflection_marker(cur, af, lbl, st)
        res = self.morph._finalize_inflection(cur, adj, st)
        return {"ortho": res["ortho"], "ipa": res["ipa"].strip("/"), "seg": res["segmented"], "gloss": res["gloss"]}

    def _resolve_clause_word_order(
        self,
        is_subordinate: bool,
        fronted_prefield: bool,
        question: bool,
        mood: str,
        has_adverb: bool,
        has_obj: bool,
        topic: bool,
        focus: bool,
    ) -> str:
        """
        Determine effective clause word order honoring Verb-Second (Holmberg 2015; Vikner 1995),
        Main-vs-Subordinate splits (Dutch/German V2+SOV; Breton/Arabic VSO+SVO; Hindi/Persian SOV+SVO),
        pragmatic topic/focus fronting, and polar-question inversion.
        """
        cfg = self.syn.resolved_config
        base_wo = cfg.word_order
        var = cfg.word_order_variation

        if var == "v2_subordinate_sov":
            # Dutch / German Asymmetric V2: finite verb is 2nd in main clauses, final (SOV) in subordinate clauses!
            if is_subordinate:
                return "SOV"
            if question or mood == "IMP":
                return "VSO"
            if fronted_prefield:
                return "V2_INVERTED"
            if has_adverb:
                return "V2_ADV"
            return "SVO"

        if var == "v2_symmetric":
            # Icelandic / Yiddish / Kashmiri Symmetric V2: V2 in both main & subordinate clauses
            if question or mood == "IMP":
                return "VSO"
            if fronted_prefield:
                return "V2_INVERTED"
            if has_adverb:
                return "V2_ADV"
            return "SVO"

        if var == "main_subordinate_split":
            if is_subordinate:
                if base_wo == "SVO":
                    return "SOV"
                if base_wo in ("VSO", "VOS", "SOV"):
                    return "SVO"
                return base_wo
            if question and cfg.polar_question == "inversion" and base_wo == "SVO":
                return "VSO"
            return base_wo

        if var == "topic_focus_fronting":
            if not is_subordinate and not question:
                if focus and has_obj:
                    return "OSV"
                if topic and base_wo == "free" and has_obj:
                    return "SVO"
                if focus and has_adverb:
                    return "V2_ADV"
            if question and cfg.polar_question == "inversion" and base_wo == "SVO":
                return "VSO"
            return base_wo

        if question and cfg.polar_question == "inversion" and base_wo == "SVO":
            return "VSO"
        return base_wo

    def _realize_nonfinite_verb(
        self,
        v_stem: list[Syllable],
        verb: str,
        form_key: str,   # "inf" | "ptcp_pst" | "ptcp_prs"
        voice: str = "ACT",
    ) -> dict[str, str]:
        """Realize a non-finite Infinitive or Participle (e.g. Dutch/German ge-zien, see-INF, walk-PTCP.PRS)."""
        cur_v = [s.copy() for s in v_stem]
        vo, _ = self.pt.render_word(v_stem)
        st_v: dict[str, Any] = {
            "seg_stem": vo, "pre_particles": [], "post_particles": [],
            "seg_pre": [], "seg_post": [], "seg_pre_mut": [], "seg_muts": [],
            "gloss_pre": [], "gloss_post": [], "gloss_muts": [],
        }
        if voice and voice != "ACT" and voice in self.morph.voice_affixes:
            cur_v = self.morph._apply_inflection_marker(cur_v, self.morph.voice_affixes[voice], voice, st_v, is_verb=True)
        nf_af = self.syn.nonfinite_affixes.get(form_key)
        nf_lbl = {"inf": "INF", "ptcp_pst": "PTCP.PST", "ptcp_prs": "PTCP.PRS"}.get(form_key, "INF")
        if nf_af:
            cur_v = self.morph._apply_inflection_marker(cur_v, nf_af, nf_lbl, st_v, is_verb=True)
        v_res = self.morph._finalize_inflection(cur_v, verb, st_v)
        return {
            "ortho": v_res["ortho"],
            "ipa": v_res["ipa"].strip("/"),
            "seg": v_res["segmented"],
            "gloss": v_res["gloss"],
        }

    def realize_clause(
        self,
        verb: str,
        subject: dict[str, Any] | str | None = None,
        obj: dict[str, Any] | str | None = None,
        recipient: dict[str, Any] | str | None = None,  # 3rd argument for ditransitives (give, tell, show, send)!
        oblique: tuple[str, dict[str, Any]] | None = None,
        tense: str = "PRS",
        aspect: str = "PFV",
        mood: str = "IND",
        evidential: str = "",
        voice: str = "ACT",
        modal: str = "",              # "", "must", "can", "will"
        negated: bool = False,
        question: bool = False,
        adverb: str | None = None,
        predicate_adj: str | None = None,
        superlative_adj: bool = False,
        topic: bool = False,
        focus: bool = False,
        converb_mode: str = "",       # "", "ss" (same-subj), "ds" (diff-subj), "nmlz" (nominalized complement)
        is_subordinate: bool = False,
        fronted_prefield: bool = False,
        strip_punct: bool = False,
        english: str = "",
        category: str = "clause",
    ) -> dict[str, Any]:
        """Realize a complete grammatical clause with Orthography, IPA, Segmentation & Leipzig Gloss."""
        cfg = self.syn.resolved_config
        # -------------------------------------------------------------------
        # Valency-Changing Argument Reorganization (Dixon & Aikhenvald 2000)
        # -------------------------------------------------------------------
        eff_subject = subject
        eff_obj = obj
        eff_recip = recipient
        eff_oblique = oblique
        ditr_align = cfg.ditransitive_alignment

        # Ditransitive (3-Argument) Alignment (Haspelmath 2005, WALS Ch. 105A):
        #   - `secundative`: Recipient promoted to Primary Object (ACC/ABS); Theme demoted to Instrumental/"with" oblique!
        #   - `indirective_dative`: Theme = Object (ACC/ABS); Recipient = Dative/"to" oblique!
        #   - `double_object`: Both Recipient & Theme take Direct Object case (no adposition)!
        if eff_recip is not None and voice == "ACT":
            if ditr_align == "secundative":
                if eff_obj is not None and isinstance(eff_obj, dict) and eff_oblique is None:
                    eff_oblique = ("with", dict(eff_obj))
                eff_obj = eff_recip
                eff_recip = None
            elif ditr_align == "indirective_dative":
                if isinstance(eff_recip, dict) and eff_oblique is None:
                    eff_oblique = ("to", dict(eff_recip))
                    eff_recip = None
                # Pronoun recipients stay in eff_recip and get realized in DAT / "to" below!

        if voice == "PASS" and eff_obj is not None and eff_subject is not None:
            # Passive (-1): Promote Patient -> Subject (NOM/ABS); demote Agent -> Oblique (INS/ABL/'with')!
            if isinstance(eff_subject, dict):
                eff_oblique = ("with" if "INS" in self.morph.cases else "from", dict(eff_subject))
            eff_subject = eff_obj
            eff_obj = None
        elif voice == "ANTIP" and eff_obj is not None:
            # Antipassive (-1, essential in Ergative languages!): Agent shifts ERG -> ABS; Patient demotes ABS -> OBL/INS!
            if isinstance(eff_obj, dict) and eff_oblique is None:
                eff_oblique = ("with" if "INS" in self.morph.cases else "to", dict(eff_obj))
            eff_obj = None
        elif voice == "APPL" and eff_obj is None and eff_oblique is not None:
            # Applicative (+1): Promote oblique beneficiary/goal/instrument directly to Direct Object (no adposition!)
            eff_obj = dict(eff_oblique[1])
            eff_oblique = None
        elif voice == "RECP":
            # Reciprocal (-1): Plural subject acts mutually on itself; redundant object suppressed
            eff_obj = None
        elif voice == "ANTICAUS":
            # Anticausative / Middle (-1): Patient undergoes change spontaneously; external Agent suppressed
            if eff_obj is not None:
                eff_subject = eff_obj
                eff_obj = None
        elif voice == "REFL" and "REFL" in self.morph.voices:
            # Morphological verbal reflexive (-1): reflexive encoded directly on verb stem
            eff_obj = None

        eff_wo = self._resolve_clause_word_order(
            is_subordinate=is_subordinate,
            fronted_prefield=fronted_prefield,
            question=question,
            mood=mood,
            has_adverb=bool(adverb),
            has_obj=(eff_obj is not None),
            topic=topic,
            focus=focus,
        )
        eff_ov = eff_wo in ("SOV", "OSV", "OVS", "free")
        # Valency-increasing voices (CAUS, APPL) are transitive whenever an object/causee/applied-object is present;
        # Valency-decreasing voices (PASS, ANTIP, RECP, ANTICAUS, REFL) detransitivize (S takes ABS/NOM)!
        transitive = (eff_obj is not None) and voice in ("ACT", "CAUS", "APPL")
        subj_is_local = isinstance(eff_subject, str) and (eff_subject.startswith("1") or eff_subject.startswith("2"))
        subj_case, obj_case = self._core_cases(
            transitive=transitive, subj_is_local=subj_is_local, tense=tense, aspect=aspect
        )
        # In nominalized complement clauses, the embedded subject often takes Genitive (Quechua/Turkish style!)
        if converb_mode == "nmlz" and "GEN" in self.morph.cases:
            subj_case = "GEN"

        # Experiencer ("Quirky") Dative Subjects (Sigurðsson 2004; Verma & Mohanan 1990):
        # Psych/experiencer verbs (love, fear, remember, need...) mark Experiencer in DAT/to and Stimulus in NOM/ABS!
        base_case = self.morph.cases[0] if self.morph.cases else "NOM"
        is_quirky_dat = bool(
            cfg.quirky_dative_subjects
            and verb in EXPERIENCER_VERBS
            and voice == "ACT"
            and eff_subject is not None
            and not converb_mode
            and predicate_adj is None
        )
        if is_quirky_dat:
            subj_case = "DAT" if "DAT" in self.morph.cases else base_case
            obj_case = base_case

        # Differential Object Marking (DOM — Bossong 1991; Aissen 2003):
        # High-prominence objects (animate and/or definite) take ACC or analytic DOM particle; low-prominence objects stay bare!
        dom_apply_particle = False
        if (
            cfg.differential_object_marking != "none"
            and eff_obj is not None
            and voice in ("ACT", "CAUS", "APPL")
            and not is_quirky_dat
            and not (isinstance(eff_obj, str) and eff_obj == "REFL")
        ):
            if isinstance(eff_obj, str):
                obj_anim, obj_def = True, True
            else:
                o_noun = eff_obj.get("noun", "")
                o_ent = self._entry(o_noun)
                obj_anim = is_animate_noun(
                    o_noun,
                    domain=o_ent.get("domain", "") if o_ent else "",
                    gender=o_ent.get("gender", "") if o_ent else "",
                )
                obj_def = bool(
                    eff_obj.get("definite")
                    or eff_obj.get("demonstrative")
                    or eff_obj.get("possessor_pron")
                    or eff_obj.get("possessor_np")
                )
            dom_mode = cfg.differential_object_marking
            passes_dom = (
                obj_anim if dom_mode == "animate_only"
                else (obj_def if dom_mode == "definite_only" else (obj_anim and obj_def))
            )
            if self.morph.cases and ("ACC" in self.morph.cases or obj_case == "ACC"):
                if not passes_dom:
                    obj_case = base_case
            elif self.syn.dom_marker and passes_dom:
                dom_apply_particle = True

        # Resolve Subject chunk & grammatical person
        subj_person = "3SG"
        subj_gender = ""
        subj_chunk: dict[str, str] | None = None
        if isinstance(eff_subject, str):
            subj_person = eff_subject
            if eff_subject.startswith("3SG.") and "." in eff_subject:
                subj_gender = eff_subject.split(".", 1)[1]
            if is_quirky_dat or not (cfg.pro_drop and self.morph.resolved_config.verb_agreement != "none" and not question and not topic and not focus):
                subj_chunk = self._pronoun_chunk(eff_subject, case=subj_case)
                if is_quirky_dat and "DAT" not in self.morph.cases and "to" in self.syn.adposition_stems and cfg.adpositions != "none":
                    to_o, to_i = self.pt.render_word(self.syn.adposition_stems["to"])
                    to_c = {"ortho": to_o, "ipa": to_i.strip("/"), "seg": to_o, "gloss": "TO"}
                    subj_chunk = self._join_chunks([subj_chunk, to_c] if cfg.adpositions == "postpositions" else [to_c, subj_chunk])
        elif isinstance(eff_subject, dict):
            subj_person = "3PL" if eff_subject.get("number") == "PL" else "3SG"
            s_ent = self._entry(eff_subject["noun"])
            subj_gender = s_ent.get("gender", "") if s_ent else ""
            if is_quirky_dat and "DAT" not in self.morph.cases and cfg.adpositions != "none":
                subj_chunk = self.realize_pp("to", eff_subject)
            else:
                spec = dict(eff_subject)
                spec["case"] = subj_case
                subj_chunk = self.realize_np(**spec)

        if subj_chunk:
            if topic and cfg.topic_focus_marking in ("topic_particle", "topic_and_focus"):
                subj_chunk = self._wrap_info_structure(subj_chunk, "topic")
            elif focus and cfg.topic_focus_marking in ("focus_particle", "topic_and_focus"):
                subj_chunk = self._wrap_info_structure(subj_chunk, "focus")

        # Resolve Object chunk & object person
        obj_person = ""
        obj_chunk: dict[str, str] | None = None
        if isinstance(eff_obj, str):
            if eff_obj == "REFL" and "refl" in self.syn.discourse_markers:
                rf = self.syn.discourse_markers["refl"]
                obj_chunk = {"ortho": rf.ortho, "ipa": rf.ipa.strip("/"), "seg": rf.ortho, "gloss": "REFL"}
            else:
                obj_person = eff_obj
                obj_chunk = self._pronoun_chunk(eff_obj, case=obj_case)
        elif isinstance(eff_obj, dict):
            obj_person = "3PL" if eff_obj.get("number") == "PL" else "3SG"
            spec = dict(eff_obj)
            spec["case"] = obj_case
            obj_chunk = self.realize_np(**spec)

        # Analytic DOM particle (Spanish personal 'a', Hebrew 'et', Persian '-rā')
        if dom_apply_particle and obj_chunk and self.syn.dom_marker:
            dm = self.syn.dom_marker
            dm_c = {"ortho": dm.ortho, "ipa": dm.ipa.strip("/"), "seg": dm.ortho, "gloss": "DOM"}
            obj_chunk = self._join_chunks([obj_chunk, dm_c] if (dm.position == "particle_post" or eff_ov) else [dm_c, obj_chunk])

        # For Quirky Dative subjects, finite verb agrees with the Nominative Stimulus (or defaults to 3SG)!
        if is_quirky_dat:
            if isinstance(eff_obj, dict):
                subj_person = "3PL" if eff_obj.get("number") == "PL" else "3SG"
                o_ent_q = self._entry(eff_obj["noun"])
                subj_gender = o_ent_q.get("gender", "") if o_ent_q else ""
                obj_person = ""
            elif isinstance(eff_obj, str) and eff_obj != "REFL":
                subj_person = eff_obj
                subj_gender = eff_obj.split(".", 1)[1] if eff_obj.startswith("3SG.") and "." in eff_obj else ""
                obj_person = ""
            else:
                subj_person = "3SG"
                subj_gender = ""
                obj_person = ""

        # Realize Ditransitive 3rd Argument (Double-Object bare ACC/ABS or Dative Pronoun Recipient!)
        if eff_recip is not None:
            if ditr_align == "double_object":
                if isinstance(eff_recip, str):
                    recip_c = self._pronoun_chunk(eff_recip, case=obj_case)
                else:
                    r_spec = dict(eff_recip)
                    r_spec["case"] = obj_case
                    recip_c = self.realize_np(**r_spec)
                obj_chunk = self._join_chunks([recip_c, obj_chunk]) if obj_chunk else recip_c
            else:
                # Indirective dative pronoun recipient ("to me" / "1SG.DAT")
                dat_c = "DAT" if "DAT" in self.morph.cases else obj_case
                recip_c = self._pronoun_chunk(eff_recip, case=dat_c) if isinstance(eff_recip, str) else self.realize_pp("to", eff_recip)
                if dat_c != "DAT" and "to" in self.syn.adposition_stems and cfg.adpositions != "none":
                    to_o, to_i = self.pt.render_word(self.syn.adposition_stems["to"])
                    to_c = {"ortho": to_o, "ipa": to_i.strip("/"), "seg": to_o, "gloss": "TO"}
                    recip_c = self._join_chunks([recip_c, to_c] if cfg.adpositions == "postpositions" else [to_c, recip_c])
                obj_chunk = self._join_chunks([obj_chunk, recip_c] if not eff_ov else [recip_c, obj_chunk]) if obj_chunk else recip_c

        # Resolve Oblique PP
        obl_chunk: dict[str, str] | None = None
        if eff_oblique:
            obl_chunk = self.realize_pp(eff_oblique[0], eff_oblique[1])

        # Resolve Verb (or Copula + Predicate Adjective / Converb / Nominalized Verb!)
        v_ent = self._entry(verb)
        v_stem = self._stem(verb)
        c_cls = v_ent.get("conj_class", 1) if v_ent else 1

        neg_aff = self.syn.neg_marker if (negated and cfg.negation_strategy == "verbal_affix") else None
        q_aff = self.syn.question_marker if (question and cfg.polar_question == "verbal_affix") else None

        # Decide whether this clause uses a Periphrastic Auxiliary + Non-Finite Participle/Infinitive
        # (and whether it triggers the Dutch/German Verbal Brace / Celtic Aux-S-V!)
        aux_chunk: dict[str, str] | None = None
        nonfin_chunk: dict[str, str] | None = None
        p_mode = cfg.periphrastic_auxiliaries

        if not converb_mode and predicate_adj is None and p_mode != "none" and self.syn.aux_stems:
            aux_key = ""
            nf_key = ""
            aux_tense = tense
            if modal in ("must", "can", "will"):
                aux_key = modal
                nf_key = "inf"
                aux_tense = "PRS" if modal == "will" else tense
            elif p_mode in ("periphrastic_tam", "verbal_brace"):
                if aspect == "PERF":
                    aux_key = "have"
                    nf_key = "ptcp_pst"
                elif aspect == "PROG":
                    aux_key = "be"
                    nf_key = "ptcp_prs"
                elif tense == "FUT" and (p_mode == "verbal_brace" or "FUT" not in self.morph.tenses):
                    aux_key = "will"
                    nf_key = "inf"
                    aux_tense = "PRS"

            if aux_key and aux_key in self.syn.aux_stems:
                aux_stem = self.syn.aux_stems[aux_key]
                aux_inf = self.morph.inflect_verb(
                    aux_stem, f"AUX.{aux_key.upper()}", subject=subj_person, obj=obj_person,
                    tense=aux_tense, aspect="", mood=mood, evidential=evidential,
                    voice="ACT", conj_class=1, negated_affix=neg_aff, question_affix=q_aff,
                    subject_gender=subj_gender,
                )
                aux_chunk = {"ortho": aux_inf["ortho"], "ipa": aux_inf["ipa"].strip("/"), "seg": aux_inf["segmented"], "gloss": aux_inf["gloss"]}
                nonfin_chunk = self._realize_nonfinite_verb(v_stem, verb, nf_key, voice=voice)

        if aux_chunk and nonfin_chunk:
            v_chunk = aux_chunk  # Finite verb sits in finite/V2 slot!
        elif converb_mode in ("ss", "ds") and f"cvb_{converb_mode}" in self.syn.discourse_markers:
            cvb_af = self.syn.discourse_markers[f"cvb_{converb_mode}"]
            cvb_lbl = "CVB.SS" if converb_mode == "ss" else "CVB.DS"
            if cvb_af.position in ("particle_pre", "particle_post"):
                vc = self._word_chunk(verb)
                mc = {"ortho": cvb_af.ortho, "ipa": cvb_af.ipa.strip("/"), "seg": cvb_af.ortho, "gloss": cvb_lbl}
                v_chunk = self._join_chunks([vc, mc] if cvb_af.position == "particle_post" else [mc, vc])
            else:
                cur_v = [s.copy() for s in v_stem]
                vo, _ = self.pt.render_word(v_stem)
                st_v = {
                    "seg_stem": vo, "pre_particles": [], "post_particles": [],
                    "seg_pre": [], "seg_post": [], "seg_pre_mut": [], "seg_muts": [],
                    "gloss_pre": [], "gloss_post": [], "gloss_muts": [],
                }
                cur_v = self.morph._apply_inflection_marker(cur_v, cvb_af, cvb_lbl, st_v, is_verb=True)
                v_res = self.morph._finalize_inflection(cur_v, verb, st_v)
                v_chunk = {"ortho": v_res["ortho"], "ipa": v_res["ipa"].strip("/"), "seg": v_res["segmented"], "gloss": v_res["gloss"]}
        elif converb_mode == "nmlz":
            # Nominalized complement verb: verb + NMLZ derivational affix (+ ACC case if case-marked!)
            nmlz_afs = self.morph.derivational_affixes.get("action", [])
            cur_v = [s.copy() for s in v_stem]
            vo, _ = self.pt.render_word(v_stem)
            st_v = {
                "seg_stem": vo, "pre_particles": [], "post_particles": [],
                "seg_pre": [], "seg_post": [], "seg_pre_mut": [], "seg_muts": [],
                "gloss_pre": [], "gloss_post": [], "gloss_muts": [],
            }
            if nmlz_afs:
                cur_v = self.morph._apply_inflection_marker(cur_v, nmlz_afs[0], "NMLZ", st_v, is_verb=True)
            acc_c = "ACC" if "ACC" in self.morph.cases else ("ABS" if "ABS" in self.morph.cases else "")
            if acc_c and acc_c in self.morph.case_affixes:
                cur_v = self.morph._apply_inflection_marker(cur_v, self.morph.case_affixes[acc_c], acc_c, st_v)
            v_res = self.morph._finalize_inflection(cur_v, verb, st_v)
            v_chunk = {"ortho": v_res["ortho"], "ipa": v_res["ipa"].strip("/"), "seg": v_res["segmented"], "gloss": v_res["gloss"]}
        elif predicate_adj is not None:
            adj_c = self._inflect_adjectival_degree(predicate_adj, "sup") if superlative_adj else self._word_chunk(predicate_adj)
            if cfg.copula_strategy == "zero_present" and tense == "PRS" and not negated:
                v_chunk = adj_c
            elif cfg.copula_strategy == "verbalized_adj" and not superlative_adj:
                a_inf = self.morph.inflect_verb(
                    self._stem(predicate_adj), predicate_adj, subject=subj_person,
                    tense=tense, aspect=aspect, mood=mood, evidential=evidential,
                    negated_affix=neg_aff, question_affix=q_aff, subject_gender=subj_gender,
                )
                v_chunk = {"ortho": a_inf["ortho"], "ipa": a_inf["ipa"].strip("/"), "seg": a_inf["segmented"], "gloss": a_inf["gloss"]}
            else:
                cop_inf = self.morph.inflect_verb(
                    self.syn.copula_stem, "be", subject=subj_person,
                    tense=tense, aspect="", mood=mood, evidential=evidential,
                    negated_affix=neg_aff, question_affix=q_aff, subject_gender=subj_gender,
                )
                cop_c = {"ortho": cop_inf["ortho"], "ipa": cop_inf["ipa"].strip("/"), "seg": cop_inf["segmented"], "gloss": cop_inf["gloss"]}
                v_chunk = self._join_chunks([adj_c, cop_c] if eff_ov else [cop_c, adj_c])
        else:
            v_inf = self.morph.inflect_verb(
                v_stem, verb, subject=subj_person, obj=obj_person,
                tense=tense, aspect=aspect, mood=mood, evidential=evidential,
                voice=voice, conj_class=c_cls, negated_affix=neg_aff, question_affix=q_aff,
                subject_gender=subj_gender,
            )
            v_chunk = {"ortho": v_inf["ortho"], "ipa": v_inf["ipa"].strip("/"), "seg": v_inf["segmented"], "gloss": v_inf["gloss"]}

        # Wrap verb with analytic negation particles or negative auxiliary
        if negated and cfg.negation_strategy != "verbal_affix":
            nm = self.syn.neg_marker
            nc = {"ortho": nm.ortho, "ipa": nm.ipa.strip("/"), "seg": nm.ortho, "gloss": "NEG"}
            if cfg.negation_strategy == "bipartite" and self.syn.neg_marker_post:
                np2 = self.syn.neg_marker_post
                nc2 = {"ortho": np2.ortho, "ipa": np2.ipa.strip("/"), "seg": np2.ortho, "gloss": "NEG"}
                v_chunk = self._join_chunks([nc, v_chunk, nc2])
            elif cfg.negation_strategy == "postverbal_particle":
                # In V2 subordinate SOV (Dutch/German), negation precedes the clause-final verb ("dat ik niet kom")!
                if is_subordinate and eff_ov and cfg.word_order_variation == "v2_subordinate_sov":
                    v_chunk = self._join_chunks([nc, v_chunk])
                else:
                    v_chunk = self._join_chunks([v_chunk, nc])
            elif cfg.negation_strategy == "negative_auxiliary":
                neg_aux = self.morph.inflect_verb(nm.syllables, "NEG.AUX", subject=subj_person, tense=tense, subject_gender=subj_gender)
                aux_c = {"ortho": neg_aux["ortho"], "ipa": neg_aux["ipa"].strip("/"), "seg": neg_aux["segmented"], "gloss": neg_aux["gloss"]}
                v_chunk = self._join_chunks([v_chunk, aux_c] if (cfg.auxiliary_order == "VAux" or (is_subordinate and eff_ov)) else [aux_c, v_chunk])
            else:
                v_chunk = self._join_chunks([nc, v_chunk])

        adv_c: dict[str, str] | None = self._word_chunk(adverb) if adverb else None
        if adv_c and eff_wo not in ("V2_ADV", "V2_INVERTED"):
            v_chunk = self._join_chunks([adv_c, v_chunk] if eff_ov else [v_chunk, adv_c])
            adv_c = None

        # Assemble core clause constituents according to effective Word Order + Periphrastic Auxiliaries / Verbal Brace!
        wo = eff_wo
        slots: list[dict[str, str]] = []

        if aux_chunk and nonfin_chunk:
            # True Verbal Brace (Dutch/German Satzklammer): finite AUX in V2, non-finite PTCP/INF at the very end!
            use_brace = (p_mode == "verbal_brace") and not is_subordinate and wo in ("SVO", "V2_ADV", "V2_INVERTED")
            if use_brace:
                if wo == "V2_ADV":
                    # Adv + AUX(V2) + SUBJ + OBJ + OBL + V.NONFIN ("Today will the hunter the wolf see-INF")
                    for x in (adv_c, v_chunk, subj_chunk, obj_chunk, obl_chunk, nonfin_chunk):
                        if x:
                            slots.append(x)
                elif wo == "V2_INVERTED":
                    # [Sub], AUX(V2) + SUBJ + Adv + OBJ + OBL + V.NONFIN
                    for x in (v_chunk, subj_chunk, adv_c, obj_chunk, obl_chunk, nonfin_chunk):
                        if x:
                            slots.append(x)
                else:
                    # SUBJ + AUX(V2) + OBL + OBJ + V.NONFIN ("Ik heb in het bos de wolf gezien!")
                    for x in (subj_chunk, v_chunk, obl_chunk, obj_chunk, nonfin_chunk):
                        if x:
                            slots.append(x)
            elif wo in ("SOV", "free") or (is_subordinate and eff_ov):
                # OV / Subordinate SOV verb cluster at right edge: ... V.NONFIN + AUX (German/Japanese/Turkish!)
                v_cluster = self._join_chunks([nonfin_chunk, v_chunk] if (cfg.auxiliary_order == "VAux" or is_subordinate) else [v_chunk, nonfin_chunk])
                for x in (subj_chunk, obl_chunk, obj_chunk, v_cluster):
                    if x:
                        slots.append(x)
            elif wo == "VSO":
                # Celtic/Welsh Aux-S-V-O: finite AUX in V1, non-finite main verb after Subject!
                for x in (v_chunk, subj_chunk, nonfin_chunk, obj_chunk, obl_chunk):
                    if x:
                        slots.append(x)
            else:
                # Standard SVO / VO periphrastic: Aux + NonFin adjacent (English/French/Spanish "has seen")
                v_pair = self._join_chunks([v_chunk, nonfin_chunk] if cfg.auxiliary_order == "AuxV" else [nonfin_chunk, v_chunk])
                if wo == "V2_ADV":
                    for x in (adv_c, v_pair, subj_chunk, obj_chunk, obl_chunk):
                        if x:
                            slots.append(x)
                elif wo == "V2_INVERTED":
                    for x in (v_pair, subj_chunk, adv_c, obj_chunk, obl_chunk):
                        if x:
                            slots.append(x)
                elif wo == "VOS":
                    for x in (v_pair, obj_chunk, subj_chunk, obl_chunk):
                        if x:
                            slots.append(x)
                elif wo == "OVS":
                    for x in (obj_chunk, obl_chunk, v_pair, subj_chunk):
                        if x:
                            slots.append(x)
                elif wo == "OSV":
                    for x in (obj_chunk, subj_chunk, obl_chunk, v_pair):
                        if x:
                            slots.append(x)
                else:  # SVO
                    for x in (subj_chunk, v_pair, obj_chunk, obl_chunk):
                        if x:
                            slots.append(x)
        else:
            if wo == "V2_ADV":
                # Dutch/German V2 with fronted adverb in Vorfeld (Slot 1), finite verb in Slot 2!
                for x in (adv_c, v_chunk, subj_chunk, obj_chunk, obl_chunk):
                    if x:
                        slots.append(x)
            elif wo == "V2_INVERTED":
                # Dutch/German V2 after a fronted subordinate clause (which occupies Slot 1 -> V sits in Slot 2!)
                for x in (v_chunk, subj_chunk, adv_c, obj_chunk, obl_chunk):
                    if x:
                        slots.append(x)
            elif wo in ("SOV", "free"):
                for x in (subj_chunk, obl_chunk, obj_chunk, v_chunk):
                    if x:
                        slots.append(x)
            elif wo == "SVO":
                for x in (subj_chunk, v_chunk, obj_chunk, obl_chunk):
                    if x:
                        slots.append(x)
            elif wo == "VSO":
                for x in (v_chunk, subj_chunk, obj_chunk, obl_chunk):
                    if x:
                        slots.append(x)
            elif wo == "VOS":
                for x in (v_chunk, obj_chunk, subj_chunk, obl_chunk):
                    if x:
                        slots.append(x)
            elif wo == "OVS":
                for x in (obj_chunk, obl_chunk, v_chunk, subj_chunk):
                    if x:
                        slots.append(x)
            elif wo == "OSV":
                for x in (obj_chunk, subj_chunk, obl_chunk, v_chunk):
                    if x:
                        slots.append(x)

        # Clause-level polar question particles
        if question and self.syn.question_marker and cfg.polar_question in ("particle_initial", "particle_final"):
            qm = self.syn.question_marker
            qc = {"ortho": qm.ortho, "ipa": qm.ipa.strip("/"), "seg": qm.ortho, "gloss": "Q"}
            if cfg.polar_question == "particle_initial":
                slots.insert(0, qc)
            else:
                slots.append(qc)

        joined = self._join_chunks(slots)
        s_ortho, s_ipa = self._apply_external_sandhi(joined["ortho"], joined["ipa"], joined["seg"], joined["gloss"])
        if strip_punct:
            return {
                "category": category,
                "english": english,
                "ortho": s_ortho,
                "ipa": s_ipa,
                "segmented": joined["seg"],
                "gloss": joined["gloss"],
            }
        punct = "?" if question else ("!" if mood == "IMP" else ".")
        ortho_sent = s_ortho[:1].upper() + s_ortho[1:] + punct if s_ortho else ""
        phon_ipa = "/" + s_ipa + "/"
        return {
            "category": category,
            "english": english,
            "ortho": ortho_sent,
            "ipa": phon_ipa,
            "phonetic_ipa": self.pt.apply_allophony_to_ipa_phrase(phon_ipa),
            "segmented": joined["seg"],
            "gloss": joined["gloss"],
        }

    def realize_comparative(
        self,
        subject: dict[str, Any] | str,
        standard: dict[str, Any] | str,
        adjective: str,
        tense: str = "PRS",
        negated: bool = False,
        english: str = "",
        category: str = "Comparative (WALS 121A)",
    ) -> dict[str, Any]:
        """
        Realize a Comparative Construction per Stassen (1985; WALS Ch. 121A):
          - `particle_standard`: Subject + [Copula] + Adj-COMP + THAN + Standard
          - `locational_ablative`: Subject + Standard-ABL/FROM + Adj + [Copula] (Japanese/Turkic/Latin style!)
          - `exceed_verb`: Subject + Adj + EXCEED + Standard (West African/SE Asian/Oceanic style!)
        """
        cfg = self.syn.resolved_config
        dm = self.syn.discourse_markers
        subj_case, obj_case = self._core_cases(transitive=(cfg.comparative_strategy == "exceed_verb"), tense=tense)

        if isinstance(subject, str):
            subj_person = subject
            subj_c = self._pronoun_chunk(subject, case=subj_case)
        else:
            subj_person = "3PL" if subject.get("number") == "PL" else "3SG"
            sp = dict(subject)
            sp["case"] = subj_case
            subj_c = self.realize_np(**sp)

        if cfg.comparative_strategy == "locational_ablative":
            # Standard marked with Ablative case or "from" adposition!
            if isinstance(standard, str):
                std_c = self._pronoun_chunk(standard, case=("ABL" if "ABL" in self.morph.cases else obj_case))
            else:
                std_c = self.realize_pp("from", standard)
            adj_c = self._word_chunk(adjective)
            parts = [subj_c, std_c, adj_c] if self.syn.is_ov else [subj_c, adj_c, std_c]
            if cfg.copula_strategy == "overt" or tense != "PRS":
                cop_inf = self.morph.inflect_verb(self.syn.copula_stem, "be", subject=subj_person, tense=tense)
                cop_c = {"ortho": cop_inf["ortho"], "ipa": cop_inf["ipa"].strip("/"), "seg": cop_inf["segmented"], "gloss": cop_inf["gloss"]}
                if self.syn.is_ov:
                    parts.append(cop_c)
                else:
                    parts.insert(1, cop_c)
        elif cfg.comparative_strategy == "exceed_verb":
            # Stassen Exceed Comparative: Subject + Adj + EXCEED + Standard
            if isinstance(standard, str):
                std_c = self._pronoun_chunk(standard, case=obj_case)
            else:
                st_p = dict(standard)
                st_p["case"] = obj_case
                std_c = self.realize_np(**st_p)
            adj_c = self._word_chunk(adjective)
            ex_af = dm.get("exceed")
            if ex_af:
                ex_inf = self.morph.inflect_verb(ex_af.syllables, "EXCEED", subject=subj_person, tense=tense)
                ex_c = {"ortho": ex_inf["ortho"], "ipa": ex_inf["ipa"].strip("/"), "seg": ex_inf["segmented"], "gloss": ex_inf["gloss"]}
            else:
                ex_c = {"ortho": "surpass", "ipa": "surpass", "seg": "surpass", "gloss": "EXCEED"}
            parts = [subj_c, adj_c, std_c, ex_c] if self.syn.is_ov else [subj_c, adj_c, ex_c, std_c]
        else:
            # Particle comparative: Subject + [Copula] + Adj-COMP + THAN + Standard
            if isinstance(standard, str):
                std_c = self._pronoun_chunk(standard, case=subj_case)
            else:
                st_p = dict(standard)
                st_p["case"] = subj_case
                std_c = self.realize_np(**st_p)
            adj_c = self._inflect_adjectival_degree(adjective, "comp")
            than_af = dm.get("than")
            than_c = {"ortho": than_af.ortho, "ipa": than_af.ipa.strip("/"), "seg": than_af.ortho, "gloss": "THAN"} if than_af else {"ortho": "than", "ipa": "than", "seg": "than", "gloss": "THAN"}
            parts = [subj_c, adj_c, than_c, std_c]
            if cfg.copula_strategy == "overt" or tense != "PRS":
                cop_inf = self.morph.inflect_verb(self.syn.copula_stem, "be", subject=subj_person, tense=tense)
                cop_c = {"ortho": cop_inf["ortho"], "ipa": cop_inf["ipa"].strip("/"), "seg": cop_inf["segmented"], "gloss": cop_inf["gloss"]}
                if self.syn.is_ov:
                    parts.append(cop_c)
                else:
                    parts.insert(1, cop_c)

        if negated:
            nm = self.syn.neg_marker
            parts.insert(1, {"ortho": nm.ortho, "ipa": nm.ipa.strip("/"), "seg": nm.ortho, "gloss": "NEG"})

        joined = self._join_chunks(parts)
        s_ortho, s_ipa = self._apply_external_sandhi(joined["ortho"], joined["ipa"], joined["seg"], joined["gloss"])
        phon_ipa = "/" + s_ipa + "/"
        return {
            "category": category,
            "english": english,
            "ortho": s_ortho[:1].upper() + s_ortho[1:] + "." if s_ortho else "",
            "ipa": phon_ipa,
            "phonetic_ipa": self.pt.apply_allophony_to_ipa_phrase(phon_ipa),
            "segmented": joined["seg"],
            "gloss": joined["gloss"],
        }

    def realize_complex_sentence(
        self,
        relation: str,                # "complement", "conditional", "causal", "temporal", "sequential", "contrast", "disjunctive"
        clause_a: dict[str, Any],
        clause_b: dict[str, Any],
        same_subject: bool = False,
        english: str = "",
        category: str = "Complex Clause",
    ) -> dict[str, Any]:
        """
        Realize multi-clause discourse sentences honoring Cristofaro (2003), Haspelmath (1995), & Aikhenvald (2006):
          - `complementizer` (VO / European / Semitic): Matrix + COMP + Embedded
          - `converb_chaining` (SOV Turkic/Japanese/Quechua): ClauseA[CVB.SS/DS], ClauseB
          - `nominalized_clause` (Quechua/Turkish/Latin): Embedded[NMLZ-ACC] embedded before/after Matrix!
          - `paratactic_serial` (Isolating/West African/Oceanic): Serial Verb / Paratactic juxtaposition!
        """
        cfg = self.syn.resolved_config
        sub_strat = cfg.subordination_strategy
        dm = self.syn.discourse_markers

        def mk_part(key: str, gloss_lbl: str) -> dict[str, str]:
            af = dm.get(key)
            if not af:
                return {"ortho": "", "ipa": "", "seg": "", "gloss": ""}
            return {"ortho": af.ortho, "ipa": af.ipa.strip("/"), "seg": af.ortho, "gloss": gloss_lbl}

        a_spec = dict(clause_a, strip_punct=True)
        b_spec = dict(clause_b, strip_punct=True)

        if relation == "complement":
            b_spec["is_subordinate"] = True
            if sub_strat == "nominalized_clause":
                b_spec["converb_mode"] = "nmlz"
                ra = self.realize_clause(**a_spec)
                rb = self.realize_clause(**b_spec)
                # In OV languages, nominalized complement precedes matrix verb; in VO it follows!
                parts = [rb, ra] if self.syn.is_ov else [ra, rb]
            elif sub_strat == "paratactic_serial":
                ra = self.realize_clause(**a_spec)
                rb = self.realize_clause(**b_spec)
                parts = [ra, rb]
            else:
                ra = self.realize_clause(**a_spec)
                rb = self.realize_clause(**b_spec)
                comp_c = mk_part("comp", "COMP")
                # In SOV + main_subordinate_split (Hindi/Persian ki-extraposition), finite SVO complement extraposes right!
                extrapose = self.syn.is_ov and cfg.word_order_variation == "main_subordinate_split"
                parts = [ra, comp_c, rb] if (not self.syn.is_ov or extrapose) else [rb, comp_c, ra]

        elif relation == "conditional":
            a_spec["is_subordinate"] = True
            b_spec["fronted_prefield"] = True
            if sub_strat == "converb_chaining":
                a_spec["converb_mode"] = "ss" if same_subject else "ds"
                if "COND" in self.morph.moods:
                    b_spec.setdefault("mood", "COND")
                ra = self.realize_clause(**a_spec)
                rb = self.realize_clause(**b_spec)
                parts = [ra, rb]
            else:
                if "SBJV" in self.morph.moods:
                    a_spec.setdefault("mood", "SBJV")
                elif "COND" in self.morph.moods:
                    b_spec.setdefault("mood", "COND")
                ra = self.realize_clause(**a_spec)
                rb = self.realize_clause(**b_spec)
                cond_c = mk_part("cond", "IF")
                parts = [ra, cond_c, rb] if self.syn.is_ov else [cond_c, ra, rb]

        elif relation in ("causal", "temporal"):
            a_spec["is_subordinate"] = True
            b_spec["fronted_prefield"] = True
            key = "caus" if relation == "causal" else "temp"
            lbl = "BECAUSE" if relation == "causal" else "WHEN"
            if sub_strat == "converb_chaining":
                a_spec["converb_mode"] = "ss" if same_subject else "ds"
                ra = self.realize_clause(**a_spec)
                rb = self.realize_clause(**b_spec)
                parts = [ra, rb]
            else:
                ra = self.realize_clause(**a_spec)
                rb = self.realize_clause(**b_spec)
                mk_c = mk_part(key, lbl)
                parts = [ra, mk_c, rb] if self.syn.is_ov else [mk_c, ra, rb]

        elif relation == "sequential":
            # Same-subject sequential actions -> Converb Chaining (SOV) vs Serial Verb (Isolating) vs "and"!
            if sub_strat == "converb_chaining":
                a_spec["converb_mode"] = "ss" if same_subject else "ds"
                if same_subject:
                    b_spec["subject"] = None  # Shared subject omitted in chained main clause!
                ra = self.realize_clause(**a_spec)
                rb = self.realize_clause(**b_spec)
                parts = [ra, rb]
            elif sub_strat == "paratactic_serial" and same_subject:
                # True Serial Verb Construction: Subject + V1 Obj1 + V2 Obj2 (no coordinator!)
                b_spec["subject"] = None
                ra = self.realize_clause(**a_spec)
                rb = self.realize_clause(**b_spec)
                parts = [ra, rb]
            else:
                ra = self.realize_clause(**a_spec)
                rb = self.realize_clause(**b_spec)
                parts = [ra, mk_part("and", "AND"), rb]

        elif relation == "contrast":
            if not a_spec.get("topic"):
                a_spec["topic"] = True
            if not b_spec.get("focus"):
                b_spec["focus"] = True
            ra = self.realize_clause(**a_spec)
            rb = self.realize_clause(**b_spec)
            parts = [ra, mk_part("but", "BUT"), rb]

        else:  # disjunctive ("or")
            ra = self.realize_clause(**a_spec)
            rb = self.realize_clause(**b_spec)
            parts = [ra, mk_part("or", "OR"), rb]

        # Build clean multi-clause output (inserting comma between chained/conditional clauses when natural!)
        o_list = [p["ortho"] for p in parts if p["ortho"]]
        i_list = [p["ipa"] for p in parts if p["ipa"]]
        s_list = [p["seg"] if "seg" in p else p["segmented"] for p in parts if (p.get("seg") or p.get("segmented"))]
        g_list = [p["gloss"] for p in parts if p["gloss"]]

        if relation in ("conditional", "temporal", "causal") and len(o_list) == 2:
            raw_o = f"{o_list[0]}, {o_list[1]}"
        elif relation in ("conditional", "temporal", "causal") and len(o_list) == 3:
            raw_o = f"{o_list[0]} {o_list[1]}, {o_list[2]}"
        elif relation == "contrast" and len(o_list) == 3:
            raw_o = f"{o_list[0]}, {o_list[1]} {o_list[2]}"
        else:
            raw_o = " ".join(o_list)

        ortho_sent = raw_o[:1].upper() + raw_o[1:] + "." if raw_o else ""
        phon_ipa = "/" + " ".join(i_list) + "/"
        return {
            "category": category,
            "english": english,
            "ortho": ortho_sent,
            "ipa": phon_ipa,
            "phonetic_ipa": self.pt.apply_allophony_to_ipa_phrase(phon_ipa),
            "segmented": " ".join(s_list),
            "gloss": " ".join(g_list),
        }

    def realize_existential_or_possession(
        self,
        theme: dict[str, Any],
        possessor: dict[str, Any] | str | None = None,
        location: tuple[str, dict[str, Any]] | None = None,
        tense: str = "PRS",
        negated: bool = False,
        question: bool = False,
        english: str = "",
        category: str = "Existential / Possession",
    ) -> dict[str, Any]:
        """
        Realize Existential ("There is a wolf in the forest") and Predicative Possession ("I have a sword")
        per Stassen (2009; WALS Ch. 117A):
          - `have_verb`       : Possessor.NOM/ERG + HAVE + Theme.ACC/ABS (English/German/Dutch/French)
          - `locational_at`   : [AT/LOC Possessor] + EXIST + Theme.NOM/ABS (Russian *U menja est'*, Irish *Tá X agam*, Finnish)
          - `dative_to`       : [TO/DAT Possessor] + EXIST + Theme.NOM/ABS (Latin *Mihi est*, Japanese *Watashi ni wa X ga aru*)
          - `comitative_with` : Possessor.NOM/ABS + COP + [WITH/COM Theme] (Swahili *Nina X*, Hausa, Oceanic)
        """
        cfg = self.syn.resolved_config
        ex_stem = self.syn.existential_stem or self.syn.copula_stem
        subj_c_code, _ = self._core_cases(transitive=False, tense=tense)
        neg_aff = self.syn.neg_marker if (negated and cfg.negation_strategy == "verbal_affix") else None
        q_aff = self.syn.question_marker if (question and cfg.polar_question == "verbal_affix") else None

        def _wrap_neg(v_c: dict[str, str]) -> dict[str, str]:
            if not negated or cfg.negation_strategy == "verbal_affix":
                return v_c
            nm = self.syn.neg_marker
            nc = {"ortho": nm.ortho, "ipa": nm.ipa.strip("/"), "seg": nm.ortho, "gloss": "NEG"}
            if cfg.negation_strategy == "bipartite" and self.syn.neg_marker_post:
                np2 = self.syn.neg_marker_post
                return self._join_chunks([nc, v_c, {"ortho": np2.ortho, "ipa": np2.ipa.strip("/"), "seg": np2.ortho, "gloss": "NEG"}])
            if cfg.negation_strategy == "postverbal_particle":
                return self._join_chunks([v_c, nc])
            return self._join_chunks([nc, v_c])

        # Case 1: Predicative Possession ("X has Y")
        if possessor is not None:
            strat = cfg.predicative_possession
            if strat == "have_verb":
                have_v = "have" if "have" in self.lex else ("hold" if "hold" in self.lex else "take")
                return self.realize_clause(
                    verb=have_v, subject=possessor, obj=theme, oblique=location,
                    tense=tense, negated=negated, question=question,
                    english=english or "Predicative possession (have-verb).",
                    category=category or "Predicative Possession (have_verb)",
                )

            if strat == "comitative_with":
                # Swahili / Oceanic: "I am with a sword" (Possessor.NOM + COP + WITH/COM Theme)
                p_person = possessor if isinstance(possessor, str) else ("3PL" if possessor.get("number") == "PL" else "3SG")
                if isinstance(possessor, str):
                    p_chunk = self._pronoun_chunk(possessor, case=subj_c_code)
                else:
                    ps = dict(possessor, case=subj_c_code)
                    p_chunk = self.realize_np(**ps)
                th_chunk = self.realize_pp("with", theme)
                cop_inf = self.morph.inflect_verb(
                    self.syn.copula_stem, "COP", subject=p_person, tense=tense,
                    negated_affix=neg_aff, question_affix=q_aff,
                )
                v_c = _wrap_neg({"ortho": cop_inf["ortho"], "ipa": cop_inf["ipa"].strip("/"), "seg": cop_inf["segmented"], "gloss": cop_inf["gloss"]})
                parts = [p_chunk, th_chunk, v_c] if self.syn.is_ov else ([v_c, p_chunk, th_chunk] if cfg.word_order == "VSO" else [p_chunk, v_c, th_chunk])
            else:
                # Locational ("At me is a sword" — Russian/Irish/Finnish) or Dative ("To me is a sword" — Latin/Japanese)!
                is_dat = strat == "dative_to"
                target_case = (
                    ("DAT" if "DAT" in self.morph.cases else "")
                    if is_dat
                    else ("LOC" if "LOC" in self.morph.cases else ("INESS" if "INESS" in self.morph.cases else ""))
                )
                adp_key = "to" if is_dat else ("near" if "near" in self.syn.adposition_stems else "in")
                if isinstance(possessor, str):
                    if target_case:
                        p_chunk = self._pronoun_chunk(possessor, case=target_case)
                    else:
                        p_raw = self._pronoun_chunk(possessor, case=subj_c_code)
                        adp_o, adp_i = self.pt.render_word(self.syn.adposition_stems.get(adp_key, self.syn.copula_stem))
                        adp_c = {"ortho": adp_o, "ipa": adp_i.strip("/"), "seg": adp_o, "gloss": "TO" if is_dat else "AT"}
                        p_chunk = self._join_chunks([p_raw, adp_c] if cfg.adpositions == "postpositions" else [adp_c, p_raw])
                else:
                    if target_case and cfg.adpositions == "none":
                        p_chunk = self.realize_np(**dict(possessor, case=target_case))
                    else:
                        p_chunk = self.realize_pp(adp_key, possessor)

                th_spec = dict(theme, case=subj_c_code)
                th_chunk = self.realize_np(**th_spec)
                th_person = "3PL" if theme.get("number") == "PL" else "3SG"
                ex_inf = self.morph.inflect_verb(
                    ex_stem, "EXIST", subject=th_person, tense=tense,
                    negated_affix=neg_aff, question_affix=q_aff,
                )
                v_c = _wrap_neg({"ortho": ex_inf["ortho"], "ipa": ex_inf["ipa"].strip("/"), "seg": ex_inf["segmented"], "gloss": ex_inf["gloss"]})
                if self.syn.is_ov:
                    parts = [p_chunk, th_chunk, v_c]  # Japanese/Turkish: At/To-me sword EXIST!
                elif cfg.word_order == "VSO":
                    parts = [v_c, th_chunk, p_chunk]  # Irish: Tá claidheamh agam!
                else:
                    parts = [p_chunk, v_c, th_chunk]  # Russian/Finnish/Latin: U menja est' meč!

        # Case 2: Pure Existential ("There is a wolf in the forest")
        else:
            th_spec = dict(theme, case=subj_c_code)
            th_chunk = self.realize_np(**th_spec)
            th_person = "3PL" if theme.get("number") == "PL" else "3SG"
            loc_chunk = self.realize_pp(location[0], location[1]) if location else None
            ex_inf = self.morph.inflect_verb(
                ex_stem, "EXIST", subject=th_person, tense=tense,
                negated_affix=neg_aff, question_affix=q_aff,
            )
            v_c = _wrap_neg({"ortho": ex_inf["ortho"], "ipa": ex_inf["ipa"].strip("/"), "seg": ex_inf["segmented"], "gloss": ex_inf["gloss"]})
            expl_c = (
                {"ortho": self.syn.expletive_pronoun.ortho, "ipa": self.syn.expletive_pronoun.ipa.strip("/"), "seg": self.syn.expletive_pronoun.ortho, "gloss": "EXPL"}
                if (self.syn.expletive_pronoun and not self.syn.is_ov and cfg.word_order == "SVO")
                else None
            )
            if self.syn.is_ov:
                parts = [x for x in (loc_chunk, th_chunk, v_c) if x]
            elif cfg.word_order == "VSO":
                parts = [x for x in (v_c, th_chunk, loc_chunk) if x]
            else:
                parts = [x for x in (expl_c, v_c, th_chunk, loc_chunk) if x]

        if question and self.syn.question_marker and cfg.polar_question in ("particle_initial", "particle_final"):
            qm = self.syn.question_marker
            qc = {"ortho": qm.ortho, "ipa": qm.ipa.strip("/"), "seg": qm.ortho, "gloss": "Q"}
            parts = ([qc] + parts) if cfg.polar_question == "particle_initial" else (parts + [qc])

        joined = self._join_chunks(parts)
        s_ortho, s_ipa = self._apply_external_sandhi(joined["ortho"], joined["ipa"], joined["seg"], joined["gloss"])
        punct = "?" if question else "."
        phon_ipa = "/" + s_ipa + "/"
        return {
            "category": category,
            "english": english,
            "ortho": s_ortho[:1].upper() + s_ortho[1:] + punct if s_ortho else "",
            "ipa": phon_ipa,
            "phonetic_ipa": self.pt.apply_allophony_to_ipa_phrase(phon_ipa),
            "segmented": joined["seg"],
            "gloss": joined["gloss"],
        }

    def realize_impersonal(
        self,
        verb: str = "rain",
        mode: str = "weather",           # "weather" ("It rains") | "human_one" ("One says/speaks...")
        obj: dict[str, Any] | None = None,
        oblique: tuple[str, dict[str, Any]] | None = None,
        tense: str = "PRS",
        negated: bool = False,
        question: bool = False,
        english: str = "",
        category: str = "Impersonal Clause",
    ) -> dict[str, Any]:
        """
        Realize Weather & Human Impersonal Clauses (Malchukov & Siewierska 2011):
          - Weather: Expletive `EXPL rain-3SG` (English/Dutch/German) vs pro-drop zero-subject `rain-3SG` (Spanish/Latin)
            vs Noun+Fall (`rain fall-3SG` — Japanese *ame ga furu* / Mandarin *xià yǔ* in SOV/analytic!)
          - Human Impersonal ("One speaks the truth"): Indefinite `INDF.SBJ` (German *man*, French *on*)
            OR Reflexive/Middle Impersonal (Spanish *Se habla la verdad*)!
        """
        cfg = self.syn.resolved_config
        subj_c_code, obj_c_code = self._core_cases(transitive=(obj is not None), tense=tense)
        neg_aff = self.syn.neg_marker if (negated and cfg.negation_strategy == "verbal_affix") else None
        q_aff = self.syn.question_marker if (question and cfg.polar_question == "verbal_affix") else None

        if mode == "weather":
            # In SOV / isolating languages without an expletive, use Noun+Fall ("rain falls" — Japanese/Mandarin style!)
            if (self.syn.is_ov or self.morph.resolved_config.morph_type == "isolating") and not self.syn.expletive_pronoun and verb in ("rain", "snow") and "fall" in self.lex:
                return self.realize_clause(
                    verb="fall",
                    subject={"noun": verb, "definite": False},
                    oblique=oblique,
                    tense=tense, aspect="IPFV", negated=negated, question=question,
                    english=english or f"It {verb}s (lit. '{verb} falls').",
                    category=category or "Weather Clause (Noun + Fall)",
                )
            v_inf = self.morph.inflect_verb(
                self._stem(verb), verb, subject="3SG", tense=tense, aspect="IPFV",
                negated_affix=neg_aff, question_affix=q_aff,
            )
            v_c = {"ortho": v_inf["ortho"], "ipa": v_inf["ipa"].strip("/"), "seg": v_inf["segmented"], "gloss": v_inf["gloss"]}
            if negated and cfg.negation_strategy != "verbal_affix":
                nm = self.syn.neg_marker
                nc = {"ortho": nm.ortho, "ipa": nm.ipa.strip("/"), "seg": nm.ortho, "gloss": "NEG"}
                v_c = self._join_chunks([v_c, nc] if cfg.negation_strategy == "postverbal_particle" else [nc, v_c])
            obl_c = self.realize_pp(oblique[0], oblique[1]) if oblique else None
            expl_c = (
                {"ortho": self.syn.expletive_pronoun.ortho, "ipa": self.syn.expletive_pronoun.ipa.strip("/"), "seg": self.syn.expletive_pronoun.ortho, "gloss": "EXPL"}
                if self.syn.expletive_pronoun
                else None
            )
            parts = [x for x in (obl_c, v_c) if x] if self.syn.is_ov else [x for x in (expl_c, v_c, obl_c) if x]
        else:
            # Human Impersonal ("One speaks the truth"): Spanish/Romance reflexive-middle vs German/French `man`/`on`!
            if cfg.pro_drop and any(v in self.morph.voices for v in ("REFL", "ANTICAUS")):
                v_voice = "REFL" if "REFL" in self.morph.voices else "ANTICAUS"
                return self.realize_clause(
                    verb=verb,
                    subject=obj if obj else None,
                    oblique=oblique,
                    tense=tense, aspect="IPFV", voice=v_voice, negated=negated, question=question,
                    english=english or f"One {verb}s... (Impersonal Middle/Reflexive).",
                    category=category or f"Impersonal ({v_voice} Middle)",
                )
            indf = self.syn.indefinite_subj or self.syn.relativizer
            subj_c = {"ortho": indf.ortho, "ipa": indf.ipa.strip("/"), "seg": indf.ortho, "gloss": "INDF.SBJ"}
            obj_c = self.realize_np(**dict(obj, case=obj_c_code)) if obj else None
            obl_c = self.realize_pp(oblique[0], oblique[1]) if oblique else None
            v_inf = self.morph.inflect_verb(
                self._stem(verb), verb, subject="3SG", tense=tense, aspect="IPFV",
                negated_affix=neg_aff, question_affix=q_aff,
            )
            v_c = {"ortho": v_inf["ortho"], "ipa": v_inf["ipa"].strip("/"), "seg": v_inf["segmented"], "gloss": v_inf["gloss"]}
            if negated and cfg.negation_strategy != "verbal_affix":
                nm = self.syn.neg_marker
                nc = {"ortho": nm.ortho, "ipa": nm.ipa.strip("/"), "seg": nm.ortho, "gloss": "NEG"}
                v_c = self._join_chunks([v_c, nc] if cfg.negation_strategy == "postverbal_particle" else [nc, v_c])
            if self.syn.is_ov:
                parts = [x for x in (subj_c, obl_c, obj_c, v_c) if x]
            elif cfg.word_order == "VSO":
                parts = [x for x in (v_c, subj_c, obj_c, obl_c) if x]
            else:
                parts = [x for x in (subj_c, v_c, obj_c, obl_c) if x]

        joined = self._join_chunks(parts)
        s_ortho, s_ipa = self._apply_external_sandhi(joined["ortho"], joined["ipa"], joined["seg"], joined["gloss"])
        punct = "?" if question else "."
        phon_ipa = "/" + s_ipa + "/"
        return {
            "category": category,
            "english": english,
            "ortho": s_ortho[:1].upper() + s_ortho[1:] + punct if s_ortho else "",
            "ipa": phon_ipa,
            "phonetic_ipa": self.pt.apply_allophony_to_ipa_phrase(phon_ipa),
            "segmented": joined["seg"],
            "gloss": joined["gloss"],
        }

    def _join_chunks(self, chunks: list[dict[str, str]]) -> dict[str, str]:
        return {
            "ortho": " ".join(c["ortho"] for c in chunks if c["ortho"]),
            "ipa": " ".join(c["ipa"] for c in chunks if c["ipa"]),
            "seg": " ".join(c["seg"] for c in chunks if c["seg"]),
            "gloss": " ".join(c["gloss"] for c in chunks if c["gloss"]),
        }

    def generate_showcase_examples(self) -> list[dict[str, Any]]:
        """Generate 18 diverse grammatical showcase sentences + 5-sentence North Wind & Sun fable."""
        examples: list[dict[str, Any]] = []

        # 1. Greeting
        h_c = self._word_chunk("hello", "hello")
        f_c = self._word_chunk("friend", "friend")
        p_c = self._word_chunk("peace", "peace")
        examples.append({
            "category": "Greeting",
            "english": "Hello, friend! Peace!",
            "ortho": f"{h_c['ortho'].capitalize()}, {f_c['ortho']}! {p_c['ortho'].capitalize()}!",
            "ipa": f"/{h_c['ipa']} {f_c['ipa']} | {p_c['ipa']}/",
            "segmented": f"{h_c['seg']} {f_c['seg']} {p_c['seg']}",
            "gloss": "hello friend peace",
        })

        # 2. Basic transitive clause (demonstrates Word Order + Alignment + Definiteness!)
        examples.append(self.realize_clause(
            verb="see",
            subject={"noun": "wolf", "definite": True, "adjective": "white"},
            obj={"noun": "deer", "definite": True, "adjective": "swift" if "swift" in self.lex else "fast"},
            tense="PRS", aspect="IPFV",
            english="The white wolf sees the fast deer.",
            category="Basic Transitive & Adjectives",
        ))

        # 3. Past tense + plural + oblique locative
        examples.append(self.realize_clause(
            verb="build",
            subject={"noun": "builder", "number": "PL", "definite": True},
            obj={"noun": "tower", "adjective": "tall", "definite": False},
            oblique=("on", {"noun": "mountain", "definite": True}),
            tense="PST", aspect="PFV",
            english="The builders built a tall tower on the mountain.",
            category="Past Tense, Plural & Locative",
        ))

        # 4. Possession (dependent/head/double marking) + Instrumental
        examples.append(self.realize_clause(
            verb="guard",
            subject={"noun": "warrior", "possessor_np": "king", "definite": True},
            obj={"noun": "gate", "definite": True},
            oblique=("with", {"noun": "sword", "adjective": "sharp"}),
            tense="PRS", aspect="IPFV",
            english="The king's warrior guards the gate with a sharp sword.",
            category="Possession & Instrumental",
        ))

        # 5. True 3-Argument Ditransitive (Haspelmath WALS 105A: Indirective vs Double-Object vs Secundative!)
        ditr_lbl = self.syn.resolved_config.ditransitive_alignment
        examples.append(self.realize_clause(
            verb="give",
            subject="1SG",
            obj={"noun": "book", "possessor_pron": "1SG", "adjective": "old"},
            recipient={"noun": "teacher", "definite": True},
            tense="FUT", aspect="PFV",
            english="I will give my old book to the teacher.",
            category=f"Ditransitive ({ditr_lbl})",
        ))

        # 6. Inclusive 1PL (demonstrates Clusivity when active!) + Negation
        examples.append(self.realize_clause(
            verb="fear",
            subject="1PL.INCL" if self.morph.resolved_config.clusivity else "1PL",
            obj={"noun": "shadow", "definite": True, "number": "PL"},
            tense="PRS", negated=True,
            english="We (inclusive) do not fear the shadows." if self.morph.resolved_config.clusivity else "We do not fear the shadows.",
            category="Negation & Clusivity",
        ))

        # 7. Polar Question
        examples.append(self.realize_clause(
            verb="hear",
            subject="2SG",
            obj={"noun": "song", "definite": True, "possessor_np": "bird"},
            tense="PST", question=True,
            english="Did you hear the bird's song?",
            category="Polar Question",
        ))

        # 8. Copula / Predicate Adjective
        examples.append(self.realize_clause(
            verb="be",
            subject={"noun": "water", "definite": True, "demonstrative": "this"},
            predicate_adj="cold",
            tense="PRS",
            english="This water is cold.",
            category="Copula & Demonstrative",
        ))

        # 9. Numerals + Adverb
        examples.append(self.realize_clause(
            verb="walk",
            subject={"noun": "traveler", "numeral": "three", "number": "PL"},
            oblique=("through", {"noun": "forest", "adjective": "dark", "definite": True}),
            adverb="silently" if "silently" in self.lex else "slowly",
            tense="PST", aspect="IPFV",
            english="Three travelers walked silently through the dark forest.",
            category="Numerals & Adverbs",
        ))

        # 10. Evidentiality / Hearsay (or Past Narrative if no evidentiality)
        ev_val = "REP" if "REP" in self.morph.evidentials else ("IND.EV" if "IND.EV" in self.morph.evidentials else "")
        examples.append(self.realize_clause(
            verb="find",
            subject={"noun": "hunter", "definite": True},
            obj={"noun": "gold", "adjective": "ancient"},
            oblique=("in", {"noun": "river", "definite": True}),
            tense="PST", evidential=ev_val,
            english="The hunter reportedly found ancient gold in the river." if ev_val else "The hunter found ancient gold in the river.",
            category="Evidentiality" if ev_val else "Narrative Past",
        ))

        # 11. Imperative Mood
        examples.append(self.realize_clause(
            verb="speak",
            subject="2SG",
            obj={"noun": "truth", "definite": True},
            mood="IMP",
            english="Speak the truth!",
            category="Imperative Mood",
        ))

        # 12. Valency-Changing Voice Showcase (Passive / Antipassive / Causative / Applicative / Reciprocal / Anticausative)
        if "ANTIP" in self.morph.voices:
            examples.append(self.realize_clause(
                verb="hunt",
                subject={"noun": "wolf", "definite": True},
                obj={"noun": "deer", "definite": True},
                tense="PRS", aspect="IPFV", voice="ANTIP",
                english="The wolf hunts (at) the deer [Antipassive: ERG→ABS, Patient→OBL].",
                category="Valency: Antipassive (-1)",
            ))
        elif "PASS" in self.morph.voices:
            examples.append(self.realize_clause(
                verb="write",
                subject={"noun": "writer", "definite": True},
                obj={"noun": "story", "definite": True, "adjective": "new"},
                tense="PST", voice="PASS",
                english="The new story was written by the writer [Passive: Patient→SUBJ, Agent→OBL].",
                category="Valency: Passive (-1)",
            ))

        if "CAUS" in self.morph.voices:
            examples.append(self.realize_clause(
                verb="eat",
                subject={"noun": "queen", "definite": True},
                obj={"noun": "child", "definite": True},
                tense="PRS", aspect="IPFV", voice="CAUS",
                english="The queen feeds (causes to eat) the child.",
                category="Valency: Causative (+1)",
            ))

        if "APPL" in self.morph.voices:
            examples.append(self.realize_clause(
                verb="run",
                subject={"noun": "warrior", "definite": True},
                oblique=("for", {"noun": "king", "definite": True}),
                tense="PRS", aspect="IPFV", voice="APPL",
                english="The warrior runs-for the king [Applicative: Beneficiary→Direct Object].",
                category="Valency: Applicative (+1)",
            ))

        if "RECP" in self.morph.voices:
            examples.append(self.realize_clause(
                verb="see",
                subject={"noun": "wolf", "definite": True, "number": "PL"},
                tense="PRS", aspect="IPFV", voice="RECP",
                english="The wolves see each other.",
                category="Valency: Reciprocal (-1)",
            ))

        if "ANTICAUS" in self.morph.voices:
            examples.append(self.realize_clause(
                verb="break" if "break" in self.lex else "open",
                subject={"noun": "sword", "definite": True},
                tense="PST", aspect="PFV", voice="ANTICAUS",
                english="The sword broke by itself." if "break" in self.lex else "The gate opened by itself.",
                category="Valency: Anticausative / Middle (-1)",
            ))

        # 13. Relative Clause (with agreeing relative pronoun in fusional/gendered languages!)
        rel_v = self.morph.inflect_verb(self._stem("shine"), "shine", subject="3SG", tense="PRS", aspect="IPFV")
        rel_lk = self.syn.relativizer
        star_ent = self._entry("star")
        star_g = star_ent.get("gender", "") if star_ent else ""
        if (
            self.morph.resolved_config.morph_type == "fusional"
            and self.morph.resolved_config.article_agreement != "invariant"
            and star_g
            and rel_lk.syllables
        ):
            base_c = self.morph.cases[0] if self.morph.cases else "NOM"
            rel_inf = self.morph.inflect_noun(
                rel_lk.syllables, "REL", case=base_c, number="SG",
                definite=False, gender=star_g, skip_article=True, is_modifier=True,
            )
            rel_o, rel_i, rel_s, rel_g = rel_inf["ortho"], rel_inf["ipa"].strip("/"), rel_inf["segmented"], rel_inf["gloss"]
        else:
            rel_o, rel_i, rel_s, rel_g = rel_lk.ortho, rel_lk.ipa.strip("/"), rel_lk.ortho, "REL"
        rel_chunk = {
            "ortho": f"{rel_o} {rel_v['ortho']}",
            "ipa": f"{rel_i} {rel_v['ipa'].strip('/')}",
            "seg": f"{rel_s} {rel_v['segmented']}",
            "gloss": f"{rel_g} {rel_v['gloss']}",
        }
        examples.append(self.realize_clause(
            verb="love",
            subject="1SG",
            obj={"noun": "star", "definite": True, "rel_clause": rel_chunk},
            tense="PRS",
            english="I love the star that shines.",
            category="Relative Clause",
        ))

        # 14. Proverb (showcasing abstract derivations!)
        examples.append(self.realize_clause(
            verb="bring",
            subject={"noun": "wisdom", "definite": False},
            obj={"noun": "peace", "definite": False},
            oblique=("to", {"noun": "heart", "definite": True}),
            tense="PRS", aspect="HAB" if "HAB" in self.morph.aspects else "IPFV",
            english="Wisdom brings peace to the heart.",
            category="Proverb",
        ))

        # 15–19. Classic IPA Linguistic Benchmark Passage: *The North Wind and the Sun* (5-sentence retelling)
        fable_specs = [
            (
                "fight",
                {"noun": "wind", "definite": True, "adjective": "north" if "north" in self.lex else "cold"},
                {"noun": "sun", "definite": True},
                None, "PST", "IPFV", "The North Wind and the Sun disputed (fought) over strength.",
            ),
            (
                "walk",
                {"noun": "traveler", "definite": False},
                None,
                ("on", {"noun": "road", "definite": True}), "PST", "IPFV", "A traveler walked along the road.",
            ),
            (
                "blow",
                {"noun": "wind", "definite": True},
                None,
                ("with", {"noun": "strength", "adjective": "great" if "great" in self.lex else "big"}), "PST", "PFV", "The Wind blew with great strength.",
            ),
            (
                "shine",
                {"noun": "sun", "definite": True},
                None,
                ("from", {"noun": "sky", "definite": True}), "PST", "PFV", "The Sun shone warmly from the sky.",
            ),
            (
                "win",
                {"noun": "sun", "definite": True, "adjective": "warm"},
                {"noun": "victory" if "victory" in self.lex else "peace", "definite": True},
                None, "PST", "PFV", "The warm Sun won the contest.",
            ),
        ]
        for idx, (v, sbj, ob, obl, tn, asp, eng) in enumerate(fable_specs, start=1):
            examples.append(self.realize_clause(
                verb=v, subject=sbj, obj=ob, oblique=obl,
                tense=tn, aspect=asp, english=eng,
                category=f"Fable ({idx}/5): North Wind & Sun",
            ))

        # 20–24. Complex Discourse Syntax Showcase (Comparatives, Complement, Conditional, Chaining/Serial, Topic/Focus)
        comp_strat = self.syn.resolved_config.comparative_strategy.replace("_", " ").title()
        examples.append(self.realize_comparative(
            subject={"noun": "sun", "definite": True},
            standard={"noun": "wind", "definite": True},
            adjective="warm",
            tense="PRS",
            english="The sun is warmer than the wind.",
            category=f"Comparative ({comp_strat})",
        ))

        sub_strat = self.syn.resolved_config.subordination_strategy.replace("_", " ").title()
        examples.append(self.realize_complex_sentence(
            relation="complement",
            clause_a={"verb": "know", "subject": "1SG", "tense": "PRS"},
            clause_b={"verb": "see", "subject": {"noun": "wolf", "definite": True}, "obj": {"noun": "king", "definite": True}, "tense": "PST"},
            english="I know that the wolf saw the king.",
            category=f"Complement Clause ({sub_strat})",
        ))

        examples.append(self.realize_complex_sentence(
            relation="conditional",
            clause_a={"verb": "blow", "subject": {"noun": "wind", "definite": True}, "tense": "PRS"},
            clause_b={"verb": "fear", "subject": {"noun": "traveler", "definite": True}, "obj": {"noun": "storm", "definite": True}, "tense": "FUT"},
            same_subject=False,
            english="If the wind blows, the traveler will fear the storm.",
            category=f"Conditional ({sub_strat})",
        ))

        examples.append(self.realize_complex_sentence(
            relation="sequential",
            clause_a={"verb": "take", "subject": {"noun": "hunter", "definite": True}, "obj": {"noun": "sword", "definite": False}, "tense": "PST"},
            clause_b={"verb": "strike", "subject": {"noun": "hunter", "definite": True}, "obj": {"noun": "wolf", "definite": True}, "tense": "PST"},
            same_subject=True,
            english="The hunter took a sword and struck the wolf.",
            category=f"Clause Chaining / Serial ({sub_strat})",
        ))

        examples.append(self.realize_complex_sentence(
            relation="contrast",
            clause_a={"verb": "blow", "subject": {"noun": "wind", "definite": True}, "adverb": "strongly" if "strongly" in self.lex else "fast", "tense": "PST", "topic": True},
            clause_b={"verb": "win", "subject": {"noun": "sun", "definite": True}, "tense": "PST", "focus": True},
            english="As for the wind, it blew strongly, but the sun won.",
            category="Contrastive Topic & Focus",
        ))

        if self.syn.resolved_config.periphrastic_auxiliaries != "none":
            p_lbl = "Verbal Brace (Satzklammer)" if self.syn.resolved_config.periphrastic_auxiliaries == "verbal_brace" else "Periphrastic Auxiliary"
            if self.syn.resolved_config.periphrastic_auxiliaries in ("periphrastic_tam", "verbal_brace"):
                examples.append(self.realize_clause(
                    verb="see",
                    subject="1SG",
                    obj={"noun": "wolf", "definite": True},
                    oblique=("in", {"noun": "forest", "definite": True}),
                    tense="PRS", aspect="PERF",
                    english="I have seen the wolf in the forest.",
                    category=f"{p_lbl}: Perfect (HAVE + PTCP)",
                ))
            examples.append(self.realize_clause(
                verb="guard",
                subject={"noun": "warrior", "definite": True},
                obj={"noun": "gate", "definite": True},
                adverb="today" if "today" in self.lex else "now",
                tense="PRS", modal="must",
                english="Today the warrior must guard the gate.",
                category=f"{p_lbl}: Modal (MUST + INF)",
            ))

        # Predicative Possession ("Have" typology — Stassen WALS 117A), Existential & Impersonal / Weather!
        poss_strat = self.syn.resolved_config.predicative_possession
        examples.append(self.realize_existential_or_possession(
            theme={"noun": "sword", "adjective": "sharp", "definite": False},
            possessor="1SG",
            tense="PRS",
            english="I have a sharp sword.",
            category=f"Predicative Possession ({poss_strat})",
        ))
        examples.append(self.realize_existential_or_possession(
            theme={"noun": "wolf", "adjective": "white", "definite": False},
            possessor=None,
            location=("in", {"noun": "forest", "definite": True}),
            tense="PRS",
            english="There is a white wolf in the forest.",
            category="Existential Clause",
        ))
        examples.append(self.realize_impersonal(
            verb="rain",
            mode="weather",
            oblique=("on", {"noun": "mountain", "definite": True}),
            tense="PRS",
            english="It rains on the mountain.",
            category="Weather / Ambient Impersonal",
        ))
        examples.append(self.realize_impersonal(
            verb="speak",
            mode="human_one",
            obj={"noun": "truth", "definite": True},
            tense="PRS",
            english="One speaks the truth.",
            category="Impersonal ('One' / Middle)",
        ))

        # Differential Object Marking (DOM) minimal pair: prominent animate+definite vs bare inanimate+indefinite!
        if self.syn.resolved_config.differential_object_marking != "none":
            dom_rule = self.syn.resolved_config.differential_object_marking
            examples.append(self.realize_clause(
                verb="see",
                subject={"noun": "hunter", "definite": True},
                obj={"noun": "wolf", "definite": True},
                tense="PRS", aspect="IPFV",
                english="The hunter sees the wolf [DOM: prominent animate/definite object marked].",
                category=f"DOM Marked ({dom_rule})",
            ))
            examples.append(self.realize_clause(
                verb="see",
                subject={"noun": "hunter", "definite": True},
                obj={"noun": "stone", "definite": False},
                tense="PRS", aspect="IPFV",
                english="The hunter sees a stone [DOM: low-prominence object unmarked].",
                category=f"DOM Unmarked ({dom_rule})",
            ))

        # Quirky Dative Experiencer Subject showcase (Icelandic / Russian / Hindi / German)
        if self.syn.resolved_config.quirky_dative_subjects:
            examples.append(self.realize_clause(
                verb="remember",
                subject="1SG",
                obj={"noun": "song", "adjective": "old", "definite": True},
                tense="PRS",
                english="I remember the old song [Quirky Dative Experiencer + Nominative Stimulus].",
                category="Quirky Dative Subject",
            ))

        # Obligatory Sortal Numeral Classifiers showcase (Mandarin / Japanese / Thai / Burmese)
        if self.syn.resolved_config.numeral_classifiers == "obligatory":
            examples.append(self.realize_clause(
                verb="see",
                subject={"noun": "wolf", "numeral": "three", "number": "PL", "adjective": "white"},
                obj={"noun": "river", "numeral": "two", "number": "PL"},
                tense="PRS", aspect="IPFV",
                english="Three white wolves see two rivers [Sortal Classifiers: CLF.ANIM & CLF.LONG].",
                category="Numeral Classifiers (Sortal)",
            ))

        for ex in examples:
            if not ex.get("phonetic_ipa") and ex.get("ipa"):
                ex["phonetic_ipa"] = self.pt.apply_allophony_to_ipa_phrase(ex["ipa"])
        return examples
