"""Layer 4: Syntax, WALS-Conditioned Word Order Typology, Clause Linearizer & Leipzig Glosser.

Grounded in:
  - Greenberg (1963) *Some Universals of Grammar with Particular Reference to the Order of Meaningful Elements*
  - Dryer (1992) *The Greenbergian Word Order Correlations* (625-language empirical study & Branching Direction Theory)
  - Dryer & Haspelmath (2013) *WALS Online* Ch. 81-90, 112-116, 143
  - Nichols (1986) Head-Marking vs. Dependent-Marking Grammar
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
            "adpositions": cfg.adpositions,
            "genitive_order": cfg.genitive_order,
            "adjective_order": cfg.adjective_order,
            "demonstrative_order": cfg.demonstrative_order,
            "numeral_order": cfg.numeral_order,
            "relclause_order": cfg.relclause_order,
            "auxiliary_order": cfg.auxiliary_order,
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
        if cfg.numeral_order == "NumN":
            pre.append("Num")
        else:
            post.append("Num")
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

    # 10. Copula, Possession, Pro-Drop, Adjective Agreement, Numeral Base
    if s.copula_strategy == "auto":
        s.copula_strategy = rng.weighted_choice({"overt": 0.52, "zero_present": 0.32, "verbalized_adj": 0.16})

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
    )


# ---------------------------------------------------------------------------
# Clause Realizer & Leipzig Interlinear Glosser
# ---------------------------------------------------------------------------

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
        p_key = person
        if p_key not in self.morph.pronoun_stems:
            if p_key == "1PL":
                p_key = "1PL.INCL" if "1PL.INCL" in self.morph.pronoun_stems else "1PL"
            elif p_key in ("1PL.INCL", "1PL.EXCL"):
                p_key = "1PL" if "1PL" in self.morph.pronoun_stems else self.morph.persons[0]
            else:
                p_key = self.morph.persons[0]
        stem = self.morph.pronoun_stems[p_key]
        inf = self.morph.inflect_noun(stem, p_key, case=case, number="SG", definite=False, decl_class=1)
        return {
            "ortho": inf["ortho"],
            "ipa": inf["ipa"].strip("/"),
            "seg": inf["segmented"],
            "gloss": inf["gloss"],
        }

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
        """Realize a full Noun Phrase respecting NP word order, case, number, gender, possession & agreement."""
        cfg = self.syn.resolved_config
        ent = self._entry(noun)
        stem = self._stem(noun)
        decl_cls = ent.get("decl_class", 1) if ent else 1
        gender = ent.get("gender", "") if ent else ""

        # If head-marked or double-marked pronominal possession: attach possessive affix to noun!
        head_poss = possessor_pron if (possessor_pron and cfg.possession_marking in ("head", "double")) else ""

        n_inf = self.morph.inflect_noun(
            stem=stem,
            gloss=noun,
            case=case,
            number=number,
            definite=definite,
            decl_class=decl_cls,
            gender=gender,
            possessor=head_poss,
        )
        n_chunk = {
            "ortho": n_inf["ortho"],
            "ipa": n_inf["ipa"].strip("/"),
            "seg": n_inf["segmented"],
            "gloss": n_inf["gloss"],
        }

        pre: list[dict[str, str]] = []
        post: list[dict[str, str]] = []

        # Demonstrative
        if demonstrative:
            d_chunk = self._word_chunk(demonstrative, demonstrative.upper())
            if cfg.demonstrative_order == "DemN":
                pre.append(d_chunk)
            else:
                post.append(d_chunk)

        # Numeral
        if numeral:
            num_chunk = self._word_chunk(numeral, numeral)
            if cfg.numeral_order == "NumN":
                pre.append(num_chunk)
            else:
                post.append(num_chunk)

        # Genitive / Possessor NP or dependent pronoun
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
        elif possessor_pron and cfg.possession_marking in ("dependent", "double", "juxtaposition"):
            p_case = "GEN" if "GEN" in self.morph.cases else (self.morph.cases[0] if self.morph.cases else "NOM")
            gen_chunk = self._pronoun_chunk(possessor_pron, case=p_case)

        if gen_chunk:
            if cfg.genitive_order == "GN":
                pre.append(gen_chunk)
            else:
                post.append(gen_chunk)

        # Adjective (+ optional morphological agreement with head noun!)
        if adjective:
            a_stem = self._stem(adjective)
            if cfg.adjective_agreement == "case_number_gender":
                a_inf = self.morph.inflect_noun(a_stem, adjective, case=case, number=number, definite=False, decl_class=decl_cls, gender=gender)
                a_chunk = {"ortho": a_inf["ortho"], "ipa": a_inf["ipa"].strip("/"), "seg": a_inf["segmented"], "gloss": a_inf["gloss"]}
            elif cfg.adjective_agreement in ("number", "gender_number") and number != "SG":
                a_inf = self.morph.inflect_noun(a_stem, adjective, case=(self.morph.cases[0] if self.morph.cases else "NOM"), number=number, gender=gender)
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
        return {
            "ortho": " ".join(p["ortho"] for p in all_parts),
            "ipa": " ".join(p["ipa"] for p in all_parts),
            "seg": " ".join(p["seg"] for p in all_parts),
            "gloss": " ".join(p["gloss"] for p in all_parts),
        }

    def realize_pp(self, adposition: str, np_spec: dict[str, Any]) -> dict[str, str]:
        """Realize an Adpositional Phrase (Preposition / Postposition / Circumposition / Pure Case)."""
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

    def _core_cases(self, transitive: bool, active_subject: bool = True) -> tuple[str, str]:
        """Return (subject_case, object_case) according to Morphosyntactic Alignment (Comrie WALS 98A)."""
        al = self.morph.resolved_config.alignment
        if not self.morph.cases:
            return ("NOM", "ACC")
        if al == "nominative_accusative":
            return ("NOM", "ACC")
        if al == "ergative_absolutive":
            return ("ERG", "ABS") if transitive else ("ABS", "ABS")
        if al == "tripartite":
            return ("ERG", "ACC") if transitive else ("INT", "ACC")
        if al == "active_stative":
            return ("AGT", "PAT") if (transitive or active_subject) else ("PAT", "PAT")
        if al == "direct_inverse":
            return ("DIR", "OBV")
        return (self.morph.cases[0], self.morph.cases[-1])

    def realize_clause(
        self,
        verb: str,
        subject: dict[str, Any] | str | None = None,
        obj: dict[str, Any] | str | None = None,
        oblique: tuple[str, dict[str, Any]] | None = None,
        tense: str = "PRS",
        aspect: str = "PFV",
        mood: str = "IND",
        evidential: str = "",
        voice: str = "ACT",
        negated: bool = False,
        question: bool = False,
        adverb: str | None = None,
        predicate_adj: str | None = None,
        english: str = "",
        category: str = "clause",
    ) -> dict[str, Any]:
        """Realize a complete grammatical sentence with Orthography, IPA, Segmentation & Leipzig Gloss."""
        cfg = self.syn.resolved_config
        transitive = obj is not None and voice == "ACT"
        subj_case, obj_case = self._core_cases(transitive=transitive)

        # Resolve Subject chunk & grammatical person
        subj_person = "3SG"
        subj_chunk: dict[str, str] | None = None
        if isinstance(subject, str):
            # Personal pronoun e.g. "1SG", "2SG", "1PL.INCL"
            subj_person = subject
            if not (cfg.pro_drop and self.morph.resolved_config.verb_agreement != "none" and not question):
                subj_chunk = self._pronoun_chunk(subject, case=subj_case)
        elif isinstance(subject, dict):
            subj_person = "3PL" if subject.get("number") == "PL" else "3SG"
            spec = dict(subject)
            spec["case"] = subj_case
            subj_chunk = self.realize_np(**spec)

        # Resolve Object chunk & object person
        obj_person = ""
        obj_chunk: dict[str, str] | None = None
        if isinstance(obj, str):
            obj_person = obj
            obj_chunk = self._pronoun_chunk(obj, case=obj_case)
        elif isinstance(obj, dict):
            obj_person = "3PL" if obj.get("number") == "PL" else "3SG"
            spec = dict(obj)
            spec["case"] = obj_case
            obj_chunk = self.realize_np(**spec)

        # Resolve Oblique PP
        obl_chunk: dict[str, str] | None = None
        if oblique:
            obl_chunk = self.realize_pp(oblique[0], oblique[1])

        # Resolve Verb (or Copula + Predicate Adjective!)
        v_ent = self._entry(verb)
        v_stem = self._stem(verb)
        c_cls = v_ent.get("conj_class", 1) if v_ent else 1

        neg_aff = self.syn.neg_marker if (negated and cfg.negation_strategy == "verbal_affix") else None
        q_aff = self.syn.question_marker if (question and cfg.polar_question == "verbal_affix") else None

        if predicate_adj is not None:
            if cfg.copula_strategy == "zero_present" and tense == "PRS" and not negated:
                v_chunk = self._word_chunk(predicate_adj)
            elif cfg.copula_strategy == "verbalized_adj":
                a_inf = self.morph.inflect_verb(
                    self._stem(predicate_adj), predicate_adj, subject=subj_person,
                    tense=tense, aspect=aspect, mood=mood, evidential=evidential,
                    negated_affix=neg_aff, question_affix=q_aff,
                )
                v_chunk = {"ortho": a_inf["ortho"], "ipa": a_inf["ipa"].strip("/"), "seg": a_inf["segmented"], "gloss": a_inf["gloss"]}
            else:
                cop_inf = self.morph.inflect_verb(
                    self.syn.copula_stem, "be", subject=subj_person,
                    tense=tense, aspect="", mood=mood, evidential=evidential,
                    negated_affix=neg_aff, question_affix=q_aff,
                )
                adj_c = self._word_chunk(predicate_adj)
                if self.syn.is_ov:
                    v_chunk = {
                        "ortho": f"{adj_c['ortho']} {cop_inf['ortho']}",
                        "ipa": f"{adj_c['ipa']} {cop_inf['ipa'].strip('/')}",
                        "seg": f"{adj_c['seg']} {cop_inf['segmented']}",
                        "gloss": f"{adj_c['gloss']} {cop_inf['gloss']}",
                    }
                else:
                    v_chunk = {
                        "ortho": f"{cop_inf['ortho']} {adj_c['ortho']}",
                        "ipa": f"{cop_inf['ipa'].strip('/')} {adj_c['ipa']}",
                        "seg": f"{cop_inf['segmented']} {adj_c['seg']}",
                        "gloss": f"{cop_inf['gloss']} {adj_c['gloss']}",
                    }
        else:
            v_inf = self.morph.inflect_verb(
                v_stem, verb, subject=subj_person, obj=obj_person,
                tense=tense, aspect=aspect, mood=mood, evidential=evidential,
                voice=voice, conj_class=c_cls, negated_affix=neg_aff, question_affix=q_aff,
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
                v_chunk = self._join_chunks([v_chunk, nc])
            elif cfg.negation_strategy == "negative_auxiliary":
                # Finnish-style inflected negative auxiliary!
                neg_aux = self.morph.inflect_verb(nm.syllables, "NEG.AUX", subject=subj_person, tense=tense)
                aux_c = {"ortho": neg_aux["ortho"], "ipa": neg_aux["ipa"].strip("/"), "seg": neg_aux["segmented"], "gloss": neg_aux["gloss"]}
                v_chunk = self._join_chunks([v_chunk, aux_c] if cfg.auxiliary_order == "VAux" else [aux_c, v_chunk])
            else:
                v_chunk = self._join_chunks([nc, v_chunk])

        if adverb:
            adv_c = self._word_chunk(adverb)
            v_chunk = self._join_chunks([adv_c, v_chunk] if self.syn.is_ov else [v_chunk, adv_c])

        # Assemble core clause constituents according to Word Order (81A) + Question inversion
        wo = cfg.word_order
        if question and cfg.polar_question == "inversion" and wo == "SVO":
            wo = "VSO"

        slots: list[dict[str, str]] = []
        if wo in ("SOV", "free"):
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
        punct = "?" if question else ("!" if mood == "IMP" else ".")
        ortho_sent = joined["ortho"][:1].upper() + joined["ortho"][1:] + punct if joined["ortho"] else ""
        return {
            "category": category,
            "english": english,
            "ortho": ortho_sent,
            "ipa": "/" + joined["ipa"] + "/",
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

        # 5. First-person singular + pronoun possession + Future tense
        examples.append(self.realize_clause(
            verb="give",
            subject="1SG",
            obj={"noun": "book", "possessor_pron": "1SG", "adjective": "old"},
            oblique=("to", {"noun": "teacher", "definite": True}),
            tense="FUT", aspect="PFV",
            english="I will give my old book to the teacher.",
            category="Future Tense & Dative/Recipient",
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

        # 12. Voice (Passive / Antipassive / Causative)
        voice_val = "PASS" if "PASS" in self.morph.voices else ("ANTIP" if "ANTIP" in self.morph.voices else "ACT")
        examples.append(self.realize_clause(
            verb="write",
            subject={"noun": "story", "definite": True, "adjective": "new"},
            oblique=("by" if "by" in self.lex else "with", {"noun": "writer", "definite": True}),
            tense="PST", voice=voice_val,
            english="The new story was written by the writer." if voice_val == "PASS" else "The new story is told with the writer.",
            category=f"Voice ({voice_val})",
        ))

        # 13. Relative Clause
        rel_v = self.morph.inflect_verb(self._stem("shine"), "shine", subject="3SG", tense="PRS", aspect="IPFV")
        rel_lk = self.syn.relativizer
        rel_chunk = {
            "ortho": f"{rel_lk.ortho} {rel_v['ortho']}",
            "ipa": f"{rel_lk.ipa.strip('/')} {rel_v['ipa'].strip('/')}",
            "seg": f"{rel_lk.ortho} {rel_v['segmented']}",
            "gloss": f"REL {rel_v['gloss']}",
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

        return examples
