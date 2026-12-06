"""Unified Language Generator Orchestrator: connects Layers 1–5 into a complete GeneratedLanguage."""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass
from typing import Any

from .config import LanguageConfig, apply_preset
from .lexicon import GeneratedLexicon, Lexeme, generate_lexicon
from .morphology import CASE_FULL_NAMES, DERIVATIONAL_OPERATORS, MorphologySystem, generate_morphology
from .phonology import PhonologySystem, generate_phonology
from .phonotactics import PhonotacticSystem, generate_phonotactics
from .rng import SeededRNG
from .syntax import ClauseRealizer, SyntaxSystem, generate_syntax, resolve_word_order_early


@dataclass
class GeneratedLanguage:
    name: str
    endonym_ipa: str
    slug: str
    seed: int | str
    resolved_config: LanguageConfig
    phonology: PhonologySystem
    phonotactics: PhonotacticSystem
    morphology: MorphologySystem
    syntax: SyntaxSystem
    lexicon: GeneratedLexicon
    realizer: ClauseRealizer
    examples: list[dict[str, Any]]
    paradigms: dict[str, Any]
    generation_ms: int
    endonym_phonetic: str = ""

    def typological_badges(self) -> list[str]:
        m = self.morphology.resolved_config
        s = self.syntax.resolved_config
        pt = self.phonotactics.resolved_config
        badges = [
            s.word_order,
            m.morph_type.capitalize(),
            m.alignment.replace("_", "-").title(),
            f"{len(self.morphology.cases)} Cases" if self.morphology.cases else "Caseless",
            f"{len(self.phonology.consonants)}C / {len(self.phonology.vowels)}V",
        ]
        if pt.tone != "none":
            badges.append(f"Tone: {pt.tone.replace('_', ' ')}")
        if pt.vowel_harmony != "none":
            badges.append(f"{pt.vowel_harmony.replace('_', '/').title()} Harmony")
        if m.inflection_strategy not in ("auto", "analytic", "compact_affixal"):
            badges.append(m.inflection_strategy.replace("_", " ").title())
        if isinstance(m.stem_mutations, list):
            core_muts = [x for x in m.stem_mutations if x != "thematic_replacement"]
            if core_muts:
                short_names = {
                    "ablaut": "Ablaut",
                    "umlaut": "Umlaut",
                    "consonant_gradation": "Gradation",
                    "initial_mutation": "Lenition",
                    "vowel_length_shift": "Quantity",
                    "tone_shift": "Tone-Infl.",
                    "subtractive": "Subtractive",
                    "broken_plural": "Broken-PL",
                    "infix": "Infix",
                    "circumfix": "Circumfix",
                    "partial_reduplication": "Partial-Redup",
                }
                badges.append(" + ".join(short_names.get(x, x) for x in core_muts[:2]))
        if m.evidentiality != "none":
            badges.append(f"Evidential: {m.evidentiality.replace('_', ' ')}")
        if m.clusivity:
            badges.append("Clusivity")
        return badges

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "endonym_ipa": self.endonym_ipa,
            "endonym_phonetic": self.endonym_phonetic or f"[{self.endonym_ipa.strip('/')}]",
            "slug": self.slug,
            "seed": self.seed,
            "generation_ms": self.generation_ms,
            "badges": self.typological_badges(),
            "config_yaml": self.resolved_config.to_yaml(),
            "config": self.resolved_config.to_concise_dict(),
            "phonology": self.phonology.to_summary_dict(),
            "phonotactics": self.phonotactics.to_summary_dict(),
            "morphology": self.morphology.to_summary_dict(),
            "syntax": self.syntax.to_summary_dict(),
            "lexicon_analytics": self.lexicon.analytics,
            "paradigms": self.paradigms,
            "examples": self.examples,
        }

    def get_family_graph(self, root_id: str) -> dict[str, Any]:
        """Return nodes and directed derivation/compound/colexification edges for a semantic family."""
        lex = self.lexicon.by_id.get(root_id)
        if not lex:
            return {"root_id": root_id, "nodes": [], "edges": []}
        actual_root = lex.root_id
        member_ids = self.lexicon.families.get(actual_root, [actual_root])
        member_set = set(member_ids)

        nodes = []
        edges = []
        for mid in member_ids:
            m = self.lexicon.by_id.get(mid)
            if not m:
                continue
            nodes.append(m.to_dict())
            if m.parent_id and m.parent_id in member_set:
                edges.append({
                    "source": m.parent_id,
                    "target": m.id,
                    "relation": m.relation,
                    "origin": m.origin,
                })
            if m.parent2_id:
                if m.parent2_id not in member_set and m.parent2_id in self.lexicon.by_id:
                    # Include external second root for transparent compound visualization
                    ext = self.lexicon.by_id[m.parent2_id]
                    nodes.append({**ext.to_dict(), "external_compound_part": True})
                    member_set.add(m.parent2_id)
                edges.append({
                    "source": m.parent2_id,
                    "target": m.id,
                    "relation": "compound_modifier",
                    "origin": m.origin,
                })

        return {
            "root_id": actual_root,
            "root": self.lexicon.by_id[actual_root].to_dict(),
            "nodes": nodes,
            "edges": edges,
        }

    def search_dictionary(
        self,
        q: str = "",
        pos: str = "",
        origin: str = "",
        domain: str = "",
        page: int = 1,
        page_size: int = 50,
    ) -> dict[str, Any]:
        ql = q.strip().lower()
        results: list[Lexeme] = []
        for lex in self.lexicon.entries:
            if pos and lex.pos != pos:
                continue
            if origin and lex.origin != origin:
                continue
            if domain and lex.domain != domain:
                continue
            if ql:
                if (
                    ql not in lex.gloss.lower()
                    and ql not in lex.ortho.lower()
                    and ql not in lex.ipa.lower()
                    and ql not in lex.definition.lower()
                    and ql not in lex.relation.lower()
                ):
                    continue
            results.append(lex)

        total = len(results)
        start = max(0, (page - 1) * page_size)
        page_items = results[start : start + page_size]
        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "items": [x.to_dict() for x in page_items],
        }


def _slugify(name: str) -> str:
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-zA-Z0-9]+", "-", ascii_name.strip().lower()).strip("-")
    return s or "language"


def _generate_endonym(
    pt: PhonotacticSystem,
    morph: MorphologySystem,
    lexicon: GeneratedLexicon,
    rng: SeededRNG,
) -> tuple[str, str]:
    """Generate a resonant, faction-worthy native endonym for the language."""
    # Derive gracefully from the language's own phonology (2-3 syllables, resonant cadence)
    for _ in range(20):
        n_syl = 2 if pt.bits_per_syllable >= 10.5 else rng.choice([2, 3])
        syls = pt.generate_root(rng, target_syllables=n_syl, is_function_word=False, pos="N")
        # Optionally attach the language's own relational/pertainym suffix (-ish/-ian)
        if rng.bernoulli(0.45) and "pertainym" in morph.derivational_affixes and len(syls) == 2:
            af = morph.derivational_affixes["pertainym"][0]
            if af.position == "suffix" and len(af.syllables) == 1:
                syls = pt.join_morphemes(syls, af.syllables)
        o, ipa = pt.render_word(syls)
        if 4 <= len(o) <= 12:
            return o[:1].upper() + o[1:], ipa
    syls = pt.generate_root(rng, target_syllables=2, pos="N")
    o, ipa = pt.render_word(syls)
    return o[:1].upper() + o[1:], ipa


def _build_paradigms(
    pt: PhonotacticSystem,
    morph: MorphologySystem,
    syntax: SyntaxSystem,
    lexicon: GeneratedLexicon,
) -> dict[str, Any]:
    """Build complete readable grammatical paradigm tables for the Language Summary."""
    # 1. Sample Noun Declension Table (all Cases × Numbers across Declension Classes!)
    noun_samples = []
    sample_glosses = ["star", "wolf", "mountain", "water", "king", "queen", "tree", "river", "sword", "forest", "shadow", "heart", "stone", "mother", "father"]
    chosen_nouns = [lexicon.by_id[g] for g in sample_glosses if g in lexicon.by_id and lexicon.by_id[g].pos == "N"]
    n_decl = int(morph.resolved_config.declension_classes)
    # Pick representative evocative nouns covering distinct genders (M/F/N) and declension classes!
    rep_nouns: list[Lexeme] = []
    if morph.genders:
        seen_g: set[str] = set()
        seen_cls: set[int] = set()
        target_n = min(3, len(morph.genders))
        # Pass 1: maximize BOTH distinct genders AND distinct declension classes (e.g. M/Cls1, F/Cls2, N/Cls3!)
        for pool in (chosen_nouns, [lx for lx in lexicon.entries if lx.pos == "N" and lx.origin == "root"]):
            for lex in pool:
                if lex.gender and lex.gender not in seen_g and (len(seen_cls) >= n_decl or lex.decl_class not in seen_cls):
                    seen_g.add(lex.gender)
                    seen_cls.add(lex.decl_class)
                    rep_nouns.append(lex)
                if len(rep_nouns) >= target_n:
                    break
            if len(rep_nouns) >= target_n:
                break
        # Pass 2: fill any remaining unseen gender regardless of declension class
        if len(rep_nouns) < target_n:
            for lex in [*chosen_nouns, *(lx for lx in lexicon.entries if lx.pos == "N" and lx.origin == "root")]:
                if lex.gender and lex.gender not in seen_g:
                    seen_g.add(lex.gender)
                    rep_nouns.append(lex)
                if len(rep_nouns) >= target_n:
                    break
    if not rep_nouns or (not morph.genders and n_decl > 1):
        by_dcls: dict[int, Lexeme] = {n.decl_class: n for n in rep_nouns}
        for lex in chosen_nouns:
            if lex.decl_class not in by_dcls:
                by_dcls[lex.decl_class] = lex
        for lex in lexicon.entries:
            if len(by_dcls) >= n_decl:
                break
            if lex.pos == "N" and lex.origin == "root" and lex.rank > 80 and lex.decl_class not in by_dcls:
                by_dcls[lex.decl_class] = lex
        rep_nouns = [by_dcls[c] for c in sorted(by_dcls)] or chosen_nouns[:1]
    rep_nouns.sort(key=lambda x: x.decl_class)

    for n_lex in rep_nouns:
        rows = []
        case_list = morph.cases or ["BASE"]
        for cs in case_list:
            row_cells = {}
            for num in morph.numbers:
                inf = morph.inflect_noun(
                    n_lex.syllables, n_lex.gloss,
                    case=(cs if morph.cases else "NOM"),
                    number=num, definite=False,
                    decl_class=n_lex.decl_class, gender=n_lex.gender,
                )
                row_cells[num] = {"ortho": inf["ortho"], "ipa": inf["ipa"], "phonetic_ipa": inf.get("phonetic_ipa", ""), "seg": inf["segmented"]}
            rows.append({
                "case": cs,
                "case_name": CASE_FULL_NAMES.get(cs, "Uninflected Stem"),
                "forms": row_cells,
            })
        noun_samples.append({
            "decl_class": n_lex.decl_class,
            "gloss": n_lex.gloss,
            "stem_ortho": n_lex.ortho,
            "stem_ipa": n_lex.ipa,
            "gender": n_lex.gender,
            "numbers": morph.numbers,
            "rows": rows,
        })

    # 2. Sample Verb Conjugation Table (Persons × Tenses/Aspects + TAME/Evidential showcase)
    verb_lex = next((lexicon.by_id[g] for g in ("speak", "see", "walk", "build", "sing") if g in lexicon.by_id), None)
    if not verb_lex:
        verb_lex = next((x for x in lexicon.entries if x.pos == "V"), lexicon.entries[0])

    tense_cols = morph.tenses or ["BASE"]
    conj_rows = []
    for prs in morph.persons:
        cells = {}
        for tn in tense_cols:
            inf = morph.inflect_verb(
                verb_lex.syllables, verb_lex.gloss, subject=prs,
                tense=(tn if morph.tenses else "PRS"),
                aspect=(morph.aspects[0] if morph.aspects else ""),
                mood="IND", conj_class=verb_lex.conj_class,
            )
            cells[tn] = {"ortho": inf["ortho"], "ipa": inf["ipa"], "phonetic_ipa": inf.get("phonetic_ipa", ""), "seg": inf["segmented"]}
        conj_rows.append({"person": prs, "forms": cells})

    # TAME / Evidentiality / Voice showcase on 3SG of the same verb
    tame_showcase = []
    for asp in morph.aspects:
        inf = morph.inflect_verb(verb_lex.syllables, verb_lex.gloss, subject="3SG", aspect=asp)
        tame_showcase.append({"category": "Aspect", "label": asp, "ortho": inf["ortho"], "ipa": inf["ipa"], "phonetic_ipa": inf.get("phonetic_ipa", ""), "gloss": inf["gloss"]})
    for md in morph.moods:
        if md != "IND":
            inf = morph.inflect_verb(verb_lex.syllables, verb_lex.gloss, subject="2SG" if md == "IMP" else "3SG", mood=md)
            tame_showcase.append({"category": "Mood", "label": md, "ortho": inf["ortho"], "ipa": inf["ipa"], "phonetic_ipa": inf.get("phonetic_ipa", ""), "gloss": inf["gloss"]})
    for ev in morph.evidentials:
        inf = morph.inflect_verb(verb_lex.syllables, verb_lex.gloss, subject="3SG", tense="PST", evidential=ev)
        tame_showcase.append({"category": "Evidential", "label": ev, "ortho": inf["ortho"], "ipa": inf["ipa"], "phonetic_ipa": inf.get("phonetic_ipa", ""), "gloss": inf["gloss"]})
    for vc in morph.voices:
        if vc != "ACT":
            subj_v = "3PL" if vc == "RECP" else "3SG"
            inf = morph.inflect_verb(verb_lex.syllables, verb_lex.gloss, subject=subj_v, voice=vc)
            tame_showcase.append({"category": "Voice", "label": vc, "ortho": inf["ortho"], "ipa": inf["ipa"], "phonetic_ipa": inf.get("phonetic_ipa", ""), "seg": inf["segmented"], "gloss": inf["gloss"]})

    # 3. Personal Pronoun Table (across first 4 cases, honoring suppletive OBL/GEN forms!)
    pron_cases = morph.cases[:4] if morph.cases else ["BASE"]
    pron_rows = []
    for prs in morph.persons:
        stem = morph.pronoun_stems[prs]
        cells = {}
        for cs in pron_cases:
            eff_c = cs if morph.cases else "NOM"
            if eff_c == "GEN" and (prs, "GEN") in morph.suppletive_pronouns:
                s_p = morph.suppletive_pronouns[(prs, "GEN")]
                o_p, ipa_p = morph.phonotactics.render_word(s_p)
                cells[cs] = {"ortho": o_p, "ipa": ipa_p, "phonetic_ipa": morph.phonotactics.render_phonetic(s_p)}
            elif eff_c not in ("NOM", "ABS", "INT", "DIR") and (prs, "OBL") in morph.suppletive_pronouns:
                s_p = morph.suppletive_pronouns[(prs, "OBL")]
                o_p, ipa_p = morph.phonotactics.render_word(s_p)
                cells[cs] = {"ortho": o_p, "ipa": ipa_p, "phonetic_ipa": morph.phonotactics.render_phonetic(s_p)}
            else:
                inf = morph.inflect_noun(stem, prs, case=eff_c, number="SG", skip_article=True)
                cells[cs] = {"ortho": inf["ortho"], "ipa": inf["ipa"], "phonetic_ipa": inf.get("phonetic_ipa", "")}
        poss_af = morph.possessive_affixes.get(prs)
        pron_rows.append({
            "person": prs,
            "cases": cells,
            "possessive_affix": ("-" + poss_af.ortho if poss_af and poss_af.position == "suffix" else (poss_af.ortho + "-" if poss_af else "")),
        })

    # 4. Real Derivational Word-Formation Examples pulled from the generated 10k lexicon!
    deriv_examples: list[dict[str, Any]] = []
    by_rel: dict[str, list[Lexeme]] = {}
    for lex in lexicon.entries:
        if lex.parent_id and lex.origin in ("derived", "templatic", "analytic_compound", "reduplicated", "compound", "colexified"):
            by_rel.setdefault(lex.relation, []).append(lex)

    for op_key, op_gloss, op_desc, _pout in DERIVATIONAL_OPERATORS:
        cands = by_rel.get(op_key, []) or by_rel.get(f"analytic:{op_key}", [])
        if not cands:
            continue
        samples = []
        for lex in cands[:3]:
            parent = lexicon.by_id.get(lex.parent_id) if lex.parent_id else None
            if parent:
                samples.append({
                    "base_gloss": parent.gloss,
                    "base_ortho": parent.ortho,
                    "derived_gloss": lex.gloss,
                    "derived_ortho": lex.ortho,
                    "derived_ipa": lex.ipa,
                    "segmented": lex.segmented,
                    "morpheme_gloss": lex.morpheme_gloss,
                })
        if samples:
            deriv_examples.append({
                "operator": op_key,
                "gloss": op_gloss,
                "description": op_desc,
                "affixes": [
                    (
                        af.ortho if af.position in ("infix", "circumfix", "reduplication", "mutation")
                        else ("-" + af.ortho if af.position == "suffix" else af.ortho + "-")
                    )
                    for af in morph.derivational_affixes.get(op_key, [])
                ],
                "samples": samples,
            })

    # Compound & Colexification Showcase
    compound_samples = []
    for lex in lexicon.entries:
        if lex.origin == "compound" and lex.parent_id and lex.parent2_id and lex.pos != "NUM":
            p1 = lexicon.by_id.get(lex.parent_id)
            p2 = lexicon.by_id.get(lex.parent2_id)
            if p1 and p2:
                compound_samples.append({
                    "gloss": lex.gloss, "ortho": lex.ortho, "ipa": lex.ipa,
                    "segmented": lex.segmented, "morpheme_gloss": lex.morpheme_gloss,
                })
        if len(compound_samples) >= 12:
            break

    colex_samples = []
    for lex in lexicon.entries:
        if lex.origin == "colexified" and lex.parent_id:
            p1 = lexicon.by_id.get(lex.parent_id)
            if p1:
                colex_samples.append({
                    "word_ortho": lex.ortho, "ipa": lex.ipa,
                    "concept_a": p1.gloss, "concept_b": lex.gloss,
                })
        if len(colex_samples) >= 12:
            break

    # 5. Numeral System Table
    num_keys = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "twenty", "hundred", "thousand"]
    num_rows = []
    for nk in num_keys:
        if nk in lexicon.by_id:
            lx = lexicon.by_id[nk]
            num_rows.append({
                "gloss": nk, "ortho": lx.ortho, "ipa": lx.ipa,
                "segmented": lx.segmented, "morpheme_gloss": lx.morpheme_gloss,
            })

    return {
        "noun_declensions": noun_samples,
        "verb_conjugation": {
            "gloss": verb_lex.gloss,
            "stem_ortho": verb_lex.ortho,
            "stem_ipa": verb_lex.ipa,
            "conj_class": verb_lex.conj_class,
            "tenses": tense_cols,
            "rows": conj_rows,
            "tame_showcase": tame_showcase,
        },
        "pronouns": {
            "cases": pron_cases,
            "rows": pron_rows,
        },
        "derivations": deriv_examples,
        "compounds": compound_samples,
        "colexifications": colex_samples,
        "numerals": {
            "base": syntax.resolved_config.numeral_base,
            "rows": num_rows,
        },
    }


def generate_language(config: LanguageConfig | dict[str, Any] | None = None) -> GeneratedLanguage:
    """
    Generate a complete, deterministic, 10,000-word natural-grade language from a LanguageConfig.
    """
    t0 = time.perf_counter()
    if config is None:
        cfg = LanguageConfig()
    elif isinstance(config, dict):
        cfg = LanguageConfig.model_validate(config)
    else:
        cfg = config.model_copy(deep=True)

    # Apply preset beneath explicit overrides
    cfg = apply_preset(cfg)

    master_rng = SeededRNG(cfg.seed, salt="glossopoeia-v1")

    # Layer 1: Phonology
    phonology = generate_phonology(cfg, master_rng.fork("layer1_phonology"))

    # Layer 2: Phonotactics, Syllables, Prosody & Morphophonology
    phonotactics = generate_phonotactics(cfg, phonology, master_rng.fork("layer2_phonotactics"))

    # Resolve core word order early (WALS 81A) so Morphology (affix pos) & Syntax harmonize cleanly!
    word_order = resolve_word_order_early(cfg, master_rng.fork("layer4_word_order"))

    # Layer 3: Morphology, Declension, Conjugation & Derivational Semantics
    morphology = generate_morphology(cfg, phonotactics, master_rng.fork("layer3_morphology"), word_order_hint=word_order)

    # Layer 4: Syntax & WALS Correlations
    syntax = generate_syntax(cfg, phonotactics, morphology, master_rng.fork("layer4_syntax"), resolved_word_order=word_order)

    # Layer 5: 10,000-Word Seeded Semantic Subtree Lexicon
    lexicon = generate_lexicon(cfg, phonotactics, morphology, syntax, master_rng.fork("layer5_lexicon"))

    # Endonym (self-name)
    if cfg.name == "auto" or not str(cfg.name).strip():
        lang_name, endo_ipa = _generate_endonym(phonotactics, morphology, lexicon, master_rng.fork("endonym"))
    else:
        lang_name = str(cfg.name).strip()
        endo_ipa = f"/{lang_name.lower()}/"

    # Assemble fully resolved config (every "auto" replaced with the exact chosen linguistic parameter!)
    resolved = LanguageConfig(
        name=lang_name,
        seed=cfg.seed,
        preset=cfg.preset,
        aesthetic_profile=phonology.aesthetic_profile,  # type: ignore
        phonology=phonology.resolved_config,
        phonotactics=phonotactics.resolved_config,
        morphology=morphology.resolved_config,
        syntax=syntax.resolved_config,
        lexicon=lexicon.resolved_config or cfg.lexicon.model_copy(deep=True),
    )

    realizer = ClauseRealizer(syntax, lexicon.lookup_map())
    examples = realizer.generate_showcase_examples()
    paradigms = _build_paradigms(phonotactics, morphology, syntax, lexicon)

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    endo_phonetic = phonotactics.apply_allophony_to_ipa_phrase(endo_ipa)
    return GeneratedLanguage(
        name=lang_name,
        endonym_ipa=endo_ipa,
        endonym_phonetic=endo_phonetic,
        slug=_slugify(f"{lang_name}-{cfg.seed}"),
        seed=cfg.seed,
        resolved_config=resolved,
        phonology=phonology,
        phonotactics=phonotactics,
        morphology=morphology,
        syntax=syntax,
        lexicon=lexicon,
        realizer=realizer,
        examples=examples,
        paradigms=paradigms,
        generation_ms=elapsed_ms,
    )
