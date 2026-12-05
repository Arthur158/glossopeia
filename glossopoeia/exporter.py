"""Language Pack Persistence, Markdown Grammar Sketch Renderer & Multi-Format Export."""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any

from .config import LanguageConfig
from .data_loader import SAVED_DIR
from .generator import GeneratedLanguage, generate_language


def render_markdown_summary(lang: GeneratedLanguage) -> str:
    """Render a publication-grade Markdown Grammar Sketch & Summary for a generated language."""
    p = lang.phonology.to_summary_dict()
    pt = lang.phonotactics.to_summary_dict()
    m = lang.morphology.to_summary_dict()
    s = lang.syntax.to_summary_dict()
    a = lang.lexicon.analytics
    par = lang.paradigms

    lines: list[str] = []
    lines.append(f"# {lang.name} `{lang.endonym_ipa}`")
    lines.append("")
    lines.append(f"> **Typological Profile:** {' · '.join(lang.typological_badges())}")
    lines.append(f"> **Seed:** `{lang.seed}` | **Aesthetic:** `{p['aesthetic_profile']}` | **Vocabulary:** `{a['total_words']:,}` words (`{a['num_multiword_families']:,}` multi-word semantic families)")
    lines.append("")

    # 1. Phonology
    lines.append("## 1. Phonology & Segment Inventory")
    lines.append("")
    metrics = p["metrics"]
    lines.append(
        f"- **Inventory Size:** {p['consonant_count']} consonants, {p['vowel_quality_count']} base vowel qualities "
        f"({p['total_vowel_phonemes']} total vowel phonemes, C/V ratio `{metrics['cv_ratio']}`)"
    )
    lines.append(
        f"- **Coherence Metrics:** PHOIBLE Naturalness `{metrics['coherence_score']}/100` · "
        f"Consonant Feature Economy `E={metrics['feature_economy_consonants']}` (Clements 2003) · "
        f"Vowel Dispersion `{metrics['vowel_dispersion_score']}/100` (Liljencrants & Lindblom 1972)"
    )
    for diag in metrics.get("diagnostics", []):
        lines.append(f"  - {diag}")
    lines.append("")

    # Consonant table grouped by manner
    lines.append("### Consonants (IPA / Orthography)")
    lines.append("")
    places_order = ["bilabial", "labiodental", "dental", "alveolar", "postalveolar", "retroflex", "palatal", "velar", "uvular", "pharyngeal", "glottal", "labial_velar"]
    active_places = [pl for pl in places_order if any(c["place"] == pl for c in p["consonants"])]
    manners_order = ["plosive", "nasal", "fricative", "affricate", "trill", "tap", "lateral", "lateral_fricative", "approximant"]
    active_manners = [mn for mn in manners_order if any(c["manner"] == mn for c in p["consonants"])]

    lines.append("| Manner | " + " | ".join(pl.replace("_", "-").title() for pl in active_places) + " |")
    lines.append("|---|" + "|".join(["---"] * len(active_places)) + "|")
    for mn in active_manners:
        row = [mn.replace("_", " ").title()]
        for pl in active_places:
            segs = [f"`{c['ipa']}` ⟨{c['ortho']}⟩" for c in p["consonants"] if c["manner"] == mn and c["place"] == pl]
            row.append(" ".join(segs) if segs else "—")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    lines.append("### Vowels")
    lines.append("")
    v_str = ", ".join(f"`/{v['ipa']}/` ⟨{v['ortho']}⟩ ({v['height']} {v['backness']})" for v in p["vowels"])
    lines.append(f"- **Qualities:** {v_str}")
    if p["long_vowels"]:
        lines.append("- **Long Vowels:** " + ", ".join(f"`/{x['ipa']}/` ⟨{x['ortho']}⟩" for x in p["long_vowels"]))
    if p["nasal_vowels"]:
        lines.append("- **Nasal Vowels:** " + ", ".join(f"`/{x['ipa']}/` ⟨{x['ortho']}⟩" for x in p["nasal_vowels"]))
    if p["diphthongs"]:
        lines.append("- **Diphthongs:** " + ", ".join(f"`/{x['ipa']}/` ⟨{x['ortho']}⟩" for x in p["diphthongs"]))
    lines.append("")

    # 2. Phonotactics & Prosody
    lines.append("## 2. Phonotactics, Syllables & Prosody")
    lines.append("")
    lines.append(f"- **Syllable Complexity:** `{pt['syllable_complexity']}` (Effective capacity: `{pt['bits_per_syllable']}` bits/syllable)")
    lines.append(f"- **Onset Clusters:** `{pt['onset_clusters']}` (SSP Min Sonority Distance: `{pt['min_sonority_distance']}`) — e.g. {', '.join('`'+x+'`' for x in pt['sample_onset_clusters'][:10]) or 'none'}")
    lines.append(f"- **Codas:** `{pt['coda_restriction']}` — e.g. {', '.join('`'+x+'`' for x in pt['sample_codas'][:12]) or 'open CV only'}")
    lines.append(f"- **Stress:** `{pt['stress']}` | **Tone:** `{pt['tone']}` | **Vowel Harmony:** `{pt['vowel_harmony']}`")
    active_rules = [k.replace("_", " ") for k, v in pt["rules"].items() if v]
    lines.append(f"- **Active Morphophonological Sandhi:** {', '.join(active_rules) if active_rules else 'minimal'}")
    lines.append("")

    # 3. Morphology & Paradigms
    lines.append("## 3. Morphology, Declension & Conjugation")
    lines.append("")
    lines.append(
        f"- **Type:** `{m['morph_type']}` | **Inflection Strategy:** `{m['inflection_strategy']}` "
        f"(Stem Modification Rate: `{int(round(m.get('stem_modification_rate', 0.0) * 100))}%`) | "
        f"**Affix Position:** `{m['affix_position']}` | **Locus:** `{m['locus_of_marking']}` | **Alignment:** `{m['alignment']}`"
    )
    if m.get("stem_mutation_rules"):
        mut_list = "; ".join(f"**{r['name']}** (*{r['citation']}*)" for r in m["stem_mutation_rules"])
        lines.append(f"- **Active Stem-Modification Mechanisms:** {mut_list}")
    lines.append(
        f"- **Nominal:** Number `{', '.join(m['numbers'])}` · Gender/Classes `{', '.join(m['genders']) or 'none'}` · "
        f"Cases ({m['case_count']}): `{', '.join(c['code'] for c in m['cases']) or 'none'}` · Definiteness `{m['definiteness']}`"
    )
    lines.append(
        f"- **Verbal (Bybee Relevance Order):** Agreement `{m['verb_agreement']}` · Clusivity `{m['clusivity']}` · "
        f"Tense `{', '.join(m['tenses']) or 'tenseless'}` · Aspect `{', '.join(m['aspects']) or 'none'}` · "
        f"Mood `{', '.join(m['moods'])}` · Evidentiality `{', '.join(m['evidentials']) or 'none'}` · Voice `{', '.join(m['voices'])}`"
    )
    lines.append("")

    # Noun declension sample
    for ns in par["noun_declensions"][:2]:
        lines.append(f"### Noun Declension — *{ns['gloss']}* (`{ns['stem_ortho']}`, Class {ns['decl_class']}{', ' + ns['gender'] if ns['gender'] else ''})")
        lines.append("")
        nums = ns["numbers"]
        lines.append("| Case | " + " | ".join(nums) + " |")
        lines.append("|---|" + "|".join(["---"] * len(nums)) + "|")
        for r in ns["rows"]:
            cells = [f"**{r['forms'][n]['ortho']}** `{r['forms'][n]['seg']}`" for n in nums]
            lines.append(f"| {r['case']} ({r['case_name']}) | " + " | ".join(cells) + " |")
        lines.append("")

    # Verb conjugation sample
    vc = par["verb_conjugation"]
    lines.append(f"### Verb Conjugation — *to {vc['gloss']}* (`{vc['stem_ortho']}` {vc['stem_ipa']})")
    lines.append("")
    tcols = vc["tenses"]
    lines.append("| Person | " + " | ".join(tcols) + " |")
    lines.append("|---|" + "|".join(["---"] * len(tcols)) + "|")
    for r in vc["rows"]:
        cells = [f"**{r['forms'][t]['ortho']}** `{r['forms'][t]['seg']}`" for t in tcols]
        lines.append(f"| {r['person']} | " + " | ".join(cells) + " |")
    lines.append("")

    if vc["tame_showcase"]:
        lines.append("**Aspect, Mood, Evidentiality & Voice Forms (3SG):**")
        lines.append("")
        for t_item in vc["tame_showcase"]:
            lines.append(f"- **{t_item['category']} ({t_item['label']}):** **{t_item['ortho']}** `{t_item['ipa']}` (`{t_item['gloss']}`)")
        lines.append("")

    # Derivational morphology showcase
    lines.append("### Derivational Morphology & Word-Formation Examples")
    lines.append("")
    lines.append("| Operator | Meaning | Affix | Examples from Generated Lexicon |")
    lines.append("|---|---|---|---|")
    for d in par["derivations"]:
        ex_str = "; ".join(f"*{x['base_gloss']}* (`{x['base_ortho']}`) → **{x['derived_ortho']}** *{x['derived_gloss']}* (`{x['segmented']}`)" for x in d["samples"][:2])
        lines.append(f"| `{d['operator']}` ({d['gloss']}) | {d['description']} | {', '.join('`'+af+'`' for af in d['affixes'])} | {ex_str} |")
    lines.append("")

    # 4. Syntax
    lines.append("## 4. Syntax & Word Order")
    lines.append("")
    lines.append(f"- **Clause Template:** `{s['clause_template']}`")
    lines.append(f"- **Noun Phrase Template:** `{s['np_template']}`")
    lines.append(f"- **Compound Order:** `{s['compound_order']}` | **Negation:** `{s['negation_strategy']}` (`{s['negation_form']}`) | **Polar Question:** `{s['polar_question']}` (`{s['question_form']}`)")
    lines.append(f"- **Copula:** `{s['copula_strategy']}` | **Possession:** `{s['possession_marking']}` | **Pro-Drop:** `{s['pro_drop']}` | **Adjective Agreement:** `{s['adjective_agreement']}`")
    lines.append(
        f"- **Discourse & Complex Syntax:** Subordination `{s.get('subordination_strategy', 'complementizer')}` | "
        f"Comparative `{s.get('comparative_strategy', 'particle_standard')}` (WALS 121A) | "
        f"Topic/Focus `{s.get('topic_focus_marking', 'none')}` | "
        f"Split Ergativity `{s.get('split_ergativity', 'none')}` | "
        f"External Sandhi `{s.get('external_sandhi', 'none')}`"
    )
    lines.append(f"- **Numeral Base:** `{s['numeral_base']}` | **WALS/Dryer Harmonicity:** `{s['wals_harmony_score']}/100`")
    lines.append("")

    # Numerals
    lines.append("### Numerals")
    lines.append("")
    lines.append(", ".join(f"**{r['gloss']}** = *{r['ortho']}* (`{r['morpheme_gloss']}`)" for r in par["numerals"]["rows"]))
    lines.append("")

    # 5. Example Sentences (Leipzig Interlinear Glosses)
    lines.append("## 5. Example Sentences & *The North Wind and the Sun* (Leipzig Glosses)")
    lines.append("")
    for idx, ex in enumerate(lang.examples, start=1):
        lines.append(f"### {idx}. {ex['category']}")
        lines.append(f"- **Orthography:** **{ex['ortho']}**")
        lines.append(f"- **IPA:** `{ex['ipa']}`")
        lines.append(f"- **Morphemes:** `{ex['segmented']}`")
        lines.append(f"- **Gloss:** `{ex['gloss']}`")
        lines.append(f"- **English:** “{ex['english']}”")
        lines.append("")

    # 6. Semantic Subtree Families & Lexicon Sample
    lines.append("## 6. Lexicon Analytics & Semantic Word Families")
    lines.append("")
    lines.append(f"- **Total Words:** {a['total_words']:,} | **Unique Forms:** {a['unique_forms']:,} | **Atomic Roots:** {a['origin_counts'].get('root', 0):,} ({round(a['root_ratio']*100, 1)}%)")
    lines.append(f"- **Origin Breakdown:** " + ", ".join(f"`{k}`: {v:,}" for k, v in a["origin_counts"].items()))
    lines.append("- **Zipf's Law of Abbreviation Check (Length vs Frequency Rank):** " + " → ".join(f"Rank {b['bucket']}: `{b['mean_chars']}` chars (`{b['mean_syllables']}` syl)" for b in a["zipf_length_curve"]))
    lines.append("")

    lines.append("### Sample Semantic Families (Subtrees of the CLICS³ + WordNet Graph)")
    lines.append("")
    for fam in a["showcase_families"][:8]:
        fg = lang.get_family_graph(fam["root_id"])
        mems = [n for n in fg["nodes"] if not n.get("external_compound_part")]
        root_n = fg["root"]
        lines.append(f"- **Root `{root_n['ortho']}`** (*{root_n['gloss']}*, `{root_n['ipa']}`) — {len(mems)} words:")
        for mn in mems[1:9]:
            lines.append(f"  - **{mn['ortho']}** *{mn['gloss']}* (`{mn['pos']}`, `{mn['origin']}:{mn['relation']}`, `{mn['segmented']}` = `{mn['morpheme_gloss']}`)")
    lines.append("")

    lines.append("### Core Swadesh Vocabulary Sample (First 60 Entries)")
    lines.append("")
    lines.append("| English | Word | IPA | POS | Origin | Etymology / Morphemes |")
    lines.append("|---|---|---|---|---|---|")
    for lex in lang.lexicon.entries[:60]:
        lines.append(f"| {lex.gloss} | **{lex.ortho}** | `{lex.ipa}` | {lex.pos} | {lex.origin} | `{lex.segmented}` ({lex.morpheme_gloss}) |")
    lines.append("")

    lines.append("## 7. Concise Language Configuration (`config.yaml`)")
    lines.append("")
    lines.append("```yaml")
    lines.append(lang.resolved_config.to_yaml().strip())
    lines.append("```")
    return "\n".join(lines) + "\n"


def render_dictionary_csv(lang: GeneratedLanguage) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "rank", "gloss", "word", "ipa", "pos", "domain", "origin",
        "root_id", "parent_id", "parent2_id", "relation",
        "segmented", "morpheme_gloss", "gender", "decl_class", "conj_class", "definition",
    ])
    for lex in lang.lexicon.entries:
        writer.writerow([
            lex.rank, lex.gloss, lex.ortho, lex.ipa, lex.pos, lex.domain, lex.origin,
            lex.root_id, lex.parent_id or "", lex.parent2_id or "", lex.relation,
            lex.segmented, lex.morpheme_gloss, lex.gender, lex.decl_class, lex.conj_class, lex.definition,
        ])
    return buf.getvalue()


def save_language(lang: GeneratedLanguage, target_dir: Path | None = None) -> Path:
    """Save a complete Language Pack to saved_languages/<slug>/."""
    base = target_dir or SAVED_DIR
    base.mkdir(parents=True, exist_ok=True)
    safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", lang.slug).strip("-") or "language"
    out_dir = base / safe_slug
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Concise reproducible YAML config
    (out_dir / "config.yaml").write_text(lang.resolved_config.to_yaml(), encoding="utf-8")
    # 2. Full Markdown Grammar Reference
    (out_dir / "summary.md").write_text(render_markdown_summary(lang), encoding="utf-8")
    # 3. Structured JSON summary (for instant reloading / metadata listing)
    summary_dict = lang.to_summary_dict()
    (out_dir / "summary.json").write_text(json.dumps(summary_dict, ensure_ascii=False, indent=2), encoding="utf-8")
    # 4. Full 10,000-word dictionary in CSV and JSON
    (out_dir / "dictionary.csv").write_text(render_dictionary_csv(lang), encoding="utf-8")
    dict_records = [lex.to_dict() for lex in lang.lexicon.entries]
    (out_dir / "dictionary.json").write_text(json.dumps(dict_records, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    return out_dir


def list_saved_languages(base_dir: Path | None = None) -> list[dict[str, Any]]:
    base = base_dir or SAVED_DIR
    if not base.exists():
        return []
    items = []
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        sj = d / "summary.json"
        if sj.exists():
            try:
                meta = json.loads(sj.read_text(encoding="utf-8"))
                items.append({
                    "slug": d.name,
                    "name": meta.get("name", d.name),
                    "endonym_ipa": meta.get("endonym_ipa", ""),
                    "seed": meta.get("seed", ""),
                    "badges": meta.get("badges", []),
                    "total_words": meta.get("lexicon_analytics", {}).get("total_words", 0),
                    "path": str(d),
                })
            except Exception:
                continue
    return items


def load_saved_language(slug: str, base_dir: Path | None = None) -> GeneratedLanguage:
    base = base_dir or SAVED_DIR
    safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", slug).strip("-")
    cfg_path = base / safe_slug / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Saved language '{slug}' not found at {cfg_path}")
    cfg = LanguageConfig.from_yaml(cfg_path.read_text(encoding="utf-8"))
    return generate_language(cfg)


def build_zip_bundle(lang: GeneratedLanguage) -> bytes:
    """Create an in-memory ZIP bundle containing YAML config, Markdown grammar book, CSV & JSON dictionary."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{lang.slug}/config.yaml", lang.resolved_config.to_yaml())
        zf.writestr(f"{lang.slug}/summary.md", render_markdown_summary(lang))
        zf.writestr(f"{lang.slug}/summary.json", json.dumps(lang.to_summary_dict(), ensure_ascii=False, indent=2))
        zf.writestr(f"{lang.slug}/dictionary.csv", render_dictionary_csv(lang))
        zf.writestr(
            f"{lang.slug}/dictionary.json",
            json.dumps([lex.to_dict() for lex in lang.lexicon.entries], ensure_ascii=False, separators=(",", ":")),
        )
    return buf.getvalue()
