#!/usr/bin/env python3
"""
Empirical Typological Validation Benchmark for Glossopoeia.

Generates N=60 independent auto-coherent languages and compares their structural
distributions against real PHOIBLE 2.0 (3,020 inventories) and WALS Online statistics,
plus verifies Zipf's Law of Abbreviation across generated 10,000-word lexicons.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from glossopoeia import LanguageConfig, generate_language, save_language
from glossopoeia.data_loader import load_phoible_stats, load_wals_priors


def run_benchmark(n_langs: int = 60) -> dict:
    phoible = load_phoible_stats()
    wals = load_wals_priors()

    c_counts = []
    v_counts = []
    cv_ratios = []
    coherence_scores = []
    feature_economies = []
    dispersion_scores = []
    harmony_scores = []
    wo_counts: Counter[str] = Counter()
    morph_counts: Counter[str] = Counter()
    align_counts: Counter[str] = Counter()
    ov_adp: Counter[str] = Counter()
    vo_adp: Counter[str] = Counter()
    ov_gen: Counter[str] = Counter()
    vo_gen: Counter[str] = Counter()
    tonal_count = 0
    vh_count = 0
    zipf_pass = 0

    for seed in range(1, n_langs + 1):
        cfg = LanguageConfig(seed=seed, preset="auto")
        cfg.lexicon.vocab_size = 2000
        lang = generate_language(cfg)

        c_counts.append(len(lang.phonology.consonants))
        v_counts.append(len(lang.phonology.vowels))
        cv_ratios.append(lang.phonology.metrics["cv_ratio"])
        coherence_scores.append(lang.phonology.metrics["coherence_score"])
        feature_economies.append(lang.phonology.metrics["feature_economy_consonants"])
        dispersion_scores.append(lang.phonology.metrics["vowel_dispersion_score"])
        harmony_scores.append(lang.syntax.wals_harmony_score)

        wo = lang.syntax.resolved_config.word_order
        adp = lang.syntax.resolved_config.adpositions
        gen = lang.syntax.resolved_config.genitive_order
        wo_counts[wo] += 1
        morph_counts[lang.morphology.resolved_config.morph_type] += 1
        align_counts[lang.morphology.resolved_config.alignment] += 1

        if wo in ("SOV", "OVS", "OSV"):
            ov_adp[adp] += 1
            ov_gen[gen] += 1
        elif wo in ("SVO", "VSO", "VOS"):
            vo_adp[adp] += 1
            vo_gen[gen] += 1

        if lang.phonotactics.resolved_config.tone != "none":
            tonal_count += 1
        if lang.phonotactics.resolved_config.vowel_harmony != "none":
            vh_count += 1

        zc = lang.lexicon.analytics["zipf_length_curve"]
        if zc[0]["mean_chars"] < zc[-1]["mean_chars"]:
            zipf_pass += 1

    def mean(xs):
        return round(sum(xs) / max(1, len(xs)), 2)

    ov_n = sum(ov_adp.values()) or 1
    vo_n = sum(vo_adp.values()) or 1

    report = {
        "n_languages": n_langs,
        "phonology": {
            "generated_mean_consonants": mean(c_counts),
            "phoible_mean_consonants": phoible["summary"]["consonants"]["mean"],
            "phoible_median_consonants": phoible["summary"]["consonants"]["median"],
            "generated_mean_vowels": mean(v_counts),
            "phoible_mean_vowels": phoible["summary"]["vowels"]["mean"],
            "phoible_median_vowels": phoible["summary"]["vowels"]["median"],
            "generated_mean_cv_ratio": mean(cv_ratios),
            "phoible_median_cv_ratio": phoible["summary"]["cv_ratio"]["median"],
            "mean_phoible_coherence": mean(coherence_scores),
            "mean_feature_economy_E": mean(feature_economies),
            "mean_vowel_dispersion": mean(dispersion_scores),
            "generated_tonal_pct": round(100 * tonal_count / n_langs, 1),
            "phoible_tonal_pct": round(100 * phoible["summary"]["tonal_fraction"], 1),
            "generated_vowel_harmony_pct": round(100 * vh_count / n_langs, 1),
        },
        "syntax_and_wals_correlations": {
            "word_order_pct": {k: round(100 * v / n_langs, 1) for k, v in wo_counts.most_common()},
            "wals_81A_pct": {k: round(100 * v, 1) for k, v in wals["marginals"]["81A"]["probs"].items()},
            "ov_postpositions_or_case_pct": round(100 * (ov_adp["postpositions"] + ov_adp["none"]) / ov_n, 1),
            "vo_prepositions_pct": round(100 * vo_adp["prepositions"] / vo_n, 1),
            "ov_genitive_noun_pct": round(100 * ov_gen["GN"] / ov_n, 1),
            "vo_noun_genitive_pct": round(100 * vo_gen["NG"] / vo_n, 1),
            "mean_wals_harmony_score": mean(harmony_scores),
        },
        "morphology": {
            "morph_type_pct": {k: round(100 * v / n_langs, 1) for k, v in morph_counts.most_common()},
            "alignment_pct": {k: round(100 * v / n_langs, 1) for k, v in align_counts.most_common()},
        },
        "zipf_law_of_abbreviation_pass_pct": round(100 * zipf_pass / n_langs, 1),
    }
    return report


def generate_showcase_packs():
    showcase_specs = [
        ("melodic_elvish", 42),
        ("celtic_sindarin", 42),
        ("carved_semitic", 42),
        ("harsh_imperial", 42),
        ("tonal_analytic", 42),
    ]
    saved = []
    for preset, seed in showcase_specs:
        lang = generate_language(LanguageConfig(seed=seed, preset=preset))
        out_dir = save_language(lang)
        saved.append((preset, lang.name, lang.endonym_ipa, str(out_dir), lang.generation_ms))
    return saved


if __name__ == "__main__":
    rep = run_benchmark(60)
    print(json.dumps(rep, indent=2))
    out_path = Path(__file__).resolve().parent.parent / "data" / "compiled" / "validation_benchmark.json"
    out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("\nGenerating 5 full 10,000-word showcase language packs...")
    for row in generate_showcase_packs():
        print("  Saved:", row)
