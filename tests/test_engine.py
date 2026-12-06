"""Comprehensive automated test suite & empirical typological validation for Glossopoeia."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from glossopoeia import (
    PRESETS,
    LanguageConfig,
    build_zip_bundle,
    generate_language,
    list_saved_languages,
    load_saved_language,
    render_dictionary_csv,
    render_markdown_summary,
    save_language,
)


class TestGlossopoeiaEngine(unittest.TestCase):
    def test_determinism_10k(self):
        cfg = LanguageConfig(seed=2026, preset="melodic_elvish")
        lang_a = generate_language(cfg)
        lang_b = generate_language(cfg)
        self.assertEqual(lang_a.name, lang_b.name)
        self.assertEqual(lang_a.resolved_config.to_yaml(), lang_b.resolved_config.to_yaml())
        self.assertEqual(len(lang_a.lexicon.entries), 10000)
        self.assertEqual(
            [(w.id, w.ortho, w.ipa, w.origin) for w in lang_a.lexicon.entries],
            [(w.id, w.ortho, w.ipa, w.origin) for w in lang_b.lexicon.entries],
        )
        self.assertEqual(lang_a.examples, lang_b.examples)

    def test_layer_isolation(self):
        """Changing syntax word_order must NOT change Layer 1 phonology."""
        c1 = LanguageConfig(seed=777, preset="auto")
        c1.syntax.word_order = "SOV"
        c1.lexicon.vocab_size = 1000

        c2 = LanguageConfig(seed=777, preset="auto")
        c2.syntax.word_order = "VSO"
        c2.lexicon.vocab_size = 1000

        l1 = generate_language(c1)
        l2 = generate_language(c2)
        self.assertEqual(l1.phonology.consonant_ipas, l2.phonology.consonant_ipas)
        self.assertEqual(l1.phonology.vowel_ipas, l2.phonology.vowel_ipas)
        self.assertNotEqual(l1.syntax.resolved_config.word_order, l2.syntax.resolved_config.word_order)

    def test_all_presets_integrity(self):
        for preset_name in PRESETS:
            with self.subTest(preset=preset_name):
                cfg = LanguageConfig(seed=42, preset=preset_name)
                lang = generate_language(cfg)
                self.assertEqual(len(lang.lexicon.entries), 10000)
                self.assertGreaterEqual(len(lang.examples), 18)
                self.assertGreaterEqual(lang.phonology.metrics["coherence_score"], 65.0)
                # Verify Zipf's Law of Abbreviation: top 100 words strictly shorter than ranks 5001-10000
                zc = lang.lexicon.analytics["zipf_length_curve"]
                self.assertLess(zc[0]["mean_chars"], zc[-1]["mean_chars"])
                # Verify zero empty words and zero acyclicity issues
                for lex in lang.lexicon.entries:
                    self.assertTrue(len(lex.ortho) >= 1, f"Empty ortho for {lex.id}")
                    self.assertFalse(lex.ortho.startswith("’"), f"Initial glottal stop in {lex.ortho}")
                    self.assertFalse(lex.ortho.startswith("'"), f"Initial apostrophe in {lex.ortho}")
                    # Verify derivation tree depth & acyclicity
                    seen = {lex.id}
                    cur = lex.parent_id
                    steps = 0
                    while cur and steps < 6:
                        self.assertNotIn(cur, seen, f"Cycle detected at {lex.id}")
                        seen.add(cur)
                        p = lang.lexicon.by_id.get(cur)
                        cur = p.parent_id if p else None
                        steps += 1
                    self.assertLessEqual(steps, 5)

    def test_templatic_triconsonantal_roots(self):
        cfg = LanguageConfig(seed=42, preset="carved_semitic")
        lang = generate_language(cfg)
        self.assertEqual(lang.morphology.resolved_config.morph_type, "templatic")
        self.assertGreater(lang.lexicon.analytics["origin_counts"].get("templatic", 0), 1000)
        # Check that teach & teacher share a triconsonantal root!
        t = lang.lexicon.by_id["teach"]
        tr = lang.lexicon.by_id["teacher"]
        self.assertEqual(t.root_id, tr.root_id)
        self.assertTrue(len(t.consonant_root) >= 3)

    def test_yaml_and_save_load_roundtrip(self):
        cfg = LanguageConfig(seed=1337, preset="celtic_sindarin")
        cfg.lexicon.vocab_size = 2000
        lang = generate_language(cfg)

        # YAML roundtrip
        yml = lang.resolved_config.to_yaml()
        cfg2 = LanguageConfig.from_yaml(yml)
        lang2 = generate_language(cfg2)
        self.assertEqual(lang.name, lang2.name)
        self.assertEqual(lang.lexicon.by_id["wolf"].ortho, lang2.lexicon.by_id["wolf"].ortho)

        # Save / list / load / export roundtrip
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            saved_path = save_language(lang, target_dir=tdir)
            self.assertTrue((saved_path / "config.yaml").exists())
            self.assertTrue((saved_path / "summary.md").exists())
            self.assertTrue((saved_path / "dictionary.csv").exists())
            self.assertTrue((saved_path / "dictionary.json").exists())

            listed = list_saved_languages(base_dir=tdir)
            self.assertEqual(len(listed), 1)
            reloaded = load_saved_language(listed[0]["slug"], base_dir=tdir)
            self.assertEqual(reloaded.name, lang.name)
            self.assertEqual(len(reloaded.lexicon.entries), 2000)

        md = render_markdown_summary(lang)
        self.assertIn("## 1. Phonology", md)
        self.assertIn("North Wind", md)
        csv_text = render_dictionary_csv(lang)
        self.assertGreater(len(csv_text.splitlines()), 2000)
        zbytes = build_zip_bundle(lang)
        self.assertGreater(len(zbytes), 10000)

    def test_random_auto_cohort_typological_validity(self):
        """Generate 25 independent random languages and validate against PHOIBLE/WALS/Zipf."""
        coherences = []
        ov_post = 0
        ov_tot = 0
        vo_prep = 0
        vo_tot = 0
        for s in range(100, 125):
            cfg = LanguageConfig(seed=s, preset="auto")
            cfg.lexicon.vocab_size = 1500
            lang = generate_language(cfg)
            coherences.append(lang.phonology.metrics["coherence_score"])
            wo = lang.syntax.resolved_config.word_order
            adp = lang.syntax.resolved_config.adpositions
            if wo in ("SOV", "OVS", "OSV"):
                ov_tot += 1
                if adp in ("postpositions", "none"):
                    ov_post += 1
            elif wo in ("SVO", "VSO", "VOS"):
                vo_tot += 1
                if adp == "prepositions":
                    vo_prep += 1
            # Every language must satisfy Zipf length monotonicity
            zc = lang.lexicon.analytics["zipf_length_curve"]
            self.assertLess(zc[0]["mean_chars"], zc[-1]["mean_chars"])

        mean_coh = sum(coherences) / len(coherences)
        self.assertGreaterEqual(mean_coh, 78.0, f"Mean PHOIBLE coherence too low: {mean_coh}")
        if ov_tot >= 4:
            self.assertGreaterEqual(ov_post / ov_tot, 0.50)
        if vo_tot >= 4:
            self.assertGreaterEqual(vo_prep / vo_tot, 0.50)

    def test_stem_mutations_and_compact_inflection(self):
        """Verify internal syllable variation (umlaut, ablaut, lenition, gradation, broken plurals, subtractive, tone) & compact word length."""
        # 1. Celtic/Sindarin: umlaut plural, initial mutation accusative, ablaut past/future verbs
        sind = generate_language(LanguageConfig(seed=42, preset="celtic_sindarin", lexicon={"vocab_size": 1200}))
        nd = sind.paradigms["noun_declensions"][0]
        nom_sg = nd["rows"][0]["forms"]["SG"]["ortho"]
        nom_pl = nd["rows"][0]["forms"]["PL"]["ortho"]
        nom_pl_seg = nd["rows"][0]["forms"]["PL"]["seg"]
        self.assertNotEqual(nom_sg, nom_pl)
        self.assertIn("~UML", nom_pl_seg)
        self.assertLessEqual(len(nom_pl), len(nom_sg) + 2)
        acc_sg_seg = nd["rows"][1]["forms"]["SG"]["seg"]
        self.assertIn("MUT~", acc_sg_seg)

        vc = sind.paradigms["verb_conjugation"]
        prs_1 = vc["rows"][0]["forms"]["PRS"]["ortho"]
        pst_1 = vc["rows"][0]["forms"]["PST"]["ortho"]
        fut_1 = vc["rows"][0]["forms"]["FUT"]["ortho"]
        self.assertEqual(len({prs_1, pst_1, fut_1}), 3)
        self.assertIn("~ABL", vc["rows"][0]["forms"]["PST"]["seg"])

        # 2. Classical Fusional: thematic replacement + subtractive genitive plural + verb ablaut
        clas = generate_language(LanguageConfig(seed=42, preset="classical_fusional", lexicon={"vocab_size": 1200}))
        c_nd = clas.paradigms["noun_declensions"][0]
        gen_row = next(r for r in c_nd["rows"] if r["case"] == "GEN")
        self.assertIn("~SUB", gen_row["forms"]["PL"]["seg"])
        self.assertLess(len(gen_row["forms"]["PL"]["ortho"]), len(c_nd["stem_ortho"]))
        all_noun_lens = [len(r["forms"][n]["ortho"]) for r in c_nd["rows"] for n in c_nd["numbers"]]
        self.assertLess(sum(all_noun_lens) / len(all_noun_lens), 8.0)

        # 3. Carved Semitic: broken plurals & vocalic internal passive/imperfective
        sem = generate_language(LanguageConfig(seed=42, preset="carved_semitic", lexicon={"vocab_size": 1200}))
        s_nd = sem.paradigms["noun_declensions"][0]
        self.assertIn("~BRK", s_nd["rows"][0]["forms"]["PL"]["seg"])
        s_tame = {x["label"]: x for x in sem.paradigms["verb_conjugation"]["tame_showcase"]}
        self.assertNotEqual(s_tame["PFV"]["ortho"], s_tame["IPFV"]["ortho"])
        self.assertNotEqual(s_tame["PFV"]["ortho"], s_tame["PASS"]["ortho"])

        # 4. Suprasegmental tonal inflection (zero extra characters on tone-shifted plural!)
        ton = generate_language(LanguageConfig(
            seed=99,
            phonotactics={"tone": "contour"},
            morphology={
                "morph_type": "fusional",
                "inflection_strategy": "suprasegmental",
                "stem_modification_rate": 0.8,
                "stem_mutations": ["tone_shift"],
                "case_count": 3,
                "number_system": "sg_pl",
            },
            lexicon={"vocab_size": 800},
        ))
        t_nd = ton.paradigms["noun_declensions"][0]
        self.assertIn("~TONE", t_nd["rows"][0]["forms"]["PL"]["seg"])
        self.assertNotEqual(t_nd["rows"][0]["forms"]["SG"]["ortho"], t_nd["rows"][0]["forms"]["PL"]["ortho"])

    def test_stem_modification_rate_dial_and_roundtrip(self):
        """stem_modification_rate=0.0 disables internal mutations cleanly; custom mutation configs roundtrip bit-exact via YAML."""
        pure = generate_language(LanguageConfig(
            seed=77,
            preset="classical_fusional",
            morphology={"stem_modification_rate": 0.0},
            lexicon={"vocab_size": 1000},
        ))
        self.assertEqual(pure.morphology.resolved_config.stem_modification_rate, 0.0)
        self.assertEqual(pure.morphology.to_summary_dict()["stem_mutation_rules"], [])
        for r in pure.paradigms["noun_declensions"][0]["rows"]:
            for n in pure.paradigms["noun_declensions"][0]["numbers"]:
                self.assertNotIn("~", r["forms"][n]["seg"])

        # Custom blend roundtrip via YAML
        blend = generate_language(LanguageConfig(
            seed=77,
            preset="melodic_elvish",
            morphology={
                "inflection_strategy": "mixed_fusional",
                "stem_modification_rate": 0.6,
                "stem_mutations": ["umlaut", "ablaut", "consonant_gradation", "thematic_replacement"],
            },
            lexicon={"vocab_size": 1000},
        ))
        yml = blend.resolved_config.to_yaml()
        self.assertIn("inflection_strategy: mixed_fusional", yml)
        self.assertIn("stem_modification_rate: 0.6", yml)
        reloaded = generate_language(LanguageConfig.from_yaml(yml))
        self.assertEqual(blend.name, reloaded.name)
        self.assertEqual(blend.paradigms["noun_declensions"], reloaded.paradigms["noun_declensions"])
        self.assertEqual(blend.paradigms["verb_conjugation"], reloaded.paradigms["verb_conjugation"])

    def test_discourse_syntax_split_ergativity_and_translator(self):
        """Verify complex subordination, Stassen comparatives, split ergativity, external sandhi, and passage translation."""
        from glossopoeia import translate_passage

        # 1. Converb chaining + Locational-Ablative comparative + Tense/Aspect Split Ergativity + Voicing Sandhi
        imp = generate_language(LanguageConfig(seed=42, preset="harsh_imperial", lexicon={"vocab_size": 2500}))
        tr_imp = translate_passage(
            imp,
            "The hunter took a sharp sword and struck the wolf. The sun is warmer than the wind. Because the storm came, three travelers walked silently through the valley.",
        )
        self.assertEqual(len(tr_imp["sentences"]), 3)
        self.assertIn("CVB.SS", tr_imp["sentences"][0]["gloss"])
        self.assertIn("ABL", tr_imp["sentences"][1]["gloss"])
        self.assertIn("CVB.DS", tr_imp["sentences"][2]["gloss"])

        # 2. Nominalized complement clauses (SOV)
        clas = generate_language(LanguageConfig(seed=42, preset="classical_fusional", lexicon={"vocab_size": 2500}))
        tr_clas = translate_passage(clas, "I know that the white wolf saw the king.")
        self.assertIn("NMLZ", tr_clas["sentences"][0]["gloss"])

        # 3. Paratactic serial verbs + Exceed comparative (WALS 121A)
        ton = generate_language(LanguageConfig(seed=42, preset="tonal_analytic", lexicon={"vocab_size": 2500}))
        tr_ton = translate_passage(ton, "The hunter took a sword and struck the wolf. The sun is warmer than the wind.")
        self.assertNotIn("AND", tr_ton["sentences"][0]["gloss"])
        self.assertIn("EXCEED", tr_ton["sentences"][1]["gloss"])

        # 4. Celtic/Sindarin external initial mutation sandhi + Contrastive focus + Complementizer
        sind = generate_language(LanguageConfig(seed=42, preset="celtic_sindarin", lexicon={"vocab_size": 2500}))
        tr_sind = translate_passage(sind, "I know that the white wolf saw the king. The cold wind blew, but the warm sun won.")
        self.assertIn("COMP", tr_sind["sentences"][0]["gloss"])
        self.assertIn("FOC", tr_sind["sentences"][1]["gloss"])

        # 5. Silverstein Pronoun Split Ergativity (1SG transitive takes ABS/unmarked while 3SG noun takes ERG!)
        poly = generate_language(LanguageConfig(seed=42, preset="polysynthetic_ergative", lexicon={"vocab_size": 2500}))
        cl_1sg = poly.realizer.realize_clause(verb="see", subject="1SG", obj={"noun": "wolf", "definite": True}, tense="PST", topic=True)
        cl_3sg = poly.realizer.realize_clause(verb="see", subject={"noun": "hunter", "definite": True}, obj={"noun": "wolf", "definite": True}, tense="PST")
        self.assertIn("ERG", cl_3sg["gloss"])
        self.assertIn("TOP", cl_1sg["gloss"])
        self.assertNotIn("1SG-ERG", cl_1sg["gloss"])

    def test_article_variation_agreement_alienability_and_suppletion(self):
        """Verify varied definiteness (none/pre/post/prefix/suffix/INDF), agreeing articles, Prep+DEF contractions, alienability, suppletion & V/C allomorphy."""
        # 1. None (zero DEF/INDF tokens anywhere)
        no_art = generate_language(LanguageConfig(seed=42, preset="classical_fusional", lexicon={"vocab_size": 1200}))
        self.assertEqual(no_art.morphology.resolved_config.definiteness, "none")
        self.assertNotIn("DEF", no_art.examples[1]["gloss"])
        self.assertNotIn("INDF", no_art.examples[2]["gloss"])

        # 2. Affixal definite suffix (Swedish/Romanian style, agreeing for number)
        elv = generate_language(LanguageConfig(seed=42, preset="melodic_elvish", lexicon={"vocab_size": 1200}))
        self.assertEqual(elv.morphology.resolved_config.definiteness, "affixal_def_suffix")
        self.assertEqual(elv.morphology.resolved_config.article_agreement, "number")
        self.assertIn("-DEF", elv.examples[1]["gloss"])
        self.assertIn("DEF.PL", elv.examples[2]["gloss"])
        # No standalone bare DEF word in example 2
        self.assertNotIn("DEF", elv.examples[1]["gloss"].split())

        # 3. Affixal definite prefix (Arabic al- style)
        sem = generate_language(LanguageConfig(seed=42, preset="carved_semitic", lexicon={"vocab_size": 1200}))
        self.assertEqual(sem.morphology.resolved_config.definiteness, "affixal_def_prefix")
        self.assertIn("DEF-", sem.examples[1]["gloss"])

        # 4. Post-NP agreeing definite article (Basque/Lakota style)
        poly = generate_language(LanguageConfig(seed=42, preset="polysynthetic_ergative", lexicon={"vocab_size": 1200}))
        self.assertEqual(poly.morphology.resolved_config.definiteness, "def_article_post")
        np_post = poly.realizer.realize_np("wolf", definite=True, adjective="white")
        self.assertTrue(np_post["gloss"].split()[-1].startswith("DEF"))

        # 5. Pre-NP agreeing DEF + Prep+DEF contractions + Singular adjective/demonstrative/numeral/REL agreement
        sind = generate_language(LanguageConfig(seed=42, preset="celtic_sindarin", lexicon={"vocab_size": 1200}))
        self.assertGreater(len(sind.morphology.definite_paradigm), 1)
        self.assertGreater(len(sind.syntax.prep_article_contractions), 0)
        m_nouns = [e.gloss for e in sind.lexicon.entries if e.pos == "N" and e.gender == "M"]
        f_nouns = [e.gloss for e in sind.lexicon.entries if e.pos == "N" and e.gender == "F"]
        self.assertTrue(m_nouns and f_nouns)
        # Verify singular gender agreement produces genuinely different DEF, Adj, Dem, and low Numeral forms!
        np_m = sind.realizer.realize_np(m_nouns[0], definite=True, adjective="white")
        np_f = sind.realizer.realize_np(f_nouns[0], definite=True, adjective="white")
        self.assertIn("DEF.M", np_m["gloss"])
        self.assertIn("DEF.F", np_f["gloss"])
        self.assertNotEqual(np_m["ortho"].split()[0], np_f["ortho"].split()[0])
        self.assertIn("-M", np_m["gloss"])
        self.assertIn("-F", np_f["gloss"])
        dem_f = sind.realizer.realize_np(f_nouns[0], demonstrative="this")
        num_f = sind.realizer.realize_np(f_nouns[0], numeral="three", number="PL")
        self.assertIn("THIS-F", dem_f["gloss"])
        self.assertIn("three-F", num_f["gloss"])
        # Verify Prep+DEF contraction fires in realize_pp
        pp_m = sind.realizer.realize_pp("to", {"noun": m_nouns[0], "definite": True})
        self.assertIn("TO.DEF", pp_m["gloss"])

        # 6. Active INDF + Zero DEF/INDF collision + Active Alienable vs Inalienable Possession (Oceanic)
        oce = generate_language(LanguageConfig(seed=42, preset="oceanic_island", lexicon={"vocab_size": 1200}))
        self.assertEqual(oce.morphology.resolved_config.definiteness, "def_indef_articles")
        self.assertIn("INDF", oce.examples[2]["gloss"])
        def_orths = {af.ortho for af in oce.morphology.definite_paradigm.values()}
        self.assertNotIn(oce.morphology.indefinite_marker.ortho, def_orths)
        np_alien = oce.realizer.realize_np("book", possessor_pron="1SG")
        np_inalien = oce.realizer.realize_np("heart", possessor_pron="1SG")
        self.assertIn("POSS.AL", np_alien["gloss"])
        self.assertNotIn("POSS.AL", np_inalien["gloss"])

        # 7. Suppletive pronouns, irregular plurals, suppletive comparatives (Bobaljik 2012) & YAML roundtrip
        self.assertGreater(len(no_art.morphology.irregular_plurals), 0)
        self.assertIn("good", no_art.morphology.suppletive_comparatives)
        comp_good = no_art.realizer._inflect_adjectival_degree("good", "comp")
        self.assertEqual(comp_good["gloss"], "good\\COMP")
        yml = sind.resolved_config.to_yaml()
        self.assertIn("article_agreement: gender_number", yml)
        reloaded = generate_language(LanguageConfig.from_yaml(yml))
        self.assertEqual(sind.examples, reloaded.examples)

        # 8. Typological spread across 20 random auto seeds (not forced onto every language!)
        defs_seen = set()
        for sd in range(300, 320):
            lg = generate_language(LanguageConfig(seed=sd, lexicon={"vocab_size": 600}))
            defs_seen.add(lg.morphology.resolved_config.definiteness)
        self.assertIn("none", defs_seen)
        self.assertGreaterEqual(len(defs_seen), 4)

    def test_v2_and_main_subordinate_word_order_variation(self):
        """Verify Dutch/German V2 main + SOV subordinate, symmetric V2, main/subordinate splits, and topic/focus fronting."""
        from glossopoeia import translate_passage

        # 1. Dutch/German Asymmetric V2 (west_germanic_v2)
        nl = generate_language(LanguageConfig(seed=42, preset="west_germanic_v2", lexicon={"vocab_size": 1500}))
        self.assertEqual(nl.syntax.resolved_config.word_order_variation, "v2_subordinate_sov")

        # Main declarative: S V O
        main_cl = nl.realizer.realize_clause(
            verb="see", subject={"noun": "wolf", "definite": True}, obj={"noun": "deer", "definite": True}, tense="PST"
        )
        g_main = main_cl["gloss"].split()
        self.assertLess(g_main.index("wolf"), next(i for i, t in enumerate(g_main) if t.startswith("see")))
        self.assertLess(next(i for i, t in enumerate(g_main) if t.startswith("see")), next(i for i, t in enumerate(g_main) if t.startswith("deer")))

        # Main declarative with adverb -> V2 Adv-V-S-O ("Silently walked three travelers...")
        adv_cl = nl.realizer.realize_clause(
            verb="walk", subject={"noun": "traveler", "number": "PL"}, adverb="slowly", tense="PST"
        )
        g_adv = adv_cl["gloss"].split()
        self.assertEqual(g_adv[0], "slowly")
        self.assertTrue(g_adv[1].startswith("walk"))

        # Complement subordinate clause -> SOV ("I know COMP wolf king saw")
        comp_cl = nl.realizer.realize_complex_sentence(
            relation="complement",
            clause_a={"verb": "know", "subject": "1SG", "tense": "PRS"},
            clause_b={"verb": "see", "subject": {"noun": "wolf", "definite": True}, "obj": {"noun": "king", "definite": True}, "tense": "PST"},
        )
        g_comp = comp_cl["gloss"].split()
        comp_idx = g_comp.index("COMP")
        sub_part = g_comp[comp_idx + 1 :]
        # Finite verb must be final in the subordinate clause!
        self.assertTrue(sub_part[-1].startswith("see"))

        # Fronted conditional + V2 main inversion ("If wind blows, fears traveler storm")
        cond_cl = nl.realizer.realize_complex_sentence(
            relation="conditional",
            clause_a={"verb": "blow", "subject": {"noun": "wind", "definite": True}, "tense": "PRS"},
            clause_b={"verb": "fear", "subject": {"noun": "traveler", "definite": True}, "obj": {"noun": "storm", "definite": True}, "tense": "FUT"},
        )
        g_cond = cond_cl["gloss"].split()
        blow_idx = next(i for i, t in enumerate(g_cond) if t.startswith("blow"))
        # Right after the fronted IF-clause, main clause starts with the finite verb (`fear...`) before `traveler`!
        self.assertTrue(g_cond[blow_idx + 1].startswith("fear"))

        # 2. VSO Main -> SVO Subordinate (celtic_sindarin)
        celt = generate_language(LanguageConfig(seed=42, preset="celtic_sindarin", lexicon={"vocab_size": 1500}))
        self.assertEqual(celt.syntax.resolved_config.word_order_variation, "main_subordinate_split")
        g_c_main = celt.examples[1]["gloss"].split()
        self.assertTrue(g_c_main[0].startswith("see"))  # Main VSO
        g_c_comp = celt.examples[20]["gloss"].split()
        c_sub = g_c_comp[g_c_comp.index("COMP") + 1 :]
        self.assertLess(next(i for i, t in enumerate(c_sub) if "wolf" in t), next(i for i, t in enumerate(c_sub) if t.startswith("see")))  # Sub SVO

        # 3. Passage Translator preserves V2 + Subordinate SOV & YAML roundtrip is exact
        tr = translate_passage(nl, "I know that the wolf saw the king.")
        self.assertTrue(tr["sentences"][0]["gloss"].split()[-1].startswith("see"))
        yml = nl.resolved_config.to_yaml()
        self.assertIn("word_order_variation: v2_subordinate_sov", yml)
        reloaded = generate_language(LanguageConfig.from_yaml(yml))
        self.assertEqual(nl.examples, reloaded.examples)

    def test_gendered_pronouns_conjugation_declension_and_syncretism(self):
        """Verify dedicated 3SG.M/F/N pronouns, Semitic/Slavic/Bantu verbal gender agreement, gender-conditioned declension & organic syncretism."""
        from glossopoeia import translate_passage

        # 1. Semitic 3SG.M vs 3SG.F verbal agreement + distinct he/she pronouns
        sem = generate_language(LanguageConfig(seed=42, preset="carved_semitic", lexicon={"vocab_size": 1200}))
        self.assertTrue(sem.morphology.resolved_config.gendered_pronouns)
        self.assertEqual(sem.morphology.resolved_config.verb_gender_agreement, "third_person")
        self.assertIn("3SG.M", sem.morphology.persons)
        self.assertIn("3SG.F", sem.morphology.persons)
        v_stem = sem.lexicon.by_id["speak"].syllables
        v_m = sem.morphology.inflect_verb(v_stem, "speak", subject="3SG.M")
        v_f = sem.morphology.inflect_verb(v_stem, "speak", subject="3SG.F")
        self.assertNotEqual(v_m["ortho"], v_f["ortho"])

        # 2. Slavic past-only verbal gender split (Present identical across M/F/N, Past distinct M/F/N!) + Neuter NOM=ACC syncretism
        clas = generate_language(LanguageConfig(seed=42, preset="classical_fusional", lexicon={"vocab_size": 1200}))
        self.assertEqual(clas.morphology.resolved_config.verb_gender_agreement, "past_only")
        vc_rows = {r["person"]: r["forms"] for r in clas.paradigms["verb_conjugation"]["rows"]}
        # Present is syncretic across M/F/N!
        self.assertEqual(vc_rows["3SG.M"]["PRS"]["ortho"], vc_rows["3SG.F"]["PRS"]["ortho"])
        self.assertEqual(vc_rows["3SG.M"]["PRS"]["ortho"], vc_rows["3SG.N"]["PRS"]["ortho"])
        # Past splits cleanly by gender!
        self.assertEqual(len({vc_rows["3SG.M"]["PST"]["ortho"], vc_rows["3SG.F"]["PST"]["ortho"], vc_rows["3SG.N"]["PST"]["ortho"]}), 3)
        # Neuter NOM == ACC syncretism across SG & PL
        n_noun = next(e for e in clas.lexicon.entries if e.pos == "N" and e.gender == "N")
        for num in ("SG", "PL"):
            nom_n = clas.morphology.inflect_noun(n_noun.syllables, n_noun.gloss, case="NOM", number=num, decl_class=n_noun.decl_class, gender="N")
            acc_n = clas.morphology.inflect_noun(n_noun.syllables, n_noun.gloss, case="ACC", number=num, decl_class=n_noun.decl_class, gender="N")
            self.assertEqual(nom_n["ortho"], acc_n["ortho"])

        # 3. Pronominal gender WITHOUT verbal gender (Dutch/German: distinct he/she/it pronouns sharing 1 verb form!)
        nl = generate_language(LanguageConfig(seed=42, preset="west_germanic_v2", lexicon={"vocab_size": 1200}))
        self.assertTrue(nl.morphology.resolved_config.gendered_pronouns)
        self.assertEqual(nl.morphology.resolved_config.verb_gender_agreement, "none")
        self.assertNotEqual(nl.lexicon.by_id["he"].ortho, nl.lexicon.by_id["she"].ortho)
        self.assertNotEqual(nl.lexicon.by_id["he"].ortho, nl.lexicon.by_id["it"].ortho)
        nl_vc = {r["person"]: r["forms"] for r in nl.paradigms["verb_conjugation"]["rows"]}
        self.assertEqual(nl_vc["3SG.M"]["PRS"]["ortho"], nl_vc["3SG.F"]["PRS"]["ortho"])
        self.assertEqual(nl_vc["3SG.M"]["PST"]["ortho"], nl_vc["3SG.N"]["PST"]["ortho"])

        # 4. Bantu / Caucasian all_classes verbal agreement + Passage Translator he/she/it
        poly = generate_language(LanguageConfig(seed=42, preset="polysynthetic_ergative", lexicon={"vocab_size": 1200}))
        self.assertEqual(poly.morphology.resolved_config.verb_gender_agreement, "all_classes")
        tr_poly = translate_passage(poly, "He saw her. It was cold.")
        self.assertIn("HUM-", tr_poly["sentences"][0]["gloss"])
        self.assertIn("INAN-", tr_poly["sentences"][1]["gloss"])

        # 5. Gender-neutral 3SG (Quenya / Turkish style: he/she/it share the same 3SG pronoun!)
        elv = generate_language(LanguageConfig(seed=42, preset="melodic_elvish", lexicon={"vocab_size": 1200}))
        self.assertFalse(elv.morphology.resolved_config.gendered_pronouns)
        self.assertEqual(elv.lexicon.by_id["he"].ortho, elv.lexicon.by_id["she"].ortho)

        # 6. Bit-exact YAML roundtrip
        yml = clas.resolved_config.to_yaml()
        self.assertIn("verb_gender_agreement: past_only", yml)
        reloaded = generate_language(LanguageConfig.from_yaml(yml))
        self.assertEqual(clas.paradigms["verb_conjugation"], reloaded.paradigms["verb_conjugation"])
        self.assertEqual(clas.paradigms["noun_declensions"], reloaded.paradigms["noun_declensions"])

    def test_cultural_metaphors_competing_compounds_size_and_polarity(self):
        """Verify cultural metaphor profiles, Urban-2012 competing compounds, DIM/AUG links, and polarity-flipped antonyms."""
        mar = generate_language(LanguageConfig(seed=42, lexicon={"vocab_size": 3000, "metaphor_profile": "maritime", "polarity_flip_rate": 0.5}))
        liv = generate_language(LanguageConfig(seed=42, lexicon={"vocab_size": 3000, "metaphor_profile": "liver_earth", "polarity_flip_rate": 0.5}))
        a_mar = mar.lexicon.analytics
        a_liv = liv.lexicon.analytics

        # Distinct metaphor profiles yield distinct seat of emotion & time orientation + distinct etymologies!
        self.assertEqual(a_mar["metaphor_profile"], "maritime")
        self.assertEqual(a_liv["metaphor_profile"], "liver_earth")
        self.assertEqual(a_liv["seat_of_emotion"], "liver")
        self.assertEqual(a_liv["time_orientation"], "past_ahead")
        self.assertGreater(len(a_mar["metaphor_examples"]), 0)
        self.assertGreater(len(a_liv["metaphor_examples"]), 0)
        self.assertTrue(any("liver" in x["morpheme_gloss"] for x in a_liv["metaphor_examples"]))
        self.assertTrue(any(w in x["morpheme_gloss"] for x in a_mar["metaphor_examples"] for w in ("sea", "ship", "shore", "wave", "anchor")))

        # Competing Urban-2012 compounds, DIM/AUG links, and polarity flips all fire cleanly
        self.assertGreater(len(a_mar["competing_compound_examples"]), 0)
        self.assertGreater(len(a_mar["size_intensity_examples"]), 0)
        self.assertGreater(len(a_mar["polarity_examples"]), 0)

        # polarity_flip_rate=0.0 disables polarity flips cleanly
        no_pol = generate_language(LanguageConfig(seed=42, lexicon={"vocab_size": 1500, "polarity_flip_rate": 0.0}))
        self.assertEqual(len(no_pol.lexicon.analytics["polarity_examples"]), 0)

        # Bit-exact YAML roundtrip
        yml = liv.resolved_config.to_yaml()
        self.assertIn("metaphor_profile: liver_earth", yml)
        reloaded = generate_language(LanguageConfig.from_yaml(yml))
        self.assertEqual(liv.lexicon.analytics["metaphor_examples"], reloaded.lexicon.analytics["metaphor_examples"])
        self.assertEqual(liv.lexicon.analytics["polarity_examples"], reloaded.lexicon.analytics["polarity_examples"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
