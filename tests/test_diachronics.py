"""Automated tests for Layer 6 Diachronic Evolution, Sound Laws, Family Trees & Web API."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from glossopoeia import (
    EvolutionConfig,
    LanguageConfig,
    LanguageFamily,
    evolve_language,
    generate_language,
    list_saved_families,
    load_saved_family,
    render_cognates_csv,
    render_family_chronicle_markdown,
    save_family,
)
from glossopoeia.web.server import app


class TestDiachronicsAndFamilyTree(unittest.TestCase):
    def test_sound_changes_and_tonogenesis(self):
        cfg = LanguageConfig(seed=42, preset="melodic_elvish")
        cfg.lexicon.vocab_size = 1500
        proto = generate_language(cfg)

        # Grimm's Law + i-Umlaut branch
        d_germ, ch_germ = evolve_language(
            proto,
            EvolutionConfig(seed=101, centuries=7, evolution_profile="chain_shift_germanic"),
        )
        self.assertEqual(len(d_germ.lexicon.entries), 1500)
        self.assertGreater(ch_germ["sound_changes"][0]["words_affected"], 100)
        # Verify new fricatives/umlaut vowels appeared in daughter inventory
        self.assertTrue(len(ch_germ["phonemes_gained"]) >= 1)

        # Tonogenesis branch (non-tonal parent -> tonal daughter!)
        self.assertEqual(proto.phonotactics.resolved_config.tone, "none")
        d_tone, ch_tone = evolve_language(
            proto,
            EvolutionConfig(seed=202, centuries=8, evolution_profile="tonogenetic_asian"),
        )
        self.assertNotEqual(d_tone.phonotactics.resolved_config.tone, "none")
        self.assertGreaterEqual(len(d_tone.phonotactics.tones), 2)

    def test_pagel_frequency_dependent_retention(self):
        """High-frequency Swadesh core words must retain cognates at a higher rate than rare words."""
        cfg = LanguageConfig(seed=77, preset="classical_fusional")
        cfg.lexicon.vocab_size = 2000
        proto = generate_language(cfg)
        daughter, ch = evolve_language(proto, EvolutionConfig(seed=55, centuries=10, evolution_profile="leniting_romance"))
        self.assertGreater(ch["swadesh_cognate_retention_pct"], ch["overall_cognate_retention_pct"])

    def test_family_tree_blueprint_save_load_determinism(self):
        cfg = LanguageConfig(seed=42, preset="melodic_elvish")
        cfg.lexicon.vocab_size = 1200
        proto = generate_language(cfg)

        fam = LanguageFamily("test-fam-42", "Testic", proto)
        b1 = fam.spawn_daughter("n0", EvolutionConfig(seed=11, centuries=6, evolution_profile="leniting_romance"))
        b2 = fam.spawn_daughter("n0", EvolutionConfig(seed=22, centuries=7, evolution_profile="chain_shift_germanic"))
        g1 = fam.spawn_daughter(b1.node_id, EvolutionConfig(seed=33, centuries=5, evolution_profile="innovative_analytic"))

        self.assertEqual(len(fam.nodes), 4)
        self.assertEqual(g1.total_centuries, 11)

        # Save & reload deterministically!
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            out = save_family(fam, base_dir=tdir)
            self.assertTrue((out / "family.json").exists())
            self.assertTrue((out / "chronicle.md").exists())
            self.assertTrue((out / "cognates.csv").exists())

            listed = list_saved_families(base_dir=tdir)
            self.assertEqual(len(listed), 1)
            reloaded = load_saved_family(listed[0]["slug"], base_dir=tdir)
            self.assertEqual(len(reloaded.nodes), 4)
            self.assertEqual(
                [nd.language.name for nd in fam.ordered_nodes()],
                [nd.language.name for nd in reloaded.ordered_nodes()],
            )
            self.assertEqual(
                fam.nodes[g1.node_id].language.lexicon.by_id["fire"].ortho,
                reloaded.nodes[g1.node_id].language.lexicon.by_id["fire"].ortho,
            )

        md = render_family_chronicle_markdown(fam)
        self.assertIn("Comparative Swadesh Cognate Table", md)
        csv_txt = render_cognates_csv(fam)
        self.assertGreater(len(csv_txt.splitlines()), 1200)

    def test_family_tree_web_api_flow(self):
        client = TestClient(app)

        # 1. Sound change catalog
        rs = client.get("/api/sound-changes")
        self.assertEqual(rs.status_code, 200)
        self.assertGreaterEqual(len(rs.json()["rules"]), 18)

        # 2. Generate proto & start family
        rg = client.post("/api/generate", json={"config": {"seed": 42, "preset": "melodic_elvish", "lexicon": {"vocab_size": 1000}}})
        self.assertEqual(rg.status_code, 200)
        lid = rg.json()["lang_id"]

        rf = client.post("/api/family/create", json={"lang_id": lid, "family_name": "Eldaric"})
        self.assertEqual(rf.status_code, 200)
        fam = rf.json()
        fid = fam["family_id"]
        self.assertEqual(fam["num_languages"], 1)

        # 3. Evolve daughter off n0
        re1 = client.post(
            f"/api/family/{fid}/evolve",
            json={"parent_node_id": "n0", "evolution_config": {"seed": 101, "centuries": 6, "evolution_profile": "leniting_romance"}},
        )
        self.assertEqual(re1.status_code, 200)
        n1_id = re1.json()["new_node_id"]
        self.assertEqual(re1.json()["num_languages"], 2)

        # 4. Evolve granddaughter off n1
        re2 = client.post(
            f"/api/family/{fid}/evolve",
            json={"parent_node_id": n1_id, "evolution_config": {"seed": 202, "centuries": 5, "evolution_profile": "tonogenetic_asian"}},
        )
        self.assertEqual(re2.status_code, 200)
        self.assertEqual(re2.json()["num_languages"], 3)

        # 5. Open daughter directly into workbench
        ro = client.post(f"/api/family/{fid}/node/{n1_id}/open")
        self.assertEqual(ro.status_code, 200)
        self.assertEqual(ro.json()["lexicon_analytics"]["total_words"], 1000)

        # 6. Searchable cognates & exports
        rc = client.get(f"/api/family/{fid}/cognates", params={"q": "fire"})
        self.assertEqual(rc.status_code, 200)
        self.assertGreaterEqual(len(rc.json()["rows"]), 1)

        for fmt in ("chronicle", "cognates", "json"):
            rexp = client.get(f"/api/family/{fid}/export/{fmt}")
            self.assertEqual(rexp.status_code, 200)
            self.assertGreater(len(rexp.content), 200)

        # 7. Prune branch
        rdel = client.delete(f"/api/family/{fid}/node/{n1_id}")
        self.assertEqual(rdel.status_code, 200)
        self.assertEqual(rdel.json()["num_languages"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
