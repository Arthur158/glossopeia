"""End-to-end API tests for the Glossopoeia FastAPI web server."""

from __future__ import annotations

import unittest
from fastapi.testclient import TestClient

from glossopoeia.web.server import app


class TestGlossopoeiaWebAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def test_index_and_static_assets(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("GLOSSOPOEIA", r.text)
        self.assertEqual(self.client.get("/static/styles.css").status_code, 200)
        self.assertEqual(self.client.get("/static/app.js").status_code, 200)

    def test_presets_endpoint(self):
        r = self.client.get("/api/presets")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertIn("melodic_elvish", data["presets"])
        self.assertIn("carved_semitic", data["presets"])

    def test_generate_dict_family_compose_export_flow(self):
        # 1. Generate
        r = self.client.post("/api/generate", json={"config": {"seed": 42, "preset": "carved_semitic", "lexicon": {"vocab_size": 2500}}})
        self.assertEqual(r.status_code, 200)
        gen = r.json()
        lid = gen["lang_id"]
        self.assertTrue(lid)
        self.assertEqual(gen["lexicon_analytics"]["total_words"], 2500)
        self.assertIn("config_yaml", gen)
        self.assertEqual(gen["morphology"]["inflection_strategy"], "internal_mutation")
        self.assertGreater(gen["morphology"]["stem_modification_rate"], 0.5)
        self.assertGreaterEqual(len(gen["morphology"]["stem_mutation_rules"]), 1)

        # 2. Dictionary search
        rd = self.client.get(f"/api/lang/{lid}/dictionary", params={"q": "teach", "page": 1, "page_size": 20})
        self.assertEqual(rd.status_code, 200)
        self.assertGreaterEqual(rd.json()["total"], 2)

        # 3. Word detail + inflection
        rw = self.client.get(f"/api/lang/{lid}/word/wolf")
        self.assertEqual(rw.status_code, 200)
        self.assertTrue(len(rw.json()["inflections"]) >= 1)

        # 4. Family graph (use a multi-word showcase family root from the generated lexicon)
        top_fam_root = gen["lexicon_analytics"]["showcase_families"][0]["root_id"]
        rf = self.client.get(f"/api/lang/{lid}/family/{top_fam_root}")
        self.assertEqual(rf.status_code, 200)
        self.assertGreaterEqual(len(rf.json()["nodes"]), 2)

        # 5. Live Sentence Composer
        rc = self.client.post(f"/api/lang/{lid}/compose", json={
            "verb": "see",
            "subject_type": "noun",
            "subject_value": "wolf",
            "subject_adj": "white",
            "object_value": "dragon",
            "tense": "PST",
            "negated": True,
            "question": True,
        })
        self.assertEqual(rc.status_code, 200)
        comp = rc.json()
        self.assertTrue(comp["ortho"].endswith("?"))
        self.assertIn("wolf", comp["gloss"])
        self.assertIn("NEG", comp["gloss"])

        # 5b. Multi-sentence English -> Conlang Passage Translator API
        rsp = self.client.get("/api/sample-passages")
        self.assertEqual(rsp.status_code, 200)
        self.assertGreaterEqual(len(rsp.json()["passages"]), 3)
        rtr = self.client.post(f"/api/lang/{lid}/translate", json={
            "text": "I know that the white wolf saw the king. If the cold wind blows, the sun is warmer than the wind."
        })
        self.assertEqual(rtr.status_code, 200)
        tr_data = rtr.json()
        self.assertEqual(len(tr_data["sentences"]), 2)
        self.assertTrue(len(tr_data["full_ortho"]) > 10)

        # 6. YAML parse & re-generate
        ry = self.client.post("/api/parse-yaml", json={"yaml_text": gen["config_yaml"]})
        self.assertEqual(ry.status_code, 200)
        self.assertTrue(ry.json()["ok"])

        # 7. Exports (yaml, markdown, csv, json, zip)
        for fmt in ("yaml", "markdown", "csv", "json", "zip"):
            rexp = self.client.get(f"/api/lang/{lid}/export/{fmt}")
            self.assertEqual(rexp.status_code, 200, f"Export failed for {fmt}")
            self.assertGreater(len(rexp.content), 200)

    def test_playable_ipa_audio_endpoints_and_coverage(self):
        import io
        import wave
        from glossopoeia.audio import IPA_TO_ESPEAK_DE, _synth_formant_fallback, ipa_to_espeak_spec
        from glossopoeia.phonology import CONSONANT_DB, VOWEL_DB

        # 1. 100% phoneme mapping coverage across all 84 consonants & 17 vowels
        self.assertEqual([c for c in CONSONANT_DB if c not in IPA_TO_ESPEAK_DE], [])
        self.assertEqual([v for v in VOWEL_DB if v not in IPA_TO_ESPEAK_DE], [])

        # 2. Voices list endpoint
        rv = self.client.get("/api/ipa/voices")
        self.assertEqual(rv.status_code, 200)
        vdata = rv.json()
        self.assertGreaterEqual(len(vdata["voices"]), 4)

        # 3. GET & POST /api/ipa/speak across plain, Semitic pharyngeal, ejective, and contour-tonal IPA
        samples = [
            "/ne.ˈje.li/",
            "/ˈʃu.ʕu.si/",
            "/t͡ʃʼu.ˈɡu/",
            "/wâ pi ně ôɲ kʰjûn pi/",
        ]
        for ipa in samples:
            r_post = self.client.post("/api/ipa/speak", json={"ipa": ipa, "voice": "warm_female", "rate": 145})
            self.assertEqual(r_post.status_code, 200)
            self.assertEqual(r_post.headers["content-type"], "audio/wav")
            with wave.open(io.BytesIO(r_post.content)) as wf:
                self.assertEqual(wf.getnchannels(), 1)
                self.assertGreater(wf.getnframes(), 500)
                self.assertLess(wf.getnframes() / wf.getframerate(), 15.0)

        r_get = self.client.get("/api/ipa/speak", params={"ipa": "/ˈlu.nu ˈpi.jo/", "voice": "deep_male", "rate": 120})
        self.assertEqual(r_get.status_code, 200)
        self.assertTrue(r_get.content.startswith(b"RIFF"))

        # 4. Base-voice auto-selection for Arabic pharyngeals + zero-dependency formant fallback check
        self.assertEqual(ipa_to_espeak_spec("/ˈʃu.ʕu.si/")["base_voice"], "ar")
        self.assertTrue(ipa_to_espeak_spec("/wâ pi ně/")["has_tones"])
        fb_wav = _synth_formant_fallback("/ne.ˈje.li/", "warm_female", 145, 50)
        with wave.open(io.BytesIO(fb_wav)) as wf:
            self.assertGreater(wf.getnframes(), 500)


if __name__ == "__main__":
    unittest.main(verbosity=2)
