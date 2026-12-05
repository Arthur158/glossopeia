# 07 — Configuration Schema, Architecture & Empirical Validation

**Implementation:** `glossopoeia/config.py`, `glossopoeia/rng.py`, `glossopoeia/generator.py`, `glossopoeia/exporter.py`, `glossopoeia/web/server.py`

---

## 1. Concise Declarative Configuration (`*.lang.yaml`)

Every language in Glossopoeia is completely specified by a human-readable, Pydantic-validated YAML (or JSON) document. Any omitted field defaults to `"auto"` and is deterministically resolved from `seed` + empirical PHOIBLE/WALS correlations.

### Minimal Config (Auto-Generate Entire Coherent Language)

```yaml
seed: 2026
preset: auto
```

### Partial Override Config (Mix Presets & Custom Picks)

```yaml
name: auto
seed: 42
preset: melodic_elvish
morphology:
  alignment: ergative_absolutive
  case_count: 6
syntax:
  word_order: VSO
  numeral_base: duodecimal
lexicon:
  vocab_size: 10000
  custom_affixes:
    agent: -or
    location: -ion
```

### Fully Resolved Config

Whenever a language is generated or saved (`saved_languages/<slug>/config.yaml`), Glossopoeia emits the fully resolved ~80-line YAML config with every `"auto"` replaced by its exact chosen linguistic parameter. Because every layer isolates its `resolve` and `build` PRNG streams, loading a saved resolved `config.yaml` reproduces **100% bit-for-bit identical** phonology, paradigms, sentences, and all 10,000 dictionary entries.

---

## 2. Deterministic Layer-Isolated PRNG Architecture (`glossopoeia/rng.py`)

A common annoyance in procedural generators is "butterfly-effect scrambling": changing a syntax setting (like SOV → VSO) shifts random calls and scrambles the entire phoneme inventory.

Glossopoeia prevents this via **SHA-256 salted hierarchical RNG streams (`SeededRNG`)**:

```
master_rng(seed, "glossopoeia-v1")
  ├── fork("layer1_phonology")
  │     ├── fork("resolve")          # resolves "auto" phonology options
  │     ├── fork("build_consonants") # assembles coherent consonant series
  │     ├── fork("resolve_vowels")   # resolves vowel length/nasality/diphthongs
  │     └── fork("weights")          # phonaesthetic phoneme weights
  ├── fork("layer2_phonotactics")    # fork("resolve") + fork("build")
  ├── fork("layer4_word_order")      # early WALS 81A resolution
  ├── fork("layer3_morphology")      # fork("resolve") + fork("build")
  ├── fork("layer4_syntax")          # fork("resolve") + fork("build")
  ├── fork("layer5_lexicon")         # 10,000-word semantic forest
  └── fork("endonym")                # native self-name
```

Benefits:
1. **Strict Determinism:** Identical config + seed always generates identical output across machines and Python runs.
2. **Upstream Stability:** Editing syntax never perturbs phonology or phonotactics.
3. **Bit-Exact Save/Load Roundtrip:** Resolving `"auto"` values into an explicit YAML config never shifts the downstream `build` RNG streams (verified by `test_yaml_and_save_load_roundtrip`).

---

## 3. REST API & Persistence Format

Running `python3 -m glossopoeia serve --port 8080` starts the FastAPI backend (`glossopoeia/web/server.py`) and serves the single-page HTML/CSS/JS workbench:

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | `GET` | Interactive HTML Configurator, Grammar Summary, Composer, 10k Dictionary & SVG Tree Explorer |
| `/api/presets` | `GET` | List all 9 typological presets & descriptions |
| `/api/generate` | `POST` | Generate full language from JSON config or raw `yaml_text`; returns summary + `lang_id` |
| `/api/parse-yaml` | `POST` | Validate raw YAML config |
| `/api/lang/{id}/dictionary` | `GET` | Fast filtered/paginated search across 10,000 words (`q, pos, origin, domain, page`) |
| `/api/lang/{id}/word/{wid}` | `GET` | Full word etymology, morpheme breakdown, semantic family & live inflections |
| `/api/lang/{id}/family/{rid}` | `GET` | Directed semantic family subgraph (`nodes, edges`) for interactive SVG visualization |
| `/api/lang/{id}/compose` | `POST` | Live Sentence Composer & Leipzig Interlinear Glosser |
| `/api/lang/{id}/save` | `POST` | Persist Language Pack to `saved_languages/<slug>/` |
| `/api/lang/{id}/export/{fmt}` | `GET` | Download `yaml`, `markdown`, `csv`, `json`, or complete `zip` pack |
| `/api/saved` | `GET` | List saved Language Packs |
| `/api/saved/{slug}/load` | `POST` | Reload a saved Language Pack from `config.yaml` |
| `/api/saved/{slug}` | `DELETE` | Delete a saved Language Pack |

Each saved pack in `saved_languages/<slug>/` contains:
- `config.yaml` — Concise reproducible language specification
- `summary.md` — Complete Markdown Grammar Reference Book (IPA charts, paradigms, derivational showcase, 19 Leipzig-glossed sentences, semantic families, core vocabulary)
- `summary.json` — Structured JSON metadata & grammar summary
- `dictionary.csv` — Full 10,000-word tabular dictionary with etymology columns
- `dictionary.json` — Full 10,000-word structured JSON dictionary

---

## 4. Empirical Validation Benchmark (60 Auto-Generated Languages vs. PHOIBLE & WALS)

Running `PYTHONPATH=. python3 scripts/benchmark_typology.py` generates **60 independent auto-coherent languages** (`seeds 1..60`, `preset="auto"`) and compares their distributions directly against our compiled PHOIBLE 2.0 (3,020 inventories) and WALS Online datasets (`data/compiled/validation_benchmark.json`):

| Metric | Glossopoeia (60 Auto Languages) | Empirical Ground Truth (PHOIBLE / WALS) |
|---|---|---|
| Mean Consonants per Inventory | **20.72** | PHOIBLE median **22.0** (mean 23.9) |
| Mean Base Vowel Qualities | **4.75** | WALS 2A mode **5–6** qualities |
| Mean PHOIBLE Coherence Score | **85.26 / 100** | Target $\ge 78$ |
| Mean Consonant Feature Economy $E_C$ | **1.23** | Clements (2003) symmetric series |
| Mean Vowel Dispersion Score | **95.52 / 100** | Liljencrants & Lindblom (1972) |
| Tonal Languages (%) | **28.3%** | PHOIBLE **21.1%** / WALS 13A ~42% |
| Word Order: SOV / SVO / Free / VSO | **46.7% / 30.0% / 13.3% / 5.0%** | WALS 81A **41.0% / 35.5% / 13.7% / 6.9%** |
| OV → Postpositions or Pure Case | **96.6%** | WALS 85A\|83A **94.8%** |
| VO → Prepositions | **100.0%** | WALS 85A\|83A **87.3%** |
| OV → Genitive-Noun (`GN`) | **100.0%** | WALS 86A\|83A **90.2%** |
| VO → Noun-Genitive (`NG`) | **78.3%** | WALS 86A\|83A **71.8%** |
| Mean WALS/Dryer Harmony Score | **83.92 / 100** | Realistic harmonic + attested exceptions |
| **Zipf's Law of Abbreviation Pass Rate** | **100.0% (60/60)** | Strictly monotonic length vs. rank |
| Full 10,000-Word Generation Latency | **~280–420 ms** | Interactive real-time performance |
