# Glossopoeia — Research-Backed Multi-Layer Natural Language Generator

**Glossopoeia** is a deterministic, seed-based, empirically grounded procedural language generator that builds complete, coherent, 10,000-word natural-grade languages in ~350 ms — complete with IPA charts, morphophonological sandhi, declension & conjugation paradigms, Leipzig-glossed example sentences (including *The North Wind and the Sun*), an interactive sentence composer, a searchable 10,000-word etymological dictionary, interactive semantic family trees, concise YAML configuration, and a local HTML/FastAPI workbench.

Every layer of the engine is grounded in peer-reviewed linguistic typology literature and empirically calibrated against four major open-science linguistic databases:

| Empirical Database | Scale Compiled | Role in Glossopoeia |
|---|---|---|
| **PHOIBLE 2.0** (Moran & McCloy 2019) | 3,020 phonological inventories | Phoneme prevalence, pairwise PMI coherence scoring, C/V ratio calibration |
| **WALS Online** (Dryer & Haspelmath 2013) | 48 parameters, 15 conditional tables | Word-order & Greenberg/Dryer correlations, case/alignment/affix priors |
| **CLICS³** (Rzymski et al. 2020) | 2,919 concepts, 3,264 cross-family edges | Cross-linguistic colexification / polysemy links (*sun↔day*, *hand↔arm*, *tree↔wood*) |
| **Open English WordNet 2025 + FrequencyWords** | 10,000 curated lemmas, 13,454 typed edges, 376 compounds | Morphosemantic derivations (`agent`, `undergoer`, `instrument`, `location`, `quality`, `privative`, `causative`, `adverbial`…), hypernyms, meronyms, definitions, and Zipf frequency ranks |

---

## Architecture: Six Coupled Linguistic Layers

```
LanguageConfig (concise YAML/JSON + Seed)
  │
  ├─► Layer 1: Phonology (glossopoeia/phonology.py)
  │     Feature Economy grids · Adaptive Dispersion vowels · Phonaesthetic weights · PHOIBLE scoring
  │
  ├─► Layer 2: Phonotactics & Prosody (glossopoeia/phonotactics.py)
  │     Sonority Sequencing (SSP) · Syllable Contact Law · Adjacent-Onset OCP · Bits/Syl Zipf calibration
  │     Stress & Tone · Vowel Harmony (Front/Back, Rounding, ATR, Height) · Sandhi & Lenition
  │     Internal Stem-Mutation Operators (Ablaut, Umlaut, Gradation, Initial Lenition, Quantity, Tone, Subtractive)
  │
  ├─► Layer 3: Morphology (glossopoeia/morphology.py)
  │     Isolating / Agglutinative / Fusional / Polysynthetic / Templatic (Semitic C1-C2-C3)
  │     Configurable Inflection Strategy + Stem Variation Rate (0%–100%) blending Suffixing & Stem Variation
  │     Blake Case Hierarchy · Comrie Alignment · Corbett Gender & Number · Bybee Relevance Verb Order
  │     21 Typed Derivational Operators (with allomorphy) · Irregular Core Verbs · Pronouns
  │
  ├─► Layer 4: Syntax & Clause Realizer (glossopoeia/syntax.py)
  │     WALS 81A–90A/112A/116A/143A · Greenberg/Dryer Correlations · Negation · Polar Questions
  │     Possession & Alienability · Numeral Bases (10/20/12/5-10/6) · Leipzig Interlinear Glosser (Rule 4D)
  │
  ├─► Layer 5: 10,000-Word Semantic Subtree Lexicon (glossopoeia/lexicon.py)
  │     Topological Dependency Ordering · Seeded Semantic Forest Growth over CLICS³ + OEWN
  │     Compounding · Derivations · Colexifications · Templatic Roots · Blasi Sound Symbolism
  │
  └─► Layer 6: Diachronic Evolution & Phylogenetic Family Trees (glossopoeia/diachronics.py, family_tree.py)
        21 Formal Historical Sound Laws · Tonogenesis · Umlaut Morphologization · Grammaticalization
        Jespersen's Cycle · CLICS³ Semantic Drift · Pagel (2007) Lexical Turnover · Interactive SVG Tree UI
```

---

## Quickstart

### 1. Launch the Interactive HTML Web Application

```bash
cd ~/projects/glossopoeia
python3 -m glossopoeia serve --port 8080
```

Open **http://127.0.0.1:8080** in your browser to:
- Pick a preset or toggle any feature across Layers 1–5 (or leave any field on `auto` to auto-generate coherently from empirical priors),
- Switch to the **Concise YAML** tab to inspect, copy, or edit the entire language specification directly,
- Explore the **Summary & Grammar** tab (IPA charts, PHOIBLE/WALS metrics, noun declension, verb conjugation, pronouns, derivational examples, compounds, colexifications, numerals),
- Read **19 Leipzig-glossed example sentences** (including *The North Wind and the Sun*) and build custom sentences in the **Interactive Sentence Composer**,
- Search all **10,000 generated words** with click-to-inspect etymology & live inflection tables,
- Visualize **Semantic Word-Family Subtrees** as interactive SVG graphs alongside Zipf's Law of Abbreviation analytics,
- **Save** languages locally to `saved_languages/` or download complete packs (`.zip`, `.md`, `.yaml`, `.csv`, `.json`).

### 2. Command-Line Interface

```bash
# List all typological presets
python3 -m glossopoeia presets

# Generate a 10,000-word language and save a complete pack (YAML + Grammar Book + 10k CSV/JSON)
python3 -m glossopoeia generate --preset carved_semitic --seed 42 --save

# Generate from a custom concise YAML config
python3 -m glossopoeia generate --config saved_languages/neyeli-42/config.yaml --print-summary

# List saved languages
python3 -m glossopoeia saved
```

### 3. Pre-Generated Showcase Languages (`saved_languages/`) & Family Tree (`saved_families/`)

Six complete 10,000-word showcase languages and one 5-language, 3-generation phylogenetic family tree (`saved_families/neyelic-42/`) are included out of the box:

| Directory | Language | Profile |
|---|---|---|
| `saved_languages/neyeli-42/` | **Neyeli** | High Melodic Stem-Inflecting (SVO, 8 Cases, Dual Quantity, Gradation + Thematic Suffixes, Front/Back Harmony) |
| `saved_languages/ghurosa-42/` | **Ghurosa** | Fluid Stem-Mutating VSO (Sindarin-style i-Affection Umlaut, Initial Lenition, Verb Ablaut, 3 Cases) |
| `saved_languages/shuusi-42/` | **Shu‘usi** | Carved Semitic Root-and-Pattern (Triconsonantal Roots, Broken Plurals, Vocalic Passive/Imperfective, VSO) |
| `saved_languages/nuge-42/` | **Nugē** | Marble Classical Fusional (Thematic Vowel Replacement, Strong-Verb Ablaut, Subtractive Gen.PL, 6 Cases, SOV) |
| `saved_languages/ch-ugu-42/` | **Ch'ugu** | Obsidian Ergative Imperial (Ejectives & Uvulars, Compact Ergative Suffixes + Gradation & Past Ablaut, SOV) |
| `saved_languages/nore-42/` | **Nórë** | Silk Tonal Isolating (4 Contour Tones, Monosyllabic Roots, SVO, Analytic Compounding) |

### 4. Run Tests & Empirical Validation Benchmark

```bash
# Run unit, determinism, roundtrip, and FastAPI endpoint tests
python3 -m unittest discover -s tests -v

# Run 60-language empirical benchmark against PHOIBLE 2.0, WALS, and Zipf's Law
PYTHONPATH=. python3 scripts/benchmark_typology.py
```

---

## Documentation & Design Decisions (Research READMEs)

Every theoretical choice, algorithm, paper citation, and aesthetic refinement is documented in `docs/`:

1. **[01 — Phonology & Segment Inventories](docs/01-phonology-and-inventories.md)** — PHOIBLE 2.0 & UPSID, Clements' Feature Economy, Liljencrants & Lindblom's Adaptive Dispersion Theory, laryngeal series, aerodynamic stop gaps, phonaesthetic weighting, and coherence scoring.
2. **[02 — Phonotactics, Syllables, Prosody & Morphophonology](docs/02-phonotactics-syllables-and-prosody.md)** — Clements' Sonority Sequencing Principle (SSP), Vennemann's Syllable Contact Law, Frisch et al.'s Adjacent-Onset OCP, Nettle & Zipf-Piantadosi word-length calibration, stress, tone, vowel harmony, and sandhi rules.
3. **[03 — Morphology & Word Formation](docs/03-morphology-and-word-formation.md)** — Bickel & Nichols' multidimensional morphological typology, Nichols' head vs. dependent marking, Štekauer et al.'s word-formation typology, McCarthy's nonconcatenative templatic morphology, isolating analytic compounding, and 21 semantic derivational operators with allomorphy.
4. **[04 — Declension, Conjugation & Grammatical Categories](docs/04-declension-conjugation-and-grammatical-categories.md)** — Blake's Case Hierarchy & Iggesen (WALS 49A), Comrie & Dixon's Alignment systems, Corbett's Gender/Noun Classes & Number, Bybee's Verbal Relevance Hierarchy & frequency-driven irregularity, Dahl's Tense/Aspect, and Aikhenvald's Evidentiality.
5. **[05 — Syntax & Word-Order Typology](docs/05-syntax-and-word-order-typology.md)** — Greenberg's 45 Universals, Dryer's 625-language empirical correlations & Branching Direction Theory, WALS conditional sampling tables, negation, polar questions, possession, copulas, numeral bases, and Leipzig Glossing realization.
6. **[06 — Semantic Networks & 10,000-Word Lexicon Generation](docs/06-semantic-networks-and-lexicon-generation.md)** — Fusing CLICS³ colexification networks with Open English WordNet 2025 morphosemantic graphs, topological dependency ordering, seeded semantic subtree forest partitioning, Blasi et al. sound symbolism, and iterative phonaesthetic refinement logs.
7. **[07 — Configuration Schema, Architecture & Empirical Validation](docs/07-config-schema-and-architecture.md)** — Concise YAML/JSON specification, layer-isolated SHA-256 PRNG streams, bit-exact save/load roundtrips, REST API & CLI guide, and 60-language benchmark results against PHOIBLE & WALS.
8. **[08 — Diachronic Evolution & Phylogenetic Language Families](docs/08-diachronic-evolution-and-language-families.md)** — 21 formal historical sound laws (Campbell 2013; Labov 1994; Haudricourt 1954 tonogenesis), grammaticalization (Heine & Kuteva 2002), Jespersen's Cycle, frequency-dependent lexical turnover (Pagel et al. 2007), CLICS³ semantic shifts, and interactive multi-generation language family trees.
9. **[REFERENCES — Full Academic Bibliography](docs/REFERENCES.md)** — Complete citations for all papers, monographs, WALS chapters, and open-licensed datasets.
