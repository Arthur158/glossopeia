# 06 — Semantic Networks & 10,000-Word Lexicon Generation

**Implementation:** `scripts/build_linguistic_data.py`, `glossopoeia/lexicon.py` · **Compiled Graph:** `data/compiled/semantic_graph.json`

---

## 1. The Core Problem: Making 10,000 Words Feel Semantically Connected

If a generator coins 10,000 unrelated random words, *teach* and *teacher* look totally unrelated, *employ* and *employee* share nothing, *sun* and *day* never intersect, and *waterfall* has no link to *water* or *fall*. Natural lexicons are not flat lookup tables — they are **forests of etymological word families** shaped by universal human conceptualization pathways and language-specific morphological choices.

To solve this rigorously, Glossopoeia compiles a real empirical **10,000-concept semantic & morphosemantic graph** (`data/compiled/semantic_graph.json`) by fusing three peer-reviewed / open-licensed linguistic resources:

1. **CLICS³ — Database of Cross-Linguistic Colexifications** (Rzymski et al. 2020; François 2008):
   - Aggregates lexical polysemy/colexification across 3,156 language varieties.
   - Provides **3,264 cross-family colexification edges** (filtered to $\ge 5$ independent language families to eliminate accidental homophony noise), weighted by $\log_2(\text{FamilyWeight})$. Examples: *tree ↔ wood*, *hand ↔ arm*, *moon ↔ month*, *sun ↔ day ↔ light*, *fire ↔ burn ↔ ash*, *water ↔ river ↔ rain*, *earth ↔ soil ↔ land*, *teach ↔ learn ↔ explain*.
2. **Open English WordNet 2025 (OEWN)** (Fellbaum 1998; Fellbaum, Osherson & Clark 2009; McCrae et al. 2020):
   - Supplies explicit **morphosemantic thematic links** (`agent`, `undergoer`, `instrument`, `location`, `result`, `event/action`, `state`, `property/quality`, `material`, `body_part`),
   - Lexical relations (`pertainym`, `antonym`, `adverbial`, `privative`, `derivation`),
   - Taxonomic & causal relations (`causes`, `mero_part`, `mero_substance`, `mero_member`, `hypernym/hyponym`, `similar`),
   - Primary POS tags, lexicographer semantic domains (24 domains: `animal`, `body`, `plant`, `artifact`, `emotion`, `cognition`, `motion`, `nature`, `place`, `person`…), and concise definitions.
3. **FrequencyWords (`en_50k.txt`) + `google_10k.txt` + Swadesh 207 / Leipzig-Jakarta 100:**
   - Curates exactly **10,000 clean, canonical single-word lemmas** (5,438 Nouns, 2,292 Adjectives, 1,834 Verbs, 375 Adverbs, plus closed-class pronouns, adpositions, determiners, conjunctions, numerals, interjections), excluding proper nouns, profanity, and inflected duplicates.
   - Identifies **376 verified transparent semantic compounds** (`waterfall = fall + water`, `sunlight = light + sun`, `watchtower = tower + watch`, `earthquake = shake + earth`, `battlefield = field + battle`, `blacksmith = smith + iron`, verified via curated lists + WordNet definition overlap so false splits like `carpet → car+pet` never occur!).

---

## 2. The Seeded Semantic Subtree Forest Algorithm

Given a language's `seed` and resolved Layers 1–4, `generate_lexicon()` partitions the 10,000-concept graph into a **language-specific forest of semantic subtrees** — meaning different seeds make different human-like conceptualization choices (e.g., Language A colexifies *sun/light* and derives *unhappy* from *happy*; Language B keeps *sun* and *light* distinct and coins an atomic root for *sad/unhappy*):

### Step 1: Topological Dependency Ordering
Naive frequency-rank iteration fails when a derived noun outranks its base verb in spoken corpora (e.g., *teacher* has higher subtitle frequency than *teach*). We therefore compute an **iterative topological dependency depth** over all strong morphosemantic edges (`STRONG_DERIV_RELS`) and compounds:
- **Depth 0:** Function words, numerals, and semantic base concepts (*learn, employ, build, happy, water, sun, fire, king*).
- **Depth 1:** Direct derivations & compounds (*teach, employee, employer, builder, happiness, unhappy, waterfall, sunlight*).
- **Depth 2:** Multi-hop derivations (*teacher* from *teach*, etc.).

This guarantees strict **100% acyclicity** and ensures bases are always lexicalized before their children.

### Step 2: Primal Vocabulary Anchoring (Tadmor, Haspelmath & Taylor 2010; Urban 2012)
Cross-linguistic studies of lexical analyzability (Urban 2012) show that ~140 ultra-basic Swadesh/Leipzig-Jakarta concepts (*sun, moon, water, fire, stone, hand, heart, king, wolf, see, speak, walk*) are overwhelmingly unanalyzable atomic roots across world languages, except for high-frequency CLICS³ colexifications (*sun↔light*, *moon↔month*, *tree↔wood*). Keeping these anchors crisp 1–2 syllable roots prevents awkward multi-morpheme names for basic natural elements.

### Step 3: Priority-Weighted Branching Guided by Morphological Typology
For every non-anchor concept $u$:
1. **Verified Compound Check:** If $u$ is a verified compound `[head, mod]` whose parts are distinct (`head.ortho ≠ mod.ortho`), form a native compound honoring syntactic headedness (`Mod + Head` vs. `Head + Mod`) with natural stem clipping and morphophonological sandhi.
2. **Incoming Semantic Edge Scoring:** Every incoming edge $(p \xrightarrow{\text{rel}, w} u)$ from an already-lexicalized parent $p$ (with `depth < max_derivation_depth` and `family_size < 24`) is scored by:
   $$\text{score}(p, u) = w \cdot \text{affinity}(\text{rel}, \text{morph\_type}) \cdot \frac{1}{1 + 0.08 \cdot |\text{family}(p)|} \cdot \epsilon_{\text{seed}}$$
3. **Typology-Native Realization:**
   - **Agglutinative / Fusional / Polysynthetic:** Applies the matching typed derivational operator (selecting among allomorphs + applying vowel harmony & sandhi), reduplication, or conversion.
   - **Templatic (Semitic/Khuzdul):** Reuses the parent's exact triconsonantal skeleton `C1-C2-C3` and interleaves it into the target role's `TemplaticPattern` (*teach* `bahaḥ` → *teacher* `bāhiḥ`; *employ* `zataq` → *employee* `mastūq`; *happy* `vangīs` → *happiness* `vungūs`, *unhappy* `muvngis`!).
   - **Isolating (Sinitic/Oceanic):** Favors CLICS³ polysemy (capped at $\le 2$ senses per word form), tonal differentiation (*sun* `nyǐ` → *light* `nyú`), and **analytic semi-compounds** (*teach + person = teacher*, *bake + place = bakery*)!
4. **Atomic Root Coinage with Blasi et al. (2016) Sound Symbolism:**
   - If $u$ starts a new semantic subtree, `coin_atomic_root()` calibrates syllable count via Nettle + Zipf-Piantadosi (`target_syllables_for_rank`) and applies a gentle, configurable (`sound_symbolism: 0.35`) bias from **Blasi et al. (2016, *PNAS*)** (*small/bird/thin* → `/i, e/`; *big/round/heavy* → `/u, o/`; *nose/smell* → nasals; *tongue/leaf/flow* → `/l/`; *mother/breast/milk* → bilabials; *stone/rough/sharp* → stops/rhotics).

---

## 3. Iterative Phonaesthetic Refinement Log ("Lord of the Rings Faction Quality")

After completing the initial 5-layer engine, we conducted **four structured philological audit iterations**, generating full 10,000-word languages across all presets and random seeds, reading vocabulary and sentences aloud, and systematically eliminating procedural artifacts:

- **Iteration 1 → 2 (Orthography, Syllable Contact & Vowel Heaps):**
  - Replaced raw IPA symbols (`ŋ, ɟ, ľ`) and awkward doubled emphatic/vowel digraphs (`dd, tt, hh, aē, aō`) with clean literary romanizations (`ng, dy, ly, ṭ, ḍ, ḥ, â/ê/î/ô/û`).
  - Enforced **Vennemann's (1988) Syllable Contact Law** across syllable and morpheme boundaries, eliminating harsh medial clusters (`bv, ŋx, mv, mbŋ`) and disallowed onset clusters (`xl-, šñ-, trh-, phm-, cn-`).
  - Prevented triple-vowel hiatus (`ōu, aoweem`) and word-initial glottal stops (`'inna`, `’akalka`).
  - Added compound stem clipping so compounds stay crisp and majestic.
- **Iteration 2 → 3 (OCP Similarity Avoidance & Topological Depth):**
  - Implemented **Frisch, Pierrehumbert & Broe's (2004) Adjacent-Onset OCP**, eliminating repetitive stuttering roots (`gigely, mimumo, sushuthum, koyayom, ninyingom`).
  - Upgraded traversal to multi-hop **Topological Semantic Dependency Ordering** so `learn → teach → teacher` and `employ → employee` consistently stay unified inside the same semantic tree.
  - Added monosyllabic root calibration for contour-tonal isolating languages (`sun=nyǐ, moon=sò, star=tě, king=thyá, light=nyú`).
- **Iteration 3 → 4 (Minimal Heavy Word Weight, Primal Anchors & Paradigm Polish):**
  - Enforced **McCarthy & Prince's (1995) Minimal Word Constraint** for non-tonal content roots (forbidding wispy bare `CV` nouns like `yu` or `gí` while keeping crisp heavy `CVC` gems like `rin, snef, dol, kas, mar`).
  - Protected primal Swadesh anchors from clumsy taxonomic compounding and guarded against self-compounding (`X + X`) when two compound parts colexify.
  - Updated paradigm showcase selection to decline evocative core nouns (*star, wolf, mountain, king*) and normalized diacritics in saved directory slugs (`Nórë` → `nore-42`).
  - Fixed subtle RNG stream alignment via dedicated `resolve`/`build` sub-streams so saving a resolved `config.yaml` and reloading it reproduces **100.00% bit-identical** 10,000-word lexicons.

---

## 4. Cultural Metaphor Profiles, Competing Compounds & Size/Polarity Links

To ensure that different languages build genuinely distinct **worldviews and etymologies** over the same 10,000-concept space:

1. **Conceptual Metaphor Profiles (`lexicon.metaphor_profile`; Lakoff & Johnson 1980; Sweetser 1990; Sharifian 2008):**
   - `heart_celestial`: Emotions anchored in `heart` (*anger = heart+flame*, *grief = heart+shadow*); wisdom & destiny in `star/light/sun`.
   - `maritime`: Seafaring conceptual framing (*leader = hand+ship*, *hope = shore+star*, *trust = anchor+heart*, *fate = tide+sea*).
   - `pastoral_steppe`: Herding & open-sky framing (*wealth = herd+big*, *leader = head+herd*, *journey = road+horse*, *freedom = wind+plain*).
   - `mountain_forest`: Alpine & woodland framing (*ancestor = root+old*, *wisdom = root+deep*, *memory = bark+tree*, *shame = cave+dark*).
   - `liver_earth`: Malay *hati* / Basque-style **liver** as seat of emotion (*fear = liver+cold*, *anger = liver+hot*, *hope = seed+liver*) + **Aymara/Classical-Chinese time-as-space** (*tomorrow = day+behind*, *past = time+front*).
   - `belly_breath`: Japanese *hara* / Papuan-style **belly** as seat of character (*brave = belly+strong*, *grief = belly+heavy*, *trust = belly+straight*) & `breath/wind` for spirit/thought + `past_ahead` time orientation.
2. **Competing Cross-Linguistic Compound Recipes (Urban 2012):**
   - Across 47 cross-linguistically variable concepts, each language chooses among 2–3 attested real-world recipes (e.g., *sun* = atomic root vs. Malay `day+eye`; *rainbow* = `sky+bow` vs. `rain+bridge` vs. `sky+snake`; *pupil* = `eye+child` vs. `eye+seed` vs. `eye+star`; *tear* = `eye+water` vs. `eye+drop`; *comet* = `star+hair` vs. `star+tail`).
3. **Diminutive / Augmentative Links & Polarity-Flipping Antonyms (`lexicon.polarity_flip_rate`):**
   - Dedicated `diminutive` (`DIM`) and `augmentative` (`AUG`) derivational operators systematically link size/intensity pairs (*hill = mountain-DIM*, *brook = river-DIM*, *boat = ship-DIM*, *boulder = stone-AUG*, *ocean = sea-AUG*, *gale = wind-AUG*, *palace = house-AUG*, *whisper = voice-DIM*, *shout = speak-AUG*).
   - For 26 core antonym pairs (*hot/cold*, *big/small*, *bright/dark*, *wide/narrow*, *rich/poor*…), languages vary both *whether* one pole derives via `privative` (`UN-`) and *which pole is basic* (allowing inverted pairs like *hot = UN-cold*, *big = UN-small*, *wide = UN-narrow*).
