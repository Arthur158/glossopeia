# 01 — Phonology & Coherent Segment Inventories

**Implementation:** `glossopoeia/phonology.py` · **Empirical Priors:** `data/compiled/phoible_stats.json` (compiled from 3,020 PHOIBLE 2.0 inventories)

---

## 1. Why Random Phoneme Lists Fail

A classic failure of naïve procedural language generators is sampling IPA symbols independently from a flat list (e.g., picking `/p, d, qʼ, ɬ, ŋ, ʒ/` without their structural counterparts). Real human languages almost never do this. Across large cross-linguistic databases — **UPSID** (Maddieson 1984) and **PHOIBLE 2.0** (Moran & McCloy 2019) — phonological inventories exhibit three strong organizing forces:

1. **Feature Economy** (Clements 2003, 2009): Languages reuse a small set of distinctive articulatory features across an entire grid of places and manners. If a language invests in an aspiration contrast (`/pʰ, tʰ, kʰ/`) or an ejective series (`/pʼ, tʼ, kʼ/`), it applies that laryngeal feature systematically across its core stop places rather than adding isolated exotic segments.
2. **Implicational Hierarchies** (Maddieson 1984; Ferguson 1963):
   - Nearly 100% of languages possess voiceless stops at the three anchor places: **bilabial, alveolar/dental, velar** (`/p, t, k/`). Rare places (uvular, retroflex, palatal, pharyngeal) occur *only* in addition to those core anchors.
   - **Ferguson's (1963) Nasal Universals**: Virtually all languages have at least two primary nasals (`/m, n/`); marked nasals (`/ɲ, ŋ, ɳ/`) imply the presence of oral stops at the same place of articulation.
   - **Aerodynamic Stop Gaps (WALS Ch. 5A; Maddieson 1984)**: Asymmetric gaps in voicing series are NOT random; they cluster at two aerodynamically predicted positions:
     - Missing voiceless bilabial `/p/` (when `/b/` exists — as in Arabic, Hausa, and Proto-Celtic),
     - Missing voiced velar `/ɡ/` (when `/k/` exists — as in Thai, Dutch, and Standard Arabic, caused by the small supraglottal cavity behind the velar closure making sustained voicing harder).
   - **Nasal Vowels (Ferguson 1963; WALS Ch. 10A)**: Contrastive nasal vowels are always a subset of the language's oral vowel inventory.
3. **Adaptive Dispersion Theory** (Liljencrants & Lindblom 1972; Lindblom 1986; Lindblom & Maddieson 1988; Schwartz et al. 1997): Vowel inventories maximize perceptual contrast in acoustic formant space ($F_1 \times F_2$) while minimizing articulatory effort. This explains why:
   - 3-vowel systems overwhelmingly converge on the maximally dispersed triangle `/i, a, u/` (Arabic, Quechua, Inuktitut),
   - 5-vowel systems converge on `/i, e, a, o, u/` (the global mode in both UPSID and PHOIBLE),
   - Larger inventories expand either via mid-height/ATR splits (`/i, e, ɛ, a, ɔ, o, u/`) or via Feature Economy adding a front-rounded series (`/y, ø/`).

---

## 2. How Glossopoeia Constructs Coherent Inventories

### 2.1 Consonant Series Builder

Rather than drawing segments one-by-one, `generate_phonology()` builds a structured **Place × Manner × Laryngeal × Secondary** matrix:

1. **Inventory Size Tier (WALS Ch. 1A):** Sampled from empirical WALS proportions (`small` 14%, `medium_small` 24%, `average` 36%, `medium_large` 17%, `large` 9%).
2. **Core + Secondary Places:** Always anchors on `{bilabial, alveolar, velar}`, expanding into up to 4 additional places (`postalveolar`, `palatal`, `glottal`, `uvular`, `retroflex`, `pharyngeal`, `labial_velar`) weighted by PHOIBLE prevalence and aesthetic profile.
3. **Unified Laryngeal Series:** Applies one coherent laryngeal contrast across stops (and harmonically across affricates):
   - `plain_voiceless` (`/p, t, k/` — Polynesian/Australian style)
   - `voiceless_voiced` (`/p, t, k; b, d, ɡ/` — European/Semitic style)
   - `voiceless_aspirated` (`/p, t, k; pʰ, tʰ, kʰ/` — Mandarin/Navajo style)
   - `three_way_asp` (`/p, pʰ, b/` — Thai/Ancient Greek/Armenian style)
   - `voiceless_ejective` and `three_way_ejective` (`/p, b, pʼ/` — Georgian/Quechua/Caucasian style)
   - `four_way_breathy` (`/p, pʰ, b, bʱ/` — Indo-Aryan/Hindi/Sanskrit style)
4. **Voiced Uvular Constraint:** Even when `/q/` is present in a voiced-stop language, voiced uvular `/ɢ/` is omitted 65% of the time, reflecting its well-documented aerodynamic rarity in PHOIBLE.
5. **Natural Gap Injection (`allow_natural_gaps`):** In voiced-stop inventories, occasionally drops `/p/` or `/ɡ/` — never `/t/` or `/k/`.
6. **Fricative, Affricate, Liquid & Secondary Grids:** Fricatives expand outward from the universal sibilant `/s/`; affricates match active sibilant places and laryngeal series; secondary articulations (`palatalized`, `labialized`, `emphatic`) apply across entire natural classes.

### 2.2 Vowel Dispersion Systems

`VOWEL_SYSTEMS` encodes nine attested cross-linguistic vowel geometries (`3_triangular`, `4_asymmetric`, `5_classic`, `6_central`, `7_atr_mid`, `7_front_rounded`, `8_front_rounded`, `9_rich`, `3_vertical`), coupled with optional vowel length (`ː`), nasalization (`◌̃` restricted to cardinal oral vowels), and falling/rich diphthongs derived strictly from the language's active base vowels.

Each vowel stores empirical Bark-scale perceptual formant coordinates $(F_1, F_2)$, enabling direct computation of Liljencrants & Lindblom's (1972) repulsive dispersion energy:

$$E_{\text{disp}} = \frac{1}{\binom{n}{2}} \sum_{i < j} \frac{1}{(F_{1,i} - F_{1,j})^2 + (F_{2,i} - F_{2,j})^2}$$

Normalized to an interpretable dispersion score $100 \cdot \exp(-0.55 \cdot E_{\text{disp}}) \in [0, 100]$.

---

## 3. Quantitative PHOIBLE Coherence & Feature Economy Scoring

Every generated inventory is evaluated quantitatively by `_evaluate_inventory()`:

- **Consonant Feature Economy Index (Clements 2003):** $E_C = |S_C| / |F_C|$, where $|S_C|$ is the number of consonant segments and $|F_C|$ is the number of distinct active place/manner/laryngeal/secondary feature values. Symmetric series yield $E_C \approx 1.3\text{–}1.8$.
- **PHOIBLE Empirical Prevalence & Pairwise PMI Synergy:** Using `data/compiled/phoible_stats.json` (compiled across 3,020 real inventories), we compute mean phoneme prevalence AND mean **Pointwise Mutual Information** across all active segment pairs:
  $$\text{PMI}(a, b) = \log_2 \frac{P(a, b)}{P(a) P(b)}$$
  Coherent inventories (e.g., `/p, b, t, d, k, ɡ/` or `/q, χ, ʁ, ħ/`) produce strongly positive PMI synergy, whereas incoherent bags of random phonemes score poorly.

---

## 4. Phonaesthetic Weighting & Orthography Disambiguation

Even a typologically valid phoneme inventory sounds like "random Scrabble tiles" if every phoneme is sampled with uniform probability. Real languages have steep Zipfian phoneme frequency profiles (Zipf 1935; Maddieson 1992): coronals (`/t, n, s, r, l/`) and cardinal vowels (`/a, e, i/`) vastly outnumber marked segments (`/qʼ, ɡ͡b, ø/`).

`_compute_phonaesthetic_weights()` combines:
1. Empirical PHOIBLE prevalence & unmarked coronal/sonorant preference,
2. The selected `aesthetic_profile` (e.g., `melodic_elvish` boosts liquids/nasals and bright vowels `/a, e, i/`; `harsh_obsidian` boosts voiced stops, uvulars, ejectives, and dark back vowels `/u, o, a/`; `carved_guttural` emphasizes uvulars, pharyngeals, and emphatics),
3. A seeded **language-specific signature** (3–4 slightly boosted favorite consonants per seed), guaranteeing that even two languages generated from the same preset sound immediately distinct yet internally unified.

Finally, `_build_disambiguated_orthography()` produces a clean, readable romanization across four styles (`classic_diacritic`, `digraph_practical`, `nordic_celtic`, `scholarly_ipa`) with automatic collision resolution (for example, rendering long vowels with circumflex `â, ê, î, ô, û` in `digraph_practical` rather than doubling digraphs, and never leaking raw IPA characters like `ŋ`, `ɟ`, or `ľ` into literary orthographies).
