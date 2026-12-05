# 08 — Diachronic Evolution & Phylogenetic Language Families

**Implementation:** `glossopoeia/diachronics.py`, `glossopoeia/family_tree.py`

---

## 1. From Synchronic Snapshots to Living Language Families

Real natural languages — and Tolkien's Eldarin family (*Proto-Eldarin → Quenya, Sindarin, Telerin*) — owe much of their depth, irregularity, and coherence to **diachronic history**. Rather than generating isolated languages independently, Layer 6 evolves any generated language forward through centuries into **daughter languages, regional dialects, and multi-generation phylogenetic trees**.

Every evolution step (`evolve_language(parent, EvolutionConfig)`) operates across all 10,000 words, all nominal/verbal/derivational affixes, pronouns, particles, and morphosyntactic structures in five historically grounded stages.

---

## 2. Ordered Sound Laws (`SOUND_CHANGE_LIBRARY`)

Grounded in **Campbell (2013)** (*Historical Linguistics*), **Kümmel (2007)** (*Konsonantenwandel*), **Labov (1994)** (*Principles of Linguistic Change*), **Blevins (2004)** (*Evolutionary Phonology*), and **Haudricourt (1954) / Hombert, Ohala & Ewan (1979)** (tonogenesis), Glossopoeia implements **21 formal historical sound laws** applied in strict chronological feeding/bleeding order:

| Category | Rules Implemented | Historical Parallel & Citations |
|---|---|---|
| **Lenition** | `intervocalic_voicing` (`p,t,k → b,d,ɡ / V_V`), `intervocalic_spirantization` (`b,d,ɡ → v,ð,ɣ / V_V`), `rhotacism` (`s,z → r / V_V`), `debuccalization` (`s → h`), `uvular_velar_shift`, `liquid_shift` (`Vl → Vu`) | Western Romance (Latin → Spanish/French), Insular Celtic / Sindarin, Ancient Greek, Latin rhotacism (Campbell 2013; Kümmel 2007) |
| **Chain Shifts** | `grimms_shift` (`p,t,k → f,θ,x; b,d,ɡ → p,t,k; bʱ,dʱ,ɡʱ → b,d,ɡ`, blocking `/s/`-clusters), `great_vowel_shift` (`iː,uː → ai,au; eː,oː → iː,uː; aː → eː`), `vowel_raising_chain` | Proto-Germanic Grimm's Law; English Great Vowel Shift (Labov 1994) |
| **Assimilation & Coalescence** | `palatalization` (`k,ɡ,t,d,s → t͡ʃ,d͡ʒ,t͡s,d͡z,ʃ / _[i,e,y]`), `i_umlaut` (`a,o,u → æ,ø,y / _C₀[i,j]`), `monophthongization` (`ai→eː, au→oː, oi→ø`), `nasal_vowel_genesis` (`VN → Ṽ`) | Romance & Slavic palatalization, Germanic umlaut, Late Latin, French/Portuguese nasal vowels (Ferguson 1963; Campbell 2013) |
| **Erosion & Neutralization** | `syncope` (internal unstressed vowel deletion obeying Syllable Contact), `apocope` (final short vowel loss), `coda_loss_compensatory` (`VC → Vː`), `vowel_reduction` (`V → ə`), `final_devoicing` | Old French, Old Norse, German/Russian final devoicing (Blevins 2004) |
| **Tonogenesis** | `tonogenesis_voicing_split` (`C[+voi]V → C[-voi]V̀; C[-voi]V → C[-voi]V́`), `tonogenesis_coda_contours` (`VFric → V̂; VStop → V̌`) | Vietnamese, Chinese, Tibetan (Haudricourt 1954; Hombert, Ohala & Ewan 1979) |

### Dynamic Surface Inventory Re-Extraction

After applying the ordered rule chain to the entire lexicon and affix inventory, `_rebuild_phonology_from_surface()` and `_rebuild_phonotactics_from_surface()` **recompute the daughter's live IPA inventory, orthography map, PHOIBLE coherence score, Feature Economy, Vowel Dispersion, and Tone system directly from the surviving surface segments**. Thus:
- Running `i_umlaut` visibly adds front-rounded `/æ, ø, y/` to the daughter's vowel chart,
- Running `grimms_shift` introduces `/f, θ, x/` across the consonant grid,
- Running `tonogenesis_voicing_split` + `tonogenesis_coda_contours` transforms a non-tonal language into a genuine tonal language while neutralizing voiced obstruent onsets!

---

## 3. Morphological Cycle, Grammaticalization & Syntactic Drift

1. **Affix Co-Evolution:** Every surviving case, number, tense, aspect, mood, evidential, person, and derivational affix passes through the *exact same* sound laws as lexical roots, producing genuine cognate paradigms.
2. **Case Erosion & Morphological Drift:** In erosive trajectories (`leniting_romance`, `innovative_analytic`, `tonogenetic_asian`), peripheral cases erode over centuries (e.g., `8 → 6 → 5` cases; Dual `DU` collapses to Singular/Plural). When core case collapses in an SOV/free language, **Greenberg Universal 41** can trigger `SOV → SVO` and `postpositions → prepositions`.
3. **Grammaticalization (Heine & Kuteva 2002):**
   - Distal demonstrative *that* bleaches into a new definite article (Latin *ille* → French *le* / Spanish *el*),
   - Motion/volition verb *want* or *walk* grammaticalizes into a new `FUT` tense marker,
   - In `harmonic_steppe` branches, postpositions (*in, from, with, to*) fuse onto nouns as new agglutinative local case suffixes (`INESS, ABL, INS, ALL`).
4. **Jespersen's Negation Cycle (Jespersen 1917):** Preverbal negation reinforces with a postverbal element (eroded from *one*) into bipartite negation (`ne … pas`), and in a later generation drops the preverbal element to yield postverbal negation!

---

## 4. Frequency-Dependent Lexical Evolution & CLICS³ Semantic Drift

- **Pagel, Atkinson & Meade (2007, *Nature* 449:717–720):** Demonstrated across 87 Indo-European languages that word-use frequency predicts ~50% of the variance in lexical replacement rates. Glossopoeia models turnover probability over $T$ centuries as:
  $$P_{\text{replace}}(r, T) = 1 - \exp\!\left(-\lambda(T) \cdot \left(\frac{\log_{10}(r + 5)}{4.0}\right)^{1.85}\right)$$
  Pronouns, numerals, and core Swadesh words (`rank < 250`) retain ~85–95% cognates over 6–8 centuries, while low-frequency concepts renew actively.
- **CLICS³ Semantic Shifts (François 2008; Rzymski et al. 2020):** Words periodically shift into neighboring CLICS³ colexification meanings (e.g., *forest ↔ mountain*, *good ↔ right*, *give ↔ drink*, *bad ↔ dirty*), creating authentic cross-branch semantic shifts and false friends.

---

## 5. Interactive Phylogenetic Tree & Persistence (`family_tree.py`)

In the **`🌳 Family Tree`** tab of the web app:
- Start a family from any generated language (Year 0 Proto-Language), or load a saved family (`saved_families/neyelic-42/`).
- Click **any node** in the SVG phylogenetic tree (Proto, daughter, granddaughter, or any deeper generation) to inspect its **Historical Chronicle**, open its full **10,000-word Workbench**, prune it, or **Evolve a New Daughter** directly off it (with custom centuries, evolution profile, or hand-picked sound laws).
- Compare **Parallel Sentences**, search **Comparative Cognates** across all 10,000 words, inspect the **Swadesh Lexicostatistical Overlap Matrix**, and save/export complete families (`family.json`, `chronicle.md`, `cognates.csv`).
