# 05 — Syntax & Word-Order Typology

**Implementation:** `glossopoeia/syntax.py` · **Empirical Priors:** `data/compiled/wals_priors.json` (compiled from WALS Online CLDF)

---

## 1. Greenberg (1963), Dryer (1992) & Empirical WALS Conditioning

Syntactic word-order features across human languages do not vary independently — yet neither are they rigidly locked into two monolithic templates. **Joseph Greenberg (1963)** discovered 45 cross-linguistic implicational universals, and **Matthew Dryer (1992)** empirically tested them across a genealogically balanced sample of **625 languages**, demonstrating **Branching Direction Theory**:

- **Strong OV / VO Correlations (Dryer 1992; Hawkins 2004):**
  - **Adpositions (WALS 85A | 83A):** OV languages overwhelmingly use **postpositions** (~94.8% in WALS, e.g., Japanese, Turkish, Hindi, Basque); VO languages overwhelmingly use **prepositions** (~87.3%, e.g., English, Spanish, Arabic, Welsh).
  - **Genitive-Noun (WALS 86A | 83A):** OV strongly correlates with `GN` (*king's sword*), VO with `NG` (*sword of the king*).
  - **Auxiliary-Verb (Greenberg Universal 16):** OV strongly correlates with `VAux`, VO with `AuxV`.
  - **Relative Clause-Noun (WALS 90A | 83A):** VO strongly prefers `NRel` (~90%); OV splits between `RelN` and `NRel`.
  - **Affixation (WALS 26A | 83A):** OV languages strongly prefer suffixing.
- **Weak / Independent Noun-Phrase Modifiers (Dryer 1992's Crucial Correction!):**
  - Contrary to earlier assumptions, **Adjective-Noun (87A)**, **Demonstrative-Noun (88A)**, and **Numeral-Noun (89A)** do *not* strictly track OV vs. VO! (For example, Basque and Persian are OV yet Noun-Adjective; English and Mandarin are VO yet Adjective-Noun!)
  - By sampling directly from our compiled WALS empirical conditional tables (`data/compiled/wals_priors.json`), Glossopoeia automatically generates realistic harmonic languages *and* authentic attested disharmonies — while allowing the user to pin any single parameter manually.

---

## 2. Full Clause & Phrase Variation Space

### 2.1 Constituent Word Order (WALS Ch. 81A)

Supports all six transitive permutations plus pragmatic `free` order (paired with overt case/agreement per Greenberg Universal 41):

| Order | WALS 81A Share | Glossopoeia Auto Prior | Example Families |
|---|---|---|---|
| `SOV` | 41.0% | 41.0% | Japanese, Turkish, Korean, Hindi, Basque, Latin, Quechua |
| `SVO` | 35.5% | 35.0% | English, Mandarin, Swahili, French, Finnish |
| `free` | 13.7% | 9.5% | Warlpiri, Dyirbal, Latin/Russian (pragmatic) |
| `VSO` | 6.9% | 9.0% | Welsh, Irish, Classical Arabic, Hawaiian, Maori |
| `VOS` | 1.8% | 3.0% | Malagasy, Fijian, Tzotzil |
| `OVS` | 0.8% | 1.5% | Hixkaryana, Urarina |
| `OSV` | 0.3% | 1.0% | Nadëb, Warao |

### 2.2 Clause Operators & Morphosyntactic Mechanisms

- **Adpositions (WALS 85A):** `prepositions` (`Prep + NP`), `postpositions` (`NP + Postp`), `circumpositions` (`Prep + NP + Postp`, like Dutch/Pashto/Kurdish), or `none` (spatial roles carried purely by local case inflection!). When a language has rich local cases (`>= 6` cases), `ClauseRealizer.realize_pp()` automatically expresses *in/on/to/from/with* via native local/instrumental cases (`LOC/INESS/ALL/ELAT/INS`) rather than redundant adpositions.
- **Negation (WALS 112A & 143A):**
  - `preverbal_particle`, `postverbal_particle`,
  - `verbal_affix` (bound negative morpheme attached to verb),
  - `bipartite` (embracing negation like French *ne ... pas* or Afrikaans *nie ... nie*!),
  - `negative_auxiliary` (inflected negative auxiliary taking person/tense, as in Finnish *en/et/ei* and Quenya!).
- **Polar Questions (WALS 116A):** `particle_initial`, `particle_final`, `verbal_affix` (Turkish `-mI` / Finnish `-ko` style), `inversion` (SVO → VSO), or `intonation`.
- **Copula Strategy (WALS 120A):** `overt` copula verb, `zero_present` (zero copula in present tense as in Russian, Arabic, and Hungarian), or `verbalized_adj` (predicate adjectives conjugate directly as stative verbs, as in Korean, Japanese, and Mohawk!).
- **Possession (Nichols 1986; WALS 24A, 59A):** `dependent` (genitive case or linker on possessor), `head` (possessive affix on possessed noun, *book-1SG.POSS*), `double` (both marked, as in Turkish and Hungarian!), or `juxtaposition`, plus optional **alienable vs. inalienable** distinction.
- **Adjective Agreement & Pro-Drop:** Optional adjective concord (`none`, `number`, `gender_number`, `case_number_gender`) and null-subject `pro_drop` conditioned on rich verbal subject agreement.
- **Numeral Base Systems (Comrie, WALS Ch. 131A):**
  - `decimal` (base-10: `eleven = ten+one`, `twenty = two+ten`),
  - `vigesimal` (base-20: `hundred = five+twenty`, as in Basque, Welsh, Mayan, French *quatre-vingts*),
  - `quinary_decimal` (base-5/10: `six = five+one` … `nine = five+four`),
  - `duodecimal` (base-12: atomic 1..12, `twenty = twelve+eight`, as in Plateau Niger-Congo and Tolkien's Quenya!),
  - `senary` (base-6: `seven = six+one`, `twelve = two+six`, as in Ndom / Yam Papuan languages!).

---

## 3. Clause Realizer & Leipzig Interlinear Glossing

`ClauseRealizer` (in `glossopoeia/syntax.py`) renders structured semantic clauses — both the 19 built-in showcase sentences (greetings, transitives, ditransitives, negation, questions, possession, obliques, evidentials, passives/antipassives, relative clauses, proverbs, and a 5-sentence version of the classic IPA benchmark ***The North Wind and the Sun***) and arbitrary sentences from the Web UI's **Interactive Sentence Composer** — outputting four synchronized tiers adhering to the **Leipzig Glossing Rules** (Comrie, Haspelmath & Bickel 2008):

1. **Orthography:** Surface sentence with punctuation and capitalization,
2. **IPA:** Broad/narrow phonemic transcription with stress (`ˈ`) and tone marks,
3. **Morpheme Segmentation:** Underlying morphemes separated by `-` (affixes) and `+` (compounds),
4. **Leipzig Gloss:** Grammatical category labels (`NOM`, `ACC`, `ERG`, `ABS`, `PL`, `PST`, `IPFV`, `1PL.INCL`, `REP`, `NEG`, `Q`…) aligned 1-to-1 with every word.
