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
- **Possession & Alienability (Nichols 1986, 1988; WALS 24A, 59A):** `dependent` (genitive case or linker on possessor), `head` (possessive affix on possessed noun, *book-1SG.POSS*), `double` (both marked, as in Turkish and Hungarian!), or `juxtaposition`, plus active **alienable vs. inalienable** possession (`alienable_distinction`: body parts & kin take tight direct head-marking while alienable nouns like *book/sword* take an overt `POSS.AL` classifier).
- **NP Agreement, Outer-Edge Articles & Contractions (Corbett 2005):** Optional concord (`none`, `number`, `gender_number`, `case_number_gender`) extends across singular & plural adjectives, demonstratives (`this/these`), low numerals (`one/two/three`), and fusional relative pronouns (`REL`), while standalone articles sit at the outer NP edge (`DEF white wolf` or post-NP `wolf white DEF`) and prepositional languages with pre-NP `DEF` fuse **Preposition + Article contractions** (*to+ig → jig*, `TO.DEF`).
- **Pro-Drop:** Null-subject `pro_drop` conditioned on rich verbal subject agreement.
- **Numeral Base Systems (Comrie, WALS Ch. 131A):**
  - `decimal` (base-10: `eleven = ten+one`, `twenty = two+ten`),
  - `vigesimal` (base-20: `hundred = five+twenty`, as in Basque, Welsh, Mayan, French *quatre-vingts*),
  - `quinary_decimal` (base-5/10: `six = five+one` … `nine = five+four`),
  - `duodecimal` (base-12: atomic 1..12, `twenty = twelve+eight`, as in Plateau Niger-Congo and Tolkien's Quenya!),
  - `senary` (base-6: `seven = six+one`, `twelve = two+six`, as in Ndom / Yam Papuan languages!).

---

## 3. Complex Discourse Syntax, Split Ergativity & External Sandhi

Beyond single clauses, Layer 4 models five cross-linguistic discourse & morphosyntactic dimensions (all configurable in `config.yaml` and the Layer 4 sidebar, and auto-conditioned on OV/VO order and morphological typology):

- **Subordination & Clause Chaining (`subordination_strategy`; Cristofaro 2003; Haspelmath 1995; Aikhenvald 2006):**
  - `complementizer` (VO / European / Semitic): overt complementizers & subordinators (`COMP`, `IF`, `BECAUSE`, `WHEN`) with finite verbs.
  - `converb_chaining` (SOV Turkic / Japanese / Quechua): chained non-final verbs take switch-reference converb affixes (`-CVB.SS` same-subject / `-CVB.DS` different-subject) without conjunctions (*"hunter-ERG sword sharp take-CVB.SS wolf strike-PST"*).
  - `nominalized_clause` (Quechua / Turkish / Tibetan): embedded complement clauses nominalize the verb with genitive subject and accusative case (*"wolf-GEN king-ACC see-NMLZ-ACC know-1SG"*).
  - `paratactic_serial` (Isolating / West African / SE Asian / Oceanic): serial verb constructions (*"hunter take sword strike wolf"*) and paratactic complements.
- **Comparative Constructions (`comparative_strategy`; Stassen 1985, WALS Ch. 121A):**
  - `particle_standard`: `Adj-COMP + THAN + Standard` (*"warm-COMP than the wind"*),
  - `locational_ablative`: `Standard-ABL/FROM + Adj` (*"from the wind warm"* — Japanese/Turkish/Latin style),
  - `exceed_verb`: `Subject + Adj + EXCEED + Standard` (*"sun warm surpasses wind"* — West African/SE Asian style).
- **Information Structure (`topic_focus_marking`; Li & Thompson 1976; Lambrecht 1994):** `none`, `topic_particle` (`TOP`, Japanese *wa*-style), `focus_particle` (`FOC`), or `topic_and_focus`, positioned harmonically with OV/VO headedness.
- **Clause-Type Word-Order Variation (`word_order_variation`; Holmberg 2015; Vikner 1995; Dryer WALS 81B):** Languages need not be frozen into a single rigid word order across every clause type:
  - `none` (~60% of `auto` languages): uniform order across main and subordinate clauses.
  - `v2_subordinate_sov` (**Dutch / German Asymmetric V2**): Main clauses place the finite verb in **Position 2** (`S V O`, `Adv V S O`, and `[If/Because-Clause], V S O`), polar questions invert to `V S O`, while embedded subordinate clauses shift the finite verb to **clause-final `SOV`** (`COMP S O V`, `IF S V`, `...adj cop`, `...NEG V`).
  - `v2_symmetric` (**Icelandic / Yiddish / Kashmiri Symmetric V2**): V2 operates in both main and subordinate clauses.
  - `main_subordinate_split`: Main clauses keep primary order while subordinate clauses shift (`SVO → SOV` West Germanic/Kru style, `VSO/VOS → SVO` Breton/Welsh/Arabic `anna`-clause style, or `SOV → SVO` extraposition as in Hindi/Persian/Turkish *ki*-clauses).
  - `topic_focus_fronting`: Pragmatic fronting of focused/topicalized constituents (`OSV` / `Adv-V-S-O` / flexible `free` order alternations as in Hungarian, Russian, and Finnish).
- **Split Ergativity (`split_ergativity`; Silverstein 1976; Dixon 1994):** In `ergative_absolutive` languages, supports **Animacy/Pronoun Split** (`pronoun_split`: 1st/2nd person pronouns align NOM–ACC while 3rd-person nouns align ERG–ABS, like Dyirbal) and **Tense/Aspect Split** (`tense_aspect_split`: Past/Perfective aligns ERG–ABS while Non-Past/Imperfective aligns NOM–ACC, like Hindi-Urdu and Georgian).
- **External Sandhi (`external_sandhi`; Kaisse 1985):** Cross-word phonological alternations across tight phrase boundaries: `initial_mutation` (Celtic/Sindarin soft lenition after `DEF`/prepositions), `vowel_elision` (French/Greek *l'étoile* contraction), and `voicing_assimilation` (Sanskrit/Slavic obstruent voicing across word seams).

---

## 4. Clause Realizer, Passage Translator & Leipzig Interlinear Glossing

`ClauseRealizer` (in `glossopoeia/syntax.py`) and `PassageTranslator` (in `glossopoeia/translator.py`) render:
- **24 built-in showcase sentences** (greetings, transitives, ditransitives, negation, questions, possession, obliques, evidentials, passives/antipassives, relative clauses, proverbs, the 5-sentence IPA benchmark ***The North Wind and the Sun***, plus Comparatives, Complement Clauses, Conditionals, Clause Chaining/Serial Verbs, and Contrastive Topic/Focus),
- Arbitrary single clauses from the **Interactive Sentence Composer**, and
- Arbitrary multi-sentence English lore, oaths, and dialogue from the **English → Conlang Passage Translator** (`POST /api/lang/{id}/translate`),

outputting four synchronized tiers adhering to the **Leipzig Glossing Rules** (Comrie, Haspelmath & Bickel 2008):

1. **Orthography:** Surface sentence with external sandhi, punctuation, and capitalization,
2. **IPA:** Broad/narrow phonemic transcription with stress (`ˈ`) and tone marks,
3. **Morpheme Segmentation:** Underlying morphemes separated by `-` (affixes), `~` (stem mutations), and `+` (compounds),
4. **Leipzig Gloss:** Grammatical category labels (`NOM`, `ACC`, `ERG`, `ABS`, `PL`, `PST`, `CVB.SS`, `CVB.DS`, `NMLZ`, `COMP`, `EXCEED`, `TOP`, `FOC`, `REP`, `NEG`, `Q`…) aligned 1-to-1 with every word.
