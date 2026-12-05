# 04 — Declension, Conjugation & Grammatical Categories

**Implementation:** `glossopoeia/morphology.py`, `glossopoeia/syntax.py`

---

## 1. Nominal Declension: Cases, Alignment, Number & Gender

### 1.1 Blake's (2001) Case Hierarchy & Iggesen (WALS Ch. 49A)

Languages do not select grammatical cases randomly from a bag. **Barry Blake (*Case*, 2001)** demonstrated a robust cross-linguistic implicational hierarchy:

$$\text{Core (NOM/ABS)} < \text{Core (ACC/ERG)} < \text{GEN} < \text{DAT} < \text{LOC} < \text{INS} < \text{ABL} < \text{ALL} < \text{COM} < \text{VOC} < \text{Local Grid (INESS, ELAT, ILLAT, TRANSL)}$$

If a language possesses an oblique peripheral case like Instrumental or Ablative, it almost universally possesses the higher core cases. Glossopoeia enforces this hierarchy whenever `case_count` is chosen (`0` through `12`, or explicit `cases: [...]` override), while harmonizing the core cases with the language's **Morphosyntactic Alignment**!

In addition, following **Greenberg's Universal 38**, the unmarked core case (`NOM` or `ABS`) is zero-marked (`Ø`) in agglutinative languages, while fusional languages may have overt portmanteau endings (`NOM.SG`, `ACC.SG`, `NOM.PL`, `ACC.PL`) across 2–3 **declension classes** assigned phonologically by stem shape (just like Latin 1st/2nd/3rd declensions).

### 1.2 Morphosyntactic Alignment (Comrie, WALS Ch. 98A; Dixon 1994)

Glossopoeia supports **five cross-linguistic alignment systems**, applied live in both nominal declension and `ClauseRealizer._core_cases()`:

| Alignment | Intransitive $S$ | Transitive Agent $A$ | Transitive Patient $O$ | Real-World Examples |
|---|---|---|---|---|
| `nominative_accusative` | `NOM` | `NOM` | `ACC` | Latin, Finnish, Japanese, English |
| `ergative_absolutive` | `ABS` | `ERG` | `ABS` | Basque, Georgian, Dyirbal, Inuktitut |
| `tripartite` | `INT` | `ERG` | `ACC` | Nez Perce, Wangkumara |
| `active_stative` (Split-$S$) | `AGT` (volitional) / `PAT` (stative) | `AGT` | `PAT` | Guaraní, Lakhota, Georgian (partial) |
| `direct_inverse` | `DIR` | `DIR` (proximate) | `OBV` (obviative) | Cree, Ojibwe, Algonquian |

### 1.3 Number & Gender / Noun Classes (Corbett 1991, 2000)

- **Number Systems (Corbett 2000):**
  - `none` (general number — Mandarin, Yoruba),
  - `sg_pl` (Singular / Plural),
  - `sg_du_pl` (Singular / Dual / Plural — Arabic, Quenya, Sanskrit, Slovenian),
  - `sg_du_tr_pl` (Singular / Dual / Trial / Plural — Oceanic/Papuan),
  - `singulative_collective` (Singulative / Collective — Celtic, Cushitic, Nilo-Saharan).
  Following **Greenberg's Universal 39**, when both Number and Case are realized agglutinatively on the same side of the stem, Number occurs closer to the stem than Case (`stem-PL-CASE`).
- **Gender & Noun Classes (Corbett 1991; WALS Ch. 30A–32A):**
  - `none`, `masc_fem`, `masc_fem_neut`, `anim_inanim`, `human_anim_inanim`, and `noun_classes_6` (6 Bantu-style semantic prefix classes: `HUM`, `ANIM`, `PLANT`, `TOOL`, `PLACE`, `ABSTR` assigned directly from Open English WordNet semantic domains!).
  - Sex-based genders combine **semantic core assignment** (*queen/mother → F*, *king/father → M*) with **phonological stem-ending assignment** (final open front/central vowels vs. closed/back stems), reproducing Corbett's mixed semantic-formal systems.
- **Definiteness (Dryer, WALS Ch. 37A–38A):** `none`, `def_article`, `def_indef_articles`, and `affixal_def` (bound definite affix like Swedish, Romanian, Bulgarian, and Arabic `al-`).

---

## 2. Verbal Conjugation: Bybee's Relevance Hierarchy & TAME

### 2.1 Bybee's (1985) Semantic Relevance Principle

In her landmark cross-linguistic study *Morphology: A Study of the Relation between Meaning and Form* (1985), **Joan Bybee** proved that verbal inflectional categories order outward from the verb stem in strict accordance with their **semantic relevance** to the lexical meaning of the verb:

$$\text{ROOT} \;-\; \text{VALENCY/VOICE} \;-\; \text{ASPECT} \;-\; \text{TENSE} \;-\; \text{MOOD} \;-\; \text{EVIDENTIALITY} \;-\; \text{PERSON/NUMBER}$$

(Mirrored cleanly for prefixing languages: `PERSON - EVID - MOOD - TENSE - ASPECT - VALENCY - ROOT`.)

`MorphologySystem.inflect_verb()` implements Bybee's exact ordering, guaranteeing that every generated verb form — whether agglutinative, polysynthetic, or fusional — respects cross-linguistic morpheme-order universals.

### 2.2 Verbal Categories Modeled

- **Person Agreement & Clusivity (WALS Ch. 39A, 100A–102A; Filimonova 2005):**
  - `none` (analytic), `subject_only`, or `polypersonal` (both Subject and Object indexed on the verb, typical of head-marking & polysynthetic languages).
  - **Clusivity:** Optional contrast between **1PL Inclusive** (`1PL.INCL`, "we including you") and **1PL Exclusive** (`1PL.EXCL`, "we excluding you"), attested in ~35% of the world's languages.
- **Tense (Dahl 1985; WALS Ch. 66A):**
  - `none` (tenseless / aspect-prominent like Mandarin or Yucatec Maya),
  - `past_nonpast` (`NPST`, `PST` — Finnish, Japanese, English),
  - `future_nonfuture` (`NFUT`, `FUT` — Burmese, Dyirbal),
  - `past_pres_fut` (`PRS`, `PST`, `FUT`),
  - `remoteness_past` (`PRS`, `REC.PST`, `REM.PST`, `FUT` — Bantu, Amazonian, Papuan).
- **Aspect (Dahl 1985; WALS Ch. 65A):** `none`, `pfv_ipfv`, `prog_perf`, `rich_aspect` (`PFV, IPFV, PROG, HAB, PERF`).
- **Mood:** `ind_imp`, `ind_imp_sbjv`, `ind_imp_opt_cond`.
- **Evidentiality (Aikhenvald 2004; WALS Ch. 77A–78A):** Grammaticalized encoding of information source:
  - `none`,
  - `direct_indirect` (`DIR` vs. `IND.EV` — Turkish, Bulgarian),
  - `three_way` (`VIS` visual, `INFR` inferred, `REP` reported — Quechua, Aymara),
  - `four_way` (`VIS`, `NVIS` non-visual sensory, `INFR`, `REP` — Tariana, Tuyuca).
- **Voice & Valency:** `active_only`, `passive`, `antipassive` (strongly correlated with ergative-absolutive alignment!), `passive_causative`, `rich_valency` (`PASS, ANTIP, CAUS, REFL, APPL`).
- **Frequency-Driven Suppletion / Irregularity (Bybee 1985):** In fusional/naturalistic languages (`irregular_core_verbs: true`), the six highest-frequency core verbs (`be, go, come, give, see, do`) develop crisp monosyllabic suppletive past/future stems — reproducing the universal cross-linguistic concentration of irregularity in ultra-high-frequency verbs.

---

## 3. Beyond Pure Agglutination: Existing-Syllable Variation & Compact Inflection

Real natural languages rarely inflect exclusively by stacking full `CV`/`CVC` syllables onto an invariant stem. Following **Bickel & Nichols (2005, 2007; WALS Ch. 20A–21A)**, **Dryer (WALS Ch. 33A)**, **Aronoff (1994)**, **Stump (2001)**, **Haspelmath & Sims (2010)**, and **Zipf (1949) / Piantadosi et al. (2011)**, Glossopoeia blends suffixing/prefixing with **existing-syllable stem modifications** controlled directly in `config.yaml` and the HTML configurator:

### 3.1 Configurable Inflection Controls (`morphology.*`)

- **`inflection_strategy`:**
  - `stem_replacing`: Inflectional endings replace stem-final thematic vowels or tuck into open codas so word length stays constant (Latin, Spanish, Russian, Quenya).
  - `mixed_fusional`: Balanced Indo-European blend of thematic-vowel suffixes, single-consonant codas, ablaut/umlaut, and subtractive cells.
  - `internal_mutation`: Heavy internal syllable variation (Insular Celtic/Sindarin i-affection & initial lenition, Semitic broken plurals & vocalic transfixes) paired with light suffixes.
  - `suprasegmental`: Tone contour and vowel-length alternations on existing syllables (Dinka, Nuer, Mixtec, Estonian quantity grades).
  - `compact_affixal`: Tight Zipf-economical concatenative suffixes (`-C`, `-V`, `-VC`, `-CV`) with optional gradation/ablaut, avoiding bloated multi-syllable trains.
  - `analytic`: Free particles for isolating languages.
- **`stem_modification_rate` (`0.0` – `1.0` or `"auto"`):** Continuously dials the balance between pure traditional affixing (`0.0` = zero internal stem mutations) and heavy existing-syllable variation (`0.75+`).
- **`stem_mutations` (`list[str]` or `"auto"`):** Explicit subset of the nine cross-linguistic mechanisms below.

### 3.2 Nine Real-World Stem-Modifying & Sub-Syllabic Mechanisms

| Mechanism Key | Linguistic Process | Real-World & Literary Models | Leipzig Glossing |
|---|---|---|---|
| `thematic_replacement` | Vowel-initial endings (`-i, -us, -en`) replace stem-final open vowels (`peye → peyil`), and single coda consonants (`-s, -n, -r, -m`) tuck into open final syllables (`dala → dalam`) with **zero added syllables**. | Latin (*rosa / rosīs*), Russian (*kníga / knígi*), Spanish, Quenya | `pey-il`, `dala-m` |
| `ablaut` | Root-vowel grade shifts (Grades 1–3) encode Past, Future, or Passive directly on the primary root syllable (`leran → laran / liran / luran`; `raum → roim / reim / raim`). | PIE *e/o/Ø*, English (*sing/sang/sung*), German, Ancient Greek | `speak\PST-1SG` |
| `umlaut` | Regressive vowel fronting / i-affection marks plural or oblique forms on existing syllables (`seire → seiri`, `udhomol → udhømøl`, `aran → erain`). | German (*Gast/Gäste*), Old Norse (*land/lönd*), Sindarin (*aran/erain*) | `wolf\NOM.PL` |
| `consonant_gradation` | Medial onset or final coda consonants weaken, palatalize, or fortite across cases (`dala → dalyom`, `dhut → dhuduch`). | Finnish (*kukka/kukan*, *sota/sodan*), Estonian, Sámi, Irish | `star\GEN` |
| `initial_mutation` | Word-initial consonants lenite or nasalize in grammatical roles (`seire → heire`, `nom → lom`, `lara → rara`). | Welsh, Irish, Breton, Sindarin (*pen→ben*, *calen→galen*) | `wolf\ACC.SG` |
| `vowel_length_shift` | Quantity grades lengthen or shorten an existing stem vowel (`dala → dāla`, `kuyan → kūyan`). | Estonian 3-way quantity, Dinka (*lèc/lèec*) | `star\DU`, `speak\FUT` |
| `tone_shift` | Pitch/tone contour shifts on existing syllables with zero added segments. | Mixtec, Zapotec, Igbo, Nuer | `star\PL` |
| `subtractive` | Final unstressed vowel or coda drops, making the inflected form *shorter* than the citation stem (`peye → pey`, `tilma → tilm`). | Russian gen.pl (*kníga → kníg*, *kárta → kart*), French, Murle | `river\GEN.PL` |
| `broken_plural` | Triconsonantal roots re-interleave into new vocalic patterns (`ġikna → ġakāni / ġukūni`; `dakath → dakuth / dukith`). | Classical Arabic (*kitāb/kutub*, *kataba/kutiba*), Ge'ez, Khuzdul | `star\PL`, `speak\PASS` |

In accordance with **Leipzig Glossing Rule 4D** (Comrie, Haspelmath & Bickel 2008), non-linear stem alternations are glossed with a backslash (`speak\PST-1SG`, `wolf\NOM.PL`) while concatenative endings use hyphens (`star-PL`). During **Layer 6 diachronic evolution**, sound laws can naturally phonologize new internal mutations — e.g., final coda loss with compensatory lengthening converts a `-C` suffix into `vowel_length_shift`, and `i_umlaut` + `apocope` morphologizes `umlaut` plurals (Campbell 2013)!
