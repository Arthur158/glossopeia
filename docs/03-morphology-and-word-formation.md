# 03 — Morphology & Word-Formation Typology

**Implementation:** `glossopoeia/morphology.py`, `glossopoeia/lexicon.py`

---

## 1. Deconstructing Morphological Typology (Bickel & Nichols 2005, 2007)

Following **Bickel & Nichols (2005, 2007)** and **WALS Ch. 20–26** (see also Haspelmath & Sims 2010), Glossopoeia does not treat morphology as a single crude label. Instead, it models five interacting dimensions:

1. **Macro-Type (`morph_type`):**
   - **`isolating` (Analytic):** Minimal bound inflection; free tense/aspect/plural particles; lexicon expands through **compounding**, **CLICS³ colexification**, **zero-conversion**, **analytic semi-compounds** (Mandarin/Vietnamese style: *teach+person = teacher*, *bake+place = bakery*, *cut+tool = knife*), and novel root coinage.
   - **`agglutinative`:** Transparent, segmentable 1-to-1 concatenative morphemes (e.g., `stem-PL-CASE`, `stem-VAL-ASP-TNS-PERS`), frequently paired with vowel harmony and rich case inventories (Finnish, Turkish, Quechua, Quenya).
   - **`fusional`:** Portmanteau affixes fusing `Case × Number` and `Tense × Person` simultaneously across 2–3 **declension & conjugation classes**, plus high-frequency irregular verbs (Latin, Russian, Sanskrit, Sindarin).
   - **`polysynthetic`:** High verbal synthesis with head-marking **polypersonal agreement** (both Subject and Object indexed directly on the verb), rich valency/evidentiality, and strong nominalization/compounding (Mohawk, Inuktitut, Basque).
   - **`templatic` (Nonconcatenative):** Semitic/Khuzdul-style root-and-pattern morphology (McCarthy 1981), where every semantic root is a **triconsonantal skeleton** (`C1-C2-C3` obeying McCarthy's root-initial OCP `C1 ≠ C2`) interleaved into distinct vocalic/affixal templates!
2. **Affix Position (`affix_position`, WALS Ch. 26A):** Conditioned on OV vs. VO word order (Dryer 2013): OV languages overwhelmingly favor suffixing (`~88%`), whereas VSO/VOS languages exhibit strong prefixing/mixed rates.
3. **Locus of Marking (`locus_of_marking`, Nichols 1986; WALS Ch. 23A–25A):** `dependent` (case on nouns, genitive on possessors), `head` (verb cross-referencing, possessed noun marking), `double`, or `zero`.
4. **Fusion Degree (`fusion_degree`, WALS Ch. 20A–21A):** `analytic`, `concatenative`, `fusional_portmanteau`, or `nonlinear_templatic`.
5. **Word-Formation Strategy Mix (`wf_weights`):** Configurable relative weights for `derivation`, `compounding`, `colexification`, `reduplication`, and `conversion`, auto-calibrated to the morphological type.

---

## 2. Twenty-One Semantic Derivational Operators (Štekauer et al. 2012; OEWN)

Drawing from **Štekauer, Valera & Körtvélyessy (2012)** (*Word-Formation in the World's Languages*) and **Open English WordNet 2025 morphosemantic links** (Fellbaum, Osherson & Clark 2009), Layer 3 generates a complete inventory of 21 distinct semantic derivational operators — ensuring that `-er` (`agent`), `-ee` (`undergoer`), tools (`instrument`), places (`location`), abstract nouns (`quality`), and privatives (`un-/-less`) are systematically distinguished:

| Operator Key | Leipzig Gloss | Semantic Function | Example Role |
|---|---|---|---|
| `agent` | `AGT` | Performer of verb (*-er / -or*) | *teach → teacher*, *build → builder* |
| `undergoer` | `PAT` | Recipient/target of verb (*-ee*) | *employ → employee*, *train → trainee* |
| `instrument` | `INS.N` | Tool or means (*cutter, ruler*) | *cut → knife/cutter* |
| `location` | `LOC.N` | Associated place or realm (*-ery / -dom*) | *bake → bakery*, *king → kingdom* |
| `result` | `RES` | Concrete outcome/product | *create → creation*, *paint → painting* |
| `action` | `NMLZ` | Event/process nominalization (*-tion / -ment*) | *employ → employment*, *arrive → arrival* |
| `quality` | `QUAL` | Abstract noun from adjective (*-ness / -ity*) | *happy → happiness*, *wise → wisdom* |
| `state` | `STAT` | Office, condition, or stage (*-hood / -ship*) | *friend → friendship* |
| `pertainym` | `REL` | Relational adjective (*-al / -ic*) | *sun → solar*, *king → royal* |
| `characterized_by` | `PROP` | Possessing quality (*-ful / -y*) | *power → powerful*, *cloud → cloudy* |
| `privative` | `PRIV` | Absence or negation (*un- / -less*) | *happy → unhappy*, *end → endless* |
| `causative` | `CAUS` | Cause to become (*-ize / -en*) | *wide → widen*, *learn → teach* |
| `verbalize` | `VBLZ` | Noun → Verb derivation | *hammer (N) → hammer (V)* |
| `potential` | `POT` | Capable of being verbed (*-able*) | *break → breakable* |
| `result_adj` | `RES.ADJ` | Participial / resultative adjective | *break → broken* |
| `diminutive` | `DIM` | Small or endearing (*-let / -ling*) | *book → booklet* |
| `collective` | `COLL` | Group or set (*tree → grove*) | *leaf → foliage* |
| `adverbial` | `ADVZ` | Manner adverb (*-ly*) | *quick → quickly*, *silent → silently* |
| `iterative` | `ITER` | Repeated action (*re-*) | *build → rebuild* |
| `part_of` | `PART` | Meronymic component | *hand → finger* |
| `material` | `MAT` | Made-of / substance link | *wood → wooden* |

### Anti-Repetition Allomorphy

A major aesthetic pitfall in generated lexicons is stamping the exact same affix string onto hundreds of words. Real natural languages distribute major derivations across phonologically or lexically conditioned **allomorphs** (e.g., English `-er`/`-or`/`-ist`, `-ness`/`-ity`, Turkish `-lAr`/`-lEr` via vowel harmony). Glossopoeia:
- Assigns **two competing allomorphs** to the six highest-frequency operators (`agent`, `action`, `quality`, `pertainym`, `characterized_by`, `instrument`) conditioned partly on stem-final syllable shape (open vs. closed),
- Applies **progressive vowel harmony** and **boundary sandhi** to every attached affix so stems and affixes blend smoothly.

---

## 3. Nonconcatenative Templatic Morphology (McCarthy 1981)

When `morph_type == "templatic"`, Layer 3 constructs 20 vocalic/affixal templates mapped to the language's actual vowels and prefix consonants (modeled on Semitic *binyanim* and nominal patterns):

- **Verb:** `C1aC2aC3` (*teach* = `bahaḥ`)
- **Agent (`AGT`):** `C1āC2iC3` (*teacher* = `bāhiḥ`)
- **Undergoer (`PAT`):** `maC1C2ūC3` (*employee* = `mastūq` from `zataq`)
- **Instrument (`INS.N`):** `miC1C2āC3`
- **Location (`LOC.N`):** `maC1C2aC3`
- **Action (`NMLZ`):** `taC1C2īC3`
- **Quality (`QUAL`):** `C1uC2ūC3` (*happiness* = `vungūs` from *happy* `vangīs`)
- **Privative (`PRIV`):** `muC1C2iC3` (*unhappy* = `muvngis`)
- **Iterative (`ITER`):** `C1aC2C2aC3` (geminated medial radical $C_2$!)

---

## 4. Compounding, Reduplication & Isolating Analytic Compounds

- **Compounding Headedness:** Follows the language's syntactic headedness (`Modifier + Head` when `GN`/`OV`, like English/German/Japanese/Finnish; `Head + Modifier` when `NG`/`VO`, like Welsh/Vietnamese/Romance). Long compounds undergo **natural stem clipping** (trimming multi-syllable first stems at compound seams so compounds stay crisp and under 4 syllables).
- **Isolating Analytic Semi-Compounding:** In `isolating` languages, morphosemantic relations like `agent`, `instrument`, `location`, and `diminutive` are realized via transparent lexical compounding (`verb + person`, `verb + tool`, `verb + place`, `noun + child`) rather than bound suffixes — mirroring Mandarin (*jiào-shī* "teach-master"), Thai, and Vietnamese!
- **Reduplication (Rubino, WALS Ch. 27):** Supports full reduplication (in isolating/Oceanic languages) and partial initial-`CV` reduplication for iteratives, collectives, diminutives, and semantic extensions.
