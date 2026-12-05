# 02 — Phonotactics, Syllable Structure, Prosody & Morphophonology

**Implementation:** `glossopoeia/phonotactics.py`

---

## 1. Syllable Structure & the Sonority Sequencing Principle

How sounds group into legal syllables is governed cross-linguistically by two landmark frameworks:

1. **Maddieson's Syllable Complexity Typology (WALS Ch. 12A):**
   - **Simple (`(C)V`):** No onset clusters, no codas (or optional single nasal). ~13% of world languages (e.g., Hawaiian, Yoruba).
   - **Moderate (`(C)(G)V(C)`):** Simple onsets or glide/liquid clusters, single codas (often restricted to nasals or sonorants). ~56% of world languages (e.g., Japanese, Mandarin, Finnish, Quenya).
   - **Complex / Very Complex (`(C)(C)V(C)(C)`):** Rising-sonority onset clusters, optional extrametrical `/s/` clusters, and falling-sonority coda clusters. ~31% of world languages (e.g., English, Georgian, Polish).
   - **Inventory-Complexity Correlation (Maddieson 2006):** Languages with small consonant inventories (`<= 14`) strongly favor simple/moderate syllables; large inventories allow greater cluster complexity.

2. **Clements' (1990) Sonority Sequencing Principle (SSP) & Parker (2002):**
   Every consonant in `CONSONANT_DB` carries an empirical sonority score:
   $$\text{Plosives } (1.0\text{–}1.3) < \text{Affricates } (1.5\text{–}1.7) < \text{Fricatives } (2.0\text{–}2.4) < \text{Nasals } (3.0) < \text{Liquids } (4.0\text{–}4.2) < \text{Glides } (5.0) < \text{Vowels } (6.0)$$
   - **Onset Clusters (`C1 C2`):** Must rise in sonority by at least `min_sonority_distance` (2 or 3), excluding homorganic OCP clashes (e.g., labial + `/w/`, palatal + `/j/`, coronal stop + `/l/`), awkward glottal/uvular/pharyngeal cluster onsets, and laryngealized C1 segments. In `sibilant_plus` languages, `/s/` may exceptionally precede voiceless stops (`sp, st, sk`), matching cross-linguistic sibilant extrametricality.
   - **Coda Clusters (`C1 C2`):** Strictly fall in sonority toward the syllable edge — homorganic nasal + stop (`mp, mb, nt, nd, ŋk`), liquid + obstruent/nasal (`rt, rd, rk, lt, ld, lm, ln, rs`), or `/s/` + voiceless stop (`st, sk, sp`).

---

## 2. Syllable Contact Law & Adjacent-Onset OCP

Two additional peer-reviewed constraints turned out to be essential during our iterative phonaesthetic audits to reach published/Tolkien-grade word quality:

1. **Vennemann's (1988) Syllable Contact Law (`_is_euphonious_contact`):**
   Across syllable boundaries (`Coda.Onset`), sonority should fall or remain controlled (e.g., `r.t`, `l.k`, `n.d`, `m.p`, `s.t`), avoiding harsh heterorganic obstruent clashes (`b.v`, `ŋ.x`, `d.k`, `tʃ.ŋ`). When a root or morpheme concatenation produces an illegal contact, Glossopoeia either simplifies the coda or inserts a **vowel-harmonized epenthetic vowel**.

2. **Frisch, Pierrehumbert & Broe's (2004) Similarity Avoidance & OCP (see also Pozdniakov & Segerer 2007):**
   Cross-linguistically, identical or homorganic-same-manner consonants in adjacent syllables (`gV-gV`, `mV-mV`, `sV-ʃV`, `nV-ɲV`) are strongly under-represented in roots (by 50–80% relative to chance). Enforcing probabilistic adjacent-onset OCP inside `generate_root()` eliminated unnatural "stuttering" roots (`gigely`, `mimumo`, `sushuthum`, `kòyāyòm`) while preserving intentional morphological reduplication (`_reduplicate`).

3. **Word-Initial Glottal Stop & Minimal Content-Word Weight:**
   - `/ʔ/` is restricted to crisp intervocalic/medial positions (never ugly word-initial `'inna`).
   - Non-tonal languages enforce a **minimal-word constraint** (McCarthy & Prince 1995): 1-syllable content roots must be heavy (`CVC` or `CVV`, e.g., `rin`, `snef`, `dol`, `kas`), never wispy open light `CV`/`V` syllables (`í`, `yu`), whereas tonal Sinitic-style languages allow crisp tonal `CV` roots (`nǔ`, `mì`, `pí`).

---

## 3. Information-Theoretic Word-Length Calibration (Nettle 1995; Zipf 1949; Piantadosi et al. 2011)

Why do Polynesian languages like Hawaiian have longer words (*mahalo*, *kamaʻāina*) while tonal or cluster-rich languages like Mandarin and English have short 1–2 syllable words? **Information density compensation** (Nettle 1995; Pellegrino, Coupé & Marsico 2011): human languages convey roughly comparable information rates per second by balancing syllable complexity against word length.

Glossopoeia computes the exact **Shannon entropy per syllable** $H_{\text{syl}}$ directly from the language's weighted onset, nucleus, coda, and tone distributions:

$$H_{\text{syl}} = H(\text{Onset}) + H(\text{Nucleus}) + p_{\text{coda}} H(\text{Coda}) + H_2(p_{\text{coda}}) + H(\text{Tone})$$

Then `target_syllables_for_rank(rank, pos)` calibrates root lengths according to **both** Nettle's inverse-entropy trade-off AND **Zipf's Law of Abbreviation / Piantadosi, Tily & Gibson (2011)**:
- **Function words** (`PRON, DET, ADP, CONJ`): 1 light syllable (e.g., `ol`, `so`, `nga`, `i`, `ka`),
- **Swadesh & core basic vocabulary** (`rank <= 450`): 1–2 crisp syllables (2–3 only in small pure-CV languages),
- **General content roots**: $\mathbb{E}[\text{syl}] \approx \frac{18.2}{H_{\text{syl}}} + 0.36 (\log_{10}(\text{rank}) - 2.8)$, capped at 3 syllables for atomic roots so derived/inflected forms remain readable.

Across all 60 benchmarked auto-generated languages, **100%** strictly satisfy Zipf's Law of Abbreviation (mean length rising monotonically from rank 1–100 to rank 5,001–10,000).

---

## 4. Prosody: Stress, Tone & Vowel Harmony

- **Stress Typology (Goedemans & van der Hulst, WALS Ch. 14A–16A):** Supports fixed `initial`, `penultimate`, `ultimate`, `antepenultimate`, `second`, Latin/Arabic-style `weight_sensitive` (heavy `CVC`/`CVV` syllables attract stress), and `none` (for contour-tone languages). Marked with IPA `ˈ` on the primary stressed syllable.
- **Tone Typology (Maddieson, WALS Ch. 13A; Yip 2002):** Conditioned on syllable complexity (simple CV(N) syllables have significantly higher tone probability, matching WALS `13A|12A`): `none`, `two_level` (H/L), `three_level` (H/M/L), `contour` (H/L/Rising/Falling), and `pitch_accent`.
- **Vowel Harmony (van der Hulst & van de Weijer 1995; Rose & Walker 2011):**
  - `front_back` (Uralic/Turkic/Quenya style, with transparent neutral `/i/` when no central/back unrounded counterpart exists!),
  - `rounding` (labial harmony),
  - `atr` (West/East African `±ATR` tongue-root harmony),
  - `height` (Bantu/Romance metaphony-like height harmony).
  Harmony spreads progressively from root to suffix inside `join_morphemes()`, while compounds preserve each constituent root's native harmonic domain (just as in Finnish and Turkish).

---

## 5. Morphophonological Sandhi (`join_morphemes` & `apply_phonological_rules`)

Whenever morphemes concatenate (derivation, declension, conjugation, or compounding), Glossopoeia applies active phonological processes so words feel organically fused rather than mechanically glued:

- **Hiatus Resolution:** Identical vowels coalesce/lengthen; distinct vowels resolve via `glide_epenthesis` (`j`/`w`), `vowel_elision`, `coalescence` into an existing diphthong, or `allow` (still preventing ugly triple-vowel sequences).
- **Nasal Place Assimilation:** `/n/ → [m]` before labials, `[ŋ]` before velars (e.g., Neyeli `sewe-im-re → sewinre`, `seyem-li → seyenli`).
- **Voicing Assimilation:** Adjacent obstruents assimilate in voicing.
- **Palatalization:** Velars/coronals palatalize before high front vowels (`/i, y/`) when palatal counterparts exist in the inventory.
- **Intervocalic Lenition:** Plain stops weaken between vowels (`p→v/b`, `t→ð/d`, `k→ɣ/ɡ`, creating Insular Celtic / Sindarin-like softness).
- **Final Obstruent Devoicing:** Word-final voiced obstruents devoice (German/Russian/Dutch style).
- **Unstressed Syncope:** Compresses overly long 4+ syllable derived chains when the resulting medial contact is legal.
