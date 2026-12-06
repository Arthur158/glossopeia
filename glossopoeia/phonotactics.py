"""Layer 2: Phonotactics, Syllable Engine (SSP), Prosody, Vowel Harmony & Morphophonological Sandhi.

Grounded in:
  - Clements (1990) Sonority Sequencing Principle (SSP) & Parker (2002)
  - Maddieson (2013) WALS Ch. 12 Syllable Structure & Ch. 13 Tone
  - Goedemans & van der Hulst (2013) WALS Ch. 14-16 Stress Typology
  - McCarthy (1986) Obligatory Contour Principle (OCP)
  - Nettle (1995), Zipf (1949), Piantadosi, Tily & Gibson (2011) Word-Length & Efficiency Laws
  - van der Hulst & van de Weijer (1995) Vowel Harmony Typology
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from .config import LanguageConfig, PhonotacticsConfig
from .phonology import CONSONANT_DB, VOWEL_DB, Consonant, PhonologySystem, Vowel
from .rng import SeededRNG


@dataclass
class Syllable:
    onset: list[str]
    nucleus: str            # base vowel, long vowel, nasal vowel, or diphthong
    coda: list[str]
    tone: str = ""          # "", "H", "L", "M", "R", "F"

    def is_heavy(self) -> bool:
        return len(self.coda) > 0 or "ː" in self.nucleus or len(self.nucleus) == 2

    def base_vowel(self) -> str:
        s = self.nucleus.replace("ː", "").replace("\u0303", "")
        return s[0] if s else "a"

    def segments(self) -> list[str]:
        return [*self.onset, self.nucleus, *self.coda]

    def copy(self) -> "Syllable":
        return Syllable(list(self.onset), self.nucleus, list(self.coda), self.tone)


# Tone diacritics for readable orthography & IPA
TONE_IPA_MARK = {
    "": "",
    "H": "\u0301",   # combining acute á
    "L": "\u0300",   # combining grave à
    "M": "\u0304",   # combining macron ā
    "R": "\u030c",   # combining caron ǎ
    "F": "\u0302",   # combining circumflex â
}

TONE_ORTHO_MAP = {
    "H": {"a": "á", "e": "é", "i": "í", "o": "ó", "u": "ú", "y": "ý"},
    "L": {"a": "à", "e": "è", "i": "ì", "o": "ò", "u": "ù"},
    "M": {"a": "ā", "e": "ē", "i": "ī", "o": "ō", "u": "ū"},
    "R": {"a": "ǎ", "e": "ě", "i": "ǐ", "o": "ǒ", "u": "ǔ"},
    "F": {"a": "â", "e": "ê", "i": "î", "o": "ô", "u": "û"},
}


def _is_euphonious_contact(c1_ipa: str, c2_ipa: str) -> bool:
    """
    Cross-linguistic Syllable Contact Law (Vennemann 1988; Murray & Vennemann 1983):
    Sonority should fall or stay flat across a syllable boundary (coda -> next onset),
    avoiding awkward obstruent pileups (like bv, ŋx, mv, dk, tʃŋ).
    """
    c1 = CONSONANT_DB.get(c1_ipa)
    c2 = CONSONANT_DB.get(c2_ipa)
    if not c1 or not c2:
        return True
    if c1.ipa == c2.ipa or c1.ipa in ("ʔ", "ħ", "ʕ") or c2.ipa in ("ʔ", "ħ", "ʕ"):
        return False
    # Never stack ejectives/aspirates/secondary articulations after codas
    if c1.laryngeal != "plain" or c2.laryngeal in ("ejective", "breathy") or c1.secondary != "none":
        return False
    # Liquid + almost any plain consonant (rt, rd, rk, rg, rm, rn, rs, rv, lt, ld, lk, lm, ln, ls...)
    if c1.manner in ("lateral", "trill", "tap") and c2.manner in ("plosive", "fricative", "nasal", "affricate"):
        return True
    # Nasal + homorganic stop/affricate/fricative (mp, mb, nt, nd, ŋk, ŋg, nk, ng, ns, nz, mf...)
    if c1.manner == "nasal":
        if c1.ipa == "n" and c2.place in ("alveolar", "dental", "postalveolar", "velar", "uvular"):
            if c2.place in ("velar", "uvular"):
                return c2.manner in ("plosive", "fricative")
            return True
        if c1.ipa == "m" and c2.place in ("bilabial", "labiodental") and c2.manner == "plosive":
            return True
        if c1.ipa == "ŋ" and c2.place == "velar" and c2.manner == "plosive":
            return True
        if c2.manner in ("lateral", "trill", "tap"):
            return c1.ipa in ("m", "n")
        return False
    # Sibilant /s, ʃ/ + voiceless stop or nasal/liquid (st, sp, sk, sm, sn, sl, št)
    if c1.ipa in ("s", "ʃ") and c2.manner in ("plosive", "nasal", "lateral") and not (c2.manner == "plosive" and c2.voiced):
        return True
    # Voiceless plain stop + liquid or /s/ (tr, kr, pr, pl, kl, ks)
    if c1.manner == "plosive" and not c1.voiced and (c2.manner in ("lateral", "trill", "tap") or c2.ipa == "s"):
        return True
    return False


# ---------------------------------------------------------------------------
# True Surface Allophony Library: Underlying /Phoneme/ -> Surface [Allophone]
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AllophonicRule:
    id: str
    name: str
    notation: str          # Formal rule notation, e.g. "/p, t, k/ → [pʰ, tʰ, kʰ] / #_V"
    environment: str       # Plain-English description
    parallels: str         # Real-world attested parallels
    cross_word: bool = False  # Fires across word boundaries in connected speech


ALLOPHONIC_RULE_CATALOG: dict[str, AllophonicRule] = {
    "initial_aspiration": AllophonicRule(
        id="initial_aspiration",
        name="Word-Initial & Stressed Aspiration",
        notation="/p, t, k/ → [pʰ, tʰ, kʰ] / {#_, ˈ_}V",
        environment="Voiceless stops are strongly aspirated in word-initial or stressed-syllable onsets (unless preceded by /s, ʃ/).",
        parallels="English, German, Irish, Danish",
        cross_word=False,
    ),
    "intervocalic_flapping": AllophonicRule(
        id="intervocalic_flapping",
        name="Intervocalic Alveolar Flapping",
        notation="/t, d/ → [ɾ] / V _ V[-stress]",
        environment="Alveolar stops /t, d/ soften to a quick tap [ɾ] between vowels in unstressed syllables.",
        parallels="North American & Australian English, Ulster English",
        cross_word=True,
    ),
    "intervocalic_spirantization": AllophonicRule(
        id="intervocalic_spirantization",
        name="Intervocalic Voiced Stop Spirantization",
        notation="/b, d, ɡ/ → [β, ð, ɣ] / V _ V",
        environment="Voiced stops /b, d, ɡ/ surface as smooth voiced fricatives [β, ð, ɣ] between vowels (including across words).",
        parallels="Spanish, Catalan, Basque, Modern Greek",
        cross_word=True,
    ),
    "intervocalic_voicing": AllophonicRule(
        id="intervocalic_voicing",
        name="Intervocalic Obstruent Voicing",
        notation="/p, t, k, s/ → [b, d, ɡ, z] / V _ V",
        environment="Plain voiceless stops and /s/ passively voice between vowels.",
        parallels="Korean, Ainu, Western Romance lenition",
        cross_word=True,
    ),
    "nasal_place_assimilation": AllophonicRule(
        id="nasal_place_assimilation",
        name="Coda Nasal Place Assimilation",
        notation="/n/ → [m / ŋ / ɲ / ɴ] / _ C[lab / vel / pal / uvul]",
        environment="Syllable-final /n/ assimilates to the place of articulation of a following consonant (even across word boundaries).",
        parallels="Spanish, English, Dutch, Italian, Japanese",
        cross_word=True,
    ),
    "post_nasal_voicing": AllophonicRule(
        id="post_nasal_voicing",
        name="Post-Nasal Stop Voicing",
        notation="/p, t, k/ → [b, d, ɡ] / N _",
        environment="Voiceless stops voice immediately after a nasal coda (m, n, ŋ).",
        parallels="Modern Greek, Japanese, Quechua, Swahili",
        cross_word=True,
    ),
    "velar_palatal_fronting": AllophonicRule(
        id="velar_palatal_fronting",
        name="Velar Fronting (ich-Laut)",
        notation="/k, ɡ, x/ → [c, ɟ, ç] / _ V[+front]",
        environment="Velar consonants advance to palatal [c, ɟ, ç] before front vowels (i, e, y, ø, ɛ, æ).",
        parallels="German, Modern Greek, Turkish, Icelandic",
        cross_word=False,
    ),
    "alveolar_palatalization": AllophonicRule(
        id="alveolar_palatalization",
        name="Alveolar Palatalization before High Front Vowels",
        notation="/t, d, s, z, n, l/ → [t͡ɕ, d͡ʑ, ɕ, ʒ, ɲ, ʎ] / _ {i, j, y}",
        environment="Coronal consonants palatalize before high front vowels /i, y/ or glide /j/.",
        parallels="Japanese, Korean, Polish, Brazilian Portuguese",
        cross_word=False,
    ),
    "dark_l_coda": AllophonicRule(
        id="dark_l_coda",
        name="Coda Dark-L Velarization",
        notation="/l/ → [ɫ] / _ {C, #}",
        environment="Clear lateral /l/ velarizes to dark [ɫ] in syllable codas and word-finally.",
        parallels="English, Dutch, Catalan, Portuguese, Russian",
        cross_word=False,
    ),
    "coda_s_aspiration": AllophonicRule(
        id="coda_s_aspiration",
        name="Coda /s/ Debuccalization",
        notation="/s/ → [h] / _ {C, #}",
        environment="Syllable-final /s/ weakens to breathy [h] before consonants and at word end.",
        parallels="Andalusian & Caribbean Spanish, Ancient Greek",
        cross_word=False,
    ),
    "coda_r_vocalization": AllophonicRule(
        id="coda_r_vocalization",
        name="Coda Rhotic Vocalization",
        notation="/r, ɾ/ → [ɐ] / V _ {C, #}",
        environment="Syllable-final rhotics vocalize into a low-central offglide [ɐ] after vowels.",
        parallels="German, Danish, Non-Rhotic English",
        cross_word=False,
    ),
    "word_final_devoicing": AllophonicRule(
        id="word_final_devoicing",
        name="Word-Final Obstruent Devoicing",
        notation="/b, d, ɡ, v, z, ʒ/ → [p, t, k, f, s, ʃ] / _#",
        environment="Underlyingly voiced obstruents devoice at the end of a word (reappearing voiced before vowel-initial suffixes).",
        parallels="Dutch, German, Russian, Polish, Turkish",
        cross_word=False,
    ),
    "unreleased_final_stops": AllophonicRule(
        id="unreleased_final_stops",
        name="Unreleased Word-Final Stops",
        notation="/p, t, k/ → [p̚, t̚, k̚] / _#",
        environment="Word-final voiceless stops are held without audible burst release.",
        parallels="Korean, Cantonese, Thai, Vietnamese, English",
        cross_word=False,
    ),
    "regressive_vowel_nasalization": AllophonicRule(
        id="regressive_vowel_nasalization",
        name="Pre-Nasal Vowel Nasalization",
        notation="/V/ → [Ṽ] / _ N$",
        environment="Oral vowels acquire anticipatory nasalization before a tautosyllabic nasal coda.",
        parallels="English, Spanish, Korean, Mandarin",
        cross_word=False,
    ),
    "emphatic_uvular_backing": AllophonicRule(
        id="emphatic_uvular_backing",
        name="Uvular / Pharyngeal Vowel Retraction",
        notation="/i, e, a, u/ → [ɪ, ɛ, ɑ, ɔ] / {q, χ, ʁ, ħ, ʕ, Cˤ}",
        environment="Vowels adjacent to uvular, pharyngeal, or emphatic consonants lower and retract.",
        parallels="Arabic, Berber, Salish, Northwest Caucasian",
        cross_word=False,
    ),
    "unstressed_vowel_reduction": AllophonicRule(
        id="unstressed_vowel_reduction",
        name="Unstressed Vowel Reduction",
        notation="/a, e, o/ → [ə], /i, u/ → [ɪ, ʊ] / V[-stress, -long]",
        environment="Short unstressed vowels in weak syllables centralize toward schwa [ə] or lax [ɪ, ʊ].",
        parallels="English, Dutch, Russian, Catalan, European Portuguese",
        cross_word=False,
    ),
    "high_vowel_devoicing": AllophonicRule(
        id="high_vowel_devoicing",
        name="High-Vowel Devoicing",
        notation="/i, u/ → [i̥, u̥] / C[-voice] _ {C[-voice], #}",
        environment="Short high vowels /i, u/ whisper/devoice between voiceless obstruents or word-finally after a voiceless consonant.",
        parallels="Japanese, Québécois French, Andean Spanish",
        cross_word=False,
    ),
    "open_syllable_lengthening": AllophonicRule(
        id="open_syllable_lengthening",
        name="Stressed Open-Syllable Half-Lengthening",
        notation="/V/ → [Vˑ] / ˈ(C) _ .",
        environment="Stressed vowels in non-final open syllables naturally lengthen slightly.",
        parallels="Italian, Icelandic, German",
        cross_word=False,
    ),
}

_VOICELESS_OBSTRUENTS = {"p", "t", "k", "q", "c", "ʈ", "pʰ", "tʰ", "kʰ", "f", "θ", "s", "ʃ", "ʂ", "ç", "x", "χ", "ħ", "h", "t͡s", "t͡ʃ", "t͡ɕ", "ɕ"}
_DEVOICE_ALLO = {"b": "p", "d": "t", "ɡ": "k", "v": "f", "z": "s", "ʒ": "ʃ", "ð": "θ", "ɣ": "x", "d͡ʒ": "t͡ʃ", "d͡z": "t͡s", "d͡ʑ": "t͡ɕ", "ʑ": "ɕ"}
_POST_NASAL_VOICE = {"p": "b", "t": "d", "k": "ɡ"}
_SPIRANTIZE_MAP = {"b": "β", "d": "ð", "ɡ": "ɣ"}
_IV_VOICE_MAP = {"p": "b", "t": "d", "k": "ɡ", "s": "z"}
_BACK_TRIGGERS = {"q", "χ", "ʁ", "ħ", "ʕ", "tˤ", "dˤ", "sˤ", "qʰ", "qʼ", "qʷ"}


def select_allophonic_rules(
    phonology: PhonologySystem,
    pt: PhonotacticsConfig,
    final_codas: list[list[str]],
    rng: SeededRNG,
) -> list[AllophonicRule]:
    """Select a typologically coherent, contrast-respecting set of active surface allophonic rules."""
    depth = pt.allophony_depth
    if depth == "none":
        return []
    target_n = {"minimal": 2, "moderate": 4, "rich": 6}.get(depth, 4)

    c_set = set(phonology.consonant_ipas)
    v_set = set(phonology.vowel_ipas)
    coda_singles = {c[-1] for c in final_codas if c}
    has_codas = pt.coda_restriction != "none_open" and bool(coda_singles)
    laryn = phonology.resolved_config.laryngeal_series
    aesthetic = phonology.aesthetic_profile

    # Weighted candidate pool (rule_id -> weight) strictly filtered by inventory compatibility
    scored: dict[str, float] = {}

    if "n" in c_set and has_codas:
        scored["nasal_place_assimilation"] = 3.2 if pt.nasal_assimilation else 1.5

    # Only aspirate plain voiceless stops if the language does NOT already have phonemic aspirates!
    if ({"p", "t", "k"} & c_set) and laryn not in ("voiceless_aspirated", "three_way", "four_way_breathy"):
        scored["initial_aspiration"] = 2.6 if pt.stress != "none" else 1.1

    if {"b", "d", "ɡ"} & c_set:
        if any(c in coda_singles for c in ("b", "d", "ɡ", "v", "z", "ʒ", "d͡ʒ")):
            scored["word_final_devoicing"] = 3.8 if pt.final_devoicing else 1.3
        scored["intervocalic_spirantization"] = 2.4 if pt.intervocalic_lenition else 1.1
    elif {"p", "t", "k"} & c_set:
        # Languages without voiced stops often voice plain stops intervocalically or post-nasally (Korean/Ainu!)
        scored["intervocalic_voicing"] = 2.6 if pt.intervocalic_lenition else 1.7

    if {"t", "d"} & c_set and pt.stress != "none":
        scored["intervocalic_flapping"] = 1.6 if pt.intervocalic_lenition else 1.1

    if {"k", "ɡ", "x"} & c_set and ({"i", "e", "y", "ø", "ɛ", "æ"} & v_set):
        scored["velar_palatal_fronting"] = 2.4 if pt.palatalization else 1.3

    if ({"t", "s", "n", "l"} & c_set) and ({"i", "y"} & v_set):
        scored["alveolar_palatalization"] = 2.2 if pt.palatalization else 1.0

    if "l" in c_set and "l" in coda_singles:
        scored["dark_l_coda"] = 2.0

    if {"p", "t", "k"} & coda_singles:
        scored["unreleased_final_stops"] = 1.8

    if ({"m", "n", "ŋ"} & coda_singles) and ({"p", "t", "k"} & c_set):
        scored["post_nasal_voicing"] = 1.4

    if ({"m", "n", "ŋ"} & coda_singles) and not phonology.resolved_config.vowel_nasality:
        scored["regressive_vowel_nasalization"] = 1.7

    if _BACK_TRIGGERS & c_set:
        scored["emphatic_uvular_backing"] = 3.4

    if pt.stress not in ("none",) and pt.tone not in ("contour", "three_level"):
        if aesthetic in ("celtic_fluid", "nordic_crisp", "harsh_guttural") or pt.unstressed_syncope:
            scored["unstressed_vowel_reduction"] = 2.3
        else:
            scored["unstressed_vowel_reduction"] = 0.85

    if ({"i", "u"} & v_set) and (len(_VOICELESS_OBSTRUENTS & c_set) >= 3) and pt.tone in ("none", "pitch_accent"):
        scored["high_vowel_devoicing"] = 1.8 if pt.syllable_complexity == "simple" else 0.9

    if not phonology.resolved_config.vowel_length and pt.stress not in ("none",) and pt.tone == "none":
        scored["open_syllable_lengthening"] = 1.4

    if "s" in coda_singles and "h" in c_set:
        scored["coda_s_aspiration"] = 0.9

    if ({"r", "ɾ"} & coda_singles) and pt.stress != "none":
        scored["coda_r_vocalization"] = 1.2 if aesthetic in ("celtic_fluid", "nordic_crisp") else 0.7

    # Guarantee explicitly enabled morphophonological flags surface as real allophony
    picked_ids: list[str] = []
    if pt.final_devoicing and "word_final_devoicing" in scored:
        picked_ids.append("word_final_devoicing")
    if pt.nasal_assimilation and "nasal_place_assimilation" in scored and len(picked_ids) < target_n:
        picked_ids.append("nasal_place_assimilation")
    if (_BACK_TRIGGERS & c_set) and "emphatic_uvular_backing" in scored and len(picked_ids) < target_n:
        picked_ids.append("emphatic_uvular_backing")

    # Mutually exclusive groups so surface forms stay natural & readable
    iv_group = {"intervocalic_flapping", "intervocalic_spirantization", "intervocalic_voicing"}
    coda_lenite_group = {"coda_s_aspiration", "coda_r_vocalization"}

    remaining = [k for k in scored if k not in picked_ids]
    while remaining and len(picked_ids) < target_n:
        weights = [scored[k] for k in remaining]
        choice = rng.choices(remaining, weights=weights, k=1)[0]
        remaining.remove(choice)
        if choice in iv_group and (iv_group & set(picked_ids)):
            continue
        if choice in coda_lenite_group and (coda_lenite_group & set(picked_ids)):
            continue
        picked_ids.append(choice)

    # Order rules in natural phonological feeding order
    natural_order = [
        "nasal_place_assimilation",
        "post_nasal_voicing",
        "velar_palatal_fronting",
        "alveolar_palatalization",
        "initial_aspiration",
        "intervocalic_spirantization",
        "intervocalic_flapping",
        "intervocalic_voicing",
        "dark_l_coda",
        "coda_s_aspiration",
        "coda_r_vocalization",
        "word_final_devoicing",
        "unreleased_final_stops",
        "emphatic_uvular_backing",
        "regressive_vowel_nasalization",
        "open_syllable_lengthening",
        "unstressed_vowel_reduction",
        "high_vowel_devoicing",
    ]
    ordered = [ALLOPHONIC_RULE_CATALOG[rid] for rid in natural_order if rid in picked_ids]
    return ordered


@dataclass
class PhonotacticSystem:
    phonology: PhonologySystem
    resolved_config: PhonotacticsConfig
    valid_onsets: list[list[str]]
    onset_weights: list[float]
    valid_codas: list[list[str]]
    coda_weights: list[float]
    valid_nuclei: list[str]
    nucleus_weights: list[float]
    tones: list[str]
    tone_weights: list[float]
    bits_per_syllable: float
    epenthetic_vowel: str
    glide_epenthesis_c: str
    signature_noun_endings: list[str]    # Characteristic stem endings for aesthetic unity
    signature_verb_endings: list[str]
    harmony_pairs: dict[str, dict[str, str]]  # feature_val -> {src_v: harmonized_v}
    neutral_vowels: set[str]
    # Positional Phonotactic Asymmetries (word-initial vs medial vs word-final pools)
    initial_onsets: list[list[str]] = field(default_factory=list)
    initial_onset_weights: list[float] = field(default_factory=list)
    medial_onsets: list[list[str]] = field(default_factory=list)
    medial_onset_weights: list[float] = field(default_factory=list)
    medial_codas: list[list[str]] = field(default_factory=list)
    medial_coda_weights: list[float] = field(default_factory=list)
    final_codas: list[list[str]] = field(default_factory=list)
    final_coda_weights: list[float] = field(default_factory=list)
    positional_profile: dict[str, Any] = field(default_factory=dict)
    # True Surface Allophony (/phoneme/ -> [allophone])
    allophonic_rules: list[AllophonicRule] = field(default_factory=list)
    allophony_examples: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    positional_examples: dict[str, list[dict[str, str]]] = field(default_factory=dict)

    def sample_syllable(
        self,
        rng: SeededRNG,
        allow_onsetless: bool = False,
        allow_coda: bool = True,
        force_open: bool = False,
        force_light: bool = False,
        harmony_class: str | None = None,
        prefer_c_set: set[str] | None = None,
        prefer_v_set: set[str] | None = None,
        position: str = "medial",  # "initial" | "medial" | "final" | "mono"
    ) -> Syllable:
        # Position-aware onset pool (word-initial vs medial asymmetry!)
        if position in ("initial", "mono") and self.initial_onsets:
            o_pool, o_w = self.initial_onsets, self.initial_onset_weights
        elif position in ("medial", "final") and self.medial_onsets:
            o_pool, o_w = self.medial_onsets, self.medial_onset_weights
        else:
            o_pool, o_w = self.valid_onsets, self.onset_weights

        # Onset selection
        if allow_onsetless and rng.bernoulli(0.24):
            onset: list[str] = []
        else:
            if prefer_c_set and rng.bernoulli(0.45):
                cands = [
                    (o, w)
                    for o, w in zip(o_pool, o_w)
                    if o and o[0] in prefer_c_set
                ]
                if cands:
                    onset = list(rng.choices([x[0] for x in cands], weights=[x[1] for x in cands], k=1)[0])
                else:
                    onset = list(rng.choices(o_pool, weights=o_w, k=1)[0])
            else:
                onset = list(rng.choices(o_pool, weights=o_w, k=1)[0])

        # Nucleus selection
        nucs = self.valid_nuclei
        nw = self.nucleus_weights
        if force_light:
            filt = [(n, w) for n, w in zip(nucs, nw) if "ː" not in n and len(n) == 1]
            if filt:
                nucs = [x[0] for x in filt]
                nw = [x[1] for x in filt]

        if prefer_v_set and rng.bernoulli(0.55):
            filt = [(n, w) for n, w in zip(nucs, nw) if n.replace("ː", "").replace("\u0303", "")[:1] in prefer_v_set]
            if filt:
                nucs = [x[0] for x in filt]
                nw = [x[1] for x in filt]

        nucleus = rng.choices(nucs, weights=nw, k=1)[0]

        # Apply vowel harmony within root if harmonic language
        if harmony_class and self.resolved_config.vowel_harmony != "none":
            nucleus = self.harmonize_nucleus(nucleus, harmony_class)

        # OCP avoid ji / wu clashes
        if onset:
            bv = nucleus.replace("ː", "").replace("\u0303", "")[:1]
            if (onset[-1] == "j" and bv in ("i", "y", "ɪ")) or (onset[-1] == "w" and bv in ("u", "ʊ", "o")):
                # Swap to a different vowel
                alt = [n for n in nucs if n.replace("ː", "").replace("\u0303", "")[:1] not in ("i", "y", "ɪ", "u", "ʊ")]
                if alt:
                    nucleus = rng.choice(alt)

        # Position-aware coda pool (word-final vs word-medial asymmetry!)
        if position in ("final", "mono") and self.final_codas:
            c_pool, c_w = self.final_codas, self.final_coda_weights
        elif position in ("initial", "medial") and self.medial_codas:
            c_pool, c_w = self.medial_codas, self.medial_coda_weights
        else:
            c_pool, c_w = self.valid_codas, self.coda_weights

        # Coda selection
        coda: list[str] = []
        if allow_coda and not force_open and not force_light and c_pool:
            # Probability of closed syllable depends on syllable complexity & coda restriction
            coda_prob = {
                "none_open": 0.0,
                "nasals_only": 0.34,
                "sonorants_only": 0.42,
                "unrestricted": 0.46,
                "clusters": 0.56,
            }.get(self.resolved_config.coda_restriction, 0.35)
            # Don't overload syllables that already have both complex onset + long vowel/diphthong
            if len(onset) >= 2 and ("ː" in nucleus or len(nucleus) == 2):
                coda_prob *= 0.45
            if rng.bernoulli(coda_prob):
                coda = list(rng.choices(c_pool, weights=c_w, k=1)[0])
                # Avoid identical onset & coda single consonant (OCP/aesthetic anti-stutter like "tat", "kok")
                if len(onset) == 1 and len(coda) == 1 and onset[0] == coda[0] and rng.bernoulli(0.85):
                    coda = []

        tone = ""
        if self.tones:
            tone = rng.choices(self.tones, weights=self.tone_weights, k=1)[0]

        return Syllable(onset=onset, nucleus=nucleus, coda=coda, tone=tone)

    def determine_harmony_class(self, syllables: list[Syllable]) -> str | None:
        vh = self.resolved_config.vowel_harmony
        if vh == "none" or not syllables:
            return None
        # Scan from right to left for the last non-neutral vowel (standard progressive root harmony!)
        for syl in reversed(syllables):
            bv = syl.base_vowel()
            if bv in self.neutral_vowels:
                continue
            v = VOWEL_DB.get(bv)
            if not v:
                continue
            if vh == "front_back":
                return "front" if v.backness == "front" else "back"
            if vh == "rounding":
                return "round" if v.rounded else "unround"
            if vh == "atr":
                return "plus_atr" if v.atr else "minus_atr"
            if vh == "height":
                return "high" if v.height in ("close", "near_close") else "low_mid"
        return None

    def harmonize_nucleus(self, nucleus: str, target_class: str) -> str:
        if not target_class or target_class not in self.harmony_pairs:
            return nucleus
        is_long = "ː" in nucleus
        is_nasal = "\u0303" in nucleus
        raw = nucleus.replace("ː", "").replace("\u0303", "")
        if len(raw) == 2:
            # Diphthong: harmonize first element if possible
            h0 = self.harmony_pairs[target_class].get(raw[0], raw[0])
            cand = h0 + raw[1]
            return cand if cand in self.phonology.diphthongs else nucleus
        mapped = self.harmony_pairs[target_class].get(raw, raw)
        if is_long and (mapped + "ː") in self.phonology.long_vowels:
            return mapped + "ː"
        if is_nasal and (mapped + "\u0303") in self.phonology.nasal_vowels:
            return mapped + "\u0303"
        return mapped

    def generate_root(
        self,
        rng: SeededRNG,
        target_syllables: int,
        is_function_word: bool = False,
        pos: str = "N",
        prefer_c: set[str] | None = None,
        prefer_v: set[str] | None = None,
    ) -> list[Syllable]:
        """Generate a clean, phonaesthetically balanced root word of `target_syllables`."""
        syls: list[Syllable] = []
        h_class: str | None = None
        if self.resolved_config.vowel_harmony != "none":
            h_class = rng.choice(list(self.harmony_pairs.keys())) if self.harmony_pairs else None

        for i in range(target_syllables):
            is_first = i == 0
            is_last = i == target_syllables - 1
            # Never allow bare single-vowel content root!
            allow_onsetless = is_first and (
                is_function_word or (target_syllables >= 2 and rng.bernoulli(0.24))
            )
            # Keep internal syllables slightly lighter so words flow rhythmically!
            force_light = is_function_word or (not is_last and target_syllables >= 3 and rng.bernoulli(0.55))
            allow_coda = (
                not force_light
                and self.resolved_config.coda_restriction != "none_open"
                and (is_last or rng.bernoulli(0.38))
            )

            pos_tag = "mono" if target_syllables == 1 else ("initial" if is_first else ("final" if is_last else "medial"))
            syl = self.sample_syllable(
                rng,
                allow_onsetless=allow_onsetless,
                allow_coda=allow_coda,
                force_light=force_light,
                harmony_class=h_class,
                prefer_c_set=prefer_c if is_first else None,
                prefer_v_set=prefer_v if is_first else None,
                position=pos_tag,
            )

            # Never put glottal stop /ʔ/ word-initially (keep crisp & medial between vowels!)
            if is_first and syl.onset and syl.onset[0] == "ʔ":
                non_glot = [o for o in self.valid_onsets if o and o[0] != "ʔ"]
                if non_glot:
                    syl.onset = list(rng.choice(non_glot))
            # Enforce minimum substance for 1-syllable content words:
            # Must have an onset, and in non-tonal languages must be heavy (CVC or CVV) so nouns aren't wispy "yu"/"gí"!
            if not is_function_word and target_syllables == 1:
                if not syl.onset:
                    non_glot = [o for o in self.valid_onsets if o and o[0] != "ʔ"]
                    if non_glot:
                        syl.onset = list(rng.choice(non_glot))
                if not self.tones and not syl.coda and self.valid_codas:
                    syl.coda = list(rng.choices(self.valid_codas, weights=self.coda_weights, k=1)[0])
                    if len(syl.onset) == 1 and len(syl.coda) == 1 and syl.onset[0] == syl.coda[0]:
                        alt_codas = [c for c in self.valid_codas if c[0] != syl.onset[0]]
                        if alt_codas:
                            syl.coda = list(rng.choice(alt_codas))

            # Syllable Contact Law (Vennemann 1988) & Frisch et al. (2004) OCP Similarity Avoidance
            if syls:
                prev = syls[-1]
                # Ensure clean syllable boundary: simplify any 3-consonant clash
                if prev.coda and len(syl.onset) >= 2:
                    syl.onset = [syl.onset[0]]
                if len(prev.coda) >= 2 and syl.onset:
                    prev.coda = [prev.coda[0]]
                # Adjacent-onset OCP similarity avoidance (Frisch, Pierrehumbert & Broe 2004):
                # Strongly disfavor identical or homorganic-same-manner onsets in consecutive syllables
                # (eliminates stutters like gigely, mimumo, sushuthum, koyayom, ninyingom!)
                if prev.onset and syl.onset:
                    p_c = CONSONANT_DB.get(prev.onset[0])
                    s_c = CONSONANT_DB.get(syl.onset[0])
                    too_similar = (
                        prev.onset[0] == syl.onset[0]
                        or (p_c and s_c and p_c.manner == s_c.manner and (p_c.place == s_c.place or {p_c.place, s_c.place} <= {"alveolar", "postalveolar", "palatal"}))
                    )
                    if too_similar and rng.bernoulli(0.92):
                        for _ in range(8):
                            cand = self.sample_syllable(
                                rng, allow_onsetless=False, allow_coda=allow_coda,
                                force_light=force_light, harmony_class=h_class,
                            )
                            if cand.onset:
                                c_obj = CONSONANT_DB.get(cand.onset[0])
                                if cand.onset[0] != prev.onset[0] and not (p_c and c_obj and p_c.manner == c_obj.manner and p_c.place == c_obj.place):
                                    syl = cand
                                    break
                        if prev.coda and len(syl.onset) >= 2:
                            syl.onset = [syl.onset[0]]
                # Enforce euphonious Syllable Contact Law (drop harsh coda consonant!)
                if prev.coda and syl.onset and not _is_euphonious_contact(prev.coda[-1], syl.onset[0]):
                    prev.coda = []
                # Prevent vowel-heap hiatus (diphthong/long vowel + vowel, or disallowed hiatus)
                if not prev.coda and not syl.onset:
                    syl.onset = [self.glide_epenthesis_c]

            syls.append(syl)

        # Subtle phonaesthetic signature endings for lexical nouns/verbs (creates family feel!)
        if not is_function_word and target_syllables >= 2 and rng.bernoulli(0.28):
            last = syls[-1]
            if pos == "N" and self.signature_noun_endings and not last.coda:
                sig = rng.choice(self.signature_noun_endings)
                if sig in CONSONANT_DB and self.resolved_config.coda_restriction != "none_open":
                    last.coda = [sig]
                elif sig in VOWEL_DB:
                    last.nucleus = self.harmonize_nucleus(sig, h_class) if h_class else sig
            elif pos == "V" and self.signature_verb_endings and not last.coda:
                sig = rng.choice(self.signature_verb_endings)
                if sig in VOWEL_DB:
                    last.nucleus = self.harmonize_nucleus(sig, h_class) if h_class else sig

        # Apply internal sandhi (assimilation/lenition/final devoicing)
        return self.apply_phonological_rules(syls)

    def generate_affix(self, rng: SeededRNG, short: bool = True) -> list[Syllable]:
        """Generate a crisp, natural affix (VC, CV, or V — never bloated 3-syllable monstrosities!)."""
        c_ipas = [c.ipa for c in self.phonology.consonants if c.ipa != "ʔ" and c.laryngeal == "plain" and c.secondary == "none"]
        if not c_ipas:
            c_ipas = self.phonology.consonant_ipas
        cw = [self.phonology.c_weights.get(c, 1.0) for c in c_ipas]
        v_ipas = self.phonology.vowel_ipas
        vw = [self.phonology.v_weights.get(v, 1.0) for v in v_ipas]

        c1 = rng.choices(c_ipas, weights=cw, k=1)[0]
        v1 = rng.choices(v_ipas, weights=vw, k=1)[0]
        tone = rng.choices(self.tones, weights=self.tone_weights, k=1)[0] if self.tones else ""

        if short:
            # Prefer crisp V, CV, or VC (when codas allowed)
            if self.resolved_config.coda_restriction != "none_open" and rng.bernoulli(0.45):
                coda_pool = [c[0] for c in self.valid_codas if len(c) == 1]
                c_end = rng.choice(coda_pool) if coda_pool else c1
                return [Syllable(onset=[], nucleus=v1, coda=[c_end], tone=tone)]
            if rng.bernoulli(0.22):
                return [Syllable(onset=[], nucleus=v1, coda=[], tone=tone)]
            return [Syllable(onset=[c1], nucleus=v1, coda=[], tone=tone)]

        # Slightly fuller derivational affix (CV(C) or VCV)
        if self.resolved_config.coda_restriction != "none_open" and rng.bernoulli(0.50):
            coda_pool = [c[0] for c in self.valid_codas if len(c) == 1]
            c_end = rng.choice(coda_pool) if coda_pool else c1
            if c_end == c1:
                c_end = rng.choice(coda_pool) if coda_pool else c1
            return [Syllable(onset=[c1], nucleus=v1, coda=[c_end] if c_end != c1 else [], tone=tone)]
        return [Syllable(onset=[c1], nucleus=v1, coda=[], tone=tone)]

    def generate_compact_affix(
        self,
        rng: SeededRNG,
        position: str = "suffix",
        allow_coda_c: bool = True,
        prefer_thematic: bool = False,
    ) -> tuple[list[Syllable], str, str]:
        """
        Generate a Zipf-economical, sub-syllabic or thematic-replacing inflectional ending:
          - Single coda consonant `-C` (mode="coda_c", ZERO extra syllables on open stems!)
          - Thematic vowel replacement `-V` or `-VC` (mode="replace_vowel", ZERO extra syllables on open stems!)
          - Crisp single `CV` syllable (mode="concat") when needed or prefixing.
        Returns `(syllables, mode, mutation_param)`.
        """
        c_ipas = [
            c.ipa for c in self.phonology.consonants
            if c.ipa != "ʔ" and c.laryngeal == "plain" and c.secondary == "none"
        ]
        if not c_ipas:
            c_ipas = self.phonology.consonant_ipas
        cw = [self.phonology.c_weights.get(c, 1.0) for c in c_ipas]
        v_ipas = self.phonology.vowel_ipas
        vw = [self.phonology.v_weights.get(v, 1.0) for v in v_ipas]
        tone = rng.choices(self.tones, weights=self.tone_weights, k=1)[0] if self.tones else ""

        coda_pool = [
            c[0] for c in self.valid_codas
            if len(c) == 1 and c[0] != "ʔ"
            and CONSONANT_DB.get(c[0])
            and CONSONANT_DB[c[0]].laryngeal == "plain"
            and CONSONANT_DB[c[0]].secondary == "none"
            and (not self.resolved_config.final_devoicing or not (CONSONANT_DB[c[0]].manner in ("plosive", "fricative") and CONSONANT_DB[c[0]].voiced))
        ]
        if not coda_pool and self.resolved_config.coda_restriction != "none_open":
            coda_pool = [c[0] for c in self.valid_codas if len(c) == 1 and c[0] != "ʔ"]

        # Prefixes can't be coda_c or replace_vowel — keep them crisp V or CV!
        if position == "prefix":
            v1 = rng.choices(v_ipas, weights=vw, k=1)[0]
            if rng.bernoulli(0.32):
                return [Syllable(onset=[], nucleus=v1, coda=[], tone=tone)], "concat", ""
            c1 = rng.choices(c_ipas, weights=cw, k=1)[0]
            return [Syllable(onset=[c1], nucleus=v1, coda=[], tone=tone)], "concat", ""

        # Suffixes: prioritize ZERO-extra-syllable sub-syllabic forms (-C, -V, -VC thematic)!
        can_coda = allow_coda_c and self.resolved_config.coda_restriction != "none_open" and bool(coda_pool)
        # Prefer classic cross-linguistic inflectional consonants (s, n, r, t, m, l, k) with higher weight!
        inflect_pref = {"s", "n", "r", "ɾ", "t", "m", "l", "k", "ʃ", "ŋ"}
        coda_w = [
            self.phonology.c_weights.get(c, 1.0) * (2.2 if c in inflect_pref else 0.7)
            for c in coda_pool
        ]

        if prefer_thematic:
            roll = rng.random()
            if can_coda and roll < 0.30:
                c_end = rng.choices(coda_pool, weights=coda_w, k=1)[0]
                return [], "coda_c", c_end
            v1 = rng.choices(v_ipas, weights=vw, k=1)[0]
            if roll < 0.62:
                return [Syllable(onset=[], nucleus=v1, coda=[], tone=tone)], "replace_vowel", ""
            if can_coda and roll < 0.90:
                c_end = rng.choices(coda_pool, weights=coda_w, k=1)[0]
                return [Syllable(onset=[], nucleus=v1, coda=[c_end], tone=tone)], "replace_vowel", ""
            c1 = rng.choices(c_ipas, weights=cw, k=1)[0]
            return [Syllable(onset=[c1], nucleus=v1, coda=[], tone=tone)], "concat", ""

        roll = rng.random()
        if can_coda and roll < 0.34:
            c_end = rng.choices(coda_pool, weights=coda_w, k=1)[0]
            return [], "coda_c", c_end
        v1 = rng.choices(v_ipas, weights=vw, k=1)[0]
        if roll < 0.56:
            return [Syllable(onset=[], nucleus=v1, coda=[], tone=tone)], "replace_vowel", ""
        if can_coda and roll < 0.80:
            c_end = rng.choices(coda_pool, weights=coda_w, k=1)[0]
            return [Syllable(onset=[], nucleus=v1, coda=[c_end], tone=tone)], "replace_vowel", ""
        c1 = rng.choices(c_ipas, weights=cw, k=1)[0]
        return [Syllable(onset=[c1], nucleus=v1, coda=[], tone=tone)], "concat", ""

    def harmony_signature(self, syls: list[Syllable]) -> str:
        """Canonical vowel-harmony-normalized signature so affixes never collide after harmony neutralization."""
        if not syls:
            return ""
        if self.resolved_config.vowel_harmony == "none" or not self.harmony_pairs:
            o, _ = self.render_word(syls)
            return o
        canon_cls = next(iter(self.harmony_pairs.keys()))
        norm = [s.copy() for s in syls]
        for s in norm:
            s.nucleus = self.harmonize_nucleus(s.nucleus, canon_cls)
        o, _ = self.render_word(norm)
        return o

    def join_morphemes(self, left: list[Syllable], right: list[Syllable], is_compound: bool = False) -> list[Syllable]:
        """
        Concatenate two morphemes with full morphophonology:
          - Vowel Harmony spreading (root -> suffix)
          - Hiatus resolution (glide epenthesis, elision, coalescence)
          - Cluster repair & degemination
          - Nasal assimilation, voicing assimilation, palatalization, lenition
          - Optional syncope in overly long chains
        """
        if not left:
            return [s.copy() for s in right]
        if not right:
            return [s.copy() for s in left]

        ls = [s.copy() for s in left]
        rs = [s.copy() for s in right]

        # 1. Progressive vowel harmony from stem -> affix (compounds retain their own vowels!)
        if not is_compound and self.resolved_config.vowel_harmony != "none":
            h_class = self.determine_harmony_class(ls)
            if h_class:
                for s in rs:
                    s.nucleus = self.harmonize_nucleus(s.nucleus, h_class)

        last_l = ls[-1]
        first_r = rs[0]

        # 2. Syllable boundary sandhi:
        # Case A: V + V hiatus across boundary
        if not last_l.coda and not first_r.onset:
            strat = self.resolved_config.hiatus_strategy
            bv1 = last_l.base_vowel()
            bv2 = first_r.base_vowel()
            complex_v = ("ː" in last_l.nucleus or len(last_l.nucleus) == 2 or "ː" in first_r.nucleus or len(first_r.nucleus) == 2)
            if bv1 == bv2:
                # Identical vowel hiatus -> elide or lengthen cleanly
                if self.phonology.resolved_config.vowel_length and (bv1 + "ː") in self.phonology.long_vowels:
                    last_l.nucleus = bv1 + "ː"
                last_l.coda = list(first_r.coda)
                rs = rs[1:]
            elif strat == "glide_epenthesis" or (strat == "allow" and complex_v):
                # Never allow diphthong/long vowel + vowel heap!
                ep_c = "j" if bv1 in ("i", "e", "ɛ", "y") and "j" in self.phonology.consonant_ipas else self.glide_epenthesis_c
                first_r.onset = [ep_c]
            elif strat == "vowel_elision":
                if len(ls) > 1:
                    last_l.nucleus = first_r.nucleus
                    last_l.coda = list(first_r.coda)
                    if first_r.tone:
                        last_l.tone = first_r.tone
                    rs = rs[1:]
                else:
                    first_r.onset = [self.glide_epenthesis_c]
            elif strat == "coalescence":
                diph = bv1 + bv2
                if not complex_v and diph in self.phonology.diphthongs:
                    last_l.nucleus = diph
                    last_l.coda = list(first_r.coda)
                    rs = rs[1:]
                elif len(ls) > 1:
                    last_l.nucleus = first_r.nucleus
                    last_l.coda = list(first_r.coda)
                    rs = rs[1:]
                else:
                    first_r.onset = [self.glide_epenthesis_c]

        # Case B: C + V (resyllabify single coda into next onset if vowel-initial suffix!)
        elif last_l.coda and not first_r.onset:
            moved = last_l.coda.pop()
            first_r.onset = [moved]

        # Case C: C + C across boundary (Syllable Contact Law + prevent triple clusters & geminates!)
        elif last_l.coda and first_r.onset:
            c_left = last_l.coda[-1]
            c_right = first_r.onset[0]
            if c_left == c_right:
                last_l.coda.pop()
            else:
                if len(last_l.coda) + len(first_r.onset) >= 3:
                    if len(last_l.coda) >= 2:
                        last_l.coda = [last_l.coda[0]]
                    elif len(first_r.onset) >= 2:
                        first_r.onset = [first_r.onset[0]]
                if last_l.coda and first_r.onset and not _is_euphonious_contact(last_l.coda[-1], first_r.onset[0]):
                    # Insert harmonic epenthetic vowel if short word, or simplify coda if already 3+ syl!
                    if len(ls) + len(rs) <= 3:
                        ep_v = self.epenthetic_vowel
                        h_c = self.determine_harmony_class(ls)
                        if h_c:
                            ep_v = self.harmonize_nucleus(ep_v, h_c)
                        moved = last_l.coda.pop()
                        ls.append(Syllable(onset=[moved], nucleus=ep_v, coda=[]))
                    else:
                        last_l.coda.pop()

        combined = ls + rs
        # Optional unstressed syncope if word grew to 4+ syllables
        if self.resolved_config.unstressed_syncope and len(combined) >= 4:
            mid = combined[len(combined) - 2]
            prev = combined[len(combined) - 3]
            if len(mid.onset) == 1 and not mid.coda and not prev.coda and "ː" not in mid.nucleus:
                cand_coda = mid.onset[0]
                if [cand_coda] in self.valid_codas:
                    prev.coda = [cand_coda]
                    combined.pop(len(combined) - 2)

        return self.apply_phonological_rules(combined)

    def apply_phonological_rules(self, syllables: list[Syllable]) -> list[Syllable]:
        """Apply active segmental sandhi rules cleanly across a word's syllables."""
        if not syllables:
            return []
        syls = [s.copy() for s in syllables]
        c_set = set(self.phonology.consonant_ipas)
        cfg = self.resolved_config

        # 1. Nasal place assimilation across syllable boundaries
        # When `nasal_place_assimilation` is handled as surface allophony, preserve underlying /n/
        # before velars/uvulars so spelling & phonemic /tan.ko/ contrast naturally with surface [taŋ.ko]!
        has_surface_nasal = any(r.id == "nasal_place_assimilation" for r in self.allophonic_rules)
        if cfg.nasal_assimilation and not has_surface_nasal:
            for i in range(len(syls) - 1):
                if syls[i].coda and syls[i + 1].onset:
                    c1 = syls[i].coda[-1]
                    c2_obj = CONSONANT_DB.get(syls[i + 1].onset[0])
                    if c1 in ("n", "m", "ŋ") and c2_obj:
                        if c2_obj.place in ("bilabial", "labiodental") and "m" in c_set:
                            syls[i].coda[-1] = "m"
                        elif c2_obj.place == "velar" and "ŋ" in c_set:
                            syls[i].coda[-1] = "ŋ"
                        elif c2_obj.place in ("alveolar", "dental") and "n" in c_set:
                            syls[i].coda[-1] = "n"

        # 2. Voicing assimilation between adjacent obstruents
        if cfg.voicing_assimilation:
            voicing_pairs = {
                "p": "b", "b": "p", "t": "d", "d": "t", "k": "ɡ", "ɡ": "k",
                "f": "v", "v": "f", "s": "z", "z": "s", "ʃ": "ʒ", "ʒ": "ʃ",
                "θ": "ð", "ð": "θ", "x": "ɣ", "ɣ": "x",
            }
            for i in range(len(syls) - 1):
                if syls[i].coda and syls[i + 1].onset:
                    c1_ipa = syls[i].coda[-1]
                    c2_ipa = syls[i + 1].onset[0]
                    c1_obj = CONSONANT_DB.get(c1_ipa)
                    c2_obj = CONSONANT_DB.get(c2_ipa)
                    if (
                        c1_obj and c2_obj
                        and c1_obj.manner in ("plosive", "fricative")
                        and c2_obj.manner in ("plosive", "fricative")
                        and c1_obj.voiced != c2_obj.voiced
                    ):
                        alt = voicing_pairs.get(c1_ipa)
                        if alt and alt in c_set:
                            syls[i].coda[-1] = alt

        # 3. Palatalization before front high vowels (/i, y/)
        if cfg.palatalization:
            pal_map = {
                "k": ["t͡ʃ", "c", "ʃ"],
                "ɡ": ["d͡ʒ", "ɟ", "ʒ"],
                "t": ["tʲ", "t͡ʃ", "t͡s"],
                "d": ["dʲ", "d͡ʒ"],
                "s": ["ʃ"],
                "n": ["ɲ", "nʲ"],
                "l": ["ʎ", "lʲ"],
            }
            for i, s in enumerate(syls):
                if i > 0 and len(s.onset) == 1 and s.base_vowel() in ("i", "y"):
                    c0 = s.onset[0]
                    for cand in pal_map.get(c0, []):
                        if cand in c_set:
                            s.onset[0] = cand
                            break

        # 4. Intervocalic lenition (stops soften between vowels across syllables, Sindarin/Spanish-like!)
        if cfg.intervocalic_lenition:
            lenit_map = {
                "p": ["v", "b", "f"],
                "t": ["ð", "d", "ɾ"],
                "k": ["ɣ", "ɡ", "x"],
                "b": ["v", "β"],
                "d": ["ð"],
                "ɡ": ["ɣ"],
            }
            for i in range(1, len(syls)):
                if not syls[i - 1].coda and len(syls[i].onset) == 1:
                    c0 = syls[i].onset[0]
                    for cand in lenit_map.get(c0, []):
                        if cand in c_set:
                            syls[i].onset[0] = cand
                            break

        # 5. Final obstruent devoicing (only rewrite underlying phonemes if surface allophony is disabled;
        # when surface allophony handles `word_final_devoicing`, preserve underlying voiced /d, b, ɡ/ in spelling
        # & phonemic /.../ so plural/suffixed forms re-surface voiced just like Dutch *hond/honden* & German *Rad/Räder*!)
        has_surface_devoicing = any(r.id == "word_final_devoicing" for r in self.allophonic_rules)
        if cfg.final_devoicing and not has_surface_devoicing and syls[-1].coda:
            devoice_map = {"b": "p", "d": "t", "ɡ": "k", "v": "f", "z": "s", "ʒ": "ʃ", "ð": "θ", "ɣ": "x", "d͡ʒ": "t͡ʃ", "d͡z": "t͡s"}
            last_c = syls[-1].coda[-1]
            if last_c in devoice_map and devoice_map[last_c] in c_set:
                syls[-1].coda[-1] = devoice_map[last_c]

        return syls

    # -----------------------------------------------------------------------
    # Non-Concatenative & Stem-Modifying Inflection Operations
    # (Bickel & Nichols 2005/2007; Aronoff 1994; Haspelmath & Sims 2010; WALS 20A/33A)
    # -----------------------------------------------------------------------

    def _rebuild_nucleus(self, orig_nuc: str, new_base: str) -> str:
        """Preserve vowel length/nasality on a mutated base vowel if legal in this inventory."""
        is_long = "ː" in orig_nuc
        is_nasal = "\u0303" in orig_nuc
        if is_long and (new_base + "ː") in self.phonology.long_vowels:
            return new_base + "ː"
        if is_nasal and (new_base + "\u0303") in self.phonology.nasal_vowels:
            return new_base + "\u0303"
        return new_base

    def apply_ablaut(self, syllables: list[Syllable], grade: str = "1") -> tuple[list[Syllable], bool]:
        """
        Vocalic Apophony / Ablaut (PIE, Germanic strong verbs, Greek, Semitic):
        Mutates the primary stem vowel to a contrasting grade with ZERO added syllables.
        """
        if not syllables:
            return [], False
        syls = [s.copy() for s in syllables]
        v_set = set(self.phonology.vowel_ipas)
        if len(v_set) < 2:
            return syls, False

        # Target the primary root syllable (prefer syllable 0 if final syllable is an open thematic vowel
        # so subsequent thematic-vowel endings never overwrite the ablaut grade!)
        st = self.stress_index(syls)
        if len(syls) >= 2 and not syls[-1].coda:
            t_idx = st if (0 <= st < len(syls) - 1) else 0
        else:
            t_idx = st if (0 <= st < min(2, len(syls))) else 0

        grade_maps: dict[str, dict[str, list[str]]] = {
            "1": {  # Past / Perfective / Strong Back-Low grade
                "i": ["a", "o", "u", "e", "ə"],
                "ɪ": ["a", "ɔ", "o", "u", "e"],
                "e": ["a", "o", "ɔ", "u", "i"],
                "ɛ": ["a", "ɔ", "o", "u", "i"],
                "æ": ["o", "u", "a", "e", "i"],
                "y": ["u", "o", "a", "ø", "e"],
                "ø": ["o", "a", "u", "e", "i"],
                "œ": ["ɔ", "o", "a", "u"],
                "a": ["o", "u", "e", "ɔ", "i"],
                "ɑ": ["o", "u", "e", "i"],
                "o": ["u", "a", "e", "i", "ø"],
                "ɔ": ["u", "a", "e", "ɛ", "i"],
                "u": ["o", "a", "e", "i", "y"],
                "ʊ": ["a", "o", "e", "i"],
                "ə": ["a", "o", "u", "i", "e"],
                "ɨ": ["a", "u", "o", "e", "i"],
                "ɯ": ["a", "o", "i", "e"],
            },
            "2": {  # Future / Imperfective / Bright High-Front grade
                "a": ["i", "e", "u", "æ", "ɛ"],
                "ɑ": ["i", "e", "u", "æ"],
                "o": ["i", "e", "ø", "u", "y"],
                "ɔ": ["ɛ", "e", "i", "u"],
                "u": ["i", "y", "e", "a", "o"],
                "ʊ": ["ɪ", "i", "e", "a"],
                "e": ["i", "u", "o", "a"],
                "ɛ": ["i", "u", "a", "o"],
                "æ": ["i", "e", "u", "o"],
                "i": ["u", "e", "o", "a"],
                "ɪ": ["ʊ", "u", "e", "a"],
                "y": ["i", "e", "a", "u"],
                "ø": ["i", "y", "e", "a"],
                "ə": ["i", "e", "u", "a"],
                "ɨ": ["i", "e", "a", "u"],
                "ɯ": ["i", "e", "a", "u"],
            },
            "3": {  # Passive / Subjunctive / Oblique grade
                "a": ["u", "e", "o", "i"],
                "ɑ": ["u", "e", "o", "i"],
                "e": ["u", "i", "o", "a"],
                "ɛ": ["u", "i", "ɔ", "a"],
                "i": ["o", "u", "e", "a"],
                "ɪ": ["ɔ", "o", "u", "a"],
                "o": ["e", "i", "a", "u"],
                "ɔ": ["ɛ", "e", "i", "a"],
                "u": ["e", "a", "i", "o"],
                "ʊ": ["e", "a", "i", "o"],
                "y": ["e", "a", "o", "i"],
                "ø": ["a", "u", "i", "e"],
                "ə": ["u", "e", "o", "i"],
                "ɨ": ["o", "e", "a", "u"],
            },
        }
        gmap = grade_maps.get(grade, grade_maps["1"])
        orig_nuc = syls[t_idx].nucleus
        raw = orig_nuc.replace("ː", "").replace("\u0303", "")

        # Diphthong ablaut (e.g. ai -> au / oː / ei)
        if len(raw) == 2:
            diph_shifts = {
                "1": {"ai": ["au", "oi", "o", "u"], "au": ["oi", "ai", "o", "u"], "ei": ["oi", "ai", "o", "a"], "oi": ["au", "ai", "u", "a"], "eu": ["au", "oi", "o", "a"]},
                "2": {"ai": ["ei", "i", "e", "u"], "au": ["ei", "ai", "i", "e"], "ei": ["ai", "i", "u", "e"], "oi": ["ei", "i", "e", "u"], "eu": ["ei", "i", "e", "u"]},
                "3": {"ai": ["oi", "u", "e", "o"], "au": ["ai", "e", "i", "o"], "ei": ["au", "u", "a", "o"], "oi": ["ai", "e", "i", "a"], "eu": ["oi", "i", "a", "o"]},
            }.get(grade, {})
            for cand in diph_shifts.get(raw, []):
                if cand in self.phonology.diphthongs:
                    syls[t_idx].nucleus = cand
                    return syls, True
                if len(cand) == 1 and cand in v_set:
                    syls[t_idx].nucleus = (cand + "ː") if (cand + "ː") in self.phonology.long_vowels else cand
                    return syls, True

        bv = syls[t_idx].base_vowel()
        chosen = None
        for cand in gmap.get(bv, []):
            if cand in v_set and cand != bv:
                chosen = cand
                break
        if not chosen:
            for v in self.phonology.vowel_ipas:
                if v != bv:
                    chosen = v
                    break
        if not chosen:
            return syls, False

        syls[t_idx].nucleus = self._rebuild_nucleus(orig_nuc, chosen)
        # Re-harmonize remaining stem vowels if vowel harmony is active!
        if self.resolved_config.vowel_harmony != "none":
            hc = self.determine_harmony_class([syls[t_idx]])
            if hc:
                for i, s in enumerate(syls):
                    if i != t_idx:
                        s.nucleus = self.harmonize_nucleus(s.nucleus, hc)
        return syls, True

    def apply_umlaut(self, syllables: list[Syllable]) -> tuple[list[Syllable], bool]:
        """
        Regressive Vowel Fronting / i-Affection (Germanic, Old Norse, Welsh, Tolkien's Sindarin):
        Fronts/raises stem vowels (`aran -> erain/eren`, `amon -> emyn`, `gast -> gäst`) with ZERO added syllables.
        """
        if not syllables:
            return [], False
        syls = [s.copy() for s in syllables]
        v_set = set(self.phonology.vowel_ipas)
        if len(v_set) < 2:
            return syls, False

        front_map: dict[str, list[str]] = {
            "a": ["æ", "e", "ɛ", "i"],
            "ɑ": ["æ", "e", "ɛ", "i"],
            "o": ["ø", "œ", "e", "ɛ", "i"],
            "ɔ": ["œ", "ø", "ɛ", "e", "i"],
            "u": ["y", "i", "ɪ", "e"],
            "ʊ": ["y", "ɪ", "i", "e"],
            "ɯ": ["i", "y", "e"],
            "ɨ": ["i", "e"],
            "ə": ["e", "i"],
        }
        diph_front: dict[str, list[str]] = {
            "au": ["ø", "oi", "ei", "ai", "e"],
            "ao": ["ø", "ei", "e"],
            "ou": ["ø", "ei", "y", "e"],
            "ai": ["ei", "i", "e"],
            "oi": ["ei", "ø", "i"],
        }

        changed = False
        start_idx = max(0, len(syls) - 2)
        for idx in range(start_idx, len(syls)):
            orig = syls[idx].nucleus
            raw = orig.replace("ː", "").replace("\u0303", "")
            is_last = idx == len(syls) - 1
            if len(raw) == 2:
                for cand in diph_front.get(raw, []):
                    if cand in self.phonology.diphthongs:
                        syls[idx].nucleus = cand
                        changed = True
                        break
                    if len(cand) == 1 and cand in v_set:
                        syls[idx].nucleus = (cand + "ː") if (cand + "ː") in self.phonology.long_vowels else cand
                        changed = True
                        break
                continue
            bv = syls[idx].base_vowel()
            # Classic Sindarin i-affection on final closed -aC (e.g., aran -> erain)!
            if is_last and bv == "a" and syls[idx].coda and "ː" not in orig and "ai" in self.phonology.diphthongs and len(syls) >= 2:
                syls[idx].nucleus = "ai"
                changed = True
                continue
            if bv in front_map:
                for cand in front_map[bv]:
                    if cand in v_set and cand != bv:
                        syls[idx].nucleus = self._rebuild_nucleus(orig, cand)
                        changed = True
                        break

        # Fallback if stem already contained only front vowels (e.g., wiré, sile, niti):
        # Welsh/Sindarin front raising (e -> i) or front-rounding (i -> y, e -> ø) or diphthongization!
        if not changed:
            last = syls[-1]
            orig = last.nucleus
            bv = last.base_vowel()
            front_raise: dict[str, list[str]] = {
                "e": ["i", "y", "ø", "ei"],
                "ɛ": ["i", "e", "y"],
                "æ": ["e", "i", "y"],
                "i": ["y", "ei", "e", "ø", "ai"],
                "ɪ": ["i", "y", "e"],
                "y": ["i", "ø", "e"],
                "ø": ["y", "i", "e"],
            }
            for cand in front_raise.get(bv, []):
                if cand in self.phonology.diphthongs and "ː" not in orig:
                    last.nucleus = cand
                    changed = True
                    break
                if cand in v_set and cand != bv:
                    last.nucleus = self._rebuild_nucleus(orig, cand)
                    changed = True
                    break
            if not changed and self.phonology.long_vowels and "ː" not in orig and (bv + "ː") in self.phonology.long_vowels:
                last.nucleus = bv + "ː"
                changed = True

        return syls, changed

    def apply_consonant_gradation(self, syllables: list[Syllable], direction: str = "weaken") -> tuple[list[Syllable], bool]:
        """
        Stem Consonant Gradation / Palatalization (Finnish *kukka/kukan*, *sota/sodan*, Sámi, Irish):
        Mutates the medial onset or final coda consonant with ZERO added syllables.
        """
        if not syllables:
            return [], False
        syls = [s.copy() for s in syllables]
        c_set = set(self.phonology.consonant_ipas)

        weaken_map: dict[str, list[str]] = {
            "p": ["b", "v", "f", "β", "w"],
            "t": ["d", "ð", "ɾ", "r", "s", "l"],
            "k": ["ɡ", "ɣ", "x", "h", "j"],
            "q": ["ʁ", "χ", "ɢ", "ɡ", "x"],
            "pʰ": ["p", "b", "f", "v"],
            "tʰ": ["t", "d", "θ", "s"],
            "kʰ": ["k", "ɡ", "x", "h"],
            "qʰ": ["q", "χ", "ʁ"],
            "pʼ": ["p", "b", "f"],
            "tʼ": ["t", "d", "s"],
            "kʼ": ["k", "ɡ", "x"],
            "qʼ": ["q", "χ", "ʁ"],
            "b": ["v", "β", "w", "m"],
            "d": ["ð", "ɾ", "r", "l", "n", "z"],
            "ɡ": ["ɣ", "j", "ŋ", "w", "h"],
            "f": ["v", "w", "h"],
            "θ": ["ð", "s", "h"],
            "s": ["z", "ɾ", "r", "h", "ʃ"],
            "ʃ": ["ʒ", "j", "s", "h"],
            "x": ["ɣ", "h", "j"],
            "t͡s": ["d͡z", "s", "z"],
            "t͡ʃ": ["d͡ʒ", "ʃ", "ʒ"],
            "m": ["v", "w", "n"],
            "n": ["ɲ", "l", "r", "ŋ"],
            "l": ["ʎ", "j", "r", "ɾ"],
            "r": ["ɾ", "l", "j"],
            "ɾ": ["l", "j", "r"],
            "v": ["w", "m", "f"],
            "ð": ["l", "r", "n", "z"],
            "ɣ": ["j", "w", "h"],
            "j": ["ʎ", "ɲ", "l"],
            "w": ["v", "m", "l"],
        }
        fortite_map: dict[str, list[str]] = {
            "v": ["b", "p", "f"],
            "β": ["b", "p"],
            "ð": ["d", "t", "θ"],
            "ɣ": ["ɡ", "k", "x"],
            "b": ["p", "pʰ"],
            "d": ["t", "tʰ"],
            "ɡ": ["k", "kʰ"],
            "z": ["s", "t͡s", "t"],
            "ʒ": ["ʃ", "t͡ʃ"],
            "ɾ": ["r", "t", "d"],
            "r": ["t", "d", "s"],
            "l": ["d", "t", "ʎ"],
            "n": ["t", "d", "ɲ"],
            "m": ["p", "b"],
            "j": ["d͡ʒ", "ɡ", "ʎ"],
            "w": ["b", "v", "p"],
            "p": ["pʰ", "f", "b"],
            "t": ["tʰ", "θ", "t͡s", "d"],
            "k": ["kʰ", "x", "ɡ"],
            "s": ["t͡s", "ʃ", "t"],
        }
        pal_map: dict[str, list[str]] = {
            "t": ["tʲ", "t͡ʃ", "t͡s", "c", "s"],
            "d": ["dʲ", "d͡ʒ", "d͡z", "ɟ", "z"],
            "k": ["t͡ʃ", "c", "ʃ", "x"],
            "ɡ": ["d͡ʒ", "ɟ", "ʒ", "ɣ"],
            "n": ["ɲ", "nʲ", "l"],
            "l": ["ʎ", "lʲ", "j"],
            "s": ["ʃ", "ɕ", "z"],
            "z": ["ʒ", "ʑ", "j"],
            "p": ["pʲ", "f", "v"],
            "b": ["bʲ", "v", "m"],
            "m": ["mʲ", "ɲ", "n"],
            "r": ["ɾ", "ʎ", "j"],
        }

        cmap = pal_map if direction == "palatalize" else (fortite_map if direction == "fortite" else weaken_map)

        def _try_slot(slot: list[str], idx_in_slot: int) -> bool:
            c0 = slot[idx_in_slot]
            for cand in cmap.get(c0, []):
                if cand in c_set and cand != c0:
                    slot[idx_in_slot] = cand
                    return True
            return False

        # Site 1: Intervocalic medial consonant (last syllable's onset in 2+ syl stems — Finnish site!)
        if len(syls) >= 2 and syls[-1].onset:
            if _try_slot(syls[-1].onset, 0):
                return syls, True
        # Site 2: Final coda consonant (monosyllabic or closed stems — Irish/Estonian site!)
        if syls[-1].coda:
            c0 = syls[-1].coda[-1]
            for cand in cmap.get(c0, []):
                if cand in c_set and cand != c0 and ([cand] in self.valid_codas or self.resolved_config.coda_restriction in ("unrestricted", "clusters")):
                    syls[-1].coda[-1] = cand
                    return syls, True
        # Site 3: Initial onset fallback
        if syls[0].onset and _try_slot(syls[0].onset, 0):
            return syls, True

        return syls, False

    def apply_initial_mutation(self, syllables: list[Syllable], mutation_type: str = "lenite") -> tuple[list[Syllable], bool]:
        """
        Celtic / Sindarin Initial Consonant Mutation (Welsh/Irish/Sindarin soft & nasal mutation):
        Lenites or nasalizes the word-initial consonant (`pen->ben`, `calen->galen`, `mellon->vellon`).
        """
        if not syllables:
            return [], False
        syls = [s.copy() for s in syllables]
        c_set = set(self.phonology.consonant_ipas)

        if not syls[0].onset:
            # Vowel-initial stem: Irish-style prosthetic mutation consonant (h-, n-, v-, j-)
            prosth_pool = ["n", "h", "v", "j", "w"] if mutation_type == "nasalize" else ["h", "v", "j", "w", "n"]
            for p in prosth_pool:
                if p in c_set:
                    syls[0].onset = [p]
                    return syls, True
            return syls, False

        lenite_map: dict[str, list[str]] = {
            "p": ["b", "v", "f", "β"],
            "t": ["d", "ð", "θ", "ɾ"],
            "k": ["ɡ", "ɣ", "x", "h"],
            "q": ["ʁ", "χ", "ɡ", "x"],
            "pʰ": ["p", "b", "f"],
            "tʰ": ["t", "d", "θ"],
            "kʰ": ["k", "ɡ", "x"],
            "b": ["v", "β", "m", "w"],
            "d": ["ð", "z", "l", "ɾ", "r"],
            "ɡ": ["ɣ", "j", "w", "h"],
            "m": ["v", "w", "β", "f"],
            "s": ["h", "z", "θ", "ʃ"],
            "ʃ": ["ʒ", "h", "j", "s"],
            "f": ["v", "h", "w"],
            "θ": ["ð", "h", "s"],
            "x": ["ɣ", "h"],
            "t͡ʃ": ["d͡ʒ", "ʃ", "ʒ"],
            "t͡s": ["d͡z", "s", "z"],
            "w": ["v", "f", "m"],
            "j": ["ʒ", "ʎ", "l"],
            "l": ["ʎ", "r", "ɾ", "j"],
            "r": ["ɾ", "l", "h"],
            "n": ["ɲ", "l", "r"],
            "v": ["w", "f", "h"],
            "h": ["ɣ", "x", "j", "w"],
        }
        nasal_map: dict[str, list[str]] = {
            "p": ["m", "b"], "b": ["m", "v"], "f": ["m", "v"], "v": ["m", "w"],
            "t": ["n", "d"], "d": ["n", "ð"], "θ": ["n", "ð"], "s": ["n", "z"],
            "k": ["ŋ", "ɲ", "n", "ɡ"], "ɡ": ["ŋ", "ɲ", "n", "ɣ"], "q": ["ŋ", "n"],
            "w": ["m", "v"], "l": ["n", "ʎ"], "r": ["n", "ɾ"],
        }
        mmap = nasal_map if mutation_type == "nasalize" else lenite_map
        c0 = syls[0].onset[0]
        for cand in mmap.get(c0, []):
            if cand in c_set and cand != c0:
                syls[0].onset[0] = cand
                return syls, True
        return syls, False

    def apply_vowel_length_shift(self, syllables: list[Syllable], direction: str = "lengthen") -> tuple[list[Syllable], bool]:
        """
        Quantity-Grade Suprasegmental Inflection (Dinka *lèc/lèec*, Estonian 3-way quantity):
        Lengthens or shortens the primary stem vowel with ZERO added syllables.
        """
        if not syllables or not self.phonology.long_vowels:
            return [s.copy() for s in syllables], False
        syls = [s.copy() for s in syllables]
        long_set = set(self.phonology.long_vowels)
        st = self.stress_index(syls)
        if len(syls) >= 2 and not syls[-1].coda:
            # Prefer non-final stem syllable first so a subsequent thematic suffix cannot overwrite length!
            non_final = [i for i in range(len(syls) - 1)]
            first_idx = st if (0 <= st < len(syls) - 1) else 0
            order = [first_idx] + [i for i in non_final if i != first_idx] + [len(syls) - 1]
        else:
            order = [st] + [i for i in range(len(syls)) if i != st] if 0 <= st < len(syls) else list(range(len(syls)))

        for idx in order:
            nuc = syls[idx].nucleus
            raw = nuc.replace("ː", "").replace("\u0303", "")
            if len(raw) != 1:
                continue
            if direction == "lengthen" and "ː" not in nuc and (raw + "ː") in long_set:
                syls[idx].nucleus = raw + "ː"
                return syls, True
            if direction == "shorten" and "ː" in nuc:
                syls[idx].nucleus = raw
                return syls, True
        # Polarity toggle fallback (if all vowels already long under lengthen, shorten the stressed one — Dinka style!)
        for idx in order:
            nuc = syls[idx].nucleus
            raw = nuc.replace("ː", "").replace("\u0303", "")
            if len(raw) != 1:
                continue
            if "ː" in nuc:
                syls[idx].nucleus = raw
                return syls, True
            if (raw + "ː") in long_set:
                syls[idx].nucleus = raw + "ː"
                return syls, True
        return syls, False

    def apply_tone_shift(self, syllables: list[Syllable], target_tone: str = "") -> tuple[list[Syllable], bool]:
        """
        Tonal Inflection (Mixtec, Zapotec, Igbo, Nuer, Dinka):
        Changes tone on the final/stressed syllable with ZERO added segments.
        """
        if not syllables or len(self.tones) < 2:
            return [s.copy() for s in syllables], False
        syls = [s.copy() for s in syllables]
        idx = len(syls) - 1
        cur_t = syls[idx].tone
        if target_tone and target_tone in self.tones and target_tone != cur_t:
            syls[idx].tone = target_tone
            return syls, True
        # Cycle deterministically to next distinct tone in inventory
        cur_pos = self.tones.index(cur_t) if cur_t in self.tones else 0
        syls[idx].tone = self.tones[(cur_pos + 1) % len(self.tones)]
        return syls, True

    def apply_subtractive(self, syllables: list[Syllable]) -> tuple[list[Syllable], bool]:
        """
        Subtractive Morphology / Final Truncation (Russian gen.pl *kníga -> kníg*, French, Murle):
        Drops the final unstressed vowel or coda consonant, making the inflected form SHORTER than the stem!
        """
        if not syllables:
            return [], False
        syls = [s.copy() for s in syllables]
        # Case 1: 2+ syllables ending in open CV -> drop final V and tuck onset into previous coda!
        if len(syls) >= 2 and not syls[-1].coda and len(syls[-1].onset) == 1:
            c_move = syls[-1].onset[0]
            prev = syls[-2]
            if not prev.coda and (
                [c_move] in self.valid_codas
                or self.resolved_config.coda_restriction in ("unrestricted", "clusters")
            ):
                prev.coda = [c_move]
                syls.pop()
                return self.apply_phonological_rules(syls), True
            # Existing single coda + moving onset forms a valid coda cluster (e.g., tilma -> tilm, Russian karta -> kart!)
            if len(prev.coda) == 1 and prev.coda[0] != c_move and (
                [prev.coda[0], c_move] in self.valid_codas
                or (
                    self.resolved_config.coda_restriction in ("unrestricted", "clusters")
                    and _is_euphonious_contact(prev.coda[0], c_move)
                )
            ):
                prev.coda.append(c_move)
                syls.pop()
                return self.apply_phonological_rules(syls), True
        # Case 2: 2+ syllables ending in closed CVC -> drop final coda consonant!
        if len(syls) >= 2 and syls[-1].coda:
            syls[-1].coda = syls[-1].coda[:-1]
            return syls, True
        # Case 3: 3+ syllables -> drop final light syllable
        if len(syls) >= 3:
            syls.pop()
            return syls, True
        # Case 4: Monosyllabic CVC with heavy vowel/coda -> drop coda and lengthen vowel if possible
        if len(syls) == 1 and syls[0].coda:
            syls[0].coda = syls[0].coda[:-1]
            bv = syls[0].base_vowel()
            if self.phonology.long_vowels and "ː" not in syls[0].nucleus and (bv + "ː") in self.phonology.long_vowels:
                syls[0].nucleus = bv + "ː"
            return syls, True
        return syls, False

    def apply_infix(
        self,
        syllables: list[Syllable],
        infix_syls: list[Syllable],
    ) -> tuple[list[Syllable], str, bool]:
        """
        True Post-Initial-Onset Infixation (Yu 2007; Tagalog *sulat -> s<um>ulat*, *basa -> b<in>asa*):
        Inserts a VC infix (e.g., `-um-`, `-in-`, `-ar-`) immediately after the stem's initial onset,
        resyllabifying cleanly (`C1 + V_inf . C_inf + V1...` — preserving CV rhythm even in open-syllable languages!).
        Returns `(new_syllables, leipzig_segmented_str, changed)`.
        """
        if not syllables or not infix_syls:
            o, _ = self.render_word(syllables)
            return [s.copy() for s in syllables], o, False

        syls = [s.copy() for s in syllables]
        inf = infix_syls[0].copy()
        # Harmonize infix vowel if vowel harmony is active
        if self.resolved_config.vowel_harmony != "none":
            hc = self.determine_harmony_class(syls)
            if hc:
                inf.nucleus = self.harmonize_nucleus(inf.nucleus, hc)

        inf_v = inf.nucleus
        inf_c = inf.coda[0] if inf.coda else (inf.onset[0] if inf.onset else "")
        inf_o = self.phonology.romanize_segment(inf_v) + (self.phonology.romanize_segment(inf_c) if inf_c else "")
        stem_o, _ = self.render_word(syls)
        s0 = syls[0]

        if not s0.onset:
            # Vowel-initial stem: prefixes cleanly just like Tagalog *aral -> um-aral*!
            pref = [Syllable(onset=[], nucleus=inf_v, coda=[inf_c] if inf_c else [], tone=inf.tone)]
            joined = self.join_morphemes(pref, syls)
            return joined, f"{inf_o}-{stem_o}", True

        # Split right after initial onset: [Onset, V_inf, []] + [[C_inf], V_stem, Coda_stem] + rest
        onset_o = "".join(self.phonology.romanize_segment(c) for c in s0.onset)
        rest_o = stem_o[len(onset_o):] if stem_o.startswith(onset_o) else stem_o
        new_s0 = Syllable(onset=list(s0.onset), nucleus=inf_v, coda=[], tone=inf.tone or s0.tone)
        new_s1 = Syllable(
            onset=[inf_c] if inf_c else [self.glide_epenthesis_c],
            nucleus=s0.nucleus,
            coda=list(s0.coda),
            tone=s0.tone,
        )
        combined = [new_s0, new_s1] + syls[1:]
        seg = f"{onset_o}<{inf_o}>{rest_o}"
        return self.apply_phonological_rules(combined), seg, True

    def apply_circumfix(
        self,
        syllables: list[Syllable],
        pre_syls: list[Syllable],
        suf_syls: list[Syllable],
        suf_mode: str = "concat",
        suf_param: str = "",
    ) -> tuple[list[Syllable], str, str, bool]:
        """
        Simultaneous Circumfixation (German *ge-mach-t*, Indonesian *ke-raja-an*, Georgian *me-p'ur-e*):
        Wraps both sides of a stem in one discontinuous morpheme.
        Returns `(new_syllables, pre_ortho, suf_ortho, changed)`.
        """
        if not syllables or not pre_syls:
            return [s.copy() for s in syllables], "", "", False

        cur = self.join_morphemes(pre_syls, syllables)
        pre_o, _ = self.render_word(pre_syls)
        suf_o = ""
        if suf_mode == "coda_c" and suf_param:
            cur, suf_o = self.attach_coda_consonant(cur, suf_param)
        elif suf_mode == "replace_vowel" and suf_syls:
            cur, _disp, suf_o = self.attach_replacing_suffix(cur, suf_syls)
        elif suf_syls:
            h_suf = [s.copy() for s in suf_syls]
            if self.resolved_config.vowel_harmony != "none":
                hc = self.determine_harmony_class(cur)
                if hc:
                    for s in h_suf:
                        s.nucleus = self.harmonize_nucleus(s.nucleus, hc)
            suf_o, _ = self.render_word(h_suf)
            cur = self.join_morphemes(cur, suf_syls)
        return cur, pre_o, suf_o, True

    def apply_partial_reduplication(
        self,
        syllables: list[Syllable],
        pattern: str = "cv_pre",
        fixed_v: str = "",
    ) -> tuple[list[Syllable], str, str, bool]:
        """
        Cross-Linguistic Partial Reduplication (Rubino WALS Ch. 27; McCarthy & Prince 1995):
          - `cv_pre`     : Initial C₁V~ copy (Tagalog *ba~basa*, Austronesian)
          - `cv_fixed_e` : Initial C₁ + fixed vowel (Ancient Greek *le~loipa*, Sanskrit *da~dā-*)
          - `cvc_pre`    : Heavy C₁VC₂~ prefix copy (Ilokano *kal~kaldíŋ*, Agta)
          - `vc_suf`     : Final ~VC / ~CV suffixal partial copy (Chamorro / Austronesian *tara~ra*)
        Returns `(new_syllables, reduplicant_ortho, side ("pre"|"suf"), changed)`.
        """
        if not syllables:
            return [], "", "pre", False
        syls = [s.copy() for s in syllables]

        if pattern == "vc_suf":
            last = syls[-1]
            if last.coda:
                # Copy final -VC (resyllabified if needed)
                red = [Syllable(onset=[], nucleus=last.base_vowel(), coda=list(last.coda[:1]), tone=last.tone)]
            else:
                # Copy final -CV syllable
                red = [Syllable(onset=list(last.onset[:1]), nucleus=last.base_vowel(), coda=[], tone=last.tone)]
            red_o, _ = self.render_word(red)
            return self.join_morphemes(syls, red), red_o, "suf", True

        s0 = syls[0]
        red_onset = list(s0.onset[:1])
        if pattern == "cv_fixed_e":
            v_set = set(self.phonology.vowel_ipas)
            fv = fixed_v if (fixed_v and fixed_v in v_set) else next((v for v in ("e", "i", "a", "ə") if v in v_set), s0.base_vowel())
            red = [Syllable(onset=red_onset, nucleus=fv, coda=[], tone=s0.tone)]
        elif pattern == "cvc_pre" and self.resolved_config.coda_restriction != "none_open":
            # Grab first syllable's coda or second syllable's onset consonant as coda if legal
            cand_c = s0.coda[0] if s0.coda else (syls[1].onset[0] if len(syls) >= 2 and syls[1].onset else "")
            use_coda = [cand_c] if (cand_c and [cand_c] in self.valid_codas and (not s0.onset or _is_euphonious_contact(cand_c, s0.onset[0]))) else []
            red = [Syllable(onset=red_onset, nucleus=s0.base_vowel(), coda=use_coda, tone=s0.tone)]
        else:
            # Classic Tagalog/Austronesian light C₁V~ prefix reduplication
            red = [Syllable(onset=red_onset, nucleus=s0.base_vowel(), coda=[], tone=s0.tone)]

        red_o, _ = self.render_word(red)
        return self.join_morphemes(red, syls), red_o, "pre", True

    def extract_consonant_skeleton(self, syllables: list[Syllable]) -> list[str]:
        """Extract up to 3 primary root consonants from any stem for Semitic broken-plural / vocalic inflection."""
        cons: list[str] = []
        for s in syllables:
            for c in s.onset:
                if c in CONSONANT_DB and c != "ʔ":
                    cons.append(c)
            for c in s.coda:
                if c in CONSONANT_DB and c != "ʔ":
                    cons.append(c)
        # Keep distinct-friendly sequence of 3 consonants
        if len(cons) >= 3:
            return [cons[0], cons[1], cons[-1]]
        while len(cons) < 3:
            fallback = cons[-1] if cons else self.phonology.consonants[0].ipa
            cons.append(fallback)
        return cons

    def attach_coda_consonant(self, stem: list[Syllable], coda_ipa: str) -> tuple[list[Syllable], str]:
        """
        Attach a single grammatical coda consonant (`-s, -n, -r, -t, -m, -l`) with ZERO added syllables
        on open stems (`naya + -r -> nayar`, `slaika + -m -> slaikam`).
        Returns `(new_syllables, suffix_ortho_for_seg)`.
        """
        if not stem:
            return [], self.phonology.romanize_segment(coda_ipa)
        out = [s.copy() for s in stem]
        c_ortho = self.phonology.romanize_segment(coda_ipa)
        last = out[-1]

        # Open final syllable: tuck right into the existing syllable's coda!
        if not last.coda and self.resolved_config.coda_restriction != "none_open":
            last.coda = [coda_ipa]
            return self.apply_phonological_rules(out), c_ortho

        # Closed final syllable: try legal 2-consonant coda cluster first (ZERO added syllables!)
        if last.coda and len(last.coda) == 1 and last.coda[0] != coda_ipa:
            if [last.coda[0], coda_ipa] in self.valid_codas:
                last.coda.append(coda_ipa)
                return self.apply_phonological_rules(out), c_ortho

        # Fallback (strict open-CV language or illegal cluster): insert minimal harmonic linker vowel + coda!
        ep_v = self.epenthetic_vowel
        if self.resolved_config.vowel_harmony != "none":
            hc = self.determine_harmony_class(out)
            if hc:
                ep_v = self.harmonize_nucleus(ep_v, hc)
        if self.resolved_config.coda_restriction == "none_open":
            # Strict CV language: render as CV suffix using ep_v
            suf = [Syllable(onset=[coda_ipa], nucleus=ep_v, coda=[])]
            return self.join_morphemes(out, suf), self.render_word(suf)[0]
        suf = [Syllable(onset=[], nucleus=ep_v, coda=[coda_ipa])]
        return self.join_morphemes(out, suf), self.render_word(suf)[0]

    def attach_replacing_suffix(self, stem: list[Syllable], suffix_syls: list[Syllable]) -> tuple[list[Syllable], str, str]:
        """
        Thematic-Vowel-Replacing Suffixation (Aronoff 1994; Latin *rosa/rosae/rosīs*, Russian *kníga/knígi*):
        When a 2+ syllable open-vowel stem meets a vowel-initial suffix (`-i, -en, -us, -ol`),
        cleanly REPLACES the stem-final thematic vowel so word length stays CONSTANT and hiatus disappears!
        Returns `(new_syllables, display_stem_ortho, display_suffix_ortho)`.
        """
        if not stem or not suffix_syls:
            o_s, _ = self.render_word(stem)
            o_a, _ = self.render_word(suffix_syls)
            return [s.copy() for s in stem], o_s, o_a

        ls = [s.copy() for s in stem]
        rs = [s.copy() for s in suffix_syls]

        # Apply progressive vowel harmony to suffix first
        if self.resolved_config.vowel_harmony != "none":
            hc = self.determine_harmony_class(ls)
            if hc:
                for s in rs:
                    s.nucleus = self.harmonize_nucleus(s.nucleus, hc)

        o_full_stem, _ = self.render_word(ls)
        o_aff, _ = self.render_word(rs)

        last_l = ls[-1]
        first_r = rs[0]

        # True thematic replacement: 2+ syl open stem + vowel-initial ending (e.g., slaika + -is -> slaikis!)
        if len(ls) >= 2 and not last_l.coda and not first_r.onset:
            orig_bv = last_l.base_vowel()
            new_bv = first_r.base_vowel()
            # Avoid silently producing identical form if stem already ended in the exact same bare vowel
            if orig_bv == new_bv and not first_r.coda and len(rs) == 1:
                if self.phonology.long_vowels and "ː" not in last_l.nucleus and (new_bv + "ː") in self.phonology.long_vowels:
                    last_l.nucleus = new_bv + "ː"
                    o_long = self.phonology.romanize_segment(new_bv + "ː")
                    # Strip thematic vowel from display stem
                    cut = len(self.phonology.romanize_segment(stem[-1].nucleus))
                    disp_stem = o_full_stem[:-cut] if cut < len(o_full_stem) else o_full_stem
                    return self.apply_phonological_rules(ls), disp_stem, o_long
                # Shift to contrasting vowel in inventory or lengthen via join
                alt_v = next((v for v in self.phonology.vowel_ipas if v != orig_bv), new_bv)
                first_r.nucleus = alt_v
                o_aff, _ = self.render_word(rs)

            orig_was_long = "ː" in last_l.nucleus
            new_nuc = first_r.nucleus
            if orig_was_long and "ː" not in new_nuc and len(new_nuc.replace("\u0303", "")) == 1 and (new_nuc + "ː") in self.phonology.long_vowels:
                new_nuc = new_nuc + "ː"
            last_l.nucleus = new_nuc
            last_l.coda = list(first_r.coda)
            if first_r.tone:
                last_l.tone = first_r.tone
            combined = ls + rs[1:]
            cut = len(self.phonology.romanize_segment(stem[-1].nucleus))
            disp_stem = o_full_stem[:-cut] if 0 < cut < len(o_full_stem) else o_full_stem
            return self.apply_phonological_rules(combined), disp_stem, o_aff

        # Consonant-final stem (or monosyllabic stem): clean resyllabification via join_morphemes!
        return self.join_morphemes(ls, rs), o_full_stem, o_aff

    def stress_index(self, syllables: list[Syllable]) -> int:
        n = len(syllables)
        if n <= 1:
            return 0
        st = self.resolved_config.stress
        if st == "none":
            return -1
        if st == "initial":
            return 0
        if st == "second":
            return 1
        if st == "ultimate":
            return n - 1
        if st == "penultimate":
            return max(0, n - 2)
        if st == "antepenultimate":
            return max(0, n - 3)
        if st == "weight_sensitive":
            # Latin/Arabic-style: stress rightmost heavy syllable among last 3, else penultimate/initial
            if syllables[-1].is_heavy() and len(syllables[-1].coda) >= 2:
                return n - 1
            if n >= 2 and syllables[-2].is_heavy():
                return n - 2
            if n >= 3:
                return n - 3
            return 0
        return 0

    def render_word(self, syllables: list[Syllable]) -> tuple[str, str]:
        """Render a syllable sequence to (orthography, ipa_string)."""
        if not syllables:
            return ("", "//")
        stress_idx = self.stress_index(syllables)
        ortho_parts: list[str] = []
        ipa_parts: list[str] = []

        for idx, syl in enumerate(syllables):
            # IPA syllable
            ipa_onset = "".join(syl.onset)
            ipa_nuc = syl.nucleus
            if syl.tone and syl.tone in TONE_IPA_MARK:
                # Attach combining tone mark to first vowel character
                ipa_nuc = ipa_nuc[0] + TONE_IPA_MARK[syl.tone] + ipa_nuc[1:]
            ipa_coda = "".join(syl.coda)
            ipa_syl = ipa_onset + ipa_nuc + ipa_coda
            if idx == stress_idx and len(syllables) > 1:
                ipa_syl = "ˈ" + ipa_syl
            ipa_parts.append(ipa_syl)

            # Orthographic syllable
            o_onset = "".join(self.phonology.romanize_segment(c) for c in syl.onset)
            o_nuc = self.phonology.romanize_segment(syl.nucleus)
            if syl.tone and syl.tone in TONE_ORTHO_MAP and self.phonology.orthography_style != "scholarly_ipa":
                # Apply tone diacritic to the primary vowel letter
                tmap = TONE_ORTHO_MAP[syl.tone]
                if o_nuc and o_nuc[0] in tmap:
                    o_nuc = tmap[o_nuc[0]] + o_nuc[1:]
            o_coda = "".join(self.phonology.romanize_segment(c) for c in syl.coda)
            ortho_parts.append(o_onset + o_nuc + o_coda)

        ortho = "".join(ortho_parts)
        # Clean up any accidental triple identical letters from digraph concatenation
        cleaned = []
        for ch in ortho:
            if len(cleaned) >= 2 and cleaned[-1] == ch and cleaned[-2] == ch:
                continue
            cleaned.append(ch)
        ortho = "".join(cleaned)
        ipa = "/" + ".".join(ipa_parts) + "/"
        return ortho, ipa

    # -----------------------------------------------------------------------
    # Surface Allophony Realization: Underlying /Phonemic/ -> Surface [Phonetic]
    # -----------------------------------------------------------------------

    def _apply_rule_ids_to_syllables(
        self,
        syllables: list[Syllable],
        rule_ids: list[str],
        stress_idx: int,
        prev_word_final_c: str | None = None,
        prev_word_ends_vowel: bool = False,
        next_word_init_c: str | None = None,
        next_word_starts_vowel: bool = False,
    ) -> list[Syllable]:
        """Run an ordered list of surface allophonic rules on a word's syllables."""
        if not syllables or not rule_ids:
            return [s.copy() for s in syllables]

        syls = [s.copy() for s in syllables]
        n = len(syls)
        front_vowels = {"i", "e", "y", "ø", "ɛ", "œ", "æ", "ɪ"}
        high_front_vowels = {"i", "y", "ɪ"}
        nasals = {"m", "n", "ŋ", "ɲ", "ɳ", "ɴ"}

        def _assimilate_nasal(nas: str, fol: str) -> str:
            if nas != "n":
                return nas
            c_obj = CONSONANT_DB.get(fol)
            if not c_obj:
                return nas
            if c_obj.place in ("bilabial", "labiodental"):
                return "m"
            if c_obj.place == "velar":
                return "ŋ"
            if c_obj.place in ("palatal", "postalveolar"):
                return "ɲ"
            if c_obj.place == "uvular":
                return "ɴ"
            return nas

        for rid in rule_ids:
            if rid == "nasal_place_assimilation":
                for i in range(n):
                    if not syls[i].coda:
                        continue
                    # Within a multi-C coda (e.g. -nk -> -ŋk, -np -> -mp)
                    if len(syls[i].coda) >= 2 and syls[i].coda[0] == "n":
                        syls[i].coda[0] = _assimilate_nasal("n", syls[i].coda[1])
                    # Across syllable boundary
                    if i + 1 < n and syls[i + 1].onset:
                        syls[i].coda[-1] = _assimilate_nasal(syls[i].coda[-1], syls[i + 1].onset[0])
                    # Across word boundary in connected speech
                    elif i == n - 1 and next_word_init_c:
                        syls[i].coda[-1] = _assimilate_nasal(syls[i].coda[-1], next_word_init_c)

            elif rid == "post_nasal_voicing":
                for i in range(n):
                    if syls[i].onset and syls[i].onset[0] in _POST_NASAL_VOICE:
                        if i > 0 and syls[i - 1].coda and syls[i - 1].coda[-1] in nasals:
                            syls[i].onset[0] = _POST_NASAL_VOICE[syls[i].onset[0]]
                        elif i == 0 and prev_word_final_c and prev_word_final_c in nasals:
                            syls[i].onset[0] = _POST_NASAL_VOICE[syls[i].onset[0]]
                    if len(syls[i].coda) >= 2 and syls[i].coda[0] in nasals and syls[i].coda[1] in _POST_NASAL_VOICE:
                        syls[i].coda[1] = _POST_NASAL_VOICE[syls[i].coda[1]]

            elif rid == "velar_palatal_fronting":
                vel_map = {"k": "c", "ɡ": "ɟ", "x": "ç"}
                for s in syls:
                    bv = s.base_vowel()
                    if bv in front_vowels and s.onset and s.onset[-1] in vel_map:
                        s.onset[-1] = vel_map[s.onset[-1]]

            elif rid == "alveolar_palatalization":
                pal_map = {"t": "t͡ɕ", "d": "d͡ʑ", "s": "ɕ", "z": "ʑ", "n": "ɲ", "l": "ʎ"}
                for s in syls:
                    bv = s.base_vowel()
                    if s.onset:
                        if len(s.onset) >= 2 and s.onset[-1] == "j" and s.onset[-2] in pal_map:
                            s.onset[-2] = pal_map[s.onset[-2]]
                        elif bv in high_front_vowels and s.onset[-1] in pal_map:
                            s.onset[-1] = pal_map[s.onset[-1]]

            elif rid == "initial_aspiration":
                asp_map = {"p": "pʰ", "t": "tʰ", "k": "kʰ"}
                for idx, s in enumerate(syls):
                    # Aspirate in word-initial or stressed onset, NOT after /s, ʃ/ (English spin/star!)
                    if not s.onset:
                        continue
                    if len(s.onset) >= 2 and s.onset[0] in ("s", "ʃ"):
                        continue
                    if (idx == 0 or idx == stress_idx) and s.onset[0] in asp_map:
                        s.onset[0] = asp_map[s.onset[0]]

            elif rid == "intervocalic_spirantization":
                for idx, s in enumerate(syls):
                    if len(s.onset) == 1 and s.onset[0] in _SPIRANTIZE_MAP:
                        intervoc = (idx > 0 and not syls[idx - 1].coda) or (idx == 0 and prev_word_ends_vowel)
                        if intervoc:
                            s.onset[0] = _SPIRANTIZE_MAP[s.onset[0]]

            elif rid == "intervocalic_flapping":
                for idx, s in enumerate(syls):
                    if len(s.onset) == 1 and s.onset[0] in ("t", "d"):
                        # Unstressed intervocalic alveolar stop -> flap [ɾ]
                        if idx > 0 and not syls[idx - 1].coda and idx != stress_idx:
                            s.onset[0] = "ɾ"
                # Word-final /t, d/ before vowel-initial next word in connected speech (English "get it" [ɡɛɾɪt]!)
                if next_word_starts_vowel and len(syls[-1].coda) == 1 and syls[-1].coda[0] in ("t", "d"):
                    syls[-1].coda[0] = "ɾ"

            elif rid == "intervocalic_voicing":
                for idx, s in enumerate(syls):
                    if len(s.onset) == 1 and s.onset[0] in _IV_VOICE_MAP:
                        intervoc = (idx > 0 and not syls[idx - 1].coda) or (idx == 0 and prev_word_ends_vowel)
                        if intervoc:
                            s.onset[0] = _IV_VOICE_MAP[s.onset[0]]

            elif rid == "dark_l_coda":
                for s in syls:
                    if s.coda:
                        s.coda = ["ɫ" if c == "l" else c for c in s.coda]

            elif rid == "coda_s_aspiration":
                for s in syls:
                    if s.coda:
                        s.coda = ["h" if c == "s" else c for c in s.coda]

            elif rid == "coda_r_vocalization":
                for s in syls:
                    if s.coda and s.coda[-1] in ("r", "ɾ"):
                        s.coda[-1] = "ɐ"

            elif rid == "word_final_devoicing":
                if syls[-1].coda:
                    # Devoice entire final obstruent cluster if applicable (e.g., -nd -> -nt, -z -> -s)
                    if syls[-1].coda[-1] in _DEVOICE_ALLO:
                        syls[-1].coda[-1] = _DEVOICE_ALLO[syls[-1].coda[-1]]

            elif rid == "unreleased_final_stops":
                if syls[-1].coda and syls[-1].coda[-1] in ("p", "t", "k") and not next_word_starts_vowel:
                    syls[-1].coda[-1] = syls[-1].coda[-1] + "̚"

            elif rid == "emphatic_uvular_backing":
                back_v = {"i": "ɪ", "e": "ɛ", "a": "ɑ", "u": "ɔ", "o": "ɔ"}
                for idx, s in enumerate(syls):
                    adj = set(s.onset) | set(s.coda)
                    if idx > 0 and syls[idx - 1].coda:
                        adj.add(syls[idx - 1].coda[-1])
                    if idx + 1 < n and syls[idx + 1].onset:
                        adj.add(syls[idx + 1].onset[0])
                    if adj & _BACK_TRIGGERS:
                        bv = s.base_vowel()
                        if bv in back_v and len(s.nucleus.replace("ː", "").replace("\u0303", "")) == 1:
                            s.nucleus = back_v[bv] + ("ː" if "ː" in s.nucleus else "") + ("\u0303" if "\u0303" in s.nucleus else "")

            elif rid == "regressive_vowel_nasalization":
                for s in syls:
                    if s.coda and s.coda[0] in nasals and "\u0303" not in s.nucleus:
                        raw = s.nucleus.replace("ː", "")
                        if len(raw) == 1:
                            s.nucleus = raw + "\u0303" + ("ː" if "ː" in s.nucleus else "")

            elif rid == "open_syllable_lengthening":
                if 0 <= stress_idx < n:
                    st_s = syls[stress_idx]
                    if not st_s.coda and "ː" not in st_s.nucleus and "ˑ" not in st_s.nucleus and len(st_s.nucleus.replace("\u0303", "")) == 1:
                        if n >= 2 and stress_idx < n - 1:
                            st_s.nucleus = st_s.nucleus + "ˑ"

            elif rid == "unstressed_vowel_reduction":
                if n >= 2 and stress_idx >= 0:
                    red_map = {"a": "ə", "e": "ə", "o": "ə", "ɛ": "ə", "ɔ": "ə", "æ": "ə", "i": "ɪ", "u": "ʊ"}
                    for idx, s in enumerate(syls):
                        if idx == stress_idx or "ː" in s.nucleus or "ˑ" in s.nucleus or "\u0303" in s.nucleus:
                            continue
                        raw = s.nucleus
                        if len(raw) == 1 and raw in red_map:
                            # Keep word-initial vowel slightly clearer unless 3+ syllables
                            if idx == 0 and n == 2 and not s.onset:
                                continue
                            s.nucleus = red_map[raw]

            elif rid == "high_vowel_devoicing":
                for idx, s in enumerate(syls):
                    if idx == stress_idx and n > 1:
                        continue
                    if s.nucleus in ("i", "u") and s.onset and s.onset[-1] in _VOICELESS_OBSTRUENTS:
                        fol_vless = (
                            (s.coda and s.coda[0] in _VOICELESS_OBSTRUENTS)
                            or (not s.coda and idx + 1 < n and syls[idx + 1].onset and syls[idx + 1].onset[0] in _VOICELESS_OBSTRUENTS)
                            or (not s.coda and idx == n - 1 and (not next_word_init_c or next_word_init_c in _VOICELESS_OBSTRUENTS))
                        )
                        if fol_vless:
                            s.nucleus = s.nucleus + "\u0325"  # combining ring below (i̥, u̥)

        return syls

    def _format_syllables_brackets(self, syllables: list[Syllable], stress_idx: int) -> str:
        parts: list[str] = []
        for idx, syl in enumerate(syllables):
            ipa_onset = "".join(syl.onset)
            ipa_nuc = syl.nucleus
            if syl.tone and syl.tone in TONE_IPA_MARK:
                ipa_nuc = ipa_nuc[0] + TONE_IPA_MARK[syl.tone] + ipa_nuc[1:]
            ipa_coda = "".join(syl.coda)
            ipa_syl = ipa_onset + ipa_nuc + ipa_coda
            if idx == stress_idx and len(syllables) > 1:
                ipa_syl = "ˈ" + ipa_syl
            parts.append(ipa_syl)
        return "[" + ".".join(parts) + "]"

    def render_phonetic(self, syllables: list[Syllable]) -> str:
        """Render the narrow surface phonetic transcription `[...]` applying active allophonic rules."""
        if not syllables:
            return "[]"
        stress_idx = self.stress_index(syllables)
        rule_ids = [r.id for r in self.allophonic_rules]
        surf = self._apply_rule_ids_to_syllables(syllables, rule_ids, stress_idx)
        return self._format_syllables_brackets(surf, stress_idx)

    def _parse_ipa_word_to_syllables(self, word_ipa: str) -> tuple[list[Syllable], int]:
        """Parse a Glossopoeia phonemic IPA word (e.g. `ˈta.ra` or `/ˈkan.do/`) into `(syllables, stress_idx)`."""
        raw = word_ipa.strip().strip("/[]")
        if not raw:
            return [], -1
        c_keys = sorted(CONSONANT_DB.keys(), key=len, reverse=True)
        v_keys = sorted(
            list(self.phonology.diphthongs)
            + list(self.phonology.long_vowels)
            + list(self.phonology.nasal_vowels)
            + list(VOWEL_DB.keys()),
            key=len,
            reverse=True,
        )
        tone_rev = {v: k for k, v in TONE_IPA_MARK.items() if v}

        syls: list[Syllable] = []
        stress_idx = -1
        for s_idx, chunk in enumerate(raw.split(".")):
            if not chunk:
                continue
            if chunk.startswith("ˈ"):
                stress_idx = s_idx
                chunk = chunk[1:]
            elif chunk.startswith("ˌ"):
                chunk = chunk[1:]
            # Extract combining tone mark if present
            tone = ""
            clean_chars: list[str] = []
            for ch in chunk:
                if ch in tone_rev and not tone:
                    tone = tone_rev[ch]
                else:
                    clean_chars.append(ch)
            s_str = "".join(clean_chars)

            onset: list[str] = []
            nucleus = ""
            coda: list[str] = []
            i = 0
            n = len(s_str)
            seen_vowel = False
            while i < n:
                if not seen_vowel:
                    # Check vowel first
                    v_hit = next((vk for vk in v_keys if s_str.startswith(vk, i)), None)
                    if v_hit:
                        nucleus = v_hit
                        i += len(v_hit)
                        seen_vowel = True
                        continue
                    c_hit = next((ck for ck in c_keys if s_str.startswith(ck, i)), None)
                    if c_hit:
                        onset.append(c_hit)
                        i += len(c_hit)
                        continue
                    onset.append(s_str[i])
                    i += 1
                else:
                    c_hit = next((ck for ck in c_keys if s_str.startswith(ck, i)), None)
                    if c_hit:
                        coda.append(c_hit)
                        i += len(c_hit)
                        continue
                    coda.append(s_str[i])
                    i += 1
            if not nucleus and onset:
                # Degenerate consonant-only fragment: keep intact
                syls.append(Syllable(onset=onset, nucleus="", coda=coda, tone=tone))
            else:
                syls.append(Syllable(onset=onset, nucleus=nucleus, coda=coda, tone=tone))
        if stress_idx == -1 and len(syls) == 1:
            stress_idx = 0
        return syls, stress_idx

    def apply_allophony_to_ipa_phrase(self, ipa_phrase: str) -> str:
        """
        Convert any phonemic IPA word or full sentence (`/ˈta.ra ˈkan.da./`) into its narrow
        surface phonetic `[...]` realization, including cross-word connected-speech allophony!
        """
        if not ipa_phrase or not ipa_phrase.strip():
            return "[]"
        raw = ipa_phrase.strip()
        # Handle pipe-separated passages cleanly clause by clause
        if " | " in raw:
            return " | ".join(self.apply_allophony_to_ipa_phrase(part) for part in raw.split(" | "))

        clean = raw.strip("/[]").strip()
        if not clean:
            return "[]"
        rule_ids = [r.id for r in self.allophonic_rules]
        if not rule_ids:
            return f"[{clean}]"

        tokens = clean.split()
        parsed_words: list[tuple[str, list[Syllable], int, str]] = []
        for tok in tokens:
            lead = ""
            trail = ""
            core = tok
            while core and core[0] in ("/", "[", "(", "«"):
                lead += core[0]
                core = core[1:]
            while core and core[-1] in ("/", "]", ".", ",", "!", "?", ";", ":", ")", "»"):
                trail = core[-1] + trail
                core = core[:-1]
            # Keep pure punctuation or hyphens as-is
            if not core:
                parsed_words.append((lead, [], -1, trail))
                continue
            syls, st_idx = self._parse_ipa_word_to_syllables(core)
            parsed_words.append(("", syls, st_idx, trail.replace("/", "").replace("]", "")))

        out_tokens: list[str] = []
        for idx, (lead, syls, st_idx, trail) in enumerate(parsed_words):
            if not syls:
                if lead or trail:
                    out_tokens.append(f"{lead}{trail}")
                continue
            # Inspect adjacent word across boundary (only if no hard punctuation pause separates them!)
            prev_c: str | None = None
            prev_ends_v = False
            if idx > 0 and parsed_words[idx - 1][1] and not any(p in parsed_words[idx - 1][3] for p in (".", "!", "?", ",", ";")):
                p_last = parsed_words[idx - 1][1][-1]
                if p_last.coda:
                    prev_c = p_last.coda[-1]
                elif p_last.nucleus:
                    prev_ends_v = True

            next_c: str | None = None
            next_starts_v = False
            if idx + 1 < len(parsed_words) and parsed_words[idx + 1][1] and not any(p in trail for p in (".", "!", "?", ",", ";")):
                n_first = parsed_words[idx + 1][1][0]
                if n_first.onset:
                    next_c = n_first.onset[0]
                elif n_first.nucleus:
                    next_starts_v = True

            surf = self._apply_rule_ids_to_syllables(
                syls,
                rule_ids,
                st_idx,
                prev_word_final_c=prev_c,
                prev_word_ends_vowel=prev_ends_v,
                next_word_init_c=next_c,
                next_word_starts_vowel=next_starts_v,
            )
            w_str = self._format_syllables_brackets(surf, st_idx).strip("[]")
            out_tokens.append(f"{w_str}{trail}")

        return "[" + " ".join(out_tokens) + "]"

    def populate_allophony_examples(self, lexemes: list[Any], max_per_rule: int = 3) -> None:
        """Scan the generated lexicon to find crisp real-word examples for every active allophonic rule & positional asymmetry."""
        self.allophony_examples = {r.id: [] for r in self.allophonic_rules}
        if not lexemes:
            return

        # Prioritize short, readable core words first
        candidates = sorted(lexemes[:1200], key=lambda x: (len(x.syllables), x.rank))
        all_rids = [r.id for r in self.allophonic_rules]
        for r in self.allophonic_rules:
            found: list[dict[str, str]] = []
            seen_o: set[str] = set()
            rids_without = [x for x in all_rids if x != r.id]
            for lex in candidates:
                if len(found) >= max_per_rule:
                    break
                if lex.ortho in seen_o or not lex.syllables:
                    continue
                st_idx = self.stress_index(lex.syllables)
                full_str = lex.phonetic_ipa or self.render_phonetic(lex.syllables)
                without_syls = self._apply_rule_ids_to_syllables(lex.syllables, rids_without, st_idx)
                without_str = self._format_syllables_brackets(without_syls, st_idx)
                if full_str != without_str:
                    seen_o.add(lex.ortho)
                    found.append({
                        "word": lex.ortho,
                        "gloss": lex.gloss,
                        "phonemic": lex.ipa,
                        "phonetic": full_str,
                    })
            self.allophony_examples[r.id] = found

        # Positional asymmetry examples from the lexicon
        pos_ex: dict[str, list[dict[str, str]]] = {
            "initial_only_clusters": [],
            "final_only_clusters": [],
            "medial_only_ng": [],
        }
        init_only = set(self.positional_profile.get("initial_only_clusters", []))
        final_only = set(self.positional_profile.get("final_only_clusters", []))
        has_init_ng_ban = "*#ŋ" in self.positional_profile.get("initial_bans", [])

        for lex in candidates:
            if not lex.syllables:
                continue
            first_on = "".join(lex.syllables[0].onset)
            last_co = "".join(lex.syllables[-1].coda)
            if init_only and first_on in init_only and len(pos_ex["initial_only_clusters"]) < 4:
                pos_ex["initial_only_clusters"].append({
                    "word": lex.ortho, "gloss": lex.gloss, "phonemic": lex.ipa, "phonetic": lex.phonetic_ipa,
                })
            if final_only and last_co in final_only and len(pos_ex["final_only_clusters"]) < 4:
                pos_ex["final_only_clusters"].append({
                    "word": lex.ortho, "gloss": lex.gloss, "phonemic": lex.ipa, "phonetic": lex.phonetic_ipa,
                })
            if has_init_ng_ban and len(pos_ex["medial_only_ng"]) < 4:
                if any("ŋ" in s.onset for s in lex.syllables[1:]) or any("ŋ" in s.coda for s in lex.syllables):
                    pos_ex["medial_only_ng"].append({
                        "word": lex.ortho, "gloss": lex.gloss, "phonemic": lex.ipa, "phonetic": lex.phonetic_ipa,
                    })
        self.positional_examples = pos_ex

    def target_syllables_for_rank(self, rank: int, pos: str, rng: SeededRNG, is_core: bool = False) -> int:
        """
        Nettle (1995) + Zipf (1949) + Piantadosi et al. (2011) Word-Length Calibration:
          - Effective root length inversely tracks bits_per_syllable H_syl
          - High-frequency & Swadesh core words are systematically shorter (1-2 syl) than rare words (2-3 syl)!
        """
        if pos in ("PRON", "DET", "ADP", "CONJ"):
            return 1 if self.bits_per_syllable >= 7.5 else (1 if rng.bernoulli(0.75) else 2)
        if pos in ("NUM", "INTJ"):
            return 1 if rng.bernoulli(0.65) else 2

        # Tonal Sinitic/SE-Asian style: predominantly crisp monosyllabic roots (compounds form 2-syl words!)
        if self.resolved_config.tone in ("contour", "three_level") and self.resolved_config.syllable_complexity == "simple":
            p_one = 0.88 if rank < 1500 else (0.70 if rank < 4000 else 0.48)
            return 1 if rng.bernoulli(p_one) else 2

        # Small pure-CV open-syllable languages (Polynesian/Oceanic): 2-3 syllables
        if self.resolved_config.coda_restriction == "none_open" and self.bits_per_syllable < 8.0:
            if is_core or rank <= 450:
                return 2 if rng.bernoulli(0.78) else 3
            return 2 if rng.bernoulli(0.45) else 3

        # Swadesh / Core basic vocabulary (sun, moon, water, fire, king, sword, wolf, teach...): crisp 1-2 syl!
        if is_core or rank <= 450:
            p_one = 0.42 if self.bits_per_syllable >= 10.5 else 0.25
            return 1 if rng.bernoulli(p_one) else 2

        # Baseline expected syllables for general content roots (capped at 3 so derived forms stay crisp!)
        base_len = 18.2 / max(6.5, self.bits_per_syllable)
        freq_factor = (math.log10(max(10, rank)) - 2.8) * 0.36
        expected = max(1.25, min(2.85, base_len + freq_factor))

        low = max(1, int(math.floor(expected)))
        high = min(3, low + 1)
        frac = expected - low
        return high if rng.bernoulli(frac) else low

    def to_summary_dict(self) -> dict[str, Any]:
        cfg = self.resolved_config
        sample_onsets = ["".join(o) for o in (self.initial_onsets or self.valid_onsets) if len(o) >= 2][:16]
        sample_codas = ["".join(c) for c in (self.final_codas or self.valid_codas)][:18]
        return {
            "syllable_complexity": cfg.syllable_complexity,
            "onset_clusters": cfg.onset_clusters,
            "coda_restriction": cfg.coda_restriction,
            "min_sonority_distance": cfg.min_sonority_distance,
            "hiatus_strategy": cfg.hiatus_strategy,
            "stress": cfg.stress,
            "tone": cfg.tone,
            "tones": self.tones,
            "vowel_harmony": cfg.vowel_harmony,
            "neutral_vowels": sorted(self.neutral_vowels),
            "allophony_depth": cfg.allophony_depth,
            "positional_asymmetry": cfg.positional_asymmetry,
            "rules": {
                "nasal_assimilation": cfg.nasal_assimilation,
                "voicing_assimilation": cfg.voicing_assimilation,
                "palatalization": cfg.palatalization,
                "intervocalic_lenition": cfg.intervocalic_lenition,
                "final_devoicing": cfg.final_devoicing,
                "unstressed_syncope": cfg.unstressed_syncope,
            },
            "orthography": self.phonology.orthography_style,
            "sound_symbolism": cfg.sound_symbolism,
            "bits_per_syllable": round(self.bits_per_syllable, 2),
            "num_valid_onsets": len(self.valid_onsets),
            "num_valid_codas": len(self.valid_codas),
            "sample_onset_clusters": sample_onsets,
            "sample_codas": sample_codas,
            "allophonic_rules": [
                {
                    "id": r.id,
                    "name": r.name,
                    "notation": r.notation,
                    "environment": r.environment,
                    "parallels": r.parallels,
                    "cross_word": r.cross_word,
                    "examples": self.allophony_examples.get(r.id, []),
                }
                for r in self.allophonic_rules
            ],
            "positional_profile": {
                **self.positional_profile,
                "examples": self.positional_examples,
            },
        }


def _build_harmony_tables(vh: str, vowels: list[Vowel]) -> tuple[dict[str, dict[str, str]], set[str]]:
    """Construct linguistically realistic vowel harmony mapping tables for the language's actual vowels."""
    v_set = {v.ipa for v in vowels}
    if vh == "none":
        return {}, set()

    if vh == "front_back":
        # Classic Uralic/Turkic front-back harmony; /i/ is neutral/transparent if no central/back unrounded counterpart exists
        neutral = set()
        if "i" in v_set and "ɯ" not in v_set and "ɨ" not in v_set:
            neutral.add("i")
        if "e" in v_set and "a" in v_set and "æ" in v_set and len(v_set) >= 7:
            neutral.add("e")
        front_map: dict[str, str] = {}
        back_map: dict[str, str] = {}
        pair_candidates = [
            ("a", "æ"), ("a", "e"), ("a", "ɛ"),
            ("o", "ø"), ("o", "e"), ("ɔ", "ɛ"),
            ("u", "y"), ("u", "i"), ("ʊ", "ɪ"),
            ("ɯ", "i"), ("ɨ", "i"), ("ɑ", "æ"), ("ɑ", "e"),
        ]
        for b_v, f_v in pair_candidates:
            if b_v in v_set and f_v in v_set:
                front_map.setdefault(b_v, f_v)
                back_map.setdefault(f_v, b_v)
        for v in v_set:
            front_map.setdefault(v, v)
            back_map.setdefault(v, v)
        return {"front": front_map, "back": back_map}, neutral

    if vh == "rounding":
        round_map, unround_map = {}, {}
        for u_v, r_v in [("i", "y"), ("e", "ø"), ("ɛ", "œ"), ("a", "o"), ("ɨ", "u"), ("ɯ", "u")]:
            if u_v in v_set and r_v in v_set:
                round_map.setdefault(u_v, r_v)
                unround_map.setdefault(r_v, u_v)
        for v in v_set:
            round_map.setdefault(v, v)
            unround_map.setdefault(v, v)
        return {"round": round_map, "unround": unround_map}, set()

    if vh == "atr":
        plus_map, minus_map = {}, {}
        for p_v, m_v in [("i", "ɪ"), ("e", "ɛ"), ("o", "ɔ"), ("u", "ʊ"), ("e", "a"), ("o", "a")]:
            if p_v in v_set and m_v in v_set:
                plus_map.setdefault(m_v, p_v)
                minus_map.setdefault(p_v, m_v)
        neutral = {"a"} if "a" in v_set and len(v_set) >= 7 else set()
        for v in v_set:
            plus_map.setdefault(v, v)
            minus_map.setdefault(v, v)
        return {"plus_atr": plus_map, "minus_atr": minus_map}, neutral

    if vh == "height":
        high_map, low_map = {}, {}
        for l_v, h_v in [("e", "i"), ("ɛ", "i"), ("o", "u"), ("ɔ", "u"), ("a", "e")]:
            if l_v in v_set and h_v in v_set:
                high_map.setdefault(l_v, h_v)
                low_map.setdefault(h_v, l_v)
        for v in v_set:
            high_map.setdefault(v, v)
            low_map.setdefault(v, v)
        return {"high": high_map, "low_mid": low_map}, set()

    return {}, set()


def generate_phonotactics(
    config: LanguageConfig,
    phonology: PhonologySystem,
    rng: SeededRNG,
) -> PhonotacticSystem:
    """Build Layer 2 syllable templates, SSP clusters, prosody, harmony, and sandhi."""
    root_rng = rng
    rng = root_rng.fork("resolve")
    pt = config.phonotactics.model_copy(deep=True)
    pt.orthography = phonology.orthography_style  # Sync with Layer 1
    aesthetic = phonology.aesthetic_profile

    # 1. Resolve Syllable Complexity (WALS 12A: Simple 13%, Moderate 56%, Complex 31%)
    if pt.syllable_complexity == "auto":
        # Small consonant inventories correlate with simpler syllables (Maddieson 2006)
        n_c = len(phonology.consonants)
        if n_c <= 14:
            pt.syllable_complexity = rng.weighted_choice({"simple": 0.55, "moderate": 0.40, "complex": 0.05})
        elif n_c <= 24:
            pt.syllable_complexity = rng.weighted_choice({"simple": 0.14, "moderate": 0.62, "complex": 0.24})
        else:
            pt.syllable_complexity = rng.weighted_choice({"moderate": 0.45, "complex": 0.42, "very_complex": 0.13})

    if pt.onset_clusters == "auto":
        pt.onset_clusters = {
            "simple": "none",
            "moderate": rng.weighted_choice({"none": 0.40, "glide_only": 0.35, "obstruent_liquid": 0.25}),
            "complex": rng.weighted_choice({"obstruent_liquid": 0.50, "sibilant_plus": 0.38, "free_ssp": 0.12}),
            "very_complex": rng.weighted_choice({"sibilant_plus": 0.55, "free_ssp": 0.45}),
        }[pt.syllable_complexity]

    if pt.coda_restriction == "auto":
        pt.coda_restriction = {
            "simple": rng.weighted_choice({"none_open": 0.65, "nasals_only": 0.35}),
            "moderate": rng.weighted_choice({"nasals_only": 0.22, "sonorants_only": 0.46, "unrestricted": 0.32}),
            "complex": rng.weighted_choice({"sonorants_only": 0.25, "unrestricted": 0.45, "clusters": 0.30}),
            "very_complex": "clusters",
        }[pt.syllable_complexity]

    if pt.min_sonority_distance == "auto":
        pt.min_sonority_distance = 3 if pt.syllable_complexity in ("simple", "moderate") else 2

    if pt.hiatus_strategy == "auto":
        pt.hiatus_strategy = rng.weighted_choice({
            "glide_epenthesis": 0.42,
            "vowel_elision": 0.28,
            "coalescence": 0.16,
            "allow": 0.14,
        })

    # 2. Tone & Stress (WALS 13A Tone correlated with Syllable Complexity!)
    if pt.tone == "auto":
        if pt.syllable_complexity == "simple":
            pt.tone = rng.weighted_choice({"none": 0.55, "two_level": 0.18, "contour": 0.17, "pitch_accent": 0.10})
        elif pt.syllable_complexity == "moderate":
            pt.tone = rng.weighted_choice({"none": 0.72, "two_level": 0.12, "three_level": 0.05, "pitch_accent": 0.11})
        else:
            pt.tone = rng.weighted_choice({"none": 0.88, "pitch_accent": 0.08, "two_level": 0.04})

    if pt.stress == "auto":
        if pt.tone in ("contour", "three_level"):
            pt.stress = "none"
        else:
            # WALS 14A/15A empirical weights
            pt.stress = rng.weighted_choice({
                "penultimate": 0.30,
                "initial": 0.28,
                "weight_sensitive": 0.22,
                "ultimate": 0.12,
                "antepenultimate": 0.05,
                "second": 0.03,
            })

    # 3. Vowel Harmony & Morphophonological Sandhi
    if pt.vowel_harmony == "auto":
        v_sys = phonology.resolved_config.vowel_system
        if v_sys in ("7_front_rounded", "8_front_rounded"):
            pt.vowel_harmony = rng.weighted_choice({"front_back": 0.65, "rounding": 0.15, "none": 0.20})
        elif v_sys in ("7_atr_mid", "9_rich"):
            pt.vowel_harmony = rng.weighted_choice({"atr": 0.55, "none": 0.45})
        elif aesthetic in ("melodic_elvish", "steppe_harmonic"):
            pt.vowel_harmony = rng.weighted_choice({"front_back": 0.55, "height": 0.15, "none": 0.30})
        else:
            pt.vowel_harmony = rng.weighted_choice({"none": 0.78, "front_back": 0.10, "height": 0.06, "rounding": 0.06})

    if pt.nasal_assimilation == "auto":
        pt.nasal_assimilation = rng.bernoulli(0.78)
    if pt.voicing_assimilation == "auto":
        pt.voicing_assimilation = rng.bernoulli(0.55)
    if pt.palatalization == "auto":
        pt.palatalization = rng.bernoulli(0.45)
    if pt.intervocalic_lenition == "auto":
        pt.intervocalic_lenition = rng.bernoulli(0.32)
    if pt.final_devoicing == "auto":
        pt.final_devoicing = rng.bernoulli(0.30)
    if pt.unstressed_syncope == "auto":
        pt.unstressed_syncope = rng.bernoulli(0.28)
    if pt.allophony_depth == "auto":
        pt.allophony_depth = rng.weighted_choice({"minimal": 0.16, "moderate": 0.56, "rich": 0.28})
    if pt.positional_asymmetry == "auto":
        pt.positional_asymmetry = rng.weighted_choice({
            "symmetric": 0.14,
            "moderate": 0.50,
            "strong": 0.36,
        })
    if pt.sound_symbolism == "auto":
        pt.sound_symbolism = 0.35

    # -----------------------------------------------------------------------
    # 4. Build SSP-Validated Onsets, Nuclei, Codas, Positional Asymmetries & Allophony
    # -----------------------------------------------------------------------
    rng = root_rng.fork("build")
    cons = phonology.consonants
    c_set = set(phonology.consonant_ipas)
    cw = phonology.c_weights
    valid_onsets: list[list[str]] = []
    onset_weights: list[float] = []

    # Positional onset tracking:
    # Word-initial /ŋ/ is banned in ~75% of languages with /ŋ/ (Maddieson WALS 9A: English, German, Mandarin),
    # while remaining fully legal word-medially!
    ban_initial_ng = ("ŋ" in c_set) and (pt.positional_asymmetry != "symmetric") and rng.bernoulli(0.78)
    ban_initial_tap = ("ɾ" in c_set and "r" in c_set) and (pt.positional_asymmetry == "strong")

    initial_onsets: list[list[str]] = []
    initial_onset_weights: list[float] = []
    medial_onsets: list[list[str]] = []
    medial_onset_weights: list[float] = []

    for c in cons:
        w_c = cw.get(c.ipa, 1.0)
        valid_onsets.append([c.ipa])
        onset_weights.append(w_c)
        medial_onsets.append([c.ipa])
        medial_onset_weights.append(w_c)
        if c.ipa == "ŋ" and ban_initial_ng:
            continue
        if c.ipa == "ɾ" and ban_initial_tap:
            continue
        initial_onsets.append([c.ipa])
        initial_onset_weights.append(w_c)

    initial_only_clusters: list[str] = []

    # Onset Clusters governed by Clements (1990) Sonority Sequencing Principle
    if pt.onset_clusters != "none":
        msd = pt.min_sonority_distance
        cluster_scale = 0.14 if pt.syllable_complexity == "moderate" else 0.22
        clean_liquids = {"r", "ɾ", "ɹ", "l"}
        clean_glides = {"j", "w"}
        clean_c1_stops = {"p", "b", "t", "d", "k", "ɡ", "f", "v", "θ", "s"}
        for c1 in cons:
            # Disallow awkward C1 segments in onset clusters (no glottals/uvulars/pharyngeals/velar fricatives/nasals)
            if c1.ipa in ("ʔ", "h", "ŋ", "ɲ", "x", "χ", "ɣ", "ʁ", "ħ", "ʕ", "ʒ", "ɬ") or c1.laryngeal in ("ejective", "breathy") or c1.secondary != "none":
                continue
            for c2 in cons:
                if c1.ipa == c2.ipa or c2.ipa in ("ʔ", "h", "r̥", "ʎ", "ɭ", "ɽ", "ŋ", "ɲ") or c2.laryngeal != "plain" or c2.secondary != "none":
                    continue
                # Avoid labial + /w/ and palatal + /j/ OCP violations
                if c2.ipa == "w" and c1.place in ("bilabial", "labiodental", "labial_velar"):
                    continue
                if c2.ipa == "j" and c1.place in ("palatal", "postalveolar", "bilabial", "labiodental"):
                    continue
                # Avoid English-banned coronal stop + lateral (/tl/, /dl/) unless very complex
                if c1.ipa in ("t", "d") and c2.ipa == "l" and pt.syllable_complexity != "very_complex":
                    continue

                ok = False
                is_s_appendix = False
                if pt.onset_clusters == "glide_only":
                    ok = c2.ipa in clean_glides and c1.ipa in ("t", "d", "k", "ɡ", "n", "l", "s", "m", "p", "pʰ", "tʰ", "kʰ")
                elif pt.onset_clusters == "obstruent_liquid":
                    ok = (
                        c1.ipa in clean_c1_stops
                        and c2.ipa in clean_liquids
                        and (c2.sonority - c1.sonority) >= max(2.0, msd - 0.3)
                    )
                elif pt.onset_clusters == "sibilant_plus":
                    if c1.ipa in clean_c1_stops and c2.ipa in clean_liquids and (c2.sonority - c1.sonority) >= 2.0:
                        ok = True
                    elif c1.ipa == "s" and c2.ipa in ("p", "t", "k", "m", "n", "l", "w"):
                        ok = True
                        if c2.ipa in ("p", "t", "k"):
                            is_s_appendix = True
                elif pt.onset_clusters == "free_ssp":
                    ok = (
                        c1.laryngeal == "plain"
                        and c1.ipa in (clean_c1_stops | {"ʃ", "z"})
                        and (c2.sonority - c1.sonority) >= msd
                        and c2.ipa in (clean_liquids | clean_glides | {"m", "n"})
                        and not (c1.place == "bilabial" and c2.ipa == "m")
                    )

                if ok:
                    pair = [c1.ipa, c2.ipa]
                    w = math.sqrt(cw.get(c1.ipa, 1.0) * cw.get(c2.ipa, 1.0)) * cluster_scale
                    valid_onsets.append(pair)
                    onset_weights.append(w)
                    initial_onsets.append(pair)
                    initial_onset_weights.append(w)
                    # Sibilant+stop SSP-violating appendices (sp-, st-, sk-) are restricted to WORD-INITIAL position
                    # when positional asymmetry is active (classic Germanic/English/Greek/Italian edge asymmetry!)
                    if is_s_appendix and pt.positional_asymmetry != "symmetric":
                        initial_only_clusters.append("".join(pair))
                    else:
                        medial_onsets.append(pair)
                        medial_onset_weights.append(w * (0.65 if pt.positional_asymmetry == "strong" else 0.85))

    # Extra Word-Initial-Only Sibilant Appendices (sp-, st-, sk-, ʃp-, ʃt-) in strong asymmetry + complex languages!
    if pt.positional_asymmetry == "strong" and pt.syllable_complexity in ("complex", "very_complex") and pt.onset_clusters != "none":
        app_cands = [("s", "p"), ("s", "t"), ("s", "k")]
        if "ʃ" in c_set:
            app_cands += [("ʃ", "p"), ("ʃ", "t")]
        existing_init = {tuple(o) for o in initial_onsets}
        for c1_i, c2_i in app_cands:
            if c1_i in c_set and c2_i in c_set and (c1_i, c2_i) not in existing_init:
                pair = [c1_i, c2_i]
                w = math.sqrt(cw.get(c1_i, 1.0) * cw.get(c2_i, 1.0)) * 0.24
                initial_onsets.append(pair)
                initial_onset_weights.append(w)
                valid_onsets.append(pair)
                onset_weights.append(w * 0.5)
                initial_only_clusters.append(c1_i + c2_i)

    # Nuclei (base vowels + long vowels + nasal vowels + diphthongs)
    valid_nuclei: list[str] = []
    nucleus_weights: list[float] = []
    for v in phonology.vowels:
        valid_nuclei.append(v.ipa)
        nucleus_weights.append(phonology.v_weights.get(v.ipa, 1.0))
    for lv in phonology.long_vowels:
        valid_nuclei.append(lv)
        nucleus_weights.append(phonology.v_weights.get(lv.rstrip("ː"), 1.0) * 0.28)
    for nv in phonology.nasal_vowels:
        valid_nuclei.append(nv)
        nucleus_weights.append(phonology.v_weights.get(nv.replace("\u0303", ""), 1.0) * 0.24)
    for d in phonology.diphthongs:
        valid_nuclei.append(d)
        nucleus_weights.append(0.24)

    # Codas governed by coda_restriction, falling-sonority SSP & Positional Asymmetry (medial vs word-final!)
    valid_codas: list[list[str]] = []
    coda_weights: list[float] = []
    medial_codas: list[list[str]] = []
    medial_coda_weights: list[float] = []
    final_codas: list[list[str]] = []
    final_coda_weights: list[float] = []
    final_only_clusters: list[str] = []
    final_bans: list[str] = []
    final_coda_style = "open_only" if pt.coda_restriction == "none_open" else "unrestricted"

    if "h" in c_set:
        final_bans.append("*h#")
    if "ʔ" in c_set:
        final_bans.append("*ʔ#")

    if pt.coda_restriction != "none_open":
        single_codas: list[Consonant] = []
        for c in cons:
            if c.ipa in ("h", "j", "w", "ʔ") or c.secondary != "none" or c.laryngeal in ("aspirated", "breathy"):
                continue
            if pt.coda_restriction == "nasals_only":
                if c.manner == "nasal":
                    single_codas.append(c)
            elif pt.coda_restriction == "sonorants_only":
                if c.manner in ("nasal", "lateral", "trill", "tap") or c.ipa in ("s", "θ"):
                    single_codas.append(c)
            else:
                single_codas.append(c)

        # Decide word-final coda asymmetry style
        coronal_sonorant_final = False
        extrametrical_final_appendix = False
        if pt.positional_asymmetry == "strong":
            if pt.coda_restriction in ("unrestricted", "clusters"):
                # Either Germanic extrametrical coronal appendix (-st, -nt, -nd, -lt, -rt) OR Spanish/Finnish/Greek coronal-only finals!
                if pt.syllable_complexity in ("complex", "very_complex"):
                    extrametrical_final_appendix = True
                    final_coda_style = "extrametrical_coronal_appendix"
                else:
                    coronal_sonorant_final = True
                    final_coda_style = "coronal_sonorant_only"
                    final_bans.append("*C[labial/velar]#")
            elif pt.coda_restriction == "nasals_only":
                final_coda_style = "neutralized_nasal_only"
                if "m" in c_set and ("n" in c_set or "ŋ" in c_set):
                    final_bans.append("*m#")
            else:
                final_coda_style = "sonorant_coronal_final"
        elif pt.positional_asymmetry == "moderate":
            final_coda_style = "lighter_medial_codas"

        for c in single_codas:
            w = cw.get(c.ipa, 1.0)
            if c.manner in ("nasal", "lateral", "trill", "tap") or c.ipa == "s":
                w *= 1.55
            valid_codas.append([c.ipa])
            coda_weights.append(w)

            # Medial codas favor sonorants & sibilants (cleaner syllable contacts!)
            if pt.positional_asymmetry == "symmetric" or c.manner in ("nasal", "lateral", "trill", "tap") or c.ipa in ("s", "ʃ", "θ", "x") or len(single_codas) <= 4:
                medial_codas.append([c.ipa])
                medial_coda_weights.append(w)
            else:
                medial_codas.append([c.ipa])
                medial_coda_weights.append(w * 0.45)

            # Final codas respect positional final bans (e.g., Spanish/Finnish coronal-only, Japanese *m#)
            allow_final = True
            if coronal_sonorant_final and c.place not in ("alveolar", "dental", "postalveolar"):
                allow_final = False
            if final_coda_style == "neutralized_nasal_only" and c.ipa == "m" and any(x.ipa in ("n", "ŋ") for x in single_codas):
                allow_final = False
            if allow_final:
                final_codas.append([c.ipa])
                final_coda_weights.append(w)

        if not final_codas:
            final_codas = list(valid_codas)
            final_coda_weights = list(coda_weights)

        if pt.coda_restriction == "clusters" or extrametrical_final_appendix:
            # Falling sonority codas (sonorant -> obstruent, or fricative -> voiceless stop)
            existing_final = {tuple(x) for x in final_codas}
            for c1 in single_codas:
                if c1.manner not in ("nasal", "lateral", "trill", "tap", "fricative"):
                    continue
                for c2 in single_codas:
                    if c1.ipa == c2.ipa or c2.laryngeal != "plain":
                        continue
                    ok = False
                    if c1.manner == "nasal" and c2.manner in ("plosive", "fricative") and c1.place == c2.place:
                        ok = True
                    elif c1.manner in ("lateral", "trill", "tap") and c2.manner in ("plosive", "fricative", "nasal"):
                        ok = True
                    elif c1.ipa == "s" and c2.ipa in ("t", "k", "p"):
                        ok = True
                    if ok and (c1.ipa, c2.ipa) not in existing_final:
                        pair = [c1.ipa, c2.ipa]
                        w_cl = math.sqrt(cw.get(c1.ipa, 1.0) * cw.get(c2.ipa, 1.0)) * 0.25
                        valid_codas.append(pair)
                        coda_weights.append(w_cl)
                        final_codas.append(pair)
                        final_coda_weights.append(w_cl)
                        existing_final.add((c1.ipa, c2.ipa))
                        # When positional asymmetry is moderate/strong, 2-C coda clusters appear WORD-FINALLY only!
                        if pt.positional_asymmetry == "symmetric":
                            medial_codas.append(pair)
                            medial_coda_weights.append(w_cl * 0.5)
                        else:
                            final_only_clusters.append(c1.ipa + c2.ipa)

    # Tones
    tone_map = {
        "none": ([], []),
        "two_level": (["H", "L"], [0.5, 0.5]),
        "three_level": (["H", "M", "L"], [0.33, 0.34, 0.33]),
        "contour": (["H", "L", "R", "F"], [0.28, 0.24, 0.24, 0.24]),
        "pitch_accent": (["", "H"], [0.68, 0.32]),
    }
    tones, tone_weights = tone_map[pt.tone]

    # 5. Compute Effective Bits Per Syllable H_syl (Nettle 1995; Pellegrino et al. 2011)
    def shannon_entropy(ws: list[float]) -> float:
        tot = sum(ws)
        if tot <= 0:
            return 0.0
        return -sum((w / tot) * math.log2(w / tot) for w in ws if w > 0)

    h_onset = shannon_entropy(onset_weights)
    h_nuc = shannon_entropy(nucleus_weights)
    coda_eff = 0.0
    if valid_codas:
        p_coda = {"nasals_only": 0.34, "sonorants_only": 0.42, "unrestricted": 0.46, "clusters": 0.56}.get(pt.coda_restriction, 0.35)
        coda_eff = p_coda * shannon_entropy(coda_weights) + shannon_entropy([p_coda, 1.0 - p_coda])
    h_tone = shannon_entropy(tone_weights) if tones else 0.0
    bits_per_syllable = max(5.5, h_onset + h_nuc + coda_eff + h_tone)

    # Epenthetic defaults
    v_set = set(phonology.vowel_ipas)
    epenthetic_vowel = next((v for v in ("ə", "e", "a", "i", "ɨ") if v in v_set), phonology.vowels[0].ipa)
    glide_epenthesis_c = next((c for c in ("j", "w", "h", "r", "l", "n") if c in c_set), phonology.consonants[0].ipa)

    # Phonaesthetic characteristic stem endings (creates unmistakable family cohesion!)
    son_codas = [c[0] for c in final_codas if len(c) == 1 and CONSONANT_DB[c[0]].manner in ("nasal", "lateral", "trill", "tap")]
    v_pool = [v.ipa for v in phonology.vowels if v.ipa in ("a", "e", "i", "o", "u")] or phonology.vowel_ipas
    sig_n = rng.sample(son_codas + v_pool, k=min(3, len(son_codas + v_pool)))
    sig_v = rng.sample(v_pool, k=min(2, len(v_pool)))

    harmony_pairs, neutral_vowels = _build_harmony_tables(pt.vowel_harmony, phonology.vowels)

    # 6. Select Active Surface Allophonic Rules (/phoneme/ -> [allophone])
    allo_rng = root_rng.fork("allophony")
    allophonic_rules = select_allophonic_rules(phonology, pt, final_codas, allo_rng)

    initial_bans: list[str] = []
    if ban_initial_ng:
        initial_bans.append("*#ŋ")
    if ban_initial_tap:
        initial_bans.append("*#ɾ")

    positional_profile: dict[str, Any] = {
        "asymmetry_level": pt.positional_asymmetry,
        "initial_onset_count": len(initial_onsets),
        "medial_onset_count": len(medial_onsets),
        "medial_coda_count": len(medial_codas),
        "final_coda_count": len(final_codas),
        "initial_only_clusters": sorted(set(initial_only_clusters))[:12],
        "final_only_clusters": sorted(set(final_only_clusters))[:14],
        "initial_bans": initial_bans,
        "final_bans": final_bans,
        "final_coda_style": final_coda_style,
        "sample_initial_onsets": ["".join(o) for o in initial_onsets if len(o) >= 2][:12],
        "sample_medial_onsets": ["".join(o) for o in medial_onsets if len(o) >= 2][:12],
        "sample_medial_codas": ["".join(c) for c in medial_codas][:12],
        "sample_final_codas": ["".join(c) for c in final_codas][:14],
    }

    return PhonotacticSystem(
        phonology=phonology,
        resolved_config=pt,
        valid_onsets=valid_onsets,
        onset_weights=onset_weights,
        valid_codas=valid_codas,
        coda_weights=coda_weights,
        valid_nuclei=valid_nuclei,
        nucleus_weights=nucleus_weights,
        tones=tones,
        tone_weights=tone_weights,
        bits_per_syllable=bits_per_syllable,
        epenthetic_vowel=epenthetic_vowel,
        glide_epenthesis_c=glide_epenthesis_c,
        signature_noun_endings=sig_n,
        signature_verb_endings=sig_v,
        harmony_pairs=harmony_pairs,
        neutral_vowels=neutral_vowels,
        initial_onsets=initial_onsets,
        initial_onset_weights=initial_onset_weights,
        medial_onsets=medial_onsets,
        medial_onset_weights=medial_onset_weights,
        medial_codas=medial_codas,
        medial_coda_weights=medial_coda_weights,
        final_codas=final_codas,
        final_coda_weights=final_coda_weights,
        positional_profile=positional_profile,
        allophonic_rules=allophonic_rules,
    )
