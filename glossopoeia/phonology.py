"""Layer 1: Coherent Phonological Inventory Generation & PHOIBLE/Dispersion Theory Evaluation.

Grounded in:
  - Maddieson (1984) *Patterns of Sounds* & UPSID; WALS Ch. 1-11
  - Moran & McCloy (2019) PHOIBLE 2.0
  - Liljencrants & Lindblom (1972), Lindblom (1986), Lindblom & Maddieson (1988) Adaptive Dispersion Theory
  - Clements (2003, 2009) Feature Economy
  - Ferguson (1963) Assumptions about Nasals
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .config import AestheticProfile, LanguageConfig, PhonologyConfig
from .data_loader import load_phoible_stats
from .rng import SeededRNG


@dataclass(frozen=True)
class Consonant:
    ipa: str
    place: str          # bilabial, labiodental, dental, alveolar, postalveolar, retroflex, palatal, velar, uvular, pharyngeal, glottal, labial_velar
    manner: str         # plosive, nasal, fricative, affricate, trill, tap, lateral, lateral_fricative, approximant
    voiced: bool
    sonority: float     # Clements (1990) / Parker (2002) scale
    laryngeal: str = "plain"       # plain, aspirated, ejective, breathy
    secondary: str = "none"        # none, palatalized, labialized, emphatic
    ortho: dict[str, str] = field(default_factory=dict)

    def features(self) -> set[str]:
        feats = {f"place:{self.place}", f"manner:{self.manner}", f"voiced:{self.voiced}"}
        if self.laryngeal != "plain":
            feats.add(f"laryngeal:{self.laryngeal}")
        if self.secondary != "none":
            feats.add(f"secondary:{self.secondary}")
        return feats


@dataclass(frozen=True)
class Vowel:
    ipa: str
    height: str         # close, near_close, close_mid, mid, open_mid, open
    backness: str       # front, central, back
    rounded: bool
    atr: bool           # Advanced Tongue Root (+ATR vs -ATR)
    bark_f1: float      # Perceptual Bark F1 (for Liljencrants & Lindblom dispersion)
    bark_f2: float      # Perceptual Bark F2
    long: bool = False
    nasal: bool = False
    ortho: dict[str, str] = field(default_factory=dict)

    def features(self) -> set[str]:
        feats = {f"height:{self.height}", f"back:{self.backness}", f"round:{self.rounded}", f"atr:{self.atr}"}
        if self.long:
            feats.add("long:True")
        if self.nasal:
            feats.add("nasal:True")
        return feats


def _c(
    ipa: str,
    place: str,
    manner: str,
    voiced: bool,
    sonority: float,
    classic: str,
    digraph: str,
    nordic: str,
    laryngeal: str = "plain",
    secondary: str = "none",
) -> Consonant:
    return Consonant(
        ipa=ipa,
        place=place,
        manner=manner,
        voiced=voiced,
        sonority=sonority,
        laryngeal=laryngeal,
        secondary=secondary,
        ortho={
            "classic_diacritic": classic,
            "digraph_practical": digraph,
            "nordic_celtic": nordic,
            "scholarly_ipa": ipa,
        },
    )


def _v(
    ipa: str,
    height: str,
    backness: str,
    rounded: bool,
    atr: bool,
    f1: float,
    f2: float,
    classic: str,
    digraph: str,
    nordic: str,
) -> Vowel:
    return Vowel(
        ipa=ipa,
        height=height,
        backness=backness,
        rounded=rounded,
        atr=atr,
        bark_f1=f1,
        bark_f2=f2,
        ortho={
            "classic_diacritic": classic,
            "digraph_practical": digraph,
            "nordic_celtic": nordic,
            "scholarly_ipa": ipa,
        },
    )


# ---------------------------------------------------------------------------
# Articulatory Feature Banks (IPA -> Features & Orthography)
# ---------------------------------------------------------------------------

CONSONANT_LIST: list[Consonant] = [
    # Plosives (plain)
    _c("p", "bilabial", "plosive", False, 1.0, "p", "p", "p"),
    _c("b", "bilabial", "plosive", True, 1.3, "b", "b", "b"),
    _c("t", "alveolar", "plosive", False, 1.0, "t", "t", "t"),
    _c("d", "alveolar", "plosive", True, 1.3, "d", "d", "d"),
    _c("ʈ", "retroflex", "plosive", False, 1.0, "ṭ", "tr", "t", ),
    _c("ɖ", "retroflex", "plosive", True, 1.3, "ḍ", "dr", "d"),
    _c("c", "palatal", "plosive", False, 1.0, "c", "ty", "c"),
    _c("ɟ", "palatal", "plosive", True, 1.3, "dy", "dy", "g"),
    _c("k", "velar", "plosive", False, 1.0, "k", "k", "c"),
    _c("ɡ", "velar", "plosive", True, 1.3, "g", "g", "g"),
    _c("q", "uvular", "plosive", False, 1.0, "q", "q", "q"),
    _c("ɢ", "uvular", "plosive", True, 1.3, "ġ", "gh", "g"),
    _c("ʔ", "glottal", "plosive", False, 1.0, "’", "'", "’"),
    _c("k͡p", "labial_velar", "plosive", False, 1.0, "kp", "kp", "kp"),
    _c("ɡ͡b", "labial_velar", "plosive", True, 1.3, "gb", "gb", "gb"),

    # Aspirated plosives
    _c("pʰ", "bilabial", "plosive", False, 1.0, "ph", "ph", "ph", laryngeal="aspirated"),
    _c("tʰ", "alveolar", "plosive", False, 1.0, "th", "th", "th", laryngeal="aspirated"),
    _c("ʈʰ", "retroflex", "plosive", False, 1.0, "ṭh", "thr", "th", laryngeal="aspirated"),
    _c("cʰ", "palatal", "plosive", False, 1.0, "ch", "tyh", "ch", laryngeal="aspirated"),
    _c("kʰ", "velar", "plosive", False, 1.0, "kh", "kh", "kh", laryngeal="aspirated"),
    _c("qʰ", "uvular", "plosive", False, 1.0, "qh", "qh", "qh", laryngeal="aspirated"),

    # Ejective plosives
    _c("pʼ", "bilabial", "plosive", False, 1.0, "p’", "p'", "p’", laryngeal="ejective"),
    _c("tʼ", "alveolar", "plosive", False, 1.0, "t’", "t'", "t’", laryngeal="ejective"),
    _c("kʼ", "velar", "plosive", False, 1.0, "k’", "k'", "k’", laryngeal="ejective"),
    _c("qʼ", "uvular", "plosive", False, 1.0, "q’", "q'", "q’", laryngeal="ejective"),
    _c("t͡sʼ", "alveolar", "affricate", False, 1.5, "c’", "ts'", "ts’", laryngeal="ejective"),
    _c("t͡ʃʼ", "postalveolar", "affricate", False, 1.5, "č’", "ch'", "ch’", laryngeal="ejective"),

    # Breathy voiced plosives (Indo-Aryan 4-way series)
    _c("bʱ", "bilabial", "plosive", True, 1.3, "bh", "bh", "bh", laryngeal="breathy"),
    _c("dʱ", "alveolar", "plosive", True, 1.3, "dh", "dh", "dh", laryngeal="breathy"),
    _c("ɡʱ", "velar", "plosive", True, 1.3, "gh", "gh", "gh", laryngeal="breathy"),

    # Nasals
    _c("m", "bilabial", "nasal", True, 3.0, "m", "m", "m"),
    _c("n", "alveolar", "nasal", True, 3.0, "n", "n", "n"),
    _c("ɳ", "retroflex", "nasal", True, 3.0, "ṇ", "nr", "n"),
    _c("ɲ", "palatal", "nasal", True, 3.0, "ny", "ny", "ny"),
    _c("ŋ", "velar", "nasal", True, 3.0, "ng", "ng", "ng"),

    # Fricatives
    _c("ɸ", "bilabial", "fricative", False, 2.0, "f", "fh", "f"),
    _c("β", "bilabial", "fricative", True, 2.3, "v", "bh", "v"),
    _c("f", "labiodental", "fricative", False, 2.0, "f", "f", "f"),
    _c("v", "labiodental", "fricative", True, 2.3, "v", "v", "v"),
    _c("θ", "dental", "fricative", False, 2.0, "th", "th", "th"),
    _c("ð", "dental", "fricative", True, 2.3, "dh", "dh", "dh"),
    _c("s", "alveolar", "fricative", False, 2.2, "s", "s", "s"),
    _c("z", "alveolar", "fricative", True, 2.4, "z", "z", "z"),
    _c("ɬ", "alveolar", "lateral_fricative", False, 2.1, "lh", "lh", "lh"),
    _c("ʃ", "postalveolar", "fricative", False, 2.2, "sh", "sh", "sh"),
    _c("ʒ", "postalveolar", "fricative", True, 2.4, "zh", "zh", "zh"),
    _c("ʂ", "retroflex", "fricative", False, 2.2, "ṣ", "sr", "sh"),
    _c("ç", "palatal", "fricative", False, 2.0, "ç", "hy", "ch"),
    _c("x", "velar", "fricative", False, 2.0, "kh", "kh", "ch"),
    _c("ɣ", "velar", "fricative", True, 2.3, "gh", "gh", "gh"),
    _c("χ", "uvular", "fricative", False, 2.0, "kh", "kh", "kh"),
    _c("ʁ", "uvular", "fricative", True, 2.3, "gh", "gh", "rh"),
    _c("ħ", "pharyngeal", "fricative", False, 2.0, "ḥ", "ḥ", "h"),
    _c("ʕ", "pharyngeal", "fricative", True, 2.3, "‘", "‘", "‘"),
    _c("h", "glottal", "fricative", False, 2.1, "h", "h", "h"),

    # Affricates
    _c("t͡s", "alveolar", "affricate", False, 1.5, "ts", "ts", "ts"),
    _c("d͡z", "alveolar", "affricate", True, 1.7, "dz", "dz", "dz"),
    _c("t͡sʰ", "alveolar", "affricate", False, 1.5, "tsh", "tsh", "ts", laryngeal="aspirated"),
    _c("t͡ʃ", "postalveolar", "affricate", False, 1.5, "ch", "ch", "ch"),
    _c("d͡ʒ", "postalveolar", "affricate", True, 1.7, "j", "j", "j"),
    _c("t͡ʃʰ", "postalveolar", "affricate", False, 1.5, "chh", "ch", "ch", laryngeal="aspirated"),
    _c("t͡ɬ", "alveolar", "affricate", False, 1.5, "tl", "tl", "tl"),

    # Liquids & Rhotics
    _c("r", "alveolar", "trill", True, 4.2, "r", "r", "r"),
    _c("ɾ", "alveolar", "tap", True, 4.2, "r", "r", "r"),
    _c("ɹ", "alveolar", "approximant", True, 4.3, "r", "r", "r"),
    _c("ɽ", "retroflex", "tap", True, 4.2, "ṛ", "rr", "r"),
    _c("l", "alveolar", "lateral", True, 4.0, "l", "l", "l"),
    _c("ɭ", "retroflex", "lateral", True, 4.0, "ḷ", "lr", "l"),
    _c("ʎ", "palatal", "lateral", True, 4.1, "ly", "ly", "ll"),
    _c("r̥", "alveolar", "trill", False, 3.8, "rh", "rh", "rh"),

    # Glides
    _c("j", "palatal", "approximant", True, 5.0, "y", "y", "y"),
    _c("w", "labial_velar", "approximant", True, 5.0, "w", "w", "w"),
    _c("ʋ", "labiodental", "approximant", True, 4.8, "v", "v", "v"),

    # Secondary articulations (palatalized, labialized, emphatic)
    _c("tʲ", "alveolar", "plosive", False, 1.0, "ty", "ty", "ty", secondary="palatalized"),
    _c("dʲ", "alveolar", "plosive", True, 1.3, "dy", "dy", "dy", secondary="palatalized"),
    _c("nʲ", "alveolar", "nasal", True, 3.0, "ny", "ny", "ny", secondary="palatalized"),
    _c("lʲ", "alveolar", "lateral", True, 4.0, "ly", "ly", "ly", secondary="palatalized"),
    _c("kʷ", "velar", "plosive", False, 1.0, "qu", "kw", "cw", secondary="labialized"),
    _c("ɡʷ", "velar", "plosive", True, 1.3, "gw", "gw", "gw", secondary="labialized"),
    _c("qʷ", "uvular", "plosive", False, 1.0, "qw", "qw", "qw", secondary="labialized"),
    _c("xʷ", "velar", "fricative", False, 2.0, "hw", "khw", "chw", secondary="labialized"),
    _c("tˤ", "alveolar", "plosive", False, 1.0, "ṭ", "ṭ", "t", secondary="emphatic"),
    _c("dˤ", "alveolar", "plosive", True, 1.3, "ḍ", "ḍ", "d", secondary="emphatic"),
    _c("sˤ", "alveolar", "fricative", False, 2.2, "ṣ", "ṣ", "s", secondary="emphatic"),
]

CONSONANT_DB: dict[str, Consonant] = {c.ipa: c for c in CONSONANT_LIST}

VOWEL_LIST: list[Vowel] = [
    _v("i", "close", "front", False, True, 2.7, 14.0, "i", "i", "i"),
    _v("y", "close", "front", True, True, 2.7, 12.2, "ü", "y", "y"),
    _v("ɨ", "close", "central", False, True, 2.8, 11.2, "ï", "y", "y"),
    _v("ɯ", "close", "back", False, True, 2.9, 9.8, "ı", "u", "u"),
    _v("u", "close", "back", True, True, 2.9, 7.6, "u", "u", "u"),
    _v("ɪ", "near_close", "front", False, False, 3.8, 13.0, "ì", "i", "i"),
    _v("ʊ", "near_close", "back", True, False, 4.0, 8.4, "ù", "u", "u"),
    _v("e", "close_mid", "front", False, True, 4.4, 13.1, "e", "e", "e"),
    _v("ø", "close_mid", "front", True, True, 4.4, 11.4, "ö", "ö", "ø"),
    _v("ə", "mid", "central", False, False, 5.2, 10.6, "ë", "e", "e"),
    _v("o", "close_mid", "back", True, True, 4.6, 8.0, "o", "o", "o"),
    _v("ɛ", "open_mid", "front", False, False, 5.6, 12.2, "è", "ä", "æ"),
    _v("œ", "open_mid", "front", True, False, 5.6, 10.8, "œ", "ö", "œ"),
    _v("ɔ", "open_mid", "back", True, False, 5.7, 8.4, "ò", "å", "å"),
    _v("æ", "open", "front", False, False, 6.7, 11.7, "ä", "ä", "æ"),
    _v("a", "open", "central", False, False, 7.3, 10.3, "a", "a", "a"),
    _v("ɑ", "open", "back", False, False, 7.1, 9.0, "á", "a", "á"),
]

VOWEL_DB: dict[str, Vowel] = {v.ipa: v for v in VOWEL_LIST}

# Dispersion-Theory-Optimal Vowel Systems (Crothers 1978; Lindblom 1986; Schwartz et al. 1997)
VOWEL_SYSTEMS: dict[str, list[str]] = {
    "3_triangular": ["i", "a", "u"],                           # Arabic, Quechua, Inuktitut
    "4_asymmetric": ["i", "e", "a", "u"],                      # Nahuatl, Black-Speech-like (or i, a, o, u)
    "5_classic": ["i", "e", "a", "o", "u"],                    # Spanish, Japanese, Swahili, Quenya (most common globally!)
    "6_central": ["i", "e", "a", "o", "u", "ə"],               # Mandarin/Bulgarian/Welsh-like
    "7_atr_mid": ["i", "e", "ɛ", "a", "ɔ", "o", "u"],          # Italian, Yoruba, Akan ATR-friendly
    "7_front_rounded": ["i", "y", "e", "ø", "a", "o", "u"],    # Sindarin, Old Norse, Finnish-like
    "8_front_rounded": ["i", "y", "e", "ø", "æ", "a", "o", "u"],  # Finnish/Turkish harmonic symmetry!
    "9_rich": ["i", "ɪ", "e", "ɛ", "a", "ɔ", "o", "ʊ", "u"],   # Classic 9-vowel +ATR/-ATR pair system
    "3_vertical": ["ɨ", "ə", "a"],                             # Northwest Caucasian (Kabardian/Adyghe)
}

LONG_VOWEL_ORTHO = {
    "classic_diacritic": {"a": "ā", "e": "ē", "i": "ī", "o": "ō", "u": "ū", "y": "ȳ", "ü": "ǖ", "ö": "ȫ", "ä": "ǟ", "ë": "ē", "ï": "ī", "è": "ê", "ò": "ô", "ì": "î", "ù": "û"},
    "digraph_practical": {"a": "â", "e": "ê", "i": "î", "o": "ô", "u": "û", "y": "ŷ", "ä": "ê", "ö": "ô", "å": "ô"},
    "nordic_celtic": {"a": "á", "e": "é", "i": "í", "o": "ó", "u": "ú", "y": "ý", "ü": "ǘ", "ö": "ő", "æ": "ǽ", "ø": "ǿ", "å": "ó"},
    "scholarly_ipa": {},
}


@dataclass
class PhonologySystem:
    consonants: list[Consonant]
    vowels: list[Vowel]              # Base vowel qualities
    long_vowels: list[str]           # IPA symbols with ː
    nasal_vowels: list[str]          # IPA symbols with ̃
    diphthongs: list[str]            # e.g. ["ai", "au", "ei", "oi"]
    orthography_style: str
    ortho_map: dict[str, str]        # Disambiguated IPA -> orthographic grapheme
    c_weights: dict[str, float]      # Phonaesthetic + Zipf frequency weights for consonants
    v_weights: dict[str, float]      # Phonaesthetic + Zipf frequency weights for vowels
    aesthetic_profile: str
    resolved_config: PhonologyConfig
    metrics: dict[str, Any]          # Feature economy, dispersion, PHOIBLE naturalness, diagnostics

    @property
    def consonant_ipas(self) -> list[str]:
        return [c.ipa for c in self.consonants]

    @property
    def vowel_ipas(self) -> list[str]:
        return [v.ipa for v in self.vowels]

    def by_manner(self, manner: str) -> list[Consonant]:
        return [c for c in self.consonants if c.manner == manner]

    def by_place(self, place: str) -> list[Consonant]:
        return [c for c in self.consonants if c.place == place]

    def romanize_segment(self, seg: str) -> str:
        if seg in self.ortho_map:
            return self.ortho_map[seg]
        # Diphthongs
        if len(seg) == 2 and seg[0] in self.ortho_map and seg[1] in self.ortho_map:
            return self.ortho_map[seg[0]] + self.ortho_map[seg[1]]
        return seg

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "aesthetic_profile": self.aesthetic_profile,
            "orthography_style": self.orthography_style,
            "consonant_count": len(self.consonants),
            "vowel_quality_count": len(self.vowels),
            "total_vowel_phonemes": len(self.vowels) + len(self.long_vowels) + len(self.nasal_vowels),
            "consonants": [
                {
                    "ipa": c.ipa,
                    "ortho": self.romanize_segment(c.ipa),
                    "place": c.place,
                    "manner": c.manner,
                    "voiced": c.voiced,
                    "laryngeal": c.laryngeal,
                    "secondary": c.secondary,
                    "weight": round(self.c_weights.get(c.ipa, 1.0), 3),
                }
                for c in self.consonants
            ],
            "vowels": [
                {
                    "ipa": v.ipa,
                    "ortho": self.romanize_segment(v.ipa),
                    "height": v.height,
                    "backness": v.backness,
                    "rounded": v.rounded,
                    "atr": v.atr,
                    "weight": round(self.v_weights.get(v.ipa, 1.0), 3),
                }
                for v in self.vowels
            ],
            "long_vowels": [{"ipa": lv, "ortho": self.romanize_segment(lv)} for lv in self.long_vowels],
            "nasal_vowels": [{"ipa": nv, "ortho": self.romanize_segment(nv)} for nv in self.nasal_vowels],
            "diphthongs": [{"ipa": d, "ortho": self.romanize_segment(d)} for d in self.diphthongs],
            "metrics": self.metrics,
        }


def _resolve_aesthetic(config: LanguageConfig, rng: SeededRNG) -> str:
    if config.aesthetic_profile != "auto":
        return config.aesthetic_profile
    return rng.weighted_choice({
        "melodic_elvish": 1.4,
        "celtic_fluid": 1.3,
        "classical_marble": 1.5,
        "steppe_harmonic": 1.3,
        "nordic_frost": 1.2,
        "carved_guttural": 1.0,
        "harsh_obsidian": 0.9,
        "oceanic_breeze": 1.0,
        "tonal_silk": 1.0,
    })


def _build_disambiguated_orthography(
    consonants: list[Consonant],
    vowels: list[Vowel],
    long_vowels: list[str],
    nasal_vowels: list[str],
    style: str,
) -> dict[str, str]:
    """Build a readable, collision-minimized orthography tailored to this exact inventory."""
    omap: dict[str, str] = {}
    used: set[str] = set()

    # Order core/unmarked segments first so they claim clean single letters!
    priority_c = sorted(
        consonants,
        key=lambda c: (
            0 if c.laryngeal == "plain" and c.secondary == "none" else 1,
            0 if c.manner in ("plosive", "nasal", "lateral", "trill", "tap", "approximant") else 1,
            c.ipa,
        ),
    )

    c_ipas = {c.ipa for c in consonants}
    has_dental_frics = "θ" in c_ipas or "ð" in c_ipas
    has_asp_t = "tʰ" in c_ipas

    for c in priority_c:
        base = c.ortho.get(style, c.ipa)
        # Smart disambiguation: if both /θ/ and /tʰ/ exist, render /θ/ as þ (or th) and /tʰ/ as th (or t')
        if c.ipa == "θ" and has_asp_t and style == "digraph_practical":
            base = "þ"
        if c.ipa == "k" and "c" in c_ipas and style == "nordic_celtic":
            base = "k"
        if c.ipa == "x" and "kʰ" in c_ipas and style == "digraph_practical":
            base = "x"
        if c.ipa == "χ" and "x" in c_ipas:
            base = "qh" if "qʰ" not in c_ipas else "xh"
        if c.ipa == "r" or c.ipa == "ɾ" or c.ipa == "ɹ":
            base = "r" if "r" not in used else "rr"
        if c.ipa == "ɟ" and "ɡ" in c_ipas and base == "g":
            base = "dy"
        if c.ipa == "ɖ" and "d" in c_ipas and base == "d":
            base = "dr"
        if c.ipa == "ʈ" and "t" in c_ipas and base == "t":
            base = "tr"
        if c.ipa == "ɳ" and "n" in c_ipas and base == "n":
            base = "nr"
        if c.ipa == "ɭ" and "l" in c_ipas and base == "l":
            base = "lr"
        if c.ipa == "ʂ" and "ʃ" in c_ipas and base == "sh":
            base = "sr"
        if c.ipa == "t͡s" and "c" in c_ipas and base == "c":
            base = "ts"
        if c.ipa == "t͡ʃʰ":
            base = "ch" if "t͡ʃ" not in c_ipas else "čh"
        if c.ipa == "t͡ʃ" and "t͡ʃʰ" in c_ipas:
            base = "c" if "c" not in used else "č"
        if c.ipa == "ʕ" and "ʔ" in c_ipas and base == "’":
            base = "‘"
        if c.ipa == "dˤ" and "d" in c_ipas and base == "d":
            base = "ḍ"
        if c.ipa == "tˤ" and "t" in c_ipas and base == "t":
            base = "ṭ"
        if c.ipa == "sˤ" and "s" in c_ipas and base == "s":
            base = "ṣ"
        if c.ipa == "ħ" and "h" in c_ipas and base == "h":
            base = "ḥ"
        if c.ipa == "ɸ" and "f" in c_ipas:
            base = "fh"
        if c.ipa == "β" and "v" in c_ipas:
            base = "bh"
        if c.ipa == "ɢ" and "ɡ" in c_ipas and base == "g":
            base = "ġ"

        omap[c.ipa] = base
        used.add(base)

    # Vowels
    v_ipas = {v.ipa for v in vowels}
    for v in vowels:
        base = v.ortho.get(style, v.ipa)
        # If /i/ and /ɪ/ both exist, keep clean distinction
        if v.ipa == "ɪ" and "i" in v_ipas and base == "i":
            base = "ì" if style != "digraph_practical" else "ih"
        if v.ipa == "ʊ" and "u" in v_ipas and base == "u":
            base = "ù" if style != "digraph_practical" else "uh"
        if v.ipa == "ə" and "e" in v_ipas and base == "e":
            base = "ë" if style != "digraph_practical" else "eu"
        if v.ipa == "y" and "j" in c_ipas and base == "y":
            base = "ü"
        if v.ipa == "ɨ" and ("j" in c_ipas or "y" in v_ipas) and base == "y":
            base = "ï"
        omap[v.ipa] = base

    # Long vowels
    lv_table = LONG_VOWEL_ORTHO.get(style, {})
    for lv in long_vowels:
        base_ipa = lv.rstrip("ː")
        base_g = omap.get(base_ipa, base_ipa)
        if style == "scholarly_ipa":
            omap[lv] = lv
        elif base_g in lv_table:
            omap[lv] = lv_table[base_g]
        elif len(base_g) == 1:
            omap[lv] = base_g + base_g
        else:
            omap[lv] = base_g + "̄"

    # Nasal vowels
    nasal_map = {"a": "ã", "e": "ẽ", "i": "ĩ", "o": "õ", "u": "ũ"}
    for nv in nasal_vowels:
        base_ipa = nv.replace("\u0303", "")
        base_g = omap.get(base_ipa, base_ipa)
        if style == "scholarly_ipa":
            omap[nv] = nv
        elif style == "digraph_practical":
            omap[nv] = base_g + "n"
        else:
            omap[nv] = nasal_map.get(base_g, base_g + "\u0303")

    return omap


def _compute_phonaesthetic_weights(
    consonants: list[Consonant],
    vowels: list[Vowel],
    aesthetic: str,
    rng: SeededRNG,
) -> tuple[dict[str, float], dict[str, float]]:
    """
    Assign realistic spoken frequency weights (Zipf 1935; Maddieson 1992) +
    a distinct language-specific phonaesthetic signature so every generated
    language has unmistakable rhythmic & phonetic identity (never uniform noise).
    """
    phoible = load_phoible_stats()
    c_probs = phoible["consonant_probs"]
    v_probs = phoible["vowel_probs"]

    # Base articulatory/cross-linguistic frequency weights
    c_w: dict[str, float] = {}
    for c in consonants:
        # Unmarked coronals & sonorants are naturally more frequent in running speech
        p_global = c_probs.get(c.ipa, 0.08)
        base = 0.45 + 1.8 * (p_global ** 0.7)
        if c.place == "alveolar":
            base *= 1.35
        elif c.place in ("bilabial", "velar"):
            base *= 1.10
        elif c.place in ("uvular", "pharyngeal", "retroflex", "labial_velar"):
            base *= 0.65
        if c.manner in ("nasal", "lateral", "trill", "tap"):
            base *= 1.35
        elif c.manner == "plosive" and c.laryngeal == "plain":
            base *= 1.15
        elif c.laryngeal in ("ejective", "breathy") or c.secondary != "none":
            base *= 0.55
        if c.ipa == "ʔ":
            base *= 0.55
        c_w[c.ipa] = base

    # Aesthetic profile biases (gives faction-level phonetic flavor!)
    for c in consonants:
        if aesthetic == "melodic_elvish":
            if c.manner in ("lateral", "trill", "tap", "nasal", "approximant"):
                c_w[c.ipa] *= 1.75
            if c.ipa in ("l", "n", "r", "m", "s", "v", "θ", "lʲ", "nʲ", "t", "k"):
                c_w[c.ipa] *= 1.25
            if c.place in ("uvular", "pharyngeal"):
                c_w[c.ipa] *= 0.45
        elif aesthetic == "celtic_fluid":
            if c.ipa in ("r", "l", "n", "m", "d", "g", "ɡ", "v", "ð", "θ", "s", "h", "w", "ɬ"):
                c_w[c.ipa] *= 1.55
            if c.voiced and c.manner in ("plosive", "fricative"):
                c_w[c.ipa] *= 1.25
        elif aesthetic == "carved_guttural":
            if c.place in ("uvular", "pharyngeal", "velar") or c.secondary == "emphatic":
                c_w[c.ipa] *= 1.65
            if c.ipa in ("k", "q", "χ", "x", "z", "d", "b", "r", "m", "n", "ħ"):
                c_w[c.ipa] *= 1.35
        elif aesthetic == "harsh_obsidian":
            if c.voiced and c.manner in ("plosive", "fricative"):
                c_w[c.ipa] *= 1.45
            if c.place in ("uvular", "velar", "postalveolar") or c.laryngeal == "ejective":
                c_w[c.ipa] *= 1.55
            if c.ipa in ("ɡ", "z", "ʃ", "r", "k", "q", "x", "χ", "b", "d"):
                c_w[c.ipa] *= 1.35
        elif aesthetic == "tonal_silk":
            if c.manner in ("nasal", "fricative", "affricate") or c.laryngeal == "aspirated":
                c_w[c.ipa] *= 1.35
            if c.ipa in ("j", "w", "l", "s", "ʃ", "m", "n", "ŋ"):
                c_w[c.ipa] *= 1.25
        elif aesthetic == "classical_marble":
            if c.ipa in ("t", "s", "r", "n", "l", "m", "k", "p", "d", "v"):
                c_w[c.ipa] *= 1.35
        elif aesthetic == "oceanic_breeze":
            if c.ipa in ("k", "t", "p", "m", "n", "l", "r", "h", "w"):
                c_w[c.ipa] *= 1.45
        elif aesthetic == "steppe_harmonic":
            if c.ipa in ("k", "t", "q", "n", "r", "l", "s", "j", "b", "d", "m", "t͡ʃ"):
                c_w[c.ipa] *= 1.35
        elif aesthetic == "nordic_frost":
            if c.ipa in ("r", "s", "t", "k", "n", "l", "f", "θ", "ð", "v", "h", "j", "d", "ɡ"):
                c_w[c.ipa] *= 1.40

    # Seeded language-specific "signature favorites" (3-5 favored phonemes + 2-3 rarer ones)
    # This ensures two languages with the same preset still sound recognizably distinct!
    if len(consonants) >= 8:
        favs = rng.sample([c.ipa for c in consonants], k=min(4, len(consonants) // 3))
        for f_ipa in favs:
            c_w[f_ipa] *= rng.uniform(1.35, 1.85)
        for c in consonants:
            c_w[c.ipa] *= rng.uniform(0.82, 1.22)

    # Vowel frequency weights
    v_w: dict[str, float] = {}
    for v in vowels:
        p_global = v_probs.get(v.ipa, 0.15)
        base = 0.5 + 1.6 * (p_global ** 0.7)
        if v.ipa in ("a", "e", "i"):
            base *= 1.35
        elif v.ipa in ("o", "u"):
            base *= 1.05
        elif v.rounded and v.backness == "front":
            base *= 0.65
        elif v.ipa in ("ə", "ɨ"):
            base *= 0.85

        if aesthetic == "melodic_elvish" and v.ipa in ("a", "e", "i"):
            base *= 1.45
        elif aesthetic == "harsh_obsidian" and v.ipa in ("u", "a", "o"):
            base *= 1.55
        elif aesthetic == "harsh_obsidian" and v.ipa in ("i", "e"):
            base *= 0.65
        elif aesthetic == "celtic_fluid" and v.ipa in ("a", "e", "i", "o"):
            base *= 1.25
        elif aesthetic == "carved_guttural" and v.ipa in ("a", "u"):
            base *= 1.40
        elif aesthetic == "oceanic_breeze" and v.ipa in ("a", "o", "i"):
            base *= 1.35

        base *= rng.uniform(0.85, 1.22)
        v_w[v.ipa] = base

    # Normalize nicely
    c_mean = sum(c_w.values()) / max(1, len(c_w))
    v_mean = sum(v_w.values()) / max(1, len(v_w))
    c_w = {k: v / c_mean for k, v in c_w.items()}
    v_w = {k: v / v_mean for k, v in v_w.items()}
    return c_w, v_w


def _evaluate_inventory(
    consonants: list[Consonant],
    vowels: list[Vowel],
) -> dict[str, Any]:
    """
    Evaluate phonological coherence quantitatively using:
      1. Clements (2003) Feature Economy Index E = S / F
      2. Liljencrants & Lindblom (1972) Vowel Dispersion Energy
      3. Empirical PHOIBLE 2.0 probability & pairwise PMI synergy score
    """
    phoible = load_phoible_stats()
    c_probs = phoible["consonant_probs"]
    v_probs = phoible["vowel_probs"]
    c_pmi = phoible["consonant_pmi"]
    v_pmi = phoible["vowel_pmi"]

    # 1. Feature Economy (Clements 2003): ratio of segments to distinct active features
    c_feats: set[str] = set()
    for c in consonants:
        c_feats.update(c.features())
    v_feats: set[str] = set()
    for v in vowels:
        v_feats.update(v.features())
    c_economy = len(consonants) / max(1, len(c_feats))
    v_economy = len(vowels) / max(1, len(v_feats))

    # 2. Adaptive Dispersion Energy (Liljencrants & Lindblom 1972)
    # Lower repulsive energy normalized by pair count = better dispersed perceptual space
    pair_count = 0
    repulsion = 0.0
    min_dist = 999.0
    for i in range(len(vowels)):
        for j in range(i + 1, len(vowels)):
            d = math.hypot(
                vowels[i].bark_f1 - vowels[j].bark_f1,
                vowels[i].bark_f2 - vowels[j].bark_f2,
            )
            min_dist = min(min_dist, d)
            repulsion += 1.0 / max(0.25, d * d)
            pair_count += 1
    avg_repulsion = repulsion / max(1, pair_count)
    # Convert to intuitive 0..100 dispersion quality score
    dispersion_score = max(0.0, min(100.0, round(100.0 * math.exp(-0.55 * avg_repulsion), 1)))

    # 3. PHOIBLE Empirical Naturalness & Pairwise PMI Synergy
    c_ipas = [c.ipa for c in consonants]
    v_ipas = [v.ipa for v in vowels]
    avg_c_prob = sum(c_probs.get(s, 0.02) for s in c_ipas) / max(1, len(c_ipas))
    avg_v_prob = sum(v_probs.get(s, 0.05) for s in v_ipas) / max(1, len(v_ipas))

    pmi_vals: list[float] = []
    for a in c_ipas:
        row = c_pmi.get(a)
        if not row:
            continue
        for b in c_ipas:
            if b in row:
                pmi_vals.append(row[b])
    for a in v_ipas:
        row = v_pmi.get(a)
        if not row:
            continue
        for b in v_ipas:
            if b in row:
                pmi_vals.append(row[b])

    avg_pmi = sum(pmi_vals) / max(1, len(pmi_vals)) if pmi_vals else 0.0

    # Compare C/V ratio and inventory sizes to PHOIBLE empirical distributions
    cv_ratio = len(consonants) / max(1, len(vowels))
    phoible_c_med = phoible["summary"]["consonants"]["median"]
    phoible_v_med = phoible["summary"]["vowels"]["median"]
    size_z = abs(len(consonants) - phoible_c_med) / max(1.0, phoible["summary"]["consonants"]["std"])

    # Overall coherence score 0..100
    naturalness = (
        40.0 * min(1.0, (avg_c_prob * 1.45 + avg_v_prob * 0.9) / 1.35)
        + 25.0 * min(1.0, max(0.0, (avg_pmi + 0.25) / 0.85))
        + 20.0 * min(1.0, c_economy / 1.45)
        + 15.0 * (dispersion_score / 100.0)
    )
    naturalness = round(max(10.0, min(99.5, naturalness)), 1)

    notes: list[str] = []
    if c_economy >= 1.35:
        notes.append(f"High consonant feature economy (E={c_economy:.2f}; Clements 2003), indicating symmetric place×manner series.")
    elif c_economy >= 1.05:
        notes.append(f"Balanced consonant feature economy (E={c_economy:.2f}; Clements 2003).")
    else:
        notes.append(f"Sparse/asymmetric feature economy (E={c_economy:.2f}), typical of small or idiosyncratic inventories.")

    if dispersion_score >= 78:
        notes.append(f"Well-dispersed vowel triangle/quadrilateral (dispersion {dispersion_score}/100; Liljencrants & Lindblom 1972).")
    else:
        notes.append(f"Compact vowel space (dispersion {dispersion_score}/100), favoring close perceptual distinctions.")

    if avg_pmi > 0.10:
        notes.append(f"Positive PHOIBLE co-occurrence synergy (mean PMI={avg_pmi:+.2f} bits across {len(pmi_vals)} segment pairs).")
    if 2.0 <= cv_ratio <= 6.0:
        notes.append(f"Typologically typical C/V ratio ({cv_ratio:.2f}; PHOIBLE median 3.67).")
    elif cv_ratio < 2.0:
        notes.append(f"Low vowel-heavy C/V ratio ({cv_ratio:.2f}; WALS 3A Low, like Polynesian/Amazonian languages).")
    else:
        notes.append(f"High consonant-heavy C/V ratio ({cv_ratio:.2f}; WALS 3A High, like Caucasian/Salishan languages).")

    return {
        "feature_economy_consonants": round(c_economy, 2),
        "feature_economy_vowels": round(v_economy, 2),
        "vowel_dispersion_score": dispersion_score,
        "min_vowel_bark_distance": round(min_dist, 2) if min_dist < 900 else 0.0,
        "phoible_mean_c_prevalence": round(avg_c_prob, 3),
        "phoible_mean_v_prevalence": round(avg_v_prob, 3),
        "phoible_mean_pmi": round(avg_pmi, 3),
        "cv_ratio": round(cv_ratio, 2),
        "coherence_score": naturalness,
        "phoible_size_z": round(size_z, 2),
        "diagnostics": notes,
    }


def generate_phonology(config: LanguageConfig, rng: SeededRNG) -> PhonologySystem:
    """Build a coherent Layer 1 phonological system from config + empirical PHOIBLE/WALS priors."""
    root_rng = rng
    rng = root_rng.fork("resolve")
    p = config.phonology.model_copy(deep=True)
    aesthetic = _resolve_aesthetic(config, rng)

    # Resolve orthography style (may also be specified in phonotactics)
    ortho_style = config.phonotactics.orthography
    if ortho_style == "auto":
        ortho_style = {
            "melodic_elvish": "classic_diacritic",
            "celtic_fluid": "nordic_celtic",
            "carved_guttural": "digraph_practical",
            "harsh_obsidian": "digraph_practical",
            "tonal_silk": "classic_diacritic",
            "classical_marble": "classic_diacritic",
            "oceanic_breeze": "classic_diacritic",
            "steppe_harmonic": "digraph_practical",
            "nordic_frost": "nordic_celtic",
        }.get(aesthetic, rng.choice(["classic_diacritic", "digraph_practical", "nordic_celtic"]))

    # Custom explicit inventory override path
    if p.custom_consonants and p.custom_vowels:
        cons = [CONSONANT_DB[s] for s in p.custom_consonants if s in CONSONANT_DB]
        vows = [VOWEL_DB[s] for s in p.custom_vowels if s in VOWEL_DB]
        if len(cons) >= 6 and len(vows) >= 3:
            long_v = [v.ipa + "ː" for v in vows] if p.vowel_length is True else []
            nasal_v = [v.ipa + "\u0303" for v in vows if v.ipa in ("a", "e", "i", "o", "u")] if p.vowel_nasality is True else []
            diph = [a + b for a in ("a", "e", "o") for b in ("i", "u") if a in {v.ipa for v in vows} and b in {v.ipa for v in vows}] if p.diphthongs in ("falling", "rich") else []
            omap = _build_disambiguated_orthography(cons, vows, long_v, nasal_v, ortho_style)
            cw, vw = _compute_phonaesthetic_weights(cons, vows, aesthetic, rng)
            metrics = _evaluate_inventory(cons, vows)
            return PhonologySystem(
                consonants=cons,
                vowels=vows,
                long_vowels=long_v,
                nasal_vowels=nasal_v,
                diphthongs=diph,
                orthography_style=ortho_style,
                ortho_map=omap,
                c_weights=cw,
                v_weights=vw,
                aesthetic_profile=aesthetic,
                resolved_config=p,
                metrics=metrics,
            )

    # -----------------------------------------------------------------------
    # 1. Resolve Consonant Inventory Parameters (WALS 1A / 4A / 5A / 6A / 7A)
    # -----------------------------------------------------------------------
    if p.consonant_size == "auto":
        # WALS 1A empirical proportions: Small 16%, Mod-small 22%, Average 36%, Mod-large 17%, Large 9%
        p.consonant_size = rng.weighted_choice({
            "small": 0.14,
            "medium_small": 0.24,
            "average": 0.36,
            "medium_large": 0.17,
            "large": 0.09,
        })

    if p.laryngeal_series == "auto":
        if p.consonant_size == "small":
            p.laryngeal_series = rng.weighted_choice({
                "plain_voiceless": 0.55,
                "voiceless_voiced": 0.35,
                "voiceless_aspirated": 0.10,
            })
        elif p.consonant_size in ("medium_small", "average"):
            p.laryngeal_series = rng.weighted_choice({
                "voiceless_voiced": 0.52,
                "plain_voiceless": 0.15,
                "voiceless_aspirated": 0.18,
                "three_way_asp": 0.09,
                "voiceless_ejective": 0.06,
            })
        else:
            p.laryngeal_series = rng.weighted_choice({
                "voiceless_voiced": 0.28,
                "three_way_asp": 0.26,
                "three_way_ejective": 0.20,
                "voiceless_ejective": 0.12,
                "four_way_breathy": 0.14,
            })

    if p.extra_places == "auto":
        pool = {
            "postalveolar": 0.52,
            "palatal": 0.44,
            "glottal": 0.42,
            "uvular": 0.18,
            "retroflex": 0.15,
            "pharyngeal": 0.07,
            "labial_velar": 0.07,
        }
        if aesthetic == "carved_guttural":
            pool["uvular"] = 0.85
            pool["pharyngeal"] = 0.55
            pool["glottal"] = 0.70
        elif aesthetic == "harsh_obsidian":
            pool["uvular"] = 0.80
            pool["postalveolar"] = 0.85
        elif aesthetic == "melodic_elvish":
            pool["palatal"] = 0.75
            pool["glottal"] = 0.65
            pool["uvular"] = 0.05
            pool["pharyngeal"] = 0.0
        max_extra = {"small": 1, "medium_small": 2, "average": 2, "medium_large": 3, "large": 4}[p.consonant_size]
        chosen_places = [pl for pl, prob in pool.items() if rng.bernoulli(prob)]
        rng.shuffle(chosen_places)
        p.extra_places = chosen_places[:max_extra]

    if p.fricative_richness == "auto":
        p.fricative_richness = {
            "small": rng.weighted_choice({"minimal": 0.70, "moderate": 0.30}),
            "medium_small": rng.weighted_choice({"minimal": 0.25, "moderate": 0.60, "rich": 0.15}),
            "average": rng.weighted_choice({"minimal": 0.10, "moderate": 0.60, "rich": 0.30}),
            "medium_large": rng.weighted_choice({"moderate": 0.40, "rich": 0.60}),
            "large": rng.weighted_choice({"moderate": 0.25, "rich": 0.75}),
        }[p.consonant_size]

    if p.affricates == "auto":
        p.affricates = {
            "small": "none",
            "medium_small": rng.weighted_choice({"none": 0.60, "sibilant": 0.40}),
            "average": rng.weighted_choice({"none": 0.30, "sibilant": 0.58, "rich": 0.12}),
            "medium_large": rng.weighted_choice({"none": 0.15, "sibilant": 0.55, "rich": 0.30}),
            "large": rng.weighted_choice({"sibilant": 0.50, "rich": 0.50}),
        }[p.consonant_size]

    if p.liquids == "auto":
        p.liquids = rng.weighted_choice({
            "single": 0.22 if p.consonant_size == "small" else 0.12,
            "r_l_pair": 0.68,
            "rich": 0.20,
        })

    if p.secondary_articulation == "auto":
        if p.consonant_size in ("small", "medium_small"):
            p.secondary_articulation = "none"
        else:
            p.secondary_articulation = rng.weighted_choice({
                "none": 0.68,
                "palatalized": 0.13,
                "labialized": 0.13,
                "emphatic": 0.06,
            })

    if p.allow_natural_gaps == "auto":
        p.allow_natural_gaps = rng.bernoulli(0.18)

    # -----------------------------------------------------------------------
    # 2. Assemble Coherent Consonant Grid via Feature Economy
    # -----------------------------------------------------------------------
    rng = root_rng.fork("build_consonants")
    c_set: set[str] = set()
    extra_set = set(p.extra_places)

    # Core stop places (Maddieson 1984 universal anchor: bilabial, alveolar, velar)
    stop_places = ["bilabial", "alveolar", "velar"]
    if "uvular" in extra_set:
        stop_places.append("uvular")
    if "retroflex" in extra_set:
        stop_places.append("retroflex")
    if "palatal" in extra_set and p.consonant_size in ("medium_large", "large"):
        stop_places.append("palatal")

    plain_vl = {"bilabial": "p", "alveolar": "t", "retroflex": "ʈ", "palatal": "c", "velar": "k", "uvular": "q"}
    plain_vd = {"bilabial": "b", "alveolar": "d", "retroflex": "ɖ", "palatal": "ɟ", "velar": "ɡ", "uvular": "ɢ"}
    asp_vl = {"bilabial": "pʰ", "alveolar": "tʰ", "retroflex": "ʈʰ", "palatal": "cʰ", "velar": "kʰ", "uvular": "qʰ"}
    ejec_vl = {"bilabial": "pʼ", "alveolar": "tʼ", "velar": "kʼ", "uvular": "qʼ"}
    breathy_vd = {"bilabial": "bʱ", "alveolar": "dʱ", "velar": "ɡʱ"}

    for pl in stop_places:
        c_set.add(plain_vl[pl])
        if p.laryngeal_series in ("voiceless_voiced", "three_way_asp", "three_way_ejective", "four_way_breathy"):
            if pl in plain_vd and not (pl == "uvular" and rng.bernoulli(0.65)):
                # Note: voiced uvular /ɢ/ is cross-linguistically rare even when /q/ exists (aerodynamic constraint!)
                c_set.add(plain_vd[pl])
        if p.laryngeal_series in ("voiceless_aspirated", "three_way_asp", "four_way_breathy"):
            if pl in asp_vl:
                c_set.add(asp_vl[pl])
        if p.laryngeal_series in ("voiceless_ejective", "three_way_ejective"):
            if pl in ejec_vl:
                c_set.add(ejec_vl[pl])
        if p.laryngeal_series == "four_way_breathy":
            if pl in breathy_vd:
                c_set.add(breathy_vd[pl])

    # Documented Maddieson WALS 5A natural aerodynamic stop gaps (missing /p/ or missing /ɡ/)
    if p.allow_natural_gaps and "b" in c_set and "p" in c_set and p.laryngeal_series == "voiceless_voiced":
        if rng.bernoulli(0.55):
            c_set.discard("p")
        elif "ɡ" in c_set:
            c_set.discard("ɡ")

    if "glottal" in extra_set:
        if rng.bernoulli(0.60) or p.consonant_size == "small":
            c_set.add("ʔ")
    if "labial_velar" in extra_set:
        c_set.add("k͡p")
        if "b" in c_set:
            c_set.add("ɡ͡b")

    # Nasals (Ferguson 1963 implicational hierarchy: m, n -> ŋ, ɲ, ɳ)
    c_set.update(["m", "n"])
    if p.consonant_size != "small" or rng.bernoulli(0.45):
        if rng.bernoulli(0.62):
            c_set.add("ŋ")
    if "palatal" in extra_set:
        c_set.add("ɲ")
    if "retroflex" in extra_set:
        c_set.add("ɳ")

    # Fricatives (universal sibilant /s/ core + harmonic voicing/place expansion)
    has_voicing = p.laryngeal_series in ("voiceless_voiced", "three_way_asp", "three_way_ejective", "four_way_breathy")
    c_set.add("s")
    if p.fricative_richness == "minimal":
        if "glottal" in extra_set or rng.bernoulli(0.55):
            c_set.add("h")
        if rng.bernoulli(0.40):
            c_set.add("f")
    elif p.fricative_richness == "moderate":
        c_set.add("h")
        if rng.bernoulli(0.72):
            c_set.add("f")
            if has_voicing and rng.bernoulli(0.65):
                c_set.add("v")
        if has_voicing and rng.bernoulli(0.68):
            c_set.add("z")
        if "postalveolar" in extra_set:
            c_set.add("ʃ")
            if has_voicing and rng.bernoulli(0.45):
                c_set.add("ʒ")
        if "uvular" in extra_set:
            c_set.add("χ")
        elif rng.bernoulli(0.35):
            c_set.add("x")
    else:  # rich
        c_set.update(["f", "h"])
        if has_voicing:
            c_set.update(["v", "z"])
        if "postalveolar" in extra_set or rng.bernoulli(0.65):
            c_set.add("ʃ")
            if has_voicing and rng.bernoulli(0.60):
                c_set.add("ʒ")
        if rng.bernoulli(0.48) or aesthetic in ("melodic_elvish", "celtic_fluid", "nordic_frost"):
            c_set.add("θ")
            if has_voicing and rng.bernoulli(0.75):
                c_set.add("ð")
        if "uvular" in extra_set:
            c_set.add("χ")
            if has_voicing and rng.bernoulli(0.60):
                c_set.add("ʁ")
        else:
            c_set.add("x")
            if has_voicing and rng.bernoulli(0.50):
                c_set.add("ɣ")
        if "pharyngeal" in extra_set:
            c_set.update(["ħ", "ʕ"])
        if "retroflex" in extra_set:
            c_set.add("ʂ")
        if "palatal" in extra_set and rng.bernoulli(0.35):
            c_set.add("ç")
        if aesthetic == "celtic_fluid" and rng.bernoulli(0.55):
            c_set.add("ɬ")

    # Affricates (implicationally aligned with sibilants & laryngeal series)
    if p.affricates == "sibilant":
        if "postalveolar" in extra_set or rng.bernoulli(0.65):
            c_set.add("t͡ʃ")
            if has_voicing and rng.bernoulli(0.60):
                c_set.add("d͡ʒ")
            if p.laryngeal_series in ("voiceless_aspirated", "three_way_asp"):
                c_set.add("t͡ʃʰ")
            if p.laryngeal_series in ("voiceless_ejective", "three_way_ejective"):
                c_set.add("t͡ʃʼ")
        else:
            c_set.add("t͡s")
            if has_voicing and rng.bernoulli(0.50):
                c_set.add("d͡z")
    elif p.affricates == "rich":
        c_set.update(["t͡s", "t͡ʃ"])
        if has_voicing:
            c_set.update(["d͡z", "d͡ʒ"])
        if p.laryngeal_series in ("voiceless_aspirated", "three_way_asp"):
            c_set.update(["t͡sʰ", "t͡ʃʰ"])
        if p.laryngeal_series in ("voiceless_ejective", "three_way_ejective"):
            c_set.update(["t͡sʼ", "t͡ʃʼ"])
        if rng.bernoulli(0.25):
            c_set.add("t͡ɬ")

    # Liquids (rhotic / lateral typology, WALS 8A)
    rhotic = rng.weighted_choice({"r": 0.55, "ɾ": 0.35, "ɹ": 0.10})
    if p.liquids == "single":
        c_set.add(rng.choice(["l", rhotic]))
    elif p.liquids == "r_l_pair":
        c_set.update(["l", rhotic])
    else:  # rich
        c_set.update(["l", rhotic])
        if "palatal" in extra_set:
            c_set.add("ʎ")
        if aesthetic == "celtic_fluid" and rng.bernoulli(0.45):
            c_set.add("r̥")
        if "retroflex" in extra_set:
            c_set.update(["ɭ", "ɽ"])

    # Glides (nearly universal /j, w/ per Maddieson 1984)
    c_set.add("j")
    if "v" not in c_set or rng.bernoulli(0.75):
        c_set.add("w")

    # Secondary Articulations (Feature Economy: applied across natural classes!)
    if p.secondary_articulation == "palatalized":
        c_set.update(["tʲ", "nʲ", "lʲ"])
        if has_voicing:
            c_set.add("dʲ")
    elif p.secondary_articulation == "labialized":
        c_set.add("kʷ")
        if has_voicing and "ɡ" in c_set:
            c_set.add("ɡʷ")
        if "q" in c_set:
            c_set.add("qʷ")
        if "x" in c_set:
            c_set.add("xʷ")
    elif p.secondary_articulation == "emphatic":
        c_set.update(["tˤ", "sˤ"])
        if has_voicing:
            c_set.add("dˤ")

    # Preserve canonical articulatory order
    consonants = [c for c in CONSONANT_LIST if c.ipa in c_set]

    # -----------------------------------------------------------------------
    # 3. Resolve & Build Dispersion-Theory Vowel System
    # -----------------------------------------------------------------------
    rng = root_rng.fork("resolve_vowels")
    if p.vowel_system == "auto":
        # WALS 2A empirical weights + vowel harmony synergy
        if config.phonotactics.vowel_harmony == "front_back":
            p.vowel_system = rng.weighted_choice({"7_front_rounded": 0.45, "8_front_rounded": 0.40, "5_classic": 0.15})
        elif config.phonotactics.vowel_harmony == "atr":
            p.vowel_system = rng.weighted_choice({"7_atr_mid": 0.60, "9_rich": 0.40})
        elif aesthetic == "harsh_obsidian":
            p.vowel_system = rng.weighted_choice({"4_asymmetric": 0.45, "3_triangular": 0.30, "5_classic": 0.25})
        elif aesthetic == "carved_guttural":
            p.vowel_system = rng.weighted_choice({"3_triangular": 0.60, "5_classic": 0.40})
        else:
            p.vowel_system = rng.weighted_choice({
                "3_triangular": 0.10,
                "4_asymmetric": 0.08,
                "5_classic": 0.44,
                "6_central": 0.14,
                "7_atr_mid": 0.10,
                "7_front_rounded": 0.07,
                "8_front_rounded": 0.04,
                "9_rich": 0.02,
                "3_vertical": 0.01,
            })

    v_ipas = list(VOWEL_SYSTEMS[p.vowel_system])
    if p.vowel_system == "4_asymmetric" and aesthetic == "harsh_obsidian":
        # Dark back-shifted 4-vowel space /a, o, u, i/
        v_ipas = ["i", "a", "o", "u"]
    vowels = [VOWEL_DB[vi] for vi in v_ipas]

    if p.vowel_length == "auto":
        # ~40% of languages contrast vowel length (higher for small vowel inventories!)
        prob_len = 0.60 if len(vowels) <= 5 else 0.30
        p.vowel_length = rng.bernoulli(prob_len)

    if p.vowel_nasality == "auto":
        # ~20% of languages have contrastive nasal vowels (WALS 10A)
        p.vowel_nasality = rng.bernoulli(0.16 if not p.vowel_length else 0.08)

    if p.diphthongs == "auto":
        p.diphthongs = rng.weighted_choice({"none": 0.32, "falling": 0.48, "rich": 0.20})

    long_vowels = [v.ipa + "ː" for v in vowels] if p.vowel_length else []
    # Ferguson (1963): nasal vowels are always a subset of oral vowels, favoring low/mid/high point vowels
    nasal_vowels = (
        [v.ipa + "\u0303" for v in vowels if v.ipa in ("a", "e", "i", "o", "u")]
        if p.vowel_nasality
        else []
    )

    v_set = set(v_ipas)
    diphthongs: list[str] = []
    if p.diphthongs == "falling":
        for cand in ("ai", "au", "ei", "oi", "eu", "ou"):
            if cand[0] in v_set and cand[1] in v_set:
                diphthongs.append(cand)
        diphthongs = diphthongs[:4]
    elif p.diphthongs == "rich":
        for cand in ("ai", "au", "ae", "ei", "eu", "oi", "ou", "ui", "ia", "ua"):
            if cand[0] in v_set and cand[1] in v_set:
                diphthongs.append(cand)
        diphthongs = diphthongs[:7]

    ortho_map = _build_disambiguated_orthography(consonants, vowels, long_vowels, nasal_vowels, ortho_style)
    c_weights, v_weights = _compute_phonaesthetic_weights(consonants, vowels, aesthetic, root_rng.fork("weights"))
    metrics = _evaluate_inventory(consonants, vowels)

    return PhonologySystem(
        consonants=consonants,
        vowels=vowels,
        long_vowels=long_vowels,
        nasal_vowels=nasal_vowels,
        diphthongs=diphthongs,
        orthography_style=ortho_style,
        ortho_map=ortho_map,
        c_weights=c_weights,
        v_weights=v_weights,
        aesthetic_profile=aesthetic,
        resolved_config=p,
        metrics=metrics,
    )
