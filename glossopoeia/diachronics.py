"""Layer 6: Diachronic Sound Change, Grammaticalization, Semantic Drift & Daughter Evolution.

Grounded in:
  - Campbell (2013) *Historical Linguistics: An Introduction* & Sound Change Typology
  - Kummel (2007) *Konsonantenwandel* (Index Diachronica)
  - Labov (1994) *Principles of Linguistic Change, Vol. 1: Internal Factors* (Vowel Chain Shifts)
  - Haudricourt (1954) & Hombert, Ohala & Ewan (1979) *Phonetic explanations for the development of tones* (Tonogenesis)
  - Blevins (2004) *Evolutionary Phonology*
  - Heine & Kuteva (2002) *World Lexicon of Grammaticalization*
  - Jespersen (1917) Negation Cycle
  - Pagel, Atkinson & Meade (2007) *Nature* 449:717-720 (Frequency-Dependent Lexical Evolution)
  - Rzymski et al. (2020) CLICS³ semantic shift pathways
"""

from __future__ import annotations

import copy
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from .config import LanguageConfig
from .data_loader import load_semantic_graph
from .generator import GeneratedLanguage, _build_paradigms, _slugify
from .lexicon import GeneratedLexicon, Lexeme
from .morphology import AffixForm, MorphologySystem
from .phonology import (
    CONSONANT_DB,
    VOWEL_DB,
    Consonant,
    PhonologySystem,
    Vowel,
    _build_disambiguated_orthography,
    _evaluate_inventory,
)
from .phonotactics import PhonotacticSystem, Syllable, _build_harmony_tables, _is_euphonious_contact, select_allophonic_rules
from .rng import SeededRNG
from .syntax import ClauseRealizer, SyntaxSystem


EvolutionProfile = Literal[
    "auto",
    "leniting_romance",
    "chain_shift_germanic",
    "tonogenetic_asian",
    "harmonic_steppe",
    "conservative_archaic",
    "innovative_analytic",
]


class EvolutionConfig(BaseModel):
    """Concise declarative specification for evolving a daughter language from a parent."""

    name: str | Literal["auto"] = "auto"
    seed: int | str = 101
    centuries: int = Field(default=6, ge=1, le=30)
    evolution_profile: EvolutionProfile = "auto"
    branch_label: str = ""
    sound_changes: list[str] | Literal["auto"] = "auto"
    enable_tonogenesis: bool | Literal["auto"] = "auto"
    enable_grammaticalization: bool | Literal["auto"] = "auto"
    enable_morphosyntactic_drift: bool | Literal["auto"] = "auto"
    semantic_drift_rate: float | Literal["auto"] = "auto"
    lexical_replacement_rate: float | Literal["auto"] = "auto"


@dataclass
class SoundChangeRule:
    id: str
    name: str
    notation: str
    category: str
    citation: str
    description: str
    apply_fn: Callable[[list[Syllable]], tuple[list[Syllable], bool]]


# ---------------------------------------------------------------------------
# Sound Change Law Implementations (operating directly on Syllable sequences!)
# ---------------------------------------------------------------------------

def _clone_syls(syls: list[Syllable]) -> list[Syllable]:
    return [s.copy() for s in syls]


def _sc_intervocalic_voicing(syls: list[Syllable]) -> tuple[list[Syllable], bool]:
    """Western Romance / Sindarin lenition stage 1: p,t,k,s,f → b,d,ɡ,z,v / V_V."""
    mapping = {"p": "b", "t": "d", "k": "ɡ", "q": "ɢ", "f": "v", "s": "z", "θ": "ð"}
    out = _clone_syls(syls)
    changed = False
    for i in range(1, len(out)):
        if not out[i - 1].coda and len(out[i].onset) == 1:
            c = out[i].onset[0]
            if c in mapping:
                out[i].onset[0] = mapping[c]
                changed = True
    return out, changed


def _sc_intervocalic_spirantization(syls: list[Syllable]) -> tuple[list[Syllable], bool]:
    """Western Romance / Celtic lenition stage 2: b,d,ɡ → v,ð,ɣ / V_V."""
    mapping = {"b": "v", "d": "ð", "ɡ": "ɣ"}
    out = _clone_syls(syls)
    changed = False
    for i in range(1, len(out)):
        if not out[i - 1].coda and len(out[i].onset) == 1:
            c = out[i].onset[0]
            if c in mapping:
                out[i].onset[0] = mapping[c]
                changed = True
    return out, changed


def _sc_grimms_shift(syls: list[Syllable]) -> tuple[list[Syllable], bool]:
    """Grimm's Law chain shift: p,t,k → f,θ,x; b,d,ɡ → p,t,k; bʱ,dʱ,ɡʱ → b,d,ɡ."""
    # Single simultaneous chain pass (prevents feeding!)
    mapping = {
        "p": "f", "t": "θ", "k": "x", "q": "χ",
        "b": "p", "d": "t", "ɡ": "k",
        "bʱ": "b", "dʱ": "d", "ɡʱ": "ɡ",
        "pʰ": "f", "tʰ": "θ", "kʰ": "x",
    }
    out = _clone_syls(syls)
    changed = False
    for s in out:
        # Don't shift /s/+stop clusters (matches real Germanic *st-, sp-, sk-* exception!)
        if len(s.onset) == 2 and s.onset[0] == "s":
            continue
        for idx, c in enumerate(s.onset):
            if c in mapping:
                s.onset[idx] = mapping[c]
                changed = True
        for idx, c in enumerate(s.coda):
            if c in mapping:
                s.coda[idx] = mapping[c]
                changed = True
    return out, changed


def _sc_palatalization(syls: list[Syllable]) -> tuple[list[Syllable], bool]:
    """Romance / Slavic palatalization: k,ɡ,t,d,s → t͡ʃ,d͡ʒ,t͡s,d͡z,ʃ / _[i,e,y,j]."""
    mapping = {"k": "t͡ʃ", "ɡ": "d͡ʒ", "t": "t͡s", "d": "d͡z", "s": "ʃ", "n": "ɲ", "l": "ʎ"}
    front_v = {"i", "e", "y", "ɪ", "ɛ"}
    out = _clone_syls(syls)
    changed = False
    for s in out:
        bv = s.base_vowel()
        if bv in front_v and s.onset:
            last_o = s.onset[-1]
            if last_o in mapping:
                s.onset[-1] = mapping[last_o]
                changed = True
    return out, changed


def _sc_i_umlaut(syls: list[Syllable]) -> tuple[list[Syllable], bool]:
    """Germanic i-Umlaut: back/low vowels front before a following syllable containing /i, j, y/."""
    umlaut = {"a": "æ", "o": "ø", "ɔ": "ø", "u": "y", "ʊ": "y"}
    out = _clone_syls(syls)
    changed = False
    for i in range(len(out) - 1):
        nxt = out[i + 1]
        triggers = nxt.base_vowel() in ("i", "y", "ɪ") or ("j" in nxt.onset)
        if triggers:
            bv = out[i].base_vowel()
            if bv in umlaut and len(out[i].nucleus.replace("ː", "").replace("\u0303", "")) == 1:
                is_long = "ː" in out[i].nucleus
                out[i].nucleus = umlaut[bv] + ("ː" if is_long else "")
                changed = True
    return out, changed


def _sc_great_vowel_shift(syls: list[Syllable]) -> tuple[list[Syllable], bool]:
    """Labov (1994) Long Vowel Raising & High Diphthongization (Great Vowel Shift)."""
    gvs = {
        "iː": "ai", "uː": "au",
        "eː": "iː", "oː": "uː",
        "ɛː": "eː", "ɔː": "oː",
        "aː": "eː",
    }
    out = _clone_syls(syls)
    changed = False
    for s in out:
        if s.nucleus in gvs:
            s.nucleus = gvs[s.nucleus]
            changed = True
    return out, changed


def _sc_vowel_raising_chain(syls: list[Syllable]) -> tuple[list[Syllable], bool]:
    """Short vowel chain shift (Labov 1994): e→i, o→u in open syllables, a→o before nasals."""
    out = _clone_syls(syls)
    changed = False
    for s in out:
        if s.nucleus == "a" and s.coda and s.coda[0] in ("m", "n", "ŋ"):
            s.nucleus = "o"
            changed = True
        elif not s.coda and s.nucleus in ("ɛ", "ɔ"):
            s.nucleus = "e" if s.nucleus == "ɛ" else "o"
            changed = True
    return out, changed


def _sc_monophthongization(syls: list[Syllable]) -> tuple[list[Syllable], bool]:
    """Late Latin / Sanskrit monophthongization: ai→eː, au→oː, ei→iː, oi→ø/e."""
    mono = {"ai": "eː", "au": "oː", "ei": "iː", "oi": "ø", "ou": "uː", "eu": "ø", "ae": "eː"}
    out = _clone_syls(syls)
    changed = False
    for s in out:
        if s.nucleus in mono:
            s.nucleus = mono[s.nucleus]
            changed = True
    return out, changed


def _sc_apocope(syls: list[Syllable]) -> tuple[list[Syllable], bool]:
    """Apocope: drop final unstressed short open vowel in words of 3+ syllables (French / Old Norse)."""
    if len(syls) < 3:
        return _clone_syls(syls), False
    out = _clone_syls(syls)
    last = out[-1]
    prev = out[-2]
    if (
        not last.coda
        and "ː" not in last.nucleus
        and len(last.nucleus) == 1
        and len(last.onset) == 1
        and not prev.coda
        and last.onset[0] not in ("ʔ", "h", "j", "w")
    ):
        prev.coda = [last.onset[0]]
        out.pop()
        return out, True
    return out, False


def _sc_syncope(syls: list[Syllable]) -> tuple[list[Syllable], bool]:
    """Internal unstressed vowel syncope in 3+ syllable words (Latin calidus → caldo)."""
    if len(syls) < 3:
        return _clone_syls(syls), False
    out = _clone_syls(syls)
    mid_idx = len(out) - 2
    mid = out[mid_idx]
    prev = out[mid_idx - 1]
    nxt = out[mid_idx + 1]
    if (
        len(mid.onset) == 1
        and not mid.coda
        and not prev.coda
        and "ː" not in mid.nucleus
        and len(mid.nucleus) == 1
        and nxt.onset
        and _is_euphonious_contact(mid.onset[0], nxt.onset[0])
    ):
        prev.coda = [mid.onset[0]]
        out.pop(mid_idx)
        return out, True
    return out, False


def _sc_nasal_vowel_genesis(syls: list[Syllable]) -> tuple[list[Syllable], bool]:
    """French / Portuguese nasalization: V + nasal coda → Ṽ (coda drops)."""
    out = _clone_syls(syls)
    changed = False
    for s in out:
        if len(s.coda) == 1 and s.coda[0] in ("n", "m", "ŋ"):
            bv = s.base_vowel()
            if bv in ("a", "e", "i", "o", "u") and "\u0303" not in s.nucleus:
                s.nucleus = bv + "\u0303"
                s.coda = []
                changed = True
    return out, changed


def _sc_rhotacism(syls: list[Syllable]) -> tuple[list[Syllable], bool]:
    """Latin / Germanic rhotacism: s, z → r / V_V."""
    out = _clone_syls(syls)
    changed = False
    for i in range(1, len(out)):
        if not out[i - 1].coda and out[i].onset == ["z"] or (not out[i - 1].coda and out[i].onset == ["s"]):
            out[i].onset = ["r"]
            changed = True
    return out, changed


def _sc_debuccalization(syls: list[Syllable]) -> tuple[list[Syllable], bool]:
    """Debuccalization (Ancient Greek / Japanese / Spanish): s → h / _C or #_ (and p → f)."""
    out = _clone_syls(syls)
    changed = False
    for i, s in enumerate(out):
        if i == 0 and s.onset == ["s"]:
            s.onset = ["h"]
            changed = True
        elif s.coda == ["s"]:
            s.coda = []
            bv = s.base_vowel()
            if "ː" not in s.nucleus and len(s.nucleus) == 1:
                s.nucleus = bv + "ː"
            changed = True
    return out, changed


def _sc_final_devoicing(syls: list[Syllable]) -> tuple[list[Syllable], bool]:
    """Final obstruent devoicing (German / Russian / Polish): voiced coda → voiceless."""
    devoice = {"b": "p", "d": "t", "ɡ": "k", "v": "f", "z": "s", "ʒ": "ʃ", "ð": "θ", "ɣ": "x", "d͡ʒ": "t͡ʃ", "d͡z": "t͡s"}
    out = _clone_syls(syls)
    if out and out[-1].coda:
        c = out[-1].coda[-1]
        if c in devoice:
            out[-1].coda[-1] = devoice[c]
            return out, True
    return out, False


def _sc_coda_loss_compensatory(syls: list[Syllable]) -> tuple[list[Syllable], bool]:
    """Coda weakening & compensatory lengthening: coda fricatives/stops weaken & lengthen preceding vowel."""
    out = _clone_syls(syls)
    changed = False
    for s in out:
        if len(s.coda) == 1 and s.coda[0] in ("p", "t", "k", "b", "d", "ɡ", "x", "ɣ", "h", "ʔ"):
            s.coda = []
            bv = s.base_vowel()
            if "ː" not in s.nucleus and "\u0303" not in s.nucleus and len(s.nucleus) == 1:
                s.nucleus = bv + "ː"
            changed = True
        elif len(s.coda) >= 2:
            s.coda = [s.coda[0]]
            changed = True
    return out, changed


def _sc_tonogenesis_voicing_split(syls: list[Syllable]) -> tuple[list[Syllable], bool]:
    """
    Haudricourt (1954) & Hombert, Ohala & Ewan (1979) Tonogenesis Stage 1:
    Voiced obstruent onsets devoice while lowering pitch (L tone);
    voiceless onsets raise pitch (H tone).
    """
    devoice = {"b": "p", "d": "t", "ɡ": "k", "v": "f", "z": "s", "ʒ": "ʃ", "ð": "θ", "ɣ": "x", "d͡ʒ": "t͡ʃ", "d͡z": "t͡s"}
    out = _clone_syls(syls)
    changed = False
    for s in out:
        # Shorten vowel length when phonemic register tone develops (matches Asian tonogenesis!)
        if "ː" in s.nucleus:
            s.nucleus = s.nucleus.replace("ː", "")
        if s.onset:
            c0 = s.onset[0]
            if c0 in devoice:
                s.onset[0] = devoice[c0]
                s.tone = "L"
                changed = True
            else:
                cobj = CONSONANT_DB.get(c0)
                if cobj and not cobj.voiced:
                    if not s.tone:
                        s.tone = "H"
                        changed = True
                elif not s.tone:
                    s.tone = "L"
                    changed = True
        elif not s.tone:
            s.tone = "H"
            changed = True
    return out, changed


def _sc_tonogenesis_coda_contours(syls: list[Syllable]) -> tuple[list[Syllable], bool]:
    """
    Haudricourt (1954) Tonogenesis Stage 2 (Vietnamese / Chinese contour genesis):
    Final fricatives/h/s drop → Falling tone (F);
    Final stops/glottals drop → Rising tone (R).
    """
    out = _clone_syls(syls)
    changed = False
    for s in out:
        if s.coda:
            last_c = s.coda[-1]
            cobj = CONSONANT_DB.get(last_c)
            if cobj and cobj.manner == "fricative":
                s.coda.pop()
                s.tone = "F"
                changed = True
            elif cobj and cobj.manner in ("plosive", "affricate"):
                s.coda.pop()
                s.tone = "R"
                changed = True
    return out, changed


def _sc_vowel_reduction(syls: list[Syllable]) -> tuple[list[Syllable], bool]:
    """Unstressed short vowel centralization toward /ə/ (English / Russian / Catalan)."""
    if len(syls) < 2:
        return _clone_syls(syls), False
    out = _clone_syls(syls)
    changed = False
    # Reduce final unstressed open short vowel in 2+ syllable words
    last = out[-1]
    if not last.coda and last.nucleus in ("a", "e", "o") and len(out) >= 2:
        last.nucleus = "ə"
        changed = True
    return out, changed


def _sc_glide_fortition(syls: list[Syllable]) -> tuple[list[Syllable], bool]:
    """Romance / Slavic glide fortition: w → v, j → ʒ/d͡ʒ word-initially."""
    out = _clone_syls(syls)
    changed = False
    for i, s in enumerate(out):
        if s.onset == ["w"]:
            s.onset = ["v"]
            changed = True
        elif i == 0 and s.onset == ["j"]:
            s.onset = ["ʒ"]
            changed = True
    return out, changed


def _sc_uvular_velar_shift(syls: list[Syllable]) -> tuple[list[Syllable], bool]:
    """Uvular lowering / velar backing: q → χ/x, ɡ → ɣ in codas."""
    out = _clone_syls(syls)
    changed = False
    for s in out:
        for idx, c in enumerate(s.onset):
            if c == "q":
                s.onset[idx] = "χ"
                changed = True
        for idx, c in enumerate(s.coda):
            if c == "q":
                s.coda[idx] = "χ"
                changed = True
            elif c == "k":
                s.coda[idx] = "x"
                changed = True
    return out, changed


def _sc_liquid_shift(syls: list[Syllable]) -> tuple[list[Syllable], bool]:
    """Liquid lenition / vocalization: coda l → w/u (Portuguese/Polish/French) or r → ɾ."""
    out = _clone_syls(syls)
    changed = False
    for s in out:
        if s.coda == ["l"] and len(s.nucleus) == 1 and "ː" not in s.nucleus:
            bv = s.base_vowel()
            if bv in ("a", "e", "o"):
                s.nucleus = bv + "u"
                s.coda = []
                changed = True
        if s.onset == ["r"]:
            s.onset = ["ɾ"]
            changed = True
    return out, changed


SOUND_CHANGE_LIBRARY: dict[str, SoundChangeRule] = {
    r.id: r
    for r in [
        SoundChangeRule(
            "intervocalic_voicing", "Intervocalic Voicing", "p, t, k, f, s → b, d, ɡ, v, z / V_V",
            "lenition", "Campbell (2013); Western Romance & Brittonic",
            "Voiceless obstruents become voiced between vowels across syllable boundaries.",
            _sc_intervocalic_voicing,
        ),
        SoundChangeRule(
            "intervocalic_spirantization", "Intervocalic Spirantization", "b, d, ɡ → v, ð, ɣ / V_V",
            "lenition", "Campbell (2013); Spanish & Insular Celtic",
            "Voiced stops weaken into fricatives between vowels.",
            _sc_intervocalic_spirantization,
        ),
        SoundChangeRule(
            "grimms_shift", "Grimm's Law Chain Shift", "p,t,k → f,θ,x ; b,d,ɡ → p,t,k ; bʱ,dʱ,ɡʱ → b,d,ɡ",
            "chain_shift", "Grimm (1822); Campbell (2013)",
            "Systematic push/drag chain shift across the entire plosive laryngeal system (blocking /s/-clusters).",
            _sc_grimms_shift,
        ),
        SoundChangeRule(
            "palatalization", "Front-Vowel Palatalization", "k,ɡ,t,d,s,n,l → t͡ʃ,d͡ʒ,t͡s,d͡z,ʃ,ɲ,ʎ / _[i,e,y]",
            "assimilation", "Kümmel (2007); Romance & Slavic",
            "Consonants shift toward palatal/postalveolar articulation before front vowels.",
            _sc_palatalization,
        ),
        SoundChangeRule(
            "i_umlaut", "Regressive i-Umlaut", "a, o, u → æ, ø, y / _C₀[i, j, y]",
            "assimilation", "Campbell (2013); Proto-Germanic",
            "Back and low vowels assimilate forward ahead of a following high front vowel or glide.",
            _sc_i_umlaut,
        ),
        SoundChangeRule(
            "great_vowel_shift", "Great Vowel Chain Shift", "iː,uː → ai,au ; eː,oː → iː,uː ; aː → eː",
            "chain_shift", "Labov (1994)",
            "Long high vowels diphthongize while long mid and low vowels raise systematically.",
            _sc_great_vowel_shift,
        ),
        SoundChangeRule(
            "vowel_raising_chain", "Short Vowel Raising & Nasal Backing", "a → o / _N ; ɛ,ɔ → e,o / _#",
            "chain_shift", "Labov (1994)",
            "Low vowels round before nasal codas and lax mid vowels tense in open syllables.",
            _sc_vowel_raising_chain,
        ),
        SoundChangeRule(
            "monophthongization", "Diphthong Monophthongization", "ai → eː ; au → oː ; ei → iː ; oi → ø",
            "coalescence", "Campbell (2013); Late Latin & Sanskrit",
            "Falling diphthongs coalesce into long or front-rounded monophthongs.",
            _sc_monophthongization,
        ),
        SoundChangeRule(
            "syncope", "Unstressed Medial Syncope", "V → Ø / VC_CV (in 3+ syl words)",
            "erosion", "Blevins (2004); Romance & Germanic",
            "Internal short unstressed vowels delete when the resulting medial cluster obeys Syllable Contact.",
            _sc_syncope,
        ),
        SoundChangeRule(
            "apocope", "Word-Final Apocope", "V → Ø / _# (in 3+ syl words)",
            "erosion", "Campbell (2013); French & Old Norse",
            "Final short unstressed open vowels drop in longer words, eroding suffixal endings.",
            _sc_apocope,
        ),
        SoundChangeRule(
            "nasal_vowel_genesis", "Nasal Vowel Genesis", "V + N → Ṽ / _#",
            "coalescence", "Ferguson (1963); French & Portuguese",
            "Syllable-final nasals transfer nasality onto the preceding vowel and delete.",
            _sc_nasal_vowel_genesis,
        ),
        SoundChangeRule(
            "rhotacism", "Intervocalic Rhotacism", "s, z → r / V_V",
            "lenition", "Campbell (2013); Latin & West Germanic",
            "Intervocalic alveolar sibilants weaken into rhotic /r/.",
            _sc_rhotacism,
        ),
        SoundChangeRule(
            "debuccalization", "Sibilant Debuccalization", "s → h / #_ ; Vs → Vː / _#",
            "lenition", "Blevins (2004); Ancient Greek & Spanish",
            "Initial /s/ debuccalizes to /h/, and coda /s/ drops with compensatory vowel lengthening.",
            _sc_debuccalization,
        ),
        SoundChangeRule(
            "final_devoicing", "Final Obstruent Devoicing", "[-son, +voi] → [-voi] / _#",
            "neutralization", "Blevins (2004); German & Russian",
            "Word-final voiced stops and fricatives neutralize to voiceless.",
            _sc_final_devoicing,
        ),
        SoundChangeRule(
            "coda_loss_compensatory", "Coda Erosion & Compensatory Lengthening", "VC → Vː / _#",
            "erosion", "Blevins (2004)",
            "Obstruent codas erode away while lengthening the preceding vowel.",
            _sc_coda_loss_compensatory,
        ),
        SoundChangeRule(
            "tonogenesis_voicing_split", "Tonogenesis: Voicing Register Split", "C[+voi]V → C[-voi]V̀ ; C[-voi]V → C[-voi]V́",
            "tonogenesis", "Haudricourt (1954); Hombert, Ohala & Ewan (1979)",
            "Voiced onsets merge with voiceless onsets while reinterpreting intrinsic f0 depression as Low vs. High tone.",
            _sc_tonogenesis_voicing_split,
        ),
        SoundChangeRule(
            "tonogenesis_coda_contours", "Tonogenesis: Laryngeal Coda Contours", "VFric → V̂ (F) ; VStop → V̌ (R)",
            "tonogenesis", "Haudricourt (1954); Vietnamese & Chinese",
            "Loss of final fricatives induces Falling tone; loss of final stops induces Rising tone.",
            _sc_tonogenesis_coda_contours,
        ),
        SoundChangeRule(
            "vowel_reduction", "Final Vowel Reduction", "a, e, o → ə / _# (unstressed)",
            "erosion", "Campbell (2013); English & Catalan",
            "Unstressed final open vowels centralize to schwa /ə/.",
            _sc_vowel_reduction,
        ),
        SoundChangeRule(
            "glide_fortition", "Glide Fortition", "w → v ; #j → ʒ",
            "fortition", "Kümmel (2007); Romance",
            "Labial and palatal glides strengthen into voiced fricatives.",
            _sc_glide_fortition,
        ),
        SoundChangeRule(
            "uvular_velar_shift", "Uvular & Coda Velar Spirantization", "q → χ ; k → x / _#",
            "lenition", "Kümmel (2007)",
            "Uvular stops and coda velar stops lenite to velar/uvular fricatives.",
            _sc_uvular_velar_shift,
        ),
        SoundChangeRule(
            "liquid_shift", "Lateral Vocalization & Rhotic Tap", "Vl → Vu / _# ; r → ɾ",
            "lenition", "Campbell (2013); Old French & Portuguese",
            "Coda laterals vocalize into falling u-diphthongs; trills soften to taps.",
            _sc_liquid_shift,
        ),
    ]
}

PROFILE_SOUND_CHAINS: dict[str, list[str]] = {
    "leniting_romance": [
        "palatalization",
        "intervocalic_voicing",
        "intervocalic_spirantization",
        "monophthongization",
        "syncope",
        "apocope",
        "glide_fortition",
        "nasal_vowel_genesis",
    ],
    "chain_shift_germanic": [
        "grimms_shift",
        "i_umlaut",
        "rhotacism",
        "syncope",
        "great_vowel_shift",
        "final_devoicing",
        "apocope",
        "vowel_reduction",
    ],
    "tonogenetic_asian": [
        "palatalization",
        "tonogenesis_voicing_split",
        "tonogenesis_coda_contours",
        "apocope",
        "monophthongization",
        "vowel_raising_chain",
    ],
    "harmonic_steppe": [
        "uvular_velar_shift",
        "palatalization",
        "vowel_raising_chain",
        "syncope",
        "final_devoicing",
        "liquid_shift",
    ],
    "conservative_archaic": [
        "vowel_raising_chain",
        "rhotacism",
        "final_devoicing",
        "monophthongization",
    ],
    "innovative_analytic": [
        "intervocalic_voicing",
        "debuccalization",
        "coda_loss_compensatory",
        "apocope",
        "vowel_reduction",
        "liquid_shift",
    ],
}


def _apply_rule_chain(
    syls: list[Syllable],
    rules: list[SoundChangeRule],
) -> tuple[list[Syllable], list[str]]:
    cur = _clone_syls(syls)
    fired: list[str] = []
    for r in rules:
        cur, hit = r.apply_fn(cur)
        if hit:
            fired.append(r.id)
    return cur, fired


def _rebuild_phonology_from_surface(
    parent_ph: PhonologySystem,
    all_syllables: list[list[Syllable]],
    rng: SeededRNG,
) -> PhonologySystem:
    """Re-extract the daughter language's true surface IPA inventory after historical sound changes!"""
    c_counts: Counter[str] = Counter()
    v_counts: Counter[str] = Counter()
    lv_set: set[str] = set()
    nv_set: set[str] = set()
    diph_set: set[str] = set()

    for syls in all_syllables:
        for s in syls:
            for c in s.onset:
                if c in CONSONANT_DB:
                    c_counts[c] += 1
            for c in s.coda:
                if c in CONSONANT_DB:
                    c_counts[c] += 1
            nuc = s.nucleus
            if "ː" in nuc:
                lv_set.add(nuc)
            if "\u0303" in nuc:
                nv_set.add(nuc)
            raw = nuc.replace("ː", "").replace("\u0303", "")
            if len(raw) == 2:
                diph_set.add(raw)
                if raw[0] in VOWEL_DB:
                    v_counts[raw[0]] += 1
            elif raw in VOWEL_DB:
                v_counts[raw] += 1

    # Ensure non-empty minimum core
    cons = [CONSONANT_DB[c] for c in CONSONANT_DB if c_counts[c] >= 5]
    if len(cons) < 6:
        cons = list(parent_ph.consonants)
    vows = [VOWEL_DB[v] for v in VOWEL_DB if v_counts[v] >= 5]
    if len(vows) < 3:
        vows = list(parent_ph.vowels)

    v_ipas = {v.ipa for v in vows}
    long_v = sorted(lv for lv in lv_set if lv.rstrip("ː") in v_ipas)
    nasal_v = sorted(nv for nv in nv_set if nv.replace("\u0303", "") in v_ipas)
    diphs = sorted(d for d in diph_set if len(d) == 2 and d[0] in v_ipas and d[1] in v_ipas)

    # Compute empirical surface weights
    c_tot = sum(c_counts[c.ipa] for c in cons) or 1
    v_tot = sum(v_counts[v.ipa] for v in vows) or 1
    c_w = {c.ipa: max(0.2, (c_counts[c.ipa] / c_tot) * len(cons)) for c in cons}
    v_w = {v.ipa: max(0.2, (v_counts[v.ipa] / v_tot) * len(vows)) for v in vows}

    ortho_style = parent_ph.orthography_style
    omap = _build_disambiguated_orthography(cons, vows, long_v, nasal_v, ortho_style)
    metrics = _evaluate_inventory(cons, vows)

    res_cfg = parent_ph.resolved_config.model_copy(deep=True)
    res_cfg.vowel_length = bool(long_v)
    res_cfg.vowel_nasality = bool(nasal_v)
    res_cfg.diphthongs = "rich" if len(diphs) >= 5 else ("falling" if diphs else "none")

    return PhonologySystem(
        consonants=cons,
        vowels=vows,
        long_vowels=long_v,
        nasal_vowels=nasal_v,
        diphthongs=diphs,
        orthography_style=ortho_style,
        ortho_map=omap,
        c_weights=c_w,
        v_weights=v_w,
        aesthetic_profile=parent_ph.aesthetic_profile,
        resolved_config=res_cfg,
        metrics=metrics,
    )


def _rebuild_phonotactics_from_surface(
    parent_pt: PhonotacticSystem,
    daughter_ph: PhonologySystem,
    all_syllables: list[list[Syllable]],
    applied_rule_ids: set[str],
    enable_harmony: bool,
) -> PhonotacticSystem:
    """Re-derive daughter phonotactics, tone inventory & bits/syllable from evolved surface forms."""
    pt_cfg = parent_pt.resolved_config.model_copy(deep=True)

    onset_counts: Counter[tuple[str, ...]] = Counter()
    coda_counts: Counter[tuple[str, ...]] = Counter()
    nuc_counts: Counter[str] = Counter()
    tone_counts: Counter[str] = Counter()

    valid_c = set(daughter_ph.consonant_ipas)
    valid_v = set(daughter_ph.vowel_ipas) | set(daughter_ph.long_vowels) | set(daughter_ph.nasal_vowels) | set(daughter_ph.diphthongs)

    for syls in all_syllables:
        for s in syls:
            if s.onset and all(c in valid_c for c in s.onset):
                onset_counts[tuple(s.onset)] += 1
            if s.coda and all(c in valid_c for c in s.coda):
                coda_counts[tuple(s.coda)] += 1
            if s.nucleus in valid_v:
                nuc_counts[s.nucleus] += 1
            if s.tone:
                tone_counts[s.tone] += 1

    valid_onsets = [list(k) for k, v in onset_counts.most_common(120) if v >= 3]
    onset_weights = [float(v) for _, v in onset_counts.most_common(120) if v >= 3]
    if not valid_onsets:
        valid_onsets = [[c.ipa] for c in daughter_ph.consonants]
        onset_weights = [1.0] * len(valid_onsets)

    valid_codas = [list(k) for k, v in coda_counts.most_common(80) if v >= 3]
    coda_weights = [float(v) for _, v in coda_counts.most_common(80) if v >= 3]

    valid_nuclei = [k for k, v in nuc_counts.most_common(60) if v >= 3]
    nucleus_weights = [float(v) for _, v in nuc_counts.most_common(60) if v >= 3]
    if not valid_nuclei:
        valid_nuclei = daughter_ph.vowel_ipas
        nucleus_weights = [1.0] * len(valid_nuclei)

    # Update tone system if tonogenesis fired!
    tones = [t for t, c in tone_counts.most_common() if c >= 10]
    tone_weights = [float(tone_counts[t]) for t in tones]
    if len(tones) >= 4:
        pt_cfg.tone = "contour"
        pt_cfg.stress = "none"
    elif len(tones) == 3:
        pt_cfg.tone = "three_level"
        pt_cfg.stress = "none"
    elif len(tones) == 2:
        pt_cfg.tone = "two_level"
    elif "tonogenesis_voicing_split" in applied_rule_ids:
        tones = ["H", "L"]
        tone_weights = [0.5, 0.5]
        pt_cfg.tone = "two_level"

    if enable_harmony and pt_cfg.vowel_harmony == "none":
        pt_cfg.vowel_harmony = "front_back"
    if "intervocalic_voicing" in applied_rule_ids or "intervocalic_spirantization" in applied_rule_ids:
        pt_cfg.intervocalic_lenition = True
    if "palatalization" in applied_rule_ids:
        pt_cfg.palatalization = True
    if "final_devoicing" in applied_rule_ids:
        pt_cfg.final_devoicing = True
    if not valid_codas:
        pt_cfg.coda_restriction = "none_open"

    def shannon(ws: list[float]) -> float:
        tot = sum(ws)
        return -sum((w / tot) * math.log2(w / tot) for w in ws if w > 0) if tot > 0 else 0.0

    bits = max(5.5, shannon(onset_weights) + shannon(nucleus_weights) + (0.35 * shannon(coda_weights) if coda_weights else 0.0) + shannon(tone_weights))
    vh_pairs, neutral_v = _build_harmony_tables(pt_cfg.vowel_harmony, daughter_ph.vowels)

    v_set = set(daughter_ph.vowel_ipas)
    ep_v = next((v for v in ("ə", "e", "a", "i", "ɨ") if v in v_set), daughter_ph.vowels[0].ipa)
    c_set = set(daughter_ph.consonant_ipas)
    gl_c = next((c for c in ("j", "w", "h", "r", "ɾ", "l", "n") if c in c_set), daughter_ph.consonants[0].ipa)

    allo_rules = select_allophonic_rules(
        daughter_ph,
        pt_cfg,
        valid_codas,
        SeededRNG(f"{daughter_ph.aesthetic_profile}:{','.join(applied_rule_ids)}", salt="daughter-allo"),
    )
    return PhonotacticSystem(
        phonology=daughter_ph,
        resolved_config=pt_cfg,
        valid_onsets=valid_onsets,
        onset_weights=onset_weights,
        valid_codas=valid_codas,
        coda_weights=coda_weights,
        valid_nuclei=valid_nuclei,
        nucleus_weights=nucleus_weights,
        tones=tones,
        tone_weights=tone_weights,
        bits_per_syllable=bits,
        epenthetic_vowel=ep_v,
        glide_epenthesis_c=gl_c,
        signature_noun_endings=parent_pt.signature_noun_endings,
        signature_verb_endings=parent_pt.signature_verb_endings,
        harmony_pairs=vh_pairs,
        neutral_vowels=neutral_v,
        initial_onsets=valid_onsets,
        initial_onset_weights=onset_weights,
        medial_onsets=valid_onsets,
        medial_onset_weights=onset_weights,
        medial_codas=valid_codas,
        medial_coda_weights=coda_weights,
        final_codas=valid_codas,
        final_coda_weights=coda_weights,
        positional_profile=dict(parent_pt.positional_profile),
        allophonic_rules=allo_rules,
    )


def _evolve_affix(af: AffixForm, rules: list[SoundChangeRule], daughter_pt: PhonotacticSystem) -> AffixForm:
    if af.position == "zero" or af.mode == "zero":
        return AffixForm([], "zero", af.gloss, "Ø", "/Ø/", mode="zero")

    # Helper to evolve a single coda consonant through sound laws
    def _evolve_coda(c_ipa: str) -> str | None:
        v0 = daughter_pt.phonology.vowels[0].ipa
        ev, _ = _apply_rule_chain([Syllable([], v0, [c_ipa])], rules)
        if ev and ev[0].coda:
            return ev[0].coda[-1]
        return None

    if af.position == "reduplication" or af.mode == "partial_reduplication":
        return AffixForm(
            syllables=[], position="reduplication", gloss=af.gloss,
            ortho=af.ortho, ipa=af.ipa, mode="partial_reduplication",
            mutation_param=af.mutation_param, secondary_param=af.secondary_param,
        )

    if af.position == "infix" or af.mode == "infix":
        ev_inf, _ = _apply_rule_chain(af.syllables, rules) if af.syllables else ([], [])
        o_i, ipa_i = daughter_pt.render_word(ev_inf) if ev_inf else (af.ortho.strip("<>"), af.ipa.strip("/<>"))
        return AffixForm(
            syllables=ev_inf, position="infix", gloss=af.gloss,
            ortho=f"<{o_i}>", ipa=f"/<{ipa_i.strip('/')}>/", mode="infix",
            mutation_param=ipa_i.strip("/"),
        )

    if af.position == "circumfix" or af.mode == "circumfix":
        ev_pre, _ = _apply_rule_chain(af.prefix_syllables, rules) if af.prefix_syllables else ([], [])
        pre_o, pre_i = daughter_pt.render_word(ev_pre) if ev_pre else ("", "")
        ev_suf = [s.copy() for s in af.syllables]
        suf_mode = af.secondary_mode or "concat"
        suf_param = af.secondary_param
        if suf_mode == "coda_c" and suf_param:
            ev_c = _evolve_coda(suf_param)
            if ev_c:
                suf_param = ev_c
                suf_o = daughter_pt.phonology.romanize_segment(ev_c)
                suf_i = ev_c
            else:
                suf_mode, suf_param, suf_o, suf_i = "", "", "", ""
        elif ev_suf:
            ev_suf, _ = _apply_rule_chain(ev_suf, rules)
            suf_o, suf_i_raw = daughter_pt.render_word(ev_suf)
            suf_i = suf_i_raw.strip("/")
        else:
            suf_o, suf_i = "", ""
        lbl = f"{pre_o}-...-{suf_o}" if suf_o else f"{pre_o}-"
        return AffixForm(
            syllables=ev_suf, position="circumfix", gloss=af.gloss,
            ortho=lbl, ipa=f"/{pre_i.strip('/')}-...-{suf_i}/", mode="circumfix",
            secondary_mode=suf_mode, secondary_param=suf_param, prefix_syllables=ev_pre,
        )

    # Pure or combo stem mutation (ablaut, umlaut, gradation, initial mutation, tone, length, subtractive, broken_plural)
    if af.position == "mutation":
        new_sec_mode = af.secondary_mode
        new_sec_param = af.secondary_param
        new_syls = [s.copy() for s in af.syllables]
        new_ortho = af.ortho
        if af.secondary_mode == "coda_c" and af.secondary_param:
            ev_c = _evolve_coda(af.secondary_param)
            if ev_c:
                new_sec_param = ev_c
                base_tag = af.ortho.split("+-")[0]
                new_ortho = f"{base_tag}+-{daughter_pt.phonology.romanize_segment(ev_c)}"
            else:
                # Secondary coda eroded away, leaving the pure internal stem mutation (historic English/Germanic pattern!)
                new_sec_mode = ""
                new_sec_param = ""
                new_ortho = af.ortho.split("+-")[0]
        elif af.syllables:
            new_syls, _ = _apply_rule_chain(af.syllables, rules)
            if af.secondary_mode:
                o_s, _ = daughter_pt.render_word(new_syls)
                base_tag = af.ortho.split("+-")[0]
                new_ortho = f"{base_tag}+-{o_s}" if o_s else base_tag
        return AffixForm(
            syllables=new_syls,
            position="mutation",
            gloss=af.gloss,
            ortho=new_ortho,
            ipa=f"/{new_ortho}/",
            mode=af.mode,
            mutation_param=af.mutation_param,
            secondary_mode=new_sec_mode,
            secondary_param=new_sec_param,
        )

    # Single coda consonant affix (-s, -n, -r, -t...)
    if af.mode == "coda_c" and af.mutation_param:
        ev_c = _evolve_coda(af.mutation_param)
        if ev_c:
            o_c = daughter_pt.phonology.romanize_segment(ev_c)
            return AffixForm([], af.position, af.gloss, o_c, f"/{ev_c}/", mode="coda_c", mutation_param=ev_c)
        # Coda eroded -> phonologizes into vowel lengthening if long vowels exist!
        if daughter_pt.phonology.long_vowels:
            return AffixForm([], "mutation", af.gloss, "~Vː", "/~Vː/", mode="vowel_length", mutation_param="lengthen")
        return AffixForm([], "zero", af.gloss, "Ø", "/Ø/", mode="zero")

    if not af.syllables:
        return AffixForm([], af.position, af.gloss, af.ortho, af.ipa, mode=af.mode, mutation_param=af.mutation_param)

    new_syls, _ = _apply_rule_chain(af.syllables, rules)
    o, ipa = daughter_pt.render_word(new_syls)
    return AffixForm(new_syls, af.position, af.gloss, o, ipa, mode=af.mode, mutation_param=af.mutation_param)


def evolve_language(
    parent: GeneratedLanguage,
    evo_config: EvolutionConfig | dict[str, Any] | None = None,
) -> tuple[GeneratedLanguage, dict[str, Any]]:
    """
    Evolve a daughter language historically from `parent` over `centuries`,
    applying ordered sound laws, grammaticalization, morphosyntactic drift,
    CLICS³ semantic drift, and Pagel et al. (2007) frequency-dependent lexical turnover.

    Returns `(daughter_language, chronicle_dict)`.
    """
    t0 = time.perf_counter()
    if evo_config is None:
        ec = EvolutionConfig()
    elif isinstance(evo_config, dict):
        ec = EvolutionConfig.model_validate(evo_config)
    else:
        ec = evo_config.model_copy(deep=True)

    root_rng = SeededRNG(f"{parent.seed}->{parent.slug}->{ec.seed}", salt="glossopoeia-diachronics-v1")
    rng = root_rng.fork("resolve")
    centuries = ec.centuries

    # 1. Resolve Evolution Profile & Ordered Chronological Sound-Change Chain
    if ec.evolution_profile == "auto":
        ec.evolution_profile = rng.weighted_choice({
            "leniting_romance": 0.24,
            "chain_shift_germanic": 0.20,
            "tonogenetic_asian": 0.14 if parent.phonotactics.resolved_config.tone == "none" else 0.04,
            "harmonic_steppe": 0.16,
            "conservative_archaic": 0.14,
            "innovative_analytic": 0.12,
        })

    if ec.enable_tonogenesis == "auto":
        ec.enable_tonogenesis = (ec.evolution_profile == "tonogenetic_asian")
    if ec.enable_grammaticalization == "auto":
        ec.enable_grammaticalization = centuries >= 4
    if ec.enable_morphosyntactic_drift == "auto":
        ec.enable_morphosyntactic_drift = centuries >= 4
    if ec.semantic_drift_rate == "auto":
        ec.semantic_drift_rate = round(min(0.28, 0.015 * centuries), 3)
    if ec.lexical_replacement_rate == "auto":
        # Empirical Indo-European / Austronesian scale (~12-18% Swadesh per millennium, higher for rare words!)
        base_r = 0.014 if ec.evolution_profile == "conservative_archaic" else (0.032 if ec.evolution_profile == "innovative_analytic" else 0.022)
        ec.lexical_replacement_rate = round(min(0.45, base_r * centuries), 3)

    if ec.sound_changes == "auto":
        pool = list(PROFILE_SOUND_CHAINS[ec.evolution_profile])
        # Number of sound laws scales realistically with time depth (1..3 for 1-3c, 3..6 for 4-8c, 5..8 for 10+c)
        n_rules = max(1, min(len(pool), int(round(1.2 + centuries * 0.48))))
        chosen_ids = pool[:n_rules]
        # Add 1 seeded wildcard innovation for deeper time spans so sister branches from the same profile still diverge!
        if centuries >= 4:
            wildcards = [k for k in SOUND_CHANGE_LIBRARY if k not in chosen_ids and not k.startswith("tonogenesis")]
            if wildcards:
                chosen_ids.append(rng.choice(wildcards))
        if ec.enable_tonogenesis and "tonogenesis_voicing_split" not in chosen_ids:
            chosen_ids.insert(0, "tonogenesis_voicing_split")
            if centuries >= 5 and "tonogenesis_coda_contours" not in chosen_ids:
                chosen_ids.insert(1, "tonogenesis_coda_contours")
        ec.sound_changes = chosen_ids

    rules = [SOUND_CHANGE_LIBRARY[rid] for rid in ec.sound_changes if rid in SOUND_CHANGE_LIBRARY]
    rule_id_set = {r.id for r in rules}

    # -----------------------------------------------------------------------
    # 2. Apply Ordered Sound Laws to the Entire 10,000-Word Parent Lexicon
    # -----------------------------------------------------------------------
    evolved_syls_by_id: dict[str, list[Syllable]] = {}
    rule_hit_counts: Counter[str] = Counter()
    word_fired_rules: dict[str, list[str]] = {}

    for lex in parent.lexicon.entries:
        new_syls, fired = _apply_rule_chain(lex.syllables, rules)
        evolved_syls_by_id[lex.id] = new_syls
        word_fired_rules[lex.id] = fired
        for rid in fired:
            rule_hit_counts[rid] += 1

    # -----------------------------------------------------------------------
    # 3. Reconstruct Daughter Phonology & Phonotactics from Evolved Surface!
    # -----------------------------------------------------------------------
    daughter_ph = _rebuild_phonology_from_surface(
        parent.phonology, list(evolved_syls_by_id.values()), root_rng.fork("phono")
    )
    daughter_pt = _rebuild_phonotactics_from_surface(
        parent.phonotactics,
        daughter_ph,
        list(evolved_syls_by_id.values()),
        rule_id_set,
        enable_harmony=(ec.evolution_profile == "harmonic_steppe"),
    )

    parent_c_set = set(parent.phonology.consonant_ipas)
    daughter_c_set = set(daughter_ph.consonant_ipas)
    parent_v_set = set(parent.phonology.vowel_ipas)
    daughter_v_set = set(daughter_ph.vowel_ipas)
    phonemes_gained = sorted((daughter_c_set - parent_c_set) | (daughter_v_set - parent_v_set))
    phonemes_lost = sorted((parent_c_set - daughter_c_set) | (parent_v_set - daughter_v_set))

    # -----------------------------------------------------------------------
    # 4. Evolve Morphology (Sound-Shifted Affixes + Erosion + Grammaticalization!)
    # -----------------------------------------------------------------------
    rng = root_rng.fork("grammar")
    pm = parent.morphology
    m_cfg = pm.resolved_config.model_copy(deep=True)
    grammar_changes: list[str] = []

    cases = list(pm.cases)
    numbers = list(pm.numbers)
    genders = list(pm.genders)
    tenses = list(pm.tenses)
    aspects = list(pm.aspects)
    moods = list(pm.moods)
    evidentials = list(pm.evidentials)
    voices = list(pm.voices)
    persons = list(pm.persons)

    number_affixes = {k: _evolve_affix(v, rules, daughter_pt) for k, v in pm.number_affixes.items()}
    case_affixes = {k: _evolve_affix(v, rules, daughter_pt) for k, v in pm.case_affixes.items()}
    fusional_noun_paradigms = {
        cls: {pair: _evolve_affix(af, rules, daughter_pt) for pair, af in tbl.items()}
        for cls, tbl in pm.fusional_noun_paradigms.items()
    }
    gender_markers = {k: _evolve_affix(v, rules, daughter_pt) for k, v in pm.gender_markers.items()}
    definite_marker = _evolve_affix(pm.definite_marker, rules, daughter_pt) if pm.definite_marker else None
    indefinite_marker = _evolve_affix(pm.indefinite_marker, rules, daughter_pt) if pm.indefinite_marker else None
    voice_affixes = {k: _evolve_affix(v, rules, daughter_pt) for k, v in pm.voice_affixes.items()}
    aspect_affixes = {k: _evolve_affix(v, rules, daughter_pt) for k, v in pm.aspect_affixes.items()}
    tense_affixes = {k: _evolve_affix(v, rules, daughter_pt) for k, v in pm.tense_affixes.items()}
    mood_affixes = {k: _evolve_affix(v, rules, daughter_pt) for k, v in pm.mood_affixes.items()}
    evidential_affixes = {k: _evolve_affix(v, rules, daughter_pt) for k, v in pm.evidential_affixes.items()}
    subject_affixes = {k: _evolve_affix(v, rules, daughter_pt) for k, v in pm.subject_affixes.items()}
    object_affixes = {k: _evolve_affix(v, rules, daughter_pt) for k, v in pm.object_affixes.items()}
    fusional_verb_paradigms = {
        cls: {pair: _evolve_affix(af, rules, daughter_pt) for pair, af in tbl.items()}
        for cls, tbl in pm.fusional_verb_paradigms.items()
    }
    derivational_affixes = {
        k: [_evolve_affix(af, rules, daughter_pt) for af in afs]
        for k, afs in pm.derivational_affixes.items()
    }
    pronoun_stems = {k: _apply_rule_chain(v, rules)[0] for k, v in pm.pronoun_stems.items()}
    possessive_affixes = {k: _evolve_affix(v, rules, daughter_pt) for k, v in pm.possessive_affixes.items()}
    irregular_verbs = {
        vg: {tk: _apply_rule_chain(vs, rules)[0] for tk, vs in tmap.items()}
        for vg, tmap in pm.irregular_verbs.items()
    }
    definite_paradigm = {k: _evolve_affix(v, rules, daughter_pt) for k, v in pm.definite_paradigm.items()}
    indefinite_paradigm = {k: _evolve_affix(v, rules, daughter_pt) for k, v in pm.indefinite_paradigm.items()}
    open_stem_allomorphs = {k: _evolve_affix(v, rules, daughter_pt) for k, v in pm.open_stem_allomorphs.items()}
    suppletive_pronouns = {k: _apply_rule_chain(v, rules)[0] for k, v in pm.suppletive_pronouns.items()}
    irregular_plurals = {k: _apply_rule_chain(v, rules)[0] for k, v in pm.irregular_plurals.items()}
    suppletive_comparatives = {
        ak: {dk: _apply_rule_chain(ds, rules)[0] for dk, ds in dmap.items()}
        for ak, dmap in pm.suppletive_comparatives.items()
    }
    gender_case_overrides = {k: _evolve_affix(v, rules, daughter_pt) for k, v in pm.gender_case_overrides.items()}
    verb_gender_affixes = {k: _evolve_affix(v, rules, daughter_pt) for k, v in pm.verb_gender_affixes.items()}
    syncretism_notes = list(pm.syncretism_notes)

    # Historical Morphological Cycle: Case Erosion vs. Grammaticalization Renewal!
    if ec.enable_morphosyntactic_drift:
        erosive = ec.evolution_profile in ("leniting_romance", "innovative_analytic", "tonogenetic_asian") or ("apocope" in rule_id_set and centuries >= 6)
        if erosive and len(cases) >= 4:
            # Romance/Germanic-style case reduction via phonological erosion
            drop_n = min(len(cases) - 2, max(1, centuries // 3))
            if ec.evolution_profile == "innovative_analytic" and centuries >= 8:
                drop_n = len(cases)
            dropped = cases[len(cases) - drop_n :]
            cases = cases[: len(cases) - drop_n]
            for d_cs in dropped:
                case_affixes.pop(d_cs, None)
            m_cfg.cases = list(cases)
            m_cfg.case_count = len(cases)
            grammar_changes.append(
                f"Case erosion (Campbell 2013): lost {', '.join(dropped)} ({len(pm.cases)} → {len(cases)} cases) due to final-syllable attrition."
            )
            if len(cases) == 0 and m_cfg.morph_type in ("fusional", "agglutinative"):
                m_cfg.morph_type = "isolating" if ec.evolution_profile in ("innovative_analytic", "tonogenetic_asian") else "fusional"
                grammar_changes.append(f"Morphological cycle shift: drifted toward `{m_cfg.morph_type}` typology.")

        # Dual number loss (common across Indo-European & Semitic history!)
        if "DU" in numbers and centuries >= 5 and rng.bernoulli(0.55):
            numbers.remove("DU")
            number_affixes.pop("DU", None)
            m_cfg.number_system = "sg_pl"
            grammar_changes.append("Number simplification: lost Dual (`DU`), retaining Singular/Plural.")

        # Historical Umlaut Morphologization (Campbell 2013; Proto-Germanic *-iz -> English/German/Sindarin umlaut plurals!)
        if "i_umlaut" in rule_id_set and "apocope" in rule_id_set and "PL" in number_affixes:
            pl_af = number_affixes["PL"]
            if pl_af.mode != "umlaut":
                number_affixes["PL"] = AffixForm(
                    syllables=pl_af.syllables, position="mutation", gloss="PL",
                    ortho="~UML", ipa="/~UML/", mode="umlaut",
                )
                cur_muts = list(m_cfg.stem_mutations) if isinstance(m_cfg.stem_mutations, list) else []
                if "umlaut" not in cur_muts:
                    cur_muts.append("umlaut")
                    m_cfg.stem_mutations = cur_muts
                grammar_changes.append(
                    "Umlaut morphologization (Campbell 2013): final-vowel apocope left regressive i-umlaut (`~UML`) as the grammatical plural marker."
                )

    # Grammaticalization (Heine & Kuteva 2002 *World Lexicon of Grammaticalization*)
    if ec.enable_grammaticalization:
        # 1. Definite article grammaticalizes from distal demonstrative "that"
        #    (Latin ille → French le; Old Norse hinn → Swedish -en; Balkan postposed article!)
        if m_cfg.definiteness == "none" and "that" in evolved_syls_by_id and rng.bernoulli(0.45):
            dem_s = evolved_syls_by_id["that"][:1]
            o_d, ipa_d = daughter_pt.render_word(dem_s)
            art_kind = rng.weighted_choice([
                ("def_article", 0.45),
                ("affixal_def_suffix", 0.30),
                ("def_article_post", 0.15),
                ("affixal_def_prefix", 0.10),
            ])
            pos_map = {
                "def_article": "particle_pre",
                "def_article_post": "particle_post",
                "affixal_def_suffix": "suffix",
                "affixal_def_prefix": "prefix",
            }
            definite_marker = AffixForm(dem_s, pos_map[art_kind], "DEF", o_d, ipa_d)
            m_cfg.definiteness = art_kind
            m_cfg.article_agreement = "invariant"
            grammar_changes.append(
                f"Grammaticalization (Heine & Kuteva 2002): distal demonstrative *that* eroded into definite marker `{o_d}` (`{art_kind}`)."
            )
        # 2. Future tense grammaticalizes from motion/volition verb "go" or "want" (English going to / Balkan volo!)
        if "FUT" not in tenses and ("want" in evolved_syls_by_id or "walk" in evolved_syls_by_id) and rng.bernoulli(0.50):
            src_w = "want" if "want" in evolved_syls_by_id else "walk"
            fut_s = evolved_syls_by_id[src_w][:1]
            o_f, ipa_f = daughter_pt.render_word(fut_s)
            pos = "particle_pre" if m_cfg.morph_type == "isolating" else ("suffix" if "suffix" in m_cfg.affix_position else "prefix")
            tenses.append("FUT")
            tense_affixes["FUT"] = AffixForm(fut_s, pos, "FUT", o_f, ipa_f)
            m_cfg.tense_system = "past_pres_fut" if "PST" in tenses else "future_nonfuture"
            grammar_changes.append(
                f"Grammaticalization (Heine & Kuteva 2002): verb *{src_w}* bleached into Future marker `{o_f}`."
            )
        # 3. Harmonic/Steppe agglutinative case growth: adposition fuses into new Locative/Instrumental case!
        if ec.evolution_profile == "harmonic_steppe" and len(cases) < 10:
            for adp_k, new_case in [("in", "INESS"), ("from", "ABL"), ("with", "INS"), ("to", "ALL")]:
                if new_case not in cases and adp_k in parent.syntax.adposition_stems:
                    adp_ev = _apply_rule_chain(parent.syntax.adposition_stems[adp_k], rules)[0][:1]
                    o_c, ipa_c = daughter_pt.render_word(adp_ev)
                    cases.append(new_case)
                    case_affixes[new_case] = AffixForm(adp_ev, "suffix", new_case, o_c, ipa_c)
                    m_cfg.cases = list(cases)
                    m_cfg.case_count = len(cases)
                    grammar_changes.append(
                        f"Agglutinative grammaticalization (Heine & Kuteva 2002): postposition *{adp_k}* fused into `{new_case}` suffix `-{o_c}`."
                    )
                    break

    daughter_morph = MorphologySystem(
        phonotactics=daughter_pt,
        resolved_config=m_cfg,
        cases=cases,
        numbers=numbers,
        genders=genders,
        tenses=tenses,
        aspects=aspects,
        moods=moods,
        evidentials=evidentials,
        voices=voices,
        persons=persons,
        number_affixes=number_affixes,
        case_affixes=case_affixes,
        fusional_noun_paradigms=fusional_noun_paradigms,
        gender_markers=gender_markers,
        definite_marker=definite_marker,
        indefinite_marker=indefinite_marker,
        voice_affixes=voice_affixes,
        aspect_affixes=aspect_affixes,
        tense_affixes=tense_affixes,
        mood_affixes=mood_affixes,
        evidential_affixes=evidential_affixes,
        subject_affixes=subject_affixes,
        object_affixes=object_affixes,
        fusional_verb_paradigms=fusional_verb_paradigms,
        irregular_verbs=irregular_verbs,
        derivational_affixes=derivational_affixes,
        templatic_patterns=copy.deepcopy(pm.templatic_patterns),
        wf_weights=dict(pm.wf_weights),
        pronoun_stems=pronoun_stems,
        possessive_affixes=possessive_affixes,
        definite_paradigm=definite_paradigm,
        indefinite_paradigm=indefinite_paradigm,
        suppletive_pronouns=suppletive_pronouns,
        irregular_plurals=irregular_plurals,
        suppletive_comparatives=suppletive_comparatives,
        open_stem_allomorphs=open_stem_allomorphs,
        gender_case_overrides=gender_case_overrides,
        verb_gender_affixes=verb_gender_affixes,
        syncretism_notes=syncretism_notes,
        valency_orientation=pm.valency_orientation,
    )

    # -----------------------------------------------------------------------
    # 5. Evolve Syntax (Word-Order Drift & Jespersen's Negation Cycle)
    # -----------------------------------------------------------------------
    ps = parent.syntax
    s_cfg = ps.resolved_config.model_copy(deep=True)
    neg_m = _evolve_affix(ps.neg_marker, rules, daughter_pt)
    neg_post = _evolve_affix(ps.neg_marker_post, rules, daughter_pt) if ps.neg_marker_post else None
    q_m = _evolve_affix(ps.question_marker, rules, daughter_pt) if ps.question_marker else None
    rel_m = _evolve_affix(ps.relativizer, rules, daughter_pt)
    gen_m = _evolve_affix(ps.genitive_linker, rules, daughter_pt)
    cop_s = _apply_rule_chain(ps.copula_stem, rules)[0]
    exist_s = _apply_rule_chain(ps.existential_stem or ps.copula_stem, rules)[0]
    expl_p = _evolve_affix(ps.expletive_pronoun, rules, daughter_pt) if ps.expletive_pronoun else None
    indf_s = _evolve_affix(ps.indefinite_subj, rules, daughter_pt) if ps.indefinite_subj else None
    aux_stems_d = {k: _apply_rule_chain(v, rules)[0] for k, v in ps.aux_stems.items()}
    nonfin_d = {k: _evolve_affix(v, rules, daughter_pt) for k, v in ps.nonfinite_affixes.items()}
    adp_stems = {k: _apply_rule_chain(v, rules)[0] for k, v in ps.adposition_stems.items()}
    circ_post = {k: _apply_rule_chain(v, rules)[0] for k, v in ps.circumposition_post.items()}
    discourse_m = {k: _evolve_affix(v, rules, daughter_pt) for k, v in ps.discourse_markers.items()}
    alienable_poss_m = _evolve_affix(ps.alienable_poss_marker, rules, daughter_pt) if ps.alienable_poss_marker else None
    dom_m = _evolve_affix(ps.dom_marker, rules, daughter_pt) if ps.dom_marker else None
    num_clfs_d = {k: _evolve_affix(v, rules, daughter_pt) for k, v in ps.numeral_classifiers.items()}
    # Historical DOM renewal (Romance/Hindi pattern): if ACC case eroded while DOM was active,
    # grammaticalize the dative/allative adposition ("to") as an analytic DOM particle (Spanish personal 'a')!
    if s_cfg.differential_object_marking != "none" and "ACC" not in cases and dom_m is None and "to" in adp_stems:
        to_o, to_ipa = daughter_pt.render_word(adp_stems["to"])
        dom_pos = "particle_post" if s_cfg.word_order in ("SOV", "OVS", "OSV") else "particle_pre"
        dom_m = AffixForm([s.copy() for s in adp_stems["to"]], dom_pos, "DOM", to_o, to_ipa)
        grammar_changes.append(
            f"DOM renewal (Romance personal 'a' cycle): ACC loss grammaticalized `{to_o}` ('to') as Differential Object Marker."
        )
    # Re-synthesize prep+article contractions in daughter if prepositional + pre-NP DEF
    daughter_contractions: dict[tuple[str, str], tuple[str, str]] = {}
    if s_cfg.adpositions == "prepositions" and definite_marker and definite_marker.position == "particle_pre":
        d_arts = list({af.ortho: af for af in ([definite_marker] + list(definite_paradigm.values())) if af.syllables}.values())[:4]
        for adp_k in ("in", "to", "from", "on", "of"):
            if adp_k not in adp_stems or not adp_stems[adp_k]:
                continue
            as0 = adp_stems[adp_k][0]
            for d_af in d_arts:
                ds0 = d_af.syllables[0]
                fused_s: list[Syllable] | None = None
                if as0.onset and not ds0.onset:
                    fused_s = [Syllable(onset=list(as0.onset), nucleus=ds0.nucleus, coda=list(ds0.coda), tone=ds0.tone)]
                elif not as0.coda and ds0.onset and len(ds0.onset) == 1 and [ds0.onset[0]] in daughter_pt.valid_codas:
                    fused_s = [Syllable(onset=list(as0.onset), nucleus=as0.nucleus, coda=[ds0.onset[0]], tone=as0.tone)]
                if fused_s:
                    fo, fipa = daughter_pt.render_word(fused_s)
                    ao, _ = daughter_pt.render_word(adp_stems[adp_k])
                    if fo and fo != ao and fo != d_af.ortho and len(fo) <= 5:
                        daughter_contractions[(adp_k, d_af.ortho)] = (fo, fipa)

    if ec.enable_morphosyntactic_drift:
        # Greenberg Universal 41: when case erodes in SOV/free languages, word order often fixes to SVO
        # (often passing through a West-Germanic-style V2 main + conservative SOV subordinate stage!)
        if s_cfg.word_order in ("SOV", "free") and len(cases) <= 2 and centuries >= 6 and rng.bernoulli(0.60):
            old_wo = s_cfg.word_order
            s_cfg.word_order = "SVO"
            if old_wo == "SOV" and rng.bernoulli(0.45):
                s_cfg.word_order_variation = "v2_subordinate_sov"
                wo_desc = "V2 main + conservative SOV subordinate (West Germanic cycle)"
            else:
                wo_desc = "SVO"
            if s_cfg.adpositions in ("postpositions", "none"):
                s_cfg.adpositions = "prepositions"
            grammar_changes.append(
                f"Syntactic drift (Greenberg Universal 41): loss of core case drove `{old_wo} → {wo_desc}` word order."
            )
        # Jespersen's (1917) Negation Cycle!
        if centuries >= 5 and rng.bernoulli(0.45):
            if s_cfg.negation_strategy == "preverbal_particle" and "one" in evolved_syls_by_id:
                reinf = evolved_syls_by_id["one"][:1]
                o_r, ipa_r = daughter_pt.render_word(reinf)
                neg_post = AffixForm(reinf, "particle_post", "NEG", o_r, ipa_r)
                s_cfg.negation_strategy = "bipartite"
                grammar_changes.append(
                    f"Jespersen's Cycle (Jespersen 1917): preverbal `{neg_m.ortho}` reinforced by postverbal `{o_r}` (bipartite `{neg_m.ortho} ... {o_r}`)."
                )
            elif s_cfg.negation_strategy == "bipartite" and neg_post is not None:
                neg_m = neg_post
                neg_post = None
                s_cfg.negation_strategy = "postverbal_particle"
                grammar_changes.append(
                    f"Jespersen's Cycle completion: preverbal negator dropped, leaving postverbal `{neg_m.ortho}`."
                )

    daughter_syn = SyntaxSystem(
        resolved_config=s_cfg,
        phonotactics=daughter_pt,
        morphology=daughter_morph,
        neg_marker=neg_m,
        neg_marker_post=neg_post,
        question_marker=q_m,
        relativizer=rel_m,
        genitive_linker=gen_m,
        copula_stem=cop_s,
        adposition_stems=adp_stems,
        circumposition_post=circ_post,
        wals_harmony_score=ps.wals_harmony_score,
        harmony_notes=list(ps.harmony_notes),
        discourse_markers=discourse_m,
        alienable_poss_marker=alienable_poss_m,
        prep_article_contractions=daughter_contractions,
        aux_stems=aux_stems_d,
        nonfinite_affixes=nonfin_d,
        existential_stem=exist_s,
        expletive_pronoun=expl_p,
        indefinite_subj=indf_s,
        dom_marker=dom_m,
        numeral_classifiers=num_clfs_d,
    )

    # -----------------------------------------------------------------------
    # 6. Evolve the 10,000-Word Lexicon: Sound Change + CLICS³ Semantic Drift
    #    + Pagel et al. (2007) Frequency-Dependent Lexical Replacement
    # -----------------------------------------------------------------------
    graph = load_semantic_graph()
    clics_neighbors: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for e in graph["edges"]:
        if e["rel"] == "colexification" and e["w"] >= 0.55:
            clics_neighbors[e["src"]].append((e["tgt"], float(e["w"])))

    lex_rng = root_rng.fork("lexicon")
    sem_rate = float(ec.semantic_drift_rate)
    rep_rate = float(ec.lexical_replacement_rate)

    # First pass: render all sound-shifted inherited cognates
    daughter_entries: list[Lexeme] = []
    by_id: dict[str, Lexeme] = {}
    used_orthos: set[str] = set()
    cognate_status_counts: Counter[str] = Counter()
    semantic_shift_examples: list[dict[str, str]] = []

    for plex in parent.lexicon.entries:
        ev_syls = evolved_syls_by_id[plex.id]
        o, ipa = daughter_pt.render_word(ev_syls)
        if not o:
            ev_syls = _clone_syls(plex.syllables)
            o, ipa = daughter_pt.render_word(ev_syls)

        fired = word_fired_rules.get(plex.id, [])
        status = "sound_shifted" if fired else "inherited"
        lex = Lexeme(
            id=plex.id,
            gloss=plex.gloss,
            pos=plex.pos,
            domain=plex.domain,
            definition=plex.definition,
            rank=plex.rank,
            ortho=o,
            ipa=ipa,
            syllables=ev_syls,
            origin=plex.origin,
            root_id=plex.root_id,
            parent_id=plex.parent_id,
            parent2_id=plex.parent2_id,
            relation=f"from:{plex.ortho}" if fired else plex.relation,
            segmented=plex.ortho + (f" > {o}" if o != plex.ortho else ""),
            morpheme_gloss=plex.morpheme_gloss,
            depth=plex.depth,
            consonant_root=plex.consonant_root,
            gender=plex.gender,
            decl_class=plex.decl_class,
            conj_class=plex.conj_class,
        )
        # Track historical cognate metadata via extra attributes cleanly serialized later
        lex._cognate_status = status  # type: ignore
        lex._parent_ortho = plex.ortho  # type: ignore
        lex._sound_changes = fired  # type: ignore
        by_id[lex.id] = lex
        used_orthos.add(o)

    # Second pass: CLICS³ Semantic Drift & Pagel et al. (2007) Frequency-Dependent Lexical Replacement
    # Pagel et al. (2007) Nature: high-frequency words (pronouns, numbers, Swadesh core) resist turnover!
    for plex in parent.lexicon.entries:
        cid = plex.id
        if plex.pos in ("PRON", "DET", "ADP", "CONJ", "NUM", "INTJ"):
            cognate_status_counts[by_id[cid]._cognate_status] += 1  # type: ignore
            continue

        # Pagel et al. (2007) inverse-frequency lexical replacement curve
        freq_exp = (math.log10(plex.rank + 5) / 4.0) ** 1.85
        p_rep = 1.0 - math.exp(-rep_rate * freq_exp * 2.1)
        p_sem = sem_rate * (0.45 if plex.rank < 300 else 1.0)

        # A. CLICS³ Semantic Shift: inherit a neighboring CLICS³ concept's evolved word!
        if clics_neighbors.get(cid) and lex_rng.bernoulli(p_sem):
            cands = [nb for nb, _w in clics_neighbors[cid] if nb in by_id and by_id[nb].pos == plex.pos]
            if cands:
                donor_id = lex_rng.choice(cands)
                donor = by_id[donor_id]
                old_o = by_id[cid].ortho
                new_syls = _clone_syls(donor.syllables)
                # Differentiate gently if exact collision with donor
                if donor.ortho in used_orthos and daughter_pt.valid_codas and len(new_syls) <= 2:
                    # Slight morphological extension or direct semantic shift
                    pass
                o_new, ipa_new = daughter_pt.render_word(new_syls)
                cur = by_id[cid]
                cur.ortho = o_new
                cur.ipa = ipa_new
                cur.syllables = new_syls
                cur.origin = "colexified"
                cur.root_id = donor.root_id
                cur.parent_id = donor_id
                cur.relation = f"semantic_shift<{donor.gloss}"
                cur.segmented = f"{donor.ortho} (← '{donor.gloss}')"
                cur.morpheme_gloss = f"SHIFT({donor.gloss})"
                cur._cognate_status = "semantic_shift"  # type: ignore
                cognate_status_counts["semantic_shift"] += 1
                if len(semantic_shift_examples) < 16:
                    semantic_shift_examples.append({
                        "concept": plex.gloss,
                        "old_parent_word": plex.ortho,
                        "new_word": o_new,
                        "shifted_from": donor.gloss,
                        "parent_donor_word": parent.lexicon.by_id[donor_id].ortho,
                    })
                continue

        # B. Lexical Replacement (Pagel et al. 2007): coin a fresh daughter word or compound!
        if lex_rng.bernoulli(p_rep):
            n_syl = daughter_pt.target_syllables_for_rank(plex.rank, plex.pos, lex_rng, is_core=(plex.rank <= 450))
            new_syls = daughter_pt.generate_root(lex_rng, target_syllables=n_syl, pos=plex.pos)
            o_new, ipa_new = daughter_pt.render_word(new_syls)
            if o_new and o_new not in used_orthos:
                used_orthos.add(o_new)
                cur = by_id[cid]
                cur.ortho = o_new
                cur.ipa = ipa_new
                cur.syllables = new_syls
                cur.origin = "root"
                cur.root_id = cid
                cur.parent_id = None
                cur.parent2_id = None
                cur.relation = f"lexical_renewal (replaced *{plex.ortho})"
                cur.segmented = o_new
                cur.morpheme_gloss = f"{plex.gloss}.NEW"
                cur.depth = 0
                cur._cognate_status = "replaced"  # type: ignore
                cognate_status_counts["replaced"] += 1
                continue

        cognate_status_counts[by_id[cid]._cognate_status] += 1  # type: ignore

    daughter_entries = [by_id[plex.id] for plex in parent.lexicon.entries]

    # Rebuild families & analytics
    families: dict[str, list[str]] = defaultdict(list)
    for lx in daughter_entries:
        families[lx.root_id].append(lx.id)
    origin_counts = Counter(lx.origin for lx in daughter_entries)

    buckets = [(1, 100), (101, 500), (501, 2000), (2001, 5000), (5001, 10000)]
    zipf_curve = []
    for lo, hi in buckets:
        sub = [lx for lx in daughter_entries if lo <= lx.rank <= hi]
        if sub:
            zipf_curve.append({
                "bucket": f"{lo}-{hi}",
                "count": len(sub),
                "mean_chars": round(sum(len(x.ortho) for x in sub) / len(sub), 2),
                "mean_syllables": round(sum(len(x.syllables) for x in sub) / len(sub), 2),
            })

    seg_freq: Counter[str] = Counter()
    for lx in daughter_entries:
        for syl in lx.syllables:
            for c in syl.onset:
                seg_freq[c] += 1
            seg_freq[syl.base_vowel()] += 1
            for c in syl.coda:
                seg_freq[c] += 1
    tot_segs = sum(seg_freq.values()) or 1
    top_phonemes = [
        {"ipa": s, "ortho": daughter_ph.romanize_segment(s), "pct": round(100.0 * cnt / tot_segs, 2)}
        for s, cnt in seg_freq.most_common(18)
    ]
    multi_families = sorted(
        [(rid, mems) for rid, mems in families.items() if len(mems) >= 3 and rid in by_id],
        key=lambda kv: (-len(kv[1]), by_id[kv[0]].rank),
    )

    # Compute Swadesh core cognate retention % (ranks 1..250)
    core_slice = daughter_entries[:250]
    core_cognates = sum(1 for lx in core_slice if getattr(lx, "_cognate_status", "inherited") in ("inherited", "sound_shifted"))
    swadesh_retention_pct = round(100.0 * core_cognates / max(1, len(core_slice)), 1)
    overall_retention_pct = round(
        100.0 * (cognate_status_counts["inherited"] + cognate_status_counts["sound_shifted"]) / max(1, len(daughter_entries)),
        1,
    )

    analytics = {
        "total_words": len(daughter_entries),
        "unique_forms": len({lx.ortho for lx in daughter_entries}),
        "num_families": len(families),
        "num_multiword_families": len(multi_families),
        "root_ratio": round(origin_counts["root"] / max(1, len(daughter_entries)), 3),
        "mean_chars": round(sum(len(x.ortho) for x in daughter_entries) / max(1, len(daughter_entries)), 2),
        "mean_syllables": round(sum(len(x.syllables) for x in daughter_entries) / max(1, len(daughter_entries)), 2),
        "origin_counts": dict(origin_counts.most_common()),
        "cognate_status_counts": dict(cognate_status_counts.most_common()),
        "swadesh_cognate_retention_pct": swadesh_retention_pct,
        "overall_cognate_retention_pct": overall_retention_pct,
        "zipf_length_curve": zipf_curve,
        "top_phonemes": top_phonemes,
        "showcase_families": [
            {"root_id": rid, "root_ortho": by_id[rid].ortho, "root_gloss": by_id[rid].gloss, "size": len(mems)}
            for rid, mems in multi_families[:24]
        ],
    }

    for lex in daughter_entries:
        lex.phonetic_ipa = daughter_pt.render_phonetic(lex.syllables)
    daughter_pt.populate_allophony_examples(daughter_entries)

    daughter_lexicon = GeneratedLexicon(entries=daughter_entries, by_id=by_id, families=dict(families), analytics=analytics)

    # -----------------------------------------------------------------------
    # 7. Evolve Endonym & Assemble Complete Daughter GeneratedLanguage
    # -----------------------------------------------------------------------
    if ec.name == "auto" or not str(ec.name).strip():
        # Evolve a native daughter endonym either from a shifted root or evolved parent tongue word
        name_rng = root_rng.fork("endonym")
        seed_syls = daughter_pt.generate_root(name_rng, target_syllables=2, pos="N")
        if "pertainym" in derivational_affixes and derivational_affixes["pertainym"] and name_rng.bernoulli(0.50):
            af = derivational_affixes["pertainym"][0]
            if af.position == "suffix" and af.syllables:
                seed_syls = daughter_pt.join_morphemes(seed_syls, af.syllables)
        endo_o, endo_ipa = daughter_pt.render_word(seed_syls)
        lang_name = endo_o[:1].upper() + endo_o[1:]
    else:
        lang_name = str(ec.name).strip()
        endo_ipa = f"/{lang_name.lower()}/"

    resolved_cfg = LanguageConfig(
        name=lang_name,
        seed=ec.seed,
        preset=parent.resolved_config.preset,
        aesthetic_profile=daughter_ph.aesthetic_profile,  # type: ignore
        phonology=daughter_ph.resolved_config,
        phonotactics=daughter_pt.resolved_config,
        morphology=m_cfg,
        syntax=s_cfg,
        lexicon=parent.resolved_config.lexicon.model_copy(deep=True),
    )

    realizer = ClauseRealizer(daughter_syn, daughter_lexicon.lookup_map())
    examples = realizer.generate_showcase_examples()
    paradigms = _build_paradigms(daughter_pt, daughter_morph, daughter_syn, daughter_lexicon)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    daughter = GeneratedLanguage(
        name=lang_name,
        endonym_ipa=endo_ipa,
        endonym_phonetic=daughter_pt.apply_allophony_to_ipa_phrase(endo_ipa),
        slug=_slugify(f"{lang_name}-{ec.seed}"),
        seed=ec.seed,
        resolved_config=resolved_cfg,
        phonology=daughter_ph,
        phonotactics=daughter_pt,
        morphology=daughter_morph,
        syntax=daughter_syn,
        lexicon=daughter_lexicon,
        realizer=realizer,
        examples=examples,
        paradigms=paradigms,
        generation_ms=elapsed_ms,
    )

    chronicle = {
        "parent_name": parent.name,
        "daughter_name": daughter.name,
        "centuries": centuries,
        "evolution_profile": ec.evolution_profile,
        "branch_label": ec.branch_label or ec.evolution_profile.replace("_", " ").title(),
        "evolution_config": ec.model_dump(),
        "sound_changes": [
            {
                "id": r.id,
                "name": r.name,
                "notation": r.notation,
                "category": r.category,
                "citation": r.citation,
                "description": r.description,
                "words_affected": rule_hit_counts[r.id],
            }
            for r in rules
        ],
        "phonemes_gained": phonemes_gained,
        "phonemes_lost": phonemes_lost,
        "grammar_changes": grammar_changes,
        "semantic_shifts": semantic_shift_examples,
        "swadesh_cognate_retention_pct": swadesh_retention_pct,
        "overall_cognate_retention_pct": overall_retention_pct,
        "cognate_status_counts": dict(cognate_status_counts),
        "evolution_ms": elapsed_ms,
    }
    return daughter, chronicle
