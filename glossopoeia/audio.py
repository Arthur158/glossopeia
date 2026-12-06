"""Playable IPA Pronunciation Engine — Kokoro-82M Neural Human Voices + eSpeak-NG + Formant Fallback.

Feeds Glossopoeia's raw IPA directly into Kokoro-82M (`is_phonemes=True`) for natural,
expressive, 24 kHz human speech across 10 multilingual voices (British, American, French,
Spanish, Italian, Japanese, Mandarin, Hindi — female & male), while preserving full
phoneme coverage across all 84 consonants, 17 vowels, stress `ˈ`, length `ː`, nasalization `̃`,
aspiration `ʰ`, palatalization `ʲ`, and tone contours. Falls back seamlessly to eSpeak-NG
or a pure-NumPy formant synthesizer if Kokoro weights are not installed.
"""

from __future__ import annotations

import array
import io
import math
import re
import shutil
import struct
import subprocess
import threading
import unicodedata
import wave
from functools import lru_cache
from pathlib import Path
from typing import Any

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None  # type: ignore

SAMPLE_RATE = 22050
TTS_DIR = Path(__file__).resolve().parent.parent / "data" / "tts"
KOKORO_MODEL_PATH = TTS_DIR / "kokoro-v1.0.int8.onnx"
KOKORO_VOICES_PATH = TTS_DIR / "voices-v1.0.bin"

_KOKORO_LOCK = threading.Lock()
_KOKORO_INSTANCE: Any = None
_KOKORO_CHECKED = False

# Curated human neural voices (Kokoro-82M) + optional analytical eSpeak-NG voice
VOICE_PROFILES: dict[str, dict[str, Any]] = {
    "neural_elvish_f": {
        "label": "Emma (Warm British F)",
        "engine": "kokoro",
        "kokoro_voice": "bf_emma",
        "variant": "+f3",
        "pitch_offset": 6,
        "base_f0": 210.0,
    },
    "neural_narrator_m": {
        "label": "George (Deep British M)",
        "engine": "kokoro",
        "kokoro_voice": "bm_george",
        "variant": "+m3",
        "pitch_offset": -10,
        "base_f0": 118.0,
    },
    "neural_soft_f": {
        "label": "Bella (Soft Warm F)",
        "engine": "kokoro",
        "kokoro_voice": "af_bella",
        "variant": "+f4",
        "pitch_offset": 10,
        "base_f0": 225.0,
    },
    "neural_bold_m": {
        "label": "Fenrir (Resonant M)",
        "engine": "kokoro",
        "kokoro_voice": "am_fenrir",
        "variant": "+m3",
        "pitch_offset": -12,
        "base_f0": 110.0,
    },
    "neural_french_f": {
        "label": "Siwis (French F · y/ø/ʁ)",
        "engine": "kokoro",
        "kokoro_voice": "ff_siwis",
        "variant": "+f3",
        "pitch_offset": 6,
        "base_f0": 215.0,
    },
    "neural_spanish_f": {
        "label": "Dora (Spanish F · Pure V)",
        "engine": "kokoro",
        "kokoro_voice": "ef_dora",
        "variant": "+f3",
        "pitch_offset": 4,
        "base_f0": 205.0,
    },
    "neural_italian_m": {
        "label": "Nicola (Italian M · Classical)",
        "engine": "kokoro",
        "kokoro_voice": "im_nicola",
        "variant": "+m3",
        "pitch_offset": -8,
        "base_f0": 122.0,
    },
    "neural_japanese_f": {
        "label": "Alpha (Japanese F · Crisp CV)",
        "engine": "kokoro",
        "kokoro_voice": "jf_alpha",
        "variant": "+f4",
        "pitch_offset": 8,
        "base_f0": 225.0,
    },
    "neural_mandarin_f": {
        "label": "Xiaoxiao (Mandarin F · Tonal)",
        "engine": "kokoro",
        "kokoro_voice": "zf_xiaoxiao",
        "variant": "+f4",
        "pitch_offset": 8,
        "base_f0": 220.0,
    },
    "neural_hindi_m": {
        "label": "Omega (Hindi M · Retroflex)",
        "engine": "kokoro",
        "kokoro_voice": "hm_omega",
        "variant": "+m3",
        "pitch_offset": -6,
        "base_f0": 125.0,
    },
    "espeak_phonetic": {
        "label": "Analytical eSpeak (Strict IPA)",
        "engine": "espeak",
        "kokoro_voice": "",
        "variant": "+f3",
        "pitch_offset": 4,
        "base_f0": 190.0,
    },
}

# Legacy voice ID aliases so old bookmarks/tests keep working seamlessly
VOICE_ALIASES: dict[str, str] = {
    "warm_female": "neural_elvish_f",
    "clear_female": "neural_soft_f",
    "deep_male": "neural_narrator_m",
    "formant_clear": "neural_spanish_f",
    "whisper": "neural_soft_f",
}

# Combining Unicode tone marks used by Glossopoeia Phonotactics
TONE_DIACRITICS: dict[str, str] = {
    "\u0301": "H",  # acute: high
    "\u0300": "L",  # grave: low
    "\u0304": "M",  # macron: mid
    "\u030c": "R",  # caron: rising
    "\u0302": "F",  # circumflex: falling
}

# Kokoro-82M native prosody arrows for tone contours
KOKORO_TONE_ARROWS: dict[str, str] = {
    "H": "↗",
    "L": "↓",
    "M": "→",
    "R": "↗",
    "F": "↘",
}

# Exact IPA -> Kokoro-82M 114-char native IPA vocabulary mapping
# (All 17 Glossopoeia vowels + length + nasal + stress + aspiration + palatalization + nearly all 84 consonants are native!)
IPA_TO_KOKORO: dict[str, str] = {
    # Tied affricates & doubly articulated stops (longest-match first)
    "t͡sʰ": "ʦʰ", "t͡sʼ": "ʦʔ", "t͡s": "ʦ",
    "t͡ʃʰ": "ʧʰ", "t͡ʃʼ": "ʧʔ", "t͡ʃ": "ʧ",
    "t͡ɕ": "ʨ", "d͡ʑ": "ʥ",
    "d͡z": "ʣ", "d͡ʒ": "ʤ",
    "t͡ɬ": "ʧ",
    "k͡p": "kp", "ɡ͡b": "ɡb", "g͡b": "ɡb",
    # Narrow phonetic allophones (unreleased stops, devoiced high vowels, dark-L, alveolopalatals, uvular nasal, vocalized r)
    "p̚": "p", "t̚": "t", "k̚": "k",
    "i\u0325": "ɪ", "u\u0325": "ʊ",
    "ɫ": "l", "ɕ": "ɕ", "ʑ": "ʒ", "ɴ": "ɴ", "ɐ": "ɐ", "ʝ": "ʝ",
    # Modified stops & fricatives
    "pʰ": "pʰ", "tʰ": "tʰ", "kʰ": "kʰ", "qʰ": "qʰ", "cʰ": "cʰ", "ʈʰ": "ʈʰ",
    "pʼ": "pʔ", "tʼ": "tʔ", "kʼ": "kʔ", "qʼ": "qʔ",
    "bʱ": "bʰ", "dʱ": "dʰ", "ɡʱ": "ɡʰ", "gʱ": "ɡʰ",
    "kʷ": "kw", "ɡʷ": "ɡw", "gʷ": "ɡw", "qʷ": "qw", "xʷ": "xw",
    "tʲ": "tʲ", "dʲ": "dʲ", "nʲ": "ɲ", "lʲ": "ʎ",
    "tˤ": "t", "dˤ": "d", "sˤ": "s",
    "r̥": "hɾ",
    # Plain consonants (nearly 1-to-1 with Kokoro's native IPA vocab!)
    "p": "p", "b": "b", "t": "t", "d": "d", "c": "c", "ɟ": "ɟ",
    "k": "k", "ɡ": "ɡ", "g": "ɡ", "q": "q", "ɢ": "ɡ", "ʔ": "ʔ",
    "ʈ": "ʈ", "ɖ": "ɖ",
    "m": "m", "n": "n", "ɳ": "ɳ", "ɲ": "ɲ", "ŋ": "ŋ",
    "f": "f", "v": "v", "ɸ": "ɸ", "β": "β",
    "θ": "θ", "ð": "ð", "s": "s", "z": "z", "ʃ": "ʃ", "ʒ": "ʒ",
    "ʂ": "ʂ", "ç": "ç", "x": "x", "ɣ": "ɣ", "χ": "χ", "ʁ": "ʁ",
    "ħ": "χ", "ʕ": "ʁ", "h": "h", "ɬ": "ʃ",
    "r": "ɾ", "ɾ": "ɾ", "ɽ": "ɽ", "ɹ": "ɹ",
    "l": "l", "ɭ": "l", "ʎ": "ʎ",
    "w": "w", "j": "j", "ʋ": "ʋ",
    # Nasalized vowels (Kokoro natively supports combining tilde `\u0303`!)
    "ã": "ɑ̃", "ɑ̃": "ɑ̃", "ẽ": "ɛ̃", "ɛ̃": "ɛ̃", "ĩ": "ĩ", "õ": "ɔ̃", "ɔ̃": "ɔ̃", "ũ": "ũ",
    # Long vowels (Kokoro natively supports `ː`!)
    "aː": "aː", "eː": "eː", "iː": "iː", "oː": "oː", "uː": "uː",
    "yː": "yː", "øː": "øː", "œː": "œː", "ɛː": "ɛː", "ɔː": "ɔː",
    "ɑː": "ɑː", "æː": "æː", "əː": "əː", "ɪː": "iː", "ʊː": "uː", "ɨː": "ɨː", "ɯː": "ɯː",
    # Short vowels (17/17 native in Kokoro!)
    "a": "a", "e": "e", "i": "i", "o": "o", "u": "u",
    "y": "y", "ø": "ø", "œ": "œ", "ɛ": "ɛ", "ɔ": "ɔ",
    "ɑ": "ɑ", "æ": "æ", "ə": "ə", "ɪ": "ɪ", "ʊ": "ʊ",
    "ɨ": "ɨ", "ɯ": "ɯ",
}
_SORTED_KOKORO_KEYS = sorted(IPA_TO_KOKORO.keys(), key=len, reverse=True)

# Exact IPA -> eSpeak-NG phoneme mapping for base voice `de` (fallback / strict analytical voice)
IPA_TO_ESPEAK_DE: dict[str, str] = {
    "t͡sʰ": "tsh", "t͡sʼ": "ts?", "t͡s": "ts",
    "t͡ʃʰ": "tSh", "t͡ʃʼ": "tS?", "t͡ʃ": "tS",
    "t͡ɕ": "tS", "d͡ʑ": "dZ",
    "d͡z": "dz", "d͡ʒ": "dZ",
    "p̚": "p", "t̚": "t", "k̚": "k",
    "i\u0325": "i", "u\u0325": "u",
    "ɫ": "l", "ɕ": "S", "ʑ": "Z", "ɴ": "N", "ɐ": "a", "ʝ": "j", "ˑ": ":",
    "t͡ɬ": "tl#",
    "k͡p": "kp", "ɡ͡b": "gb", "g͡b": "gb",
    "pʰ": "ph", "tʰ": "th", "kʰ": "kh", "qʰ": "qh", "cʰ": "ch", "ʈʰ": "th",
    "pʼ": "p?", "tʼ": "t?", "kʼ": "k?", "qʼ": "q?",
    "bʱ": "bh", "dʱ": "dh", "ɡʱ": "gh", "gʱ": "gh",
    "kʷ": "kw", "ɡʷ": "gw", "gʷ": "gw", "qʷ": "qw", "xʷ": "xw",
    "tʲ": "tj", "dʲ": "dj", "nʲ": "n^", "lʲ": "l^",
    "tˤ": "t", "dˤ": "d", "sˤ": "s",
    "r̥": "hr",
    "p": "p", "b": "b", "t": "t", "d": "d", "c": "c", "ɟ": "J",
    "k": "k", "ɡ": "g", "g": "g", "q": "q", "ɢ": "g", "ʔ": "?",
    "ʈ": "t", "ɖ": "d",
    "m": "m", "n": "n", "ɳ": "n.", "ɲ": "n^", "ŋ": "N",
    "f": "f", "v": "v", "ɸ": "f", "β": "B",
    "θ": "T", "ð": "D", "s": "s", "z": "z", "ʃ": "S", "ʒ": "Z",
    "ʂ": "s.", "ç": "C", "x": "x", "ɣ": "Q", "χ": "X", "ʁ": "R",
    "ħ": "x", "ʕ": "Q", "h": "h", "ɬ": "l#",
    "r": "r", "ɾ": "r/", "ɽ": "r/", "ɹ": "r",
    "l": "l", "ɭ": "l.", "ʎ": "l^",
    "w": "w", "j": "j", "ʋ": "v#",
    "ã": "A~", "ɑ̃": "A~", "ẽ": "E~", "ɛ̃": "E~", "ĩ": "i", "õ": "O~", "ɔ̃": "O~", "ũ": "u",
    "aː": "a:", "eː": "e:", "iː": "i:", "oː": "o:", "uː": "u:",
    "yː": "y:", "øː": "W:", "œː": "W:", "ɛː": "E:", "ɔː": "O:",
    "ɑː": "A:", "æː": "E:", "əː": "@", "ɪː": "i:", "ʊː": "u:", "ɨː": "i:", "ɯː": "u:",
    "a": "a", "e": "e", "i": "i", "o": "o", "u": "u",
    "y": "y", "ø": "W", "œ": "W", "ɛ": "E", "ɔ": "O",
    "ɑ": "A", "æ": "E", "ə": "@", "ɪ": "I", "ʊ": "U",
    "ɨ": "I", "ɯ": "U",
}

IPA_OVERRIDES_AR: dict[str, str] = {
    "ħ": "H", "ʕ": "A",
    "tˤ": "t", "dˤ": "d", "sˤ": "s",
    "y": "i", "ø": "o", "œ": "o", "ɛ": "e", "ɔ": "o",
    "ɑ": "a", "æ": "a", "ɪ": "i", "ʊ": "u", "ɨ": "i", "ɯ": "u",
    "ã": "a", "ẽ": "e", "õ": "o", "ɔ̃": "o", "ɛ̃": "e", "ɑ̃": "a",
    "yː": "i:", "øː": "o:", "œː": "o:", "ɛː": "e:", "ɔː": "o:", "ɑː": "a:",
}

IPA_OVERRIDES_TR: dict[str, str] = {
    "ɢ": "G", "ɯ": "@", "æ": "&", "ɑ": "a", "ə": "@",
    "ã": "a", "ɑ̃": "a", "ẽ": "E", "ɛ̃": "E", "õ": "O", "ɔ̃": "O",
}

_SORTED_IPA_KEYS = sorted(IPA_TO_ESPEAK_DE.keys(), key=len, reverse=True)

VOWEL_FORMANTS: dict[str, tuple[float, float, float]] = {
    "i": (280, 2250, 2900), "y": (280, 1800, 2400), "ɪ": (400, 1950, 2550),
    "e": (410, 2050, 2650), "ø": (410, 1550, 2250), "ɛ": (560, 1800, 2500),
    "œ": (560, 1450, 2250), "æ": (680, 1700, 2450), "a": (750, 1300, 2500),
    "ɑ": (720, 1100, 2500), "ɔ": (570, 880, 2450), "o": (450, 800, 2400),
    "ʊ": (420, 1020, 2280), "u": (310, 820, 2250), "ə": (500, 1450, 2450),
    "ɨ": (320, 1550, 2450), "ɯ": (320, 1150, 2350),
}


def has_espeak_ng() -> bool:
    return shutil.which("espeak-ng") is not None


def has_kokoro() -> bool:
    if not (KOKORO_MODEL_PATH.exists() and KOKORO_VOICES_PATH.exists()):
        return False
    try:
        import kokoro_onnx  # noqa: F401
        import onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


def _get_kokoro() -> Any:
    """Thread-safe lazy singleton for Kokoro-82M tuned to 4 CPU threads for low latency."""
    global _KOKORO_INSTANCE, _KOKORO_CHECKED
    if _KOKORO_INSTANCE is not None:
        return _KOKORO_INSTANCE
    with _KOKORO_LOCK:
        if _KOKORO_INSTANCE is not None:
            return _KOKORO_INSTANCE
        if _KOKORO_CHECKED:
            return None
        _KOKORO_CHECKED = True
        if not has_kokoro():
            return None
        try:
            import onnxruntime as ort
            from kokoro_onnx import Kokoro

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(
                str(KOKORO_MODEL_PATH),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            _KOKORO_INSTANCE = Kokoro.from_session(sess, str(KOKORO_VOICES_PATH))
            return _KOKORO_INSTANCE
        except Exception:
            return None


def _select_base_voice(ipa: str) -> tuple[str, dict[str, str]]:
    if any(ch in ipa for ch in ("ħ", "ʕ")):
        merged = dict(IPA_TO_ESPEAK_DE)
        merged.update(IPA_OVERRIDES_AR)
        return "ar", merged
    if any(ch in ipa for ch in ("ɯ", "ɢ", "æ")) and not any(ch in ipa for ch in ("ɑ", "ɔ̃", "ɑ̃")):
        merged = dict(IPA_TO_ESPEAK_DE)
        merged.update(IPA_OVERRIDES_TR)
        return "tr", merged
    return "de", IPA_TO_ESPEAK_DE


def _extract_word_tone(raw_word: str) -> tuple[str, str | None]:
    nfd = unicodedata.normalize("NFD", raw_word)
    out_chars: list[str] = []
    tones: list[str] = []
    for ch in nfd:
        if ch in TONE_DIACRITICS:
            tones.append(TONE_DIACRITICS[ch])
        else:
            out_chars.append(ch)
    return "".join(out_chars), (tones[-1] if tones else None)


def ipa_to_kokoro_sentences(ipa: str) -> list[str]:
    """
    Compile Glossopoeia IPA into natural Kokoro-82M phoneme sentences (splitting on `|` / `.` / `!` / `?`
    and keeping each chunk well below Kokoro's 500-phoneme limit for crisp, expressive prosody!).
    """
    raw = ipa.strip().replace("/", " ").replace("[", " ").replace("]", " ")
    # Split long passages on explicit sentence separators `|` or sentence-ending punctuation
    raw_clauses = [c.strip() for c in re.split(r"\s*\|\s*|(?<=[.!?])\s+", raw) if c.strip()]
    if not raw_clauses:
        raw_clauses = [raw]

    sentences: list[str] = []
    for clause in raw_clauses:
        end_punct = ""
        if clause and clause[-1] in (".", "!", "?"):
            end_punct = clause[-1]
            clause = clause[:-1]

        out_words: list[str] = []
        for raw_w in re.split(r"\s+", clause):
            if not raw_w:
                continue
            trail_comma = ""
            if raw_w[-1] in (",", ";", ":"):
                trail_comma = ","
                raw_w = raw_w[:-1]
            if not raw_w:
                continue

            # Preserve per-syllable tone contours via Kokoro's native prosody arrows!
            nfd = unicodedata.normalize("NFD", raw_w)
            w_out: list[str] = []
            i = 0
            n = len(nfd)
            while i < n:
                ch = nfd[i]
                if ch in (".", "-", "~", "/", "[", "]"):
                    i += 1
                    continue
                if ch == "ˈ":
                    w_out.append("ˈ")
                    i += 1
                    continue
                if ch == "ˌ":
                    w_out.append("ˌ")
                    i += 1
                    continue
                if ch in TONE_DIACRITICS:
                    arrow = KOKORO_TONE_ARROWS.get(TONE_DIACRITICS[ch], "")
                    if arrow:
                        w_out.append(arrow)
                    i += 1
                    continue

                matched = False
                for k in _SORTED_KOKORO_KEYS:
                    if nfd.startswith(k, i):
                        w_out.append(IPA_TO_KOKORO[k])
                        i += len(k)
                        matched = True
                        break
                if matched:
                    continue

                if ch in ("ː", "ˑ"):
                    if w_out and not w_out[-1].endswith("ː"):
                        w_out[-1] = w_out[-1] + "ː"
                    i += 1
                    continue
                if unicodedata.category(ch).startswith("M"):
                    i += 1
                    continue
                if ch.isalpha() and ch.isascii():
                    w_out.append(ch.lower())
                i += 1

            w_str = "".join(w_out)
            if w_str:
                out_words.append(w_str + trail_comma)

        # Chunk long clauses softly (~280 phoneme chars per chunk)
        cur_chunk: list[str] = []
        cur_len = 0
        for w in out_words:
            if cur_len + len(w) + 1 > 280 and cur_chunk:
                sentences.append(" ".join(cur_chunk) + ".")
                cur_chunk = []
                cur_len = 0
            cur_chunk.append(w)
            cur_len += len(w) + 1
        if cur_chunk:
            # Adding final period gives Kokoro natural falling declarative cadence on sentences!
            punct = end_punct if end_punct else ("." if len(cur_chunk) >= 3 else "")
            sentences.append(" ".join(cur_chunk) + punct)

    return sentences


def ipa_word_to_espeak(word: str, table: dict[str, str]) -> str:
    out: list[str] = []
    i = 0
    n = len(word)
    while i < n:
        ch = word[i]
        if ch in (".", "/", "[", "]", "-", "~"):
            i += 1
            continue
        if ch == "ˈ":
            out.append("'")
            i += 1
            continue
        if ch == "ˌ":
            out.append(",")
            i += 1
            continue

        matched = False
        for k in _SORTED_IPA_KEYS:
            if word.startswith(k, i):
                out.append(table[k])
                i += len(k)
                matched = True
                break
        if matched:
            continue

        if ch == "ː":
            if out and not out[-1].endswith(":"):
                out[-1] = out[-1] + ":"
            i += 1
            continue
        if unicodedata.category(ch).startswith("M"):
            i += 1
            continue
        if ch.isalpha() and ch.isascii():
            out.append(ch.lower())
        i += 1
    return "".join(out)


def ipa_to_espeak_spec(ipa: str) -> dict[str, Any]:
    cleaned_raw = ipa.strip().replace("/", " ").replace("[", " ").replace("]", " ")
    base_voice, table = _select_base_voice(cleaned_raw)

    raw_chunks = [tok for tok in re.split(r"\s+", cleaned_raw) if tok]
    tokens: list[tuple[str, str | None, int]] = []
    has_tones = False

    for chunk in raw_chunks:
        if chunk in ("|", ",", ";", ":", "—"):
            if tokens:
                ph, tn, _ = tokens[-1]
                tokens[-1] = (ph, tn, 160)
            continue
        pause = 55
        if chunk[-1] in (".", "!", "?"):
            pause = 220
            chunk = chunk.rstrip(".!?")
        elif chunk[-1] in (",", ";", "|"):
            pause = 150
            chunk = chunk.rstrip(",;|")
        if not chunk:
            continue

        word_no_tone, tone = _extract_word_tone(chunk)
        if tone:
            has_tones = True
        es_ph = ipa_word_to_espeak(word_no_tone, table)
        if es_ph:
            tokens.append((es_ph, tone, pause))

    flat_str = " ".join(ph for ph, _, _ in tokens)
    return {
        "base_voice": base_voice,
        "has_tones": has_tones,
        "tokens": tokens,
        "espeak_flat": f"[[{flat_str}]]" if flat_str else "",
    }


def _extract_pcm_from_espeak_wav(raw_wav: bytes) -> tuple[int, bytes]:
    if len(raw_wav) < 44 or raw_wav[:4] != b"RIFF":
        raise ValueError("Invalid WAV output from espeak-ng")
    sr = struct.unpack_from("<I", raw_wav, 24)[0]
    pos = 12
    while pos + 8 <= len(raw_wav):
        cid = raw_wav[pos : pos + 4]
        csz = struct.unpack_from("<I", raw_wav, pos + 4)[0]
        if cid == b"data":
            pcm = raw_wav[pos + 8 :]
            if len(pcm) % 2 == 1:
                pcm = pcm[:-1]
            return sr, pcm
        if csz == 0 or pos + 8 + csz > len(raw_wav):
            break
        pos += 8 + csz
    pcm = raw_wav[44:]
    if len(pcm) % 2 == 1:
        pcm = pcm[:-1]
    return sr, pcm


def _trim_silence(samples: Any, sr: int, pad_ms: int = 18, thresh: int = 220) -> Any:
    pad = int(sr * pad_ms / 1000)
    if np is not None and isinstance(samples, np.ndarray):
        nz = np.flatnonzero(np.abs(samples) > thresh)
        if len(nz) == 0:
            return samples[: min(len(samples), int(sr * 0.06))]
        lo = max(0, int(nz[0]) - pad)
        hi = min(len(samples), int(nz[-1]) + pad)
        return samples[lo:hi]
    n = len(samples)
    lo = 0
    while lo < n and abs(samples[lo]) <= thresh:
        lo += 1
    hi = n - 1
    while hi > lo and abs(samples[hi]) <= thresh:
        hi -= 1
    if lo >= hi:
        return samples[: min(n, int(sr * 0.06))]
    return samples[max(0, lo - pad) : min(n, hi + pad)]


def _apply_fade(samples: Any, sr: int, fade_ms: int = 8) -> Any:
    fade_n = min(int(sr * fade_ms / 1000), len(samples) // 3)
    if fade_n <= 1:
        return samples
    if np is not None and isinstance(samples, np.ndarray):
        out = samples.astype(np.float32)
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        out[:fade_n] *= ramp
        out[-fade_n:] *= ramp[::-1]
        return out
    out_l = [float(x) for x in samples]
    for k in range(fade_n):
        w = k / fade_n
        out_l[k] *= w
        out_l[-(k + 1)] *= w
    return out_l


def _encode_wav_16bit(samples_float: Any, sr: int) -> bytes:
    target_peak = 26000.0
    if np is not None and isinstance(samples_float, np.ndarray):
        if len(samples_float) == 0:
            pcm_bytes = b"\x00\x00" * int(sr * 0.05)
        else:
            pk = float(np.max(np.abs(samples_float))) or 1.0
            scale = min(30000.0, target_peak / pk)
            clipped = np.clip(samples_float * scale, -32767.0, 32767.0).astype("<i2")
            pcm_bytes = clipped.tobytes()
    else:
        if not samples_float:
            pcm_bytes = b"\x00\x00" * int(sr * 0.05)
        else:
            pk = max(abs(x) for x in samples_float) or 1.0
            scale = min(30000.0, target_peak / pk)
            arr = array.array("h", (max(-32767, min(32767, int(x * scale))) for x in samples_float))
            pcm_bytes = arr.tobytes()

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _synth_espeak_chunk(voice_arg: str, phonemes: str, rate: int, pitch: int) -> tuple[int, Any]:
    cmd = [
        "espeak-ng",
        "-v", voice_arg,
        "-s", str(rate),
        "-p", str(pitch),
        "-g", "3",
        "--stdout",
        phonemes,
    ]
    raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=8)
    sr, pcm = _extract_pcm_from_espeak_wav(raw)
    if np is not None:
        return sr, np.frombuffer(pcm, dtype="<i2").copy()
    arr = array.array("h")
    arr.frombytes(pcm)
    return sr, arr


def _pitch_shift_contour(samples: Any, sr: int, tone: str) -> Any:
    if np is None or not isinstance(samples, np.ndarray) or len(samples) < 200:
        return samples
    n = len(samples)
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    if tone == "R":
        rate_curve = 0.88 + 0.28 * (t ** 1.2)
    elif tone == "F":
        rate_curve = 1.16 - 0.32 * (t ** 1.1)
    else:
        return samples
    phase = np.cumsum(rate_curve)
    phase = (phase - phase[0]) / max(1e-9, phase[-1] - phase[0]) * (n - 1)
    src_idx = np.arange(n, dtype=np.float64)
    return np.interp(phase, src_idx, samples.astype(np.float64)).astype(np.float32)


def _synth_kokoro(ipa: str, kokoro_voice: str, rate: int) -> tuple[bytes, str] | None:
    kokoro = _get_kokoro()
    if kokoro is None or np is None:
        return None
    sentences = ipa_to_kokoro_sentences(ipa)
    if not sentences:
        return None

    # Map rate (80..260, nominal 145) cleanly to Kokoro speed (0.70..1.35)
    speed = max(0.68, min(1.38, round(rate / 145.0, 2)))
    pieces: list[Any] = []
    sr = 24000

    with _KOKORO_LOCK:
        for idx, ph_sent in enumerate(sentences):
            if not ph_sent.strip():
                continue
            samples, sr = kokoro.create(ph_sent, voice=kokoro_voice, speed=speed, is_phonemes=True, trim=True)
            if samples is not None and len(samples) > 0:
                pieces.append(_apply_fade(samples.astype(np.float32), sr, fade_ms=8))
                if idx + 1 < len(sentences):
                    pieces.append(np.zeros(int(sr * 0.20), dtype=np.float32))

    if not pieces:
        return None
    merged = np.concatenate(pieces)
    # Add 20ms soft lead-in/out silence so browser playback never clips the very first consonant
    pad = np.zeros(int(sr * 0.02), dtype=np.float32)
    merged = np.concatenate([pad, merged, pad])
    return _encode_wav_16bit(merged, sr), f"kokoro-82m:{kokoro_voice}"


def _synth_formant_fallback(ipa: str, voice: str, rate: int, pitch: int) -> bytes:
    sr = SAMPLE_RATE
    prof = VOICE_PROFILES.get(voice, VOICE_PROFILES["neural_elvish_f"])
    base_f0 = float(prof["base_f0"]) * (0.75 + 0.5 * (pitch / 50.0))
    speed_mult = 145.0 / max(80, min(260, rate))

    cleaned = ipa.strip().replace("/", " ").replace("[", " ").replace("]", " ")
    chunks_out: list[float] = []
    rng_state = 1234567

    def next_noise(n_samp: int) -> list[float]:
        nonlocal rng_state
        res = []
        for _ in range(n_samp):
            rng_state = (1103515245 * rng_state + 12345) & 0x7FFFFFFF
            res.append((rng_state / 0x3FFFFFFF) - 1.0)
        return res

    words = [w for w in re.split(r"\s+", cleaned) if w and w not in ("|", ",", ".")]
    for w in words:
        w_clean, tone = _extract_word_tone(w)
        stressed = False
        for ch in w_clean:
            if ch == "ˈ":
                stressed = True
                continue
            if ch in (".", "-", "~", "ˌ"):
                continue
            if ch in VOWEL_FORMANTS:
                f1, f2, f3 = VOWEL_FORMANTS[ch]
                dur = (0.115 if stressed else 0.085) * speed_mult
                n_s = max(120, int(sr * dur))
                f0_start = base_f0 * (1.15 if stressed else 1.0)
                f0_end = f0_start
                if tone == "H":
                    f0_start = f0_end = base_f0 * 1.28
                elif tone == "L":
                    f0_start = f0_end = base_f0 * 0.78
                elif tone == "R":
                    f0_start, f0_end = base_f0 * 0.80, base_f0 * 1.30
                elif tone == "F":
                    f0_start, f0_end = base_f0 * 1.30, base_f0 * 0.76
                amp = 14000.0 if stressed else 10500.0
                for k in range(n_s):
                    t = k / sr
                    frac = k / max(1, n_s - 1)
                    f0 = f0_start + (f0_end - f0_start) * frac
                    env = math.sin(math.pi * frac) ** 0.45
                    sig = (
                        0.50 * math.sin(2.0 * math.pi * f0 * t)
                        + 0.30 * math.sin(2.0 * math.pi * f1 * t)
                        + 0.14 * math.sin(2.0 * math.pi * f2 * t)
                        + 0.06 * math.sin(2.0 * math.pi * f3 * t)
                    )
                    chunks_out.append(amp * env * sig)
                stressed = False
            elif ch.isalpha():
                dur = 0.045 * speed_mult
                n_s = max(80, int(sr * dur))
                ns = next_noise(n_s)
                amp = 4200.0 if ch in "szʃʒfθxhχɬ" else 2600.0
                chunks_out.extend(amp * (math.sin(math.pi * (k / n_s)) ** 0.6) * ns[k] for k in range(n_s))
        chunks_out.extend([0.0] * int(sr * 0.055 * speed_mult))

    if np is not None:
        return _encode_wav_16bit(np.array(chunks_out, dtype=np.float32), sr)
    return _encode_wav_16bit(chunks_out, sr)


@lru_cache(maxsize=512)
def synthesize_ipa_wav(
    ipa: str,
    voice: str = "neural_elvish_f",
    rate: int = 145,
    pitch: int = 50,
) -> tuple[bytes, str]:
    """
    Synthesize a Glossopoeia IPA string into a clean 16-bit mono WAV byte stream.
    Uses Kokoro-82M neural human voices when available, with eSpeak-NG & formant fallback.
    """
    ipa_clean = (ipa or "").strip()[:1500]
    if not ipa_clean:
        return _encode_wav_16bit([], SAMPLE_RATE), "empty"

    resolved_voice = VOICE_ALIASES.get(voice, voice)
    prof = VOICE_PROFILES.get(resolved_voice, VOICE_PROFILES["neural_elvish_f"])
    clamped_rate = max(80, min(260, int(rate)))
    clamped_pitch = max(10, min(95, int(pitch) + int(prof["pitch_offset"])))

    # 1. Primary path: Kokoro-82M Neural Human Voice (direct IPA phonemes -> 24kHz human audio!)
    if prof["engine"] == "kokoro" and has_kokoro():
        try:
            k_res = _synth_kokoro(ipa_clean, prof["kokoro_voice"], clamped_rate)
            if k_res is not None:
                return k_res
        except Exception:
            pass

    # 2. Fallback / Analytical eSpeak-NG path
    if not has_espeak_ng():
        return _synth_formant_fallback(ipa_clean, resolved_voice, clamped_rate, clamped_pitch), "formant_fallback"

    spec = ipa_to_espeak_spec(ipa_clean)
    if not spec["tokens"]:
        return _encode_wav_16bit([], SAMPLE_RATE), "empty"

    voice_arg = f"{spec['base_voice']}{prof['variant']}"
    try:
        if not spec["has_tones"]:
            sr, samples = _synth_espeak_chunk(voice_arg, spec["espeak_flat"], clamped_rate, clamped_pitch)
            trimmed = _trim_silence(samples, sr, pad_ms=25)
            faded = _apply_fade(trimmed, sr, fade_ms=8)
            return _encode_wav_16bit(faded, sr), f"espeak-ng:{voice_arg}"

        tone_pitch_map = {
            "H": min(96, clamped_pitch + 26),
            "M": clamped_pitch,
            "L": max(8, clamped_pitch - 24),
            "R": clamped_pitch,
            "F": clamped_pitch,
            None: clamped_pitch,
        }
        sr = SAMPLE_RATE
        pieces: list[Any] = []
        for es_ph, tone, pause_ms in spec["tokens"]:
            w_pitch = tone_pitch_map.get(tone, clamped_pitch)
            sr, seg = _synth_espeak_chunk(voice_arg, f"[[{es_ph}]]", clamped_rate, w_pitch)
            seg = _trim_silence(seg, sr, pad_ms=12)
            if tone in ("R", "F"):
                seg = _pitch_shift_contour(seg, sr, tone)
            seg_f = _apply_fade(seg, sr, fade_ms=6)
            pieces.append(seg_f)
            gap_n = int(sr * (pause_ms / 1000.0))
            if np is not None:
                pieces.append(np.zeros(gap_n, dtype=np.float32))
            else:
                pieces.extend([0.0] * gap_n)

        if np is not None:
            merged = np.concatenate([p if isinstance(p, np.ndarray) else np.array(p, dtype=np.float32) for p in pieces])
        else:
            merged = []
            for p in pieces:
                merged.extend(p if isinstance(p, list) else [p])
        return _encode_wav_16bit(merged, sr), f"espeak-ng-tonal:{voice_arg}"
    except Exception:
        return _synth_formant_fallback(ipa_clean, resolved_voice, clamped_rate, clamped_pitch), "formant_fallback"
