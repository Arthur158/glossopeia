"""English -> Conlang Discourse & Passage Translator built on Layer 4 ClauseRealizer.

Parses arbitrary English sentences and multi-sentence passages (lore, oaths, proverbs,
dialogue, comparatives, conditionals, complement clauses, clause chains, passives,
questions, imperatives) into structured grammatical clauses and realizes them faithfully
in any generated or evolved language with full inflection, word-order reordering,
split ergativity, external sandhi, and Leipzig interlinear glosses.
"""

from __future__ import annotations

import re
from typing import Any

from .generator import GeneratedLanguage
from .phonotactics import Syllable
from .syntax import ClauseRealizer


# ---------------------------------------------------------------------------
# Built-in English Morphological & Literary Mapping Tables (zero dependencies!)
# ---------------------------------------------------------------------------

IRREGULAR_VERBS: dict[str, tuple[str, str]] = {
    # form -> (lemma, tag: "PST" | "PTCP" | "PRS")
    "am": ("be", "PRS"), "is": ("be", "PRS"), "are": ("be", "PRS"),
    "was": ("be", "PST"), "were": ("be", "PST"), "been": ("be", "PTCP"),
    "had": ("have", "PST"), "has": ("have", "PRS"),
    "did": ("do", "PST"), "done": ("do", "PTCP"), "does": ("do", "PRS"),
    "saw": ("see", "PST"), "seen": ("see", "PTCP"),
    "went": ("go", "PST"), "gone": ("go", "PTCP"),
    "came": ("come", "PST"),
    "gave": ("give", "PST"), "given": ("give", "PTCP"),
    "took": ("take", "PST"), "taken": ("take", "PTCP"),
    "spoke": ("speak", "PST"), "spoken": ("speak", "PTCP"),
    "wrote": ("write", "PST"), "written": ("write", "PTCP"),
    "built": ("build", "PST"),
    "fought": ("fight", "PST"),
    "struck": ("strike", "PST"), "stricken": ("strike", "PTCP"),
    "won": ("win", "PST"),
    "shone": ("shine", "PST"),
    "blew": ("blow", "PST"), "blown": ("blow", "PTCP"),
    "found": ("find", "PST"),
    "heard": ("hear", "PST"),
    "knew": ("know", "PST"), "known": ("know", "PTCP"),
    "thought": ("think", "PST"),
    "felt": ("feel", "PST"),
    "held": ("hold", "PST"),
    "kept": ("keep", "PST"),
    "left": ("leave", "PST"),
    "brought": ("bring", "PST"),
    "sang": ("sing", "PST"), "sung": ("sing", "PTCP"),
    "drank": ("drink", "PST"), "drunk": ("drink", "PTCP"),
    "ate": ("eat", "PST"), "eaten": ("eat", "PTCP"),
    "fell": ("fall", "PST"), "fallen": ("fall", "PTCP"),
    "flew": ("fly", "PST"), "flown": ("fly", "PTCP"),
    "grew": ("grow", "PST"), "grown": ("grow", "PTCP"),
    "ran": ("run", "PST"),
    "stood": ("stand", "PST"),
    "told": ("tell", "PST"),
    "made": ("make", "PST"),
    "said": ("say", "PST"),
    "slept": ("sleep", "PST"),
    "wept": ("weep", "PST"),
    "broke": ("break", "PST"), "broken": ("break", "PTCP"),
    "chose": ("choose", "PST"), "chosen": ("choose", "PTCP"),
    "drew": ("draw", "PST"), "drawn": ("draw", "PTCP"),
    "drove": ("drive", "PST"), "driven": ("drive", "PTCP"),
    "forgave": ("forgive", "PST"), "forgiven": ("forgive", "PTCP"),
    "forgot": ("forget", "PST"), "forgotten": ("forget", "PTCP"),
    "froze": ("freeze", "PST"), "frozen": ("freeze", "PTCP"),
    "hid": ("hide", "PST"), "hidden": ("hide", "PTCP"),
    "lit": ("light", "PST"),
    "lost": ("lose", "PST"),
    "met": ("meet", "PST"),
    "paid": ("pay", "PST"),
    "rode": ("ride", "PST"), "ridden": ("ride", "PTCP"),
    "rose": ("rise", "PST"), "risen": ("rise", "PTCP"),
    "sent": ("send", "PST"),
    "shook": ("shake", "PST"), "shaken": ("shake", "PTCP"),
    "shot": ("shoot", "PST"),
    "sank": ("sink", "PST"), "sunk": ("sink", "PTCP"),
    "sat": ("sit", "PST"),
    "slew": ("kill", "PST"), "slain": ("kill", "PTCP"),
    "swore": ("swear", "PST"), "sworn": ("swear", "PTCP"),
    "swam": ("swim", "PST"), "swum": ("swim", "PTCP"),
    "taught": ("teach", "PST"),
    "threw": ("throw", "PST"), "thrown": ("throw", "PTCP"),
    "tore": ("tear", "PST"), "torn": ("tear", "PTCP"),
    "woke": ("wake", "PST"), "woken": ("wake", "PTCP"),
    "wore": ("wear", "PST"), "worn": ("wear", "PTCP"),
    "wove": ("weave", "PST"), "woven": ("weave", "PTCP"),
    "bound": ("bind", "PST"),
    "burnt": ("burn", "PST"),
    "caught": ("catch", "PST"),
    "dealt": ("deal", "PST"),
    "dug": ("dig", "PST"),
    "fed": ("feed", "PST"),
    "fled": ("flee", "PST"),
    "hung": ("hang", "PST"),
    "led": ("lead", "PST"),
    "lent": ("lend", "PST"),
    "meant": ("mean", "PST"),
    "sought": ("seek", "PST"),
    "sold": ("sell", "PST"),
    "spent": ("spend", "PST"),
    "understood": ("understand", "PST"),
    "began": ("begin", "PST"), "begun": ("begin", "PTCP"),
    "became": ("become", "PST"),
    "got": ("get", "PST"), "gotten": ("get", "PTCP"),
    "put": ("put", "PST"), "cut": ("cut", "PST"), "set": ("set", "PST"),
    "shut": ("shut", "PST"), "cast": ("cast", "PST"),
}

IRREGULAR_PLURALS: dict[str, str] = {
    "men": "man", "women": "woman", "children": "child", "wolves": "wolf",
    "knives": "knife", "leaves": "leaf", "lives": "life", "wives": "wife",
    "thieves": "thief", "feet": "foot", "teeth": "tooth", "geese": "goose",
    "mice": "mouse", "people": "person", "foes": "enemy", "heroes": "hero",
    "armies": "army", "cities": "city", "stories": "story", "skies": "sky",
    "valleys": "valley", "enemies": "enemy", "knights": "warrior",
}

IRREGULAR_DEGREE: dict[str, tuple[str, str]] = {
    "better": ("good", "comp"), "best": ("good", "sup"),
    "worse": ("bad", "comp"), "worst": ("bad", "sup"),
    "farther": ("far", "comp"), "further": ("far", "comp"), "farthest": ("far", "sup"),
    "elder": ("old", "comp"), "eldest": ("old", "sup"),
    "older": ("old", "comp"), "oldest": ("old", "sup"),
    "bigger": ("big", "comp"), "biggest": ("big", "sup"),
    "hotter": ("hot", "comp"), "hottest": ("hot", "sup"),
    "larger": ("large", "comp"), "largest": ("large", "sup"),
    "smaller": ("small", "comp"), "smallest": ("small", "sup"),
    "greater": ("great", "comp"), "greatest": ("great", "sup"),
    "stronger": ("strong", "comp"), "strongest": ("strong", "sup"),
    "warmer": ("warm", "comp"), "warmest": ("warm", "sup"),
    "colder": ("cold", "comp"), "coldest": ("cold", "sup"),
    "brighter": ("bright", "comp"), "brightest": ("bright", "sup"),
    "darker": ("dark", "comp"), "darkest": ("dark", "sup"),
    "faster": ("fast", "comp"), "fastest": ("fast", "sup"),
    "swifter": ("fast", "comp"), "swiftest": ("fast", "sup"),
    "taller": ("tall", "comp"), "tallest": ("tall", "sup"),
    "deeper": ("deep", "comp"), "deepest": ("deep", "sup"),
    "wiser": ("wise", "comp"), "wisest": ("wise", "sup"),
    "sharper": ("sharp", "comp"), "sharpest": ("sharp", "sup"),
    "higher": ("high", "comp"), "highest": ("high", "sup"),
    "longer": ("long", "comp"), "longest": ("long", "sup"),
}

LITERARY_SYNONYMS: dict[str, str] = {
    "slay": "kill", "foe": "enemy", "blade": "sword", "realm": "kingdom",
    "citadel": "castle", "fortress": "castle", "mighty": "strong",
    "fierce": "strong", "fiercely": "strongly", "swift": "fast", "swiftly": "fast",
    "beneath": "under", "upon": "on", "unto": "to", "amidst": "in", "among": "in",
    "along": "on", "into": "to", "onto": "on", "over": "on", "above": "on",
    "behold": "see", "gaze": "look", "slumber": "sleep", "hail": "hello",
    "oath": "promise", "vow": "promise", "dawn": "morning", "dusk": "evening",
    "twilight": "evening", "tempest": "storm", "gale": "wind", "steed": "horse",
    "hound": "dog", "serpent": "snake", "wyrm": "dragon", "kin": "family",
    "folk": "people", "lord": "king", "lady": "queen", "monarch": "king",
    "sovereign": "king", "chieftain": "leader", "mage": "wizard", "sage": "wise",
    "perish": "die", "vanish": "disappear", "dwell": "live", "march": "walk",
    "journey": "travel", "wander": "walk", "quest": "search", "treasure": "gold",
    "jewel": "gem", "cavern": "cave", "peak": "mountain", "summit": "mountain",
    "vale": "valley", "glade": "forest", "woods": "forest", "brook": "river",
    "stream": "river", "sea": "ocean", "shore": "coast", "ember": "fire",
    "flame": "fire", "blaze": "fire", "frost": "ice", "gloom": "darkness",
    "banner": "flag", "helm": "helmet", "knight": "warrior", "beast": "animal",
    "cloak": "coat", "mantle": "coat", "contest": "battle", "dispute": "fight",
    "wrap": "cover", "wrapped": "cover", "shining": "bright", "ancient": "old",
    "eternal": "long", "sacred": "holy", "wicked": "evil", "noble": "good",
    "silently": "quietly", "warmly": "warm", "boldly": "brave",
}

SUBJECT_PRONOUNS: dict[str, str] = {
    "i": "1SG", "thou": "2SG", "you": "2SG", "he": "3SG.M", "she": "3SG.F", "it": "3SG.N",
    "we": "1PL", "they": "3PL",
}
OBJECT_PRONOUNS: dict[str, str] = {
    "me": "1SG", "thee": "2SG", "you": "2SG", "him": "3SG.M", "her": "3SG.F", "it": "3SG.N",
    "us": "1PL", "them": "3PL",
    "myself": "REFL", "yourself": "REFL", "himself": "REFL", "herself": "REFL",
    "itself": "REFL", "ourselves": "REFL", "themselves": "REFL",
}
POSSESSIVE_DETS: dict[str, str] = {
    "my": "1SG", "thy": "2SG", "your": "2SG", "his": "3SG.M", "her": "3SG.F", "its": "3SG.N",
    "our": "1PL", "their": "3PL",
}
PREPOSITIONS = {
    "in", "on", "at", "to", "from", "with", "under", "for", "near", "through",
    "about", "without", "by", "into", "onto", "upon", "beneath", "along", "across", "over", "among",
}
PREP_CANON = {
    "at": "on", "into": "to", "onto": "on", "upon": "on", "beneath": "under",
    "along": "on", "across": "through", "over": "on", "among": "in", "by": "with",
}
NUMERALS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "twenty", "hundred", "thousand",
}
COMPLEMENT_VERBS = {
    "know", "think", "say", "believe", "hear", "see", "feel", "remember",
    "hope", "fear", "swear", "promise", "tell", "learn", "understand", "dream", "sing",
}

SAMPLE_PASSAGES: list[dict[str, str]] = [
    {
        "title": "Oath of the Star-Watch",
        "text": "We do not fear the dark shadows. If the cold wind blows, the king's warriors will guard the silver gate. The sun is brighter than the night, and wisdom brings peace to the heart.",
    },
    {
        "title": "Chronicle of the Hunter",
        "text": "I know that the white wolf saw the king in the forest. The hunter took a sharp sword and struck the wolf. Because the storm came, three travelers walked silently through the valley.",
    },
    {
        "title": "The North Wind & The Sun",
        "text": "The cold wind blew strongly, but the warm sun won the battle. The sun is warmer than the wind. When the sun shone from the sky, the traveler smiled.",
    },
    {
        "title": "Royal Dialogue",
        "text": "Hello, friend! Did you hear the song of the bird? Speak the truth! I will give my old book to the wise teacher.",
    },
]


class PassageTranslator:
    """Translates arbitrary English sentences and multi-sentence passages into a GeneratedLanguage."""

    def __init__(self, lang: GeneratedLanguage):
        self.lang = lang
        self.base_lex = lang.lexicon.lookup_map()
        self.by_id = lang.lexicon.by_id
        self.unknown_words: list[str] = []
        self._custom_lookup: dict[str, dict[str, Any]] = dict(self.base_lex)

    def _lookup_pos(self, word: str) -> str:
        lx = self.by_id.get(word)
        return lx.pos if lx else ""

    def _resolve_lemma(self, raw_tok: str, prefer_pos: str = "") -> tuple[str, dict[str, Any]]:
        """
        Lemmatize an English surface token against the 10k lexicon + irregular tables + literary synonyms.
        Returns `(lemma, morph_hints)` where morph_hints can include tense, number, degree, pos, oov.
        """
        w = raw_tok.strip().lower()
        hints: dict[str, Any] = {}
        if not w:
            return "", hints

        # 1. Irregular verb check
        if w in IRREGULAR_VERBS and prefer_pos != "N":
            lem, tag = IRREGULAR_VERBS[w]
            hints["pos"] = "V"
            if tag == "PST":
                hints["tense"] = "PST"
            elif tag == "PTCP":
                hints["ptcp"] = True
            return self._ensure_in_lex(lem, raw_tok, "V"), hints

        # 2. Irregular comparative/superlative check
        if w in IRREGULAR_DEGREE and prefer_pos != "V":
            lem, deg = IRREGULAR_DEGREE[w]
            hints["pos"] = "ADJ"
            hints["degree"] = deg
            return self._ensure_in_lex(lem, raw_tok, "ADJ"), hints

        # 3. Irregular plural noun check
        if w in IRREGULAR_PLURALS and prefer_pos != "V":
            lem = IRREGULAR_PLURALS[w]
            hints["pos"] = "N"
            hints["number"] = "PL"
            return self._ensure_in_lex(lem, raw_tok, "N"), hints

        # 4. Exact hit in 10k lexicon
        if w in self.by_id:
            hints["pos"] = self.by_id[w].pos
            return w, hints

        # 5. Regular verb inflection (-ed, -ing, -s/-es/-ies)
        if prefer_pos in ("", "V"):
            if w.endswith("ied") and len(w) > 4:
                cand = w[:-3] + "y"
                if cand in self.by_id:
                    hints.update({"pos": "V", "tense": "PST", "ptcp": True})
                    return cand, hints
            if w.endswith("ed") and len(w) > 3:
                for cand in (w[:-2], w[:-1], w[:-3] if len(w) > 4 and w[-3] == w[-4] else ""):
                    if cand and cand in self.by_id and self.by_id[cand].pos == "V":
                        hints.update({"pos": "V", "tense": "PST", "ptcp": True})
                        return cand, hints
            if w.endswith("ing") and len(w) > 4:
                for cand in (w[:-3], w[:-3] + "e", w[:-4] if len(w) > 5 and w[-4] == w[-5] else ""):
                    if cand and cand in self.by_id and self.by_id[cand].pos == "V":
                        hints.update({"pos": "V", "aspect": "PROG"})
                        return cand, hints

        # 6. Regular plural noun / 3SG verb (-ies, -es, -s)
        if w.endswith("ies") and len(w) > 4:
            cand = w[:-3] + "y"
            if cand in self.by_id:
                pos = self.by_id[cand].pos
                hints["pos"] = pos
                if pos == "N":
                    hints["number"] = "PL"
                return cand, hints
        if w.endswith("es") and len(w) > 3:
            cand = w[:-2]
            if cand in self.by_id:
                pos = self.by_id[cand].pos
                hints["pos"] = pos
                if pos == "N":
                    hints["number"] = "PL"
                return cand, hints
        if w.endswith("s") and not w.endswith("ss") and len(w) > 2:
            cand = w[:-1]
            if cand in self.by_id:
                pos = self.by_id[cand].pos
                hints["pos"] = pos
                if pos == "N":
                    hints["number"] = "PL"
                return cand, hints

        # 7. Regular comparative/superlative adjectives (-er, -est)
        if w.endswith("er") and len(w) > 4:
            for cand in (w[:-2], w[:-1], w[:-3] if w[-3] == w[-4] else ""):
                if cand and cand in self.by_id and self.by_id[cand].pos == "ADJ":
                    hints.update({"pos": "ADJ", "degree": "comp"})
                    return cand, hints
        if w.endswith("est") and len(w) > 5:
            for cand in (w[:-3], w[:-2], w[:-4] if w[-4] == w[-5] else ""):
                if cand and cand in self.by_id and self.by_id[cand].pos == "ADJ":
                    hints.update({"pos": "ADJ", "degree": "sup"})
                    return cand, hints

        # 7b. Regular -ly adverb fallback to base adjective if derived adverb isn't in current vocab slice
        if prefer_pos == "ADV" and w.endswith("ly") and len(w) > 4:
            for cand in (w[:-2], w[:-3] + "y" if w.endswith("ily") else "", w[:-2] + "e"):
                if cand and cand in self.by_id:
                    hints["pos"] = "ADV"
                    return cand, hints

        # 8. Literary synonym bridge (e.g. slay->kill, blade->sword, realm->kingdom)
        if w in LITERARY_SYNONYMS:
            syn = LITERARY_SYNONYMS[w]
            if syn in self.by_id:
                hints["pos"] = self.by_id[syn].pos
                return syn, hints
        if w.endswith("s") and w[:-1] in LITERARY_SYNONYMS:
            syn = LITERARY_SYNONYMS[w[:-1]]
            if syn in self.by_id:
                hints["pos"] = self.by_id[syn].pos
                if self.by_id[syn].pos == "N":
                    hints["number"] = "PL"
                return syn, hints
        if w.endswith("ed") and (w[:-2] in LITERARY_SYNONYMS or w[:-1] in LITERARY_SYNONYMS):
            syn = LITERARY_SYNONYMS.get(w[:-2]) or LITERARY_SYNONYMS.get(w[:-1], "")
            if syn in self.by_id:
                hints.update({"pos": "V", "tense": "PST", "ptcp": True})
                return syn, hints

        # 9. Out-of-vocabulary or Proper Noun: preserve transparently without crashing!
        hints["oov"] = True
        return self._register_oov(raw_tok, prefer_pos or "N"), hints

    def _ensure_in_lex(self, lemma: str, raw_tok: str, pos: str) -> str:
        if lemma in self.by_id:
            return lemma
        if lemma in LITERARY_SYNONYMS and LITERARY_SYNONYMS[lemma] in self.by_id:
            return LITERARY_SYNONYMS[lemma]
        return self._register_oov(raw_tok, pos)

    def _register_oov(self, raw_tok: str, pos: str) -> str:
        clean = re.sub(r"[^a-zA-Z0-9'-]", "", raw_tok)
        key = clean.lower() or "thing"
        if key not in self._custom_lookup:
            # Build a safe pseudo-syllable from the language's own inventory? No — keep proper names recognizable!
            # We store a lightweight Syllable whose orthography renders cleanly if inflected, or bypass via stem.
            c0 = self.lang.phonology.consonants[0].ipa
            v0 = self.lang.phonology.vowels[0].ipa
            self._custom_lookup[key] = {
                "syllables": [Syllable(onset=[c0], nucleus=v0, coda=[])],
                "ortho": clean,
                "ipa": f"/{key}/",
                "gender": "",
                "decl_class": 1,
                "conj_class": 1,
                "pos": pos,
                "raw_oov": clean,
            }
            if clean and clean not in self.unknown_words:
                self.unknown_words.append(clean)
        return key

    def _make_realizer(self) -> ClauseRealizer:
        """Create a ClauseRealizer aware of any proper nouns / OOV tokens registered in this passage."""
        realizer = ClauseRealizer(self.lang.syntax, self._custom_lookup)
        orig_np = realizer.realize_np

        def safe_realize_np(noun: str, **kwargs: Any) -> dict[str, str]:
            ent = self._custom_lookup.get(noun)
            if ent and ent.get("raw_oov"):
                raw = ent["raw_oov"]
                return {"ortho": raw, "ipa": raw.lower(), "seg": raw, "gloss": f"{raw}"}
            return orig_np(noun, **kwargs)

        realizer.realize_np = safe_realize_np  # type: ignore
        return realizer

    def _parse_np(self, tokens: list[str]) -> dict[str, Any] | str | None:
        """Parse an English Noun Phrase token list into a ClauseRealizer NP dict or pronoun code."""
        toks = [t for t in tokens if t]
        if not toks:
            return None

        # Single personal pronoun?
        if len(toks) == 1:
            lw = toks[0].lower()
            if lw in SUBJECT_PRONOUNS:
                p = SUBJECT_PRONOUNS[lw]
                if p == "1PL" and self.lang.morphology.resolved_config.clusivity:
                    return "1PL.INCL"
                return p
            if lw in OBJECT_PRONOUNS:
                p = OBJECT_PRONOUNS[lw]
                if p == "1PL" and self.lang.morphology.resolved_config.clusivity:
                    return "1PL.INCL"
                return p

        # Handle "X of Y" genitive (e.g. "the song of the bird" -> noun="song", possessor_np="bird")
        lower_toks = [t.lower() for t in toks]
        if "of" in lower_toks[1:-1]:
            of_idx = lower_toks.index("of", 1)
            head_np = self._parse_np(toks[:of_idx])
            poss_np = self._parse_np(toks[of_idx + 1 :])
            if isinstance(head_np, dict):
                if isinstance(poss_np, dict):
                    head_np["possessor_np"] = poss_np["noun"]
                elif isinstance(poss_np, str):
                    head_np["possessor_pron"] = poss_np
                return head_np

        definite = False
        demonstrative: str | None = None
        numeral: str | None = None
        possessor_pron: str | None = None
        possessor_np: str | None = None
        adjectives: list[str] = []
        noun_toks: list[str] = []
        number = "SG"

        i = 0
        while i < len(toks):
            raw = toks[i]
            lw = raw.lower()
            if lw == "the":
                definite = True
            elif lw in ("a", "an"):
                definite = False
            elif lw in ("this", "these"):
                demonstrative = "this"
                if lw == "these":
                    number = "PL"
            elif lw in ("that", "those"):
                demonstrative = "that"
                if lw == "those":
                    number = "PL"
            elif lw in POSSESSIVE_DETS:
                p = POSSESSIVE_DETS[lw]
                if p == "1PL" and self.lang.morphology.resolved_config.clusivity:
                    p = "1PL.INCL"
                possessor_pron = p
                definite = True
            elif lw.endswith("'s") or lw.endswith("’s"):
                base_p = lw[:-2]
                p_lem, _ = self._resolve_lemma(base_p, prefer_pos="N")
                possessor_np = p_lem
                definite = True
            elif lw in NUMERALS or lw in {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10"}:
                digit_map = {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine", "10": "ten"}
                numeral = digit_map.get(lw, lw)
                if numeral not in ("zero", "one"):
                    number = "PL"
            elif lw in ("all", "many", "some", "few"):
                number = "PL"
            else:
                noun_toks.append(raw)
            i += 1

        if not noun_toks:
            return None

        # Last content token is the head noun; preceding modifiers are adjectives!
        head_raw = noun_toks[-1]
        head_lem, head_hints = self._resolve_lemma(head_raw, prefer_pos="N")
        if head_hints.get("number") == "PL":
            number = "PL"
        if len(noun_toks) >= 2:
            for mod_raw in noun_toks[:-1]:
                m_lem, _ = self._resolve_lemma(mod_raw, prefer_pos="ADJ")
                adjectives.append(m_lem)

        spec: dict[str, Any] = {
            "noun": head_lem,
            "number": number,
            "definite": definite,
        }
        if adjectives:
            spec["adjective"] = adjectives[-1]
        if demonstrative:
            spec["demonstrative"] = demonstrative
        if numeral:
            spec["numeral"] = numeral
        if possessor_pron:
            spec["possessor_pron"] = possessor_pron
        if possessor_np:
            spec["possessor_np"] = possessor_np
        return spec

    def _is_likely_verb(self, raw_tok: str) -> bool:
        lw = raw_tok.lower()
        if lw in IRREGULAR_VERBS:
            return True
        if lw in ("will", "shall", "do", "does", "did", "can", "could", "may", "might", "would", "should", "must"):
            return True
        if lw in self.by_id and self.by_id[lw].pos == "V":
            return True
        if lw in LITERARY_SYNONYMS and self.by_id.get(LITERARY_SYNONYMS[lw]) and self.by_id[LITERARY_SYNONYMS[lw]].pos == "V":
            return True
        # Regular inflected verb check
        if lw.endswith(("ed", "ing")) and len(lw) > 4:
            lem, hints = self._resolve_lemma(raw_tok, prefer_pos="V")
            if hints.get("pos") == "V" and not hints.get("oov"):
                return True
        if lw.endswith("s") and not lw.endswith("ss") and len(lw) > 3:
            base = lw[:-2] if lw.endswith("es") and lw[:-2] in self.by_id else lw[:-1]
            if base in self.by_id and self.by_id[base].pos == "V":
                return True
        return False

    def _tokenize(self, text: str) -> list[str]:
        # Expand common contractions cleanly before tokenizing
        s = text.replace("’", "'")
        s = re.sub(r"\bdon't\b", "do not", s, flags=re.I)
        s = re.sub(r"\bdoesn't\b", "does not", s, flags=re.I)
        s = re.sub(r"\bdidn't\b", "did not", s, flags=re.I)
        s = re.sub(r"\bwon't\b", "will not", s, flags=re.I)
        s = re.sub(r"\bcan't\b", "can not", s, flags=re.I)
        s = re.sub(r"\bcannot\b", "can not", s, flags=re.I)
        s = re.sub(r"\bisn't\b", "is not", s, flags=re.I)
        s = re.sub(r"\baren't\b", "are not", s, flags=re.I)
        s = re.sub(r"\bwasn't\b", "was not", s, flags=re.I)
        s = re.sub(r"\bweren't\b", "were not", s, flags=re.I)
        s = re.sub(r"\bhaven't\b", "have not", s, flags=re.I)
        s = re.sub(r"\bhasn't\b", "has not", s, flags=re.I)
        s = re.sub(r"\bhadn't\b", "had not", s, flags=re.I)
        s = re.sub(r"\bI'm\b", "I am", s, flags=re.I)
        s = re.sub(r"\bI'll\b", "I will", s, flags=re.I)
        s = re.sub(r"\bwe'll\b", "we will", s, flags=re.I)
        return re.findall(r"[A-Za-z]+(?:'s)?|\d+", s)

    def _parse_simple_clause(
        self,
        clause_text: str,
        inherited_subject: dict[str, Any] | str | None = None,
        is_question: bool = False,
        is_exclam: bool = False,
    ) -> dict[str, Any]:
        """Parse a single English clause into kwargs suitable for ClauseRealizer.realize_clause()."""
        toks = self._tokenize(clause_text)
        if not toks:
            return {"verb": "be", "subject": inherited_subject}

        tense = "PRS"
        aspect = "PFV"
        mood = "IND"
        voice = "ACT"
        evidential = ""
        negated = False
        question = is_question
        adverb: str | None = None
        topic = False

        # Detect "As for <X>, ..." topic-fronting!
        if len(toks) >= 4 and toks[0].lower() == "as" and toks[1].lower() == "for":
            topic = True
            toks = toks[2:]

        # Strip leading question auxiliary ("Did you hear...", "Do they fear...", "Will the king come...")
        if toks and toks[0].lower() in ("do", "does", "did", "will", "shall", "can", "could", "is", "are", "was", "were"):
            q0 = toks[0].lower()
            if q0 == "did":
                tense = "PST"
                question = True
                toks = toks[1:]
            elif q0 in ("do", "does"):
                # Could be negative imperative ("Do not fear...") vs question ("Do you hear...")
                if len(toks) >= 2 and toks[1].lower() == "not":
                    negated = True
                    mood = "IMP"
                    toks = toks[2:]
                else:
                    question = True
                    toks = toks[1:]
            elif q0 in ("will", "shall") and is_question:
                tense = "FUT"
                question = True
                toks = toks[1:]
            elif q0 in ("is", "are", "was", "were") and is_question:
                if q0 in ("was", "were"):
                    tense = "PST"
                question = True
                # Leave copula after subject by rotating token 0 after subject later, or keep track
                toks = toks[1:] + [q0]

        # Extract evidential / manner adverbs cleanly
        cleaned: list[str] = []
        for t in toks:
            lw = t.lower()
            if lw in ("reportedly", "allegedly", "supposedly"):
                evidential = "REP" if "REP" in self.lang.morphology.evidentials else ("IND.EV" if "IND.EV" in self.lang.morphology.evidentials else "")
                continue
            if lw in ("never", "not"):
                negated = True
                continue
            if lw in ("always", "often"):
                aspect = "HAB" if "HAB" in self.lang.morphology.aspects else "IPFV"
                continue
            if (lw.endswith("ly") and len(lw) > 4) or (lw in self.by_id and self.by_id[lw].pos == "ADV" and lw not in ("not", "never", "then", "also", "very")):
                lem, _ = self._resolve_lemma(t, prefer_pos="ADV")
                adverb = lem
                continue
            cleaned.append(t)
        toks = cleaned

        # Find the primary verb / auxiliary cluster position!
        aux_words = {"will", "shall", "do", "does", "did", "has", "have", "had", "may", "might", "would", "could", "should", "must", "can"}
        cop_words = {"am", "is", "are", "was", "were", "be"}

        verb_idx = -1
        for idx, t in enumerate(toks):
            lw = t.lower()
            # Skip determiners/possessives/prepositions when searching for main verb
            if lw in ("the", "a", "an", "this", "that", "these", "those", "of") or lw in POSSESSIVE_DETS or lw in PREPOSITIONS:
                continue
            if lw in aux_words or lw in cop_words:
                verb_idx = idx
                break
            if idx > 0 and self._is_likely_verb(t):
                # Avoid treating an adjective before a noun as a verb (e.g. "the warm sun won")
                if idx + 1 < len(toks) and self._is_likely_verb(toks[idx + 1]):
                    continue
                if lw in self.by_id and self.by_id[lw].pos in ("ADJ", "N") and idx + 1 < len(toks):
                    # Check if a later clearer verb exists
                    later_v = any(
                        toks[j].lower() in aux_words or toks[j].lower() in cop_words or (toks[j].lower() in self.by_id and self.by_id[toks[j].lower()].pos == "V") or toks[j].lower() in IRREGULAR_VERBS
                        for j in range(idx + 1, len(toks))
                    )
                    if later_v:
                        continue
                verb_idx = idx
                break

        # Imperative or shared-subject clause (verb is token 0!)
        if verb_idx == -1 and toks and self._is_likely_verb(toks[0]):
            verb_idx = 0
            if inherited_subject is None and not question:
                mood = "IMP"

        if verb_idx == -1:
            # Greeting or verbless exclamation (e.g., "Hello, friend!")
            return {"verbless_tokens": toks, "is_exclam": is_exclam, "is_question": question}

        subj_toks = toks[:verb_idx]
        rest = toks[verb_idx:]

        # Consume auxiliary chain (will / did / has / must / can / was / may / be)
        p_aux_mode = self.lang.syntax.resolved_config.periphrastic_auxiliaries
        modal = ""
        saw_copula = False
        while rest and (rest[0].lower() in aux_words or rest[0].lower() in cop_words):
            aw = rest[0].lower()
            if aw in ("will", "shall"):
                tense = "FUT"
                rest = rest[1:]
            elif aw == "did":
                tense = "PST"
                rest = rest[1:]
            elif aw in ("do", "does"):
                rest = rest[1:]
            elif aw in ("has", "have", "had"):
                aspect = "PERF" if ("PERF" in self.lang.morphology.aspects or p_aux_mode in ("periphrastic_tam", "verbal_brace")) else "PFV"
                if aw == "had":
                    tense = "PST"
                rest = rest[1:]
            elif aw in ("must", "should"):
                if p_aux_mode != "none":
                    modal = "must"
                else:
                    mood = "OPT" if "OPT" in self.lang.morphology.moods else ("SBJV" if "SBJV" in self.lang.morphology.moods else "IND")
                rest = rest[1:]
            elif aw in ("can", "could"):
                if p_aux_mode != "none":
                    modal = "can"
                    if aw == "could":
                        tense = "PST"
                else:
                    mood = "COND" if "COND" in self.lang.morphology.moods else ("SBJV" if "SBJV" in self.lang.morphology.moods else "IND")
                rest = rest[1:]
            elif aw in ("may", "might"):
                mood = "OPT" if "OPT" in self.lang.morphology.moods else ("SBJV" if "SBJV" in self.lang.morphology.moods else "IND")
                rest = rest[1:]
            elif aw == "would":
                mood = "COND" if "COND" in self.lang.morphology.moods else ("SBJV" if "SBJV" in self.lang.morphology.moods else "IND")
                rest = rest[1:]
            elif aw in cop_words:
                saw_copula = True
                if aw in ("was", "were"):
                    tense = "PST"
                rest = rest[1:]
                break
            else:
                break

        # Parse main verb or predicate adjective
        predicate_adj: str | None = None
        superlative_adj = False
        verb_lem = "be"

        if saw_copula:
            # Check if followed by V-ing (progressive), V-en (passive!), or Predicate Adjective!
            if rest:
                r0 = rest[0]
                v_cand, v_hints = self._resolve_lemma(r0, prefer_pos="V")
                if v_hints.get("aspect") == "PROG":
                    verb_lem = v_cand
                    aspect = "PROG" if ("PROG" in self.lang.morphology.aspects or p_aux_mode in ("periphrastic_tam", "verbal_brace")) else "IPFV"
                    rest = rest[1:]
                elif v_hints.get("ptcp") and v_hints.get("pos") == "V":
                    verb_lem = v_cand
                    voice = "PASS" if "PASS" in self.lang.morphology.voices else "ACT"
                    rest = rest[1:]
                else:
                    # Predicate adjective (or "the <superlative> <noun>")
                    if rest[0].lower() == "the" and len(rest) >= 2:
                        rest = rest[1:]
                    a_lem, a_hints = self._resolve_lemma(rest[0], prefer_pos="ADJ")
                    if a_hints.get("degree") == "sup":
                        superlative_adj = True
                    predicate_adj = a_lem
                    rest = rest[1:]
        else:
            if rest:
                v_raw = rest[0]
                verb_lem, v_hints = self._resolve_lemma(v_raw, prefer_pos="V")
                if v_hints.get("tense") == "PST" and tense == "PRS":
                    tense = "PST"
                if v_hints.get("aspect") == "PROG":
                    aspect = "PROG" if "PROG" in self.lang.morphology.aspects else "IPFV"
                rest = rest[1:]

        # Split remaining tokens into Object NP and Oblique PP (at first preposition not inside "of")
        obj_toks: list[str] = []
        obl: tuple[str, dict[str, Any]] | None = None
        prep_idx = -1
        for idx, t in enumerate(rest):
            if t.lower() in PREPOSITIONS:
                prep_idx = idx
                break

        if prep_idx >= 0:
            obj_toks = rest[:prep_idx]
            prep_raw = rest[prep_idx].lower()
            prep_key = PREP_CANON.get(prep_raw, prep_raw)
            pp_np = self._parse_np(rest[prep_idx + 1 :])
            if isinstance(pp_np, dict):
                obl = (prep_key, pp_np)
            elif isinstance(pp_np, str):
                obl = (prep_key, {"noun": pp_np})
        else:
            obj_toks = rest

        subj_val = self._parse_np(subj_toks) if subj_toks else inherited_subject
        if subj_val is None and mood == "IMP":
            subj_val = "2SG"
        obj_val = self._parse_np(obj_toks) if (obj_toks and predicate_adj is None) else None

        # Detect 3-argument ditransitive recipient ("give/tell/show/send <Theme> to <Recipient>")
        recipient_val: dict[str, Any] | str | None = None
        if verb_lem in ("give", "tell", "show", "send", "bring", "offer", "teach") and obl and obl[0] == "to":
            recipient_val = obl[1]
            obl = None

        return {
            "verb": verb_lem,
            "subject": subj_val,
            "obj": obj_val,
            "recipient": recipient_val,
            "oblique": obl,
            "tense": tense,
            "aspect": aspect,
            "mood": mood,
            "evidential": evidential,
            "voice": voice,
            "modal": modal,
            "negated": negated,
            "question": question,
            "adverb": adverb,
            "predicate_adj": predicate_adj,
            "superlative_adj": superlative_adj,
            "topic": topic,
        }

    def translate_sentence(self, raw_sentence: str) -> dict[str, Any]:
        """Parse and translate one complete English sentence (simple, comparative, or multi-clause)."""
        sent = raw_sentence.strip()
        if not sent:
            return {"english": "", "structure": "Empty", "ortho": "", "ipa": "//", "segmented": "", "gloss": ""}

        is_q = sent.endswith("?")
        is_ex = sent.endswith("!")
        body = sent.rstrip(".!?").strip()
        realizer = self._make_realizer()
        sub_label = self.lang.syntax.resolved_config.subordination_strategy.replace("_", " ").title()

        # 1. Conditional: "If <A>, (then) <B>"
        m_cond = re.match(r"^if\s+(.+?)(?:,\s*(?:then\s+)?|\s+then\s+)(.+)$", body, flags=re.I)
        if m_cond:
            ca = self._parse_simple_clause(m_cond.group(1))
            cb = self._parse_simple_clause(m_cond.group(2))
            if "verbless_tokens" not in ca and "verbless_tokens" not in cb:
                same_s = ca.get("subject") == cb.get("subject")
                res = realizer.realize_complex_sentence("conditional", ca, cb, same_subject=same_s, english=sent, category=f"Conditional ({sub_label})")
                res["structure"] = f"Conditional ({sub_label})"
                return res

        # 2. Causal: "Because <A>, <B>" or "<A> because <B>"
        m_caus1 = re.match(r"^because\s+(.+?),\s*(.+)$", body, flags=re.I)
        m_caus2 = re.match(r"^(.+?)\s+because\s+(.+)$", body, flags=re.I)
        if m_caus1 or m_caus2:
            a_txt, b_txt = (m_caus1.group(1), m_caus1.group(2)) if m_caus1 else (m_caus2.group(2), m_caus2.group(1))
            ca = self._parse_simple_clause(a_txt)
            cb = self._parse_simple_clause(b_txt)
            if "verbless_tokens" not in ca and "verbless_tokens" not in cb:
                same_s = ca.get("subject") == cb.get("subject")
                res = realizer.realize_complex_sentence("causal", ca, cb, same_subject=same_s, english=sent, category=f"Causal ({sub_label})")
                res["structure"] = f"Causal ({sub_label})"
                return res

        # 3. Temporal: "When/While/After <A>, <B>" or "<A> when <B>"
        m_tmp1 = re.match(r"^(?:when|while|after)\s+(.+?),\s*(.+)$", body, flags=re.I)
        m_tmp2 = re.match(r"^(.+?)\s+(?:when|while)\s+(.+)$", body, flags=re.I)
        if m_tmp1 or m_tmp2:
            a_txt, b_txt = (m_tmp1.group(1), m_tmp1.group(2)) if m_tmp1 else (m_tmp2.group(2), m_tmp2.group(1))
            ca = self._parse_simple_clause(a_txt)
            cb = self._parse_simple_clause(b_txt)
            if "verbless_tokens" not in ca and "verbless_tokens" not in cb:
                same_s = ca.get("subject") == cb.get("subject")
                res = realizer.realize_complex_sentence("temporal", ca, cb, same_subject=same_s, english=sent, category=f"Temporal ({sub_label})")
                res["structure"] = f"Temporal ({sub_label})"
                return res

        # 4. Complement clause: "<Subj> know/say/hear/think... that <B>"
        m_comp = re.match(r"^(.+?)\s+that\s+(.+)$", body, flags=re.I)
        if m_comp:
            left_toks = self._tokenize(m_comp.group(1))
            if left_toks:
                last_lem, _ = self._resolve_lemma(left_toks[-1], prefer_pos="V")
                if last_lem in COMPLEMENT_VERBS:
                    ca = self._parse_simple_clause(m_comp.group(1))
                    cb = self._parse_simple_clause(m_comp.group(2))
                    if "verbless_tokens" not in ca and "verbless_tokens" not in cb:
                        res = realizer.realize_complex_sentence("complement", ca, cb, english=sent, category=f"Complement ({sub_label})")
                        res["structure"] = f"Complement Clause ({sub_label})"
                        return res

        # 5. Contrastive ("but")
        m_but = re.match(r"^(.+?)(?:,\s*|\s+)but\s+(.+)$", body, flags=re.I)
        if m_but:
            ca = self._parse_simple_clause(m_but.group(1))
            cb = self._parse_simple_clause(m_but.group(2), inherited_subject=ca.get("subject"))
            if "verbless_tokens" not in ca and "verbless_tokens" not in cb:
                res = realizer.realize_complex_sentence("contrast", ca, cb, english=sent, category="Contrastive (Topic & Focus)")
                res["structure"] = "Contrastive (Topic & Focus)"
                return res

        # 6. Sequential / Clause Chaining / Serial Verb ("and")
        m_and = re.match(r"^(.+?)(?:,\s*|\s+)and\s+(.+)$", body, flags=re.I)
        if m_and:
            right_toks = self._tokenize(m_and.group(2))
            has_right_verb = any(self._is_likely_verb(t) for t in right_toks)
            if has_right_verb:
                ca = self._parse_simple_clause(m_and.group(1))
                starts_with_verb = bool(right_toks) and self._is_likely_verb(right_toks[0])
                cb = self._parse_simple_clause(m_and.group(2), inherited_subject=(ca.get("subject") if starts_with_verb else None))
                if "verbless_tokens" not in ca and "verbless_tokens" not in cb:
                    same_s = starts_with_verb or (ca.get("subject") == cb.get("subject"))
                    res = realizer.realize_complex_sentence("sequential", ca, cb, same_subject=same_s, english=sent, category=f"Chained / Serial ({sub_label})")
                    res["structure"] = f"Sequential ({sub_label})"
                    return res

        # 7. Comparative ("X is warmer / more wise than Y")
        m_cmp = re.match(
            r"^(.+?)\s+(is|are|was|were|will be)\s+(not\s+)?(?:more\s+)?([A-Za-z]+)\s+than\s+(.+)$",
            body, flags=re.I,
        )
        if m_cmp:
            subj = self._parse_np(self._tokenize(m_cmp.group(1)))
            cop_w = m_cmp.group(2).lower()
            neg = bool(m_cmp.group(3))
            adj_lem, _ = self._resolve_lemma(m_cmp.group(4), prefer_pos="ADJ")
            std = self._parse_np(self._tokenize(m_cmp.group(5)))
            if subj is not None and std is not None:
                tn = "PST" if cop_w in ("was", "were") else ("FUT" if cop_w == "will be" else "PRS")
                c_strat = self.lang.syntax.resolved_config.comparative_strategy.replace("_", " ").title()
                res = realizer.realize_comparative(
                    subject=subj, standard=std, adjective=adj_lem, tense=tn, negated=neg,
                    english=sent, category=f"Comparative ({c_strat})",
                )
                res["structure"] = f"Comparative ({c_strat})"
                return res

        # 7b. Existential ("There is / are / was a wolf in the forest")
        m_ex = re.match(
            r"^there\s+(is|are|was|were|will be)\s+(not\s+|no\s+)?(.+?)(?:\s+(in|on|near|under|at)\s+(.+))?$",
            body, flags=re.I,
        )
        if m_ex:
            cop_w = m_ex.group(1).lower()
            neg = bool(m_ex.group(2))
            th_np = self._parse_np(self._tokenize(m_ex.group(3)))
            loc_adp = m_ex.group(4).lower() if m_ex.group(4) else ""
            loc_np = self._parse_np(self._tokenize(m_ex.group(5))) if m_ex.group(5) else None
            if isinstance(th_np, dict):
                tn = "PST" if cop_w in ("was", "were") else ("FUT" if cop_w == "will be" else "PRS")
                loc_pair = (PREP_CANON.get(loc_adp, loc_adp), loc_np) if (loc_adp and isinstance(loc_np, dict)) else None
                res = realizer.realize_existential_or_possession(
                    theme=th_np, possessor=None, location=loc_pair, tense=tn, negated=neg, question=is_q,
                    english=sent, category="Existential Clause",
                )
                res["structure"] = "Existential"
                return res

        # 7c. Predicative Possession ("I have a sharp sword" / "The king has a horse" — Stassen WALS 117A!)
        m_have = re.match(r"^(.+?)\s+(?:(do not|does not|did not|don't|doesn't|didn't)\s+)?(have|has|had)\s+(no\s+)?(.+)$", body, flags=re.I)
        if m_have:
            tail_toks = self._tokenize(m_have.group(5))
            # Ensure tail is a Noun Phrase (NOT a perfect participle like "has seen"!)
            first_t = tail_toks[0].lower() if tail_toks else ""
            _, first_h = self._resolve_lemma(first_t, prefer_pos="V") if first_t else ("", {})
            is_perf_part = bool(first_t and first_t not in ("a", "an", "the", "my", "your", "his", "her", "our", "their", "this", "that") and (first_h.get("ptcp") or first_h.get("tense") == "PST"))
            if tail_toks and not is_perf_part:
                poss_val = self._parse_np(self._tokenize(m_have.group(1)))
                th_val = self._parse_np(tail_toks)
                if poss_val is not None and isinstance(th_val, dict):
                    neg = bool(m_have.group(2) or m_have.group(4))
                    tn = "PST" if (m_have.group(3).lower() == "had" or (m_have.group(2) and "did" in m_have.group(2).lower())) else "PRS"
                    p_strat = self.lang.syntax.resolved_config.predicative_possession
                    res = realizer.realize_existential_or_possession(
                        theme=th_val, possessor=poss_val, tense=tn, negated=neg, question=is_q,
                        english=sent, category=f"Predicative Possession ({p_strat})",
                    )
                    res["structure"] = f"Possession ({p_strat})"
                    return res

        # 7d. Weather ("It rains/snows on the mountain") & Human Impersonal ("One speaks the truth")
        m_wx = re.match(r"^it\s+(?:(does not|did not|doesn't|didn't)\s+)?(rains|rained|rain|snows|snowed|snow)(?:\s+(in|on|near|at)\s+(.+))?$", body, flags=re.I)
        if m_wx:
            w_raw = m_wx.group(2).lower()
            w_lem = "snow" if w_raw.startswith("snow") else "rain"
            neg = bool(m_wx.group(1))
            tn = "PST" if (w_raw.endswith("ed") or (m_wx.group(1) and "did" in m_wx.group(1).lower())) else "PRS"
            loc_adp = m_wx.group(3).lower() if m_wx.group(3) else ""
            loc_np = self._parse_np(self._tokenize(m_wx.group(4))) if m_wx.group(4) else None
            obl_p = (PREP_CANON.get(loc_adp, loc_adp), loc_np) if (loc_adp and isinstance(loc_np, dict)) else None
            res = realizer.realize_impersonal(
                verb=w_lem, mode="weather", oblique=obl_p, tense=tn, negated=neg, question=is_q,
                english=sent, category="Weather Impersonal",
            )
            res["structure"] = "Weather Impersonal"
            return res

        m_one = re.match(r"^one\s+(?:(does not|doesn't|did not|didn't|never)\s+)?([A-Za-z]+)(?:\s+(.+))?$", body, flags=re.I)
        if m_one:
            neg = bool(m_one.group(1))
            v_lem, v_h = self._resolve_lemma(m_one.group(2), prefer_pos="V")
            tn = "PST" if (v_h.get("tense") == "PST" or (m_one.group(1) and "did" in m_one.group(1).lower())) else "PRS"
            o_np = self._parse_np(self._tokenize(m_one.group(3))) if m_one.group(3) else None
            res = realizer.realize_impersonal(
                verb=v_lem, mode="human_one", obj=(o_np if isinstance(o_np, dict) else None),
                tense=tn, negated=neg, question=is_q, english=sent, category="Impersonal ('One')",
            )
            res["structure"] = "Human Impersonal"
            return res

        # 8. Simple clause (declarative, negative, passive, imperative, polar question, copular)
        cl = self._parse_simple_clause(body, is_question=is_q, is_exclam=is_ex)
        if "verbless_tokens" in cl:
            # Greeting or nominal exclamation (e.g., "Hello, friend!" / "Peace!")
            chunks = []
            for tok in cl["verbless_tokens"]:
                lem, _ = self._resolve_lemma(tok)
                ent = self._custom_lookup.get(lem)
                if ent and ent.get("raw_oov"):
                    chunks.append({"ortho": ent["raw_oov"], "ipa": ent["raw_oov"].lower(), "seg": ent["raw_oov"], "gloss": ent["raw_oov"]})
                else:
                    chunks.append(realizer._word_chunk(lem))
            punct = "?" if is_q else ("!" if is_ex else ".")
            o = " ".join(c["ortho"] for c in chunks)
            phon_ipa = "/" + " ".join(c["ipa"] for c in chunks) + "/"
            return {
                "english": sent,
                "structure": "Interjection / Greeting",
                "ortho": o[:1].upper() + o[1:] + punct if o else "",
                "ipa": phon_ipa,
                "phonetic_ipa": self.lang.phonotactics.apply_allophony_to_ipa_phrase(phon_ipa),
                "segmented": " ".join(c["seg"] for c in chunks),
                "gloss": " ".join(c["gloss"] for c in chunks),
            }

        cl["english"] = sent
        res = realizer.realize_clause(**cl)
        tags = []
        if cl.get("question"):
            tags.append("Polar Question")
        elif cl.get("mood") == "IMP":
            tags.append("Imperative")
        elif cl.get("predicate_adj"):
            tags.append("Superlative" if cl.get("superlative_adj") else "Copular")
        elif cl.get("voice") == "PASS":
            tags.append("Passive")
        elif cl.get("obj") is not None:
            tags.append("Transitive")
        else:
            tags.append("Intransitive")
        if cl.get("negated"):
            tags.append("Negated")
        if self.lang.syntax.resolved_config.split_ergativity != "none":
            tags.append(f"Split-ERG:{self.lang.syntax.resolved_config.split_ergativity}")
        res["structure"] = " · ".join(tags)
        return res

    def translate_passage(self, text: str) -> dict[str, Any]:
        """Translate a multi-sentence English passage with per-sentence Leipzig interlinear glosses."""
        # Split into sentences preserving punctuation
        raw_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if s.strip()]
        if not raw_sents:
            return {"full_ortho": "", "full_ipa": "//", "sentences": [], "unknown_words": []}

        results = [self.translate_sentence(s) for s in raw_sents]
        full_ortho = " ".join(r["ortho"] for r in results if r["ortho"])
        full_ipa = "  |  ".join(r["ipa"] for r in results if r["ipa"])
        full_phonetic_ipa = "  |  ".join(r.get("phonetic_ipa") or r["ipa"] for r in results if r.get("phonetic_ipa") or r["ipa"])
        return {
            "full_ortho": full_ortho,
            "full_ipa": full_ipa,
            "full_phonetic_ipa": full_phonetic_ipa,
            "sentences": results,
            "unknown_words": list(self.unknown_words),
            "discourse_profile": {
                "word_order": self.lang.syntax.resolved_config.word_order,
                "word_order_variation": self.lang.syntax.resolved_config.word_order_variation,
                "subordination": self.lang.syntax.resolved_config.subordination_strategy,
                "comparative": self.lang.syntax.resolved_config.comparative_strategy,
                "topic_focus": self.lang.syntax.resolved_config.topic_focus_marking,
                "split_ergativity": self.lang.syntax.resolved_config.split_ergativity,
                "external_sandhi": self.lang.syntax.resolved_config.external_sandhi,
            },
        }


def translate_passage(lang: GeneratedLanguage, text: str) -> dict[str, Any]:
    """Convenience function to translate an English sentence or passage into `lang`."""
    return PassageTranslator(lang).translate_passage(text)
