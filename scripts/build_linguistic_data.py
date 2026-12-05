#!/usr/bin/env python3
"""
Compile raw empirical linguistic datasets into compact, fast runtime data files:
  1. data/compiled/phoible_stats.json   (from PHOIBLE CLDF)
  2. data/compiled/wals_priors.json     (from WALS CLDF)
  3. data/compiled/semantic_graph.json  (from CLICS3 + Open English WordNet 2025 + FrequencyWords)

All source datasets are open-licensed academic linguistic databases.
"""

from __future__ import annotations

import csv
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "compiled"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. PHOIBLE Empirical Phonological Statistics
# ---------------------------------------------------------------------------

def build_phoible_stats() -> dict:
    print("[1/3] Compiling PHOIBLE empirical statistics...")
    param_meta: dict[str, dict] = {}
    with open(RAW_DIR / "phoible_parameters.csv", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            param_meta[row["ID"]] = {
                "name": row["Name"],
                "segment_class": row["SegmentClass"],
                "consonantal": row.get("consonantal", ""),
                "sonorant": row.get("sonorant", ""),
                "continuant": row.get("continuant", ""),
                "nasal": row.get("nasal", ""),
                "lateral": row.get("lateral", ""),
                "labial": row.get("labial", ""),
                "coronal": row.get("coronal", ""),
                "dorsal": row.get("dorsal", ""),
                "high": row.get("high", ""),
                "low": row.get("low", ""),
                "front": row.get("front", ""),
                "back": row.get("back", ""),
                "round": row.get("round", ""),
                "periodicGlottalSource": row.get("periodicGlottalSource", ""),
                "spreadGlottis": row.get("spreadGlottis", ""),
                "constrictedGlottis": row.get("constrictedGlottis", ""),
                "long": row.get("long", ""),
            }

    inventories: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: {"consonant": set(), "vowel": set(), "tone": set()}
    )
    with open(RAW_DIR / "phoible_values.csv", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("Marginal", "").strip().upper() == "TRUE":
                continue
            inv_id = row["Inventory_ID"]
            seg = row["Value"]
            pm = param_meta.get(row["Parameter_ID"])
            if not pm:
                continue
            cls = pm["segment_class"]
            if cls in ("consonant", "vowel", "tone"):
                inventories[inv_id][cls].add(seg)

    n_inv = len(inventories)
    c_counts: list[int] = []
    v_counts: list[int] = []
    t_counts: list[int] = []
    cv_ratios: list[float] = []
    c_freq: Counter[str] = Counter()
    v_freq: Counter[str] = Counter()
    t_freq: Counter[str] = Counter()

    for inv in inventories.values():
        nc = len(inv["consonant"])
        nv = len(inv["vowel"])
        nt = len(inv["tone"])
        if nc == 0 or nv == 0:
            continue
        c_counts.append(nc)
        v_counts.append(nv)
        t_counts.append(nt)
        cv_ratios.append(nc / nv)
        for s in inv["consonant"]:
            c_freq[s] += 1
        for s in inv["vowel"]:
            v_freq[s] += 1
        for s in inv["tone"]:
            t_freq[s] += 1

    valid_inv = len(c_counts)

    def summarize(vals: list[float]) -> dict:
        sv = sorted(vals)
        n = len(sv)
        mean = sum(sv) / n
        std = math.sqrt(sum((x - mean) ** 2 for x in sv) / n)
        return {
            "mean": round(mean, 3),
            "std": round(std, 3),
            "min": round(sv[0], 3),
            "p10": round(sv[int(0.10 * n)], 3),
            "p25": round(sv[int(0.25 * n)], 3),
            "median": round(sv[int(0.50 * n)], 3),
            "p75": round(sv[int(0.75 * n)], 3),
            "p90": round(sv[int(0.90 * n)], 3),
            "max": round(sv[-1], 3),
        }

    # Compute empirical pairwise co-occurrence P(b | a) for top 140 consonants & 45 vowels
    top_c = [s for s, _ in c_freq.most_common(140)]
    top_v = [s for s, _ in v_freq.most_common(45)]
    top_c_set = set(top_c)
    top_v_set = set(top_v)

    c_pair: dict[str, Counter[str]] = defaultdict(Counter)
    v_pair: dict[str, Counter[str]] = defaultdict(Counter)

    for inv in inventories.values():
        cs = inv["consonant"] & top_c_set
        for a in cs:
            for b in cs:
                if a != b:
                    c_pair[a][b] += 1
        vs = inv["vowel"] & top_v_set
        for a in vs:
            for b in vs:
                if a != b:
                    v_pair[a][b] += 1

    # Store PMI (Pointwise Mutual Information) for strong associations to score inventory coherence!
    c_pmi: dict[str, dict[str, float]] = {}
    for a in top_c:
        pa = c_freq[a] / valid_inv
        row_pmi = {}
        for b, cnt in c_pair[a].items():
            if cnt < 10:
                continue
            pb = c_freq[b] / valid_inv
            pab = cnt / valid_inv
            pmi = math.log2(pab / (pa * pb))
            if abs(pmi) >= 0.15:
                row_pmi[b] = round(pmi, 3)
        c_pmi[a] = row_pmi

    v_pmi: dict[str, dict[str, float]] = {}
    for a in top_v:
        pa = v_freq[a] / valid_inv
        row_pmi = {}
        for b, cnt in v_pair[a].items():
            if cnt < 10:
                continue
            pb = v_freq[b] / valid_inv
            pab = cnt / valid_inv
            pmi = math.log2(pab / (pa * pb))
            if abs(pmi) >= 0.12:
                row_pmi[b] = round(pmi, 3)
        v_pmi[a] = row_pmi

    tonal_langs = sum(1 for x in t_counts if x > 0)

    out = {
        "source": "PHOIBLE 2.0 CLDF (Moran & McCloy 2019)",
        "num_inventories": valid_inv,
        "summary": {
            "consonants": summarize([float(x) for x in c_counts]),
            "vowels": summarize([float(x) for x in v_counts]),
            "cv_ratio": summarize(cv_ratios),
            "tonal_fraction": round(tonal_langs / valid_inv, 4),
        },
        "consonant_probs": {
            s: round(cnt / valid_inv, 5) for s, cnt in c_freq.most_common(220)
        },
        "vowel_probs": {
            s: round(cnt / valid_inv, 5) for s, cnt in v_freq.most_common(80)
        },
        "consonant_pmi": c_pmi,
        "vowel_pmi": v_pmi,
    }
    with open(OUT_DIR / "phoible_stats.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"    -> Saved phoible_stats.json ({valid_inv} inventories, {len(out['consonant_probs'])}C, {len(out['vowel_probs'])}V)")
    return out


# ---------------------------------------------------------------------------
# 2. WALS Empirical Typological Priors & Conditional Correlations
# ---------------------------------------------------------------------------

TARGET_WALS_PARAMS = [
    "1A", "2A", "3A", "4A", "5A", "6A", "7A", "8A", "9A",
    "12A", "13A", "14A", "15A", "16A",
    "20A", "21A", "22A", "23A", "24A", "25A", "26A", "27A",
    "30A", "31A", "32A", "33A", "34A", "37A", "38A", "39A", "49A",
    "65A", "66A", "67A", "77A", "78A",
    "81A", "83A", "85A", "86A", "87A", "88A", "89A", "90A", "98A",
    "112A", "116A", "143A",
]

CONDITIONAL_PAIRS = [
    ("83A", "85A"),   # OV/VO -> Adpositions (Dryer 1992)
    ("83A", "86A"),   # OV/VO -> Genitive-Noun
    ("83A", "87A"),   # OV/VO -> Adjective-Noun
    ("83A", "88A"),   # OV/VO -> Demonstrative-Noun
    ("83A", "89A"),   # OV/VO -> Numeral-Noun
    ("83A", "90A"),   # OV/VO -> Relative Clause-Noun
    ("83A", "26A"),   # OV/VO -> Prefixing vs Suffixing
    ("83A", "116A"),  # OV/VO -> Polar Questions
    ("83A", "143A"),  # OV/VO -> Order of Negative Morpheme and Verb
    ("81A", "49A"),   # Word Order -> Number of Cases
    ("81A", "98A"),   # Word Order -> Alignment
    ("12A", "13A"),   # Syllable Complexity -> Tone
    ("20A", "49A"),   # Fusion -> Number of Cases
    ("23A", "49A"),   # Locus of Marking -> Number of Cases
    ("26A", "49A"),   # Affix Position -> Number of Cases
]


def build_wals_priors() -> dict:
    print("[2/3] Compiling WALS empirical priors and conditional tables...")
    param_names: dict[str, str] = {}
    with open(RAW_DIR / "wals_parameters.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            param_names[row["ID"]] = row["Name"]

    code_names: dict[str, str] = {}
    with open(RAW_DIR / "wals_codes.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            code_names[row["ID"]] = row["Name"]

    target_set = set(TARGET_WALS_PARAMS)
    lang_vals: dict[str, dict[str, str]] = defaultdict(dict)
    marginals: dict[str, Counter[str]] = defaultdict(Counter)

    with open(RAW_DIR / "wals_values.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pid = row["Parameter_ID"]
            if pid not in target_set:
                continue
            label = code_names.get(row["Code_ID"], row["Value"])
            lang_vals[row["Language_ID"]][pid] = label
            marginals[pid][label] += 1

    marginal_probs = {}
    for pid in TARGET_WALS_PARAMS:
        counts = marginals[pid]
        total = sum(counts.values())
        if total == 0:
            continue
        marginal_probs[pid] = {
            "name": param_names.get(pid, pid),
            "n_languages": total,
            "counts": dict(counts.most_common()),
            "probs": {k: round(v / total, 4) for k, v in counts.most_common()},
        }

    conditionals = {}
    for cond_p, target_p in CONDITIONAL_PAIRS:
        joint: dict[str, Counter[str]] = defaultdict(Counter)
        for vals in lang_vals.values():
            if cond_p in vals and target_p in vals:
                joint[vals[cond_p]][vals[target_p]] += 1
        table = {}
        for cond_val, cnts in joint.items():
            tot = sum(cnts.values())
            if tot < 3:
                continue
            table[cond_val] = {
                "n": tot,
                "probs": {k: round(v / tot, 4) for k, v in cnts.most_common()},
            }
        conditionals[f"{target_p}|{cond_p}"] = {
            "condition": f"{cond_p} ({param_names.get(cond_p, '')})",
            "target": f"{target_p} ({param_names.get(target_p, '')})",
            "table": table,
        }

    out = {
        "source": "WALS Online CLDF (Dryer & Haspelmath 2013)",
        "n_languages_indexed": len(lang_vals),
        "marginals": marginal_probs,
        "conditionals": conditionals,
    }
    with open(OUT_DIR / "wals_priors.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"    -> Saved wals_priors.json ({len(marginal_probs)} parameters, {len(conditionals)} conditional tables)")
    return out


# ---------------------------------------------------------------------------
# 3. Unified 10,000-Word Cross-Linguistic Semantic Graph (CLICS3 + OEWN 2025)
# ---------------------------------------------------------------------------

# Guaranteed core concepts: Swadesh 207 + Leipzig-Jakarta + Grammar/Function + Worldbuilding
ESSENTIAL_FUNCTION_CONCEPTS: list[tuple[str, str, str, str]] = [
    # (gloss, pos, domain, definition)
    ("I", "PRON", "pronoun", "first person singular pronoun"),
    ("you", "PRON", "pronoun", "second person singular pronoun"),
    ("he", "PRON", "pronoun", "third person singular masculine pronoun"),
    ("she", "PRON", "pronoun", "third person singular feminine pronoun"),
    ("it", "PRON", "pronoun", "third person singular inanimate pronoun"),
    ("we", "PRON", "pronoun", "first person plural pronoun"),
    ("they", "PRON", "pronoun", "third person plural pronoun"),
    ("this", "DET", "determiner", "proximal demonstrative"),
    ("that", "DET", "determiner", "distal demonstrative"),
    ("who", "PRON", "interrogative", "interrogative pronoun for persons"),
    ("what", "PRON", "interrogative", "interrogative pronoun for things"),
    ("where", "ADV", "interrogative", "interrogative adverb of place"),
    ("when", "ADV", "interrogative", "interrogative adverb of time"),
    ("how", "ADV", "interrogative", "interrogative adverb of manner"),
    ("why", "ADV", "interrogative", "interrogative adverb of reason"),
    ("all", "DET", "quantity", "the whole quantity or extent of"),
    ("many", "ADJ", "quantity", "a large number of"),
    ("some", "DET", "quantity", "an unspecified amount or number of"),
    ("few", "ADJ", "quantity", "a small number of"),
    ("other", "ADJ", "quantity", "different from the one already mentioned"),
    ("every", "DET", "quantity", "each one without exception"),
    ("no", "DET", "negation", "not any; negative determiner"),
    ("not", "ADV", "negation", "negation marker"),
    ("yes", "INTJ", "discourse", "affirmative particle"),
    ("and", "CONJ", "conjunction", "coordinating conjunction"),
    ("or", "CONJ", "conjunction", "disjunctive conjunction"),
    ("but", "CONJ", "conjunction", "contrastive conjunction"),
    ("if", "CONJ", "conjunction", "conditional subordinator"),
    ("because", "CONJ", "conjunction", "causal subordinator"),
    ("while", "CONJ", "conjunction", "temporal subordinator"),
    ("before", "ADP", "space_time", "earlier than or in front of"),
    ("after", "ADP", "space_time", "later than or behind"),
    ("in", "ADP", "space_time", "inside or within"),
    ("on", "ADP", "space_time", "resting upon a surface"),
    ("at", "ADP", "space_time", "located at a point"),
    ("to", "ADP", "space_time", "toward a destination"),
    ("from", "ADP", "space_time", "originating at a source"),
    ("with", "ADP", "space_time", "accompanied by or using as instrument"),
    ("without", "ADP", "space_time", "lacking or absent"),
    ("under", "ADP", "space_time", "beneath or below"),
    ("above", "ADP", "space_time", "higher than or over"),
    ("between", "ADP", "space_time", "in the space separating two things"),
    ("through", "ADP", "space_time", "moving in one side and out the other"),
    ("near", "ADP", "space_time", "at a short distance from"),
    ("behind", "ADP", "space_time", "at the back of"),
    ("beside", "ADP", "space_time", "at the side of"),
    ("against", "ADP", "space_time", "in opposition to or touching"),
    ("about", "ADP", "space_time", "concerning or around"),
    ("for", "ADP", "space_time", "intended for or on behalf of"),
    ("of", "ADP", "space_time", "belonging to or associated with"),
    ("here", "ADV", "space_time", "in this place"),
    ("there", "ADV", "space_time", "in that place"),
    ("now", "ADV", "space_time", "at the present time"),
    ("then", "ADV", "space_time", "at that time"),
    ("always", "ADV", "space_time", "at all times"),
    ("never", "ADV", "space_time", "at no time"),
    ("again", "ADV", "space_time", "once more"),
    ("also", "ADV", "discourse", "in addition"),
    ("very", "ADV", "degree", "to a high degree"),
    ("zero", "NUM", "quantity", "the number 0"),
    ("one", "NUM", "quantity", "the number 1"),
    ("two", "NUM", "quantity", "the number 2"),
    ("three", "NUM", "quantity", "the number 3"),
    ("four", "NUM", "quantity", "the number 4"),
    ("five", "NUM", "quantity", "the number 5"),
    ("six", "NUM", "quantity", "the number 6"),
    ("seven", "NUM", "quantity", "the number 7"),
    ("eight", "NUM", "quantity", "the number 8"),
    ("nine", "NUM", "quantity", "the number 9"),
    ("ten", "NUM", "quantity", "the number 10"),
    ("eleven", "NUM", "quantity", "the number 11"),
    ("twelve", "NUM", "quantity", "the number 12"),
    ("twenty", "NUM", "quantity", "the number 20"),
    ("hundred", "NUM", "quantity", "the number 100"),
    ("thousand", "NUM", "quantity", "the number 1000"),
    ("hello", "INTJ", "discourse", "greeting salutation"),
    ("farewell", "INTJ", "discourse", "parting salutation"),
    ("please", "INTJ", "discourse", "polite request particle"),
    ("thank", "V", "communication", "express gratitude"),
    ("be", "V", "stative", "exist or serve as copula"),
    ("become", "V", "change", "begin to be"),
    ("have", "V", "possession", "possess or hold"),
    ("do", "V", "action", "perform an action"),
    ("can", "V", "modal", "be able to"),
    ("must", "V", "modal", "be obliged to"),
    ("want", "V", "emotion", "desire or wish for"),
]

SWADESH_207 = [
    "person", "man", "woman", "child", "wife", "husband", "mother", "father",
    "animal", "fish", "bird", "dog", "louse", "snake", "worm", "tree", "forest",
    "stick", "fruit", "seed", "leaf", "root", "bark", "flower", "grass", "rope",
    "skin", "meat", "blood", "bone", "fat", "egg", "horn", "tail", "feather",
    "hair", "head", "ear", "eye", "nose", "mouth", "tooth", "tongue", "fingernail",
    "foot", "leg", "knee", "hand", "wing", "belly", "guts", "neck", "back",
    "breast", "heart", "liver", "drink", "eat", "bite", "suck", "spit", "vomit",
    "blow", "breathe", "laugh", "see", "hear", "know", "think", "smell", "fear",
    "sleep", "live", "die", "kill", "fight", "hunt", "hit", "cut", "split", "stab",
    "scratch", "dig", "swim", "fly", "walk", "come", "lie", "sit", "stand", "turn",
    "fall", "give", "hold", "squeeze", "rub", "wash", "wipe", "pull", "push",
    "throw", "tie", "sew", "count", "say", "sing", "play", "float", "flow",
    "freeze", "swell", "sun", "moon", "star", "water", "rain", "river", "lake",
    "sea", "salt", "stone", "sand", "dust", "earth", "cloud", "fog", "sky", "wind",
    "snow", "ice", "smoke", "fire", "ash", "burn", "road", "mountain", "red",
    "green", "yellow", "white", "black", "night", "day", "year", "warm", "cold",
    "full", "new", "old", "good", "bad", "rotten", "dirty", "straight", "round",
    "sharp", "dull", "smooth", "wet", "dry", "correct", "far", "right", "left",
    "name", "house", "brother", "sister", "son", "daughter", "friend", "enemy",
    "king", "queen", "village", "city", "ship", "boat", "sword", "spear", "bow",
    "arrow", "shield", "bread", "milk", "honey", "wine", "iron", "gold", "silver",
    "copper", "wood", "shadow", "light", "dark", "voice", "word", "song", "story",
    "dream", "soul", "spirit", "god", "temple", "crown", "throne", "kingdom",
    "mountain", "valley", "island", "bridge", "tower", "wall", "gate", "door",
    "window", "fire", "flame", "ember", "frost", "storm", "thunder", "lightning",
    "dawn", "dusk", "morning", "evening", "winter", "summer", "spring", "autumn",
    "north", "south", "east", "west", "wolf", "bear", "deer", "horse", "eagle",
    "owl", "raven", "lion", "dragon", "oak", "pine", "willow", "rose",
    "teach", "teacher", "learn", "student", "write", "writer", "build", "builder",
    "bake", "baker", "bakery", "hunter", "singer", "sail", "sailor", "govern",
    "governor", "employ", "employee", "train", "trainee", "invite", "invitee",
    "speak", "speaker", "travel", "traveler", "guard", "guardian", "heal", "healer",
    "create", "creation", "paint", "painting", "happy", "happiness", "wise", "wisdom",
    "strong", "strength", "deep", "depth", "bright", "brightness", "darkness",
    "freedom", "free", "truth", "true", "peace", "war", "warrior", "love", "hate",
    "hope", "grief", "joy", "anger", "courage", "honor", "oath", "law", "justice",
    "cloak", "traveler", "strength", "shining", "ancient", "secret", "silver",
    "golden", "wooden", "stony", "fiery", "watery", "solar", "lunar", "royal",
    "mortal", "immortal", "unhappy", "endless", "fearless", "hopeful", "powerful",
    "quickly", "slowly", "silently", "softly", "loudly", "truly", "deeply",
    "waterfall", "sunlight", "moonlight", "starlight", "sunrise", "sunset",
    "midnight", "homeland", "daylight", "raindrop", "snowfall", "earthquake",
    "rainbow", "firewood", "watchtower", "battlefield", "warship", "footstep",
    "footprint", "doorway", "woodland", "riverbank", "seashore", "thunderstorm",
    "blacksmith", "goldsmith", "bloodline", "sunflower", "honeybee",
    "small", "big", "long", "wide", "thick", "heavy", "short", "narrow", "thin",
    "tall", "high", "low", "fast", "slow", "hot", "young", "beautiful", "ugly",
    "clean", "quiet", "loud", "sweet", "bitter", "sour", "hard", "soft", "empty",
    "open", "closed", "alive", "dead", "sick", "healthy", "blind", "deaf",
    "brave", "kind", "cruel", "rich", "poor", "wild", "tame", "blue", "brown",
    "grey", "purple", "orange", "pink", "calm", "fierce", "gentle", "proud",
    "humble", "silent", "clear", "hidden", "sacred", "broken", "whole",
    "read", "book", "letter", "scroll", "map", "path", "trail", "market", "coin",
    "trade", "merchant", "forge", "hammer", "anvil", "knife", "axe", "plow",
    "wheel", "cart", "wagon", "saddle", "cloth", "wool", "silk", "leather",
    "pot", "cup", "bowl", "table", "chair", "bed", "lamp", "candle", "mirror",
    "key", "lock", "chain", "ring", "bell", "drum", "flute", "harp",
    "ask", "answer", "call", "cry", "whisper", "shout", "tell", "promise",
    "remember", "forget", "believe", "doubt", "choose", "decide", "find", "lose",
    "seek", "hide", "show", "watch", "wait", "follow", "lead", "carry", "bring",
    "take", "send", "receive", "buy", "sell", "pay", "steal", "share", "help",
    "save", "protect", "destroy", "break", "mend", "make", "cook", "plant",
    "harvest", "grow", "bloom", "wither", "shine", "glow", "fade", "rise", "sink",
    "climb", "jump", "run", "ride", "row", "cross", "enter", "leave", "return",
    "stay", "rest", "wake", "open", "close", "begin", "end", "continue", "change",
    "win", "defeat", "rule", "obey", "serve", "bless", "curse", "pray", "mourn",
]

# Curated semantic compounds (word -> (head, modifier, semantic_note))
CURATED_COMPOUNDS: dict[str, tuple[str, str]] = {
    "waterfall": ("fall", "water"),
    "sunlight": ("light", "sun"),
    "moonlight": ("light", "moon"),
    "starlight": ("light", "star"),
    "daylight": ("light", "day"),
    "sunrise": ("rise", "sun"),
    "sunset": ("set", "sun"),
    "midnight": ("night", "middle"),
    "homeland": ("land", "home"),
    "woodland": ("land", "wood"),
    "farmland": ("land", "farm"),
    "highland": ("land", "high"),
    "lowland": ("land", "low"),
    "grassland": ("land", "grass"),
    "island": ("land", "water"),
    "raindrop": ("drop", "rain"),
    "snowfall": ("fall", "snow"),
    "rainfall": ("fall", "rain"),
    "rainbow": ("bow", "rain"),
    "earthquake": ("shake", "earth"),
    "firewood": ("wood", "fire"),
    "watchtower": ("tower", "watch"),
    "lighthouse": ("house", "light"),
    "courthouse": ("house", "court"),
    "farmhouse": ("house", "farm"),
    "greenhouse": ("house", "green"),
    "warehouse": ("house", "store"),
    "battlefield": ("field", "battle"),
    "warship": ("ship", "war"),
    "spaceship": ("ship", "space"),
    "airship": ("ship", "air"),
    "footstep": ("step", "foot"),
    "footprint": ("mark", "foot"),
    "doorway": ("way", "door"),
    "highway": ("way", "high"),
    "pathway": ("way", "path"),
    "railway": ("way", "rail"),
    "hallway": ("way", "hall"),
    "riverbank": ("bank", "river"),
    "seashore": ("shore", "sea"),
    "coastline": ("line", "coast"),
    "bloodline": ("line", "blood"),
    "thunderstorm": ("storm", "thunder"),
    "snowstorm": ("storm", "snow"),
    "sandstorm": ("storm", "sand"),
    "rainstorm": ("storm", "rain"),
    "blacksmith": ("smith", "iron"),
    "goldsmith": ("smith", "gold"),
    "sunflower": ("flower", "sun"),
    "honeybee": ("bee", "honey"),
    "butterfly": ("fly", "butter"),
    "dragonfly": ("fly", "dragon"),
    "songbird": ("bird", "song"),
    "blackbird": ("bird", "black"),
    "bluebird": ("bird", "blue"),
    "seabird": ("bird", "sea"),
    "seafood": ("food", "sea"),
    "seaweed": ("weed", "sea"),
    "bedroom": ("room", "bed"),
    "bathroom": ("room", "bath"),
    "classroom": ("room", "class"),
    "courtroom": ("room", "court"),
    "workshop": ("shop", "work"),
    "workplace": ("place", "work"),
    "workforce": ("force", "work"),
    "workday": ("day", "work"),
    "birthday": ("day", "birth"),
    "holiday": ("day", "holy"),
    "weekday": ("day", "week"),
    "weekend": ("end", "week"),
    "heartbeat": ("beat", "heart"),
    "eyebrow": ("brow", "eye"),
    "eyelid": ("lid", "eye"),
    "eyelash": ("lash", "eye"),
    "eyeball": ("ball", "eye"),
    "fingernail": ("nail", "finger"),
    "thumbnail": ("nail", "thumb"),
    "backbone": ("bone", "back"),
    "jawbone": ("bone", "jaw"),
    "cheekbone": ("bone", "cheek"),
    "collarbone": ("bone", "collar"),
    "handbook": ("book", "hand"),
    "notebook": ("book", "note"),
    "textbook": ("book", "text"),
    "cookbook": ("book", "cook"),
    "storybook": ("book", "story"),
    "bookmark": ("mark", "book"),
    "bookshelf": ("shelf", "book"),
    "bookstore": ("store", "book"),
    "newspaper": ("paper", "news"),
    "wallpaper": ("paper", "wall"),
    "keyboard": ("board", "key"),
    "blackboard": ("board", "black"),
    "cardboard": ("board", "card"),
    "cupboard": ("board", "cup"),
    "skateboard": ("board", "skate"),
    "snowball": ("ball", "snow"),
    "fireball": ("ball", "fire"),
    "football": ("ball", "foot"),
    "basketball": ("ball", "basket"),
    "baseball": ("ball", "base"),
    "handbag": ("bag", "hand"),
    "backpack": ("pack", "back"),
    "suitcase": ("case", "suit"),
    "briefcase": ("case", "brief"),
    "bookcase": ("case", "book"),
    "staircase": ("case", "stair"),
    "stairway": ("way", "stair"),
    "fireplace": ("place", "fire"),
    "marketplace": ("place", "market"),
    "birthplace": ("place", "birth"),
    "hillside": ("side", "hill"),
    "mountainside": ("side", "mountain"),
    "riverside": ("side", "river"),
    "roadside": ("side", "road"),
    "seaside": ("side", "sea"),
    "countryside": ("side", "country"),
    "bedside": ("side", "bed"),
    "inside": ("side", "in"),
    "outside": ("side", "out"),
    "upside": ("side", "up"),
    "downside": ("side", "down"),
    "airport": ("port", "air"),
    "seaport": ("port", "sea"),
    "passport": ("port", "pass"),
    "aircraft": ("craft", "air"),
    "spacecraft": ("craft", "space"),
    "watercraft": ("craft", "water"),
    "airplane": ("plane", "air"),
    "airline": ("line", "air"),
    "headache": ("ache", "head"),
    "toothache": ("ache", "tooth"),
    "backache": ("ache", "back"),
    "heartache": ("ache", "heart"),
    "stomachache": ("ache", "stomach"),
    "nightmare": ("dream", "night"),
    "daydream": ("dream", "day"),
    "moonbeam": ("beam", "moon"),
    "sunbeam": ("beam", "sun"),
    "sunburn": ("burn", "sun"),
    "sunshine": ("shine", "sun"),
    "sunset": ("set", "sun"),
    "shipwreck": ("wreck", "ship"),
    "landmark": ("mark", "land"),
    "trademark": ("mark", "trade"),
    "watermark": ("mark", "water"),
    "birthmark": ("mark", "birth"),
    "fingerprint": ("print", "finger"),
    "handwriting": ("writing", "hand"),
    "handshake": ("shake", "hand"),
    "handkerchief": ("cloth", "hand"),
    "necklace": ("lace", "neck"),
    "bracelet": ("ring", "arm"),
    "earring": ("ring", "ear"),
    "headband": ("band", "head"),
    "waistband": ("band", "waist"),
    "wristband": ("band", "wrist"),
    "raincoat": ("coat", "rain"),
    "overcoat": ("coat", "over"),
    "waistcoat": ("coat", "waist"),
    "underwater": ("water", "under"),
    "underground": ("ground", "under"),
    "worldwide": ("wide", "world"),
    "lifetime": ("time", "life"),
    "daytime": ("time", "day"),
    "nighttime": ("time", "night"),
    "bedtime": ("time", "bed"),
    "springtime": ("time", "spring"),
    "summertime": ("time", "summer"),
    "wintertime": ("time", "winter"),
    "teatime": ("time", "tea"),
    "mealtime": ("time", "meal"),
    "peacetime": ("time", "peace"),
    "wartime": ("time", "war"),
    "overtime": ("time", "over"),
    "timetable": ("table", "time"),
    "timeline": ("line", "time"),
    "deadline": ("line", "dead"),
    "headline": ("line", "head"),
    "guideline": ("line", "guide"),
    "outline": ("line", "out"),
    "shoreline": ("line", "shore"),
    "skyline": ("line", "sky"),
    "pipeline": ("line", "pipe"),
    "lifeline": ("line", "life"),
    "teacup": ("cup", "tea"),
    "teapot": ("pot", "tea"),
    "teaspoon": ("spoon", "tea"),
    "tablespoon": ("spoon", "table"),
    "tablecloth": ("cloth", "table"),
    "washcloth": ("cloth", "wash"),
    "windmill": ("mill", "wind"),
    "watermill": ("mill", "water"),
    "sawmill": ("mill", "saw"),
    "windshield": ("shield", "wind"),
    "bloodshed": ("shed", "blood"),
    "watershed": ("shed", "water"),
    "woodshed": ("shed", "wood"),
    "graveyard": ("yard", "grave"),
    "courtyard": ("yard", "court"),
    "backyard": ("yard", "back"),
    "shipyard": ("yard", "ship"),
    "vineyard": ("yard", "vine"),
    "farmyard": ("yard", "farm"),
    "churchyard": ("yard", "church"),
    "schoolyard": ("yard", "school"),
    "junkyard": ("yard", "junk"),
    "lumberyard": ("yard", "lumber"),
    "grandfather": ("father", "great"),
    "grandmother": ("mother", "great"),
    "grandson": ("son", "great"),
    "granddaughter": ("daughter", "great"),
    "grandchild": ("child", "great"),
    "stepfather": ("father", "step"),
    "stepmother": ("mother", "step"),
    "brotherhood": ("group", "brother"),
    "sisterhood": ("group", "sister"),
    "childhood": ("state", "child"),
    "manhood": ("state", "man"),
    "womanhood": ("state", "woman"),
    "motherhood": ("state", "mother"),
    "fatherhood": ("state", "father"),
    "neighborhood": ("place", "neighbor"),
    "kingdom": ("place", "king"),
    "homeless": ("less", "home"),
}

# Map WordNet lexicographer filenames to clean semantic domains
LEXFILE_TO_DOMAIN = {
    "noun.animal": "animal",
    "noun.artifact": "artifact",
    "noun.attribute": "quality",
    "noun.body": "body",
    "noun.cognition": "cognition",
    "noun.communication": "communication",
    "noun.event": "event",
    "noun.feeling": "emotion",
    "noun.food": "food",
    "noun.group": "society",
    "noun.location": "place",
    "noun.motive": "emotion",
    "noun.object": "nature",
    "noun.person": "person",
    "noun.phenomenon": "nature",
    "noun.plant": "plant",
    "noun.possession": "possession",
    "noun.process": "process",
    "noun.quantity": "quantity",
    "noun.relation": "relation",
    "noun.shape": "shape",
    "noun.state": "state",
    "noun.substance": "substance",
    "noun.time": "time",
    "noun.act": "action",
    "noun.Tops": "abstract",
    "verb.body": "body",
    "verb.change": "change",
    "verb.cognition": "cognition",
    "verb.communication": "communication",
    "verb.competition": "social_action",
    "verb.consumption": "consumption",
    "verb.contact": "physical_action",
    "verb.creation": "creation",
    "verb.emotion": "emotion",
    "verb.motion": "motion",
    "verb.perception": "perception",
    "verb.possession": "possession",
    "verb.social": "social_action",
    "verb.stative": "stative",
    "verb.weather": "nature",
    "adj.all": "quality",
    "adj.pert": "relational",
    "adj.ppl": "quality",
    "adv.all": "manner",
}

WN_POS_MAP = {"n": "N", "v": "V", "a": "ADJ", "s": "ADJ", "r": "ADV"}

# Exclude noisy abbreviations/interjections/profanity/proper names/roman numerals
BAD_WORDS = {
    "fuck", "fucking", "shit", "bitch", "asshole", "bastard", "cunt", "dick",
    "pussy", "slut", "whore", "cock", "piss", "crap", "damn", "goddamn",
    "wtf", "lol", "omg", "ok", "okay", "yeah", "yep", "nope", "uh", "um",
    "hmm", "hey", "hi", "bye", "yo", "ah", "oh", "eh", "ha", "heh", "haha",
    "mr", "mrs", "ms", "dr", "st", "jr", "sr", "vs", "etc", "ie", "eg",
    "ii", "iii", "iv", "vi", "vii", "viii", "ix", "xi", "xii", "xiii", "xiv",
    "xv", "xx", "tv", "cd", "dvd", "pc", "uk", "us", "usa", "eu", "un",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
    "nov", "dec", "mon", "tue", "wed", "thu", "fri", "sat",
    "gonna", "wanna", "gotta", "kinda", "sorta", "dunno", "ain", "aren",
    "couldn", "didn", "doesn", "hadn", "hasn", "haven", "isn", "shouldn",
    "wasn", "weren", "won", "wouldn", "don", "ve", "ll", "re", "th", "nd", "rd",
    "http", "www", "com", "org", "net", "html", "pdf", "jpg", "png",
}

MORPHOSEMANTIC_RELS = {
    "agent", "undergoer", "instrument", "location", "result",
    "event", "state", "property", "by_means_of", "uses",
    "material", "vehicle", "body_part", "destination",
}


def parse_clics3_gml() -> tuple[dict[str, dict], list[tuple[str, str, int]]]:
    """Fast streaming parser for CLICS3 network-3-families.gml."""
    print("    Parsing CLICS3 cross-linguistic colexification network...")
    nodes: dict[int, dict] = {}
    edges: list[tuple[int, int, int]] = []

    with zipfile.ZipFile(RAW_DIR / "clics3-network.gml.zip") as z:
        with z.open("graphs/network-3-families.gml") as raw_f:
            state = None
            cur_id = None
            cur_gloss = None
            cur_sf = None
            cur_fam_freq = 0
            cur_src = None
            cur_tgt = None
            cur_fw = 0

            for raw_line in raw_f:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if line == "node [":
                    state = "node"
                    cur_id = None
                    cur_gloss = None
                    cur_sf = None
                    cur_fam_freq = 0
                elif line == "edge [":
                    state = "edge"
                    cur_src = None
                    cur_tgt = None
                    cur_fw = 0
                elif line == "]":
                    if state == "node" and cur_id is not None and cur_gloss:
                        nodes[cur_id] = {
                            "gloss": cur_gloss,
                            "field": cur_sf or "",
                            "fam_freq": cur_fam_freq,
                        }
                    elif state == "edge" and cur_src is not None and cur_tgt is not None:
                        edges.append((cur_src, cur_tgt, cur_fw))
                    state = None
                elif state == "node":
                    if line.startswith("id "):
                        cur_id = int(line[3:])
                    elif line.startswith('Gloss "'):
                        cur_gloss = line[7:-1]
                    elif line.startswith('Semanticfield "'):
                        cur_sf = line[15:-1]
                    elif line.startswith("FamilyFrequency "):
                        cur_fam_freq = int(line[16:])
                elif state == "edge":
                    if line.startswith("source "):
                        cur_src = int(line[7:])
                    elif line.startswith("target "):
                        cur_tgt = int(line[7:])
                    elif line.startswith("FamilyWeight "):
                        cur_fw = int(line[13:])

    # Clean CLICS3 glosses to canonical English lemmas (e.g. "EARTH (SOIL)" -> "earth", "TO BURN" -> "burn")
    def clean_clics_gloss(g: str) -> list[str]:
        g_low = g.lower().strip()
        # Strip parenthetical disambiguators but also consider them
        parts = []
        base = re.sub(r"\([^)]*\)", "", g_low).strip()
        for piece in re.split(r"[/,;]", base):
            piece = piece.strip()
            if piece.startswith("to "):
                piece = piece[3:].strip()
            if piece.startswith("be "):
                piece = piece[3:].strip()
            if re.fullmatch(r"[a-z]{2,18}", piece):
                parts.append(piece)
        # Also extract simple single-word parenthetical if base was multi-word
        if not parts:
            m = re.search(r"\(([a-z]{2,18})\)", g_low)
            if m:
                parts.append(m.group(1))
        return parts

    lemma_info: dict[str, dict] = {}
    node_to_lemmas: dict[int, list[str]] = {}
    for nid, nd in nodes.items():
        lems = clean_clics_gloss(nd["gloss"])
        node_to_lemmas[nid] = lems
        for lem in lems:
            if lem not in lemma_info or nd["fam_freq"] > lemma_info[lem]["fam_freq"]:
                lemma_info[lem] = {
                    "clics_gloss": nd["gloss"],
                    "field": nd["field"],
                    "fam_freq": nd["fam_freq"],
                }

    lemma_edges: dict[tuple[str, str], int] = {}
    for s, t, fw in edges:
        ls = node_to_lemmas.get(s, [])
        lt = node_to_lemmas.get(t, [])
        for a in ls:
            for b in lt:
                if a == b:
                    continue
                pair = (a, b) if a < b else (b, a)
                if fw > lemma_edges.get(pair, 0):
                    lemma_edges[pair] = fw

    edge_list = [(a, b, w) for (a, b), w in lemma_edges.items()]
    print(f"    -> Parsed {len(nodes)} CLICS3 nodes, mapped to {len(lemma_info)} lemmas and {len(edge_list)} colexification edges")
    return lemma_info, edge_list


def infer_derivation_subtype(src_word: str, src_pos: str, tgt_word: str, tgt_pos: str) -> tuple[str, bool]:
    """
    Given a WordNet `derivation` link between two lemmas, determine:
      (semantic_relation_type, direction_is_src_to_tgt)
    Returns a clean cross-linguistic derivational category (never English-specific spelling).
    """
    # Ensure we reason from simpler base -> more complex derived form when possible
    # Privative / negative prefixes
    for pref in ("un", "in", "im", "ir", "il", "dis", "non", "anti"):
        if tgt_word == pref + src_word and len(src_word) >= 3:
            return ("privative", True)
        if src_word == pref + tgt_word and len(tgt_word) >= 3:
            return ("privative", False)
    if tgt_word.endswith("less") and tgt_word[:-4] == src_word:
        return ("privative", True)
    if src_word.endswith("less") and src_word[:-4] == tgt_word:
        return ("privative", False)

    # Adverbializer (ADJ -> ADV)
    if src_pos == "ADJ" and tgt_pos == "ADV":
        return ("adverbial", True)
    if tgt_pos == "ADJ" and src_pos == "ADV":
        return ("adverbial", False)

    # Quality / abstract state (ADJ -> N)
    if src_pos == "ADJ" and tgt_pos == "N":
        return ("quality", True)
    if tgt_pos == "ADJ" and src_pos == "N":
        return ("quality", False)

    # Action / event nominalization (V -> N ending in -tion/-ment/-ing/-al/-ance/-ence/-ure)
    # Check BEFORE -ant/-ent so "employment" matches -ment rather than -ent!
    if src_pos == "V" and tgt_pos == "N" and tgt_word.endswith(
        ("tion", "sion", "ment", "ing", "ance", "ence", "al", "ure", "age")
    ):
        return ("action", True)
    if tgt_pos == "V" and src_pos == "N" and src_word.endswith(
        ("tion", "sion", "ment", "ing", "ance", "ence", "al", "ure", "age")
    ):
        return ("action", False)

    # Undergoer (-ee)
    if src_pos == "V" and tgt_pos == "N" and tgt_word.endswith("ee") and len(tgt_word) >= 5:
        return ("undergoer", True)
    if tgt_pos == "V" and src_pos == "N" and src_word.endswith("ee") and len(src_word) >= 5:
        return ("undergoer", False)

    # Agent (-er / -or / -ist / -ant / -ent)
    if src_pos == "V" and tgt_pos == "N" and tgt_word.endswith(("er", "or", "ist", "ant", "ent")):
        return ("agent", True)
    if tgt_pos == "V" and src_pos == "N" and src_word.endswith(("er", "or", "ist", "ant", "ent")):
        return ("agent", False)

    # Location / realm (-ery/-ary/-ory/-dom)
    if tgt_word.endswith(("ery", "ary", "ory", "dom")) and len(tgt_word) > len(src_word):
        return ("location", True)
    if src_word.endswith(("ery", "ary", "ory", "dom")) and len(src_word) > len(tgt_word):
        return ("location", False)

    # Diminutive (-let/-ling/-ette)
    if tgt_word.endswith(("let", "ling", "ette")) and len(tgt_word) > len(src_word):
        return ("diminutive", True)
    if src_word.endswith(("let", "ling", "ette")) and len(src_word) > len(tgt_word):
        return ("diminutive", False)

    # Characterized-by / possessive adjective (N -> ADJ: -ful, -y, -ous, -ish)
    if src_pos == "N" and tgt_pos == "ADJ":
        if tgt_word.endswith(("ful", "ous", "y", "ish", "some")):
            return ("characterized_by", True)
        return ("pertainym", True)
    if tgt_pos == "N" and src_pos == "ADJ":
        if src_word.endswith(("ful", "ous", "y", "ish", "some")):
            return ("characterized_by", False)
        return ("pertainym", False)

    # Causative / verbalizer (ADJ/N -> V: -ize, -ify, -en, -ate)
    if src_pos in ("ADJ", "N") and tgt_pos == "V":
        if tgt_word.endswith(("ize", "ise", "ify", "en", "ate")) or len(tgt_word) >= len(src_word):
            return ("causative" if src_pos == "ADJ" else "verbalize", True)
        return ("action", False)
    if tgt_pos in ("ADJ", "N") and src_pos == "V":
        if src_word.endswith(("ize", "ise", "ify", "en", "ate")) or len(src_word) >= len(tgt_word):
            return ("causative" if tgt_pos == "ADJ" else "verbalize", False)
        return ("action", True)

    # Able / potential adjective (V -> ADJ: -able, -ible, -ive)
    if src_pos == "V" and tgt_pos == "ADJ":
        if tgt_word.endswith(("able", "ible")):
            return ("potential", True)
        return ("result_adj", True)
    if tgt_pos == "V" and src_pos == "ADJ":
        if src_word.endswith(("able", "ible")):
            return ("potential", False)
        return ("result_adj", False)

    # Collective / abstract noun from noun (-ship, -hood, -ism, -ry)
    if src_pos == "N" and tgt_pos == "N":
        if len(tgt_word) > len(src_word):
            if tgt_word.endswith(("ship", "hood", "ism")):
                return ("state", True)
            if tgt_word.endswith(("ist", "ian", "er", "or")):
                return ("agent", True)
            return ("collective", True)
        if len(src_word) > len(tgt_word):
            if src_word.endswith(("ship", "hood", "ism")):
                return ("state", False)
            if src_word.endswith(("ist", "ian", "er", "or")):
                return ("agent", False)
            return ("collective", False)

    # Repetitive verb (re-)
    if src_pos == "V" and tgt_pos == "V":
        if tgt_word == "re" + src_word:
            return ("iterative", True)
        if src_word == "re" + tgt_word:
            return ("iterative", False)

    # Fallback direction: shorter word -> longer word
    if len(tgt_word) >= len(src_word):
        return ("derivation", True)
    return ("derivation", False)


def build_semantic_graph(target_size: int = 10000) -> dict:
    print(f"[3/3] Building {target_size}-concept unified semantic graph (CLICS3 + OEWN 2025 + FrequencyWords)...")
    clics_lemmas, clics_edges = parse_clics3_gml()

    # Load frequency rankings from FrequencyWords en_50k + google_10k
    freq_rank: dict[str, int] = {}
    with open(RAW_DIR / "en_50k.txt", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            parts = line.strip().split()
            if not parts:
                continue
            w = parts[0].lower()
            if re.fullmatch(r"[a-z]{2,20}", w) and w not in freq_rank:
                freq_rank[w] = idx
    with open(RAW_DIR / "google_10k.txt", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            w = line.strip().lower()
            if re.fullmatch(r"[a-z]{2,20}", w):
                # Blend: give boost if present in google_10k (good written/encyclopedic coverage)
                if w in freq_rank:
                    freq_rank[w] = min(freq_rank[w], int((freq_rank[w] + idx * 1.2) / 2))
                else:
                    freq_rank[w] = int(idx * 2.5) + 4000

    # Parse Open English WordNet 2025 JSON
    print("    Parsing Open English WordNet 2025 JSON...")
    synsets: dict[str, dict] = {}
    synset_domain: dict[str, str] = {}
    entries_by_word: dict[str, dict] = {}
    sense_id_to_word_pos: dict[str, tuple[str, str]] = {}
    synset_primary_member: dict[str, str] = {}

    with zipfile.ZipFile(RAW_DIR / "oewn-2025-json.zip") as z:
        for name in z.namelist():
            if not name.endswith(".json") or name == "frames.json":
                continue
            if name.startswith("entries-"):
                data = json.loads(z.read(name))
                for word, pos_map in data.items():
                    if not re.fullmatch(r"[a-z]{2,20}", word):
                        continue
                    entries_by_word[word] = pos_map
                    for pos_k, obj in pos_map.items():
                        mapped_pos = WN_POS_MAP.get(pos_k, "N")
                        for s in obj.get("sense", []):
                            sense_id_to_word_pos[s["id"]] = (word, mapped_pos)
            else:
                lex_key = name[:-5]
                domain = LEXFILE_TO_DOMAIN.get(lex_key, "abstract")
                data = json.loads(z.read(name))
                for sid, sdata in data.items():
                    synsets[sid] = sdata
                    synset_domain[sid] = domain

    # Map each synset to its highest-frequency single-word lowercase member
    for sid, sdata in synsets.items():
        best_w = None
        best_r = 10**9
        for m in sdata.get("members", []):
            if re.fullmatch(r"[a-z]{2,20}", m) and m not in BAD_WORDS:
                r = freq_rank.get(m, 999999)
                if r < best_r:
                    best_r = r
                    best_w = m
        if best_w:
            synset_primary_member[sid] = best_w

    # Collect inflected forms from WordNet entries (e.g. "taught", "children", "ran", "faster", "fastest")
    inflected_forms: set[str] = set()
    comparative_superlatives: set[str] = set()
    for word, pos_map in entries_by_word.items():
        for pk, obj in pos_map.items():
            for form in obj.get("form", []):
                fl = form.lower()
                if fl != word:
                    inflected_forms.add(fl)
                    if pk in ("a", "s", "r") and fl.endswith(("er", "est")):
                        comparative_superlatives.add(fl)

    # Canonical verbs that English also uses as nouns (prefer V as primary POS!)
    PREFERRED_VERBS = {
        "walk", "run", "jump", "climb", "swim", "fly", "fall", "rise", "sink",
        "burn", "freeze", "melt", "flow", "float", "blow", "shine", "glow", "fade",
        "drink", "eat", "bite", "cook", "bake", "hunt", "fight", "kill", "die",
        "live", "sleep", "wake", "rest", "dream", "breathe", "laugh", "cry", "smile",
        "kiss", "love", "hate", "fear", "hope", "doubt", "trust", "mourn", "pray",
        "see", "watch", "hear", "listen", "smell", "taste", "touch", "feel", "know",
        "think", "learn", "teach", "read", "write", "speak", "talk", "say", "tell",
        "ask", "answer", "call", "shout", "whisper", "sing", "dance", "play", "work",
        "build", "make", "create", "break", "mend", "cut", "split", "stab", "hit",
        "push", "pull", "throw", "catch", "hold", "carry", "bring", "take", "give",
        "send", "receive", "buy", "sell", "pay", "trade", "steal", "share", "help",
        "save", "guard", "protect", "heal", "hide", "seek", "find", "lose", "show",
        "lead", "follow", "wait", "stay", "come", "go", "enter", "leave", "return",
        "cross", "travel", "sail", "ride", "row", "drive", "fly", "turn", "spin",
        "open", "close", "begin", "start", "end", "stop", "continue", "change",
        "grow", "plant", "harvest", "bloom", "wither", "wash", "wipe", "rub", "tie",
        "sew", "dig", "scratch", "squeeze", "count", "measure", "weigh", "choose",
        "decide", "promise", "remember", "forget", "believe", "win", "defeat",
        "rule", "govern", "obey", "serve", "bless", "curse", "paint", "draw",
        "carve", "forge", "hammer", "employ", "train", "invite", "visit", "meet",
        "greet", "thank", "praise", "blame", "punish", "forgive", "marry", "born",
        "sit", "stand", "lie", "kneel", "bow", "leap", "crawl", "march", "flee",
        "chase", "capture", "free", "release", "lock", "unlock", "burn", "boil",
    }

    def pick_best_wn_profile(word: str) -> dict | None:
        pos_map = entries_by_word.get(word)
        if not pos_map:
            return None
        if word in PREFERRED_VERBS and "v" in pos_map and pos_map["v"].get("sense"):
            best_pos_k = "v"
        else:
            # Slight boost for verb/adj when senses are close to noun so action verbs aren't swallowed as N
            def pos_score(pk: str) -> tuple[float, int]:
                n_s = len(pos_map[pk].get("sense", []))
                boost = 1.25 if pk == "v" else (1.1 if pk in ("a", "s") else 1.0)
                order = {"v": 4, "n": 3, "a": 2, "s": 1, "r": 0}
                return (n_s * boost, order.get(pk, 0))
            best_pos_k = max(pos_map.keys(), key=pos_score)
        senses = pos_map[best_pos_k].get("sense", [])
        if not senses:
            return None
        primary_synset_id = senses[0]["synset"]
        sdata = synsets.get(primary_synset_id, {})
        defn = (sdata.get("definition") or [""])[0]
        domain = synset_domain.get(primary_synset_id, "abstract")
        # All POS tags available for this lemma (useful for zero-conversion!)
        all_pos = sorted({WN_POS_MAP.get(pk, "N") for pk in pos_map})
        return {
            "pos": WN_POS_MAP.get(best_pos_k, "N"),
            "all_pos": all_pos,
            "synset": primary_synset_id,
            "domain": domain,
            "definition": defn[:180],
        }

    # Assemble 10,000 curated concepts!
    concepts: dict[str, dict] = {}
    swadesh_set = set(SWADESH_207)

    # 1. Essential grammatical & functional concepts
    for idx, (gloss, pos, domain, defn) in enumerate(ESSENTIAL_FUNCTION_CONCEPTS, start=1):
        key = gloss.lower() if gloss != "I" else "I"
        concepts[key] = {
            "id": key,
            "gloss": gloss,
            "pos": pos,
            "all_pos": [pos],
            "domain": domain,
            "definition": defn,
            "rank": idx,
            "core": True,
            "swadesh": True,
            "synset": None,
        }

    # 2. Swadesh / worldbuilding / essential derivational families
    for w in SWADESH_207:
        if w in concepts:
            concepts[w]["swadesh"] = True
            concepts[w]["core"] = True
            continue
        prof = pick_best_wn_profile(w)
        if not prof:
            continue
        concepts[w] = {
            "id": w,
            "gloss": w,
            "pos": prof["pos"],
            "all_pos": prof["all_pos"],
            "domain": prof["domain"],
            "definition": prof["definition"],
            "rank": min(freq_rank.get(w, 1500), 1500),
            "core": True,
            "swadesh": True,
            "synset": prof["synset"],
        }

    # 3. CLICS3 concepts present in WordNet
    for w, cinfo in sorted(clics_lemmas.items(), key=lambda kv: -kv[1]["fam_freq"]):
        if w in concepts or w in BAD_WORDS:
            continue
        prof = pick_best_wn_profile(w)
        if not prof:
            continue
        concepts[w] = {
            "id": w,
            "gloss": w,
            "pos": prof["pos"],
            "all_pos": prof["all_pos"],
            "domain": prof["domain"],
            "definition": prof["definition"],
            "rank": freq_rank.get(w, 2500),
            "core": cinfo["fam_freq"] >= 40,
            "swadesh": False,
            "synset": prof["synset"],
        }

    # 4. Curated compounds (ensuring both compound and components are included)
    for comp, (h, m) in CURATED_COMPOUNDS.items():
        for w in (comp, h, m):
            if w in concepts or w in BAD_WORDS:
                continue
            prof = pick_best_wn_profile(w)
            if prof:
                concepts[w] = {
                    "id": w,
                    "gloss": w,
                    "pos": prof["pos"],
                    "all_pos": prof["all_pos"],
                    "domain": prof["domain"],
                    "definition": prof["definition"],
                    "rank": freq_rank.get(w, 4000),
                    "core": False,
                    "swadesh": False,
                    "synset": prof["synset"],
                }

    # 5. Fill up to target_size (10,000) with highest-frequency clean WordNet lemmas
    # Also prioritize words that have rich morphosemantic links in WordNet!
    wn_candidates = []
    for w in entries_by_word:
        if w in concepts or w in BAD_WORDS or w in comparative_superlatives:
            continue
        if len(w) < 2 or len(w) > 18:
            continue
        r = freq_rank.get(w)
        if r is None:
            continue
        if w in inflected_forms and r > 500:
            if w.endswith(("s", "ed", "ing", "er", "est")) and len(w) > 4:
                continue
        prof = pick_best_wn_profile(w)
        if not prof:
            continue
        wn_candidates.append((r, w, prof))

    wn_candidates.sort(key=lambda x: x[0])
    for r, w, prof in wn_candidates:
        if len(concepts) >= target_size:
            break
        concepts[w] = {
            "id": w,
            "gloss": w,
            "pos": prof["pos"],
            "all_pos": prof["all_pos"],
            "domain": prof["domain"],
            "definition": prof["definition"],
            "rank": r,
            "core": False,
            "swadesh": False,
            "synset": prof["synset"],
        }

    # Re-assign clean dense frequency ranks 1..N preserving core/function priority
    ordered_ids = sorted(
        concepts.keys(),
        key=lambda cid: (
            0 if concepts[cid]["pos"] in ("PRON", "DET", "ADP", "CONJ", "NUM", "INTJ") else 1,
            concepts[cid]["rank"],
            cid,
        ),
    )
    for new_rank, cid in enumerate(ordered_ids, start=1):
        concepts[cid]["rank"] = new_rank

    concept_set = set(concepts.keys())
    print(f"    -> Selected {len(concepts)} curated concepts")

    # -----------------------------------------------------------------------
    # Build Multi-Layer Typed Edges across the 10,000 concepts
    # -----------------------------------------------------------------------
    # edge key: (src, tgt, rel) -> weight
    edges: dict[tuple[str, str, str], float] = {}

    def add_edge(src: str, tgt: str, rel: str, weight: float):
        if src == tgt or src not in concept_set or tgt not in concept_set:
            return
        k = (src, tgt, rel)
        if weight > edges.get(k, 0.0):
            edges[k] = round(weight, 3)

    # Layer A: CLICS3 cross-linguistic colexification edges (symmetric)
    # Require >= 5 independent language families to eliminate chance homophony noise
    clics_edge_count = 0
    for a, b, fw in clics_edges:
        if a in concept_set and b in concept_set and fw >= 5:
            # Normalize weight nicely (5..150 families -> 0.42..1.0)
            w = min(1.0, 0.25 + math.log2(fw) / 8.5)
            add_edge(a, b, "colexification", w)
            add_edge(b, a, "colexification", w)
            clics_edge_count += 1

    # Layer B: Open English WordNet Sense Relations (morphosemantic + derivation + antonym + pertainym)
    morpho_count = 0
    deriv_count = 0
    antonym_count = 0
    for word in concept_set:
        pos_map = entries_by_word.get(word)
        if not pos_map:
            continue
        for pos_k, obj in pos_map.items():
            src_pos = WN_POS_MAP.get(pos_k, "N")
            for s in obj.get("sense", []):
                # Explicit morphosemantic relations (GOLD STANDARD!)
                for mrel in MORPHOSEMANTIC_RELS:
                    for tgt_sid in s.get(mrel, []):
                        tgt_info = sense_id_to_word_pos.get(tgt_sid)
                        if not tgt_info:
                            continue
                        tgt_w, _ = tgt_info
                        if tgt_w in concept_set and tgt_w != word:
                            norm_rel = mrel
                            if mrel in ("by_means_of", "uses", "vehicle"):
                                norm_rel = "instrument"
                            elif mrel == "destination":
                                norm_rel = "location"
                            elif mrel == "property":
                                norm_rel = "quality"
                            elif mrel == "event":
                                norm_rel = "action"
                            add_edge(word, tgt_w, norm_rel, 0.96)
                            morpho_count += 1

                # Antonyms
                for tgt_sid in s.get("antonym", []):
                    tgt_info = sense_id_to_word_pos.get(tgt_sid)
                    if tgt_info and tgt_info[0] in concept_set:
                        tgt_w = tgt_info[0]
                        if concepts[word]["rank"] <= concepts[tgt_w]["rank"]:
                            add_edge(word, tgt_w, "antonym", 0.72)
                        else:
                            add_edge(tgt_w, word, "antonym", 0.72)
                        antonym_count += 1

                # Pertainyms & Adverbials (e.g. solar -> sun, quickly -> quick!)
                for tgt_sid in s.get("pertainym", []):
                    tgt_info = sense_id_to_word_pos.get(tgt_sid)
                    if tgt_info and tgt_info[0] in concept_set:
                        base_w, base_pos = tgt_info
                        if src_pos == "ADV" and base_pos == "ADJ":
                            add_edge(base_w, word, "adverbial", 0.92)
                        else:
                            add_edge(base_w, word, "pertainym", 0.88)
                        deriv_count += 1

                # General derivations (refined into clean semantic subtypes)
                for tgt_sid in s.get("derivation", []):
                    tgt_info = sense_id_to_word_pos.get(tgt_sid)
                    if not tgt_info:
                        continue
                    tgt_w, tgt_pos = tgt_info
                    if tgt_w not in concept_set or tgt_w == word:
                        continue
                    rel, forward = infer_derivation_subtype(word, src_pos, tgt_w, tgt_pos)
                    if forward:
                        add_edge(word, tgt_w, rel, 0.85)
                    else:
                        add_edge(tgt_w, word, rel, 0.85)
                    deriv_count += 1

    # Layer B2: Transparent semantic privative/morphological pairs present in concept_set
    # (Captures English un-/in-/im-/dis-/-less/-ful/-ly/-ness links where WordNet omits a direct pointer)
    for cid, cobj in concepts.items():
        if len(cid) < 5:
            continue
        for pref in ("un", "dis", "non", "im", "in"):
            if cid.startswith(pref):
                stem = cid[len(pref):]
                if len(stem) >= 3 and stem in concept_set and concepts[stem]["pos"] == cobj["pos"]:
                    # Verify via antonym or negative definition so we don't link "under"->"der" or "inch"->"ch"
                    dlow = cobj["definition"].lower()
                    if dlow.startswith(("not ", "lacking", "without", "opposite", "reverse", "deprive", "fail")) or (stem, cid, "antonym") in edges:
                        add_edge(stem, cid, "privative", 0.90)
                        break
        if cid.endswith("less") and len(cid) >= 7:
            stem = cid[:-4]
            if stem in concept_set:
                add_edge(stem, cid, "privative", 0.92)
        if cid.endswith("ful") and len(cid) >= 6:
            stem = cid[:-3]
            if stem in concept_set and cobj["pos"] == "ADJ":
                add_edge(stem, cid, "characterized_by", 0.90)
        if cid.endswith("ness") and len(cid) >= 7:
            stem = cid[:-4]
            if stem.endswith("i") and (stem[:-1] + "y") in concept_set:
                stem = stem[:-1] + "y"
            if stem in concept_set and concepts[stem]["pos"] == "ADJ":
                add_edge(stem, cid, "quality", 0.92)
        if cid.endswith("ly") and len(cid) >= 5 and cobj["pos"] == "ADV":
            stem = cid[:-2]
            if stem.endswith("i") and (stem[:-1] + "y") in concept_set:
                stem = stem[:-1] + "y"
            if stem in concept_set and concepts[stem]["pos"] == "ADJ":
                add_edge(stem, cid, "adverbial", 0.92)

    # Layer C: Open English WordNet Synset Relations (causes, entails, meronyms, hypernyms, attributes)
    tax_count = 0
    for cid, cobj in concepts.items():
        sid = cobj.get("synset")
        if not sid or sid not in synsets:
            continue
        sdata = synsets[sid]
        # Causes: e.g. kill -> die (reverse: die -> kill via causative!)
        for tgt_sid in sdata.get("causes", []):
            tgt_w = synset_primary_member.get(tgt_sid)
            if tgt_w in concept_set and tgt_w != cid:
                add_edge(tgt_w, cid, "causative", 0.82)
                tax_count += 1
        # Attributes (e.g. weight <-> heavy/light, size <-> big/small)
        for tgt_sid in sdata.get("attribute", []):
            tgt_w = synset_primary_member.get(tgt_sid)
            if tgt_w in concept_set and tgt_w != cid:
                if cobj["pos"] == "ADJ" and concepts[tgt_w]["pos"] == "N":
                    add_edge(cid, tgt_w, "quality", 0.70)
                elif cobj["pos"] == "N" and concepts[tgt_w]["pos"] == "ADJ":
                    add_edge(tgt_w, cid, "quality", 0.70)
        # Meronyms (part_of: hand -> finger, tree -> leaf/branch)
        for mkey in ("mero_part", "mero_substance", "mero_member"):
            for tgt_sid in sdata.get(mkey, []):
                tgt_w = synset_primary_member.get(tgt_sid)
                if tgt_w in concept_set and tgt_w != cid:
                    rel = "part_of" if mkey == "mero_part" else ("material" if mkey == "mero_substance" else "collective")
                    add_edge(cid, tgt_w, rel, 0.65)
                    tax_count += 1
        # Direct Hypernym -> Hyponym (species/kind of: tree -> oak, bird -> eagle, metal -> iron)
        for hyp_sid in sdata.get("hypernym", []):
            hyp_w = synset_primary_member.get(hyp_sid)
            if hyp_w in concept_set and hyp_w != cid:
                # Skip ultra-abstract top hypernyms like "entity", "object", "act", "thing"
                if hyp_w in {
                    "entity", "object", "thing", "act", "action", "event", "state",
                    "attribute", "abstraction", "quality", "property", "group",
                    "unit", "change", "move", "make", "be", "have", "do", "get",
                    "person", "man", "woman", "something", "matter", "substance",
                }:
                    continue
                add_edge(hyp_w, cid, "hyponym", 0.58)
                tax_count += 1
        # Similar adjectives (synonym/near-synonym cluster for semantic branching)
        for sim_sid in sdata.get("similar", []):
            sim_w = synset_primary_member.get(sim_sid)
            if sim_w in concept_set and sim_w != cid:
                if concepts[cid]["rank"] < concepts[sim_w]["rank"]:
                    add_edge(cid, sim_w, "semantic_near", 0.50)

    # Layer D: Curated + Automatically Verified Semantic Compounds!
    compounds: dict[str, list[str]] = {}
    for comp, (head, mod) in CURATED_COMPOUNDS.items():
        if comp in concept_set and head in concept_set and mod in concept_set:
            compounds[comp] = [head, mod]

    # Auto-detect genuine transparent English compounds among our 10k concepts
    # Require both parts >= 3 chars, both in top 5000 concepts, AND WordNet definition mentions a part
    # (prevents false splits like carpet -> car+pet!)
    top_parts = {cid for cid, c in concepts.items() if len(cid) >= 3 and c["rank"] <= 5500 and c["pos"] in ("N", "V", "ADJ", "ADV", "ADP")}
    for cid, cobj in concepts.items():
        if cid in compounds or len(cid) < 6 or cobj["pos"] not in ("N", "ADJ", "V"):
            continue
        defn_low = cobj["definition"].lower()
        for split in range(3, len(cid) - 2):
            p1, p2 = cid[:split], cid[split:]
            if p1 in top_parts and p2 in top_parts:
                # Verify semantic transparency via definition overlap!
                if (re.search(rf"\b{re.escape(p1)}\b", defn_low) or re.search(rf"\b{re.escape(p2)}\b", defn_low)):
                    # In English compounds, p2 is typically the head and p1 is the modifier
                    compounds[cid] = [p2, p1]
                    break

    # Pack edges compactly grouped by relation summary
    edge_records = [
        {"src": s, "tgt": t, "rel": r, "w": w}
        for (s, t, r), w in sorted(edges.items())
    ]

    rel_counts = Counter(e["rel"] for e in edge_records)
    print(f"    -> Built {len(edge_records)} typed edges, {len(compounds)} semantic compounds")
    print(f"       CLICS3 pairs: {clics_edge_count}, Morphosemantic: {morpho_count}, Deriv: {deriv_count}, Antonym: {antonym_count}, Tax: {tax_count}")
    print(f"       Top relations: {rel_counts.most_common(15)}")

    # Strip synset field from final output to keep JSON super compact & fast to load
    concept_list = []
    for cid in ordered_ids:
        c = concepts[cid]
        concept_list.append({
            "id": c["id"],
            "gloss": c["gloss"],
            "pos": c["pos"],
            "all_pos": c["all_pos"],
            "domain": c["domain"],
            "def": c["definition"],
            "rank": c["rank"],
            "core": c["core"],
            "swadesh": c["swadesh"],
        })

    out = {
        "source": "CLICS3 (Rzymski et al. 2020) + Open English WordNet 2025 + FrequencyWords",
        "num_concepts": len(concept_list),
        "num_edges": len(edge_records),
        "num_compounds": len(compounds),
        "relation_counts": dict(rel_counts.most_common()),
        "concepts": concept_list,
        "edges": edge_records,
        "compounds": compounds,
    }
    with open(OUT_DIR / "semantic_graph.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    size_mb = (OUT_DIR / "semantic_graph.json").stat().st_size / (1024 * 1024)
    print(f"    -> Saved semantic_graph.json ({size_mb:.2f} MB)")
    return out


if __name__ == "__main__":
    build_phoible_stats()
    build_wals_priors()
    build_semantic_graph(target_size=10000)
    print("All empirical linguistic datasets compiled successfully!")
