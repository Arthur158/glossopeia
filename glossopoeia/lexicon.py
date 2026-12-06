"""Layer 5: Seeded Semantic Subtree Forest & 10,000-Word Structured Lexicon Generator.

Grounded in:
  - Rzymski et al. (2020) CLICS³: Database of Cross-Linguistic Colexifications
  - Fellbaum (1998) & Open English WordNet 2025 Morphosemantic Relations
  - Urban (2012) *Analyzability and Semantic Associations in Referring Expressions*
  - Tadmor, Haspelmath & Taylor (2010) *Loanword Typology / Basic Vocabulary*
  - Blasi, Wichmann, Hammarstrom, Stadler & Christiansen (2016) *Sound-meaning association biases* (PNAS)
  - Zipf (1949), Nettle (1995), Piantadosi, Tily & Gibson (2011) Word-Length Efficiency Laws
  - Rubino (WALS Ch. 27) Reduplication
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from .config import LanguageConfig, LexiconConfig
from .data_loader import load_semantic_graph
from .morphology import MorphologySystem
from .phonology import CONSONANT_DB
from .phonotactics import PhonotacticSystem, Syllable
from .rng import SeededRNG
from .syntax import SyntaxSystem


# Blasi et al. (2016) *PNAS* empirically attested cross-linguistic sound-symbolism biases
SOUND_SYMBOLISM_C: dict[str, set[str]] = {
    "nose": {"n", "m", "ɲ"},
    "smell": {"n", "m"},
    "breathe": {"h", "s", "f", "n"},
    "tongue": {"l", "ʎ", "r", "ɾ"},
    "leaf": {"l", "f", "v"},
    "light": {"l", "s"},
    "flow": {"l", "f", "r", "w"},
    "mother": {"m", "n"},
    "breast": {"m", "p", "b"},
    "milk": {"m", "l"},
    "stone": {"k", "t", "q", "r", "ɡ"},
    "rock": {"r", "k", "q"},
    "sharp": {"s", "ʃ", "t", "k", "r"},
    "rough": {"r", "x", "χ", "k", "ɡ"},
    "bone": {"k", "b", "p"},
    "tooth": {"t", "d", "s", "θ"},
    "bite": {"b", "k", "t"},
    "blow": {"p", "f", "b", "w", "h"},
    "wind": {"w", "v", "f", "h", "s"},
    "fire": {"f", "p", "h", "s", "x"},
    "snake": {"s", "z", "ʃ", "l"},
    "whisper": {"s", "ʃ", "h", "w"},
    "thunder": {"t", "d", "r", "ɡ", "b"},
    "drum": {"d", "b", "m", "r"},
    "star": {"s", "t", "l", "r"},
    "skin": {"k", "p", "s"},
    "knee": {"k", "ɡ", "n"},
    "red": {"r", "ɾ", "k"},
}

SOUND_SYMBOLISM_V: dict[str, set[str]] = {
    "small": {"i", "ɪ", "e", "y"},
    "tiny": {"i", "ɪ"},
    "thin": {"i", "e"},
    "narrow": {"i", "e"},
    "bird": {"i", "e"},
    "needle": {"i"},
    "child": {"i", "e", "a"},
    "big": {"a", "o", "u", "ɔ"},
    "large": {"a", "o", "u"},
    "round": {"o", "u", "ɔ"},
    "full": {"u", "o"},
    "heavy": {"u", "o", "a"},
    "deep": {"u", "o", "i"},
    "dark": {"u", "o", "a"},
    "mountain": {"o", "u", "a"},
    "hollow": {"o", "u"},
    "thunder": {"u", "o"},
    "bright": {"a", "i", "e"},
}

# Morphosemantic relations that map directly to our Layer 3 Derivational Operators
DIRECT_DERIV_RELS = {
    "agent", "undergoer", "instrument", "location", "result", "action",
    "quality", "state", "pertainym", "characterized_by", "privative",
    "causative", "verbalize", "potential", "result_adj", "diminutive",
    "augmentative", "collective", "adverbial", "iterative", "part_of", "material",
}

# Isolating language analytic compound heads (like Mandarin teach+person, bake+house, cut+tool)
ISOLATING_ROLE_HEADS = {
    "agent": "person",
    "undergoer": "person",
    "instrument": "tool",
    "location": "place",
    "action": "act",
    "result": "thing",
    "quality": "heart",
    "state": "way",
    "collective": "group",
    "diminutive": "small",
    "augmentative": "big",
    "privative": "not",
}

# ---------------------------------------------------------------------------
# 1. Cultural / Conceptual Metaphor Profiles (Lakoff & Johnson 1980; Sweetser 1990; Sharifian 2008)
# ---------------------------------------------------------------------------
METAPHOR_PROFILES: dict[str, dict[str, Any]] = {
    "heart_celestial": {
        "label": "Heart & Celestial (Emotion in Heart · Wisdom in Light/Stars)",
        "seat_of_emotion": "heart",
        "time_orientation": "future_ahead",
        "recipes": {
            "courage": ("heart", "fire"),
            "anger": ("heart", "flame"),
            "grief": ("heart", "shadow"),
            "sorrow": ("heart", "dark"),
            "joy": ("heart", "sun"),
            "mercy": ("heart", "warm"),
            "pride": ("head", "sun"),
            "shame": ("face", "dark"),
            "wisdom": ("light", "star"),
            "destiny": ("path", "star"),
            "fate": ("word", "sky"),
            "hope": ("star", "dawn"),
            "memory": ("shadow", "heart"),
            "soul": ("star", "breath"),
            "passion": ("fire", "blood"),
            "doubt": ("shadow", "mind"),
            "jealousy": ("heart", "bitter"),
            "brave": ("heart", "strong"),
            "coward": ("heart", "cold"),
            "oracle": ("voice", "star"),
        },
        "taxonomic_mods": ["star", "sun", "light", "sky", "fire", "gold", "silver", "white", "bright", "high", "wind", "stone", "water", "night", "forest"],
    },
    "maritime": {
        "label": "Maritime & Seafaring (Sea, Ship, Wave, Tide & Star Navigation)",
        "seat_of_emotion": "heart",
        "time_orientation": "future_ahead",
        "recipes": {
            "leader": ("hand", "ship"),
            "captain": ("head", "ship"),
            "journey": ("path", "sea"),
            "wealth": ("gold", "sea"),
            "horizon": ("shore", "sky"),
            "fate": ("tide", "sea"),
            "destiny": ("road", "star"),
            "courage": ("heart", "wave"),
            "hope": ("shore", "star"),
            "anger": ("wave", "storm"),
            "freedom": ("sail", "wind"),
            "stranger": ("guest", "sea"),
            "echo": ("voice", "wave"),
            "grief": ("water", "deep"),
            "joy": ("sun", "shore"),
            "memory": ("tide", "mind"),
            "doubt": ("fog", "sea"),
            "trust": ("anchor", "heart"),
            "brave": ("heart", "storm"),
            "wisdom": ("star", "sea"),
        },
        "taxonomic_mods": ["sea", "water", "wave", "salt", "shore", "wind", "ship", "star", "deep", "blue", "white", "storm", "sky", "stone", "sun"],
    },
    "pastoral_steppe": {
        "label": "Pastoral & Steppe (Horse, Herd, Grass, Wind & Open Sky)",
        "seat_of_emotion": "heart",
        "time_orientation": "future_ahead",
        "recipes": {
            "wealth": ("herd", "big"),
            "leader": ("head", "herd"),
            "journey": ("road", "horse"),
            "courage": ("heart", "horse"),
            "freedom": ("wind", "plain"),
            "anger": ("fire", "storm"),
            "hope": ("rain", "grass"),
            "fate": ("arrow", "wind"),
            "destiny": ("path", "sky"),
            "pride": ("head", "high"),
            "stranger": ("guest", "plain"),
            "ancestor": ("blood", "old"),
            "joy": ("sun", "grass"),
            "grief": ("wind", "cold"),
            "wisdom": ("eye", "sky"),
            "memory": ("road", "past"),
            "trust": ("shield", "friend"),
            "brave": ("heart", "iron"),
            "passion": ("fire", "wind"),
            "mercy": ("water", "plain"),
        },
        "taxonomic_mods": ["horse", "wind", "grass", "plain", "sun", "sky", "iron", "fire", "red", "white", "black", "wild", "fast", "high", "stone"],
    },
    "mountain_forest": {
        "label": "Mountain & Woodland (Stone, Peak, Tree, Root & River)",
        "seat_of_emotion": "heart",
        "time_orientation": "future_ahead",
        "recipes": {
            "ancestor": ("root", "old"),
            "wisdom": ("root", "deep"),
            "echo": ("voice", "mountain"),
            "courage": ("heart", "stone"),
            "hope": ("seed", "light"),
            "grief": ("stone", "heavy"),
            "memory": ("bark", "tree"),
            "leader": ("head", "peak"),
            "fate": ("path", "river"),
            "destiny": ("river", "mountain"),
            "freedom": ("wind", "peak"),
            "anger": ("fire", "stone"),
            "joy": ("leaf", "sun"),
            "mercy": ("moss", "soft"),
            "pride": ("peak", "tall"),
            "trust": ("root", "stone"),
            "doubt": ("mist", "forest"),
            "brave": ("heart", "mountain"),
            "soul": ("seed", "forest"),
            "shame": ("cave", "dark"),
        },
        "taxonomic_mods": ["stone", "mountain", "tree", "forest", "river", "root", "moss", "deep", "green", "dark", "high", "cold", "water", "wild", "earth"],
    },
    "liver_earth": {
        "label": "Liver & Earth (Malay/Basque Seat of Emotion in Liver · Grounded in Earth/Seed)",
        "seat_of_emotion": "liver",
        "time_orientation": "past_ahead",
        "recipes": {
            "courage": ("liver", "strong"),
            "anger": ("liver", "hot"),
            "grief": ("liver", "dark"),
            "sorrow": ("liver", "heavy"),
            "joy": ("liver", "bright"),
            "mercy": ("liver", "soft"),
            "pride": ("liver", "tall"),
            "shame": ("liver", "black"),
            "jealousy": ("liver", "bitter"),
            "fear": ("liver", "cold"),
            "trust": ("liver", "clean"),
            "passion": ("liver", "fire"),
            "brave": ("liver", "hard"),
            "coward": ("liver", "small"),
            "soul": ("breath", "liver"),
            "hope": ("seed", "liver"),
            "wisdom": ("earth", "deep"),
            "fate": ("road", "earth"),
            "wealth": ("seed", "earth"),
            "ancestor": ("bone", "earth"),
        },
        "taxonomic_mods": ["earth", "seed", "water", "liver", "blood", "root", "mud", "green", "red", "dark", "warm", "deep", "stone", "rain", "forest"],
    },
    "belly_breath": {
        "label": "Belly & Breath (Japanese Hara / Papuan Character in Belly · Spirit in Breath/Wind)",
        "seat_of_emotion": "belly",
        "time_orientation": "past_ahead",
        "recipes": {
            "courage": ("belly", "big"),
            "anger": ("belly", "fire"),
            "grief": ("belly", "heavy"),
            "sorrow": ("belly", "cold"),
            "joy": ("belly", "warm"),
            "mercy": ("belly", "soft"),
            "pride": ("belly", "high"),
            "shame": ("belly", "dark"),
            "jealousy": ("belly", "sour"),
            "trust": ("belly", "straight"),
            "passion": ("belly", "flame"),
            "desire": ("belly", "hunger"),
            "brave": ("belly", "strong"),
            "coward": ("belly", "empty"),
            "spirit": ("wind", "breath"),
            "thought": ("wind", "head"),
            "memory": ("shadow", "head"),
            "doubt": ("fog", "mind"),
            "wisdom": ("breath", "calm"),
            "fate": ("wind", "sky"),
        },
        "taxonomic_mods": ["wind", "breath", "water", "fire", "cloud", "mist", "mountain", "river", "bamboo" if False else "tree", "white", "black", "red", "deep", "high", "night"],
    },
}

# ---------------------------------------------------------------------------
# 2. Competing Real-World Compound Recipes (Urban 2012 *Analyzability & Semantic Associations*)
# Each concept lists attested cross-linguistic recipes: (kind, head_id, mod_id)
# ---------------------------------------------------------------------------
COMPETING_COMPOUNDS: dict[str, list[tuple[str, str | None, str | None]]] = {
    "sun": [("atomic", None, None), ("atomic", None, None), ("atomic", None, None), ("compound", "eye", "day"), ("compound", "fire", "sky")],
    "tear": [("compound", "water", "eye"), ("compound", "drop", "eye"), ("compound", "rain", "eye")],
    "nostril": [("compound", "hole", "nose"), ("compound", "gate", "breath")],
    "wrist": [("compound", "neck", "hand"), ("compound", "joint", "hand")],
    "ankle": [("compound", "neck", "foot"), ("compound", "eye", "foot"), ("compound", "joint", "foot")],
    "pupil": [("compound", "child", "eye"), ("compound", "seed", "eye"), ("compound", "star", "eye")],
    "eyebrow": [("compound", "hair", "eye"), ("compound", "ridge", "eye"), ("compound", "arch", "eye")],
    "eyelash": [("compound", "feather", "eye"), ("compound", "thorn", "eye"), ("compound", "hair", "eye")],
    "lightning": [("compound", "fire", "sky"), ("compound", "spear", "cloud"), ("compound", "arrow", "storm")],
    "thunder": [("compound", "voice", "sky"), ("compound", "drum", "storm"), ("compound", "roar", "cloud")],
    "rainbow": [("compound", "bow", "sky"), ("compound", "bridge", "rain"), ("compound", "snake", "sky")],
    "waterfall": [("compound", "fall", "water"), ("compound", "cliff", "river"), ("compound", "leap", "water")],
    "echo": [("compound", "voice", "mountain"), ("compound", "shadow", "sound"), ("compound", "ghost", "voice")],
    "island": [("compound", "earth", "water"), ("compound", "land", "sea"), ("compound", "stone", "sea")],
    "horizon": [("compound", "edge", "sky"), ("compound", "shore", "sky"), ("compound", "line", "earth")],
    "glacier": [("compound", "river", "ice"), ("compound", "mountain", "ice"), ("compound", "stone", "snow")],
    "volcano": [("compound", "mountain", "fire"), ("compound", "mouth", "flame"), ("compound", "peak", "ash")],
    "desert": [("compound", "land", "sand"), ("compound", "sea", "sand"), ("compound", "plain", "dry")],
    "oasis": [("compound", "island", "water"), ("compound", "eye", "desert"), ("compound", "garden", "sand")],
    "swamp": [("compound", "land", "mud"), ("compound", "forest", "water"), ("compound", "earth", "water")],
    "marsh": [("compound", "grass", "water"), ("compound", "plain", "mud")],
    "fog": [("compound", "cloud", "earth"), ("compound", "smoke", "water")],
    "mist": [("compound", "breath", "river"), ("compound", "smoke", "rain"), ("compound", "cloud", "water")],
    "dew": [("compound", "sweat", "night"), ("compound", "water", "dawn"), ("compound", "tear", "sky")],
    "frost": [("compound", "hair", "ice"), ("compound", "salt", "cold"), ("compound", "snow", "night")],
    "hail": [("compound", "stone", "rain"), ("compound", "seed", "ice"), ("compound", "arrow", "ice")],
    "avalanche": [("compound", "fall", "snow"), ("compound", "river", "snow"), ("compound", "thunder", "mountain")],
    "dawn": [("compound", "birth", "day"), ("compound", "eye", "morning"), ("compound", "fire", "east")],
    "dusk": [("compound", "shadow", "day"), ("compound", "sleep", "sun"), ("compound", "edge", "night")],
    "twilight": [("compound", "edge", "day"), ("compound", "shadow", "sun")],
    "midnight": [("compound", "heart", "night"), ("compound", "belly", "night"), ("compound", "deep", "night")],
    "noon": [("compound", "heart", "day"), ("compound", "peak", "sun"), ("compound", "head", "day")],
    "eclipse": [("compound", "shadow", "sun"), ("compound", "death", "moon"), ("compound", "bite", "sun")],
    "comet": [("compound", "star", "hair"), ("compound", "star", "tail"), ("compound", "arrow", "star")],
    "orphan": [("compound", "child", "alone"), ("compound", "child", "shadow"), ("compound", "child", "empty")],
    "widow": [("compound", "woman", "alone"), ("compound", "woman", "shadow")],
    "stranger": [("compound", "person", "far"), ("compound", "guest", "road"), ("compound", "face", "new")],
    "pilgrim": [("compound", "traveler", "star"), ("compound", "walker", "road"), ("compound", "seeker", "truth")],
    "blacksmith": [("compound", "maker", "iron"), ("compound", "master", "iron"), ("compound", "hammer", "fire")],
    "shepherd": [("compound", "guard", "sheep"), ("compound", "keeper", "herd"), ("compound", "master", "flock")],
    "sailor": [("compound", "person", "sea"), ("compound", "rider", "wave"), ("compound", "worker", "ship")],
    "ancestor": [("compound", "father", "old"), ("compound", "root", "blood"), ("compound", "bone", "old")],
    "heir": [("compound", "child", "gold"), ("compound", "seed", "king"), ("compound", "hand", "future")],
    "spring": [("compound", "time", "flower"), ("compound", "birth", "leaf"), ("compound", "dawn", "year")],
    "autumn": [("compound", "time", "leaf"), ("compound", "fall", "leaf"), ("compound", "dusk", "year")],
    "winter": [("compound", "time", "snow"), ("compound", "sleep", "earth"), ("compound", "night", "year")],
    "summer": [("compound", "time", "sun"), ("compound", "fire", "year"), ("compound", "noon", "year")],
}

# ---------------------------------------------------------------------------
# 3. Diminutive / Augmentative Size & Intensity Links + Polarity-Flipping Antonyms
# ---------------------------------------------------------------------------
SIZE_INTENSITY_LINKS: dict[str, tuple[str, str]] = {
    # target -> (base_parent, "diminutive" | "augmentative")
    "hill": ("mountain", "diminutive"),
    "brook": ("river", "diminutive"),
    "creek": ("river", "diminutive"),
    "stream": ("river", "diminutive"),
    "pond": ("lake", "diminutive"),
    "puddle": ("pond", "diminutive"),
    "hut": ("house", "diminutive"),
    "cabin": ("house", "diminutive"),
    "cottage": ("house", "diminutive"),
    "twig": ("branch", "diminutive"),
    "grove": ("forest", "diminutive"),
    "spark": ("fire", "diminutive"),
    "ember": ("flame", "diminutive"),
    "breeze": ("wind", "diminutive"),
    "dagger": ("sword", "diminutive"),
    "knife": ("sword", "diminutive"),
    "lane": ("road", "diminutive"),
    "alley": ("road", "diminutive"),
    "trail": ("path", "diminutive"),
    "whisper": ("voice", "diminutive"),
    "kitten": ("cat", "diminutive"),
    "puppy": ("dog", "diminutive"),
    "lamb": ("sheep", "diminutive"),
    "calf": ("cow", "diminutive"),
    "foal": ("horse", "diminutive"),
    "chick": ("bird", "diminutive"),
    "cub": ("bear", "diminutive"),
    "dwarf": ("person", "diminutive"),
    "boat": ("ship", "diminutive"),
    # Augmentatives (large / intense X)
    "boulder": ("stone", "augmentative"),
    "cliff": ("rock", "augmentative"),
    "ocean": ("sea", "augmentative"),
    "gale": ("wind", "augmentative"),
    "hurricane": ("storm", "augmentative"),
    "blaze": ("fire", "augmentative"),
    "palace": ("house", "augmentative"),
    "castle": ("tower", "augmentative"),
    "fortress": ("wall", "augmentative"),
    "highway": ("road", "augmentative"),
    "roar": ("voice", "augmentative"),
    "shout": ("speak", "augmentative"),
    "giant": ("person", "augmentative"),
    "titan": ("giant", "augmentative"),
    "fury": ("anger", "augmentative"),
    "rage": ("anger", "augmentative"),
}

# Antonym polarity pairs where languages vary WHICH pole is basic vs privative (UN-base)!
POLARITY_PAIRS: list[tuple[str, str]] = [
    ("hot", "cold"),
    ("warm", "cool"),
    ("big", "small"),
    ("tall", "short"),
    ("wide", "narrow"),
    ("deep", "shallow"),
    ("heavy", "light"),
    ("hard", "soft"),
    ("sharp", "blunt"),
    ("fast", "slow"),
    ("strong", "weak"),
    ("young", "old"),
    ("bright", "dark"),
    ("clean", "dirty"),
    ("wet", "dry"),
    ("full", "empty"),
    ("alive", "dead"),
    ("awake", "asleep"),
    ("true", "false"),
    ("happy", "sad"),
    ("kind", "cruel"),
    ("wise", "foolish"),
    ("safe", "dangerous"),
    ("rich", "poor"),
    ("loud", "quiet"),
    ("sweet", "bitter"),
]

# ---------------------------------------------------------------------------
# 4. Valency-Changing Verb Families (Dixon & Aikhenvald 2000; Haspelmath 1993; Peterson 2007)
# ---------------------------------------------------------------------------
# target_verb -> (base_verb, voice_code)
VALENCY_CAUSATIVE_PAIRS: list[tuple[str, str]] = [
    ("feed", "eat"),           # cause to eat (Turkish yedir-, Japanese tabesaseru, Swahili lisha)
    ("kill", "die"),           # cause to die (Turkish öldür-, Japanese korosu, Quechua wañuchiy)
    ("teach", "learn"),        # cause to learn (Arabic ʕallama, Turkish öğret-, Swahili fundisha)
    ("show", "see"),           # cause to see (Japanese miseru, Turkish göster-, Swahili onyesha)
    ("remind", "remember"),    # cause to remember
    ("drop", "fall"),          # cause to fall (English fall/fell, Japanese otosu)
    ("raise", "rise"),         # cause to rise (English rise/raise)
    ("lay", "lie"),            # cause to lie (English lie/lay)
    ("set", "sit"),            # cause to sit (English sit/set)
    ("frighten", "fear"),      # cause to fear
    ("scare", "fear"),         # cause to fear
    ("ignite", "burn"),        # cause to burn
    ("kindle", "burn"),        # cause to burn
    ("drown", "sink"),         # cause to sink
    ("wake", "sleep"),         # cause to leave sleep / awaken
    ("send", "go"),            # cause to go (Swahili peleka)
    ("bring", "come"),         # cause to come
    ("inform", "know"),        # cause to know
    ("tell", "know"),          # cause to know
    ("heal", "live"),          # cause to live / recover
    ("stop", "stand"),         # cause to stand still
    ("move", "walk"),          # cause to walk/move
    ("amuse", "laugh"),        # cause to laugh
    ("please", "smile"),       # cause to smile
    ("boil", "flow"),          # cause liquid to boil
    ("dry", "burn"),           # cause to dry
    ("melt", "flow"),          # cause solid to flow
    ("hide", "disappear"),     # cause to disappear
]

VALENCY_ANTICAUS_PAIRS: list[tuple[str, str]] = [
    ("shatter", "break"),      # break by itself (Russian razbit'-sja, Spanish romper-se)
    ("crack", "break"),        # split/crack spontaneously
    ("vanish", "hide"),        # disappear by itself
    ("fade", "dim"),           # fade spontaneously
    ("gather", "collect"),     # gather together by itself (Russian sobirat'-sja)
    ("assemble", "gather"),    # assemble spontaneously
    ("scatter", "throw"),      # disperse by itself
    ("spin", "turn"),          # turn by itself (Spanish girar-se)
    ("roll", "turn"),          # roll spontaneously
    ("split", "cut"),          # split open by itself
    ("burst", "break"),        # burst by itself
    ("bend", "fold"),          # bend spontaneously
    ("sink", "drop"),          # sink by itself
    ("melt", "soften"),        # melt by itself
    ("rot", "spoil"),          # decay by itself
    ("decay", "destroy"),      # decay spontaneously
    ("freeze", "cool"),        # freeze by itself
]

VALENCY_RECP_PAIRS: list[tuple[str, str]] = [
    ("meet", "see"),           # see each other (Swahili on-an-a, Russian videt'-sja)
    ("fight", "strike"),       # strike each other (Arabic ta-qātala, Swahili pig-an-a)
    ("battle", "hit"),         # hit each other
    ("argue", "speak"),        # speak against each other
    ("debate", "speak"),       # speak with each other
    ("agree", "hear"),         # hear/understand each other
    ("trade", "give"),         # give to each other (exchange)
    ("exchange", "give"),      # give mutually
    ("share", "divide"),       # divide with each other
    ("embrace", "hold"),       # hold each other
    ("hug", "hold"),           # hold each other
    ("marry", "take"),         # take each other
    ("race", "run"),           # run against each other
    ("compete", "run"),        # run against each other
    ("greet", "welcome"),      # welcome each other
    ("kiss", "touch"),         # touch each other
]

VALENCY_APPL_PAIRS: list[tuple[str, str]] = [
    ("pursue", "run"),         # run-APPL (run after / for X)
    ("chase", "run"),          # run-APPL (run after X)
    ("visit", "go"),           # go-APPL (go to X, Swahili end-e-a)
    ("approach", "come"),      # come-APPL (come toward X)
    ("guard", "stand"),        # stand-APPL (stand over/for X)
    ("watch", "look"),         # look-APPL (look over X)
    ("serve", "work"),         # work-APPL (work for X, Swahili fany-i-a)
    ("assist", "work"),        # work-APPL (work with/for X)
    ("mourn", "cry"),          # cry-APPL (cry for X)
    ("pray", "speak"),         # speak-APPL (speak to/for X)
    ("inhabit", "live"),       # live-APPL (live in X)
    ("carry", "walk"),         # walk-APPL (walk with X)
    ("wait", "stay"),          # stay-APPL (stay for X)
    ("answer", "speak"),       # speak-APPL (speak back to X)
    ("obey", "hear"),          # hear-APPL (listen to X)
    ("follow", "walk"),        # walk-APPL (walk behind X)
]

VALENCY_REFL_PAIRS: list[tuple[str, str]] = [
    ("bathe", "wash"),         # wash oneself (Spanish lavar-se, Russian myt'-sja)
    ("dress", "cover"),        # cover oneself
    ("rest", "lay"),           # lay oneself down
    ("prepare", "ready"),      # ready oneself
]


@dataclass
class Lexeme:
    id: str
    gloss: str
    pos: str
    domain: str
    definition: str
    rank: int
    ortho: str
    ipa: str
    syllables: list[Syllable]
    origin: str                         # root | derived | compound | colexified | reduplicated | converted | templatic | analytic_compound | grammatical
    root_id: str                        # Semantic subtree root ancestor
    parent_id: str | None = None
    parent2_id: str | None = None       # Second root for compounds
    relation: str = "atomic_root"
    segmented: str = ""
    morpheme_gloss: str = ""
    depth: int = 0
    consonant_root: str = ""            # e.g. "k-t-b" for templatic languages
    gender: str = ""
    decl_class: int = 1
    conj_class: int = 1
    phonetic_ipa: str = ""              # Narrow surface allophonic transcription [...]

    def to_dict(self, include_syllables: bool = False) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "gloss": self.gloss,
            "pos": self.pos,
            "domain": self.domain,
            "def": self.definition,
            "rank": self.rank,
            "ortho": self.ortho,
            "ipa": self.ipa,
            "phonetic_ipa": self.phonetic_ipa or f"[{self.ipa.strip('/')}]",
            "origin": self.origin,
            "root_id": self.root_id,
            "parent_id": self.parent_id,
            "parent2_id": self.parent2_id,
            "relation": self.relation,
            "segmented": self.segmented or self.ortho,
            "morpheme_gloss": self.morpheme_gloss or self.gloss,
            "depth": self.depth,
            "gender": self.gender,
            "decl_class": self.decl_class,
            "conj_class": self.conj_class,
        }
        if self.consonant_root:
            d["consonant_root"] = self.consonant_root
        if include_syllables:
            d["syllables"] = self.syllables
        return d


@dataclass
class GeneratedLexicon:
    entries: list[Lexeme]
    by_id: dict[str, Lexeme]
    families: dict[str, list[str]]      # root_id -> list of member concept IDs
    analytics: dict[str, Any]
    resolved_config: LexiconConfig | None = None

    def lookup_map(self) -> dict[str, dict[str, Any]]:
        """Fast lookup map with syllables for ClauseRealizer."""
        return {
            cid: {
                "syllables": lex.syllables,
                "ortho": lex.ortho,
                "ipa": lex.ipa,
                "gender": lex.gender,
                "decl_class": lex.decl_class,
                "conj_class": lex.conj_class,
                "pos": lex.pos,
            }
            for cid, lex in self.by_id.items()
        }


def _aesthetic_ok(ortho: str, syls: list[Syllable]) -> bool:
    """Reject ugly mechanical word artifacts (excessive length, stuttered segments, triple letters)."""
    if not ortho or len(ortho) > 20 or len(syls) > 5:
        return False
    # Reject identical adjacent syllables unless deliberate reduplication
    if len(syls) >= 2:
        for i in range(len(syls) - 1):
            if syls[i].onset == syls[i + 1].onset and syls[i].nucleus == syls[i + 1].nucleus and syls[i].coda == syls[i + 1].coda:
                return False
    # Reject 3 consecutive identical characters
    for i in range(len(ortho) - 2):
        if ortho[i] == ortho[i + 1] == ortho[i + 2]:
            return False
    return True


def _sample_triconsonantal_root(pt: PhonotacticSystem, rng: SeededRNG, used_roots: set[tuple[str, str, str]]) -> list[str]:
    """Sample a distinct 3-consonant Semitic/Khuzdul-style root skeleton obeying OCP (McCarthy 1981: C1 != C2!)."""
    cons = [c for c in pt.phonology.consonants if c.ipa != "ʔ"]
    if not cons:
        cons = pt.phonology.consonants
    ipas = [c.ipa for c in cons]
    ws = [pt.phonology.c_weights.get(c.ipa, 1.0) for c in cons]
    for _ in range(40):
        c1, c2, c3 = rng.choices(ipas, weights=ws, k=3)
        # McCarthy (1981) Semitic OCP: C1 != C2 and C1 != C3, and C1/C2 not homorganic stops!
        if c1 == c2 or c1 == c3:
            continue
        o1, o2 = CONSONANT_DB.get(c1), CONSONANT_DB.get(c2)
        if o1 and o2 and o1.place == o2.place and o1.manner == o2.manner:
            continue
        key = (c1, c2, c3)
        if key not in used_roots:
            used_roots.add(key)
            return [c1, c2, c3]
    return rng.choices(ipas, weights=ws, k=3)


def _reduplicate(pt: PhonotacticSystem, stem: list[Syllable], full: bool = False) -> list[Syllable]:
    """Form full or partial CV reduplication (Rubino WALS Ch. 27)."""
    if not stem:
        return []
    if full and len(stem) <= 2:
        return pt.join_morphemes(stem, stem, is_compound=True)
    # Partial initial CV reduplication
    s0 = stem[0]
    red = [Syllable(onset=list(s0.onset[:1]), nucleus=s0.base_vowel(), coda=[], tone=s0.tone)]
    return pt.join_morphemes(red, stem)


def _generate_numerals(
    concepts_by_id: dict[str, dict[str, Any]],
    pt: PhonotacticSystem,
    morph: MorphologySystem,
    syntax: SyntaxSystem,
    rng: SeededRNG,
    used_orthos: set[str],
) -> dict[str, Lexeme]:
    """Generate a coherent compositional numeral system honoring the configured numeral base."""
    base = syntax.resolved_config.numeral_base
    num_order = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "twenty", "hundred", "thousand"]
    out: dict[str, Lexeme] = {}

    def coin_num(cid: str) -> Lexeme:
        cobj = concepts_by_id[cid]
        for _ in range(30):
            syls = pt.generate_root(rng, target_syllables=1 if cid not in ("hundred", "thousand") else 2, is_function_word=(cid != "thousand"), pos="NUM")
            o, ipa = pt.render_word(syls)
            if o and o not in used_orthos and _aesthetic_ok(o, syls):
                used_orthos.add(o)
                return Lexeme(
                    id=cid, gloss=cobj["gloss"], pos="NUM", domain="quantity", definition=cobj["def"],
                    rank=cobj["rank"], ortho=o, ipa=ipa, syllables=syls,
                    origin="root", root_id=cid, relation="atomic_numeral", segmented=o, morpheme_gloss=cid,
                )
        syls = pt.generate_root(rng, target_syllables=2, pos="NUM")
        o, ipa = pt.render_word(syls)
        used_orthos.add(o)
        return Lexeme(cid, cobj["gloss"], "NUM", "quantity", cobj["def"], cobj["rank"], o, ipa, syls, "root", cid, relation="atomic_numeral", segmented=o, morpheme_gloss=cid)

    def compose_num(cid: str, p1: str, p2: str, rel: str = "numeral_compound") -> Lexeme:
        cobj = concepts_by_id[cid]
        l1, l2 = out[p1], out[p2]
        syls = pt.join_morphemes(l1.syllables, l2.syllables, is_compound=True)
        o, ipa = pt.render_word(syls)
        used_orthos.add(o)
        return Lexeme(
            id=cid, gloss=cobj["gloss"], pos="NUM", domain="quantity", definition=cobj["def"],
            rank=cobj["rank"], ortho=o, ipa=ipa, syllables=syls,
            origin="compound", root_id=l1.root_id, parent_id=p1, parent2_id=p2,
            relation=rel, segmented=f"{l1.ortho}+{l2.ortho}", morpheme_gloss=f"{p1}+{p2}", depth=1,
        )

    # Atomic base numerals per system
    if base == "quinary_decimal":
        atomic = ["zero", "one", "two", "three", "four", "five", "ten", "hundred", "thousand"]
        comps = {
            "six": ("five", "one"), "seven": ("five", "two"), "eight": ("five", "three"),
            "nine": ("five", "four"), "eleven": ("ten", "one"), "twelve": ("ten", "two"),
            "twenty": ("two", "ten"),
        }
    elif base == "vigesimal":
        atomic = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "twenty", "thousand"]
        comps = {
            "eleven": ("ten", "one"), "twelve": ("ten", "two"), "hundred": ("five", "twenty"),
        }
    elif base == "duodecimal":
        atomic = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "hundred", "thousand"]
        comps = {"twenty": ("twelve", "eight")}
    elif base == "senary":
        atomic = ["zero", "one", "two", "three", "four", "five", "six", "hundred", "thousand"]
        comps = {
            "seven": ("six", "one"), "eight": ("six", "two"), "nine": ("six", "three"),
            "ten": ("six", "four"), "eleven": ("six", "five"), "twelve": ("two", "six"),
            "twenty": ("three", "six"),
        }
    else:  # decimal
        atomic = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "hundred", "thousand"]
        comps = {
            "eleven": ("ten", "one"), "twelve": ("ten", "two"), "twenty": ("two", "ten"),
        }

    for cid in atomic:
        if cid in concepts_by_id:
            out[cid] = coin_num(cid)
    for cid in num_order:
        if cid in concepts_by_id and cid not in out and cid in comps:
            a, b = comps[cid]
            if a in out and b in out:
                out[cid] = compose_num(cid, a, b, rel=f"base_{base}")
            else:
                out[cid] = coin_num(cid)
    return out


def generate_lexicon(
    config: LanguageConfig,
    phonotactics: PhonotacticSystem,
    morphology: MorphologySystem,
    syntax: SyntaxSystem,
    rng: SeededRNG,
) -> GeneratedLexicon:
    """
    Generate up to 10,000 coherent, etymologically linked words via Seeded Semantic
    Subtree Forest Partitioning over the compiled CLICS3 + Open English WordNet graph,
    enriched with Cultural Metaphor Profiles, Urban (2012) Competing Compounds,
    Diminutive/Augmentative Links, and Polarity-Flipping Antonyms.
    """
    root_rng = rng
    res_rng = root_rng.fork("resolve")
    lex_cfg = config.lexicon.model_copy(deep=True)
    graph = load_semantic_graph()
    pt = phonotactics
    morph = morphology
    m_type = morph.resolved_config.morph_type
    vocab_size = min(lex_cfg.vocab_size, len(graph["concepts"]))
    max_depth = lex_cfg.max_derivation_depth
    ss_strength = float(pt.resolved_config.sound_symbolism)
    use_graph = lex_cfg.use_semantic_graph

    # Resolve target_root_ratio, metaphor_profile, and polarity_flip_rate strictly inside `resolve` fork!
    if lex_cfg.target_root_ratio == "auto":
        target_root_ratio = {
            "isolating": 0.46,
            "agglutinative": 0.34,
            "fusional": 0.36,
            "polysynthetic": 0.30,
            "templatic": 0.28,
        }[m_type]
        lex_cfg.target_root_ratio = target_root_ratio
    else:
        target_root_ratio = float(lex_cfg.target_root_ratio)

    if lex_cfg.metaphor_profile == "auto":
        lex_cfg.metaphor_profile = res_rng.choice(list(METAPHOR_PROFILES.keys()))  # type: ignore
    metaphor_key = str(lex_cfg.metaphor_profile)
    metaphor_spec = METAPHOR_PROFILES[metaphor_key]

    if lex_cfg.polarity_flip_rate == "auto":
        lex_cfg.polarity_flip_rate = round(res_rng.uniform(0.24, 0.44), 2)
    polarity_flip_rate = max(0.0, min(0.85, float(lex_cfg.polarity_flip_rate)))

    # Switch to isolated build fork so resolved YAML configs roundtrip bit-for-bit!
    rng = root_rng.fork("build")

    selected_concepts = graph["concepts"][:vocab_size]
    concepts_by_id = {c["id"]: c for c in selected_concepts}
    selected_set = set(concepts_by_id.keys())

    # Build incoming edge index for fast forest growth: tgt -> list[(src, rel, w)]
    incoming: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    if use_graph:
        for e in graph["edges"]:
            s, t = e["src"], e["tgt"]
            if s in selected_set and t in selected_set:
                incoming[t].append((s, e["rel"], float(e["w"])))

    compounds_map: dict[str, list[str]] = {
        k: v for k, v in graph["compounds"].items()
        if k in selected_set and v[0] in selected_set and v[1] in selected_set
    }

    # --- 1. Cultural Metaphor Compounds (+ Time-as-Space Orientation!) ---
    metaphor_map: dict[str, tuple[str, str]] = {}
    if use_graph:
        for tgt, (h_id, m_id) in metaphor_spec["recipes"].items():
            if tgt in selected_set and h_id in selected_set and m_id in selected_set and rng.bernoulli(0.76):
                metaphor_map[tgt] = (h_id, m_id)
        # Time-as-Space orientation: future_ahead (European) vs past_ahead (Aymara / Classical Chinese!)
        if metaphor_spec["time_orientation"] == "past_ahead":
            t_links = [("past", "time", "front"), ("future", "time", "behind"), ("yesterday", "day", "front"), ("tomorrow", "day", "behind")]
        else:
            t_links = [("future", "time", "front"), ("past", "time", "behind"), ("tomorrow", "day", "front"), ("yesterday", "day", "behind")]
        for tgt, h_id, m_id in t_links:
            if tgt in selected_set and h_id in selected_set and m_id in selected_set and rng.bernoulli(0.55):
                metaphor_map[tgt] = (h_id, m_id)

    # --- 2. Competing Real-World Compound Recipes (Urban 2012) ---
    competing_map: dict[str, tuple[str, str]] = {}
    if use_graph:
        for tgt, options in COMPETING_COMPOUNDS.items():
            if tgt not in selected_set or tgt in metaphor_map:
                continue
            valid_opts = [
                opt for opt in options
                if opt[0] == "atomic" or (opt[1] in selected_set and opt[2] in selected_set)
            ]
            if not valid_opts:
                continue
            chosen = rng.choice(valid_opts)
            if chosen[0] == "compound" and chosen[1] and chosen[2] and rng.bernoulli(0.80):
                competing_map[tgt] = (chosen[1], chosen[2])

    # --- 3. Diminutive / Augmentative Size & Intensity Links ---
    size_links: dict[str, tuple[str, str]] = {}
    if use_graph:
        for tgt, (base_id, op_kind) in SIZE_INTENSITY_LINKS.items():
            if tgt in selected_set and base_id in selected_set and tgt not in metaphor_map and tgt not in competing_map:
                if rng.bernoulli(0.65):
                    size_links[tgt] = (base_id, op_kind)

    # --- 4. Polarity-Flipping Antonym Links (UN-base with variable direction!) ---
    polarity_links: dict[str, tuple[str, bool]] = {}  # derived -> (base, inverted_direction)
    if use_graph and polarity_flip_rate > 0.0:
        used_pol: set[str] = set()
        for pos_a, pos_b in POLARITY_PAIRS:
            if pos_a not in selected_set or pos_b not in selected_set:
                continue
            if pos_a in used_pol or pos_b in used_pol or pos_a in metaphor_map or pos_b in metaphor_map:
                continue
            if rng.bernoulli(polarity_flip_rate):
                # 55% unmarked positive -> negative (cold = UN-hot), 45% inverted (hot = UN-cold, bright = UN-dark!)
                invert = rng.bernoulli(0.45)
                base_p, der_p = (pos_b, pos_a) if invert else (pos_a, pos_b)
                polarity_links[der_p] = (base_p, invert)
                used_pol.add(pos_a)
                used_pol.add(pos_b)

    # --- 5. Valency-Changing Verb Families (CAUS, ANTICAUS, RECP, APPL, REFL) ---
    valency_links: dict[str, tuple[str, str]] = {}  # derived_verb -> (base_verb, voice_code)
    if use_graph and len(morph.voices) > 1:
        v_orient = getattr(morph, "valency_orientation", "causative_dominant")
        p_caus = 0.78 if v_orient == "causative_dominant" else (0.58 if v_orient == "mixed_equipollent" else 0.38)
        p_anti = 0.74 if v_orient == "anticausative_dominant" else (0.55 if v_orient == "mixed_equipollent" else 0.34)
        used_val_targets: set[str] = set()
        used_val_bases: set[str] = set()

        def _register_valency_pairs(pairs: list[tuple[str, str]], vcode: str, prob: float) -> None:
            if vcode not in morph.voices or vcode not in morph.voice_affixes:
                return
            for tgt, base in pairs:
                if tgt not in selected_set or base not in selected_set:
                    continue
                if tgt in valency_links or tgt in used_val_bases or base in used_val_targets:
                    continue
                if tgt in metaphor_map or tgt in competing_map or tgt in size_links or tgt in polarity_links:
                    continue
                if rng.bernoulli(prob):
                    valency_links[tgt] = (base, vcode)
                    used_val_targets.add(tgt)
                    used_val_bases.add(base)

        _register_valency_pairs(VALENCY_CAUSATIVE_PAIRS, "CAUS", p_caus)
        _register_valency_pairs(VALENCY_ANTICAUS_PAIRS, "ANTICAUS", p_anti)
        _register_valency_pairs(VALENCY_RECP_PAIRS, "RECP", 0.68)
        _register_valency_pairs(VALENCY_APPL_PAIRS, "APPL", 0.72)
        _register_valency_pairs(VALENCY_REFL_PAIRS, "REFL", 0.65)

    by_id: dict[str, Lexeme] = {}
    used_orthos: set[str] = set()
    used_tri_roots: set[tuple[str, str, str]] = set()
    colex_count: Counter[str] = Counter()       # Cap homophony/colexification per word form at <= 2!
    family_size: Counter[str] = Counter()       # Cap descendants per root family so trees stay realistic!
    root_consonants_map: dict[str, list[str]] = {}  # root_id -> [C1, C2, C3] for templatic languages

    c_set = set(pt.phonology.consonant_ipas)
    v_set = set(pt.phonology.vowel_ipas)
    n_decl = int(morph.resolved_config.declension_classes)
    n_conj = int(morph.resolved_config.conjugation_classes)

    def make_meta(cobj: dict[str, Any], syls: list[Syllable]) -> tuple[str, int, int]:
        gender = morph.assign_gender(cobj["domain"], cobj["gloss"], syls, rng) if cobj["pos"] == "N" else ""
        # Assign declension class coupling gender + stem phonology (with ~18% realistic cross-class exceptions like Latin poēta!)
        bv = syls[-1].base_vowel() if syls else "a"
        has_coda = bool(syls[-1].coda) if syls else False
        if n_decl > 1:
            if gender and morph.genders and rng.bernoulli(0.82):
                g_idx = morph.genders.index(gender) if gender in morph.genders else 0
                dcls = (g_idx % n_decl) + 1
            else:
                dcls = 1 if (not has_coda and bv in ("a", "e", "i")) else (2 if not has_coda else min(n_decl, 3))
        else:
            dcls = 1
        if n_conj > 1:
            ccls = 1 if bv in ("a", "o") else (2 if bv in ("e", "i") else min(n_conj, 3))
        else:
            ccls = 1
        return gender, dcls, ccls

    # -----------------------------------------------------------------------
    # Step 1: Seed Grammatical Function Words & Numerals from Layers 3 & 4
    # -----------------------------------------------------------------------
    pron_map = {
        "I": morph.normalize_person("1SG"),
        "you": morph.normalize_person("2SG"),
        "he": morph.normalize_person("3SG.M"),
        "she": morph.normalize_person("3SG.F"),
        "it": morph.normalize_person("3SG.N"),
        "we": morph.normalize_person("1PL"),
        "they": morph.normalize_person("3PL"),
    }
    for cid, pkey in pron_map.items():
        if cid in concepts_by_id and pkey in morph.pronoun_stems:
            cobj = concepts_by_id[cid]
            syls = morph.pronoun_stems[pkey]
            o, ipa = pt.render_word(syls)
            used_orthos.add(o)
            by_id[cid] = Lexeme(
                cid, cobj["gloss"], "PRON", "pronoun", cobj["def"], cobj["rank"],
                o, ipa, syls, "grammatical", cid, relation="pronoun_paradigm",
                segmented=o, morpheme_gloss=pkey,
            )

    for adp_k, syls in syntax.adposition_stems.items():
        if adp_k in concepts_by_id and adp_k not in by_id:
            cobj = concepts_by_id[adp_k]
            o, ipa = pt.render_word(syls)
            used_orthos.add(o)
            by_id[adp_k] = Lexeme(
                adp_k, cobj["gloss"], cobj["pos"], cobj["domain"], cobj["def"], cobj["rank"],
                o, ipa, syls, "grammatical", adp_k, relation="adposition",
                segmented=o, morpheme_gloss=adp_k.upper(),
            )

    if "be" in concepts_by_id:
        cobj = concepts_by_id["be"]
        o, ipa = pt.render_word(syntax.copula_stem)
        used_orthos.add(o)
        by_id["be"] = Lexeme(
            "be", "be", "V", "stative", cobj["def"], cobj["rank"],
            o, ipa, syntax.copula_stem, "grammatical", "be", relation="copula",
            segmented=o, morpheme_gloss="COP",
        )

    if "not" in concepts_by_id:
        cobj = concepts_by_id["not"]
        syls = syntax.neg_marker.syllables or pt.generate_root(rng, 1, is_function_word=True, pos="ADV")
        o, ipa = pt.render_word(syls)
        used_orthos.add(o)
        by_id["not"] = Lexeme(
            "not", "not", "ADV", "negation", cobj["def"], cobj["rank"],
            o, ipa, syls, "grammatical", "not", relation="negation",
            segmented=o, morpheme_gloss="NEG",
        )

    # Numerals
    num_lexemes = _generate_numerals(concepts_by_id, pt, morph, syntax, rng, used_orthos)
    for cid, lex in num_lexemes.items():
        by_id[cid] = lex
        family_size[lex.root_id] += 1

    # -----------------------------------------------------------------------
    # Step 2: Helper to Coin an Atomic Root (with Sound Symbolism & Zipf Length)
    # -----------------------------------------------------------------------
    def coin_atomic_root(cobj: dict[str, Any]) -> Lexeme:
        cid = cobj["id"]
        pos = cobj["pos"]
        rank = cobj["rank"]
        is_func = pos in ("PRON", "DET", "ADP", "CONJ", "INTJ")

        # Blasi et al. (2016) sound symbolism bias
        pref_c = None
        pref_v = None
        if ss_strength > 0 and rng.bernoulli(ss_strength):
            if cid in SOUND_SYMBOLISM_C:
                cand_c = SOUND_SYMBOLISM_C[cid] & c_set
                if cand_c:
                    pref_c = cand_c
            if cid in SOUND_SYMBOLISM_V:
                cand_v = SOUND_SYMBOLISM_V[cid] & v_set
                if cand_v:
                    pref_v = cand_v

        # Templatic language content roots start from a 3-consonant skeleton!
        if m_type == "templatic" and not is_func:
            pat_key = "verb" if pos == "V" else ("adj" if pos == "ADJ" else "noun")
            for _ in range(35):
                tri = _sample_triconsonantal_root(pt, rng, used_tri_roots)
                syls = morph.instantiate_template(tri, pat_key)
                o, ipa = pt.render_word(syls)
                if o and o not in used_orthos and _aesthetic_ok(o, syls):
                    used_orthos.add(o)
                    root_consonants_map[cid] = tri
                    g, dcls, ccls = make_meta(cobj, syls)
                    c_skel = "-".join(pt.phonology.romanize_segment(x) for x in tri)
                    pat_note = morph.templatic_patterns[pat_key].notation
                    return Lexeme(
                        cid, cobj["gloss"], pos, cobj["domain"], cobj["def"], rank,
                        o, ipa, syls, "root", cid, relation="templatic_root",
                        segmented=f"√{c_skel} [{pat_note}]", morpheme_gloss=cid,
                        depth=0, consonant_root=c_skel, gender=g, decl_class=dcls, conj_class=ccls,
                    )

        # Standard phonological root generation obeying Zipf-Piantadosi + Nettle word-length law
        n_syl = pt.target_syllables_for_rank(rank, pos, rng, is_core=(cobj["core"] or cobj["swadesh"]))
        for attempt in range(35):
            # Slightly expand length if collision pressure builds
            eff_syl = n_syl if attempt < 22 else min(4, n_syl + 1)
            syls = pt.generate_root(
                rng, target_syllables=eff_syl, is_function_word=is_func,
                pos=pos, prefer_c=pref_c, prefer_v=pref_v,
            )
            o, ipa = pt.render_word(syls)
            if o and o not in used_orthos and _aesthetic_ok(o, syls):
                used_orthos.add(o)
                g, dcls, ccls = make_meta(cobj, syls)
                return Lexeme(
                    cid, cobj["gloss"], pos, cobj["domain"], cobj["def"], rank,
                    o, ipa, syls, "root", cid, relation="atomic_root",
                    segmented=o, morpheme_gloss=cid,
                    depth=0, gender=g, decl_class=dcls, conj_class=ccls,
                )

        # Guaranteed collision-free fallback
        syls = pt.generate_root(rng, target_syllables=min(4, n_syl + 1), is_function_word=False, pos=pos)
        o, ipa = pt.render_word(syls)
        used_orthos.add(o)
        g, dcls, ccls = make_meta(cobj, syls)
        return Lexeme(
            cid, cobj["gloss"], pos, cobj["domain"], cobj["def"], rank,
            o, ipa, syls, "root", cid, relation="atomic_root",
            segmented=o, morpheme_gloss=cid, depth=0, gender=g, decl_class=dcls, conj_class=ccls,
        )

    # -----------------------------------------------------------------------
    # Step 3: Helper to Derive / Compound / Colexify a Child Node on the Graph
    # -----------------------------------------------------------------------
    def try_form_compound(cobj: dict[str, Any], head_id: str, mod_id: str, rel: str = "compound") -> Lexeme | None:
        h_lex = by_id.get(head_id)
        m_lex = by_id.get(mod_id)
        if not h_lex or not m_lex:
            return None
        # Never compound a word with itself (can happen if head & modifier colexified!)
        if h_lex.ortho == m_lex.ortho:
            return None
        if syntax.compound_head_final:
            left, right = m_lex, h_lex
        else:
            left, right = h_lex, m_lex
        # Natural compound stem clipping (like Greek/Latin/Quenya/Germanic compounds!) so words stay crisp
        l_syls = [s.copy() for s in left.syllables]
        r_syls = [s.copy() for s in right.syllables]
        if len(l_syls) + len(r_syls) >= 4:
            if len(l_syls) >= 2:
                l_syls = l_syls[: (1 if len(r_syls) >= 3 else 2)]
                # If last syllable of clipped stem is open and followed by vowel/sonorant, keep clean
            if len(l_syls) + len(r_syls) > 4:
                r_syls = r_syls[:2]
        if len(l_syls) + len(r_syls) > 4:
            return None
        syls = pt.join_morphemes(l_syls, r_syls, is_compound=True)
        o, ipa = pt.render_word(syls)
        if not o or len(o) > 14 or o in used_orthos or not _aesthetic_ok(o, syls):
            return None
        used_orthos.add(o)
        g, dcls, ccls = make_meta(cobj, syls)
        l_clip_o, _ = pt.render_word(l_syls)
        r_clip_o, _ = pt.render_word(r_syls)
        return Lexeme(
            cobj["id"], cobj["gloss"], cobj["pos"], cobj["domain"], cobj["def"], cobj["rank"],
            o, ipa, syls, "compound", h_lex.root_id,
            parent_id=head_id, parent2_id=mod_id, relation=rel,
            segmented=f"{l_clip_o}+{r_clip_o}",
            morpheme_gloss=f"{left.gloss}+{right.gloss}",
            depth=min(max_depth, max(h_lex.depth, m_lex.depth) + 1),
            gender=g, decl_class=dcls, conj_class=ccls,
        )

    def try_derive_from_parent(cobj: dict[str, Any], parent_id: str, rel: str) -> Lexeme | None:
        p_lex = by_id.get(parent_id)
        if not p_lex:
            return None
        cid = cobj["id"]

        # 1. CLICS3 Colexification (polysemy or subtle tone/reduplication split)
        if rel == "colexification":
            if colex_count[p_lex.ortho] < 1 and rng.bernoulli(0.55 if m_type == "isolating" else 0.30):
                # True polysemous colexification (same form, like Chinese yuè = moon/month, or Spanish tiempo = time/weather!)
                colex_count[p_lex.ortho] += 1
                g, dcls, ccls = make_meta(cobj, p_lex.syllables)
                return Lexeme(
                    cid, cobj["gloss"], cobj["pos"], cobj["domain"], cobj["def"], cobj["rank"],
                    p_lex.ortho, p_lex.ipa, [s.copy() for s in p_lex.syllables],
                    "colexified", p_lex.root_id, parent_id=parent_id, relation="colexification",
                    segmented=p_lex.ortho, morpheme_gloss=f"{p_lex.gloss}(COLEX)",
                    depth=p_lex.depth + 1, consonant_root=p_lex.consonant_root,
                    gender=g, decl_class=dcls, conj_class=ccls,
                )
            # Otherwise semantic extension via tone shift (in tonal languages!) or reduplication or derivational affix
            if pt.tones and p_lex.syllables:
                alt_syls = [s.copy() for s in p_lex.syllables]
                other_tones = [t for t in pt.tones if t != alt_syls[-1].tone]
                if other_tones:
                    alt_syls[-1].tone = rng.choice(other_tones)
                    o, ipa = pt.render_word(alt_syls)
                    if o and o not in used_orthos and _aesthetic_ok(o, alt_syls):
                        used_orthos.add(o)
                        g, dcls, ccls = make_meta(cobj, alt_syls)
                        return Lexeme(
                            cid, cobj["gloss"], cobj["pos"], cobj["domain"], cobj["def"], cobj["rank"],
                            o, ipa, alt_syls, "derived", p_lex.root_id, parent_id=parent_id,
                            relation="colex_tone_shift", segmented=f"{p_lex.ortho}~TONE",
                            morpheme_gloss=f"{p_lex.gloss}.TONE", depth=p_lex.depth + 1,
                            gender=g, decl_class=dcls, conj_class=ccls,
                        )
            # Or templatic vocalic shift
            if m_type == "templatic" and p_lex.root_id in root_consonants_map:
                tri = root_consonants_map[p_lex.root_id]
                pk = "result" if cobj["pos"] == "N" else ("verb" if cobj["pos"] == "V" else "adj")
                syls = morph.instantiate_template(tri, pk)
                o, ipa = pt.render_word(syls)
                if o and o not in used_orthos and _aesthetic_ok(o, syls):
                    used_orthos.add(o)
                    g, dcls, ccls = make_meta(cobj, syls)
                    return Lexeme(
                        cid, cobj["gloss"], cobj["pos"], cobj["domain"], cobj["def"], cobj["rank"],
                        o, ipa, syls, "templatic", p_lex.root_id, parent_id=parent_id,
                        relation="colex_templatic",
                        segmented=f"√{p_lex.consonant_root} [{morph.templatic_patterns[pk].notation}]",
                        morpheme_gloss=f"{p_lex.gloss}.{pk.upper()}",
                        depth=p_lex.depth + 1, consonant_root=p_lex.consonant_root,
                        gender=g, decl_class=dcls, conj_class=ccls,
                    )
            return None

        # 2. Zero-Conversion (N <-> V in isolating/fusional languages when POS differs)
        if cobj["pos"] != p_lex.pos and rel in ("verbalize", "action", "derivation") and rng.bernoulli(morph.wf_weights["conversion"] * 1.4):
            if colex_count[p_lex.ortho] < 1:
                colex_count[p_lex.ortho] += 1
                g, dcls, ccls = make_meta(cobj, p_lex.syllables)
                return Lexeme(
                    cid, cobj["gloss"], cobj["pos"], cobj["domain"], cobj["def"], cobj["rank"],
                    p_lex.ortho, p_lex.ipa, [s.copy() for s in p_lex.syllables],
                    "converted", p_lex.root_id, parent_id=parent_id, relation=f"conversion:{rel}",
                    segmented=f"{p_lex.ortho}·Ø", morpheme_gloss=f"{p_lex.gloss}.{cobj['pos']}",
                    depth=p_lex.depth + 1, consonant_root=p_lex.consonant_root,
                    gender=g, decl_class=dcls, conj_class=ccls,
                )

        # 3. Reduplication (partial C₁V~ / C₁e~ / ~VC or full reduplication for iterative, collective, diminutive)
        if rel in ("iterative", "collective", "diminutive", "semantic_near") and rng.bernoulli(morph.wf_weights["reduplication"] * 2.2):
            use_full = (m_type == "isolating") and len(p_lex.syllables) == 1 and rng.bernoulli(0.50)
            if use_full:
                red_syls = _reduplicate(pt, p_lex.syllables, full=True)
                red_seg = f"{p_lex.ortho}~{p_lex.ortho}"
                red_mgloss = f"RED~{p_lex.gloss}"
            else:
                r_pat = "vc_suf" if (rel == "diminutive" and rng.bernoulli(0.50)) else ("cv_fixed_e" if m_type == "fusional" else "cv_pre")
                red_syls, red_o, side, _ok = pt.apply_partial_reduplication(p_lex.syllables, pattern=r_pat)
                red_seg = f"{p_lex.ortho}~{red_o}" if side == "suf" else f"{red_o}~{p_lex.ortho}"
                red_mgloss = f"{p_lex.gloss}~RED" if side == "suf" else f"RED~{p_lex.gloss}"
            o, ipa = pt.render_word(red_syls)
            if o and o not in used_orthos and len(red_syls) <= 4:
                used_orthos.add(o)
                g, dcls, ccls = make_meta(cobj, red_syls)
                return Lexeme(
                    cid, cobj["gloss"], cobj["pos"], cobj["domain"], cobj["def"], cobj["rank"],
                    o, ipa, red_syls, "reduplicated", p_lex.root_id, parent_id=parent_id,
                    relation=f"redup:{rel}", segmented=red_seg,
                    morpheme_gloss=red_mgloss, depth=p_lex.depth + 1,
                    gender=g, decl_class=dcls, conj_class=ccls,
                )

        # 4. Templatic Nonconcatenative Derivation (Semitic/Khuzdul root-and-pattern!)
        if m_type == "templatic" and p_lex.root_id in root_consonants_map:
            pat_key = rel if rel in morph.templatic_patterns else (
                "privative" if rel == "antonym" else (
                    "verb" if cobj["pos"] == "V" else ("adj" if cobj["pos"] == "ADJ" else "result")
                )
            )
            tri = root_consonants_map[p_lex.root_id]
            syls = morph.instantiate_template(tri, pat_key)
            o, ipa = pt.render_word(syls)
            if o and o not in used_orthos and _aesthetic_ok(o, syls):
                used_orthos.add(o)
                g, dcls, ccls = make_meta(cobj, syls)
                pat = morph.templatic_patterns[pat_key]
                return Lexeme(
                    cid, cobj["gloss"], cobj["pos"], cobj["domain"], cobj["def"], cobj["rank"],
                    o, ipa, syls, "templatic", p_lex.root_id, parent_id=parent_id,
                    relation=rel,
                    segmented=f"√{p_lex.consonant_root} [{pat.notation}]",
                    morpheme_gloss=f"{p_lex.gloss}.{pat.gloss}",
                    depth=p_lex.depth + 1, consonant_root=p_lex.consonant_root,
                    gender=g, decl_class=dcls, conj_class=ccls,
                )

        # 5. Isolating Analytic Semi-Compounding (Mandarin/Vietnamese style: teach+person = teacher, bake+place = bakery!)
        if m_type == "isolating" and rel in ISOLATING_ROLE_HEADS:
            head_gloss = ISOLATING_ROLE_HEADS[rel]
            if head_gloss in by_id and head_gloss != parent_id:
                comp = try_form_compound(cobj, head_id=head_gloss, mod_id=parent_id, rel=f"analytic:{rel}")
                if comp:
                    comp.origin = "analytic_compound"
                    comp.root_id = p_lex.root_id
                    return comp

        # 6. Standard Affixal Morphosemantic Derivation (with Allomorphy!)
        op_key = rel
        if rel == "antonym":
            op_key = "privative"
        elif rel == "hyponym":
            # Only derive select hyponyms via diminutive/material/collective/part or skip to compound/root
            if cobj["pos"] == "N" and rng.bernoulli(0.32):
                op_key = rng.choice(["diminutive", "collective", "part_of", "material"])
            else:
                return None
        elif rel == "semantic_near":
            if cobj["pos"] == "ADJ":
                op_key = "characterized_by"
            else:
                return None
        elif op_key not in morph.derivational_affixes:
            # Fallback POS-directed derivation
            if cobj["pos"] == "ADV":
                op_key = "adverbial"
            elif cobj["pos"] == "ADJ":
                op_key = "pertainym"
            elif cobj["pos"] == "V":
                op_key = "verbalize"
            else:
                op_key = "result"

        forms = morph.derivational_affixes.get(op_key)
        if not forms:
            return None
        # Choose allomorph deterministically (by stem coda presence or seeded choice so affixes feel natural, not repetitive!)
        if len(forms) > 1:
            has_coda = bool(p_lex.syllables and p_lex.syllables[-1].coda)
            af = forms[0] if (has_coda if rng.bernoulli(0.75) else not has_coda) else forms[1]
        else:
            af = forms[0]

        # Guard word length (avoid 5-syllable monsters!)
        extra_syls = len(af.syllables) + len(af.prefix_syllables)
        if len(p_lex.syllables) + extra_syls > (5 if af.position == "circumfix" else 4):
            return None

        syls, seg = morph.attach_affix(p_lex.syllables, af)
        o, ipa = pt.render_word(syls)
        if not o or o in used_orthos or not _aesthetic_ok(o, syls):
            return None
        used_orthos.add(o)
        g, dcls, ccls = make_meta(cobj, syls)
        if af.position == "infix":
            m_gloss = f"{p_lex.gloss}<{af.gloss}>"
        elif af.position == "circumfix":
            m_gloss = f"{af.gloss}-{p_lex.gloss}-{af.gloss}"
        elif af.position == "reduplication":
            m_gloss = f"{p_lex.gloss}~{af.gloss}" if af.mutation_param == "vc_suf" else f"{af.gloss}~{p_lex.gloss}"
        elif af.position == "prefix":
            m_gloss = f"{af.gloss}-{p_lex.gloss}"
        else:
            m_gloss = f"{p_lex.gloss}-{af.gloss}"
        return Lexeme(
            cid, cobj["gloss"], cobj["pos"], cobj["domain"], cobj["def"], cobj["rank"],
            o, ipa, syls, "derived", p_lex.root_id, parent_id=parent_id,
            relation=rel, segmented=seg, morpheme_gloss=m_gloss,
            depth=p_lex.depth + 1, gender=g, decl_class=dcls, conj_class=ccls,
        )

    # -----------------------------------------------------------------------
    # Step 4: Topological Semantic Forest Growth across All 10,000 Concepts
    # -----------------------------------------------------------------------
    # Sort into semantic dependency tiers so base words (teach, employ, happy,
    # build, sun, water, fire, king) are ALWAYS lexicalized before their
    # morphosemantic children (teacher, employee, happiness, waterfall, sunlight)!
    STRONG_DERIV_RELS = {
        "agent", "undergoer", "instrument", "location", "result", "action",
        "quality", "state", "pertainym", "characterized_by", "privative",
        "adverbial", "diminutive", "augmentative", "collective", "iterative", "potential",
        "result_adj", "causative", "verbalize",
    }

    # Compute iterative topological dependency depth on STRONG_DERIV_RELS + compounds + metaphors + size + polarity
    # (guarantees base words are ALWAYS lexicalized before their derived/compounded/metaphorical children!)
    strong_parents: dict[str, list[str]] = defaultdict(list)
    for cid in selected_set:
        if cid in metaphor_map:
            h_id, m_id = metaphor_map[cid]
            strong_parents[cid].extend([h_id, m_id])
        elif cid in competing_map:
            h_id, m_id = competing_map[cid]
            strong_parents[cid].extend([h_id, m_id])
        elif cid in size_links:
            strong_parents[cid].append(size_links[cid][0])
        elif cid in polarity_links:
            strong_parents[cid].append(polarity_links[cid][0])
        elif cid in valency_links:
            strong_parents[cid].append(valency_links[cid][0])
        elif cid in compounds_map:
            h_id, m_id = compounds_map[cid]
            strong_parents[cid].extend([h_id, m_id])
        for src, rel, _ in incoming.get(cid, []):
            if rel in STRONG_DERIV_RELS and src != cid:
                # Break any symmetric 2-cycles by preferring shorter English stem or V/ADJ base
                if len(src) <= len(cid) or concepts_by_id[src]["pos"] in ("V", "ADJ"):
                    strong_parents[cid].append(src)

    dep_depth: dict[str, int] = {cid: 0 for cid in selected_set}
    for _ in range(4):
        changed = False
        for cid, pars in strong_parents.items():
            best_p = max((dep_depth[p] for p in pars if p in dep_depth), default=-1)
            new_d = min(4, best_p + 1)
            if new_d > dep_depth[cid]:
                dep_depth[cid] = new_d
                changed = True
        if not changed:
            break

    traversal_order = sorted(
        selected_concepts,
        key=lambda c: (
            0 if c["pos"] in ("PRON", "DET", "ADP", "CONJ", "INTJ", "NUM") else 1,
            dep_depth.get(c["id"], 0),
            0 if (c["core"] or c["swadesh"]) else 1,
            c["rank"],
            c["id"],
        ),
    )

    # Primal cross-linguistic basic-vocabulary anchors (Tadmor, Haspelmath & Taylor 2010; Urban 2012):
    # Almost always atomic roots across world languages (excluding concepts explicitly chosen by
    # THIS language's metaphor profile, Urban-2012 competing compounds, size links, or polarity flips!)
    PRIMAL_ANCHORS = {
        "sun", "moon", "star", "water", "fire", "wind", "earth", "stone", "mountain",
        "river", "sea", "lake", "sky", "rain", "snow", "ice", "cloud", "tree", "forest",
        "flower", "grass", "leaf", "root", "blood", "bone", "heart", "hand", "foot",
        "eye", "ear", "head", "mouth", "tongue", "tooth", "hair", "skin", "person",
        "man", "woman", "child", "mother", "father", "friend", "enemy", "king", "queen",
        "wolf", "bear", "deer", "horse", "bird", "fish", "dog", "snake", "dragon",
        "sword", "spear", "bow", "shield", "ship", "house", "road", "bridge", "tower",
        "gate", "night", "day", "year", "shadow", "light", "gold", "silver", "iron",
        "wood", "bread", "wine", "song", "word", "voice", "name", "dream", "soul",
        "peace", "war", "love", "hate", "hope", "truth", "see", "hear", "speak", "sing",
        "walk", "run", "fly", "swim", "eat", "drink", "sleep", "live", "die", "kill",
        "fight", "hunt", "build", "make", "give", "take", "know", "think", "teach",
        "learn", "write", "read", "guard", "find", "shine", "blow", "win", "employ",
        "happy", "good", "bad", "big", "small", "old", "new", "hot", "cold", "warm",
        "dark", "bright", "white", "black", "red", "blue", "green", "tall", "deep",
        "sharp", "fast", "swift", "slow", "wise", "strong", "free", "ancient",
    } - set(metaphor_map.keys()) - set(competing_map.keys()) - set(size_links.keys()) - set(polarity_links.keys()) - set(valency_links.keys())

    metaphor_examples: list[dict[str, str]] = []
    competing_examples: list[dict[str, str]] = []
    size_examples: list[dict[str, str]] = []
    polarity_examples: list[dict[str, Any]] = []
    valency_examples: list[dict[str, str]] = []

    for cobj in traversal_order:
        cid = cobj["id"]
        if cid in by_id:
            continue

        rank = cobj["rank"]
        is_core = cobj["core"] or cobj["swadesh"]
        pos = cobj["pos"]

        # Function words are always atomic roots
        if pos in ("PRON", "DET", "ADP", "CONJ", "INTJ", "NUM") or not use_graph:
            lex = coin_atomic_root(cobj)
            by_id[cid] = lex
            family_size[lex.root_id] += 1
            continue

        # A0. Cultural Metaphor Compounds (Lakoff & Johnson 1980; Sweetser 1990)
        if cid in metaphor_map:
            h_id, m_id = metaphor_map[cid]
            if h_id in by_id and m_id in by_id:
                comp = try_form_compound(cobj, h_id, m_id, rel=f"metaphor:{metaphor_key}")
                if comp:
                    by_id[cid] = comp
                    family_size[comp.root_id] += 1
                    metaphor_examples.append({
                        "gloss": comp.gloss, "ortho": comp.ortho,
                        "segmented": comp.segmented, "morpheme_gloss": comp.morpheme_gloss,
                    })
                    continue

        # A1. Competing Real-World Compound Recipes (Urban 2012)
        if cid in competing_map:
            h_id, m_id = competing_map[cid]
            if h_id in by_id and m_id in by_id:
                comp = try_form_compound(cobj, h_id, m_id, rel="urban_compound")
                if comp:
                    by_id[cid] = comp
                    family_size[comp.root_id] += 1
                    competing_examples.append({
                        "gloss": comp.gloss, "ortho": comp.ortho,
                        "segmented": comp.segmented, "morpheme_gloss": comp.morpheme_gloss,
                    })
                    continue

        # A2. Diminutive / Augmentative Size & Intensity Links (brook=river-DIM, boulder=stone-AUG!)
        if cid in size_links:
            base_id, op_kind = size_links[cid]
            if base_id in by_id:
                derived = try_derive_from_parent(cobj, base_id, op_kind)
                if derived:
                    by_id[cid] = derived
                    family_size[derived.root_id] += 1
                    size_examples.append({
                        "gloss": derived.gloss, "ortho": derived.ortho,
                        "op": op_kind, "base": base_id,
                        "segmented": derived.segmented, "morpheme_gloss": derived.morpheme_gloss,
                    })
                    continue

        # A3. Polarity-Flipping Antonym Derivations (cold=UN-hot OR hot=UN-cold!)
        if cid in polarity_links:
            base_id, inverted = polarity_links[cid]
            if base_id in by_id:
                derived = try_derive_from_parent(cobj, base_id, "privative")
                if derived:
                    derived.relation = "polarity_flip" if inverted else "privative"
                    by_id[cid] = derived
                    family_size[derived.root_id] += 1
                    polarity_examples.append({
                        "gloss": derived.gloss, "ortho": derived.ortho,
                        "base": base_id, "inverted": inverted,
                        "segmented": derived.segmented, "morpheme_gloss": derived.morpheme_gloss,
                    })
                    continue

        # A4. Valency-Changing Verb Derivations (eat->feed CAUS, run->pursue APPL, see->meet RECP, break->shatter ANTICAUS!)
        if cid in valency_links:
            base_id, vcode = valency_links[cid]
            if base_id in by_id:
                p_lex = by_id[base_id]
                v_res = morph.derive_valency_verb(p_lex.syllables, p_lex.gloss, vcode)
                if v_res:
                    v_syls, v_seg, v_mgloss = v_res
                    o, ipa = pt.render_word(v_syls)
                    if o and o not in used_orthos and _aesthetic_ok(o, v_syls):
                        used_orthos.add(o)
                        g, dcls, ccls = make_meta(cobj, v_syls)
                        v_lex = Lexeme(
                            cid, cobj["gloss"], cobj["pos"], cobj["domain"], cobj["def"], cobj["rank"],
                            o, ipa, v_syls, "derived", p_lex.root_id, parent_id=base_id,
                            relation=f"valency:{vcode.lower()}", segmented=v_seg, morpheme_gloss=v_mgloss,
                            depth=p_lex.depth + 1, gender=g, decl_class=dcls, conj_class=ccls,
                        )
                        by_id[cid] = v_lex
                        family_size[v_lex.root_id] += 1
                        valency_examples.append({
                            "id": cid,
                            "gloss": v_lex.gloss,
                            "ortho": v_lex.ortho,
                            "ipa": v_lex.ipa,
                            "base": p_lex.gloss,
                            "base_ortho": p_lex.ortho,
                            "base_ipa": p_lex.ipa,
                            "voice": vcode,
                            "segmented": v_seg,
                            "morpheme_gloss": v_mgloss,
                        })
                        continue

        # Primal Swadesh/Leipzig-Jakarta anchors stay crisp atomic roots (allowing only high-weight CLICS3 colex)
        if cid in PRIMAL_ANCHORS:
            colex_cands = [
                (w, src) for src, rel, w in incoming.get(cid, [])
                if rel == "colexification" and w >= 0.72 and src in by_id and colex_count[by_id[src].ortho] == 0
            ]
            if colex_cands and rng.bernoulli(0.18 if m_type != "isolating" else 0.32):
                colex_cands.sort(key=lambda x: -x[0])
                derived = try_derive_from_parent(cobj, colex_cands[0][1], "colexification")
                if derived:
                    by_id[cid] = derived
                    family_size[derived.root_id] += 1
                    continue
            lex = coin_atomic_root(cobj)
            by_id[cid] = lex
            family_size[lex.root_id] += 1
            continue

        # A4. Verified Transparent Compounds from Compiled Graph (waterfall, sunlight, watchtower...)
        if cid in compounds_map:
            h_id, m_id = compounds_map[cid]
            if h_id in by_id and m_id in by_id:
                comp_prob = min(0.95, 0.58 + morph.wf_weights["compounding"] * 1.1)
                if rng.bernoulli(comp_prob):
                    comp = try_form_compound(cobj, h_id, m_id, rel="compound")
                    if comp:
                        by_id[cid] = comp
                        family_size[comp.root_id] += 1
                        continue

        # B. Evaluate Candidate Incoming Semantic Graph Edges from Already-Lexicalized Parents
        cand_edges: list[tuple[float, str, str]] = []
        for src_id, rel, w in incoming.get(cid, []):
            p_lex = by_id.get(src_id)
            if not p_lex or p_lex.depth >= max_depth:
                continue
            # Prevent runaway single-root bloat (max ~24 members per family)
            if family_size[p_lex.root_id] >= 24:
                continue

            # Weight edge by relation semantic fidelity + morphological typology affinity
            rel_mult = 1.0
            if rel in DIRECT_DERIV_RELS:
                rel_mult = 1.45 if m_type != "isolating" else 0.85
                if rel in ("agent", "undergoer", "instrument", "location", "quality", "adverbial", "privative", "causative"):
                    rel_mult *= 1.30
            elif rel == "colexification":
                rel_mult = (1.40 if m_type == "isolating" else 0.75) * (0.5 + morph.wf_weights["colexification"] * 2.5)
            elif rel == "antonym":
                rel_mult = 0.45
            elif rel == "hyponym":
                rel_mult = 0.62 if m_type in ("isolating", "polysynthetic") else 0.48
            elif rel == "semantic_near":
                rel_mult = 0.46

            bal_pen = 1.0 / (1.0 + 0.08 * family_size[p_lex.root_id])
            score = w * rel_mult * bal_pen * rng.uniform(0.78, 1.22)
            cand_edges.append((score, src_id, rel))

        # Decide: Attach to best semantic parent OR start a fresh atomic root subtree!
        attached = False
        if cand_edges:
            cand_edges.sort(key=lambda x: -x[0])
            best_score, best_parent, best_rel = cand_edges[0]

            if best_rel in STRONG_DERIV_RELS:
                attach_prob = 0.92 if m_type != "isolating" else 0.68
            elif best_rel == "colexification":
                attach_prob = min(0.80, 0.28 + morph.wf_weights["colexification"] * 1.9)
            elif is_core and rank < 280:
                attach_prob = 0.20 * (1.0 - target_root_ratio)
            else:
                attach_prob = min(0.88, (1.0 - target_root_ratio) * (0.72 + 0.55 * best_score))

            if rng.bernoulli(attach_prob):
                for _sc, pid, rel in cand_edges[:3]:
                    # Culturally framed taxonomic compounding for hyponyms (uses this language's metaphor modifier pool!)
                    if rel == "hyponym" and rng.bernoulli(0.55 if m_type in ("isolating", "polysynthetic") else 0.28):
                        mod_pool = [
                            m for m in metaphor_spec["taxonomic_mods"]
                            if m in by_id and m != pid
                        ]
                        if mod_pool:
                            comp = try_form_compound(cobj, head_id=pid, mod_id=rng.choice(mod_pool), rel="taxonomic_compound")
                            if comp:
                                by_id[cid] = comp
                                family_size[comp.root_id] += 1
                                attached = True
                                break
                    derived = try_derive_from_parent(cobj, pid, rel)
                    if derived:
                        by_id[cid] = derived
                        family_size[derived.root_id] += 1
                        attached = True
                        break

        if not attached:
            lex = coin_atomic_root(cobj)
            by_id[cid] = lex
            family_size[lex.root_id] += 1

    # -----------------------------------------------------------------------
    # Step 5: Assemble Indexes & Empirical Lexicon Analytics (Zipf Check!)
    # -----------------------------------------------------------------------
    entries = [by_id[c["id"]] for c in selected_concepts if c["id"] in by_id]
    families: dict[str, list[str]] = defaultdict(list)
    for lex in entries:
        families[lex.root_id].append(lex.id)

    origin_counts = Counter(lex.origin for lex in entries)
    rel_counts = Counter(lex.relation for lex in entries)

    # Zipf's Law of Abbreviation check: average length by frequency bucket!
    buckets = [(1, 100), (101, 500), (501, 2000), (2001, 5000), (5001, 10000)]
    zipf_curve = []
    for lo, hi in buckets:
        sub = [lex for lex in entries if lo <= lex.rank <= hi]
        if sub:
            zipf_curve.append({
                "bucket": f"{lo}-{hi}",
                "count": len(sub),
                "mean_chars": round(sum(len(x.ortho) for x in sub) / len(sub), 2),
                "mean_syllables": round(sum(len(x.syllables) for x in sub) / len(sub), 2),
            })

    # Phoneme realization frequencies in the generated lexicon
    seg_freq: Counter[str] = Counter()
    for lex in entries:
        for syl in lex.syllables:
            for c in syl.onset:
                seg_freq[c] += 1
            seg_freq[syl.base_vowel()] += 1
            for c in syl.coda:
                seg_freq[c] += 1
    tot_segs = sum(seg_freq.values()) or 1
    top_phonemes = [
        {"ipa": s, "ortho": pt.phonology.romanize_segment(s), "pct": round(100.0 * cnt / tot_segs, 2)}
        for s, cnt in seg_freq.most_common(18)
    ]

    # Largest & richest etymological semantic families
    multi_families = sorted(
        [(rid, mems) for rid, mems in families.items() if len(mems) >= 3 and rid in by_id],
        key=lambda kv: (-len(kv[1]), by_id[kv[0]].rank),
    )

    analytics = {
        "total_words": len(entries),
        "unique_forms": len({lex.ortho for lex in entries}),
        "num_families": len(families),
        "num_multiword_families": len(multi_families),
        "root_ratio": round(origin_counts["root"] / max(1, len(entries)), 3),
        "mean_chars": round(sum(len(x.ortho) for x in entries) / max(1, len(entries)), 2),
        "mean_syllables": round(sum(len(x.syllables) for x in entries) / max(1, len(entries)), 2),
        "origin_counts": dict(origin_counts.most_common()),
        "top_relations": dict(rel_counts.most_common(15)),
        "zipf_length_curve": zipf_curve,
        "top_phonemes": top_phonemes,
        "metaphor_profile": metaphor_key,
        "metaphor_label": metaphor_spec["label"],
        "seat_of_emotion": metaphor_spec["seat_of_emotion"],
        "time_orientation": metaphor_spec["time_orientation"],
        "polarity_flip_rate": polarity_flip_rate,
        "metaphor_examples": metaphor_examples[:12],
        "competing_compound_examples": competing_examples[:12],
        "size_intensity_examples": size_examples[:12],
        "polarity_examples": polarity_examples[:12],
        "valency_examples": valency_examples[:18],
        "showcase_families": [
            {
                "root_id": rid,
                "root_ortho": by_id[rid].ortho,
                "root_gloss": by_id[rid].gloss,
                "size": len(mems),
            }
            for rid, mems in multi_families[:24]
        ],
    }

    # Compute narrow surface phonetic transcription [...] for every lexeme & populate rule examples
    for lex in entries:
        lex.phonetic_ipa = pt.render_phonetic(lex.syllables)
    for vx in analytics.get("valency_examples", []):
        lx = by_id.get(vx.get("id", ""))
        if lx:
            vx["phonetic_ipa"] = lx.phonetic_ipa
        blx = by_id.get(vx.get("base", ""))
        if blx:
            vx["base_phonetic_ipa"] = blx.phonetic_ipa
    pt.populate_allophony_examples(entries)

    return GeneratedLexicon(
        entries=entries, by_id=by_id, families=dict(families),
        analytics=analytics, resolved_config=lex_cfg,
    )
