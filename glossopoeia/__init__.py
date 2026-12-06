"""Glossopoeia: Research-backed procedural natural language generator."""

from .audio import VOICE_PROFILES, ipa_to_espeak_spec, synthesize_ipa_wav
from .config import PRESETS, LanguageConfig, apply_preset
from .diachronics import SOUND_CHANGE_LIBRARY, EvolutionConfig, evolve_language
from .exporter import (
    build_zip_bundle,
    list_saved_languages,
    load_saved_language,
    render_dictionary_csv,
    render_markdown_summary,
    save_language,
)
from .family_tree import (
    FamilyNode,
    LanguageFamily,
    list_saved_families,
    load_saved_family,
    render_cognates_csv,
    render_family_chronicle_markdown,
    save_family,
)
from .generator import GeneratedLanguage, generate_language
from .translator import SAMPLE_PASSAGES, PassageTranslator, translate_passage

__all__ = [
    "LanguageConfig",
    "PRESETS",
    "apply_preset",
    "EvolutionConfig",
    "SOUND_CHANGE_LIBRARY",
    "evolve_language",
    "FamilyNode",
    "LanguageFamily",
    "save_family",
    "load_saved_family",
    "list_saved_families",
    "render_family_chronicle_markdown",
    "render_cognates_csv",
    "GeneratedLanguage",
    "generate_language",
    "PassageTranslator",
    "translate_passage",
    "SAMPLE_PASSAGES",
    "save_language",
    "load_saved_language",
    "list_saved_languages",
    "render_markdown_summary",
    "render_dictionary_csv",
    "build_zip_bundle",
]
