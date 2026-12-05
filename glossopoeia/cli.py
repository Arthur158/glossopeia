"""Command-line interface for Glossopoeia."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import PRESETS, LanguageConfig
from .exporter import list_saved_languages, render_markdown_summary, save_language
from .generator import generate_language


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="glossopoeia",
        description="Glossopoeia — Research-backed multi-layer natural language generator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # generate
    g = sub.add_parser("generate", help="Generate a full language from a preset, seed, or YAML/JSON config.")
    g.add_argument("--seed", default="42", help="Deterministic seed (int or string).")
    g.add_argument("--preset", default="auto", choices=list(PRESETS.keys()), help="Typological preset.")
    g.add_argument("--config", type=Path, default=None, help="Optional YAML or JSON config file.")
    g.add_argument("--name", default="auto", help="Override language name (default: auto endonym).")
    g.add_argument("--vocab-size", type=int, default=10000, help="Vocabulary size (500..10000).")
    g.add_argument("--save", action="store_true", help="Save complete language pack to saved_languages/.")
    g.add_argument("--out", type=Path, default=None, help="Custom output directory for saving.")
    g.add_argument("--print-summary", action="store_true", help="Print Markdown summary to stdout.")

    # presets
    sub.add_parser("presets", help="List available typological presets.")

    # saved
    sub.add_parser("saved", help="List saved languages in saved_languages/.")

    # serve
    srv = sub.add_parser("serve", help="Start the interactive HTML/FastAPI web application.")
    srv.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1).")
    srv.add_argument("--port", type=int, default=8080, help="Port to listen on (default: 8080).")

    args = parser.parse_args(argv)

    if args.command == "presets":
        for k, meta in PRESETS.items():
            print(f"{k:24s} — {meta['label']}")
            print(f"{'':24s}   {meta['description']}")
        return 0

    if args.command == "saved":
        items = list_saved_languages()
        if not items:
            print("No saved languages found.")
            return 0
        for it in items:
            print(f"{it['slug']:30s} | {it['name']} {it['endonym_ipa']} | {' · '.join(it['badges'][:5])}")
        return 0

    if args.command == "generate":
        if args.config:
            raw = args.config.read_text(encoding="utf-8")
            cfg = LanguageConfig.from_json(raw) if args.config.suffix == ".json" else LanguageConfig.from_yaml(raw)
        else:
            cfg = LanguageConfig(seed=args.seed, preset=args.preset, name=args.name)
            cfg.lexicon.vocab_size = args.vocab_size
        lang = generate_language(cfg)
        print(f"Generated {lang.name} {lang.endonym_ipa} in {lang.generation_ms} ms")
        print("Profile:", " · ".join(lang.typological_badges()))
        print(
            f"Phonology: {len(lang.phonology.consonants)}C/{len(lang.phonology.vowels)}V "
            f"(PHOIBLE Coherence {lang.phonology.metrics['coherence_score']}/100, "
            f"Feature Economy E={lang.phonology.metrics['feature_economy_consonants']})"
        )
        print(
            f"Lexicon: {lang.lexicon.analytics['total_words']:,} words "
            f"({lang.lexicon.analytics['unique_forms']:,} unique, "
            f"{lang.lexicon.analytics['num_multiword_families']:,} semantic families)"
        )
        print("\nSample Sentences:")
        for ex in lang.examples[:5]:
            print(f"  [{ex['category']}] {ex['ortho']}")
            print(f"      IPA:   {ex['ipa']}")
            print(f"      Gloss: {ex['gloss']}")
            print(f"      Eng:   \"{ex['english']}\"")

        if args.save or args.out:
            out_dir = save_language(lang, target_dir=args.out)
            print(f"\nSaved complete language pack to: {out_dir}")
        if args.print_summary:
            print("\n" + render_markdown_summary(lang))
        return 0

    if args.command == "serve":
        import uvicorn
        from .web.server import app

        print(f"Starting Glossopoeia Web App at http://{args.host}:{args.port}")
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
