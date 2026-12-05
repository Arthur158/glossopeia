"""FastAPI backend powering the Glossopoeia interactive HTML configurator, dictionary, composer, and saver."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import OrderedDict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..config import PRESETS, LanguageConfig
from ..data_loader import SAVED_DIR
from ..diachronics import PROFILE_SOUND_CHAINS, SOUND_CHANGE_LIBRARY, EvolutionConfig
from ..exporter import (
    build_zip_bundle,
    list_saved_languages,
    load_saved_language,
    render_dictionary_csv,
    render_markdown_summary,
    save_language,
)
from ..family_tree import (
    SAVED_FAMILIES_DIR,
    LanguageFamily,
    list_saved_families,
    load_saved_family,
    render_cognates_csv,
    render_family_chronicle_markdown,
    save_family,
)
from ..generator import GeneratedLanguage, _slugify, generate_language
from ..translator import SAMPLE_PASSAGES, translate_passage

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Glossopoeia — Natural Language Generator", version="1.1.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory LRU caches of recently generated languages & active phylogenetic families
_LANG_CACHE: OrderedDict[str, GeneratedLanguage] = OrderedDict()
_MAX_CACHE = 24
_FAMILY_CACHE: OrderedDict[str, LanguageFamily] = OrderedDict()
_MAX_FAMILIES = 10


def _cache_lang(lang: GeneratedLanguage) -> str:
    key = hashlib.sha256(f"{lang.slug}:{lang.resolved_config.to_json()}".encode("utf-8")).hexdigest()[:16]
    _LANG_CACHE[key] = lang
    _LANG_CACHE.move_to_end(key)
    while len(_LANG_CACHE) > _MAX_CACHE:
        _LANG_CACHE.popitem(last=False)
    return key


def _get_lang(lang_id: str) -> GeneratedLanguage:
    lang = _LANG_CACHE.get(lang_id)
    if not lang:
        raise HTTPException(status_code=404, detail="Language session expired or not found; please regenerate.")
    _LANG_CACHE.move_to_end(lang_id)
    return lang


def _cache_family(fam: LanguageFamily) -> str:
    _FAMILY_CACHE[fam.family_id] = fam
    _FAMILY_CACHE.move_to_end(fam.family_id)
    while len(_FAMILY_CACHE) > _MAX_FAMILIES:
        _FAMILY_CACHE.popitem(last=False)
    return fam.family_id


def _get_family(family_id: str) -> LanguageFamily:
    fam = _FAMILY_CACHE.get(family_id)
    if not fam:
        raise HTTPException(status_code=404, detail="Language family session not found; please create or load a family.")
    _FAMILY_CACHE.move_to_end(family_id)
    return fam


class GenerateRequest(BaseModel):
    config: dict[str, Any] | None = None
    yaml_text: str | None = None


class ParseYamlRequest(BaseModel):
    yaml_text: str


class ComposeRequest(BaseModel):
    verb: str = "see"
    subject_type: str = "noun"        # "noun" or "pronoun"
    subject_value: str = "wolf"       # e.g. "wolf" or "1SG"
    subject_adj: str = ""
    subject_num: str = "SG"
    subject_def: bool = True
    subject_possessor: str = ""
    object_value: str = "deer"        # "" for intransitive
    object_adj: str = ""
    object_num: str = "SG"
    object_def: bool = True
    oblique_adp: str = ""             # e.g. "in", "on", "with", "to"
    oblique_noun: str = ""
    tense: str = "PRS"
    aspect: str = "PFV"
    mood: str = "IND"
    evidential: str = ""
    voice: str = "ACT"
    negated: bool = False
    question: bool = False
    adverb: str = ""


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/presets")
def api_presets() -> dict[str, Any]:
    return {
        "presets": {
            k: {"label": v["label"], "description": v["description"], "config": v["config"]}
            for k, v in PRESETS.items()
        }
    }


@app.post("/api/parse-yaml")
def api_parse_yaml(req: ParseYamlRequest) -> dict[str, Any]:
    try:
        cfg = LanguageConfig.from_yaml(req.yaml_text)
        return {"ok": True, "config": cfg.to_concise_dict()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid YAML configuration: {exc}") from exc


@app.post("/api/generate")
def api_generate(req: GenerateRequest) -> dict[str, Any]:
    try:
        if req.yaml_text:
            cfg = LanguageConfig.from_yaml(req.yaml_text)
        elif req.config is not None:
            cfg = LanguageConfig.model_validate(req.config)
        else:
            cfg = LanguageConfig()
        lang = generate_language(cfg)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Generation error: {exc}") from exc

    lang_id = _cache_lang(lang)
    summary = lang.to_summary_dict()
    summary["lang_id"] = lang_id
    # Provide available domains & quick sample words for UI dropdowns
    domains = sorted({lex.domain for lex in lang.lexicon.entries})
    summary["domains"] = domains
    return summary


@app.get("/api/lang/{lang_id}/dictionary")
def api_dictionary(
    lang_id: str,
    q: str = "",
    pos: str = "",
    origin: str = "",
    domain: str = "",
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=60, ge=10, le=200),
) -> dict[str, Any]:
    lang = _get_lang(lang_id)
    return lang.search_dictionary(q=q, pos=pos, origin=origin, domain=domain, page=page, page_size=page_size)


@app.get("/api/lang/{lang_id}/word/{word_id}")
def api_word_detail(lang_id: str, word_id: str) -> dict[str, Any]:
    lang = _get_lang(lang_id)
    lex = lang.lexicon.by_id.get(word_id)
    if not lex:
        raise HTTPException(status_code=404, detail=f"Word '{word_id}' not found.")

    detail = lex.to_dict()
    detail["family"] = lang.get_family_graph(lex.root_id)

    # Provide live declension or conjugation snippet for this specific word!
    inflections = []
    if lex.pos == "N":
        for cs in (lang.morphology.cases[:6] or ["BASE"]):
            inf = lang.morphology.inflect_noun(
                lex.syllables, lex.gloss, case=(cs if lang.morphology.cases else "NOM"),
                number="SG", decl_class=lex.decl_class, gender=lex.gender,
            )
            pl = lang.morphology.inflect_noun(
                lex.syllables, lex.gloss, case=(cs if lang.morphology.cases else "NOM"),
                number=lang.morphology.numbers[-1], decl_class=lex.decl_class, gender=lex.gender,
            ) if len(lang.morphology.numbers) > 1 else None
            inflections.append({
                "label": cs,
                "sg": inf["ortho"],
                "pl": pl["ortho"] if pl else "",
                "ipa": inf["ipa"],
            })
    elif lex.pos == "V":
        for prs in lang.morphology.persons:
            t0 = lang.morphology.tenses[0] if lang.morphology.tenses else "PRS"
            t1 = lang.morphology.tenses[1] if len(lang.morphology.tenses) > 1 else ""
            f0 = lang.morphology.inflect_verb(lex.syllables, lex.gloss, subject=prs, tense=t0, conj_class=lex.conj_class)
            f1 = lang.morphology.inflect_verb(lex.syllables, lex.gloss, subject=prs, tense=t1, conj_class=lex.conj_class) if t1 else None
            inflections.append({
                "label": prs,
                "sg": f0["ortho"],
                "pl": f1["ortho"] if f1 else "",
                "ipa": f0["ipa"],
            })
    detail["inflections"] = inflections
    return detail


@app.get("/api/lang/{lang_id}/family/{root_id}")
def api_family(lang_id: str, root_id: str) -> dict[str, Any]:
    lang = _get_lang(lang_id)
    fg = lang.get_family_graph(root_id)
    if not fg["nodes"]:
        raise HTTPException(status_code=404, detail=f"Concept '{root_id}' not found.")
    return fg


@app.post("/api/lang/{lang_id}/compose")
def api_compose(lang_id: str, req: ComposeRequest) -> dict[str, Any]:
    lang = _get_lang(lang_id)
    if req.subject_type == "pronoun":
        subj: Any = req.subject_value
    else:
        subj = {
            "noun": req.subject_value.strip().lower(),
            "adjective": req.subject_adj.strip().lower() or None,
            "number": req.subject_num,
            "definite": req.subject_def,
            "possessor_np": req.subject_possessor.strip().lower() or None,
        }

    obj: Any = None
    if req.object_value.strip():
        obj = {
            "noun": req.object_value.strip().lower(),
            "adjective": req.object_adj.strip().lower() or None,
            "number": req.object_num,
            "definite": req.object_def,
        }

    obl = None
    if req.oblique_adp.strip() and req.oblique_noun.strip():
        obl = (req.oblique_adp.strip().lower(), {"noun": req.oblique_noun.strip().lower(), "definite": True})

    # Build readable English gloss preview
    eng_parts = []
    if req.question:
        eng_parts.append("[Q]")
    eng_parts.append(req.subject_value if req.subject_type == "pronoun" else f"{'the ' if req.subject_def else ''}{req.subject_adj + ' ' if req.subject_adj else ''}{req.subject_value}{'(PL)' if req.subject_num=='PL' else ''}")
    if req.negated:
        eng_parts.append("not")
    eng_parts.append(f"{req.verb}[{req.tense}/{req.aspect}/{req.mood}]")
    if req.object_value.strip():
        eng_parts.append(f"{'the ' if req.object_def else ''}{req.object_adj + ' ' if req.object_adj else ''}{req.object_value}")
    if obl:
        eng_parts.append(f"{req.oblique_adp} the {req.oblique_noun}")
    if req.adverb.strip():
        eng_parts.append(req.adverb.strip())

    res = lang.realizer.realize_clause(
        verb=req.verb.strip().lower(),
        subject=subj,
        obj=obj,
        oblique=obl,
        tense=req.tense,
        aspect=req.aspect,
        mood=req.mood,
        evidential=req.evidential,
        voice=req.voice,
        negated=req.negated,
        question=req.question,
        adverb=req.adverb.strip().lower() or None,
        english=" ".join(eng_parts),
        category="Custom Sentence",
    )
    return res


class TranslateRequest(BaseModel):
    text: str


@app.get("/api/sample-passages")
def api_sample_passages() -> dict[str, Any]:
    return {"passages": SAMPLE_PASSAGES}


@app.post("/api/lang/{lang_id}/translate")
def api_translate(lang_id: str, req: TranslateRequest) -> dict[str, Any]:
    lang = _get_lang(lang_id)
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Please enter an English sentence or passage to translate.")
    return translate_passage(lang, req.text)


@app.post("/api/lang/{lang_id}/save")
def api_save(lang_id: str) -> dict[str, Any]:
    lang = _get_lang(lang_id)
    out_dir = save_language(lang)
    return {
        "ok": True,
        "slug": out_dir.name,
        "name": lang.name,
        "path": str(out_dir),
        "saved": list_saved_languages(),
    }


@app.get("/api/saved")
def api_list_saved() -> dict[str, Any]:
    return {"saved": list_saved_languages()}


@app.post("/api/saved/{slug}/load")
def api_load_saved(slug: str) -> dict[str, Any]:
    try:
        lang = load_saved_language(slug)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    lang_id = _cache_lang(lang)
    summary = lang.to_summary_dict()
    summary["lang_id"] = lang_id
    summary["domains"] = sorted({lex.domain for lex in lang.lexicon.entries})
    return summary


@app.delete("/api/saved/{slug}")
def api_delete_saved(slug: str) -> dict[str, Any]:
    safe = "".join(ch for ch in slug if ch.isalnum() or ch in ("-", "_"))
    target = SAVED_DIR / safe
    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=404, detail="Saved language not found.")
    shutil.rmtree(target)
    return {"ok": True, "saved": list_saved_languages()}


@app.get("/api/lang/{lang_id}/export/{fmt}")
def api_export(lang_id: str, fmt: str) -> Response:
    lang = _get_lang(lang_id)
    if fmt == "yaml":
        return PlainTextResponse(
            lang.resolved_config.to_yaml(),
            media_type="text/yaml",
            headers={"Content-Disposition": f'attachment; filename="{lang.slug}.lang.yaml"'},
        )
    if fmt == "markdown":
        return PlainTextResponse(
            render_markdown_summary(lang),
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="{lang.slug}-grammar.md"'},
        )
    if fmt == "csv":
        return PlainTextResponse(
            render_dictionary_csv(lang),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{lang.slug}-dictionary.csv"'},
        )
    if fmt == "json":
        payload = json.dumps([lex.to_dict() for lex in lang.lexicon.entries], ensure_ascii=False, indent=2)
        return Response(
            content=payload,
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{lang.slug}-dictionary.json"'},
        )
    if fmt == "zip":
        data = build_zip_bundle(lang)
        return Response(
            content=data,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{lang.slug}-pack.zip"'},
        )
    raise HTTPException(status_code=400, detail=f"Unknown export format: {fmt}")


# ---------------------------------------------------------------------------
# Layer 6: Diachronic Evolution & Interactive Language Family Tree API
# ---------------------------------------------------------------------------

class CreateFamilyRequest(BaseModel):
    lang_id: str | None = None
    family_name: str = ""


class EvolveBranchRequest(BaseModel):
    parent_node_id: str = "n0"
    evolution_config: dict[str, Any] = {}


class QuickBranchRequest(BaseModel):
    parent_node_id: str = "n0"
    centuries: int = 6


@app.get("/api/sound-changes")
def api_sound_changes() -> dict[str, Any]:
    return {
        "rules": [
            {
                "id": r.id,
                "name": r.name,
                "notation": r.notation,
                "category": r.category,
                "citation": r.citation,
                "description": r.description,
            }
            for r in SOUND_CHANGE_LIBRARY.values()
        ],
        "profiles": PROFILE_SOUND_CHAINS,
    }


@app.post("/api/family/create")
def api_create_family(req: CreateFamilyRequest) -> dict[str, Any]:
    if req.lang_id and req.lang_id in _LANG_CACHE:
        proto = _get_lang(req.lang_id)
    else:
        proto = generate_language(LanguageConfig(seed=42, preset="melodic_elvish"))
    fname = req.family_name.strip() or f"{proto.name}ic"
    fid = _slugify(f"{fname}-{proto.seed}")
    fam = LanguageFamily(fid, fname, proto)
    _cache_family(fam)
    return fam.to_dict()


@app.get("/api/family/{family_id}")
def api_get_family(family_id: str) -> dict[str, Any]:
    fam = _get_family(family_id)
    return fam.to_dict()


@app.post("/api/family/{family_id}/evolve")
def api_evolve_branch(family_id: str, req: EvolveBranchRequest) -> dict[str, Any]:
    fam = _get_family(family_id)
    try:
        ec = EvolutionConfig.model_validate(req.evolution_config)
        new_node = fam.spawn_daughter(req.parent_node_id, ec)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Evolution error: {exc}") from exc
    _cache_lang(new_node.language)
    payload = fam.to_dict()
    payload["new_node_id"] = new_node.node_id
    return payload


@app.post("/api/family/{family_id}/quick-branch")
def api_quick_branch(family_id: str, req: QuickBranchRequest) -> dict[str, Any]:
    """Spawn 3 divergent evolutionary daughter branches off `parent_node_id` in one click."""
    fam = _get_family(family_id)
    base_seed = len(fam.nodes) * 111 + 101
    specs = [
        ("leniting_romance", "Western Leniting", req.centuries, base_seed + 1),
        ("chain_shift_germanic", "Northern Chain-Shift", req.centuries + 1, base_seed + 2),
        ("tonogenetic_asian", "Eastern Tonogenetic", req.centuries + 2, base_seed + 3),
    ]
    new_ids = []
    try:
        for prof, lbl, cent, sd in specs:
            nd = fam.spawn_daughter(
                req.parent_node_id,
                EvolutionConfig(seed=sd, centuries=max(1, min(30, cent)), evolution_profile=prof, branch_label=lbl),  # type: ignore
            )
            _cache_lang(nd.language)
            new_ids.append(nd.node_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    payload = fam.to_dict()
    payload["new_node_ids"] = new_ids
    return payload


@app.delete("/api/family/{family_id}/node/{node_id}")
def api_delete_family_node(family_id: str, node_id: str) -> dict[str, Any]:
    fam = _get_family(family_id)
    try:
        fam.delete_branch(node_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return fam.to_dict()


@app.post("/api/family/{family_id}/node/{node_id}/open")
def api_open_family_node(family_id: str, node_id: str) -> dict[str, Any]:
    """Load any language node from the tree directly into the full 10,000-word workbench!"""
    fam = _get_family(family_id)
    nd = fam.nodes.get(node_id)
    if not nd:
        raise HTTPException(status_code=404, detail=f"Node '{node_id}' not found.")
    lang = nd.language
    lang_id = _cache_lang(lang)
    summary = lang.to_summary_dict()
    summary["lang_id"] = lang_id
    summary["domains"] = sorted({lex.domain for lex in lang.lexicon.entries})
    summary["family_node"] = nd.to_meta_dict()
    return summary


@app.get("/api/family/{family_id}/cognates")
def api_family_cognates(family_id: str, q: str = "", limit: int = Query(default=60, ge=10, le=200)) -> dict[str, Any]:
    fam = _get_family(family_id)
    return fam.get_cognate_table(query=q, limit=limit)


@app.post("/api/family/{family_id}/save")
def api_save_family(family_id: str) -> dict[str, Any]:
    fam = _get_family(family_id)
    out = save_family(fam)
    return {"ok": True, "slug": out.name, "path": str(out), "saved": list_saved_families()}


@app.get("/api/families/saved")
def api_list_saved_families() -> dict[str, Any]:
    return {"saved": list_saved_families()}


@app.post("/api/families/saved/{slug}/load")
def api_load_saved_family(slug: str) -> dict[str, Any]:
    try:
        fam = load_saved_family(slug)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    _cache_family(fam)
    for nd in fam.ordered_nodes():
        _cache_lang(nd.language)
    return fam.to_dict()


@app.delete("/api/families/saved/{slug}")
def api_delete_saved_family(slug: str) -> dict[str, Any]:
    safe = "".join(ch for ch in slug if ch.isalnum() or ch in ("-", "_"))
    target = SAVED_FAMILIES_DIR / safe
    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=404, detail="Saved family not found.")
    shutil.rmtree(target)
    return {"ok": True, "saved": list_saved_families()}


@app.get("/api/family/{family_id}/export/{fmt}")
def api_export_family(family_id: str, fmt: str) -> Response:
    fam = _get_family(family_id)
    if fmt == "chronicle":
        return PlainTextResponse(
            render_family_chronicle_markdown(fam),
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="{fam.family_id}-chronicle.md"'},
        )
    if fmt == "cognates":
        return PlainTextResponse(
            render_cognates_csv(fam),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{fam.family_id}-cognates.csv"'},
        )
    if fmt == "json":
        return Response(
            content=json.dumps(fam.to_blueprint_dict(), ensure_ascii=False, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{fam.family_id}-family.json"'},
        )
    raise HTTPException(status_code=400, detail=f"Unknown export format: {fmt}")
