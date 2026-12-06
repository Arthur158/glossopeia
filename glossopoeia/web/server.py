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

from ..audio import VOICE_PROFILES, has_espeak_ng, has_kokoro, synthesize_ipa_wav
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


@app.middleware("http")
async def _no_cache_static_ui(request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return response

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
    clause_type: str = "standard"     # "standard" | "possession" | "existential" | "impersonal" | "weather"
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
    recipient_value: str = ""         # 3rd argument for ditransitives (give/tell/show/send)
    oblique_adp: str = ""             # e.g. "in", "on", "with", "to"
    oblique_noun: str = ""
    tense: str = "PRS"
    aspect: str = "PFV"
    mood: str = "IND"
    evidential: str = ""
    voice: str = "ACT"
    modal: str = ""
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
                "phonetic_ipa": inf.get("phonetic_ipa", ""),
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
                "phonetic_ipa": f0.get("phonetic_ipa", ""),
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

    # Specialized Clause Modes: Predicative Possession ("have"), Existential ("there is"), Impersonal ("one V"), Weather ("it rains")
    if req.clause_type == "possession":
        theme_np = obj if isinstance(obj, dict) else {"noun": "sword", "definite": False}
        strat = lang.syntax.resolved_config.predicative_possession
        return lang.realizer.realize_existential_or_possession(
            theme=theme_np, possessor=subj, location=obl, tense=req.tense,
            negated=req.negated, question=req.question,
            english=f"{req.subject_value} {'does not have' if req.negated else 'has'} {theme_np['noun']} [{strat}]",
            category=f"Predicative Possession ({strat})",
        )
    if req.clause_type == "existential":
        theme_np = obj if isinstance(obj, dict) else (subj if isinstance(subj, dict) else {"noun": "wolf", "definite": False})
        return lang.realizer.realize_existential_or_possession(
            theme=theme_np, possessor=None, location=obl, tense=req.tense,
            negated=req.negated, question=req.question,
            english=f"There {'is not' if req.negated else 'is'} a {theme_np['noun']}" + (f" {req.oblique_adp} the {req.oblique_noun}" if obl else ""),
            category="Existential Clause",
        )
    if req.clause_type == "weather":
        wx_v = req.verb.strip().lower() if req.verb.strip().lower() in ("rain", "snow") else "rain"
        return lang.realizer.realize_impersonal(
            verb=wx_v, mode="weather", oblique=obl, tense=req.tense,
            negated=req.negated, question=req.question,
            english=f"It {'does not ' if req.negated else ''}{wx_v}s" + (f" {req.oblique_adp} the {req.oblique_noun}" if obl else ""),
            category="Weather Impersonal",
        )
    if req.clause_type == "impersonal":
        return lang.realizer.realize_impersonal(
            verb=req.verb.strip().lower(), mode="human_one", obj=obj, oblique=obl,
            tense=req.tense, negated=req.negated, question=req.question,
            english=f"One {'does not ' if req.negated else ''}{req.verb}s" + (f" the {req.object_value}" if obj else ""),
            category="Impersonal ('One' / Middle)",
        )

    recip: Any = None
    if req.recipient_value.strip():
        rv = req.recipient_value.strip()
        recip = rv if rv in ("1SG", "2SG", "3SG", "3SG.M", "3SG.F", "3SG.N", "1PL", "2PL", "3PL") else {"noun": rv.lower(), "definite": True}

    # Build readable English gloss preview honoring Valency-Changing voice!
    s_lbl = req.subject_value if req.subject_type == "pronoun" else f"{'the ' if req.subject_def else ''}{req.subject_adj + ' ' if req.subject_adj else ''}{req.subject_value}{'(PL)' if req.subject_num=='PL' else ''}"
    o_lbl = f"{'the ' if req.object_def else ''}{req.object_adj + ' ' if req.object_adj else ''}{req.object_value}" if req.object_value.strip() else ""
    neg_tag = "not " if req.negated else ""
    q_tag = "[Q] " if req.question else ""
    v_tag = f"{req.verb}[{req.tense}/{req.voice}]"
    if req.voice == "CAUS" and o_lbl:
        eng_str = f"{q_tag}{s_lbl} {neg_tag}causes {o_lbl} to {req.verb} [{req.tense}/CAUS]"
    elif req.voice == "APPL":
        appl_tgt = f"the {req.oblique_noun}" if (not o_lbl and obl) else (o_lbl or "something")
        eng_str = f"{q_tag}{s_lbl} {neg_tag}{req.verb}-for {appl_tgt} [{req.tense}/APPL]"
    elif req.voice == "PASS" and o_lbl:
        eng_str = f"{q_tag}{o_lbl} is {neg_tag}{req.verb}-PASS by {s_lbl} [{req.tense}]"
    elif req.voice == "ANTIP":
        eng_str = f"{q_tag}{s_lbl}(ABS) {neg_tag}{req.verb}-ANTIP {('at/with ' + o_lbl) if o_lbl else ''} [{req.tense}]".strip()
    elif req.voice == "RECP":
        eng_str = f"{q_tag}{s_lbl} {neg_tag}{req.verb} each other [{req.tense}/RECP]"
    elif req.voice == "ANTICAUS":
        eng_str = f"{q_tag}{o_lbl or s_lbl} {neg_tag}{req.verb} by itself [{req.tense}/ANTICAUS]"
    elif req.voice == "REFL":
        eng_str = f"{q_tag}{s_lbl} {neg_tag}{req.verb} oneself [{req.tense}/REFL]"
    else:
        eng_parts = [p for p in (q_tag.strip(), s_lbl, neg_tag.strip(), v_tag, o_lbl, f"{req.oblique_adp} the {req.oblique_noun}" if obl else "", req.adverb.strip()) if p]
        eng_str = " ".join(eng_parts)

    res = lang.realizer.realize_clause(
        verb=req.verb.strip().lower(),
        subject=subj,
        obj=obj,
        recipient=recip,
        oblique=obl,
        tense=req.tense,
        aspect=req.aspect,
        mood=req.mood,
        evidential=req.evidential,
        voice=req.voice,
        modal=req.modal,
        negated=req.negated,
        question=req.question,
        adverb=req.adverb.strip().lower() or None,
        english=eng_str,
        category=f"Custom Sentence ({req.voice})",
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


# ---------------------------------------------------------------------------
# Side-by-Side Language Comparison API (Family Sisters, Proto vs Daughter, or Any 2 Languages)
# ---------------------------------------------------------------------------

class CompareSourceSpec(BaseModel):
    kind: str = "active"          # "family_node" | "active" | "saved"
    id: str = ""
    family_id: str = ""


class CompareRequest(BaseModel):
    source_a: CompareSourceSpec
    source_b: CompareSourceSpec
    query: str = ""
    passage: str = ""


class CompareTranslateRequest(BaseModel):
    source_a: CompareSourceSpec
    source_b: CompareSourceSpec
    text: str


class CompareLexiconRequest(BaseModel):
    source_a: CompareSourceSpec
    source_b: CompareSourceSpec
    q: str = ""
    limit: int = 50


_COMPARE_CORE_GLOSSES = [
    "sun", "moon", "star", "water", "fire", "wind", "earth", "stone",
    "mountain", "river", "forest", "tree", "blood", "heart", "hand", "eye",
    "person", "king", "queen", "child", "friend", "wolf", "deer", "bird",
    "sword", "house", "tower", "gate", "night", "day", "shadow", "truth",
    "peace", "see", "hear", "speak", "eat", "give", "walk", "run",
    "build", "die", "kill", "teach", "show", "white", "black", "cold",
    "warm", "one", "two", "three",
]


def _resolve_compare_source(spec: CompareSourceSpec) -> tuple[GeneratedLanguage, dict[str, Any]]:
    if spec.kind == "family_node":
        fam = _get_family(spec.family_id)
        nd = fam.nodes.get(spec.id)
        if not nd:
            raise HTTPException(status_code=404, detail=f"Family node '{spec.id}' not found.")
        return nd.language, {
            "source_kind": "family_node",
            "family_id": fam.family_id,
            "family_name": fam.family_name,
            "node_id": nd.node_id,
            "parent_id": nd.parent_id,
            "branch_label": nd.chronicle["branch_label"] if nd.chronicle else "Proto-Language",
            "total_centuries": nd.total_centuries,
            "chronicle": nd.chronicle,
        }
    if spec.kind == "saved":
        try:
            lang = load_saved_language(spec.id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Saved language '{spec.id}' not found.") from exc
        _cache_lang(lang)
        return lang, {
            "source_kind": "saved",
            "saved_slug": spec.id,
            "branch_label": f"Saved ({spec.id})",
            "total_centuries": 0,
            "chronicle": None,
        }
    lang = _get_lang(spec.id)
    return lang, {
        "source_kind": "active",
        "lang_id": spec.id,
        "branch_label": "Active Workbench",
        "total_centuries": 0,
        "chronicle": None,
    }


def _build_compare_lexicon_rows(
    lang_a: GeneratedLanguage,
    lang_b: GeneratedLanguage,
    same_family: bool,
    query: str = "",
    limit: int = 50,
) -> tuple[list[dict[str, Any]], float]:
    q = query.strip().lower()
    if q:
        cids: list[str] = []
        seen: set[str] = set()
        for lex_a in lang_a.lexicon.entries:
            lex_b = lang_b.lexicon.by_id.get(lex_a.id)
            if not lex_b:
                continue
            if (
                q in lex_a.gloss.lower()
                or q in lex_a.ortho.lower()
                or q in lex_b.ortho.lower()
                or q in lex_a.definition.lower()
            ):
                if lex_a.id not in seen:
                    seen.add(lex_a.id)
                    cids.append(lex_a.id)
                if len(cids) >= limit:
                    break
    else:
        cids = [g for g in _COMPARE_CORE_GLOSSES if g in lang_a.lexicon.by_id and g in lang_b.lexicon.by_id][:limit]

    rows: list[dict[str, Any]] = []
    cog_hits = 0
    for cid in cids:
        la = lang_a.lexicon.by_id.get(cid)
        lb = lang_b.lexicon.by_id.get(cid)
        if not la or not lb:
            continue
        same_form = la.ortho == lb.ortho
        if same_form:
            status = "identical"
            cog_hits += 1
        elif same_family:
            # Check evolutionary relation tags from Layer 6 diachronics
            if lb.relation == "lexical_replacement" or la.relation == "lexical_replacement":
                status = "replaced"
            elif lb.relation == "semantic_shift" or la.relation == "semantic_shift":
                status = "semantic_shift"
            else:
                status = "cognate"
                cog_hits += 1
        else:
            status = "different"
        rows.append({
            "id": cid,
            "gloss": la.gloss,
            "pos": la.pos,
            "same_form": same_form,
            "status": status,
            "a": {
                "ortho": la.ortho,
                "ipa": la.ipa,
                "phonetic_ipa": la.phonetic_ipa or f"[{la.ipa.strip('/')}]",
                "origin": la.origin,
                "relation": la.relation,
                "segmented": la.segmented or la.ortho,
                "morpheme_gloss": la.morpheme_gloss or la.gloss,
            },
            "b": {
                "ortho": lb.ortho,
                "ipa": lb.ipa,
                "phonetic_ipa": lb.phonetic_ipa or f"[{lb.ipa.strip('/')}]",
                "origin": lb.origin,
                "relation": lb.relation,
                "segmented": lb.segmented or lb.ortho,
                "morpheme_gloss": lb.morpheme_gloss or lb.gloss,
            },
        })

    cog_pct = round(100.0 * cog_hits / max(1, len(rows)), 1) if rows else 0.0
    return rows, cog_pct


def _build_aligned_decl_conj(lang_a: GeneratedLanguage, lang_b: GeneratedLanguage) -> dict[str, Any]:
    """Build side-by-side paradigms on the EXACT same core noun & verb across both languages."""
    noun_gloss = next(
        (g for g in ("wolf", "star", "king", "water", "sword", "mountain") if g in lang_a.lexicon.by_id and g in lang_b.lexicon.by_id),
        "star",
    )
    verb_gloss = next(
        (g for g in ("speak", "see", "walk", "give", "build") if g in lang_a.lexicon.by_id and g in lang_b.lexicon.by_id),
        "speak",
    )

    def _decl_for(lang: GeneratedLanguage, gloss: str) -> dict[str, Any]:
        lx = lang.lexicon.by_id.get(gloss) or next((x for x in lang.lexicon.entries if x.pos == "N"), lang.lexicon.entries[0])
        m = lang.morphology
        cases = m.cases or ["BASE"]
        nums = m.numbers
        rows = []
        for cs in cases:
            cells = {}
            for num in nums:
                inf = m.inflect_noun(
                    lx.syllables, lx.gloss, case=(cs if m.cases else "NOM"),
                    number=num, definite=False, decl_class=lx.decl_class, gender=lx.gender,
                )
                cells[num] = {
                    "ortho": inf["ortho"],
                    "ipa": inf["ipa"],
                    "phonetic_ipa": inf.get("phonetic_ipa", ""),
                    "seg": inf["segmented"],
                }
            rows.append({"case": cs, "forms": cells})
        return {
            "gloss": lx.gloss,
            "stem_ortho": lx.ortho,
            "stem_ipa": lx.ipa,
            "stem_phonetic": lx.phonetic_ipa,
            "gender": lx.gender,
            "numbers": nums,
            "rows": rows,
        }

    def _conj_for(lang: GeneratedLanguage, gloss: str) -> dict[str, Any]:
        lx = lang.lexicon.by_id.get(gloss) or next((x for x in lang.lexicon.entries if x.pos == "V"), lang.lexicon.entries[0])
        m = lang.morphology
        tenses = m.tenses or ["BASE"]
        rows = []
        for prs in m.persons:
            cells = {}
            for tn in tenses:
                inf = m.inflect_verb(
                    lx.syllables, lx.gloss, subject=prs,
                    tense=(tn if m.tenses else "PRS"),
                    aspect=(m.aspects[0] if m.aspects else ""),
                    mood="IND", conj_class=lx.conj_class,
                )
                cells[tn] = {
                    "ortho": inf["ortho"],
                    "ipa": inf["ipa"],
                    "phonetic_ipa": inf.get("phonetic_ipa", ""),
                    "seg": inf["segmented"],
                }
            rows.append({"person": prs, "forms": cells})
        return {
            "gloss": lx.gloss,
            "stem_ortho": lx.ortho,
            "stem_ipa": lx.ipa,
            "stem_phonetic": lx.phonetic_ipa,
            "tenses": tenses,
            "rows": rows,
        }

    return {
        "noun_gloss": noun_gloss,
        "verb_gloss": verb_gloss,
        "noun_a": _decl_for(lang_a, noun_gloss),
        "noun_b": _decl_for(lang_b, noun_gloss),
        "verb_a": _conj_for(lang_a, verb_gloss),
        "verb_b": _conj_for(lang_b, verb_gloss),
        "pronouns_a": lang_a.paradigms.get("pronouns", {}),
        "pronouns_b": lang_b.paradigms.get("pronouns", {}),
    }


@app.post("/api/compare")
def api_compare_languages(req: CompareRequest) -> dict[str, Any]:
    lang_a, meta_a = _resolve_compare_source(req.source_a)
    lang_b, meta_b = _resolve_compare_source(req.source_b)

    sum_a = lang_a.to_summary_dict()
    sum_b = lang_b.to_summary_dict()
    same_family = bool(
        meta_a.get("source_kind") == "family_node"
        and meta_b.get("source_kind") == "family_node"
        and meta_a.get("family_id") == meta_b.get("family_id")
    )

    # 1. Family Divergence Path (when comparing 2 nodes in the same phylogenetic tree!)
    family_relation: dict[str, Any] | None = None
    if same_family:
        fam = _get_family(meta_a["family_id"])
        na_id, nb_id = meta_a["node_id"], meta_b["node_id"]

        def _ancestors(nid: str) -> list[str]:
            chain = []
            cur = nid
            while cur and cur in fam.nodes:
                chain.append(cur)
                cur = fam.nodes[cur].parent_id or ""
            return chain

        anc_a = _ancestors(na_id)
        anc_b = _ancestors(nb_id)
        lca = next((x for x in anc_a if x in anc_b), fam.root_node_id)

        def _branch_chronicles(nid: str, stop_id: str) -> tuple[list[dict[str, Any]], list[str]]:
            laws: list[dict[str, Any]] = []
            g_changes: list[str] = []
            cur = nid
            steps = []
            while cur and cur != stop_id and cur in fam.nodes:
                steps.append(fam.nodes[cur])
                cur = fam.nodes[cur].parent_id or ""
            for nd in reversed(steps):
                if nd.chronicle:
                    laws.extend(nd.chronicle.get("sound_changes", []))
                    g_changes.extend(nd.chronicle.get("grammar_changes", []))
            return laws, g_changes

        laws_a, gram_a = _branch_chronicles(na_id, lca)
        laws_b, gram_b = _branch_chronicles(nb_id, lca)
        if na_id == nb_id:
            rel_kind = "same_node"
        elif na_id in anc_b:
            rel_kind = "ancestor_to_descendant"
        elif nb_id in anc_a:
            rel_kind = "descendant_to_ancestor"
        else:
            rel_kind = "sister_branches"

        lca_node = fam.nodes.get(lca)
        lca_cent = lca_node.total_centuries if lca_node else 0
        family_relation = {
            "family_name": fam.family_name,
            "relation": rel_kind,
            "lca_name": lca_node.language.name if lca_node else "Proto",
            "lca_centuries": lca_cent,
            "centuries_a": meta_a["total_centuries"],
            "centuries_b": meta_b["total_centuries"],
            "total_divergence_centuries": (meta_a["total_centuries"] - lca_cent) + (meta_b["total_centuries"] - lca_cent),
            "laws_a": laws_a,
            "laws_b": laws_b,
            "grammar_changes_a": gram_a,
            "grammar_changes_b": gram_b,
        }

    # 2. Phoneme Inventory Diff (Shared vs Only-A vs Only-B)
    ca_map = {c["ipa"]: c for c in sum_a["phonology"]["consonants"]}
    cb_map = {c["ipa"]: c for c in sum_b["phonology"]["consonants"]}
    va_map = {v["ipa"]: v for v in sum_a["phonology"]["vowels"]}
    vb_map = {v["ipa"]: v for v in sum_b["phonology"]["vowels"]}

    phoneme_diff = {
        "consonants_shared": [ca_map[k] for k in ca_map if k in cb_map],
        "consonants_only_a": [ca_map[k] for k in ca_map if k not in cb_map],
        "consonants_only_b": [cb_map[k] for k in cb_map if k not in ca_map],
        "vowels_shared": [va_map[k] for k in va_map if k in vb_map],
        "vowels_only_a": [va_map[k] for k in va_map if k not in vb_map],
        "vowels_only_b": [vb_map[k] for k in vb_map if k not in va_map],
    }

    # 3. Structured Typology & Grammar Diff Table
    pa, pb = sum_a["phonology"], sum_b["phonology"]
    pta, ptb = sum_a["phonotactics"], sum_b["phonotactics"]
    ma, mb = sum_a["morphology"], sum_b["morphology"]
    sa, sb = sum_a["syntax"], sum_b["syntax"]

    def _diff_row(section: str, label: str, va: Any, vb: Any) -> dict[str, Any]:
        sa_v = ", ".join(str(x) for x in va) if isinstance(va, list) else str(va)
        sb_v = ", ".join(str(x) for x in vb) if isinstance(vb, list) else str(vb)
        return {"section": section, "label": label, "a": sa_v or "none", "b": sb_v or "none", "changed": sa_v != sb_v}

    grammar_diff = [
        _diff_row("Phonology", "Inventory Size", f"{pa['consonant_count']}C / {pa['vowel_quality_count']}V", f"{pb['consonant_count']}C / {pb['vowel_quality_count']}V"),
        _diff_row("Phonology", "Orthography Style", pa["orthography_style"], pb["orthography_style"]),
        _diff_row("Phonotactics", "Syllable Complexity", f"{pta['syllable_complexity']} ({pta['bits_per_syllable']} b/syl)", f"{ptb['syllable_complexity']} ({ptb['bits_per_syllable']} b/syl)"),
        _diff_row("Phonotactics", "Onset Clusters / Codas", f"{pta['onset_clusters']} · {pta['coda_restriction']}", f"{ptb['onset_clusters']} · {ptb['coda_restriction']}"),
        _diff_row("Phonotactics", "Stress & Tone", f"{pta['stress']} · tone: {pta['tone']}", f"{ptb['stress']} · tone: {ptb['tone']}"),
        _diff_row("Phonotactics", "Vowel Harmony", pta["vowel_harmony"], ptb["vowel_harmony"]),
        _diff_row("Phonotactics", "Surface Allophony", [r["name"] for r in pta.get("allophonic_rules", [])] or "none", [r["name"] for r in ptb.get("allophonic_rules", [])] or "none"),
        _diff_row("Phonotactics", "Positional Asymmetry", pta.get("positional_asymmetry", "moderate"), ptb.get("positional_asymmetry", "moderate")),
        _diff_row("Morphology", "Morphological Type", f"{ma['morph_type']} ({ma['affix_position']})", f"{mb['morph_type']} ({mb['affix_position']})"),
        _diff_row("Morphology", "Inflection Strategy", f"{ma['inflection_strategy']} ({int(round(ma.get('stem_modification_rate', 0)*100))}%)", f"{mb['inflection_strategy']} ({int(round(mb.get('stem_modification_rate', 0)*100))}%)"),
        _diff_row("Morphology", "Stem Mutations", ma.get("stem_mutations", []) or "none", mb.get("stem_mutations", []) or "none"),
        _diff_row("Morphology", "Alignment", ma["alignment"], mb["alignment"]),
        _diff_row("Morphology", "Cases", f"{ma['case_count']}: {', '.join(c['code'] for c in ma['cases']) or 'none'}", f"{mb['case_count']}: {', '.join(c['code'] for c in mb['cases']) or 'none'}"),
        _diff_row("Morphology", "Number & Gender", f"{', '.join(ma['numbers'])} · {', '.join(ma['genders']) or 'none'}", f"{', '.join(mb['numbers'])} · {', '.join(mb['genders']) or 'none'}"),
        _diff_row("Morphology", "Definiteness & Concord", f"{ma['definiteness']} ({ma.get('article_agreement', 'invariant')})", f"{mb['definiteness']} ({mb.get('article_agreement', 'invariant')})"),
        _diff_row("Morphology", "Verb Agreement", f"{ma['verb_agreement']} · gender: {ma.get('verb_gender_agreement', 'none')}", f"{mb['verb_agreement']} · gender: {mb.get('verb_gender_agreement', 'none')}"),
        _diff_row("Morphology", "Tense & Aspect", f"{', '.join(ma['tenses']) or 'tenseless'} · {', '.join(ma['aspects']) or 'none'}", f"{', '.join(mb['tenses']) or 'tenseless'} · {', '.join(mb['aspects']) or 'none'}"),
        _diff_row("Morphology", "Valency / Voice", f"{', '.join(ma['voices'])} ({ma.get('valency_orientation', '')})", f"{', '.join(mb['voices'])} ({mb.get('valency_orientation', '')})"),
        _diff_row("Syntax", "Word Order & V2", f"{sa['word_order']} ({sa.get('word_order_variation', 'none')})", f"{sb['word_order']} ({sb.get('word_order_variation', 'none')})"),
        _diff_row("Syntax", "Clause Template", sa["clause_template"], sb["clause_template"]),
        _diff_row("Syntax", "NP Template", sa["np_template"], sb["np_template"]),
        _diff_row("Syntax", "Auxiliaries & Brace", f"{sa.get('periphrastic_auxiliaries', 'none')} ({sa['auxiliary_order']})", f"{sb.get('periphrastic_auxiliaries', 'none')} ({sb['auxiliary_order']})"),
        _diff_row("Syntax", "Ditransitives (105A)", sa.get("ditransitive_alignment", "indirective_dative"), sb.get("ditransitive_alignment", "indirective_dative")),
        _diff_row("Syntax", "Predicative 'Have' (117A)", sa.get("predicative_possession", "have_verb"), sb.get("predicative_possession", "have_verb")),
        _diff_row("Syntax", "DOM (Object Marking)", f"{sa.get('differential_object_marking', 'none')}" + (f" ({sa['dom_marker']})" if sa.get("dom_marker") else ""), f"{sb.get('differential_object_marking', 'none')}" + (f" ({sb['dom_marker']})" if sb.get("dom_marker") else "")),
        _diff_row("Syntax", "Quirky Dative Subjects", str(bool(sa.get("quirky_dative_subjects", False))), str(bool(sb.get("quirky_dative_subjects", False)))),
        _diff_row("Syntax", "Numeral Classifiers (55A)", sa.get("numeral_classifiers", "none"), sb.get("numeral_classifiers", "none")),
        _diff_row("Syntax", "Negation & Question", f"{sa['negation_strategy']} ({sa['negation_form']}) · {sa['polar_question']}", f"{sb['negation_strategy']} ({sb['negation_form']}) · {sb['polar_question']}"),
        _diff_row("Syntax", "Subordination & Comp.", f"{sa.get('subordination_strategy', '')} · {sa.get('comparative_strategy', '')}", f"{sb.get('subordination_strategy', '')} · {sb.get('comparative_strategy', '')}"),
        _diff_row("Semantics", "Metaphor Profile", sum_a["lexicon_analytics"].get("metaphor_profile", ""), sum_b["lexicon_analytics"].get("metaphor_profile", "")),
    ]

    # 4. Aligned Parallel Sentences (match showcase sentences by exact English text + translate fallback!)
    b_by_eng = {ex["english"]: ex for ex in lang_b.examples}
    aligned_examples: list[dict[str, Any]] = []
    seen_eng: set[str] = set()
    for ex_a in lang_a.examples:
        eng = ex_a["english"]
        if eng in seen_eng:
            continue
        seen_eng.add(eng)
        ex_b = b_by_eng.get(eng)
        if not ex_b:
            tr_b = translate_passage(lang_b, eng)
            ex_b = tr_b["sentences"][0] if tr_b.get("sentences") else None
        if ex_b:
            aligned_examples.append({
                "category": ex_a["category"],
                "english": eng,
                "a": {
                    "ortho": ex_a["ortho"],
                    "ipa": ex_a["ipa"],
                    "phonetic_ipa": ex_a.get("phonetic_ipa", ""),
                    "segmented": ex_a.get("segmented", ""),
                    "gloss": ex_a.get("gloss", ""),
                },
                "b": {
                    "ortho": ex_b["ortho"],
                    "ipa": ex_b["ipa"],
                    "phonetic_ipa": ex_b.get("phonetic_ipa", ""),
                    "segmented": ex_b.get("segmented", ""),
                    "gloss": ex_b.get("gloss", ""),
                },
            })

    # 5. Core Vocabulary / Cognate Comparison + Aligned Paradigms
    lex_rows, cog_pct = _build_compare_lexicon_rows(lang_a, lang_b, same_family=same_family, query=req.query, limit=50)
    aligned_paradigms = _build_aligned_decl_conj(lang_a, lang_b)

    # 6. Optional Parallel Passage Translation
    translated_passage = None
    if req.passage.strip():
        ta = translate_passage(lang_a, req.passage)
        tb = translate_passage(lang_b, req.passage)
        translated_passage = {
            "a": ta,
            "b": tb,
            "pairs": [
                {"english": sa_s["english"], "a": sa_s, "b": sb_s}
                for sa_s, sb_s in zip(ta.get("sentences", []), tb.get("sentences", []))
            ],
        }

    return {
        "same_family": same_family,
        "family_relation": family_relation,
        "cognate_overlap_pct": cog_pct,
        "a": {
            "meta": meta_a,
            "name": lang_a.name,
            "endonym_ipa": lang_a.endonym_ipa,
            "endonym_phonetic": lang_a.endonym_phonetic or f"[{lang_a.endonym_ipa.strip('/')}]",
            "badges": lang_a.typological_badges(),
            "phonology": pa,
            "phonotactics": pta,
            "morphology": ma,
            "syntax": sa,
            "lexicon_analytics": sum_a["lexicon_analytics"],
        },
        "b": {
            "meta": meta_b,
            "name": lang_b.name,
            "endonym_ipa": lang_b.endonym_ipa,
            "endonym_phonetic": lang_b.endonym_phonetic or f"[{lang_b.endonym_ipa.strip('/')}]",
            "badges": lang_b.typological_badges(),
            "phonology": pb,
            "phonotactics": ptb,
            "morphology": mb,
            "syntax": sb,
            "lexicon_analytics": sum_b["lexicon_analytics"],
        },
        "phoneme_diff": phoneme_diff,
        "grammar_diff": grammar_diff,
        "aligned_examples": aligned_examples,
        "lexicon_rows": lex_rows,
        "aligned_paradigms": aligned_paradigms,
        "translated_passage": translated_passage,
    }


@app.post("/api/compare/translate")
def api_compare_translate(req: CompareTranslateRequest) -> dict[str, Any]:
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Please enter text to translate.")
    lang_a, _ = _resolve_compare_source(req.source_a)
    lang_b, _ = _resolve_compare_source(req.source_b)
    ta = translate_passage(lang_a, req.text)
    tb = translate_passage(lang_b, req.text)
    return {
        "name_a": lang_a.name,
        "name_b": lang_b.name,
        "a": ta,
        "b": tb,
        "pairs": [
            {"english": sa_s["english"], "a": sa_s, "b": sb_s}
            for sa_s, sb_s in zip(ta.get("sentences", []), tb.get("sentences", []))
        ],
    }


@app.post("/api/compare/lexicon")
def api_compare_lexicon(req: CompareLexiconRequest) -> dict[str, Any]:
    lang_a, meta_a = _resolve_compare_source(req.source_a)
    lang_b, meta_b = _resolve_compare_source(req.source_b)
    same_family = bool(
        meta_a.get("source_kind") == "family_node"
        and meta_b.get("source_kind") == "family_node"
        and meta_a.get("family_id") == meta_b.get("family_id")
    )
    rows, cog_pct = _build_compare_lexicon_rows(lang_a, lang_b, same_family=same_family, query=req.q, limit=min(150, max(10, req.limit)))
    return {"rows": rows, "cognate_overlap_pct": cog_pct, "same_family": same_family}


# ---------------------------------------------------------------------------
# Playable IPA Pronunciation Endpoints (Kokoro-82M Neural + eSpeak-NG Fallback)
# ---------------------------------------------------------------------------

class IPASpeakRequest(BaseModel):
    ipa: str
    voice: str = "neural_elvish_f"
    rate: int = 145
    pitch: int = 50


@app.get("/api/ipa/voices")
def api_ipa_voices() -> dict[str, Any]:
    engine = "kokoro-82m" if has_kokoro() else ("espeak-ng" if has_espeak_ng() else "formant_fallback")
    return {
        "engine": engine,
        "voices": [
            {"id": k, "label": v["label"]}
            for k, v in VOICE_PROFILES.items()
        ],
    }


@app.get("/api/ipa/speak")
def api_ipa_speak_get(
    ipa: str = Query(..., min_length=1, max_length=1500),
    voice: str = Query("neural_elvish_f"),
    rate: int = Query(145, ge=80, le=260),
    pitch: int = Query(50, ge=10, le=95),
) -> Response:
    wav_bytes, engine = synthesize_ipa_wav(ipa, voice=voice, rate=rate, pitch=pitch)
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "Cache-Control": "public, max-age=3600",
            "X-Glossopoeia-Synth": engine,
        },
    )


@app.post("/api/ipa/speak")
def api_ipa_speak_post(req: IPASpeakRequest) -> Response:
    if not req.ipa.strip():
        raise HTTPException(status_code=400, detail="IPA string cannot be empty.")
    wav_bytes, engine = synthesize_ipa_wav(
        req.ipa,
        voice=req.voice,
        rate=max(80, min(260, int(req.rate))),
        pitch=max(10, min(95, int(req.pitch))),
    )
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "Cache-Control": "public, max-age=3600",
            "X-Glossopoeia-Synth": engine,
        },
    )
