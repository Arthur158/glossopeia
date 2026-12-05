"""Phylogenetic Language Family Tree Manager, Comparative Cognate Tables & Persistence."""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import LanguageConfig
from .data_loader import PACKAGE_ROOT
from .diachronics import EvolutionConfig, evolve_language
from .generator import GeneratedLanguage, _slugify, generate_language

SAVED_FAMILIES_DIR = PACKAGE_ROOT / "saved_families"

CORE_COGNATE_GLOSSES = [
    "sun", "moon", "star", "water", "fire", "wind", "earth", "stone",
    "mountain", "river", "sea", "sky", "tree", "forest", "blood", "bone",
    "heart", "hand", "eye", "head", "person", "king", "queen", "friend",
    "wolf", "bird", "dragon", "sword", "tower", "gate", "night", "day",
    "shadow", "light", "gold", "song", "word", "truth", "peace", "wisdom",
    "see", "hear", "speak", "sing", "walk", "build", "give", "teach",
    "teacher", "happy", "happiness", "white", "black", "red", "cold", "warm",
    "one", "two", "three", "ten",
]


@dataclass
class FamilyNode:
    node_id: str
    parent_id: str | None
    language: GeneratedLanguage
    centuries_from_parent: int = 0
    total_centuries: int = 0
    evolution_config: EvolutionConfig | None = None
    chronicle: dict[str, Any] | None = None
    children: list[str] = field(default_factory=list)

    def to_meta_dict(self) -> dict[str, Any]:
        sc_short = []
        if self.chronicle:
            sc_short = [r["id"] for r in self.chronicle.get("sound_changes", [])]
        return {
            "node_id": self.node_id,
            "parent_id": self.parent_id,
            "name": self.language.name,
            "endonym_ipa": self.language.endonym_ipa,
            "slug": self.language.slug,
            "centuries_from_parent": self.centuries_from_parent,
            "total_centuries": self.total_centuries,
            "badges": self.language.typological_badges(),
            "children": list(self.children),
            "evolution_profile": self.chronicle["evolution_profile"] if self.chronicle else "proto",
            "branch_label": self.chronicle["branch_label"] if self.chronicle else "Proto-Language",
            "swadesh_retention_pct": self.chronicle["swadesh_cognate_retention_pct"] if self.chronicle else 100.0,
            "overall_retention_pct": self.chronicle["overall_cognate_retention_pct"] if self.chronicle else 100.0,
            "sound_change_ids": sc_short,
            "chronicle": self.chronicle,
            "phonology_summary": {
                "consonants": len(self.language.phonology.consonants),
                "vowels": len(self.language.phonology.vowels),
                "tone": self.language.phonotactics.resolved_config.tone,
                "harmony": self.language.phonotactics.resolved_config.vowel_harmony,
                "coherence": self.language.phonology.metrics["coherence_score"],
            },
            "grammar_summary": {
                "word_order": self.language.syntax.resolved_config.word_order,
                "morph_type": self.language.morphology.resolved_config.morph_type,
                "cases": len(self.language.morphology.cases),
                "alignment": self.language.morphology.resolved_config.alignment,
                "negation": self.language.syntax.resolved_config.negation_strategy,
            },
        }


class LanguageFamily:
    """Interactive phylogenetic tree of a Proto-Language and all evolved daughter/descendant branches."""

    def __init__(self, family_id: str, family_name: str, proto_language: GeneratedLanguage):
        self.family_id = family_id
        self.family_name = family_name
        self.root_node_id = "n0"
        self._counter = 1
        self.nodes: dict[str, FamilyNode] = {
            "n0": FamilyNode(
                node_id="n0",
                parent_id=None,
                language=proto_language,
                centuries_from_parent=0,
                total_centuries=0,
                evolution_config=None,
                chronicle=None,
            )
        }

    def spawn_daughter(
        self,
        parent_node_id: str,
        evo_config: EvolutionConfig | dict[str, Any] | None = None,
        forced_node_id: str | None = None,
    ) -> FamilyNode:
        if parent_node_id not in self.nodes:
            raise KeyError(f"Parent node '{parent_node_id}' not found in family tree.")
        parent_node = self.nodes[parent_node_id]
        ec = (
            EvolutionConfig()
            if evo_config is None
            else (EvolutionConfig.model_validate(evo_config) if isinstance(evo_config, dict) else evo_config.model_copy(deep=True))
        )
        daughter_lang, chronicle = evolve_language(parent_node.language, ec)

        if forced_node_id:
            nid = forced_node_id
            m = re.match(r"n(\d+)$", nid)
            if m:
                self._counter = max(self._counter, int(m.group(1)) + 1)
        else:
            nid = f"n{self._counter}"
            self._counter += 1
        node = FamilyNode(
            node_id=nid,
            parent_id=parent_node_id,
            language=daughter_lang,
            centuries_from_parent=ec.centuries,
            total_centuries=parent_node.total_centuries + ec.centuries,
            evolution_config=EvolutionConfig.model_validate(chronicle["evolution_config"]),
            chronicle=chronicle,
        )
        self.nodes[nid] = node
        parent_node.children.append(nid)
        return node

    def delete_branch(self, node_id: str) -> None:
        """Delete a non-root node and all its descendants cleanly."""
        if node_id == self.root_node_id or node_id not in self.nodes:
            raise ValueError("Cannot delete the root Proto-Language or unknown node.")
        node = self.nodes[node_id]
        if node.parent_id and node.parent_id in self.nodes:
            parent = self.nodes[node.parent_id]
            if node_id in parent.children:
                parent.children.remove(node_id)
        # Recursively remove subtree
        stack = [node_id]
        while stack:
            cur = stack.pop()
            if cur in self.nodes:
                stack.extend(self.nodes[cur].children)
                del self.nodes[cur]

    def ordered_nodes(self) -> list[FamilyNode]:
        """Return nodes in clean pre-order DFS traversal."""
        out: list[FamilyNode] = []

        def dfs(nid: str):
            nd = self.nodes[nid]
            out.append(nd)
            for ch in nd.children:
                dfs(ch)

        dfs(self.root_node_id)
        return out

    def get_cognate_table(self, query: str = "", limit: int = 50) -> dict[str, Any]:
        """Side-by-side comparative cognate table across every language in the tree."""
        nodes = self.ordered_nodes()
        proto = nodes[0].language
        ql = query.strip().lower()

        if ql:
            target_ids = [
                lx.id for lx in proto.lexicon.entries
                if ql in lx.gloss.lower()
                or ql in lx.ortho.lower()
                or any(ql in nd.language.lexicon.by_id[lx.id].ortho.lower() for nd in nodes if lx.id in nd.language.lexicon.by_id)
            ][:limit]
        else:
            target_ids = [g for g in CORE_COGNATE_GLOSSES if g in proto.lexicon.by_id][:limit]

        rows = []
        for cid in target_ids:
            p_lx = proto.lexicon.by_id[cid]
            cells = {}
            for nd in nodes:
                lx = nd.language.lexicon.by_id.get(cid)
                if not lx:
                    continue
                status = "proto" if nd.parent_id is None else getattr(lx, "_cognate_status", "inherited")
                cells[nd.node_id] = {
                    "ortho": lx.ortho,
                    "ipa": lx.ipa,
                    "status": status,
                    "relation": lx.relation,
                }
            rows.append({
                "id": cid,
                "gloss": p_lx.gloss,
                "pos": p_lx.pos,
                "cells": cells,
            })

        return {
            "columns": [{"node_id": nd.node_id, "name": nd.language.name, "year": nd.total_centuries * 100} for nd in nodes],
            "rows": rows,
        }

    def get_parallel_sentences(self) -> dict[str, Any]:
        """Compare the exact same benchmark sentences across Proto-Language and every descendant."""
        nodes = self.ordered_nodes()
        indices = [0, 1, 2, 3, 5, 13, 14, 18]  # Greeting, Wolf/Deer, Builders, Warrior, Negation, Proverb, Fable start/end
        comparisons = []
        proto_ex = nodes[0].language.examples
        for idx in indices:
            if idx >= len(proto_ex):
                continue
            ref = proto_ex[idx]
            versions = []
            for nd in nodes:
                if idx < len(nd.language.examples):
                    ex = nd.language.examples[idx]
                    versions.append({
                        "node_id": nd.node_id,
                        "name": nd.language.name,
                        "year": nd.total_centuries * 100,
                        "ortho": ex["ortho"],
                        "ipa": ex["ipa"],
                        "gloss": ex["gloss"],
                    })
            comparisons.append({
                "category": ref["category"],
                "english": ref["english"],
                "versions": versions,
            })
        return {"comparisons": comparisons}

    def get_pairwise_cognate_matrix(self) -> dict[str, Any]:
        """Compute Swadesh lexicostatistical cognate overlap % between every pair of languages."""
        nodes = self.ordered_nodes()
        proto_ids = [lx.id for lx in nodes[0].language.lexicon.entries[:250]]

        # Determine whether node X retains the proto root for concept c (walk lineage chain)
        retained_from_proto: dict[str, set[str]] = {}
        for nd in nodes:
            if nd.parent_id is None:
                retained_from_proto[nd.node_id] = set(proto_ids)
            else:
                parent_ret = retained_from_proto.get(nd.parent_id, set())
                cur_ret = set()
                for cid in parent_ret:
                    lx = nd.language.lexicon.by_id.get(cid)
                    if lx and getattr(lx, "_cognate_status", "inherited") in ("inherited", "sound_shifted"):
                        cur_ret.add(cid)
                retained_from_proto[nd.node_id] = cur_ret

        # Also track direct parent-child shared innovations for sister vs descendant accuracy
        matrix = []
        for n1 in nodes:
            row = []
            s1 = retained_from_proto[n1.node_id]
            for n2 in nodes:
                if n1.node_id == n2.node_id:
                    row.append(100.0)
                else:
                    s2 = retained_from_proto[n2.node_id]
                    shared = len(s1 & s2)
                    pct = round(100.0 * shared / max(1, len(proto_ids)), 1)
                    row.append(pct)
            matrix.append({"node_id": n1.node_id, "name": n1.language.name, "values": row})

        return {
            "labels": [{"node_id": nd.node_id, "name": nd.language.name, "year": nd.total_centuries * 100} for nd in nodes],
            "matrix": matrix,
        }

    def to_dict(self) -> dict[str, Any]:
        nodes = self.ordered_nodes()
        edges = []
        for nd in nodes:
            if nd.parent_id:
                sc_ids = [r["id"] for r in (nd.chronicle or {}).get("sound_changes", [])]
                edges.append({
                    "source": nd.parent_id,
                    "target": nd.node_id,
                    "centuries": nd.centuries_from_parent,
                    "profile": (nd.chronicle or {}).get("evolution_profile", ""),
                    "label": f"+{nd.centuries_from_parent * 100} yrs · {len(sc_ids)} sound laws",
                    "sound_changes": sc_ids[:4],
                })
        return {
            "family_id": self.family_id,
            "family_name": self.family_name,
            "root_node_id": self.root_node_id,
            "num_languages": len(nodes),
            "nodes": [nd.to_meta_dict() for nd in nodes],
            "edges": edges,
            "cognate_table": self.get_cognate_table(),
            "parallel_sentences": self.get_parallel_sentences(),
            "similarity_matrix": self.get_pairwise_cognate_matrix(),
        }

    def to_blueprint_dict(self) -> dict[str, Any]:
        """Compact reproducible blueprint to save & reload the entire family tree bit-identically."""
        nodes_bp = []
        for nd in self.ordered_nodes():
            if nd.parent_id is None:
                nodes_bp.append({
                    "node_id": nd.node_id,
                    "parent_id": None,
                    "config": nd.language.resolved_config.to_concise_dict(),
                })
            else:
                nodes_bp.append({
                    "node_id": nd.node_id,
                    "parent_id": nd.parent_id,
                    "evolution_config": nd.evolution_config.model_dump() if nd.evolution_config else {},
                })
        return {
            "family_id": self.family_id,
            "family_name": self.family_name,
            "nodes": nodes_bp,
        }

    @classmethod
    def from_blueprint_dict(cls, data: dict[str, Any]) -> "LanguageFamily":
        nodes_bp = data.get("nodes", [])
        if not nodes_bp:
            raise ValueError("Empty family blueprint.")
        root_spec = nodes_bp[0]
        proto_cfg = LanguageConfig.model_validate(root_spec["config"])
        proto_lang = generate_language(proto_cfg)
        fam = cls(data["family_id"], data["family_name"], proto_lang)

        # Replay every branch preserving exact original node IDs
        id_map = {root_spec["node_id"]: fam.root_node_id}
        for spec in nodes_bp[1:]:
            p_id = id_map[spec["parent_id"]]
            ec = EvolutionConfig.model_validate(spec["evolution_config"])
            nd = fam.spawn_daughter(p_id, ec, forced_node_id=spec["node_id"])
            id_map[spec["node_id"]] = nd.node_id
        return fam


def render_family_chronicle_markdown(family: LanguageFamily) -> str:
    """Render a publication-grade Comparative Philology Chronicle for the entire language family."""
    nodes = family.ordered_nodes()
    lines = [
        f"# The {family.family_name} Language Family",
        "",
        f"> **Proto-Language:** {nodes[0].language.name} `{nodes[0].language.endonym_ipa}` · **Total Languages:** {len(nodes)}",
        "",
        "## 1. Phylogenetic Tree & Historical Branches",
        "",
    ]
    for nd in nodes:
        if nd.parent_id is None:
            lines.append(f"### Year 0 — **Proto-{nd.language.name}** `{nd.language.endonym_ipa}` (`{nd.node_id}`)")
            lines.append(f"- **Profile:** {' · '.join(nd.language.typological_badges())}")
            lines.append("")
        else:
            p_name = family.nodes[nd.parent_id].language.name
            ch = nd.chronicle or {}
            lines.append(
                f"### Year +{nd.total_centuries * 100} — **{nd.language.name}** `{nd.language.endonym_ipa}` "
                f"(from *{p_name}*, +{nd.centuries_from_parent * 100} yrs · `{ch.get('evolution_profile')}`)"
            )
            lines.append(f"- **Profile:** {' · '.join(nd.language.typological_badges())}")
            lines.append(
                f"- **Swadesh Core Cognate Retention:** `{ch.get('swadesh_cognate_retention_pct', 100)}%` "
                f"(overall `{ch.get('overall_cognate_retention_pct', 100)}%`)"
            )
            if ch.get("phonemes_gained") or ch.get("phonemes_lost"):
                lines.append(
                    f"- **Phoneme Inventory Shifts:** Gained `{' '.join(ch.get('phonemes_gained', [])) or 'none'}` · "
                    f"Lost `{' '.join(ch.get('phonemes_lost', [])) or 'none'}`"
                )
            lines.append("- **Ordered Sound Laws:**")
            for sc in ch.get("sound_changes", []):
                lines.append(f"  1. **{sc['name']}** (`{sc['notation']}`) — *{sc['words_affected']:,} words affected* ({sc['citation']})")
            if ch.get("grammar_changes"):
                lines.append("- **Grammaticalization & Morphosyntactic Drift:**")
                for gc in ch["grammar_changes"]:
                    lines.append(f"  - {gc}")
            lines.append("")

    # Parallel Sentences
    lines.append("## 2. Parallel Sentence Comparison Across the Family")
    lines.append("")
    par = family.get_parallel_sentences()
    for comp in par["comparisons"]:
        lines.append(f"### {comp['category']}: “{comp['english']}”")
        lines.append("")
        lines.append("| Language | Year | Form | IPA |")
        lines.append("|---|---|---|---|")
        for v in comp["versions"]:
            lines.append(f"| **{v['name']}** | Yr {v['year']} | {v['ortho']} | `{v['ipa']}` |")
        lines.append("")

    # Comparative Cognates
    lines.append("## 3. Comparative Swadesh Cognate Table")
    lines.append("")
    ct = family.get_cognate_table(limit=60)
    cols = ct["columns"]
    lines.append("| English | " + " | ".join(f"{c['name']} (Yr {c['year']})" for c in cols) + " |")
    lines.append("|---|" + "|".join(["---"] * len(cols)) + "|")
    for row in ct["rows"]:
        cells = []
        for c in cols:
            cell = row["cells"].get(c["node_id"])
            if cell:
                tag = "" if cell["status"] in ("proto", "inherited", "sound_shifted") else f" *[{cell['status']}]*"
                cells.append(f"**{cell['ortho']}**{tag}")
            else:
                cells.append("—")
        lines.append(f"| {row['gloss']} | " + " | ".join(cells) + " |")

    return "\n".join(lines) + "\n"


def render_cognates_csv(family: LanguageFamily) -> str:
    nodes = family.ordered_nodes()
    buf = io.StringIO()
    w = csv.writer(buf)
    header = ["rank", "gloss", "pos"]
    for nd in nodes:
        header.extend([f"{nd.language.name}_word", f"{nd.language.name}_ipa", f"{nd.language.name}_status"])
    w.writerow(header)
    for lx in nodes[0].language.lexicon.entries:
        row = [lx.rank, lx.gloss, lx.pos]
        for nd in nodes:
            dl = nd.language.lexicon.by_id.get(lx.id)
            if dl:
                st = "proto" if nd.parent_id is None else getattr(dl, "_cognate_status", "inherited")
                row.extend([dl.ortho, dl.ipa, st])
            else:
                row.extend(["", "", ""])
        w.writerow(row)
    return buf.getvalue()


def save_family(family: LanguageFamily, base_dir: Path | None = None) -> Path:
    root = base_dir or SAVED_FAMILIES_DIR
    root.mkdir(parents=True, exist_ok=True)
    slug = _slugify(family.family_id or family.family_name)
    out = root / slug
    out.mkdir(parents=True, exist_ok=True)

    (out / "family.json").write_text(json.dumps(family.to_blueprint_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "summary.json").write_text(
        json.dumps(
            {
                "family_id": family.family_id,
                "family_name": family.family_name,
                "num_languages": len(family.nodes),
                "proto_name": family.nodes[family.root_node_id].language.name,
                "languages": [nd.language.name for nd in family.ordered_nodes()],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (out / "chronicle.md").write_text(render_family_chronicle_markdown(family), encoding="utf-8")
    (out / "cognates.csv").write_text(render_cognates_csv(family), encoding="utf-8")
    return out


def list_saved_families(base_dir: Path | None = None) -> list[dict[str, Any]]:
    root = base_dir or SAVED_FAMILIES_DIR
    if not root.exists():
        return []
    out = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        sj = d / "summary.json"
        if sj.exists():
            try:
                meta = json.loads(sj.read_text(encoding="utf-8"))
                meta["slug"] = d.name
                out.append(meta)
            except Exception:
                continue
    return out


def load_saved_family(slug: str, base_dir: Path | None = None) -> LanguageFamily:
    root = base_dir or SAVED_FAMILIES_DIR
    safe = re.sub(r"[^a-zA-Z0-9_-]+", "-", slug).strip("-")
    path = root / safe / "family.json"
    if not path.exists():
        raise FileNotFoundError(f"Saved family '{slug}' not found.")
    data = json.loads(path.read_text(encoding="utf-8"))
    return LanguageFamily.from_blueprint_dict(data)
