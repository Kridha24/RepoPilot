"""Static repository analyzer and Mermaid architecture/flowchart generator."""

from __future__ import annotations

import re
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser

from repopilot.ingestion.filters import (
    evaluate_file,
    is_binary_bytes,
    is_in_ignored_dir,
    is_secret_path,
)
from repopilot.ingestion.git_client import clone_and_checkout, parse_repo_url

_PY_LANGUAGE = Language(tspython.language())
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_]")


@dataclass(frozen=True, slots=True)
class ModuleSummary:
    """AST summary of a single Python source file."""

    file_path: str
    module_name: str
    line_count: int
    classes: list[str] = field(default_factory=list)
    functions: list[str] = field(default_factory=list)
    internal_imports: list[str] = field(default_factory=list)
    external_imports: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class DependencyEdge:
    """Directed import edge between two modules or packages."""

    source: str
    target: str


@dataclass(frozen=True, slots=True)
class RepoOverview:
    """Static architecture overview, dependency graph, and Mermaid diagrams."""

    owner: str
    repo: str
    repo_url: str
    commit_sha: str
    total_files: int
    language_counts: dict[str, int]
    modules: list[ModuleSummary]
    internal_edges: list[DependencyEdge]
    external_deps: list[str]
    mermaid_architecture: str
    mermaid_flowchart: str


def _node_text(source_bytes: bytes, node: Node) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _path_to_module_name(rel_path: Path) -> str:
    parts = list(rel_path.with_suffix("").parts)
    if parts and parts[0] == "src" and len(parts) > 1:
        parts = parts[1:]
    if parts and parts[-1] == "__init__" and len(parts) > 1:
        parts = parts[:-1]
    return ".".join(parts)


def _extract_imports(source_bytes: bytes, root: Node) -> list[str]:
    imports: list[str] = []

    def walk(node: Node) -> None:
        if node.type == "import_statement":
            for child in node.children:
                if child.type == "dotted_name":
                    imports.append(_node_text(source_bytes, child))
                elif child.type == "aliased_import":
                    name_node = child.child_by_field_name("name")
                    if name_node is not None:
                        imports.append(_node_text(source_bytes, name_node))
        elif node.type == "import_from_statement":
            mod_node = node.child_by_field_name("module_name")
            if mod_node is not None:
                imports.append(_node_text(source_bytes, mod_node).lstrip("."))
        for child in node.children:
            walk(child)

    walk(root)
    return list(dict.fromkeys(imp for imp in imports if imp))


def _extract_symbols(source_bytes: bytes, root: Node) -> tuple[list[str], list[str]]:
    classes: list[str] = []
    functions: list[str] = []
    for node in root.children:
        target = node
        if node.type == "decorated_definition":
            target = node.child_by_field_name("definition") or node
        if target.type == "class_definition":
            name_node = target.child_by_field_name("name")
            if name_node is not None:
                classes.append(_node_text(source_bytes, name_node))
        elif target.type == "function_definition":
            name_node = target.child_by_field_name("name")
            if name_node is not None:
                functions.append(_node_text(source_bytes, name_node))
    return classes, functions


def _mermaid_id(raw: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", raw).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"n_{cleaned}"
    return cleaned


def _mermaid_label(text: str) -> str:
    return text.replace('"', "'").replace("\n", " ")


def _build_architecture_diagram(
    modules: list[ModuleSummary],
    edges: list[DependencyEdge],
    external_deps: list[str],
) -> str:
    lines = ["flowchart LR"]
    if not modules:
        lines.append('    empty["No Python modules found in repository"]')
        return "\n".join(lines)

    for mod in modules[:25]:
        nid = _mermaid_id(mod.module_name)
        label = _mermaid_label(mod.file_path)
        lines.append(f'    {nid}["{label}"]')

    shown_modules = {m.module_name for m in modules[:25]}
    for edge in edges:
        if edge.source in shown_modules and edge.target in shown_modules:
            lines.append(f"    {_mermaid_id(edge.source)} --> {_mermaid_id(edge.target)}")

    for ext in external_deps[:8]:
        eid = _mermaid_id(f"ext_{ext}")
        lines.append(f'    {eid}["ext: {_mermaid_label(ext)}"]')
        for mod in modules[:25]:
            if ext in mod.external_imports:
                lines.append(f"    {_mermaid_id(mod.module_name)} -.-> {eid}")

    return "\n".join(lines)


def _is_entrypoint_file(file_path: str) -> bool:
    name = Path(file_path).name.lower()
    return name in {
        "main.py",
        "app.py",
        "cli.py",
        "server.py",
        "run.py",
        "manage.py",
        "__main__.py",
    }


def _build_flowchart_diagram(
    modules: list[ModuleSummary],
    edges: list[DependencyEdge],
) -> str:
    lines = ["flowchart TD"]
    if not modules:
        lines.append('    start(["Repository"]) --> empty["No Python source files detected"]')
        return "\n".join(lines)

    entrypoints = [m for m in modules if _is_entrypoint_file(m.file_path)]
    if not entrypoints:
        entrypoints = modules[:3]

    lines.append('    user(["User / Request"])')
    shown = {m.module_name for m in modules[:20]}

    for ep in entrypoints[:5]:
        eid = _mermaid_id(f"flow_{ep.module_name}")
        sym = ep.functions[0] if ep.functions else (ep.classes[0] if ep.classes else ep.file_path)
        lines.append(f'    {eid}["{_mermaid_label(ep.file_path)} ({_mermaid_label(sym)})"]')
        lines.append(f"    user --> {eid}")

    for mod in modules[:20]:
        if mod in entrypoints[:5]:
            continue
        mid = _mermaid_id(f"flow_{mod.module_name}")
        desc = mod.classes[0] if mod.classes else (mod.functions[0] if mod.functions else "module")
        lines.append(f'    {mid}["{_mermaid_label(mod.file_path)} ({_mermaid_label(desc)})"]')

    for edge in edges:
        if edge.source in shown and edge.target in shown:
            lines.append(
                f"    {_mermaid_id(f'flow_{edge.source}')} --> {_mermaid_id(f'flow_{edge.target}')}"
            )

    return "\n".join(lines)


def analyze_repository(repo_url: str, *, commit_sha: str | None = None) -> RepoOverview:
    """Safely clone a repository and compute AST structure + Mermaid diagrams."""
    repo_info = parse_repo_url(repo_url)
    tmp_dir = Path(tempfile.mkdtemp(prefix="repopilot_explore_"))
    clone_dir = tmp_dir / "repo"

    try:
        resolved_sha = clone_and_checkout(repo_info, clone_dir, commit_sha=commit_sha)
        parser = Parser(_PY_LANGUAGE)

        lang_counts: Counter[str] = Counter()
        total_files = 0
        raw_modules: list[tuple[ModuleSummary, list[str]]] = []

        for path in sorted(clone_dir.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            rel = path.relative_to(clone_dir)
            if is_in_ignored_dir(rel) or is_secret_path(rel):
                continue

            raw_bytes = path.read_bytes()
            if is_binary_bytes(raw_bytes):
                continue

            total_files += 1
            ext = path.suffix.lower() or "<none>"
            lang_counts[ext] += 1

            decision = evaluate_file(rel, raw_bytes)
            if not decision.include or decision.text is None:
                continue

            src_bytes = decision.text.encode("utf-8")
            tree = parser.parse(src_bytes)
            classes, functions = _extract_symbols(src_bytes, tree.root_node)
            imports = _extract_imports(src_bytes, tree.root_node)
            mod_name = _path_to_module_name(rel)

            raw_modules.append(
                (
                    ModuleSummary(
                        file_path=rel.as_posix(),
                        module_name=mod_name,
                        line_count=len(decision.text.splitlines()),
                        classes=classes,
                        functions=functions,
                    ),
                    imports,
                )
            )

        known_modules = {m.module_name for m, _ in raw_modules}
        top_packages = {m.module_name.split(".")[0] for m, _ in raw_modules if m.module_name}

        modules: list[ModuleSummary] = []
        edges: list[DependencyEdge] = []
        seen_edges: set[tuple[str, str]] = set()
        ext_counter: Counter[str] = Counter()

        for mod, raw_imports in raw_modules:
            internal: list[str] = []
            external: list[str] = []
            for imp in raw_imports:
                matched_internal = next(
                    (km for km in known_modules if imp == km or imp.startswith(f"{km}.")),
                    None,
                )
                if matched_internal and matched_internal != mod.module_name:
                    internal.append(matched_internal)
                    key = (mod.module_name, matched_internal)
                    if key not in seen_edges:
                        seen_edges.add(key)
                        edges.append(
                            DependencyEdge(source=mod.module_name, target=matched_internal)
                        )
                else:
                    top_pkg = imp.split(".")[0]
                    if top_pkg and top_pkg not in top_packages:
                        external.append(top_pkg)
                        ext_counter[top_pkg] += 1

            modules.append(
                ModuleSummary(
                    file_path=mod.file_path,
                    module_name=mod.module_name,
                    line_count=mod.line_count,
                    classes=mod.classes,
                    functions=mod.functions,
                    internal_imports=list(dict.fromkeys(internal)),
                    external_imports=list(dict.fromkeys(external)),
                )
            )

        external_deps = [pkg for pkg, _ in ext_counter.most_common(12)]
        arch_mermaid = _build_architecture_diagram(modules, edges, external_deps)
        flow_mermaid = _build_flowchart_diagram(modules, edges)

        return RepoOverview(
            owner=repo_info.owner,
            repo=repo_info.name,
            repo_url=repo_info.clone_url,
            commit_sha=resolved_sha,
            total_files=total_files,
            language_counts=dict(lang_counts.most_common(10)),
            modules=modules,
            internal_edges=edges,
            external_deps=external_deps,
            mermaid_architecture=arch_mermaid,
            mermaid_flowchart=flow_mermaid,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
