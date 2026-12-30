"""AST-based Python code chunker powered by tree-sitter."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser

_PY_LANGUAGE = Language(tspython.language())


@dataclass(frozen=True, slots=True)
class CodeChunkDraft:
    """Parsed code chunk before embedding and persistence."""

    file_path: str
    symbol_name: str
    symbol_type: str
    start_line: int
    end_line: int
    content: str
    content_hash: str
    token_count: int


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def _hash_content(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_chunk(
    *,
    file_path: str,
    symbol_name: str,
    symbol_type: str,
    start_line: int,
    end_line: int,
    content: str,
) -> CodeChunkDraft:
    return CodeChunkDraft(
        file_path=file_path,
        symbol_name=symbol_name,
        symbol_type=symbol_type,
        start_line=start_line,
        end_line=end_line,
        content=content,
        content_hash=_hash_content(content),
        token_count=_estimate_tokens(content),
    )


def _split_oversized_text(
    *,
    file_path: str,
    symbol_name: str,
    symbol_type: str,
    start_line: int,
    text: str,
    max_chunk_chars: int,
) -> list[CodeChunkDraft]:
    """Split a large node into line-aligned windows preserving exact 1-based lines."""
    lines = text.splitlines(keepends=True)
    if not lines:
        return []

    chunks: list[CodeChunkDraft] = []
    idx = 0
    part = 1
    while idx < len(lines):
        buf: list[str] = []
        char_count = 0
        chunk_start_idx = idx
        while idx < len(lines):
            next_line = lines[idx]
            if buf and char_count + len(next_line) > max_chunk_chars:
                break
            buf.append(next_line)
            char_count += len(next_line)
            idx += 1

        chunk_text = "".join(buf).rstrip()
        if chunk_text:
            s_line = start_line + chunk_start_idx
            e_line = start_line + idx - 1
            suffix = "" if (chunk_start_idx == 0 and idx == len(lines)) else f"#part{part}"
            chunks.append(
                _make_chunk(
                    file_path=file_path,
                    symbol_name=f"{symbol_name}{suffix}",
                    symbol_type=symbol_type,
                    start_line=s_line,
                    end_line=e_line,
                    content=chunk_text,
                )
            )
            part += 1

    return chunks


def _node_text(source_bytes: bytes, node: Node) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8")


def _extract_name(source_bytes: bytes, node: Node, default: str = "<anonymous>") -> str:
    name_node = node.child_by_field_name("name")
    if name_node is None:
        return default
    return _node_text(source_bytes, name_node)


def _is_async_function(source_bytes: bytes, func_node: Node) -> bool:
    return _node_text(source_bytes, func_node).lstrip().startswith("async def ")


def _unwrap_decorated(node: Node) -> Node:
    if node.type != "decorated_definition":
        return node
    definition = node.child_by_field_name("definition")
    if definition is not None:
        return definition
    for child in node.children:
        if child.type in {"function_definition", "class_definition"}:
            return child
    return node


def _chunk_class_node(
    *,
    file_path: str,
    source_bytes: bytes,
    outer_node: Node,
    class_node: Node,
    max_chunk_chars: int,
) -> list[CodeChunkDraft]:
    class_name = _extract_name(source_bytes, class_node, "<class>")
    full_text = _node_text(source_bytes, outer_node)
    start_line = outer_node.start_point.row + 1
    end_line = outer_node.end_point.row + 1

    if len(full_text) <= max_chunk_chars:
        return [
            _make_chunk(
                file_path=file_path,
                symbol_name=class_name,
                symbol_type="class",
                start_line=start_line,
                end_line=end_line,
                content=full_text,
            )
        ]

    chunks: list[CodeChunkDraft] = []
    body_node = class_node.child_by_field_name("body")
    if body_node is None:
        return _split_oversized_text(
            file_path=file_path,
            symbol_name=class_name,
            symbol_type="class",
            start_line=start_line,
            text=full_text,
            max_chunk_chars=max_chunk_chars,
        )

    header_end_byte = body_node.start_byte
    method_nodes: list[Node] = []
    for stmt in body_node.children:
        inner = _unwrap_decorated(stmt)
        if inner.type == "function_definition":
            method_nodes.append(stmt)
        elif not method_nodes:
            header_end_byte = stmt.end_byte

    header_text = source_bytes[outer_node.start_byte : header_end_byte].decode("utf-8").rstrip()
    if header_text:
        header_end_line = start_line + header_text.count("\n")
        chunks.extend(
            _split_oversized_text(
                file_path=file_path,
                symbol_name=f"{class_name}.<header>",
                symbol_type="class",
                start_line=start_line,
                text=header_text,
                max_chunk_chars=max_chunk_chars,
            )
            if len(header_text) > max_chunk_chars
            else [
                _make_chunk(
                    file_path=file_path,
                    symbol_name=f"{class_name}.<header>",
                    symbol_type="class",
                    start_line=start_line,
                    end_line=header_end_line,
                    content=header_text,
                )
            ]
        )

    for method_outer in method_nodes:
        method_inner = _unwrap_decorated(method_outer)
        method_name = _extract_name(source_bytes, method_inner, "<method>")
        method_text = _node_text(source_bytes, method_outer)
        m_start = method_outer.start_point.row + 1
        chunks.extend(
            _split_oversized_text(
                file_path=file_path,
                symbol_name=f"{class_name}.{method_name}",
                symbol_type="method",
                start_line=m_start,
                text=method_text,
                max_chunk_chars=max_chunk_chars,
            )
        )

    return chunks


def chunk_python_file(
    file_path: str,
    source_code: str,
    *,
    max_chunk_chars: int = 3_000,
    max_chunks_per_file: int = 200,
) -> list[CodeChunkDraft]:
    """Parse a Python source file with tree-sitter and split by function and class."""
    if not source_code.strip():
        return []

    parser = Parser(_PY_LANGUAGE)
    source_bytes = source_code.encode("utf-8")
    tree = parser.parse(source_bytes)

    chunks: list[CodeChunkDraft] = []
    module_buffer: list[Node] = []

    def flush_module_buffer() -> None:
        if not module_buffer:
            return
        start_byte = module_buffer[0].start_byte
        end_byte = module_buffer[-1].end_byte
        text = source_bytes[start_byte:end_byte].decode("utf-8").strip()
        start_line = module_buffer[0].start_point.row + 1
        module_buffer.clear()
        if not text:
            return
        chunks.extend(
            _split_oversized_text(
                file_path=file_path,
                symbol_name="<module>",
                symbol_type="module_fragment",
                start_line=start_line,
                text=text,
                max_chunk_chars=max_chunk_chars,
            )
        )

    for node in tree.root_node.children:
        inner = _unwrap_decorated(node)
        if inner.type == "function_definition":
            flush_module_buffer()
            func_name = _extract_name(source_bytes, inner, "<function>")
            symbol_type = (
                "async_function" if _is_async_function(source_bytes, inner) else "function"
            )
            func_text = _node_text(source_bytes, node)
            chunks.extend(
                _split_oversized_text(
                    file_path=file_path,
                    symbol_name=func_name,
                    symbol_type=symbol_type,
                    start_line=node.start_point.row + 1,
                    text=func_text,
                    max_chunk_chars=max_chunk_chars,
                )
            )
        elif inner.type == "class_definition":
            flush_module_buffer()
            chunks.extend(
                _chunk_class_node(
                    file_path=file_path,
                    source_bytes=source_bytes,
                    outer_node=node,
                    class_node=inner,
                    max_chunk_chars=max_chunk_chars,
                )
            )
        else:
            module_buffer.append(node)

    flush_module_buffer()
    return chunks[:max_chunks_per_file]


def extract_imports(source_code: str) -> list[str]:
    """Extract normalized top-level Python import statements using tree-sitter."""
    if not source_code.strip():
        return []

    parser = Parser(_PY_LANGUAGE)
    source_bytes = source_code.encode("utf-8")
    tree = parser.parse(source_bytes)

    seen: set[str] = set()
    imports: list[str] = []

    def _visit(node: Node) -> None:
        if node.type in {"import_statement", "import_from_statement"}:
            stmt = " ".join(_node_text(source_bytes, node).split())
            if stmt and stmt not in seen:
                seen.add(stmt)
                imports.append(stmt)
            return
        for child in node.children:
            _visit(child)

    _visit(tree.root_node)
    return imports
