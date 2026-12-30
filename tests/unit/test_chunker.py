"""Unit tests for tree-sitter Python AST chunker."""

from __future__ import annotations

from repopilot.ingestion.chunker import chunk_python_file


def test_chunks_functions_decorated_functions_classes_and_module_code() -> None:
    source = '''"""Module docstring."""
import os

CONSTANT = 42


def helper(x: int) -> int:
    return x + 1


@staticmethod
async def async_job(name: str) -> str:
    return name.upper()


@dataclass
class User:
    name: str

    def greet(self) -> str:
        return f"hi {self.name}"
'''
    chunks = chunk_python_file("pkg/users.py", source, max_chunk_chars=2000)
    names = [(c.symbol_name, c.symbol_type, c.start_line, c.end_line) for c in chunks]

    assert names == [
        ("<module>", "module_fragment", 1, 4),
        ("helper", "function", 7, 8),
        ("async_job", "async_function", 11, 13),
        ("User", "class", 16, 21),
    ]
    assert chunks[2].content.startswith("@staticmethod")
    assert chunks[3].content.startswith("@dataclass")


def test_splits_large_class_into_header_and_methods() -> None:
    source = '''class BigService:
    """Handles requests."""

    timeout: int = 30

    def first(self) -> int:
        return 1

    @classmethod
    def second(cls) -> int:
        return 2
'''
    chunks = chunk_python_file("svc.py", source, max_chunk_chars=110)
    assert [(c.symbol_name, c.symbol_type) for c in chunks] == [
        ("BigService.<header>", "class"),
        ("BigService.first", "method"),
        ("BigService.second", "method"),
    ]
    assert "timeout: int = 30" in chunks[0].content
    assert chunks[2].content.startswith("@classmethod")
    assert chunks[1].start_line == 6
    assert chunks[2].start_line == 9


def test_splits_oversized_function_preserving_line_numbers() -> None:
    lines = ["def long_fn() -> int:"] + [f"    x{i} = {i}" for i in range(1, 25)]
    lines.append("    return x24")
    source = "\n".join(lines) + "\n"

    chunks = chunk_python_file("long.py", source, max_chunk_chars=120)
    assert len(chunks) > 1
    assert chunks[0].symbol_name == "long_fn#part1"
    assert chunks[0].start_line == 1
    for prev, curr in zip(chunks, chunks[1:], strict=False):
        assert curr.start_line == prev.end_line + 1
