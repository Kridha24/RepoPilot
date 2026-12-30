"""Unit tests for file filtering and secret redaction."""

from __future__ import annotations

from pathlib import Path

from repopilot.ingestion.filters import (
    evaluate_file,
    is_binary_bytes,
    is_secret_path,
    redact_secrets,
)


def test_skips_secret_files_but_allows_example() -> None:
    assert is_secret_path(Path(".env")) is True
    assert is_secret_path(Path("config/.env.production")) is True
    assert is_secret_path(Path("keys/deploy.pem")) is True
    assert is_secret_path(Path("id_ed25519")) is True
    assert is_secret_path(Path(".env.example")) is False

    decision = evaluate_file(Path(".env"), b"SECRET=123\n")
    assert decision.include is False
    assert decision.reason == "secret_file"


def test_skips_binaries_and_non_python_and_oversized() -> None:
    assert is_binary_bytes(b"\x89PNG\r\n\x1a\n\x00\x00") is True
    assert is_binary_bytes(b"def ok():\n    return 1\n") is False

    ext_decision = evaluate_file(Path("logo.png"), b"not-even-used")
    assert ext_decision.include is False
    assert ext_decision.reason == "binary_extension"

    null_py = evaluate_file(Path("weird.py"), b"def x():\x00pass")
    assert null_py.include is False
    assert null_py.reason == "binary_content"

    md_decision = evaluate_file(Path("README.md"), b"# Hello\n")
    assert md_decision.include is False
    assert md_decision.reason == "unsupported_language"

    big_decision = evaluate_file(Path("huge.py"), b"x = 1\n" * 100, max_file_bytes=50)
    assert big_decision.include is False
    assert big_decision.reason == "too_large"


def test_skips_ignored_dirs_and_redacts_secret_literals() -> None:
    ignored = evaluate_file(Path(".venv/lib/site.py"), b"x = 1\n")
    assert ignored.include is False
    assert ignored.reason == "ignored_dir"

    sample = (
        b'API_KEY = "sk-proj-abcdefghijklmnopqrstuvwxyz123456"\n'
        b'GH = "ghp_1234567890abcdefghijklmnop"\n'
        b"def ok():\n"
        b"    return 42\n"
    )
    decision = evaluate_file(Path("src/app.py"), sample)
    assert decision.include is True
    assert decision.text is not None
    assert "sk-proj-" not in decision.text
    assert "ghp_" not in decision.text
    assert "[REDACTED_SECRET]" in decision.text
    assert "def ok():" in redact_secrets(decision.text)
