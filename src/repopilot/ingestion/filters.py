"""File filtering and secret redaction for safe repository ingestion."""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "dist",
        "build",
        ".eggs",
        "site-packages",
    }
)

BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pyc",
        ".pyo",
        ".pyd",
        ".so",
        ".dll",
        ".dylib",
        ".exe",
        ".bin",
        ".o",
        ".a",
        ".class",
        ".jar",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".bmp",
        ".svg",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".whl",
        ".db",
        ".sqlite",
        ".sqlite3",
        ".parquet",
        ".pickle",
        ".pkl",
        ".npy",
        ".npz",
        ".pt",
        ".pth",
        ".onnx",
        ".woff",
        ".woff2",
        ".ttf",
        ".eot",
        ".mp3",
        ".mp4",
        ".wav",
    }
)

SECRET_FILENAMES: frozenset[str] = frozenset(
    {
        ".env",
        ".npmrc",
        ".pypirc",
        ".netrc",
        ".htpasswd",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "credentials.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "secrets.toml",
        ".secrets",
    }
)

SECRET_GLOBS: tuple[str, ...] = (
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.crt",
    "*.jks",
    "*.keystore",
    "id_rsa*",
    "id_ed25519*",
    "service-account*.json",
    "*_rsa",
)

ALLOWED_ENV_TEMPLATES: frozenset[str] = frozenset({".env.example", ".env.sample", ".env.template"})

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b"),
)

SkipReason = Literal[
    "ignored_dir",
    "secret_file",
    "binary_extension",
    "binary_content",
    "too_large",
    "unsupported_language",
    "empty",
]


@dataclass(frozen=True, slots=True)
class FileDecision:
    """Result of checking whether a repository file should be ingested."""

    include: bool
    reason: SkipReason | None = None
    text: str | None = None


def is_in_ignored_dir(rel_path: Path) -> bool:
    """Return True if any directory segment in `rel_path` should be skipped."""
    return any(part in IGNORED_DIRS for part in rel_path.parts[:-1])


def is_secret_path(rel_path: Path) -> bool:
    """Return True if a path matches known secret filenames or patterns."""
    name = rel_path.name.lower()
    if name in ALLOWED_ENV_TEMPLATES:
        return False
    if name in SECRET_FILENAMES:
        return True
    return any(fnmatch.fnmatch(name, pattern) for pattern in SECRET_GLOBS)


def is_binary_bytes(raw: bytes) -> bool:
    """Return True if raw bytes appear binary (null byte or invalid UTF-8)."""
    if b"\x00" in raw[:8192]:
        return True
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


def redact_secrets(text: str) -> str:
    """Replace high-confidence secret token literals with a placeholder."""
    redacted = text
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED_SECRET]", redacted)
    return redacted


def evaluate_file(
    rel_path: Path,
    raw_bytes: bytes,
    *,
    max_file_bytes: int = 204_800,
    allowed_extensions: frozenset[str] = frozenset({".py"}),
) -> FileDecision:
    """Decide whether a file should be ingested and return sanitized UTF-8 text."""
    if is_in_ignored_dir(rel_path):
        return FileDecision(include=False, reason="ignored_dir")

    if is_secret_path(rel_path):
        return FileDecision(include=False, reason="secret_file")

    suffix = rel_path.suffix.lower()
    if suffix in BINARY_EXTENSIONS:
        return FileDecision(include=False, reason="binary_extension")

    if len(raw_bytes) > max_file_bytes:
        return FileDecision(include=False, reason="too_large")

    if suffix not in allowed_extensions:
        return FileDecision(include=False, reason="unsupported_language")

    if is_binary_bytes(raw_bytes):
        return FileDecision(include=False, reason="binary_content")

    text = raw_bytes.decode("utf-8")
    if not text.strip():
        return FileDecision(include=False, reason="empty")

    return FileDecision(include=True, text=redact_secrets(text))
