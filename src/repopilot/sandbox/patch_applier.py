"""Safe patch application inside an isolated temporary workspace copy."""

from __future__ import annotations

import difflib
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from repopilot.ingestion.filters import is_in_ignored_dir, is_secret_path

_TEST_DEF_RE = re.compile(r"^\s*(?:async\s+)?def\s+test_|^\s*class\s+Test", re.MULTILINE)
_ASSERT_OR_RAISES_RE = re.compile(r"\bassert\b|pytest\.raises|self\.assert")
_TRIVIAL_ASSERT_RE = re.compile(r"^\s*assert\s+(?:True|1\s*==\s*1)\s*(?:#.*)?$", re.MULTILINE)


class PatchApplyError(RuntimeError):
    """Raised when a proposed patch is unsafe or cannot be applied cleanly."""


@dataclass(frozen=True, slots=True)
class FileEdit:
    """Exact search-and-replace edit on an existing repository file."""

    file_path: str
    search: str
    replace: str


@dataclass(frozen=True, slots=True)
class NewFileSpec:
    """New or replaced test file to write into the workspace."""

    file_path: str
    content: str


@dataclass(frozen=True, slots=True)
class PatchProposal:
    """Structured code patch + test files proposed by the agent."""

    edits: list[FileEdit] = field(default_factory=list)
    test_files: list[NewFileSpec] = field(default_factory=list)
    test_paths: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class PatchApplyResult:
    """Outcome of applying a `PatchProposal` to a workspace copy."""

    workspace_dir: Path
    unified_diff: str
    modified_files: list[str]
    test_paths: list[str]


def _resolve_safe_path(root: Path, rel_path: str) -> Path:
    cleaned = rel_path.strip()
    if not cleaned:
        raise PatchApplyError("File path cannot be empty.")

    candidate = Path(cleaned)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise PatchApplyError(f"Unsafe path outside repository root: {rel_path}")
    if candidate.parts and candidate.parts[0] == ".git":
        raise PatchApplyError(f"Refusing to modify .git metadata: {rel_path}")
    if is_in_ignored_dir(candidate) or is_secret_path(candidate):
        raise PatchApplyError(f"Refusing to modify ignored or secret path: {rel_path}")

    resolved_root = root.resolve()
    resolved_target = (resolved_root / candidate).resolve()
    if resolved_root not in resolved_target.parents:
        raise PatchApplyError(f"Resolved path escapes workspace root: {rel_path}")
    return resolved_target


def copy_clean_workspace(source_dir: Path, target_dir: Path) -> Path:
    """Copy repository source into `target_dir`, excluding `.git`, ignored dirs, and secrets."""
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    for src_path in sorted(source_dir.rglob("*")):
        if src_path.is_symlink():
            continue
        rel = src_path.relative_to(source_dir)
        if rel.parts and rel.parts[0] == ".git":
            continue
        if is_in_ignored_dir(rel):
            continue
        if src_path.is_file():
            if is_secret_path(rel):
                continue
            dest_path = target_dir / rel
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_path, dest_path)

    return target_dir


def _build_unified_diff(rel_path: str, before: str, after: str) -> str:
    if before == after:
        return ""
    before_lines = before.splitlines(keepends=True)
    after_lines = after.splitlines(keepends=True)
    from_label = "/dev/null" if before == "" else f"a/{rel_path}"
    to_label = f"b/{rel_path}"
    return "".join(
        difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=from_label,
            tofile=to_label,
        )
    )


def _is_valid_test_file_path(rel_path: Path) -> bool:
    if rel_path.suffix.lower() != ".py":
        return False
    name = rel_path.name.lower()
    in_tests_dir = any(part.lower() in {"tests", "test"} for part in rel_path.parts[:-1])
    return in_tests_dir or name.startswith("test_") or name.endswith("_test.py")


def _strip_comments_and_blank_lines(code: str) -> str:
    lines: list[str] = []
    for raw in code.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        lines.append(stripped)
    return "\n".join(lines)


def _validate_test_spec(spec: NewFileSpec) -> None:
    rel_spec = Path(spec.file_path.strip())
    if not _is_valid_test_file_path(rel_spec):
        raise PatchApplyError(f"Refusing to write non-test file via `test_files`: {spec.file_path}")
    if not _TEST_DEF_RE.search(spec.content):
        raise PatchApplyError(
            f"Test file `{spec.file_path}` must define at least one `test_*` function."
        )
    if not _ASSERT_OR_RAISES_RE.search(spec.content):
        raise PatchApplyError(
            f"Test file `{spec.file_path}` must contain at least one assertion or pytest.raises."
        )
    if _TRIVIAL_ASSERT_RE.search(spec.content):
        raise PatchApplyError(
            f"Test file `{spec.file_path}` contains a trivial `assert True` check."
        )


def prepare_regression_only_workspace(
    source_repo_dir: Path,
    workspace_dir: Path,
    proposal: PatchProposal,
) -> list[str]:
    """Copy `source_repo_dir` and write ONLY regression tests (no source fix edits)."""
    if not proposal.test_files and not proposal.test_paths:
        raise PatchApplyError(
            "Regression verification requires at least one regression test file or test path."
        )

    copy_clean_workspace(source_repo_dir, workspace_dir)
    test_paths: list[str] = list(proposal.test_paths)

    for spec in proposal.test_files:
        _validate_test_spec(spec)
        target = _resolve_safe_path(workspace_dir, spec.file_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        normalized = spec.content if spec.content.endswith("\n") else spec.content + "\n"
        target.write_text(normalized, encoding="utf-8")
        if spec.file_path not in test_paths:
            test_paths.append(spec.file_path)

    return test_paths


def apply_patch_proposal(
    source_repo_dir: Path,
    workspace_dir: Path,
    proposal: PatchProposal,
) -> PatchApplyResult:
    """Copy `source_repo_dir` to `workspace_dir`, apply edits/tests, and return a unified diff."""
    if not proposal.edits:
        raise PatchApplyError(
            "Patch proposal must include at least one source code edit in `edits`."
        )

    copy_clean_workspace(source_repo_dir, workspace_dir)

    file_snapshots: dict[str, tuple[str, str]] = {}
    has_non_test_edit = False

    for edit in proposal.edits:
        target = _resolve_safe_path(workspace_dir, edit.file_path)
        if not target.exists() or not target.is_file():
            raise PatchApplyError(f"Target file does not exist: {edit.file_path}")
        if edit.search == edit.replace:
            raise PatchApplyError(f"No-op edit proposed for {edit.file_path}.")
        if _strip_comments_and_blank_lines(edit.search) == _strip_comments_and_blank_lines(
            edit.replace
        ):
            raise PatchApplyError(
                f"Meaningless edit in {edit.file_path}: only whitespace or comments changed."
            )

        rel_edit = Path(edit.file_path.strip())
        if _is_valid_test_file_path(rel_edit):
            if "pytest.mark.skip" in edit.replace or "pytest.skip(" in edit.replace:
                raise PatchApplyError(
                    f"Refusing to weaken existing test file `{edit.file_path}` with skip markers."
                )
        else:
            has_non_test_edit = True

        current = target.read_text(encoding="utf-8")
        occurrences = current.count(edit.search)
        if occurrences == 0:
            raise PatchApplyError(
                f"Search snippet not found in {edit.file_path}. "
                "Re-read the file and match exact existing lines."
            )
        if occurrences > 1:
            raise PatchApplyError(
                f"Search snippet matched {occurrences} times in {edit.file_path}; "
                "provide more surrounding context so it is unique."
            )

        updated = current.replace(edit.search, edit.replace, 1)
        target.write_text(updated, encoding="utf-8")
        orig = file_snapshots[edit.file_path][0] if edit.file_path in file_snapshots else current
        file_snapshots[edit.file_path] = (orig, updated)

    if not has_non_test_edit:
        raise PatchApplyError(
            "Test-only patch rejected: `edits` must modify at least one non-test source file."
        )

    inferred_test_paths: list[str] = list(proposal.test_paths)
    for spec in proposal.test_files:
        _validate_test_spec(spec)
        target = _resolve_safe_path(workspace_dir, spec.file_path)
        before = target.read_text(encoding="utf-8") if target.exists() else ""
        target.parent.mkdir(parents=True, exist_ok=True)
        normalized_content = spec.content if spec.content.endswith("\n") else spec.content + "\n"
        target.write_text(normalized_content, encoding="utf-8")
        orig = file_snapshots[spec.file_path][0] if spec.file_path in file_snapshots else before
        file_snapshots[spec.file_path] = (orig, normalized_content)
        if spec.file_path not in inferred_test_paths:
            inferred_test_paths.append(spec.file_path)

    diff_parts = [
        _build_unified_diff(rel_path, before, after)
        for rel_path, (before, after) in sorted(file_snapshots.items())
    ]
    unified_diff = "\n".join(part for part in diff_parts if part)

    return PatchApplyResult(
        workspace_dir=workspace_dir,
        unified_diff=unified_diff,
        modified_files=sorted(file_snapshots.keys()),
        test_paths=inferred_test_paths,
    )
