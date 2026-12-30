"""Structural and syntax checks for the Colab notebook and verification workflow."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "RepoPilot_Colab.ipynb"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "verify-patch.yml"


def test_colab_notebook_structure_and_python_ast() -> None:
    assert NOTEBOOK_PATH.exists(), f"Missing Colab notebook: {NOTEBOOK_PATH}"
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))

    assert nb["nbformat"] == 4
    cells = nb["cells"]
    assert len(cells) >= 20

    markdown_cells = [c for c in cells if c["cell_type"] == "markdown"]
    code_cells = [c for c in cells if c["cell_type"] == "code"]
    assert len(markdown_cells) >= 10
    assert len(code_cells) >= 10

    full_source_parts: list[str] = []
    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"]).strip()
        assert src, f"Code cell {idx} should not be empty"
        full_source_parts.append(src)
        # Validate Python syntax of every code cell
        ast.parse(src)

    combined = "\n".join(full_source_parts)
    required_markers = [
        "Qwen/Qwen2.5-Coder-7B-Instruct",
        "HuggingFaceLLMProvider",
        "SentenceTransformerEmbeddingProvider",
        "InMemoryChunkStore",
        "PostgresChunkStore",
        "keyword_only",
        "fake_embeddings",
        "semantic_vector",
        "hybrid_rrf",
        "hybrid_rrf_llm_rerank",
        "matplotlib",
        "to_csv",
        "to_json",
        "DockerSandboxRunner",
        "google.colab",
    ]
    for marker in required_markers:
        assert marker in combined, f"Expected notebook marker missing: {marker}"

    # Ensure notebook never shells out pytest directly on target repo code inside Colab
    assert 'subprocess.run(["pytest"' not in combined
    assert "pytest.main" not in combined


def test_github_actions_verify_patch_workflow_valid_yaml() -> None:
    assert WORKFLOW_PATH.exists(), f"Missing workflow: {WORKFLOW_PATH}"
    data = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    # PyYAML parses bare `on` key as boolean True under YAML 1.1
    triggers = data.get("on") if "on" in data else data.get(True)
    assert isinstance(triggers, dict) and "workflow_dispatch" in triggers

    inputs = triggers["workflow_dispatch"]["inputs"]
    for key in ("repo_url", "commit_sha", "patch_json_b64"):
        assert key in inputs and inputs[key]["required"] is True

    raw_text = WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "docker/Dockerfile.sandbox" in raw_text
    assert "DockerSandboxRunner" in raw_text
    assert "prepare_regression_only_workspace" in raw_text
    assert "apply_patch_proposal" in raw_text


def test_phase1_colab_notebook_structure_and_python_ast() -> None:
    phase1_nb_path = REPO_ROOT / "notebooks" / "RepoPilot_Phase1.ipynb"
    assert phase1_nb_path.exists(), f"Missing Phase 1 notebook: {phase1_nb_path}"
    nb = json.loads(phase1_nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4

    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 7
    parts: list[str] = []
    for cell in code_cells:
        src = "".join(cell["source"]).strip()
        assert src
        ast.parse(src)
        parts.append(src)

    combined = "\n".join(parts)
    for marker in (
        "RepoPilot_Phase1.zip",
        "Qwen/Qwen2.5-Coder-7B-Instruct",
        "sentence-transformers/all-MiniLM-L6-v2",
        "load_in_4bit",
        "ingest_repository",
        "InMemoryChunkStore",
        "RepositoryRAGService",
        "How does authentication work?",
        "How does rate limiting work?",
        "How does hybrid retrieval work?",
        "How is token usage calculated?",
        "How are patches verified?",
        "phase1_benchmark_results.csv",
        "phase1_benchmark_results.json",
    ):
        assert marker in combined, f"Expected Phase 1 marker missing: {marker}"
