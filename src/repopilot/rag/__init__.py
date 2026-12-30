"""Full-repository RAG indexing context, grounded Q&A, citation validation, and prompts."""

from repopilot.rag.citations import CitationValidationResult, validate_citations
from repopilot.rag.context import (
    ContextSelectionResult,
    SelectedContextChunk,
    build_rag_context,
)
from repopilot.rag.prompts import build_rag_qa_messages, detect_response_language
from repopilot.rag.service import (
    RAGAnswerResult,
    RAGPerformanceMetrics,
    RAGServiceError,
    RepositoryRAGService,
)

__all__ = [
    "CitationValidationResult",
    "ContextSelectionResult",
    "RAGAnswerResult",
    "RAGPerformanceMetrics",
    "RAGServiceError",
    "RepositoryRAGService",
    "SelectedContextChunk",
    "build_rag_context",
    "build_rag_qa_messages",
    "detect_response_language",
    "validate_citations",
]
