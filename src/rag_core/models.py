# Transcribir: Document, Chunk, SearchResult y RagResponse

from dataclasses import dataclass, field
from typing import Any

@dataclass(frozen= True, slots=True)
class Document:
    """Este será el documento fuente ingresado al corpus"""
    
    doc_id: str
    title: str
    content: str
    category: str= "general"
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self)-> None:
        if not self.doc_id.strip():
            raise ValueError('doc_id no pued estar vaciío.')
        if not self.content.strip():
            raise ValueError(f'El documento "{self.doc_id}" no puede tener contenido vacío.')

@dataclass(frozen=True, slots=True)
class Chunk:
    """fragmento de documento generado con ventana delsizante y solapamiento."""
    
    chunk_id: str
    doc_id: str
    title: str
    text: str
    chunk_index: int
    start_char: int
    end_char: int
    category: str= "general"

@dataclass(frozen=True, slots=True)
class SearchResult:
    """resultado indivual de reciperación vectorial ordenado por similitud del coseno."""
    chunk: Chunk
    score: float
    rank: int

@dataclass(frozen=True, slots=True)
class RagResponse:
    """respuesta estructurada del pipeline RAG con trazabilidad y abstención."""
    
    query: str
    answered: bool
    anwer: str
    abstained_reason: str | None
    results: tuple[SearchResult, ...]
    max_score: float
    latency_ms: float

@dataclass(frozen=True, slots=True)
class BenchmarkQuery:
    """Caso de evaluación etiquetado (in-scope o out-of-scope)."""

    query_id: str
    query: str
    expected_doc_ids: tuple[str, ...]
    query_type: str = "in_scope"  # "in_scope" | "paraphrase" | "out_of_scope"
    
@dataclass(frozen=True, slots=True)
class QueryEvalResult:
    """Métricas individuales para una consulta del benchmark."""

    query_id: str
    query_type: str
    expected_doc_ids: tuple[str, ...]
    retrieved_doc_ids: tuple[str, ...]
    max_score: float
    abstained: bool
    recall_at_k: float
    reciprocal_rank: float
    abstention_correct: bool | None
    latency_ms: float

@dataclass(frozen=True, slots=True)
class EvalMetrics:
    """Resumen agregado de evaluación offline sobre un benchmark completo."""

    embedder_name: str
    top_k: int
    min_score: float
    total_queries: int
    in_scope_queries: int
    out_of_scope_queries: int
    recall_at_k: float
    mrr: float
    abstention_accuracy: float
    false_abstention_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    per_query: tuple[QueryEvalResult, ...]

