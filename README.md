# rag-engine-eval

Motor modular de Recuperación Aumentada por Generación (RAG) en Python y NumPy, pensado para correr en CPU y evaluar recuperación y abstención fuera de dominio de forma offline.

## Estado actual

El repositorio se encuentra en desarrollo incremental. Módulos implementados hasta el momento:

- `src/rag_core/models.py`: dataclasses inmutables (`frozen=True, slots=True`) para documentos, chunks, resultados de búsqueda, respuestas y métricas de evaluación.
- `src/rag_core/preprocessing.py`: normalización Unicode (`NFKC`), limpieza de caracteres de control, eliminación de tildes, tokenización con stopwords en español y validación básica de consultas.
- `src/rag_core/chunking.py`: particionado de documentos mediante generadores (`yield`) con ventana deslizante, solapamiento y corte en límites de palabra.
- `src/rag_core/embedders.py`: interfaz `BaseEmbedder` (`ABC`), vectorizador `TfidfSparseEmbedder` con bigramas en NumPy puro, proyección densa `LsaDenseEmbedder` (SVD truncado) y wrapper opcional `SentenceTransformerEmbedder` fijado en CPU.

Próximos módulos a incorporar: `decorators.py`, `retriever.py`, `pipeline.py`, `evaluation.py` y `cli.py`.

## Requisitos

- Python 3.11 o superior
- `numpy >= 1.26.0`
- `pytest >= 8.0.0` (desarrollo)

## Instalación local

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'