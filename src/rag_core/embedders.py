"""Embedders modulares (ABC) optimizados para CPU sin GPU requerida."""

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence
import math

import numpy as np
from numpy.typing import NDArray

from rag_core.preprocessing import tokenize


def l2_normalize_rows(matrix: NDArray[np.float32]) -> NDArray[np.float32]:
    if matrix.size == 0:
        return matrix.astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return (matrix / safe_norms).astype(np.float32)


class BaseEmbedder(ABC):
    """Interfaz abstracta para vectorizadores de texto."""

    name: str = 'base'

    @abstractmethod
    def fit(self, texts: Sequence[str]) -> 'BaseEmbedder':
        """Ajusta vocabulario o proyecciones sobre el corpus."""

    @abstractmethod
    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Codifica una secuencia de textos en matriz float32 normalizada L2."""

    def fit_encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """Ajusta el embedder y devuelve la matriz de embeddings del corpus."""
        return self.fit(texts).encode(texts)


class TfidfSparseEmbedder(BaseEmbedder):
    """Vectorizador TF-IDF sublineal con bigramas en NumPy puro (0 descargas, ultra rápido en CPU)."""

    def __init__(
        self,
        *,
        include_bigrams: bool = True,
        sublinear_tf: bool = True,
        min_df: int = 1,
    ) -> None:
        self.name = 'tfidf_sparse'
        self.include_bigrams = include_bigrams
        self.sublinear_tf = sublinear_tf
        self.min_df = min_df
        self._vocab: dict[str, int] = {}
        self._idf: NDArray[np.float32] | None = None

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def fit(self, texts: Sequence[str]) -> 'TfidfSparseEmbedder':
        if not texts:
            raise ValueError('No se puede entrenar TfidfSparseEmbedder con corpus vacío.')

        doc_freq: Counter[str] = Counter()
        for text in texts:
            unique_tokens = set(
                tokenize(
                    text,
                    remove_stopwords=True,
                    include_bigrams=self.include_bigrams,
                )
            )
            doc_freq.update(unique_tokens)

        kept_terms = sorted(
            term for term, df in doc_freq.items() if df >= self.min_df
        )
        self._vocab = {
            term: idx for idx, term in enumerate(kept_terms)
        }

        n_docs = len(texts)
        idf = np.zeros(len(self._vocab), dtype=np.float32)
        for term, idx in self._vocab.items():
            idf[idx] = math.log((1.0 + n_docs) / (1.0 + doc_freq[term])) + 1.0
        self._idf = idf
        return self

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        if self._idf is None:
            raise RuntimeError('El embedder debe entrenarse con fit() antes de encode().')
        if not texts:
            return np.zeros((0, len(self._vocab)), dtype=np.float32)

        mat = np.zeros((len(texts), len(self._vocab)), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            counts = Counter(
                tokenize(text, remove_stopwords=True, include_bigrams=self.include_bigrams)
            )
            for term, count in counts.items():
                col_idx = self._vocab.get(term)
                if col_idx is not None:
                    tf = (1.0 + math.log(count)) if self.sublinear_tf else float(count)
                    mat[row_idx, col_idx] = tf * self._idf[col_idx]

        return l2_normalize_rows(mat)


class LsaDenseEmbedder(BaseEmbedder):
    """Embedder denso vía SVD truncado sobre TF-IDF (LSA) en NumPy puro para CPU."""

    def __init__(self, *, n_components: int = 64, include_bigrams: bool = True) -> None:
        if n_components <= 0:
            raise ValueError('n_components debe ser positivo.')
        self.name = f'lsa_dense_{n_components}d'
        self.n_components = n_components
        self._tfidf = TfidfSparseEmbedder(include_bigrams=include_bigrams, sublinear_tf=True)
        self._projection: NDArray[np.float32] | None = None

    def fit(self, texts: Sequence[str]) -> 'LsaDenseEmbedder':
        tfidf_matrix = self._tfidf.fit_encode(texts)
        if tfidf_matrix.shape[1] == 0:
            self._projection = np.zeros((0, 0), dtype=np.float32)
            return self

        _, _, vt = np.linalg.svd(tfidf_matrix, full_matrices=False)
        k = min(self.n_components, vt.shape[0])
        self._projection = vt[:k].T.astype(np.float32)
        return self

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        if self._projection is None:
            raise RuntimeError('LsaDenseEmbedder debe entrenarse con fit() antes de encode().')
        tfidf_matrix = self._tfidf.encode(texts)
        if self._projection.size == 0:
            return np.zeros((len(texts), 0), dtype=np.float32)
        dense = tfidf_matrix @ self._projection
        return l2_normalize_rows(dense)