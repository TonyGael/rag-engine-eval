"""chunking basado en generadores (O(1) memoria por docuemnto) con solapamiento"""

from collections.abc import Iterable, Iterator
from rag_core.models import Chunk, Document

def chunk_document(document: Document, *, chunk_size: int= 420, overlap: int= 80) -> Iterator[Chunk]:
    """genera fragmentos de un documento respetando límites de palabra cuando es posible."""
    if chunk_size <= 0:
        raise ValueError("chunk_size debe ser mayor que 0.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap debe cumplir 0 <= overlap < chunk_size.")

    text = " ".join(document.content.split())
    n = len(text)
    if n == 0:
        return

    start = 0
    chunk_idx = 0
    while start < n:
        raw_end = min(start + chunk_size, n)
        end = raw_end

        if raw_end < n:
            # Retrocede hasta un espacio cercano para no cortar palabras a la mitad
            split_pos = text.rfind(" ", start + max(chunk_size // 2, 1), raw_end)
            if split_pos != -1:
                end = split_pos

        snippet = text[start:end].strip()
        if snippet:
            yield Chunk(
                chunk_id=f"{document.doc_id}::chunk_{chunk_idx}",
                doc_id=document.doc_id,
                title=document.title,
                text=snippet,
                chunk_index=chunk_idx,
                start_char=start,
                end_char=end,
                category=document.category,
            )
            chunk_idx += 1

        if end >= n:
            break

        next_start = max(end - overlap, start + 1)
        # Alinea el inicio al siguiente token si cayó en medio de una palabra
        if next_start > 0 and next_start < n and text[next_start - 1] != " ":
            space_after = text.find(" ", next_start)
            if space_after != -1 and space_after < end:
                next_start = space_after + 1
        start = next_start
    
def chunk_documents(
    documents: Iterable[Document],
    *,
    chunk_size: int= 420,
    overlap: int= 80,
    ) -> Iterator[Chunk]:
    """encadena generadores de chunks sobre un stream ierable de documentos."""
    for doc in documents:
        yield from chunk_document(doc, chunk_size=chunk_size, overlap=overlap)