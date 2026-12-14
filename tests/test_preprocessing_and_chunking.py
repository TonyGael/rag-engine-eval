import unittest

from rag_core.chunking import chunk_document, chunk_documents
from rag_core.models import Document
from rag_core.preprocessing import normalize_text, tokenize, validate_query

class TestPreprocessingAndChunking(unittest.TestCase):
    def test_normalize_text_removes_accents_and_extra_spaces(self) -> None:
        raw = " Evaluación de modelos ágiles \n\t en Español!"
        self.assertEqual(normalize_text(raw), "evaluacion de modelos agiles en espanol!")
    
    def test_tokenize_removes_spanish_stopwords_and_adds_bigrams(self) -> None:
        tokens = tokenize("El modelo de lenguaje para la empresa", include_bigrams=True)
        self.assertIn("modelo", tokens)
        self.assertIn("lenguaje", tokens)
        self.assertIn("empresa", tokens)
        self.assertIn("modelo_lenguaje", tokens)
        self.assertNotIn("de", tokens)
        self.assertNotIn("la", tokens)
    
    def test_validate_query_guardrails(self) -> None:
        ok, reason = validate_query("¿Cómo funciona la VPN corporativa?")
        self.assertTrue(ok)
        self.assertIsNone(reason)
    
    def test_chunk_documents_streams_multiple_docs(self) -> None:
        docs = [
            Document(doc_id="D-A", title="A", content="Contenido breve documento A."),
            Document(doc_id="D-B", title="B", content="Contenido breve documento B."),
        ]
        chunks = list(chunk_documents(docs, chunk_size=200, overlap=20))
        self.assertEqual([c.doc_id for c in chunks], ["D-A", "D-B"])
    
    def test_chunk_document_generator_with_overlap(self) -> None:
        doc = Document(
            doc_id='D-1',
            title='Prueba',
            content=' '.join(f'palabra{i}' for i in range(60)),
        )
        chunks = list(chunk_document(doc, chunk_size=120, overlap=30))
        self.assertGreater
        self.assertGreater(len(chunks), 2)
        self.assertEqual(chunks[0].chunk_id, "D-1::chunk_0")
        self.assertEqual(chunks[1].chunk_id, "D-1::chunk_1")
        
        for idx, ch in enumerate(chunks):
            self.assertEqual(ch.chunk_index, idx)
            self.assertLessEqual(len(ch.text), 120)

if __name__ == '__main__':
    unittest.main()