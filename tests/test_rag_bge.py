import unittest

from langchain_core.documents import Document

from src.rag import LocalBGEM3Embeddings, _format_docs


class FakeBGEM3Model:
    def __init__(self) -> None:
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((texts, kwargs))
        return {"dense_vecs": [[1, 2, 3] for _ in texts]}


class LocalBGEM3EmbeddingsTests(unittest.TestCase):
    def test_query_and_document_embeddings_use_dense_vectors(self):
        model = FakeBGEM3Model()
        embeddings = LocalBGEM3Embeddings(model)

        self.assertEqual(embeddings.embed_query("question"), [1.0, 2.0, 3.0])
        self.assertEqual(
            embeddings.embed_documents(["first", "second"]),
            [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]],
        )
        self.assertEqual(model.calls[0][0], ["question"])
        self.assertFalse(model.calls[0][1]["return_sparse"])
        self.assertFalse(model.calls[0][1]["return_colbert_vecs"])

    def test_empty_document_batch_returns_no_vectors(self):
        model = FakeBGEM3Model()
        embeddings = LocalBGEM3Embeddings(model)

        self.assertEqual(embeddings.embed_documents([]), [])
        self.assertEqual(model.calls, [])


class RetrievedDocumentFormattingTests(unittest.TestCase):
    def test_web_document_citation_includes_title_and_url(self):
        document = Document(
            page_content="Useful content",
            metadata={
                "source": "https://example.tw/policy",
                "title": "Policy page",
            },
        )

        self.assertEqual(
            _format_docs([document]),
            "[Source: Policy page — https://example.tw/policy]\nUseful content",
        )

    def test_pdf_document_citation_keeps_page_number(self):
        document = Document(
            page_content="Useful content",
            metadata={"source": "guide.pdf", "page": 0},
        )

        self.assertEqual(
            _format_docs([document]),
            "[Source: guide.pdf p.1]\nUseful content",
        )


if __name__ == "__main__":
    unittest.main()
