import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document
from qdrant_client.models import CollectionStatus, Distance, VectorParams

from src.auth import resolve_bge_embedding_config
from src.config import (
    BGE_COLLECTION,
    BGE_EMBEDDING_DIMENSIONS,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    QDRANT_COLLECTION,
)
from src.rag import _format_docs
from src.retrieval.bge import (
    LocalBGEM3Embeddings,
    RemoteBGEM3Embeddings,
    list_bge_collections,
)
from src.retrieval.collections import (
    get_collection_summary,
    list_compatible_collections,
)
from src.retrieval.gemini_pdf import get_gemini_pdf_resources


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


class GeminiPDFEmbeddingTests(unittest.TestCase):
    def test_pdf_index_uses_gemini_embedding_model_with_qdrant_storage(self):
        credentials = SimpleNamespace(api_key="test-key")
        selected_collection = "another-gemini-collection"
        sync_mock = unittest.mock.Mock()
        with (
            tempfile.TemporaryDirectory() as temp_dir,
            patch("src.retrieval.gemini_pdf.PDF_DIRECTORY", Path(temp_dir)),
            patch(
                "src.retrieval.gemini_pdf.GoogleGenerativeAIEmbeddings"
            ) as embeddings_factory,
            patch("src.retrieval.gemini_pdf.QdrantClient") as qdrant_factory,
            patch(
                "src.retrieval.gemini_pdf.QdrantVectorStore"
            ) as vectorstore_factory,
            patch(
                "src.retrieval.gemini_pdf._sync_pdf_documents",
                sync_mock,
            ),
        ):
            qdrant_factory.return_value.collection_exists.return_value = False
            embeddings = embeddings_factory.return_value
            vectorstore = vectorstore_factory.return_value

            actual_embeddings, actual_vectorstore, indexed_files = (
                get_gemini_pdf_resources.__wrapped__(
                    "api-key",
                    credentials,
                    selected_collection,
                    (),
                )
            )

        embeddings_factory.assert_called_once_with(
            model=EMBEDDING_MODEL,
            google_api_key="api-key",
        )
        vectorstore_factory.assert_called_once_with(
            client=qdrant_factory.return_value,
            collection_name=selected_collection,
            embedding=embeddings,
        )
        qdrant_factory.return_value.create_collection.assert_called_once_with(
            collection_name=selected_collection,
            vectors_config=VectorParams(
                size=EMBEDDING_DIMENSIONS,
                distance=Distance.COSINE,
            ),
        )
        sync_mock.assert_called_once_with(
            vectorstore,
            [],
            cleanup_stale_documents=False,
        )
        self.assertIs(actual_embeddings, embeddings)
        self.assertIs(actual_vectorstore, vectorstore)
        self.assertEqual(indexed_files, [])


class RemoteBGEM3EmbeddingsTests(unittest.TestCase):
    class FakeResponse:
        def __init__(self, body: bytes) -> None:
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            del _args

        def read(self) -> bytes:
            return self.body

    def test_sends_bearer_auth_and_parses_modal_response(self):
        vector = [0.25] * BGE_EMBEDDING_DIMENSIONS
        response = self.FakeResponse(
            json.dumps({"embeddings": [vector]}).encode("utf-8")
        )
        embeddings = RemoteBGEM3Embeddings(
            "https://workspace--bge-embed.modal.run",
            "test-token",
        )

        with patch("src.retrieval.bge.urlopen", return_value=response) as urlopen_mock:
            result = embeddings.embed_query("question")

        self.assertEqual(result, vector)
        request = urlopen_mock.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer test-token")
        self.assertEqual(json.loads(request.data), {"texts": ["question"]})

    def test_rejects_wrong_embedding_dimensions(self):
        response = self.FakeResponse(
            json.dumps({"embeddings": [[1.0, 2.0]]}).encode("utf-8")
        )
        embeddings = RemoteBGEM3Embeddings(
            "https://workspace--bge-embed.modal.run",
            "test-token",
        )

        with (
            patch("src.retrieval.bge.urlopen", return_value=response),
            self.assertRaisesRegex(RuntimeError, "1024 dimensions"),
        ):
            embeddings.embed_query("question")

    def test_remote_documents_are_sent_in_batches_of_eight(self):
        vectors = [[float(index)] * BGE_EMBEDDING_DIMENSIONS for index in range(9)]
        responses = [
            self.FakeResponse(
                json.dumps({"embeddings": vectors[:8]}).encode("utf-8")
            ),
            self.FakeResponse(
                json.dumps({"embeddings": vectors[8:]}).encode("utf-8")
            ),
        ]
        embeddings = RemoteBGEM3Embeddings(
            "https://workspace--bge-embed.modal.run",
            "test-token",
        )

        with patch("src.retrieval.bge.urlopen", side_effect=responses) as urlopen_mock:
            result = embeddings.embed_documents([f"text-{i}" for i in range(9)])

        self.assertEqual(len(result), 9)
        self.assertEqual(urlopen_mock.call_count, 2)


class BGEEmbeddingConfigTests(unittest.TestCase):
    def test_remote_mode_requires_https_url_and_api_key(self):
        settings = {
            "BGE_EMBEDDING_BACKEND": "remote",
            "BGE_EMBEDDING_ENDPOINT_URL": "http://example.test/embed",
            "BGE_EMBEDDING_API_KEY": "test-token",
        }
        with (
            patch("src.auth._resolve_setting", side_effect=settings.get),
            self.assertRaisesRegex(ValueError, "HTTPS URL"),
        ):
            resolve_bge_embedding_config()

        settings["BGE_EMBEDDING_ENDPOINT_URL"] = (
            "https://workspace--bge-embed.modal.run"
        )
        settings["BGE_EMBEDDING_API_KEY"] = ""
        with (
            patch("src.auth._resolve_setting", side_effect=settings.get),
            self.assertRaisesRegex(ValueError, "BGE_EMBEDDING_API_KEY"),
        ):
            resolve_bge_embedding_config()

    def test_rejects_unknown_backend(self):
        with (
            patch("src.auth._resolve_setting", return_value="gemini"),
            self.assertRaisesRegex(ValueError, "local.*remote"),
        ):
            resolve_bge_embedding_config()


class BGECollectionListingTests(unittest.TestCase):
    def test_lists_only_compatible_collections_with_default_first(self):
        collection_names = [
            "other-bge",
            BGE_COLLECTION,
            "gemini-index",
            "wrong-distance",
        ]
        vector_configs = {
            "other-bge": VectorParams(size=1024, distance=Distance.COSINE),
            BGE_COLLECTION: VectorParams(size=1024, distance=Distance.COSINE),
            "gemini-index": VectorParams(size=3072, distance=Distance.COSINE),
            "wrong-distance": VectorParams(size=1024, distance=Distance.DOT),
        }
        client = unittest.mock.Mock()
        client.get_collections.return_value.collections = [
            SimpleNamespace(name=name) for name in collection_names
        ]
        client.get_collection.side_effect = lambda name: SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(vectors=vector_configs[name])
            )
        )

        with patch("src.retrieval.collections.QdrantClient", return_value=client):
            collections = list_bge_collections(
                SimpleNamespace(api_key="test-key")
            )

        self.assertEqual(collections, [BGE_COLLECTION, "other-bge"])
        client.close.assert_called_once()

    def test_lists_gemini_compatible_collections_with_default_first(self):
        names = ["other-gemini", QDRANT_COLLECTION, "bge-index"]
        vector_configs = {
            "other-gemini": VectorParams(
                size=EMBEDDING_DIMENSIONS,
                distance=Distance.COSINE,
            ),
            QDRANT_COLLECTION: VectorParams(
                size=EMBEDDING_DIMENSIONS,
                distance=Distance.COSINE,
            ),
            "bge-index": VectorParams(
                size=BGE_EMBEDDING_DIMENSIONS,
                distance=Distance.COSINE,
            ),
        }
        client = unittest.mock.Mock()
        client.get_collections.return_value.collections = [
            SimpleNamespace(name=name) for name in names
        ]
        client.get_collection.side_effect = lambda name: SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(vectors=vector_configs[name])
            )
        )

        with patch("src.retrieval.collections.QdrantClient", return_value=client):
            collections = list_compatible_collections(
                SimpleNamespace(api_key="test-key"),
                EMBEDDING_DIMENSIONS,
                default_collection=QDRANT_COLLECTION,
            )

        self.assertEqual(collections, [QDRANT_COLLECTION, "other-gemini"])
        client.close.assert_called_once()

    def test_includes_missing_default_but_not_incompatible_existing_default(self):
        client = unittest.mock.Mock()
        client.get_collections.return_value.collections = []

        with patch("src.retrieval.collections.QdrantClient", return_value=client):
            collections = list_compatible_collections(
                SimpleNamespace(api_key="test-key"),
                EMBEDDING_DIMENSIONS,
                default_collection=QDRANT_COLLECTION,
                include_missing_default=True,
            )

        self.assertEqual(collections, [QDRANT_COLLECTION])

        client.get_collections.return_value.collections = [
            SimpleNamespace(name=QDRANT_COLLECTION)
        ]
        client.get_collection.return_value = SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors=VectorParams(
                        size=BGE_EMBEDDING_DIMENSIONS,
                        distance=Distance.COSINE,
                    )
                )
            )
        )
        with patch("src.retrieval.collections.QdrantClient", return_value=client):
            collections = list_compatible_collections(
                SimpleNamespace(api_key="test-key"),
                EMBEDDING_DIMENSIONS,
                default_collection=QDRANT_COLLECTION,
                include_missing_default=True,
            )

        self.assertEqual(collections, [])


class QdrantCollectionSummaryTests(unittest.TestCase):
    def test_returns_point_vector_and_index_statistics(self):
        client = unittest.mock.Mock()
        client.collection_exists.return_value = True
        client.count.return_value.count = 128
        client.get_collection.return_value = SimpleNamespace(
            indexed_vectors_count=96,
            status=CollectionStatus.GREEN,
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors=VectorParams(
                        size=EMBEDDING_DIMENSIONS,
                        distance=Distance.COSINE,
                    )
                )
            ),
        )

        with patch("src.retrieval.collections.QdrantClient", return_value=client):
            summary = get_collection_summary(
                SimpleNamespace(api_key="test-key"),
                QDRANT_COLLECTION,
            )

        self.assertIsNotNone(summary)
        self.assertEqual(summary.point_count, 128)
        self.assertEqual(summary.vector_dimensions, EMBEDDING_DIMENSIONS)
        self.assertEqual(summary.distance, "Cosine")
        self.assertEqual(summary.indexed_vectors_count, 96)
        self.assertEqual(summary.status, "green")
        client.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
