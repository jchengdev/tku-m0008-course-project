import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

from qdrant_client import QdrantClient

from ingestion import processor


class FakeEmbeddingModel:
    def encode(self, texts, **_kwargs):
        return {"dense_vecs": [[0.1] * processor.VECTOR_SIZE for _ in texts]}


class ProcessorTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.source = self.root / "records.jsonl"
        self.checkpoint = self.root / "progress.sqlite3"
        self.qdrant_path = self.root / "qdrant"
        self.config = processor.IngestionConfig(
            source=str(self.source),
            collection_name="test_bge_m3",
            chunk_size=100,
            chunk_overlap=0,
            embedding_batch_size=2,
            qdrant_batch_size=1,
            include_candidates=False,
        )

    def write_records(self, records):
        self.source.write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )

    def connect_qdrant(self, _url, _api_key):
        return QdrantClient(path=str(self.qdrant_path))

    def ingest(self, config=None):
        with patch.object(
            processor, "_connect_qdrant", side_effect=self.connect_qdrant
        ):
            return processor.ingest_corpus(
                config or self.config,
                "test-key",
                "http://localhost",
                checkpoint_path=self.checkpoint,
                model=FakeEmbeddingModel(),
            )

    def test_preview_excludes_unverified_candidates(self):
        self.write_records(
            [
                {"id": "official-1", "text": "official text", "section": "gov"},
                {"id": "candidate-1", "text": "candidate text", "section": "candidates"},
            ]
        )

        summary = processor.preview_corpus(self.config)

        self.assertEqual(summary.records, 2)
        self.assertEqual(summary.selected_records, 1)
        self.assertEqual(summary.skipped_candidates, 1)
        self.assertEqual(summary.chunks, 1)

    def test_exact_batch_boundary_and_checkpoint_skip(self):
        self.write_records(
            [{"id": "official-1", "text": "Short document.", "section": "gov"}]
        )

        first = self.ingest()
        second = self.ingest()

        self.assertEqual(first["indexed_records"], 1)
        self.assertEqual(first["chunks_upserted"], 1)
        self.assertEqual(second["indexed_records"], 0)
        self.assertEqual(second["skipped_records"], 1)
        self.assertEqual(second["chunks_upserted"], 0)

    def test_ingestion_reports_phases_and_chunk_progress(self):
        self.write_records(
            [{"id": "official-1", "text": "Short document.", "section": "gov"}]
        )
        updates = []
        with patch.object(
            processor, "_connect_qdrant", side_effect=self.connect_qdrant
        ):
            processor.ingest_corpus(
                self.config,
                "test-key",
                "http://localhost",
                checkpoint_path=self.checkpoint,
                model=FakeEmbeddingModel(),
                progress_callback=updates.append,
            )

        self.assertEqual(
            [update.phase for update in updates],
            ["connecting_qdrant", "embedding", "completed"],
        )
        self.assertEqual(updates[-1].chunks_completed, 1)
        self.assertEqual(updates[-1].chunks_embedded, 1)
        self.assertEqual(updates[-1].chunks_upserted, 1)

    def test_ingestion_reports_model_loading_before_connecting(self):
        self.write_records(
            [{"id": "official-1", "text": "Short document.", "section": "gov"}]
        )
        updates = []
        embedding_module = ModuleType("FlagEmbedding")
        embedding_module.BGEM3FlagModel = Mock(return_value=FakeEmbeddingModel())
        with (
            patch.dict(sys.modules, {"FlagEmbedding": embedding_module}),
            patch.object(
                processor, "_connect_qdrant", side_effect=self.connect_qdrant
            ),
        ):
            processor.ingest_corpus(
                self.config,
                "test-key",
                "http://localhost",
                checkpoint_path=self.checkpoint,
                progress_callback=updates.append,
            )

        self.assertEqual(
            [update.phase for update in updates],
            ["loading_model", "connecting_qdrant", "embedding", "completed"],
        )
        embedding_module.BGEM3FlagModel.assert_called_once_with(
            processor.MODEL_NAME,
            use_fp16=False,
        )

    def test_shorter_changed_record_removes_trailing_chunks(self):
        record = {"id": "official-1", "text": "word " * 60, "section": "gov"}
        self.write_records([record])
        self.ingest()

        record["text"] = "short"
        self.write_records([record])
        result = self.ingest()

        self.assertEqual(result["indexed_records"], 1)
        client = QdrantClient(path=str(self.qdrant_path))
        try:
            remaining = client.retrieve(
                collection_name=self.config.collection_name,
                ids=[
                    processor._point_id(self.config.collection_name, "official-1", 0),
                    processor._point_id(self.config.collection_name, "official-1", 1),
                ],
            )
        finally:
            client.close()
        self.assertEqual(len(remaining), 1)

    def test_chunk_setting_change_reindexes_and_removes_trailing_chunks(self):
        self.write_records(
            [{"id": "official-1", "text": "word " * 60, "section": "gov"}]
        )
        self.ingest()
        updated_config = replace(self.config, chunk_size=200)

        result = self.ingest(updated_config)

        self.assertEqual(result["indexed_records"], 1)
        client = QdrantClient(path=str(self.qdrant_path))
        try:
            remaining = client.retrieve(
                collection_name=self.config.collection_name,
                ids=[
                    processor._point_id(self.config.collection_name, "official-1", index)
                    for index in range(6)
                ],
            )
        finally:
            client.close()
        self.assertEqual(len(remaining), 2)

    def test_preview_reports_malformed_json(self):
        self.source.write_text('{"id": "broken"\n', encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Invalid JSON on line 1"):
            processor.preview_corpus(self.config)


if __name__ == "__main__":
    unittest.main()
