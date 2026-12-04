import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

import httpx
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException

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
        events = []

        class TrackingEmbeddingModel(FakeEmbeddingModel):
            def encode(self, texts, **kwargs):
                events.append("encode")
                return super().encode(texts, **kwargs)

        def record_progress(update):
            updates.append(update)
            events.append(update)

        with patch.object(
            processor, "_connect_qdrant", side_effect=self.connect_qdrant
        ):
            processor.ingest_corpus(
                self.config,
                "test-key",
                "http://localhost",
                checkpoint_path=self.checkpoint,
                model=TrackingEmbeddingModel(),
                progress_callback=record_progress,
            )

        self.assertEqual(
            [update.phase for update in updates],
            [
                "connecting_qdrant",
                "embedding",
                "uploading",
                "embedding",
                "completed",
            ],
        )
        self.assertEqual(updates[1].current_record_id, "official-1")
        self.assertEqual(updates[1].current_batch_start, 1)
        self.assertEqual(updates[1].current_batch_end, 1)
        self.assertEqual(updates[1].current_record_chunks, 1)
        self.assertLess(events.index(updates[1]), events.index("encode"))
        self.assertEqual(updates[2].upload_batch_size, 1)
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
            [
                "loading_model",
                "connecting_qdrant",
                "embedding",
                "uploading",
                "embedding",
                "completed",
            ],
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

    def test_upsert_retries_wrapped_network_timeout_and_succeeds(self):
        client = Mock()
        client.upsert.side_effect = [
            ResponseHandlingException(httpx.WriteTimeout("write timed out")),
            None,
        ]
        points = [Mock()]
        retry_notifications = []

        with patch.object(processor.time, "sleep") as sleep:
            processor._upsert_with_retry(
                client,
                self.config.collection_name,
                points,
                on_retry=retry_notifications.append,
            )

        self.assertEqual(client.upsert.call_count, 2)
        self.assertIs(client.upsert.call_args_list[0].kwargs["points"], points)
        self.assertIs(client.upsert.call_args_list[1].kwargs["points"], points)
        self.assertEqual(retry_notifications, [1])
        sleep.assert_called_once_with(1)

    def test_upsert_stops_after_bounded_transient_retries(self):
        client = Mock()
        client.upsert.side_effect = ResponseHandlingException(
            httpx.WriteTimeout("write timed out")
        )

        with (
            patch.object(processor.time, "sleep") as sleep,
            self.assertRaises(processor.QdrantUpsertError),
        ):
            processor._upsert_with_retry(
                client,
                self.config.collection_name,
                [Mock()],
            )

        self.assertEqual(client.upsert.call_count, processor.QDRANT_UPSERT_MAX_ATTEMPTS)
        self.assertEqual(
            [call.args[0] for call in sleep.call_args_list],
            list(processor.QDRANT_UPSERT_RETRY_DELAYS),
        )

    def test_upsert_does_not_retry_non_network_response_handling_errors(self):
        client = Mock()
        client.upsert.side_effect = ResponseHandlingException(
            ValueError("invalid response")
        )

        with self.assertRaises(ResponseHandlingException):
            processor._upsert_with_retry(
                client,
                self.config.collection_name,
                [Mock()],
            )

        client.upsert.assert_called_once()

    def test_ingestion_resumes_after_upsert_failure_from_completed_record(self):
        self.write_records(
            [
                {"id": "official-1", "text": "First document.", "section": "gov"},
                {"id": "official-2", "text": "Second document.", "section": "gov"},
            ]
        )
        upsert_with_retry = processor._upsert_with_retry

        def fail_second_record(client, collection_name, points, *, on_retry=None):
            record_id = points[0].payload["metadata"]["record_id"]
            if record_id == "official-2":
                raise processor.QdrantUpsertError("temporary network failure")
            return upsert_with_retry(
                client,
                collection_name,
                points,
                on_retry=on_retry,
            )

        with (
            patch.object(
                processor,
                "_connect_qdrant",
                side_effect=self.connect_qdrant,
            ),
            patch.object(
                processor,
                "_upsert_with_retry",
                side_effect=fail_second_record,
            ),
            self.assertRaises(processor.QdrantUpsertError),
        ):
            processor.ingest_corpus(
                self.config,
                "test-key",
                "http://localhost",
                checkpoint_path=self.checkpoint,
                model=FakeEmbeddingModel(),
            )

        resumed = self.ingest()

        self.assertEqual(resumed["skipped_records"], 1)
        self.assertEqual(resumed["indexed_records"], 1)
        self.assertEqual(resumed["chunks_upserted"], 1)


if __name__ == "__main__":
    unittest.main()
