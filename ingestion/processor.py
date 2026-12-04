import hashlib
import json
import sqlite3
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any
from uuid import NAMESPACE_URL, uuid5

import httpx
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException
from qdrant_client.models import (
    Distance,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

MODEL_NAME = "BAAI/bge-m3"
VECTOR_SIZE = 1024
CHECKPOINT_PATH = Path.home() / ".cache" / "tku-m0008-ingestion" / "progress.sqlite3"
QDRANT_UPSERT_MAX_ATTEMPTS = 5
QDRANT_UPSERT_RETRY_DELAYS = (1, 2, 4, 8)


@dataclass(frozen=True)
class IngestionConfig:
    source: str
    collection_name: str
    chunk_size: int
    chunk_overlap: int
    embedding_batch_size: int
    qdrant_batch_size: int
    include_candidates: bool


@dataclass
class CorpusSummary:
    records: int = 0
    selected_records: int = 0
    skipped_candidates: int = 0
    empty_records: int = 0
    text_characters: int = 0
    chunks: int = 0
    sections: Counter[str] = field(default_factory=Counter)


@dataclass(frozen=True)
class IngestionProgress:
    phase: str
    lines_read: int
    indexed_records: int
    skipped_records: int
    chunks_completed: int
    chunks_embedded: int
    chunks_upserted: int
    elapsed_seconds: float
    embedding_seconds: float
    retry_attempt: int = 0
    current_record_id: str | None = None
    current_batch_start: int | None = None
    current_batch_end: int | None = None
    current_record_chunks: int | None = None
    upload_batch_size: int = 0


class QdrantUpsertError(RuntimeError):
    """Raised when a transient Qdrant upsert error persists after retries."""


def _is_gcs_source(source: str) -> bool:
    return source.startswith("gs://")


@contextmanager
def open_jsonl_source(source: str) -> Iterator[IO[str]]:
    """Open a local JSONL file or a GCS object as a UTF-8 text stream."""
    if not _is_gcs_source(source):
        path = Path(source).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"JSONL source does not exist: {path}")
        with path.open("r", encoding="utf-8") as file:
            yield file
        return

    bucket_and_object = source[5:]
    bucket_name, separator, object_name = bucket_and_object.partition("/")
    if not separator or not bucket_name or not object_name:
        raise ValueError("GCS source must have the form gs://bucket-name/object-name")

    from google.cloud import storage

    blob = storage.Client().bucket(bucket_name).blob(object_name)
    if not blob.exists():
        raise FileNotFoundError(f"GCS object does not exist: {source}")
    with blob.open("r", encoding="utf-8") as file:
        yield file


def _read_records(file: IO[str]):
    for line_number, line in enumerate(file, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise TypeError(f"Expected a JSON object on line {line_number}.")
        if not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError(f"Missing string record id on line {line_number}.")
        if not isinstance(row.get("text"), str):
            raise TypeError(f"Missing string text field on line {line_number}.")
        yield line_number, row


def _make_splitter(config: IngestionConfig) -> RecursiveCharacterTextSplitter:
    if config.chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    if config.chunk_overlap < 0 or config.chunk_overlap >= config.chunk_size:
        raise ValueError("Chunk overlap must be non-negative and smaller than chunk size.")
    return RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )


def preview_corpus(
    config: IngestionConfig,
    progress_callback: Any | None = None,
) -> CorpusSummary:
    """Scan JSONL without embedding or writing to Qdrant."""
    splitter = _make_splitter(config)
    summary = CorpusSummary()
    with open_jsonl_source(config.source) as source_file:
        for line_number, row in _read_records(source_file):
            summary.records += 1
            section = str(row.get("section") or "unspecified")
            summary.sections[section] += 1
            text = row["text"].strip()
            if not text:
                summary.empty_records += 1
            if section == "candidates" and not config.include_candidates:
                summary.skipped_candidates += 1
            elif text:
                summary.selected_records += 1
                summary.text_characters += len(text)
                summary.chunks += len(splitter.split_text(text))
            if progress_callback and summary.records % 250 == 0:
                progress_callback(summary.records, line_number)
    return summary


def _state_key(config: IngestionConfig) -> str:
    identity = {
        "source": config.source,
        "collection": config.collection_name,
        "model": MODEL_NAME,
    }
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _processing_key(config: IngestionConfig) -> str:
    identity = {
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
    }
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode("utf-8")
    ).hexdigest()


def _open_checkpoint(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS processed_records (
            state_key TEXT NOT NULL,
            record_id TEXT NOT NULL,
            text_hash TEXT NOT NULL,
            config_key TEXT NOT NULL,
            chunk_count INTEGER NOT NULL,
            PRIMARY KEY (state_key, record_id)
        )
        """
    )
    columns = {
        row[1] for row in connection.execute("PRAGMA table_info(processed_records)")
    }
    if "config_key" not in columns:
        connection.execute(
            "ALTER TABLE processed_records ADD COLUMN config_key TEXT NOT NULL DEFAULT ''"
        )
    return connection


def clear_checkpoint(path: Path = CHECKPOINT_PATH) -> None:
    """Clear local resume state without changing the Qdrant collection."""
    if path.exists():
        path.unlink()


def _connect_qdrant(url: str, api_key: str) -> QdrantClient:
    client = QdrantClient(url=url, api_key=api_key, prefer_grpc=False)
    return client


def _ensure_collection(client: QdrantClient, collection_name: str) -> None:
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
    else:
        info = client.get_collection(collection_name)
        vectors = info.config.params.vectors
        if isinstance(vectors, dict):
            vector_config = vectors.get("")
        else:
            vector_config = vectors
        if (
            vector_config is None
            or vector_config.size != VECTOR_SIZE
            or vector_config.distance != Distance.COSINE
        ):
            raise ValueError(
                f"Collection {collection_name!r} must use one unnamed "
                f"{VECTOR_SIZE}-dimensional cosine vector for {MODEL_NAME}."
            )

    for field_name in ("metadata.source", "metadata.section", "metadata.record_id"):
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=PayloadSchemaType.KEYWORD,
        )


def _point_id(collection_name: str, record_id: str, chunk_index: int) -> str:
    return str(
        uuid5(
            NAMESPACE_URL,
            f"{collection_name}\0{record_id}\0{chunk_index}",
        )
    )


def _is_transient_network_error(error: Exception) -> bool:
    current: Exception | None = error
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if isinstance(current, httpx.TransportError):
            return True
        source = getattr(current, "source", None)
        current = (
            source
            if isinstance(source, Exception)
            else current.__cause__ or current.__context__
        )
    return False


def _upsert_with_retry(
    client: QdrantClient,
    collection_name: str,
    points: list[PointStruct],
    *,
    on_retry: Callable[[int], None] | None = None,
) -> None:
    for attempt in range(1, QDRANT_UPSERT_MAX_ATTEMPTS + 1):
        try:
            client.upsert(
                collection_name=collection_name,
                points=points,
                wait=True,
            )
            return
        except (httpx.TransportError, ResponseHandlingException) as exc:
            if not _is_transient_network_error(exc):
                raise
            if attempt == QDRANT_UPSERT_MAX_ATTEMPTS:
                raise QdrantUpsertError(
                    f"Qdrant upsert failed after {attempt} attempts due to a "
                    f"network error: {exc}"
                ) from exc
            delay = QDRANT_UPSERT_RETRY_DELAYS[attempt - 1]
            if on_retry:
                on_retry(attempt)
            time.sleep(delay)


def _metadata(row: dict[str, Any], text_hash: str, chunk_index: int) -> dict[str, Any]:
    return {
        "source": str(row.get("final_url") or row.get("url") or "Unknown"),
        "record_id": str(row["id"]),
        "record_hash": text_hash,
        "chunk_index": chunk_index,
        "title": str(row.get("title") or ""),
        "section": str(row.get("section") or "unspecified"),
        "kind": str(row.get("kind") or ""),
        "type": str(row.get("type") or ""),
        "lang": str(row.get("lang") or ""),
        "crawled_at": str(row.get("crawled_at") or ""),
    }


def ingest_corpus(
    config: IngestionConfig,
    api_key: str,
    qdrant_url: str,
    *,
    progress_callback: Callable[[IngestionProgress], None] | None = None,
    checkpoint_path: Path = CHECKPOINT_PATH,
    model: Any | None = None,
) -> dict[str, int]:
    """Embed and upsert selected JSONL records to a dedicated Qdrant collection."""
    if config.embedding_batch_size <= 0 or config.qdrant_batch_size <= 0:
        raise ValueError("Batch sizes must be greater than zero.")
    splitter = _make_splitter(config)
    started_at = time.monotonic()
    embedding_started_at: float | None = None
    last_progress_at = 0.0
    last_phase = ""
    chunks_completed = 0
    chunks_embedded = 0
    stats = {"indexed_records": 0, "skipped_records": 0, "chunks_upserted": 0}
    line_count = 0

    def report_progress(
        phase: str,
        *,
        force: bool = False,
        retry_attempt: int = 0,
        current_record_id: str | None = None,
        current_batch_start: int | None = None,
        current_batch_end: int | None = None,
        current_record_chunks: int | None = None,
        upload_batch_size: int = 0,
    ) -> None:
        nonlocal last_progress_at, last_phase
        if not progress_callback:
            return
        now = time.monotonic()
        if not force and phase == last_phase and now - last_progress_at < 1:
            return
        progress_callback(
            IngestionProgress(
                phase=phase,
                lines_read=line_count,
                indexed_records=stats["indexed_records"],
                skipped_records=stats["skipped_records"],
                chunks_completed=chunks_completed,
                chunks_embedded=chunks_embedded,
                chunks_upserted=stats["chunks_upserted"],
                elapsed_seconds=now - started_at,
                embedding_seconds=(
                    now - embedding_started_at if embedding_started_at else 0.0
                ),
                retry_attempt=retry_attempt,
                current_record_id=current_record_id,
                current_batch_start=current_batch_start,
                current_batch_end=current_batch_end,
                current_record_chunks=current_record_chunks,
                upload_batch_size=upload_batch_size,
            )
        )
        last_progress_at = now
        last_phase = phase

    if model is None:
        report_progress("loading_model", force=True)
        from FlagEmbedding import BGEM3FlagModel

        model = BGEM3FlagModel(MODEL_NAME, use_fp16=False)
    report_progress("connecting_qdrant", force=True)

    client = _connect_qdrant(qdrant_url, api_key)
    _ensure_collection(client, config.collection_name)
    state_key = _state_key(config)
    processing_key = _processing_key(config)
    state = _open_checkpoint(checkpoint_path)
    pending_points: list[PointStruct] = []
    pending_by_record: Counter[str] = Counter()
    pending_records: dict[str, tuple[str, int, int, int]] = {}

    def flush() -> None:
        if not pending_points:
            return
        report_progress(
            "uploading",
            force=True,
            upload_batch_size=len(pending_points),
        )
        _upsert_with_retry(
            client,
            config.collection_name,
            pending_points,
            on_retry=lambda attempt: report_progress(
                "retrying_upsert",
                force=True,
                retry_attempt=attempt,
                upload_batch_size=len(pending_points),
            ),
        )
        stats["chunks_upserted"] += len(pending_points)
        for record_id, flushed_count in pending_by_record.items():
            text_hash, chunk_count, old_chunk_count, already_flushed = pending_records[
                record_id
            ]
            already_flushed += flushed_count
            pending_records[record_id] = (
                text_hash,
                chunk_count,
                old_chunk_count,
                already_flushed,
            )
            if already_flushed == chunk_count:
                extra_indices = range(chunk_count, old_chunk_count)
                extra_ids = [
                    _point_id(config.collection_name, record_id, index)
                    for index in extra_indices
                ]
                if extra_ids:
                    client.delete(
                        collection_name=config.collection_name,
                        points_selector=extra_ids,
                        wait=True,
                    )
                state.execute(
                    """
                    INSERT INTO processed_records
                        (state_key, record_id, text_hash, config_key, chunk_count)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(state_key, record_id) DO UPDATE SET
                        text_hash = excluded.text_hash,
                        config_key = excluded.config_key,
                        chunk_count = excluded.chunk_count
                    """,
                    (state_key, record_id, text_hash, _processing_key(config), chunk_count),
                )
                state.commit()
                pending_records.pop(record_id)
        pending_points.clear()
        pending_by_record.clear()

    try:
        with open_jsonl_source(config.source) as source_file:
            for line_number, row in _read_records(source_file):
                line_count += 1
                section = str(row.get("section") or "unspecified")
                record_id = str(row["id"])
                stored = state.execute(
                    """
                    SELECT text_hash, chunk_count, config_key FROM processed_records
                    WHERE state_key = ? AND record_id = ?
                    """,
                    (state_key, record_id),
                ).fetchone()
                if section == "candidates" and not config.include_candidates:
                    if stored:
                        stale_ids = [
                            _point_id(config.collection_name, record_id, index)
                            for index in range(int(stored[1]))
                        ]
                        if stale_ids:
                            client.delete(
                                collection_name=config.collection_name,
                                points_selector=stale_ids,
                                wait=True,
                            )
                        state.execute(
                            """
                            DELETE FROM processed_records
                            WHERE state_key = ? AND record_id = ?
                            """,
                            (state_key, record_id),
                        )
                        state.commit()
                    stats["skipped_records"] += 1
                    continue
                text = row["text"].strip()
                if not text:
                    if stored:
                        stale_ids = [
                            _point_id(config.collection_name, record_id, index)
                            for index in range(int(stored[1]))
                        ]
                        if stale_ids:
                            client.delete(
                                collection_name=config.collection_name,
                                points_selector=stale_ids,
                                wait=True,
                            )
                        state.execute(
                            """
                            DELETE FROM processed_records
                            WHERE state_key = ? AND record_id = ?
                            """,
                            (state_key, record_id),
                        )
                        state.commit()
                    stats["skipped_records"] += 1
                    continue

                text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if (
                    stored
                    and stored[0] == text_hash
                    and stored[2] == processing_key
                ):
                    stats["skipped_records"] += 1
                    chunks_completed += int(stored[1])
                    report_progress("embedding")
                    continue

                chunks = splitter.split_text(text)
                old_chunk_count = int(stored[1]) if stored else 0
                if not chunks:
                    stats["skipped_records"] += 1
                    continue
                pending_records[record_id] = (
                    text_hash,
                    len(chunks),
                    old_chunk_count,
                    0,
                )
                for start in range(0, len(chunks), config.embedding_batch_size):
                    chunk_batch = chunks[start : start + config.embedding_batch_size]
                    if embedding_started_at is None:
                        embedding_started_at = time.monotonic()
                    report_progress(
                        "embedding",
                        force=True,
                        current_record_id=record_id,
                        current_batch_start=start + 1,
                        current_batch_end=start + len(chunk_batch),
                        current_record_chunks=len(chunks),
                    )
                    encoded = model.encode(
                        chunk_batch,
                        batch_size=config.embedding_batch_size,
                        max_length=8192,
                        return_dense=True,
                        return_sparse=False,
                        return_colbert_vecs=False,
                    )["dense_vecs"]
                    chunks_embedded += len(chunk_batch)
                    chunks_completed += len(chunk_batch)
                    for local_index, (chunk, vector) in enumerate(
                        zip(chunk_batch, encoded, strict=True), start=start
                    ):
                        pending_points.append(
                            PointStruct(
                                id=_point_id(
                                    config.collection_name,
                                    record_id,
                                    local_index,
                                ),
                                vector=[float(value) for value in vector],
                                payload={
                                    "page_content": chunk,
                                    "metadata": _metadata(row, text_hash, local_index),
                                },
                            )
                        )
                        pending_by_record[record_id] += 1
                        if len(pending_points) >= config.qdrant_batch_size:
                            flush()
                    report_progress("embedding")
                stats["indexed_records"] += 1

                if stats["indexed_records"] % 25 == 0:
                    report_progress("embedding")
        flush()
    finally:
        state.close()
        client.close()

    report_progress("completed", force=True)
    return stats
