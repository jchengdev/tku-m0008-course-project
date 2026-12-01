from pathlib import Path

if __package__:
    from .processor import IngestionConfig
else:
    from processor import IngestionConfig

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_LOCAL_SOURCE = str(BASE_DIR / "data" / "crawled" / "scraped.jsonl")
DEFAULT_QDRANT_URL = (
    "https://fd3bcbe8-4444-406f-be6d-050db89a5e43.ap-northeast-2-0.aws.cloud.qdrant.io"
)
DEFAULT_COLLECTION = "tku_admin_scraped_bge_m3_v1"


def make_ingestion_config(
    *,
    source: str,
    collection: str,
    chunk_size: int,
    chunk_overlap: int,
    embedding_batch_size: int,
    qdrant_batch_size: int,
    include_candidates: bool,
) -> IngestionConfig:
    """Build the processing configuration from the UI's current values."""
    return IngestionConfig(
        source=source.strip(),
        collection_name=collection.strip(),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embedding_batch_size=embedding_batch_size,
        qdrant_batch_size=qdrant_batch_size,
        include_candidates=include_candidates,
    )
