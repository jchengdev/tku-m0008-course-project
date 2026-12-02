from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client.models import Distance

from src.auth import QdrantCloudCredentials
from src.config import QDRANT_URL


@dataclass(frozen=True)
class CollectionSummary:
    point_count: int
    vector_dimensions: int | None
    distance: str | None
    indexed_vectors_count: int | None
    status: str


def list_compatible_collections(
    qdrant_credentials: QdrantCloudCredentials,
    dimensions: int,
    *,
    default_collection: str,
    include_missing_default: bool = False,
) -> list[str]:
    """List collections with one unnamed cosine vector of the requested size."""
    client = QdrantClient(
        url=QDRANT_URL,
        api_key=qdrant_credentials.api_key,
        prefer_grpc=False,
    )
    try:
        compatible_collections = []
        existing_collections = set()
        for collection in client.get_collections().collections:
            existing_collections.add(collection.name)
            info = client.get_collection(collection.name)
            vectors = info.config.params.vectors
            vector_config = vectors.get("") if isinstance(vectors, dict) else vectors
            if (
                vector_config is not None
                and vector_config.size == dimensions
                and vector_config.distance == Distance.COSINE
            ):
                compatible_collections.append(collection.name)
        if (
            include_missing_default
            and default_collection not in existing_collections
        ):
            compatible_collections.append(default_collection)
        return sorted(
            compatible_collections,
            key=lambda name: (name != default_collection, name.casefold()),
        )
    finally:
        client.close()


def get_collection_count(
    qdrant_credentials: QdrantCloudCredentials,
    collection_name: str,
) -> int:
    """Return the exact number of points in a collection, or zero if absent."""
    client = QdrantClient(
        url=QDRANT_URL,
        api_key=qdrant_credentials.api_key,
        prefer_grpc=False,
    )
    try:
        if not client.collection_exists(collection_name):
            return 0
        return client.count(collection_name=collection_name, exact=True).count
    finally:
        client.close()


def get_collection_summary(
    qdrant_credentials: QdrantCloudCredentials,
    collection_name: str,
) -> CollectionSummary | None:
    """Return compact collection statistics, or None if it does not exist."""
    client = QdrantClient(
        url=QDRANT_URL,
        api_key=qdrant_credentials.api_key,
        prefer_grpc=False,
    )
    try:
        if not client.collection_exists(collection_name):
            return None
        info = client.get_collection(collection_name)
        point_count = client.count(
            collection_name=collection_name,
            exact=True,
        ).count
        vectors = info.config.params.vectors
        vector_config = vectors.get("") if isinstance(vectors, dict) else vectors
        return CollectionSummary(
            point_count=point_count,
            vector_dimensions=(
                vector_config.size if vector_config is not None else None
            ),
            distance=(
                vector_config.distance.value if vector_config is not None else None
            ),
            indexed_vectors_count=info.indexed_vectors_count,
            status=info.status.value,
        )
    finally:
        client.close()


def validate_collection_vectors(
    client: QdrantClient,
    collection_name: str,
    dimensions: int,
) -> None:
    """Raise if an existing collection does not match the embedding vector shape."""
    info = client.get_collection(collection_name)
    vectors = info.config.params.vectors
    vector_config = vectors.get("") if isinstance(vectors, dict) else vectors
    if (
        vector_config is None
        or vector_config.size != dimensions
        or vector_config.distance != Distance.COSINE
    ):
        raise ValueError(
            f"Qdrant collection {collection_name!r} must use one unnamed "
            f"{dimensions}-dimensional cosine vector."
        )
