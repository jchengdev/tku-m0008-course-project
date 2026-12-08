import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from qdrant_client.models import Sample, SampleQuery

from src.rag_debug import DEBUG_VECTOR_SAMPLE_SIZE, get_index_debug_samples


class QdrantDebugSampleTests(unittest.TestCase):
    def test_reads_ten_random_points_with_payload_and_vectors(self):
        points = [
            SimpleNamespace(
                id=f"point-{index}",
                payload={
                    "page_content": f"chunk {index}",
                    "metadata": {
                        "source": f"https://example.tw/{index}",
                        "title": f"Document {index}",
                    },
                },
                vector=[float(index), 0.5],
            )
            for index in range(DEBUG_VECTOR_SAMPLE_SIZE)
        ]
        client = Mock()
        client.query_points.return_value.points = points
        vectorstore = SimpleNamespace(
            client=client,
            collection_name="test-collection",
        )

        samples = get_index_debug_samples(vectorstore)

        client.query_points.assert_called_once_with(
            collection_name="test-collection",
            query=SampleQuery(sample=Sample.RANDOM),
            limit=10,
            with_payload=True,
            with_vectors=True,
        )
        self.assertEqual(len(samples), 10)
        self.assertEqual(samples[0]["id"], "point-0")
        self.assertEqual(samples[0]["content"], "chunk 0")
        self.assertEqual(samples[0]["embedding"], [0.0, 0.5])

    def test_returns_fewer_than_ten_when_collection_has_fewer_points(self):
        client = Mock()
        client.query_points.return_value.points = [
            SimpleNamespace(id="only-point", payload={}, vector=[1.0])
        ]
        vectorstore = SimpleNamespace(client=client, collection_name="small")

        samples = get_index_debug_samples(vectorstore)

        self.assertEqual(len(samples), 1)


if __name__ == "__main__":
    unittest.main()
