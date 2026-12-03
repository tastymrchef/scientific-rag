
from uuid import uuid5, NAMESPACE_DNS
from qdrant_client import QdrantClient

client = QdrantClient(url="http://localhost:6333")
collection = "scientific_chunks_v1"

point_id = str(
    uuid5(NAMESPACE_DNS, "AG-30_v1_c001")
)

# Retrieve the original point
points = client.retrieve(
    collection_name=collection,
    ids=[point_id],
    with_payload=True,
    with_vectors=False
)

if len(points) != 1:
    raise RuntimeError("AG-30 point not found")

payload = points[0].payload or {}

if payload.get("chunk_id") != "AG-30_v1_c001":
    raise RuntimeError("Unexpected chunk ID")

original_text = payload["text"]

# Introduce a temporary modification
modified_text = (
    original_text + " Temporary content drift test."
)

try:
    client.set_payload(
        collection_name=collection,
        payload={"text": modified_text},
        points=[point_id],
        wait=True
    )

    print("Temporary content drift introduced.")
    print("Chunk ID unchanged:", payload["chunk_id"])

    input(
        "Check /health/index/content, "
        "then press Enter to restore..."
    )

finally:
    # Restore the original text
    client.set_payload(
        collection_name=collection,
        payload={"text": original_text},
        points=[point_id],
        wait=True
    )

    print("Original text restored.")
