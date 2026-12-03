
import json
from pathlib import Path
from qdrant_client import QdrantClient

root = Path(__file__).resolve().parents[1]

def load_ids(version):
    path = root / f"data/prepared/AG-28_v{version}.json"
    records = json.loads(path.read_text(encoding="utf-8"))
    return [record["point_id"] for record in records]

v1_ids = load_ids(1)
v2_ids = load_ids(2)

client = QdrantClient(url="http://localhost:6333")
collection = "scientific_chunks_v1"

# Safety check: both versions must exist
existing = client.retrieve(
    collection_name=collection,
    ids=v1_ids + v2_ids,
    with_payload=False,
    with_vectors=False
)

if len(v1_ids) != 4 or len(v2_ids) != 4 or len(existing) != 8:
    raise RuntimeError("Expected all 8 AG-28 points to exist")

# 1. Deactivate the old version
client.set_payload(
    collection_name=collection,
    payload={"is_searchable": False},
    points=v1_ids,
    wait=True
)

# 2. Activate the new version
client.set_payload(
    collection_name=collection,
    payload={"is_searchable": True},
    points=v2_ids,
    wait=True
)

print("AG-28 v1 deactivated:", len(v1_ids))
print("AG-28 v2 activated:", len(v2_ids))

print(
    "Total Qdrant points:",
    client.count(
        collection_name=collection,
        exact=True
    ).count
)
