
import json
from pathlib import Path

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

root = Path(__file__).resolve().parents[1]
path = root / "data/prepared/AG-28_v2.json"

records = json.loads(path.read_text(encoding="utf-8"))

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

embeddings = model.encode(
    [record["text"] for record in records],
    normalize_embeddings=True
)

client = QdrantClient(url="http://localhost:6333")

points = []

for record, embedding in zip(records, embeddings):
    payload = {
        **record,
        "is_searchable": False
    }

    points.append(
        models.PointStruct(
            id=record["point_id"],
            vector=embedding.tolist(),
            payload=payload
        )
    )

client.upsert(
    collection_name="scientific_chunks_v1",
    points=points,
    wait=True
)

print("Version 2 chunks inserted:", len(points))
print(
    "Total Qdrant points:",
    client.count(
        collection_name="scientific_chunks_v1",
        exact=True
    ).count
)
