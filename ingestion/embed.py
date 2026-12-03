
# ingestion/embed.py

import json
from pathlib import Path
from sentence_transformers import SentenceTransformer

# 1. Load our prepared chunks
project_root = Path(__file__).resolve().parents[1]

file_path = (
    project_root / "data" / "prepared" / "AG-28_v1.json"
)

with open(file_path, "r", encoding="utf-8") as f:
    records = json.load(f)

print("Number of chunks:", len(records))

# 2. Load the same model used for retrieval
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# 3. Generate embeddings
texts = [record["text"] for record in records]

embeddings = model.encode(
    texts,
    normalize_embeddings=True
)

# 4. Verify the result
print("Embedding shape:", embeddings.shape)

for record, embedding in zip(records, embeddings):
    print(
        record["chunk_id"],
        "->",
        embedding.shape
    )



from qdrant_client import QdrantClient, models

# Connect to our persistent Docker Qdrant server
client = QdrantClient(
    url="http://localhost:6333"
)

collection_name = "scientific_chunks_v1"

# Convert our 4 chunks into Qdrant points
points = []

for record, embedding in zip(records, embeddings):

    point = models.PointStruct(
        id=record["point_id"],
        vector=embedding.tolist(),
        payload=record
    )

    points.append(point)

# Count points before insertion
before = client.count(
    collection_name=collection_name,
    exact=True
).count

# Insert or update the points
client.upsert(
    collection_name=collection_name,
    points=points,
    wait=True
)

# Count points after insertion
after = client.count(
    collection_name=collection_name,
    exact=True
).count

print("Points before:", before)
print("Points after:", after)
print("Points processed:", len(points))
