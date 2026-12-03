
import json
import hashlib
from uuid import uuid5, NAMESPACE_URL
from pathlib import Path

root = Path(__file__).resolve().parents[1]

source = root / "data/prepared/AG-28_v1.json"
destination = root / "data/prepared/AG-28_v2.json"

records = json.loads(source.read_text(encoding="utf-8"))

for index, record in enumerate(records, start=1):

    # New document version
    record["document_version"] = 2

    # Version-specific chunk ID
    record["chunk_id"] = f"AG-28_v2_c{index:03d}"

    # Deterministic point ID for this version
    key = f"AG-28:v2:{record['chunking_version']}:{index}"
    record["point_id"] = str(uuid5(NAMESPACE_URL, key))

    # Simulate a correction to paragraph 3
    if index == 3:
        record["text"] = (
            "The revised AG-28 report used LC-MS "
            "to analyze DON contamination in wheat."
        )

    # Recalculate the content hash
    record["content_hash"] = hashlib.sha256(
        record["text"].encode("utf-8")
    ).hexdigest()

destination.write_text(
    json.dumps(records, indent=2),
    encoding="utf-8"
)

print("Prepared document:", destination.name)
print("Document version:", records[0]["document_version"])
print("Chunks:", len(records))

for record in records:
    print(record["chunk_id"])
