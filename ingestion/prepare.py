
# ingestion/prepare.py

import hashlib
import json

from pathlib import Path
from uuid import uuid5, NAMESPACE_URL


CHUNKING_VERSION = "paragraph-v1"


# Synthetic extracted document
document = {
    "document_id": "AG-28",
    "document_version": 1,
    "crop": "wheat",
    "pages": [
        {
            "page": 1,
            "paragraphs": [
                (
                    "Heavy rainfall during wheat "
                    "flowering increased Fusarium "
                    "infection risk."
                ),
                (
                    "Researchers monitored rainfall, "
                    "humidity and temperature "
                    "throughout the growing season."
                )
            ]
        },
        {
            "page": 2,
            "paragraphs": [
                (
                    "The study used HPLC to analyze "
                    "DON contamination in wheat."
                ),
                (
                    "The report did not provide an "
                    "exact DON concentration value."
                )
            ]
        }
    ]
}


def prepare_document(doc):
    records = []
    chunk_number = 0

    for page in doc["pages"]:
        for paragraph in page["paragraphs"]:

            text = " ".join(paragraph.split())

            if not text:
                continue

            chunk_number += 1

            chunk_id = (
                f"{doc['document_id']}_"
                f"v{doc['document_version']}_"
                f"c{chunk_number:03d}"
            )

            # Stable identifier for Qdrant
            identity = (
                f"scientific-rag:"
                f"{doc['document_id']}:"
                f"{doc['document_version']}:"
                f"{CHUNKING_VERSION}:"
                f"{chunk_number}"
            )

            point_id = str(
                uuid5(NAMESPACE_URL, identity)
            )

            content_hash = hashlib.sha256(
                text.encode("utf-8")
            ).hexdigest()

            records.append({
                "point_id": point_id,
                "chunk_id": chunk_id,
                "document_id": doc["document_id"],
                "document_version": doc[
                    "document_version"
                ],
                "page": page["page"],
                "crop": doc["crop"],
                "text": text,
                "content_hash": content_hash,
                "chunking_version": CHUNKING_VERSION
            })

    return records


records = prepare_document(document)

# Verify deterministic IDs
second_run = prepare_document(document)
assert records == second_run
assert len({r["point_id"] for r in records}) == len(records)

# Save prepared output
output_dir = Path("data/prepared")
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "AG-28_v1.json"

with output_file.open(
    "w", encoding="utf-8"
) as file:
    json.dump(records, file, indent=2)

print("Prepared chunks:", len(records))

for record in records:
    print(
        record["chunk_id"],
        "| page:", record["page"],
        "| hash:", record["content_hash"][:10]
    )

print("Saved to:", output_file)
