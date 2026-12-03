
import json
from pathlib import Path

from main import get_retriever


# Load our golden evaluation dataset
golden_path = Path(__file__).with_name("golden_set.json")

with open(golden_path, "r", encoding="utf-8") as f:
    golden_set = json.load(f)


# Load our existing retriever once
retriever = get_retriever()

K = 3

recall_scores = []
reciprocal_ranks = []

for case in golden_set:

    question = case["question"]
    relevant_ids = set(case["relevant_chunk_ids"])

    # Retrieve the top K chunks
    chunks = retriever.search(
        question=question,
        crop=case["crop"],
        top_k=K
    )

    retrieved_ids = [
        chunk.chunk_id for chunk in chunks
    ]

    # Recall@K
    hits = relevant_ids.intersection(retrieved_ids)

    recall = len(hits) / len(relevant_ids)

    # Reciprocal rank of the first relevant chunk
    rr = 0.0

    for rank, chunk_id in enumerate(
        retrieved_ids, start=1
    ):
        if chunk_id in relevant_ids:
            rr = 1.0 / rank
            break

    recall_scores.append(recall)
    reciprocal_ranks.append(rr)

    print(f"\nQuestion: {case['id']}")
    print("Expected:", sorted(relevant_ids))
    print("Retrieved:", retrieved_ids)
    print(f"Recall@{K}: {recall:.3f}")
    print(f"RR@{K}: {rr:.3f}")


# Aggregate metrics across all questions
mean_recall = sum(recall_scores) / len(recall_scores)
mrr = sum(reciprocal_ranks) / len(reciprocal_ranks)

print("\n===== RETRIEVAL EVALUATION =====")
print("Questions evaluated:", len(golden_set))
print(f"Mean Recall@{K}: {mean_recall:.3f}")

# Retrieval regression quality gates
MIN_RECALL_AT_3 = 1.0
MIN_MRR_AT_3 = 1.0

recall_passed = mean_recall >= MIN_RECALL_AT_3
mrr_passed = mrr >= MIN_MRR_AT_3

print("\n===== RETRIEVAL QUALITY GATE =====")
print("Recall@3 passed:", recall_passed)
print("MRR@3 passed:", mrr_passed)

if not (recall_passed and mrr_passed):
    print("RETRIEVAL QUALITY GATE FAILED")
    raise SystemExit(1)

print("RETRIEVAL QUALITY GATE PASSED")

