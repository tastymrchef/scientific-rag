
import json
from pathlib import Path

from fastapi.testclient import TestClient
from main import app


golden_path = Path(__file__).with_name("golden_set.json")

with open(golden_path, "r", encoding="utf-8") as f:
    golden_set = json.load(f)


def normalize(text):
    return "".join(
        char for char in text.casefold()
        if char.isalnum()
    )


passed = 0

with TestClient(app) as client:

    for case in golden_set:

        response = client.post(
            "/ask",
            json={
                "question": case["question"],
                "crop": case["crop"],
                "top_k": 3
            }
        )

        if response.status_code != 200:
            print(case["id"], "FAILED:", response.status_code)
            continue

        result = response.json()

        # 1. Check expected answer status
        status_ok = (
            result["status"] == case["expected_status"]
        )

        # 2. Check expected answer keywords
        answer = normalize(result["answer"])

        keywords_ok = all(
            normalize(keyword) in answer
            for keyword in case["expected_keywords"]
        )

        # 3. Check supporting citations
        cited_ids = {
            citation["chunk_id"]
            for citation in result["citations"]
        }

        if case["expected_status"] == "answered":
            citation_ok = bool(
                cited_ids.intersection(
                    case["relevant_chunk_ids"]
                )
            )
        else:
            citation_ok = not cited_ids

        success = status_ok and keywords_ok and citation_ok
        passed += int(success)

        print(f"\n{case['id']}")
        print("Status:", result["status"])
        print("Answer:", result["answer"])
        print("Citations:", sorted(cited_ids))
        print("Status correct:", status_ok)
        print("Keywords correct:", keywords_ok)
        print("Citations correct:", citation_ok)
        print("PASS:", success)



print("\n===== GENERATION EVALUATION =====")

total = len(golden_set)
pass_rate = passed / total

print("Cases passed:", passed, "/", total)
print(f"Pass rate: {pass_rate:.1%}")

# All four golden regression cases must pass
MIN_PASS_RATE = 1.0

if pass_rate < MIN_PASS_RATE:
    print("QUALITY GATE FAILED")
    raise SystemExit(1)

print("QUALITY GATE PASSED")
