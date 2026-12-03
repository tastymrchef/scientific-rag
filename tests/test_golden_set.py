
import json
from pathlib import Path


GOLDEN_PATH = (
    Path(__file__).resolve().parents[1]
    / "evaluation"
    / "golden_set.json"
)


def test_golden_dataset_contract():
    cases = json.loads(
        GOLDEN_PATH.read_text(encoding="utf-8")
    )

    assert len(cases) >= 4

    seen_ids = set()

    for case in cases:
        # Every test case needs a unique identity
        assert case["id"] not in seen_ids
        seen_ids.add(case["id"])

        # Required evaluation inputs
        assert case["question"].strip()
        assert case["relevant_chunk_ids"]

        # Expected output contract
        assert case["expected_status"] in {
            "answered",
            "insufficient_evidence",
            "conflicting_evidence",
        }

        if case["expected_status"] == "answered":
            assert case["expected_keywords"]

        if case["expected_status"] == "insufficient_evidence":
            assert not case["expected_keywords"]
