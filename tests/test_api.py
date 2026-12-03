
# tests/test_api.py

from fastapi.testclient import TestClient

from main import (
    app,
    Chunk,
    GeneratedAnswer,
    get_retriever,
    get_generator,
)


# Fake retriever: no Qdrant connection
class FakeRetriever:
    def search(self, question, crop, top_k):
        return [
            Chunk(
                document_id="AG-28",
                chunk_id="AG-28_v2_c003",
                text="The revised AG-28 report used LC-MS.",
                crop="wheat",
                page=2,
            )
        ]


# Fake generator: no OpenAI API request
class FakeGenerator:
    def generate(self, question, chunks):
        return GeneratedAnswer(
            status="answered",
            answer="AG-28 used LC-MS.",
            citation_ids=["AG-28_v2_c003"],
        )


def test_ask_returns_grounded_answer():

    # Replace real dependencies for this test
    app.dependency_overrides[get_retriever] = (
        lambda: FakeRetriever()
    )
    app.dependency_overrides[get_generator] = (
        lambda: FakeGenerator()
    )

    try:
        with TestClient(app) as client:
            response = client.post(
                "/ask",
                json={
                    "question": "Which method did AG-28 use?",
                    "crop": "wheat",
                    "top_k": 3,
                },
            )

        assert response.status_code == 200

        data = response.json()

        assert data["status"] == "answered"
        assert "LC-MS" in data["answer"]
        assert data["citations"][0]["chunk_id"] == (
            "AG-28_v2_c003"
        )

    finally:
        # Restore normal dependencies
        app.dependency_overrides.clear()
