from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_query_returns_grounded_chunks():
    resp = client.post("/query", json={"query": "how is sales tax applied?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["chunks"], "expected at least one retrieved chunk"
    assert "checkout" in body["chunks"][0]["text"].lower()
    assert body["answer"].startswith("Grounded answer:")


def test_query_returns_no_match_when_nothing_relevant():
    resp = client.post("/query", json={"query": "zzzz qqqq nothing matches this"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["chunks"] == []
    assert body["answer"] == "No relevant context found."
