from fastapi.testclient import TestClient

from src.api import app


def test_protected_routes_fail_closed_without_configured_token(monkeypatch):
    monkeypatch.delenv("API_ACCESS_TOKEN", raising=False)

    with TestClient(app) as client:
        response = client.post("/chat", json={"question": "Can I get a refund?"})

    assert response.status_code == 503
    assert response.json()["detail"] == "API_ACCESS_TOKEN is not configured."


def test_protected_routes_reject_missing_or_invalid_tokens(monkeypatch):
    monkeypatch.setenv("API_ACCESS_TOKEN", "test-token")

    with TestClient(app) as client:
        missing_token = client.post(
            "/knowledge-base/rebuild",
            headers={},
        )
        invalid_token = client.post(
            "/chat",
            json={"question": "Can I get a refund?"},
            headers={"Authorization": "Bearer wrong-token"},
        )
        health_response = client.get("/health")

    assert missing_token.status_code == 401
    assert invalid_token.status_code == 401
    assert health_response.status_code == 200


def test_chat_accepts_valid_token(monkeypatch):
    monkeypatch.setenv("API_ACCESS_TOKEN", "test-token")
    monkeypatch.setattr("src.api._get_qa_chain", lambda: object())
    monkeypatch.setattr(
        "src.api.answer_question",
        lambda question, *, qa_chain: "Please contact customer support.",
    )

    with TestClient(app) as client:
        response = client.post(
            "/chat",
            json={"question": "Can I get a refund?"},
            headers={"Authorization": "Bearer test-token"},
        )

    assert response.status_code == 200
    assert response.json() == {"answer": "Please contact customer support."}
