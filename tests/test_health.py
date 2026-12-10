from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_decide_malformed_json() -> None:
    resp = client.post("/decide", content=b"{not-json")
    assert resp.status_code == 400
    assert resp.json() == {"error": "MALFORMED_JSON"}


def test_decide_non_object_json() -> None:
    resp = client.post("/decide", json=[1, 2, 3])
    assert resp.status_code == 400
    assert resp.json() == {"error": "MALFORMED_JSON"}
