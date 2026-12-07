from fastapi.testclient import TestClient

from api import runtime
from api.index import app


def test_overlimit_is_rejected_before_json_parser():
    with TestClient(app) as client:
        response = client.post("/api/query", content=b"x" * (64 * 1024 + 1))
    assert response.status_code == 413
    assert response.json()["detail"] == "Request body exceeds the permitted size."


def test_streamed_request_is_bounded_without_content_length():
    with TestClient(app) as client:
        response = client.post("/api/query", content=iter([b"x" * 40000, b"x" * 40000]))
    assert response.status_code == 413


def test_session_capacity_does_not_evict_an_active_session(monkeypatch):
    monkeypatch.setattr(runtime, "_sessions", {})
    monkeypatch.setattr(runtime, "MAX_SESSIONS", 1)
    monkeypatch.setattr(runtime, "_new_session_pipeline", object)
    sid, pipeline = runtime.create_session()
    try:
        runtime.create_session()
    except runtime.SessionCapacityReached:
        pass
    else:
        raise AssertionError("Exceeded the configured active-session limit")
    assert runtime.get_session_pipeline(sid) is pipeline
