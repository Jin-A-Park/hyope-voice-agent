# 1-9 자동응답기 통화 기록, 1-11 통화 상태 정리
import json

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import server
from agent import brain, stages


@pytest.fixture
def client():
    return TestClient(server.app)


def _register(call_id):
    server.PENDING_CALL_METADATA[call_id] = {
        "recipient_id": 7, "phone_number": "01000000000", "profile": {}, "model": "gemini-test",
    }


def _outbox():
    path = brain.CALL_RESULT_OUTBOX
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def _run_call(client, call_id):
    _register(call_id)
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/call-stream") as ws:
            ws.send_json({"event": "start", "start": {"callId": call_id}})
            ws.receive_json()


def _status(client, call_id, status):
    assert client.post("/webhooks/status", data={"CallId": call_id, "CallStatus": status}).status_code == 204


def test_completed_without_stream_is_recorded_as_missed(client):
    _register("CA1")
    _status(client, "CA1", "completed")
    _status(client, "CA1", "completed")  # 웹훅이 중복으로 와도 한 건
    assert [(r["recipient_id"], r["call_log"]["status"]) for r in _outbox()] == [(7, "MISSED")]


def test_completed_after_real_call_adds_no_extra_record(client):
    _run_call(client, "CA2")
    _status(client, "CA2", "completed")
    assert [r["call_log"]["status"] for r in _outbox()] == ["COMPLETED"]


def test_no_call_state_left_after_100_calls(client):
    for i in range(100):
        _run_call(client, f"CA{i}")
    assert len(_outbox()) == 100
    assert stages.active_calls == {}


def test_browser_call_state_is_released(client, monkeypatch):
    monkeypatch.setenv("ENABLE_BROWSER_DEMO", "true")
    monkeypatch.setenv("BROWSER_DEMO_TOKEN", "t")
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/browser?model=gemini-test") as ws:
            ws.send_json({"type": "init", "token": "t"})
            ws.receive_json()
    assert stages.active_calls == {}
