# 1-1 접속 경로 막기
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import server

GEMINI = "gemini-test"


@pytest.fixture
def client():
    return TestClient(server.app)


def _enable_demo(monkeypatch, token="secret-토큰"):
    monkeypatch.setenv("ENABLE_BROWSER_DEMO", "true")
    monkeypatch.setenv("BROWSER_DEMO_TOKEN", token)


def _browser(client, init):
    with client.websocket_connect(f"/ws/browser?model={GEMINI}") as ws:
        ws.send_json(init)
        ws.receive_json()


def _init(**extra):
    return {"type": "init", "phone_number": "01000000000",
            "profile": {"guardian_phone_number": "01000000001"}, **extra}


def _assert_nothing_happened(external):
    assert external.model == []
    assert external.sms == []
    assert external.phone == []


def test_browser_is_off_by_default(client, external):
    with pytest.raises(WebSocketDisconnect):
        _browser(client, _init(token="secret-토큰"))
    _assert_nothing_happened(external)


def test_browser_stays_off_when_enabled_without_token(client, external, monkeypatch):
    _enable_demo(monkeypatch, token="")
    with pytest.raises(WebSocketDisconnect):
        _browser(client, _init(token=""))
    _assert_nothing_happened(external)


@pytest.mark.parametrize("init", [_init(), _init(token="wrong"), _init(token=123), ["not", "a", "dict"]])
def test_browser_rejects_bad_token(client, external, monkeypatch, init):
    _enable_demo(monkeypatch)
    with pytest.raises(WebSocketDisconnect) as exc:
        _browser(client, init)
    assert exc.value.code == 1008
    _assert_nothing_happened(external)


def test_browser_rejects_silent_client(client, external, monkeypatch):
    _enable_demo(monkeypatch)
    monkeypatch.setattr(server, "WS_HANDSHAKE_TIMEOUT_S", 0.05, raising=False)
    with client.websocket_connect("/ws/browser") as ws:
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
    assert exc.value.code == 1008
    _assert_nothing_happened(external)


def test_browser_accepts_valid_token(client, external, monkeypatch):
    _enable_demo(monkeypatch)
    with pytest.raises(WebSocketDisconnect):
        _browser(client, _init(token="secret-토큰"))
    assert len(external.model) == 1


def _call_stream(client, call_id):
    with client.websocket_connect("/ws/call-stream") as ws:
        ws.send_json({"event": "connected"})
        ws.send_json({"event": "start", "start": {"callId": call_id}})
        ws.receive_json()


def _register(call_id):
    server.PENDING_CALL_METADATA[call_id] = {
        "recipient_id": 1, "phone_number": "01000000000", "profile": {}, "model": GEMINI,
    }


def test_call_stream_rejects_unregistered_call(client, external):
    with pytest.raises(WebSocketDisconnect) as exc:
        _call_stream(client, "unknown")
    assert exc.value.code == 1008
    _assert_nothing_happened(external)


def test_call_stream_accepts_registered_call_only_once(client, external):
    _register("CA1")
    with pytest.raises(WebSocketDisconnect):
        _call_stream(client, "CA1")
    assert len(external.model) == 1
    with pytest.raises(WebSocketDisconnect):
        _call_stream(client, "CA1")
    assert len(external.model) == 1


def test_call_stream_rejects_silent_client(client, external, monkeypatch):
    monkeypatch.setattr(server, "WS_HANDSHAKE_TIMEOUT_S", 0.05, raising=False)
    with client.websocket_connect("/ws/call-stream") as ws:
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
    assert exc.value.code == 1008
    _assert_nothing_happened(external)
