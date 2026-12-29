# 1-6 결과 중복 저장 방지, 1-7 중복 발신 방지 (음성 서버 쪽)
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import server
from agent import brain
from integrations import worker


@pytest.fixture
def dialed(monkeypatch):
    calls = []

    async def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(call_id=f"CA{len(calls)}")

    monkeypatch.setenv("INTERNAL_API_KEY", "k")
    monkeypatch.setenv("CLAWOPS_FROM_NUMBER", "0700000000")
    monkeypatch.setattr(server, "call_client", lambda: SimpleNamespace(calls=SimpleNamespace(create=create)))
    return calls


def _call(**body):
    response = TestClient(server.app).post(
        "/call", headers={"X-API-KEY": "k"}, json={"recipient_id": 7, "phone_number": "010-0000-0000", **body})
    assert response.status_code == 200


def test_same_request_id_dials_once(dialed):
    _call(request_id="r1")
    _call(request_id="r1")
    assert len(dialed) == 1


def test_new_request_or_missing_id_still_dials(dialed):
    _call(request_id="r1")
    _call(request_id="r2")
    _call()
    _call()
    assert len(dialed) == 4


def test_call_never_picked_up_does_not_stay_in_memory(dialed, monkeypatch):
    _call(request_id="r1")
    now = server.time.time()
    monkeypatch.setattr(server.time, "time", lambda: now + server.STALE_CALL_S + 1)
    _call(request_id="r2")
    assert list(server.PENDING_CALL_METADATA) == ["CA2"]
    assert list(server.SEEN_REQUEST_IDS) == ["r2"]


def test_result_is_sent_with_its_id(monkeypatch):
    sent = []
    monkeypatch.setattr(worker.requests, "post", lambda url, **kw: sent.append(kw["json"]) or SimpleNamespace(raise_for_status=lambda: None))
    brain.write_minimal_call_result(7, "MISSED")
    entry_id = worker.pending_call_results()[0]["id"]
    worker.process_once()
    assert [p["result_id"] for p in sent] == [entry_id]
