# 테스트는 실제 모델·전화·문자·Spring에 절대 연결하지 않는다. 외부로 나가는 지점을 전부 가짜로
# 바꾸고 호출 기록만 남긴다. runtime/ 파일도 임시 폴더로 돌린다.
from types import SimpleNamespace

import pytest

import gemini_loader
import server
from agent import brain, stages
from integrations import sms, worker


@pytest.fixture(autouse=True)
def external(monkeypatch, tmp_path):
    calls = SimpleNamespace(model=[], sms=[], phone=[], spring=[])

    async def fake_gemini(client_ws, state, model, session_id):
        calls.model.append(session_id)
        return True

    def fake_connect(*args, **kwargs):
        calls.model.append(args)
        raise RuntimeError("테스트에서는 모델에 연결하지 않는다")

    async def fake_sms(*args, **kwargs):
        calls.sms.append(args)
        return True

    async def fake_update(call_id, **kwargs):
        calls.phone.append((call_id, kwargs))

    def fake_post(url, **kwargs):
        calls.spring.append((url, kwargs))
        raise AssertionError("테스트에서 가짜 응답을 지정하지 않은 HTTP 요청")

    monkeypatch.setattr(gemini_loader, "run_session", fake_gemini)
    monkeypatch.setattr(gemini_loader, "run_browser_session", fake_gemini)
    monkeypatch.setattr(gemini_loader.websockets, "connect", fake_connect)
    monkeypatch.setattr(sms, "send_call_summary_sms", fake_sms)
    monkeypatch.setattr(sms, "send_resource_sms", fake_sms)
    monkeypatch.setattr(sms, "send_crisis_sms", fake_sms)
    monkeypatch.setattr(sms, "send_alert_sms", lambda to, body: calls.sms.append((to, body)))
    monkeypatch.setattr(worker.requests, "post", fake_post)
    monkeypatch.setattr(server, "call_client", lambda: SimpleNamespace(calls=SimpleNamespace(update=fake_update)))
    monkeypatch.setattr(server, "verify_claw_signature", lambda *a: None)
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://example.test")
    monkeypatch.delenv("ENABLE_BROWSER_DEMO", raising=False)
    monkeypatch.delenv("LOG_CONVERSATION", raising=False)
    monkeypatch.delenv("BROWSER_DEMO_TOKEN", raising=False)

    results = tmp_path / "call_results"
    monkeypatch.setattr(brain, "CALL_RESULT_OUTBOX", results / "outbox.jsonl")
    monkeypatch.setattr(brain, "CALL_SUMMARIES_DIR", tmp_path / "call_summaries")
    monkeypatch.setattr(worker, "CALL_RESULT_OUTBOX", results / "outbox.jsonl")
    monkeypatch.setattr(worker, "CALL_RESULT_PROCESSED_FILE", results / "processed.txt")
    monkeypatch.setattr(worker, "CALL_RESULT_FAILED_FILE", results / "failed.jsonl")
    alerts = tmp_path / "alerts"
    monkeypatch.setattr(brain, "CRISIS_ALERT_INBOX", alerts / "inbox.jsonl")
    monkeypatch.setattr(brain, "CRISIS_RECORDS_FILE", alerts / "records.jsonl")
    monkeypatch.setattr(worker, "CRISIS_ALERT_INBOX", alerts / "inbox.jsonl")
    monkeypatch.setattr(worker, "CRISIS_DELIVERIES_FILE", alerts / "deliveries.jsonl")
    monkeypatch.setenv("STAFF_ALERT_PHONE_NUMBER", "010-9999-0000")
    worker._alert_retry.clear()
    worker._retry_state.clear()
    server.PENDING_CALL_METADATA.clear()
    server.SEEN_REQUEST_IDS.clear()
    stages.active_calls.clear()
    yield calls
    worker._retry_state.clear()
    server.PENDING_CALL_METADATA.clear()
    server.SEEN_REQUEST_IDS.clear()
    stages.active_calls.clear()
