import json
import time

import requests

from integrations import worker


def _write(*lines):
    worker.CALL_RESULT_OUTBOX.parent.mkdir(parents=True, exist_ok=True)
    worker.CALL_RESULT_OUTBOX.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _entry(entry_id, **extra):
    return json.dumps({
        "id": entry_id, "recipient_id": 1,
        "call_log": {"started_at": "2026-01-01T10:00:00", "ended_at": "2026-01-01T10:05:00", "status": "COMPLETED"},
        "call_log_entries": [], "logic_data": {}, "emergencies": [], "profile_updates": [],
        "summary_sms_text": "건강: 상태 양호", "filed_at": time.time(), **extra,
    }, ensure_ascii=False)


def _respond(monkeypatch, status):
    seen = []

    def post(url, **kwargs):
        seen.append(kwargs)
        resp = requests.Response()
        resp.status_code = status
        return resp

    monkeypatch.setattr(worker, "ASSESS_URL", "")
    monkeypatch.setattr(worker.requests, "post", post)
    return seen


def _failed():
    path = worker.CALL_RESULT_FAILED_FILE
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def test_success_is_sent_once(monkeypatch):
    seen = _respond(monkeypatch, 200)
    _write(_entry("CR-1"))
    assert worker.process_once() == 1
    assert worker.process_once() == 0
    assert len(seen) == 1


def test_permanent_failure_is_not_retried(monkeypatch):
    seen = _respond(monkeypatch, 400)
    _write(_entry("CR-1"))
    worker.process_once()
    worker.process_once()
    assert len(seen) == 1
    assert [f["reason"] for f in _failed()] == ["permanent"]


def test_transient_failure_backs_off_and_stays_pending(monkeypatch):
    seen = _respond(monkeypatch, 503)
    _write(_entry("CR-1"))
    worker.process_once()
    worker.process_once()  # 백오프 중이라 바로 다시 보내지 않는다
    assert len(seen) == 1
    assert _failed() == []
    worker._retry_state["CR-1"]["next_at"] = 0
    worker.process_once()
    assert len(seen) == 2


def test_old_transient_failure_is_given_up(monkeypatch):
    _respond(monkeypatch, 503)
    _write(_entry("CR-1", filed_at=1))
    worker.process_once()
    assert [f["reason"] for f in _failed()] == ["retry_age_exceeded"]


def test_corrupt_line_does_not_block_others(monkeypatch):
    seen = _respond(monkeypatch, 200)
    _write("{broken", _entry("CR-2"))
    assert worker.process_once() == 1
    assert len(seen) == 1
    assert [f["reason"] for f in _failed()] == ["corrupt_line"]
