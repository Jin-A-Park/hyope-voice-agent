# 1-3 위기 알림 발송
import json
import time

import pytest
import requests

from integrations import sms, worker

STAFF, GUARDIAN = "01099990000", "01011112222"


def _file(kind="suicide", audience="family", **kw):
    worker.CRISIS_ALERT_INBOX.parent.mkdir(parents=True, exist_ok=True)
    alert = {"id": "CA-1", "recipient_id": 1, "recipient_name": "홍길동", "type": kind, "audience": audience,
             "guardian_phone_number": GUARDIAN if audience == "family" else None,
             "signal": "자살 위기 신호", "filed_at": time.time(), **kw}
    with worker.CRISIS_ALERT_INBOX.open("a", encoding="utf-8") as f:
        f.write(json.dumps(alert, ensure_ascii=False) + "\n")


def _spring(monkeypatch, status=200, phone="010-3333-4444"):
    seen = []

    def post(url, **kw):
        seen.append(url)
        r = requests.Response()
        r.status_code = status
        r._content = json.dumps({"guardian_phone_number": phone}).encode()
        return r
    monkeypatch.setattr(worker.requests, "post", post)
    return seen


def _retry_now():
    for st in worker._alert_retry.values():
        st["next_at"] = 0


def test_family_alert_goes_to_all_channels_once(external, monkeypatch):
    seen = _spring(monkeypatch)
    _file()
    worker.process_alerts_once()
    worker._alert_retry.clear()  # 서버가 다시 켜져도 파일 기록 때문에 다시 보내지 않는다
    worker.process_alerts_once()
    assert [to for to, _ in external.sms] == [STAFF, "01033334444"]
    assert len(seen) == 1 and seen[0].endswith("/internal/emergency-alerts")
    assert "지금 전화해 보세요" in external.sms[1][1] and "109" in external.sms[1][1]
    assert "홍길동" not in external.sms[0][1]


def test_spring_down_does_not_delay_guardian_sms(external, monkeypatch):
    seen = _spring(monkeypatch, status=503)
    _file()
    worker.process_alerts_once()
    assert [to for to, _ in external.sms] == [STAFF, GUARDIAN]
    _retry_now()
    worker.process_alerts_once()
    assert len(seen) == 2 and len(external.sms) == 2  # Spring만 다시 시도


def test_guardian_who_turned_alerts_off_gets_no_sms(external, monkeypatch):
    _spring(monkeypatch, phone=None)
    _file()
    worker.process_alerts_once()
    assert [to for to, _ in external.sms] == [STAFF]


def test_abuse_goes_to_staff_only(external, monkeypatch):
    seen = _spring(monkeypatch)
    _file(kind="abuse", audience="staff", signal="학대 의심 신호")
    worker.process_alerts_once()
    assert seen == [] and [to for to, _ in external.sms] == [STAFF]
    assert "1577-1389" in external.sms[0][1]


def test_failed_sms_is_retried(external, monkeypatch):
    _spring(monkeypatch)
    good = sms.send_alert_sms

    def broken(to, body):
        raise RuntimeError("down")
    monkeypatch.setattr(sms, "send_alert_sms", broken)
    _file(kind="abuse", audience="staff")
    worker.process_alerts_once()
    monkeypatch.setattr(sms, "send_alert_sms", good)
    worker.process_alerts_once()
    assert external.sms == []  # 백오프 중
    _retry_now()
    worker.process_alerts_once()
    assert len(external.sms) == 1


@pytest.mark.parametrize("emergencies,level", [([], "OBSERVE"), ([{"type": "suicide"}], "HIGH")])
def test_crisis_call_is_high_risk_without_scoring_service(monkeypatch, emergencies, level):
    sent = []

    def post(url, json, **kw):
        sent.append(json)
        r = requests.Response()
        r.status_code = 200
        return r
    monkeypatch.setattr(worker, "ASSESS_URL", "")
    monkeypatch.setattr(worker.requests, "post", post)
    worker.push_call_result({"id": "CR-1", "recipient_id": 1, "call_log": {"ended_at": "t"}, "call_log_entries": [], "logic_data": {},
                             "emergencies": emergencies, "profile_updates": [], "summary_sms_text": "요약"})
    assert sent[0]["assessment"]["risk_level"] == level
