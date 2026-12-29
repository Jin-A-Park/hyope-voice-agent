# 1-4 안 물은 영역은 '문제없음'이 아니라 '미실시'로 남긴다.
import json

import pytest

from agent import brain, tools
from integrations import worker

FINE = {"judgment": "문제없음", "reason": "양호"}


@pytest.fixture
def sent(monkeypatch):
    out = []

    class _Ok:
        status_code = 200

        def raise_for_status(self): ...
        def json(self): return {}

    monkeypatch.setattr(worker.requests, "post", lambda url, json=None, **kw: out.append(json) or _Ok())
    monkeypatch.setattr(worker, "ASSESS_URL", "")
    return out


def _finish(logic: dict) -> dict:
    state = brain.new_call_state("not-asked", {"recipient_name": "홍길동"})
    state["_metadata"] = {"recipient_id": 1, "profile": {}}
    state["logic_data"].update(logic)
    brain.write_call_result_outbox(state, "COMPLETED")
    return json.loads(brain.CALL_RESULT_OUTBOX.read_text(encoding="utf-8").splitlines()[-1])


def test_unasked_areas_are_marked():
    logic = {"depression": dict(FINE), "health": dict(FINE)}
    tools.mark_not_asked(logic)
    assert {k: logic[k]["judgment"] for k in ("anxiety", "cognitive")} == {"anxiety": "미실시", "cognitive": "미실시"}


def test_asked_areas_are_kept():
    logic = {"anxiety": {"judgment": "문제있음", "reason": "걱정"}}
    tools.mark_not_asked(logic)
    assert logic["anxiety"]["judgment"] == "문제있음"


def test_result_separates_not_asked_from_incomplete(sent):
    worker.push_call_result(_finish({"depression": dict(FINE), "health": dict(FINE)}))
    assert sorted(sent[-1]["not_asked_categories"]) == ["불안", "인지기능"]
    assert sent[-1]["incomplete_categories"] == []


def test_call_cut_before_health_is_incomplete(sent):
    worker.push_call_result(_finish({"depression": {"judgment": "부적절", "reason": "동문서답"}}))
    assert sorted(sent[-1]["incomplete_categories"]) == ["신체건강", "우울"]


def test_sms_does_not_treat_not_asked_as_a_problem():
    logic = {"depression": dict(FINE), "health": dict(FINE)}
    tools.mark_not_asked(logic)
    assert tools.build_call_summary_highlights(logic) == "특이사항 없음"
    buffer = brain.new_call_state("s", {})["_stage_buffer"]
    text = tools.build_call_summary_text(logic, buffer, {})
    assert "불안: 미실시" in text and "불안: 상태 양호" not in text
