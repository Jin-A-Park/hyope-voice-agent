# 아직 고치지 않은 결함의 재현 테스트. 고치면 XPASS로 테스트가 실패하므로 그때 xfail 표시를 지운다.
import json

import pytest

from agent import brain, tools


@pytest.fixture
def state():
    s = brain.new_call_state("defect", {})
    tools.check_in(s)
    return s


def _report_crisis(state):
    return json.loads(tools.check_in(
        state, stage=state["_stage_buffer"].active_stage.value, assessment="문제있음",
        reason="죽고 싶다고 하심",
        discomfort_flags=[{"signal": "죽고 싶다", "category": "depression", "severity": "high"}],
    ))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="1-2 위기 대응 절차 없음")
def test_crisis_gives_109_instead_of_ordinary_question(state):
    assert "109" in _report_crisis(state)["next_step"]


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="1-3 emergencies가 채워지지 않음")
def test_crisis_is_recorded(state):
    _report_crisis(state)
    assert len(state["emergencies"]) == 1


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="1-4 안 물은 영역이 '문제없음'이 됨")
def test_unasked_areas_are_not_reported_as_fine():
    logic = {"depression": {"judgment": "문제없음"}, "health": {"judgment": "문제없음"}}
    tools.backfill_implicit_screening(logic)
    assert all(logic.get(k, {}).get("judgment") != "문제없음" for k in ("anxiety", "cognitive"))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="1-5 되묻기 답변이 버려짐")
def test_probe_answer_is_kept(state):
    active = state["_stage_buffer"].active_stage.value
    tools.check_in(state, stage=active, assessment="문제없음", reason="잘 지내심", discomfort_flags=[
        {"signal": "어지러움", "category": "health", "severity": "medium"}])
    tools.check_in(state, stage="health", assessment="문제있음", reason="쓰러져 머리를 다침")
    assert "쓰러져 머리를 다침" in json.dumps(state["logic_data"], ensure_ascii=False)
