# 2-1 상태머신 테스트 — 질문 순서, 종료, 질문 수 상한. 모델 비용 없이 커밋마다 돈다.
import json
from collections import Counter

import pytest

from agent import brain, stages, tools
from call_simulator import KINDS, run_call

CALLS = 1000
# 근황 -> 취미 -> 건강 -> 기분 -> 식사 -> 복약 -> 마무리
USUAL_ORDER = ["event", "interest", "health", "depression", "meal", "medication", "closing"]


@pytest.fixture(scope="module")
def calls():
    import logging
    logging.disable(logging.CRITICAL)
    try:
        return [run_call(seed) for seed in range(CALLS)]
    finally:
        logging.disable(logging.NOTSET)


@pytest.fixture
def state():
    s = brain.new_call_state("machine", {})
    tools.check_in(s)
    return s


def _answer(state, assessment="문제없음", **kw) -> dict:
    args = {"stage": state["_stage_buffer"].active_stage.value, "assessment": assessment, "reason": "답", **kw}
    return json.loads(tools.run_tool(state, "check_in", args))


def _flag(category, severity="high"):
    return [{"signal": "불편하다고 하심", "category": category, "severity": severity}]


# ---- 무작위 통화 1,000회 ----

def test_every_kind_of_call_is_covered(calls):
    assert {c.kind for c in calls} == set(KINDS)


def test_random_calls_have_no_errors(calls):
    assert [f"{c} {c.errors[0]}" for c in calls if c.errors][:5] == []


def test_random_calls_always_end(calls):
    assert [str(c) for c in calls if not c.ended][:5] == []


def test_random_calls_stay_within_the_question_limit(calls):
    assert [str(c) for c in calls if c.questions > stages.HARD_QUESTION_LIMIT][:5] == []


def test_same_question_is_asked_at_most_three_times(calls):
    limit = stages.QUESTION_FAIL_LIMIT + 1
    bad = [str(c) for c in calls
           if max(Counter((s, q) for _, s, q in c.turns if q).values(), default=0) > limit]
    assert bad[:5] == []


def test_essential_areas_are_asked_even_in_long_calls(calls):
    # "잘 안 들려요"가 3번 이상 나온 통화는 다시 말씀드리느라 물을 기회가 모자랄 수 있어 뺀다.
    heard = [c for c in calls if sum(a == "repeat_question" for a, _, _ in c.turns) < 3]
    assert len(heard) > CALLS / 2
    bad = [str(c) for c in heard
           if not {s.value for s in stages.ESSENTIAL_STAGES} <= {s for a, s, _ in c.turns if a == "ask_question"}]
    assert bad[:5] == []


def test_word_recall_comes_right_after_two_other_questions(calls):
    encode, recall = [next(q.text for q in stages.QUESTION_BANK[stages.StageType.COGNITIVE] if q.id == i)
                      for i in ("sis_encode", "sis_recall")]
    checked = 0
    for c in calls:
        asked = [q for a, _, q in c.turns if a != "repeat_question"]
        for i, q in enumerate(asked):
            if q == recall:
                assert asked[i - 3:i] == [encode, None, None], str(c)
                checked += 1
    assert checked > 20


# ---- 질문 순서와 종료 ----

def test_healthy_call_asks_in_the_usual_order_and_ends(state):
    order, result = [state["_stage_buffer"].active_stage.value], {}
    while result.get("action") != "end_call":
        result = _answer(state)
        if result["action"] == "ask_question":
            order.append(result["stage_type"])
        assert len(order) < 20
    assert order == USUAL_ORDER


def test_new_signal_is_asked_before_the_usual_order(state):
    assert _answer(state, discomfort_flags=_flag("anxiety"))["stage_type"] == "anxiety"


def test_concern_at_the_end_does_not_close_the_call(state):
    while state["_stage_buffer"].active_stage is not stages.StageType.CLOSING:
        _answer(state)
    assert _answer(state, "문제있음")["action"] == "acknowledge"
    assert _answer(state)["stage_type"] == "closing"
    assert _answer(state)["action"] == "end_call"


# ---- 모델이 잘못 보낸 값 ----

@pytest.mark.parametrize("bad", [
    {"signal": "외로움", "category": "depression", "severity": "매우높음"},
    {"signal": "외로움", "category": "depression"},
])
def test_bad_severity_does_not_break_the_call(state, bad):
    result = _answer(state, discomfort_flags=[bad])
    assert (result.get("action"), result.get("stage_type")) == ("probe", "depression")
    assert _answer(state)["ok"]


def test_unknown_area_does_not_lose_the_other_signals(state):
    result = _answer(state, discomfort_flags=[
        {"signal": "외로움", "category": "없는영역", "severity": "high"}, *_flag("health")])
    assert result["stage_type"] == "health"


@pytest.mark.parametrize("bad", [None, "양호"])
def test_missing_judgment_is_not_treated_as_fine(state, bad):
    result = _answer(state, bad)
    assert result["error"] == "invalid_assessment"
    assert "event" not in state["logic_data"]
    assert _answer(state)["stage_type"] == "interest"  # 다시 제대로 보내면 이어진다


# ---- 문자 안내 뒤 ----

def test_answers_are_kept_after_a_resource_message(state):
    _answer(state, discomfort_flags=_flag("health"))
    _answer(state)  # 되묻기 답
    _answer(state, "문제있음")
    assert _answer(state, "문제있음")["action"] == "offer_resource"
    state["_last_offered_resources"] = [{"name": "행복보건소", "phone": "02-000-0000", "address": ""}]
    json.loads(tools.run_tool(state, "send_resource_info", {"resource_name": "행복보건소", "sms_sent": True}))
    result = _answer(state, discomfort_flags=_flag("health"))  # 건강 이야기를 다시 꺼내심
    assert (result["action"], result["stage_type"]) == ("probe", "health")
    _answer(state)
    _answer(state, "문제있음", reason="계단에서 넘어지심")
    assert state["logic_data"]["health"]["reason"] == "계단에서 넘어지심"


# ---- 질문 수 상한 ----

def test_call_moves_to_closing_at_the_limit(state):
    buffer = state["_stage_buffer"]
    buffer.questions_asked = stages.QUESTION_LIMIT
    for s in stages.ESSENTIAL_STAGES:
        buffer.stages[s].current_question = buffer.stages[s].questions[0]
    assert _answer(state, discomfort_flags=_flag("anxiety"))["stage_type"] == "closing"
    assert state["logic_data"]["anxiety"]["judgment"] == "문제있음"  # 더 묻지는 않아도 신호는 기록한다


def test_last_answer_is_recorded_when_the_limit_ends_the_call(state):
    state["_stage_buffer"].questions_asked = stages.HARD_QUESTION_LIMIT
    assert _answer(state, "문제있음", reason="마지막 답")["action"] == "end_call"
    assert state["logic_data"]["event"]["reason"] == "마지막 답"


def test_unheard_questions_do_not_repeat_forever(state):
    results = [_answer(state, "재질문")["action"] for _ in range(stages.HARD_QUESTION_LIMIT + 1)]
    assert results[0] == "repeat_question" and results[-1] == "end_call"
