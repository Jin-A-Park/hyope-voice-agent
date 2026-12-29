# 2-1 상태머신 테스트의 '위기 전환' — 통화 어느 시점에 신호가 나와도 바로 위기 대응으로 넘어가는지 본다.
import json

import pytest

from agent import brain, crisis, stages, tools
from call_simulator import run_call

WORDS = {"suicide": "죽고 싶다고 하심", "medical": "쓰러져서 머리를 다침", "abuse": "아들이 때렸다고 하심"}


def _interrupt(seed: int, kind: str):
    """무작위 통화의 임의 시점에 위기 신호를 넣고, 그때 돌아온 결과를 모은다."""
    at, seen = seed % (stages.HARD_QUESTION_LIMIT + 1), {}

    def before_answer(call, args):
        if call.questions < at and call.state["_stage_buffer"].active_stage is not stages.StageType.CLOSING:
            return False
        before = json.dumps(call.state["_stage_buffer"].questions_asked)
        if seed % 3 == 0:
            result = tools.run_tool(call.state, "report_crisis", {"kind": kind, "quote": WORDS[kind]})
        elif seed % 3 == 1:
            result = tools.run_tool(call.state, "check_in", {**args, "reason": WORDS[kind]})
        else:
            flags = [{"signal": WORDS[kind], "category": "health", "severity": "high"}]
            result = tools.run_tool(call.state, "check_in", {**args, "discomfort_flags": flags})
        seen.update(first=json.loads(result), active=crisis.active(call.state), at=call.questions, before=before,
                    held=[json.loads(tools.run_tool(call.state, name, a))
                          for name, a in (("check_in", args), ("end_call", {}))],
                    after=json.dumps(call.state["_stage_buffer"].questions_asked))
        return True

    seen["call"] = str(run_call(seed, before_answer=before_answer))
    return seen


@pytest.mark.parametrize("kind", crisis.KINDS)
def test_crisis_takes_over_at_any_point(kind):
    seen = [_interrupt(seed, kind) for seed in range(200)]
    assert max(s["at"] for s in seen) >= stages.HARD_QUESTION_LIMIT  # 질문 수 상한에 닿은 순간도 포함된다
    bad = [s["call"] for s in seen
           if s["first"].get("action") != "crisis" or s["active"] != kind
           or any(h.get("action") != "crisis" for h in s["held"]) or s["before"] != s["after"]]
    assert bad[:5] == []


def test_call_still_ends_after_returning_from_abuse_check():
    for seed in range(100):
        done = []

        def before_answer(call, args):
            if not done and call.questions >= seed % 20:
                done.append(True)
                crisis.open_crisis(call.state, crisis.ABUSE, WORDS["abuse"], "model", "2026-01-01T00:00:00")
                crisis.close_crisis(call.state)
                assert "다음 질문" in tools.resume_after_crisis(call.state)
                args["stage"] = call.state["_stage_buffer"].active_stage.value
            return False

        call = run_call(seed, before_answer=before_answer)
        assert call.ended and not call.errors, str(call)
        assert call.questions <= stages.HARD_QUESTION_LIMIT, str(call)
