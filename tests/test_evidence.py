# 1-14 대화 전체 대신 판단 근거가 된 문장만 백엔드로 보낸다.
import asyncio
import json
from types import SimpleNamespace

import pytest

import gemini_loader
import server
from agent import brain, tools
from integrations import worker
from tests.test_privacy import _Sink, _Upstream

PAIN, SMALL_TALK = "무릎이 아파서 계단을 못 올라가", "오늘은 날이 참 좋네"


@pytest.fixture
def sent(monkeypatch):
    out = []
    monkeypatch.setattr(worker, "ASSESS_URL", "")
    monkeypatch.setattr(worker.requests, "post",
                        lambda url, json=None, **kw: out.append(json) or SimpleNamespace(raise_for_status=lambda: None))
    return out


def _state():
    state = brain.new_call_state("evidence", {})
    state["_metadata"] = {"recipient_id": 1, "profile": {}}
    tools.run_tool(state, "check_in", {})
    return state


def _flag(category="health"):
    return {"assessment": "문제없음", "reason": "양호",
            "discomfort_flags": [{"signal": "무릎 통증", "category": category, "severity": "medium"}]}


def _gemini(state, *, answered):
    def turn(text):
        return {"serverContent": {"outputTranscription": {"text": text}, "turnComplete": True}}

    def elder(text):
        return {"serverContent": {"inputTranscription": {"text": text}}}

    def check(args):
        return {"toolCall": {"functionCalls": [{"id": "1", "name": "check_in", "args": args}]}}
    stage = state["_stage_buffer"].active_stage.value
    events = [turn("어떻게 지내세요?"), elder(SMALL_TALK), check({"stage": stage, "assessment": "문제없음", "reason": "양호"}),
              turn("불편한 데는요?"), elder(PAIN)]
    events.append(check({"stage": "health", **_flag()}))
    if answered:
        events.append(turn("그러셨군요."))
    asyncio.run(gemini_loader._pump_upstream(_Upstream(events), _Sink(), state, "s"))


def _grok(state, *, answered):
    def turn(text):
        return [{"type": "response.output_audio_transcript.delta", "delta": text}, {"type": "response.done", "response": {}}]

    def elder(i, text):
        return {"type": "conversation.item.input_audio_transcription.completed", "status": "completed", "item_id": i, "transcript": text}
    events = [*turn("어떻게 지내세요?"), elder("1", SMALL_TALK), *turn("불편한 데는요?"), elder("2", PAIN),
              {"type": "response.function_call_arguments.done", "call_id": "c", "name": "check_in",
               "arguments": json.dumps({"stage": "health", **_flag()}, ensure_ascii=False)}]
    if answered:
        events += [{"type": "response.done", "response": {}}, *turn("그러셨군요.")]
    asyncio.run(server._pump_upstream(_Upstream(events), _Sink(), state, "s"))


@pytest.mark.parametrize("answered", [True, False], ids=["answered", "hung-up"])
@pytest.mark.parametrize("run", [_gemini, _grok])
def test_only_the_judged_sentence_is_sent(run, answered, sent):
    state = _state()
    run(state, answered=answered)
    brain.write_call_result_outbox(state, "COMPLETED")
    worker.process_once()
    payload = json.dumps(sent, ensure_ascii=False)
    assert sent[0]["call_log_entries"] == []
    assert [(e["kind"], e["category"], e["sentence"]) for e in sent[0]["evidence_sentences"]] == [("GENERAL", "health", PAIN)]
    assert SMALL_TALK not in payload
    assert PAIN not in json.dumps({k: v for k, v in sent[0].items() if k != "evidence_sentences"}, ensure_ascii=False)


def test_repeated_question_is_not_evidence():
    state = _state()
    state["_last_agent_utterance"] = "어디 불편하세요?"
    tools.run_tool(state, "check_in", {"assessment": "재질문", "reason": "잘 안 들림"})
    brain.add_entry(state, "뭐라고?")
    assert "evidence_for" not in state["call_log_entries"][-1]


def test_area_judgments_reach_the_app_without_scoring_service(sent):
    state = _state()
    state["logic_data"]["health"] = {"judgment": "문제있음", "reason": "무릎 통증"}
    brain.write_call_result_outbox(state, "COMPLETED")
    worker.process_once()
    judgments = sent[0]["assessment"]["evidence"]["judgments"]
    assert judgments["health"] == "문제있음" and judgments["anxiety"] == "미실시"
