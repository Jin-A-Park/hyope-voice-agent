# 1-10 AI 고지, 1-11 로그에서 대화 원문 제외 / 결과 파일 보관 기간
import asyncio
import json
import logging
import threading
import time
from types import SimpleNamespace

import pytest
import requests

import gemini_loader
import server
from agent import brain, prompts, tools
from integrations import worker

SECRET = "비밀이야기"


@pytest.fixture
def logs(caplog):
    for name in ("dispatcher", "tools", "worker"):
        caplog.set_level(logging.DEBUG, logger=name)
    return caplog


class _Upstream:
    def __init__(self, events):
        self.events = [json.dumps(e, ensure_ascii=False) for e in events]
        self.sent = []

    async def send(self, raw):
        self.sent.append(raw)

    async def close(self): ...

    async def __aiter__(self):
        for e in self.events:
            yield e


class _Sink:
    async def send_event(self, event): ...
    async def send_audio(self, data): ...


def _state():
    return brain.new_call_state("privacy", {
        "hobbies": [SECRET], "recent_events": [{"text": SECRET}], "address": SECRET, "recipient_name": SECRET})


_CHECK_IN = {"stage": "health", "assessment": "문제있음", "reason": SECRET,
             "discomfort_flags": [{"signal": SECRET, "category": "depression", "severity": "medium"}]}


def _gemini():
    events = [
        {"toolCall": {"functionCalls": [{"id": "1", "name": "check_in", "args": {}}]}},
        {"serverContent": {"outputTranscription": {"text": SECRET}, "turnComplete": True}},
        {"serverContent": {"inputTranscription": {"text": SECRET}}},
        {"toolCall": {"functionCalls": [{"id": "2", "name": "check_in", "args": _CHECK_IN}]}},
        {"serverContent": {"outputTranscription": {"text": SECRET}, "turnComplete": True}},
    ]
    asyncio.run(gemini_loader._pump_upstream(_Upstream(events), _Sink(), _state(), "s"))


def _grok():
    events = [
        {"type": "conversation.item.input_audio_transcription.completed", "item_id": "1", "transcript": SECRET},
        {"type": "response.output_audio_transcript.delta", "delta": SECRET},
        {"type": "response.done", "response": {}},
        {"type": "error", "error": {"message": "bad", "detail": SECRET}},
    ]
    asyncio.run(server._pump_upstream(_Upstream(events), _Sink(), _state(), "s"))


def _tools():
    state = _state()
    tools.run_tool(state, "check_in", {})
    for buffer_stage in state["_stage_buffer"].stages.values():
        for q in buffer_stage.questions:
            buffer_stage.mark_asked(q)
    tools.run_tool(state, "check_in", _CHECK_IN)
    tools.run_tool(state, "check_in", {**_CHECK_IN, "reason": f"귀가 안 들려서 {SECRET}"})
    tools.run_tool(state, "update_recipient_profile", {"action": "add", "kind": "hobby", "text": SECRET})


@pytest.mark.parametrize("run", [_gemini, _grok, _tools])
def test_conversation_is_not_logged(run, logs, monkeypatch):
    run()
    assert logs.records
    assert SECRET not in logs.text
    logs.clear()
    monkeypatch.setenv("LOG_CONVERSATION", "true")  # 로컬에서 켜면 보인다 = 위 검사가 헛돌지 않았다
    run()
    assert SECRET in logs.text


def _fake_call():
    state = _state()
    state["_metadata"] = {"recipient_id": 7, "profile": {}}
    state["call_log_entries"].append({"sequence": 1, "question": "q", "answer": SECRET, "asked_at": None})
    brain.write_call_result_outbox(state, "COMPLETED")


def _files_with_secret(tmp_path):
    return [p.name for p in tmp_path.rglob("*") if p.is_file() and SECRET in p.read_text(encoding="utf-8")]


def _ok(*a, **k):
    return SimpleNamespace(raise_for_status=lambda: None)


def _http_error(status, body=""):
    def post(url, **kwargs):
        response = requests.Response()
        response.status_code, response._content, response.url = status, body.encode(), url
        response.raise_for_status()
    return post


def test_transcript_is_deleted_after_delivery(tmp_path, monkeypatch):
    _fake_call()
    assert _files_with_secret(tmp_path) == ["outbox.jsonl"]  # 요약 디버그 파일에는 남지 않는다
    monkeypatch.setattr(worker.requests, "post", _ok)
    assert worker.process_once() == 1
    assert _files_with_secret(tmp_path) == []
    assert worker.pending_call_results() == []


def test_undelivered_transcript_is_kept_for_retry_then_deleted_after_24h(tmp_path, monkeypatch):
    _fake_call()
    monkeypatch.setattr(worker.requests, "post", _http_error(503))
    worker.process_once()
    assert _files_with_secret(tmp_path) == ["outbox.jsonl"]
    now = time.time()
    monkeypatch.setattr(worker.time, "time", lambda: now + 24 * 3600 + 1)
    worker.process_once()
    assert _files_with_secret(tmp_path) == []
    failed = json.loads(worker.CALL_RESULT_FAILED_FILE.read_text(encoding="utf-8"))
    assert failed["entry"]["recipient_id"] == 7 and failed["entry"]["call_log"]["status"] == "COMPLETED"


def test_rejected_transcript_is_deleted_after_24h(tmp_path, monkeypatch, logs):
    _fake_call()
    monkeypatch.setattr(worker.requests, "post", _http_error(422, SECRET))
    monkeypatch.setattr(worker, "ASSESS_URL", "http://assess.test")
    worker.process_once()
    assert SECRET not in logs.text
    assert _files_with_secret(tmp_path) == ["failed.jsonl"]
    now = time.time()
    monkeypatch.setattr(worker.time, "time", lambda: now + 24 * 3600 + 1)
    worker.process_once()
    assert _files_with_secret(tmp_path) == []


def test_results_written_during_cleanup_are_not_lost(monkeypatch):
    monkeypatch.setattr(worker.requests, "post", _ok)
    writer = threading.Thread(target=lambda: [brain.write_minimal_call_result(i, "MISSED") for i in range(200)])
    handled = 0
    writer.start()
    while writer.is_alive():
        handled += worker.process_once()
    handled += worker.process_once()
    assert handled == 200


def test_greeting_discloses_ai_and_forbids_made_up_past():
    assert "AI 상담원" in prompts.GREETING_PROMPT
    assert "AI 상담원" in prompts.IDENTITY_PROMPT
    assert "지어내" in prompts.IDENTITY_PROMPT
