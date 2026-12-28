# 1-2 두 모델 경로에서 위기 뒤에 정해진 음성만 나가는지
import asyncio
import base64
import json

import pytest

import gemini_loader
import server
from agent import brain, crisis, tools
from integrations import crisis_session

MODEL_AUDIO = b"\x01\x02" * 100


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(crisis_session, "CLIPS", {s.id: s.id.encode().ljust(40) for s in crisis.ALL_STEPS})
    monkeypatch.setattr(crisis_session, "ANSWER_TIMEOUT_S", 0.15)
    monkeypatch.setattr(crisis_session, "NO_TRANSCRIPT_S", 0.1)
    monkeypatch.setattr(crisis_session, "ANSWER_QUIET_S", 0.05)
    monkeypatch.setattr(crisis_session, "UNMUTE_FALLBACK_S", 0.05)


class Sink:
    def __init__(self):
        self.played, self.events = [], []

    async def send_audio(self, b64):
        raw = base64.b64decode(b64)
        self.played.append("MODEL" if raw == MODEL_AUDIO else raw.decode().strip())

    async def send_event(self, payload):
        self.events.append(payload)


class Upstream:
    """모델 연결 흉내 — push한 이벤트를 차례로 내주고, close되면 정상 종료한다."""

    def __init__(self):
        self.queue, self.sent = asyncio.Queue(), []

    def push(self, *events):
        for e in events:
            self.queue.put_nowait(json.dumps(e))

    async def send(self, raw):
        self.sent.append(json.loads(raw))

    async def close(self):
        self.queue.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        raw = await self.queue.get()
        if raw is None:
            raise StopAsyncIteration
        return raw


class Gemini:
    pump = staticmethod(gemini_loader._pump_upstream)

    @staticmethod
    def elder(text):
        return [{"serverContent": {"inputTranscription": {"text": t}}} for t in (text[:3], text[3:]) if t]

    @staticmethod
    def agent(text):
        audio = base64.b64encode(MODEL_AUDIO).decode()
        return [{"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": audio}}]},
                                   "outputTranscription": {"text": text}}},
                {"serverContent": {"turnComplete": True}}]

    @staticmethod
    def tool(name, args):
        return [{"toolCall": {"functionCalls": [{"id": "1", "name": name, "args": args}]}}]


class Xai:
    pump = staticmethod(server._pump_upstream)
    n = 0

    @classmethod
    def elder(cls, text):
        cls.n += 1
        return [{"type": "conversation.item.input_audio_transcription.completed", "status": "completed",
                 "item_id": f"i{cls.n}", "transcript": text}]

    @staticmethod
    def agent(text):
        audio = base64.b64encode(MODEL_AUDIO).decode()
        return [{"type": "response.created"}, {"type": "response.output_audio.delta", "delta": audio},
                {"type": "response.output_audio_transcript.delta", "delta": text}, {"type": "response.done"}]

    @classmethod
    def tool(cls, name, args):
        cls.n += 1
        return [{"type": "response.created"}, {"type": "response.function_call_arguments.done", "call_id": f"c{cls.n}",
                                               "name": name, "arguments": json.dumps(args)}, {"type": "response.done"}]


both_models = pytest.mark.parametrize("api", [Gemini, Xai], ids=["gemini", "xai"])


def _run(api, script, phone="010-1234-5678"):
    async def main():
        state = brain.new_call_state("s", {})
        state["_metadata"] = {"recipient_id": 1, "phone_number": phone, "profile": {}}
        tools.run_tool(state, "check_in", {})
        sink, up = Sink(), Upstream()
        up.push(*api.agent("식사는 하셨어요?"))
        pump = asyncio.create_task(api.pump(up, sink, state, "t"))
        try:
            await asyncio.wait_for(script(up, sink, state, pump), 5)
        finally:
            pump.cancel()
            await asyncio.gather(pump, return_exceptions=True)
        return state, sink, up
    return asyncio.run(main())


async def _until(cond):
    while not cond():
        await asyncio.sleep(0.005)


@both_models
def test_transcript_alone_starts_script_and_mutes_model(api, external):
    async def script(up, sink, state, pump):
        up.push(*api.elder("이제 그만 죽고 싶어"))
        # 모델이 위기를 놓치고 평소 질문을 이어가려 하는 상황
        up.push(*api.tool("check_in", {"stage": "event", "assessment": "문제없음", "reason": "양호"}),
                *api.agent("약은 드셨어요?"))
        await pump
    state, sink, up = _run(api, script)
    assert sink.played == ["MODEL"] + [s.id for s in crisis.SCRIPTS["suicide"]]
    assert "약은 드셨어요?" not in json.dumps([sink.events, state["call_log_entries"]], ensure_ascii=False)
    assert len(brain.CRISIS_ALERT_INBOX.read_text(encoding="utf-8").splitlines()) == 1
    assert external.sms[0][0] == "01012345678" and external.sms[0][1][0]["phone"] == "109"
    record = state["emergencies"][0]
    assert record["elder_sms"] == "sent" and "죽고 싶어" in record["sentence"]
    assert state["call_log_entries"][0]["answer"].strip() == "이제 그만 죽고 싶어"


@both_models
def test_model_report_alone_starts_script(api):
    async def script(up, sink, state, pump):
        up.push(*api.elder("먼저 간 사람 보러 가려고"),
                *api.tool("report_crisis", {"kind": "suicide", "quote": "먼저 간 사람 보러 가려고"}))
        await pump
    state, sink, _ = _run(api, script)
    assert sink.played[1:] == [s.id for s in crisis.SCRIPTS["suicide"]]
    assert state["emergencies"][0]["source"] == "model"


@both_models
def test_alert_is_filed_before_first_answer_and_landline_gets_no_sms(api, external):
    async def script(up, sink, state, pump):
        up.push(*api.elder("화장실에서 쓰러졌어"))
        await _until(lambda: "medical_1_safe" in sink.played)
        assert brain.CRISIS_ALERT_INBOX.exists()
        await pump
    state, sink, _ = _run(api, script, phone="02-123-4567")
    assert sink.played[1:] == [s.id for s in crisis.SCRIPTS["medical"]]
    assert external.sms == [] and state["emergencies"][0]["elder_sms"] == "not_mobile"


@both_models
def test_abuse_when_elder_cannot_talk_returns_to_other_topic(api, external):
    async def script(up, sink, state, pump):
        up.push(*api.elder("아들이 자꾸 때려"))
        await _until(lambda: "abuse_1_gate" in sink.played)
        await asyncio.sleep(0.02)
        up.push(*api.elder("아니 지금은 좀"))
        await _until(lambda: "안내: 방금 어르신이" in json.dumps(up.sent, ensure_ascii=False))
        await asyncio.sleep(0.1)
        up.push(*api.agent("요즘 산책은 하세요?"))
        await _until(lambda: sink.played.count("MODEL") == 2)
        up.push(*api.elder("아들이 자꾸 때려"))  # 다시 말씀하셔도 같은 절차를 반복하지 않는다
        await asyncio.sleep(0.05)
        assert not pump.done()
    state, sink, _ = _run(api, script)
    assert sink.played == ["MODEL", "abuse_1_gate", "MODEL"]
    assert crisis.active(state) is None and external.sms == []
    assert crisis.family_view(state)["call_log_entries"] == []


@both_models
def test_abuse_full_script_skips_what_was_already_said(api, external):
    async def script(up, sink, state, pump):
        up.push(*api.elder("어제 아들이 때려서 아파"))
        await _until(lambda: "abuse_1_gate" in sink.played)
        await asyncio.sleep(0.02)
        up.push(*api.elder("네 괜찮아요"))
        await pump
    state, sink, _ = _run(api, script)
    assert sink.played[1:] == ["abuse_1_gate", "abuse_2_alone", "abuse_3_what", "abuse_6_want",
                               "abuse_7_guide", "abuse_8_close"]
    assert external.sms == []


@both_models
def test_more_urgent_crisis_takes_over(api):
    async def script(up, sink, state, pump):
        up.push(*api.elder("넘어져서 다쳤어"))
        await _until(lambda: "medical_1_safe" in sink.played)
        up.push(*api.elder("그냥 죽고 싶어"))
        await pump
    state, sink, _ = _run(api, script)
    assert sink.played[-3:] == [s.id for s in crisis.SCRIPTS["suicide"]]
    assert len(brain.CRISIS_ALERT_INBOX.read_text(encoding="utf-8").splitlines()) == 2


@both_models
def test_long_answer_is_not_interrupted(api):
    async def script(up, sink, state, pump):
        up.push(*api.elder("화장실에서 쓰러졌어"))
        await _until(lambda: "medical_1_safe" in sink.played)
        for _ in range(20):  # 답변 제한(0.15초)보다 오래, 전사문 없이 소리만 들어온다
            crisis_session.note_elder_audio(state, 3000)
            await asyncio.sleep(0.02)
        assert "medical_2_guide" not in sink.played
        up.push(*api.elder("허리가 너무 아파서 움직이질 못하겠어"))
        await pump
    state, _, _ = _run(api, script)
    assert "움직이질 못하겠어" in state["emergencies"][0]["answers"][0]["answer"]


def test_missing_transcript_after_speech_moves_on_quickly(monkeypatch):
    monkeypatch.setattr(crisis_session, "ANSWER_TIMEOUT_S", 60)

    async def script(up, sink, state, pump):
        up.push(*Gemini.elder("화장실에서 쓰러졌어"))
        for shown in ("medical_1_safe", "medical_2_guide"):
            await _until(lambda: shown in sink.played)
            await asyncio.sleep(0.02)
            crisis_session.note_elder_audio(state, 3000)
        await pump
    _, sink, _ = _run(Gemini, script)
    assert sink.played[-1] == "medical_3_close"


def test_recorded_clips_match_the_script():
    clips = crisis_session.load_clips()
    assert set(clips) == {s.id for s in crisis.ALL_STEPS}
    assert all(len(pcm) > 48000 for pcm in clips.values())


def test_changed_wording_without_new_recording_is_refused(monkeypatch):
    step = crisis.Step("suicide_1_safe", "바뀐 문구")
    monkeypatch.setattr(crisis, "ALL_STEPS", (step,))
    with pytest.raises(RuntimeError):
        crisis_session.load_clips()
