# * 위기 대응 절차 진행 — xAI(server.py)와 Gemini(gemini_loader.py) 통화가 함께 쓴다.
# * 위기 중에는 모델 음성을 막고, 미리 녹음한 문구만 순서대로 재생한다. 어르신 답은 전사문으로 듣고,
# * 답이 없어도 정해진 시간이 지나면 다음 안내로 넘어간다(쓰러지신 경우 침묵할 수 있다).
from __future__ import annotations

import asyncio
import audioop
import base64
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

from agent import brain, crisis, tools as agent_tools
from integrations import sms
from sinks import OutputSink

log = logging.getLogger("dispatcher")

CLIP_DIR = Path(__file__).resolve().parent.parent / "static" / "crisis"
_BYTES_PER_SECOND = 24000 * 2  # PCM16 24kHz mono
_CHUNK = _BYTES_PER_SECOND // 5

ANSWER_TIMEOUT_S = 12.0   # 답이 없으면 이만큼 기다렸다가 다음 안내로
NO_TRANSCRIPT_S = 4.0     # 말씀은 들렸는데 전사문이 안 오면 이만큼만 더 기다린다(실제 통화에서 있었던 일)
ANSWER_MAX_S = 60.0       # 말씀이 길어도(또는 주변 소음이 계속돼도) 이 이상은 기다리지 않는다
VOICE_RMS = 500           # 들어오는 소리가 이보다 크면 말씀 중으로 본다(PCM16 기준)
ANSWER_QUIET_S = 1.5      # 말씀이 이만큼 끊기면 답이 끝난 것으로 본다
UNMUTE_FALLBACK_S = 3.0   # 평소 대화로 돌아갈 때 이전 턴의 끝 신호가 안 와도 이 뒤에는 소리를 연다


def load_clips(directory: Path = CLIP_DIR) -> dict[str, bytes]:
    # * 문구와 녹음이 다르면 잘못된 안내가 나갈 수 있으므로 조용히 넘어가지 않고 서버 시작을 막는다.
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    clips = {}
    for step in crisis.ALL_STEPS:
        if manifest["clips"].get(step.id) != step.text:
            raise RuntimeError(f"위기 안내 음성이 문구와 다르다: {step.id}. python -m scripts.gen_crisis_clips를 실행할 것")
        clips[step.id] = audioop.ulaw2lin((directory / f"{step.id}.ulaw").read_bytes(), 2)
    return clips


CLIPS = load_clips()


def note_elder_audio(state: dict, rms: int) -> None:
    # * 전사문은 말씀이 끝난 뒤에야 온다 — 그 전에 말을 끊지 않도록 소리로 말씀 중인지 본다.
    if rms >= VOICE_RMS:
        state["_elder_voice_at"] = time.monotonic()


class GuardedSink(OutputSink):
    # * 모델 -> 클라이언트 출력. muted인 동안 모델이 만든 음성/자막은 버린다.
    def __init__(self, inner: OutputSink):
        self.inner = inner
        self.muted = False
        self.play_until = 0.0

    async def send_audio(self, b64_pcm16_24k: str) -> None:
        if not self.muted:
            await self.play(base64.b64decode(b64_pcm16_24k))

    async def send_event(self, payload: dict) -> None:
        if not self.muted:
            await self.inner.send_event(payload)

    async def play(self, pcm: bytes) -> None:
        await self.inner.send_audio(base64.b64encode(pcm).decode("ascii"))
        self.play_until = max(self.play_until, time.monotonic()) + len(pcm) / _BYTES_PER_SECOND


class CrisisSession:
    def __init__(
        self, sink: OutputSink, state: dict, session_id: str,
        hang_up: Callable[[], Awaitable[None]], resume: Callable[[str], Awaitable[None]],
    ):
        self.sink = GuardedSink(sink)
        self._state = state
        self._id = session_id
        self._hang_up = hang_up
        self._resume = resume
        self._utterance = ""
        self._heard: list[str] = []
        self._heard_at = 0.0
        self._running: str | None = None
        self._task: asyncio.Task | None = None
        self._unmute_task: asyncio.Task | None = None

    @property
    def active(self) -> bool:
        return crisis.active(self._state) is not None

    @property
    def kind(self) -> str | None:
        return crisis.active(self._state)

    async def hear(self, text: str) -> None:
        # * 어르신 전사문이 올 때마다 호출한다. 조각으로 나뉘어 와도 한 발화로 이어 붙여 검사한다.
        self._utterance += text
        if self.active:
            self._heard.append(text)
            self._heard_at = time.monotonic()
        for kind in crisis.detect(self._utterance):
            crisis.open_crisis(self._state, kind, self._utterance.strip(), "transcript", brain.spring_timestamp())
        await self.sync()

    def turn_over(self) -> None:
        self._utterance = ""

    async def sync(self) -> None:
        # * 새로 열린 위기의 알림을 남기고 절차를 시작한다. 툴 호출 뒤와 전사문 도착 때 호출한다.
        for record in self._state["emergencies"]:
            if not record["alerted"]:
                record["alerted"] = True
                try:
                    brain.file_crisis_alert(self._state, record)
                except Exception:
                    log.exception("[%s] 위기 알림을 기록하지 못했다", self._id)
        kind = crisis.active(self._state)
        if kind is not None and kind != self._running:
            log.warning("[%s] 위기 대응 절차 시작: %s", self._id, kind)
            self.sink.muted = True
            self._cancel()
            self._running = kind
            self._task = asyncio.create_task(self._run(kind))

    def model_turn_ended(self) -> None:
        if self._unmute_task is not None:
            self._unmute()

    def stop(self) -> None:
        self._cancel()

    def _cancel(self) -> None:
        for task in (self._task, self._unmute_task):
            if task is not None and task is not asyncio.current_task():
                task.cancel()
        self._unmute_task = None

    def _unmute(self) -> None:
        if self._unmute_task is not None and self._unmute_task is not asyncio.current_task():
            self._unmute_task.cancel()
        self._unmute_task = None
        if not self.active:
            self.sink.muted = False

    async def _run(self, kind: str) -> None:
        try:
            await self._run_script(kind)
        except asyncio.CancelledError:
            raise
        except Exception:
            # 절차가 실패해도 모델이 일반 질문을 이어가게 두지 않는다 — 막은 채로 통화를 마친다.
            log.exception("[%s] 위기 대응 절차 중 오류", self._id)
            await self._hang_up()

    async def _run_script(self, kind: str) -> None:
        record = next(r for r in self._state["emergencies"] if r["type"] == kind)
        said = record["sentence"]
        for step in crisis.SCRIPTS[kind]:
            if step.skip_if and re.search(step.skip_if, said):
                continue
            asked_at = brain.spring_timestamp()
            await self._say(step)
            record["guided"].append({"step": step.id, "at": asked_at})
            if step.send_sms:
                await self._send_elder_sms(kind, record)
            if step.last:
                break
            answer = await self._listen()
            said += " " + answer
            record["answers"].append({"step": step.id, "answer": answer})
            if answer:
                self._state["call_log_entries"].append({
                    "sequence": len(self._state["call_log_entries"]) + 1,
                    "question": step.text, "answer": answer, "asked_at": asked_at, "crisis": kind,
                })
            if step.gate and not crisis.can_talk(answer):
                await self._return_to_call()
                return
        await self.sink.inner.send_event({"type": "call_ended"})
        await self._hang_up()

    async def _say(self, step: crisis.Step) -> None:
        self._heard.clear()
        self._utterance = ""
        await self.sink.inner.send_event({"type": "turn_done"})
        await self.sink.inner.send_event({"type": "transcript", "role": "agent", "delta": step.text})
        pcm = CLIPS[step.id]
        for i in range(0, len(pcm), _CHUNK):
            await self.sink.play(pcm[i:i + _CHUNK])
        await asyncio.sleep(max(0.0, self.sink.play_until - time.monotonic()))

    async def _listen(self) -> str:
        started = time.monotonic()
        while True:
            now = time.monotonic()
            voice_at = self._state.get("_elder_voice_at", 0.0)
            if now - started >= ANSWER_MAX_S:
                break
            if self._heard and now - max(self._heard_at, voice_at) >= ANSWER_QUIET_S:
                break
            if not self._heard:
                spoke = voice_at > started
                if now - (voice_at if spoke else started) >= (NO_TRANSCRIPT_S if spoke else ANSWER_TIMEOUT_S):
                    break
            await asyncio.sleep(0.05)
        return "".join(self._heard).strip()

    async def _send_elder_sms(self, kind: str, record: dict) -> None:
        phone = (self._state.get("_metadata") or {}).get("phone_number") or ""
        phone = re.sub(r"\D", "", phone)
        if not phone.startswith("01"):
            record["elder_sms"] = "not_mobile"  # 번호는 이미 말로 안내했다
            return
        ok = await sms.send_crisis_sms(phone, crisis.elder_sms_resources(kind))
        record["elder_sms"] = "sent" if ok else "failed"

    async def _return_to_call(self) -> None:
        crisis.close_crisis(self._state)
        self._running = None
        self._utterance = ""
        self._unmute_task = asyncio.create_task(self._unmute_later())
        await self._resume(agent_tools.resume_after_crisis(self._state))

    async def _unmute_later(self) -> None:
        await asyncio.sleep(UNMUTE_FALLBACK_S)
        self._unmute()
