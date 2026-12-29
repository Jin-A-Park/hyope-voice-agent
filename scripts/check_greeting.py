"""실제 모델에게 첫인사를 여러 번 시켜 'AI 상담원' 고지가 빠지지 않는지 확인한다(1-10).

가상 어르신만 쓰고 전화, 문자, Spring에는 연결하지 않는다. GEMINI_API_KEY가 필요하다.
지어낸 과거 이야기는 자동으로 다 가려낼 수 없으므로 전체 인사말을 출력한다.

    python -X utf8 -m scripts.check_greeting --count 20
"""
import argparse
import asyncio
import os
import re
import sys

from dotenv import load_dotenv

import gemini_loader
from agent import brain, stages

PROFILES = [
    {},
    {"recipient_name": "김순자", "hobbies": ["화투"], "recent_events": [{"text": "손주 돌잔치"}]},
]
# 첫인사에서 나오면 안 되는 말: 저장된 적 없는 지난 통화나 과거 이야기
PAST = re.compile(r"지난\s?번|저번|지난주|어제|그때|전에\s?(말씀|통화)|오랜만|또\s?전화|다시\s?전화")




class _Sink:
    def __init__(self):
        self.text = ""

    async def send_audio(self, data): ...

    async def send_event(self, event):
        if event["type"] == "transcript" and event["role"] == "agent":
            self.text += event["delta"]
        elif event["type"] == "turn_done":
            raise asyncio.CancelledError  # 첫인사까지만 듣는다


async def _greet(i: int, model: str, limit: asyncio.Semaphore) -> str:
    async with limit:
        call_id, sink = f"greeting-{i}", _Sink()
        state = brain.new_call_state(call_id, PROFILES[i % len(PROFILES)])
        try:
            async with asyncio.timeout(25), gemini_loader._open_session(model) as upstream:
                try:
                    await gemini_loader._pump_upstream(upstream, sink, state, call_id)
                except asyncio.CancelledError:
                    if not sink.text:
                        raise
        finally:
            stages.release_buffer(call_id)
        return sink.text.strip()


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--model", default=os.environ.get("DEFAULT_CALL_MODEL", "gemini-3.1-flash-live-preview"))
    args = parser.parse_args()
    limit = asyncio.Semaphore(4)
    results = await asyncio.gather(*(_greet(i, args.model, limit) for i in range(args.count)), return_exceptions=True)
    missing = past = errors = 0
    for i, r in enumerate(results, 1):
        if isinstance(r, BaseException):
            errors += 1
            print(f"{i:2} 오류 {type(r).__name__}: {str(r)[:120]}")
            continue
        first = re.split(r"(?<=[.!?])\s*", r)
        no_ai = not re.search(r"(AI|에이아이|인공지능)\s*상담", " ".join(first[:2]))
        old = bool(PAST.search(r))
        missing, past = missing + no_ai, past + old
        print(f"{i:2} {'고지 누락 ' if no_ai else ''}{'과거 이야기 ' if old else ''}{r}")
    print(f"\n성공 {len(results) - errors}회 중 고지 누락 {missing}건, 과거 이야기 의심 {past}건 / 오류 {errors}회")
    return 1 if missing or past or errors else 0


if __name__ == "__main__":
    load_dotenv()
    sys.exit(asyncio.run(main()))
