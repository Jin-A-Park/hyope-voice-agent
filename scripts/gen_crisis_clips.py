# 위기 안내 음성(static/crisis/*.ulaw, 24kHz mono μ-law)을 agent/crisis.py의 문구로 만든다.
# 문구가 바뀐 것만 다시 만든다. 받아쓰기로 한 번 확인하지만, 쓰기 전에 사람이 반드시 직접 들어봐야 한다.
#   python -m scripts.gen_crisis_clips           # 바뀐 문구만
#   python -m scripts.gen_crisis_clips --all     # 전부
from __future__ import annotations

import argparse
import audioop
import base64
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
from pathlib import Path

import requests
from dotenv import load_dotenv

from agent import crisis

OUT = Path(__file__).resolve().parent.parent / "static" / "crisis"
API = "https://generativelanguage.googleapis.com/v1beta/models"


def _post(model: str, body: dict) -> dict:
    for attempt in range(4):
        try:
            r = requests.post(f"{API}/{model}:generateContent", json=body, timeout=30,
                              headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]})
        except requests.Timeout:
            if attempt == 3:
                raise
            continue
        if r.status_code not in (429, 500, 503) or attempt == 3:
            break
        time.sleep(4 * 2 ** attempt)
    if not r.ok:
        raise RuntimeError(f"{model}: HTTP {r.status_code} {r.text[:300]}")
    return r.json()["candidates"][0]["content"]["parts"][0]


# 말투 지시를 문구 앞에 붙이지 않는다 — 지시문까지 소리 내어 읽은 적이 있다.
def _synthesize(step: crisis.Step, model: str, voice: str) -> bytes:
    part = _post(model, {
        "contents": [{"parts": [{"text": step.text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}},
        },
    })
    return base64.b64decode(part["inlineData"]["data"])  # PCM16 24kHz mono


_DIGIT = {"일": "1", "이": "2", "삼": "3", "사": "4", "오": "5", "육": "6", "칠": "7", "팔": "8", "구": "9", "공": "0"}
_SPOKEN_NUMBER = re.compile(r"[일이삼사오육칠팔구공](?:, (?:에, )?[일이삼사오육칠팔구공])+")


def spoken_numbers(text: str) -> list[str]:
    # * "일, 공, 구" -> "109". 문구에서 어르신께 불러 드리는 번호를 순서대로 뽑는다.
    return ["".join(_DIGIT[c] for c in m if c in _DIGIT) for m in _SPOKEN_NUMBER.findall(text)]


def heard_numbers(text: str) -> list[str]:
    return re.findall(r"\d+", re.sub(r"(?<=\d)[\s,.\-에의]+(?=\d)", "", text))


def says_exactly(heard: str, text: str) -> bool:
    # * 번호는 정확히 같아야 하고, 나머지는 받아쓰기의 사소한 차이(힘드세요/힘들으세요)만 허용한다.
    if heard_numbers(heard) != spoken_numbers(text):
        return False

    def plain(t: str) -> str:
        return re.sub(r"[^가-힣]", "", re.sub(r"\d[\d\s\-]*", "", _SPOKEN_NUMBER.sub("", t)))
    return SequenceMatcher(None, plain(heard), plain(text)).ratio() >= 0.93


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--kind", choices=crisis.KINDS, help="한 절차만. 절차 안에서는 같은 모델로 만들어야 목소리가 이어진다")
    parser.add_argument("--tts-model", default="gemini-3.8-flash-tts")
    parser.add_argument("--check-model", default="gemini-2.5-flash", help="받아쓰기 확인용")
    args = parser.parse_args()
    load_dotenv()
    voice = os.environ.get("GEMINI_TTS_VOICE", "Kore")

    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"clips": {}}
    steps = crisis.SCRIPTS[args.kind] if args.kind else crisis.ALL_STEPS
    todo = [s for s in steps if args.all or manifest["clips"].get(s.id) != s.text]

    def build(step: crisis.Step) -> tuple[crisis.Step, bytes, str]:
        for _ in range(2):
            pcm = _synthesize(step, args.tts_model, voice)
            for _ in range(2):  # 받아쓰기 쪽이 틀렸을 수 있으니 음성을 버리기 전에 한 번 더 듣는다
                heard = transcribe(pcm)
                if says_exactly(heard, step.text):
                    return step, pcm, heard
            print(f"{step.id}: 문구와 다르게 들려 다시 만든다 — {heard}")
        raise RuntimeError(f"{step.id}: 문구와 계속 다르게 들린다")

    def transcribe(pcm: bytes) -> str:
        return _post(args.check_model, {"contents": [{"parts": [
            {"text": "이 한국어 음성을 그대로 받아써 주세요. 번호는 숫자로 써 주세요."},
            {"inlineData": {"mimeType": "audio/x-wav", "data": base64.b64encode(_wav(pcm)).decode()}},
        ]}]})["text"].strip()
    manifest["voice"] = voice
    failed: list[str] = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for future in as_completed([pool.submit(build, s) for s in todo]):
            try:
                step, pcm, heard = future.result()
            except Exception as e:
                failed.append(str(e)[:400])
                continue
            (OUT / f"{step.id}.ulaw").write_bytes(audioop.lin2ulaw(pcm, 2))
            manifest["clips"][step.id] = step.text
            # 중간에 실패해도 만든 것까지는 남긴다 — 다시 실행하면 나머지만 만든다
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"{step.id} ({len(pcm) / 48000:.1f}초)\n  문구: {step.text}\n  들림: {heard}")

    if failed:
        raise SystemExit("만들지 못한 음성이 있다. 다시 실행하면 나머지만 만든다.\n" + "\n".join(failed))


def _wav(pcm: bytes) -> bytes:
    import io
    import wave
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(pcm)
    return buf.getvalue()


if __name__ == "__main__":
    main()
