from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

from agent.brain import OUTBOX_LOCK
from agent.privacy import said

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("worker")

ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = ROOT / "runtime" # brain.py가 쓰는 append 로그/원장류 임시 파일 전용 폴더 — agent/brain.py와 공유

POLL_SECONDS = 2

# server.py가 통화 종료 시 여기 한 줄씩 남긴다 — 실제 Spring 전송과 채점 모델 호출, 보호자
# 요약 SMS 발송을 이 파일을 폴링하며 여기서 처리한다.
CALL_RESULT_OUTBOX = RUNTIME_DIR / "call_results" / "outbox.jsonl"
CALL_RESULT_PROCESSED_FILE = RUNTIME_DIR / "call_results" / "processed.txt"
SPRING_BASE_URL = os.environ.get("SPRING_BASE_URL", "http://localhost:8080")


def process_once() -> int:
    return process_call_results_once()


# --------------------------------------------------------------------------
# call_results_outbox -> Spring POST /internal/call-results (X-API-KEY 인증)
# --------------------------------------------------------------------------


ASSESS_URL = os.environ.get("ASSESS_URL", "").strip()
ASSESS_TIMEOUT = float(os.environ.get("ASSESS_TIMEOUT", "20"))


def _placeholder_assessment(reason: str, measured_at: str) -> tuple[dict, list]:
    """채점 서비스를 못 쓸 때. 진짜 값이 아님을 risk_level/summary에 박아둔다.

    measured_at은 None을 쓰지 않는다 — Spring Assessment.measuredAt이 non-null이라
    None을 보내면 DB엔 NULL로 저장되고, 프론트는 DateTime.parse(null)에서 그대로
    죽어버린다("다시 시도" 에러 화면). 대신 통화 종료 시각(ended_at)을 쓴다.
    """
    log.warning("compute_assessment: %s — placeholder 반환", reason)
    return {
        "measured_at": measured_at,
        "depression_score": 0.5, "emotional_stability": 0.5, "health_risk": 0.5,
        "cognitive_score": 0.5, "overall_risk": 0.5, "risk_level": "OBSERVE",
        "summary": f"채점 미연동({reason}) — placeholder 값입니다.",
        "recommendation": "채점 서비스 연동 후 재확인 필요.",
    }, []


def compute_assessment(call_log_entries: list, logic_data: dict, emergencies: list, measured_at: str, item_judgments: dict | None = None) -> tuple[dict, list, list | None]:
    """채점 서비스(hyope-ai serve/)에 위임한다.

    ASSESS_URL이 없으면 예전처럼 placeholder를 반환한다. 채점 서비스 없이도
    통화 → Spring 전송 파이프라인은 그대로 돌아야 하기 때문이다. 이 경로엔
    척도 판정이 없어 incomplete_categories를 낼 수 없으므로 None을 돌려주고,
    호출부가 outbox entry(brain.py가 통화 흐름 기준으로 낸 값)로 대체하게 한다.

    여기는 통화가 끝난 뒤 worker가 폴링하며 도는 경로라 지연에 여유가 있다.
    실패하면 예외를 그대로 올려 process_call_results_once가 재시도/포기를 판단하게 둔다 —
    placeholder를 Spring에 보내고 처리완료로 찍어버리면 그 통화의 진짜 점수는
    영영 못 만든다.
    """
    if not ASSESS_URL:
        assessment, adherence_records = _placeholder_assessment("ASSESS_URL 미설정", measured_at)
        return assessment, adherence_records, None

    resp = requests.post(
        ASSESS_URL,
        json={"call_log_entries": call_log_entries,
              "logic_data": logic_data,
              "emergencies": emergencies,
              "item_judgments": item_judgments or {}},
        timeout=ASSESS_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    assessment = data["assessment"]
    # serve/assess.py는 통화 시각을 모르니 measured_at을 항상 None으로 두고
    # "worker.py가 채운다"고 위임한다 — 그 계약을 여기서 이행한다.
    assessment["measured_at"] = measured_at
    # incomplete_categories는 척도 판정(logic_data) 기준이라 통화 흐름 기준인
    # entry 쪽 값보다 정확하다 — 얹혀 있으면 그대로 쓴다(빈 리스트도 유효한 값).
    return assessment, data.get("adherence_records", []), data.get("incomplete_categories", [])


def load_call_result_processed() -> set[str]:
    if CALL_RESULT_PROCESSED_FILE.exists():
        return set(CALL_RESULT_PROCESSED_FILE.read_text(encoding="utf-8").split())
    return set()


def mark_call_result_processed(entry_id: str) -> None:
    CALL_RESULT_PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
    with CALL_RESULT_PROCESSED_FILE.open("a", encoding="utf-8") as f:
        f.write(entry_id + "\n")


# --------------------------------------------------------------------------
# 재시도 정책
# * 예전엔 어떤 예외든 "다음 폴링에 재시도"였다 — 그래서 몇 번을 보내도 똑같이 실패하는 요청
# * (Spring 400: 필수값 누락/형식 오류, outbox 항목의 키 누락 등)이 2초마다 영원히 반복됐다.
# * 이제 실패를 둘로 나눈다:
# *   - 일시적 실패(연결 오류, 타임아웃, 5xx, 408/429): 지수 백오프로 재시도하되, 통화 결과가
# *     기록된 지 CALL_RESULT_MAX_RETRY_AGE가 지나면 포기한다(서버가 계속 500을 내는 경우 대비).
# *   - 영구적 실패(그 외 4xx, 항목 데이터 오류): 재시도하지 않는다.
# * 포기한 항목은 버리지 않고 failed.jsonl에 원본 + 오류 내용을 남긴 뒤 처리완료로 넘긴다 —
# * 원인을 고친 뒤 그 줄을 outbox에 다시 넣으면(id를 processed.txt에서 빼고) 재전송된다.
# * 빈 값을 임의로 채워서 억지로 통과시키지 않는다 — 잘못된 데이터가 저장되는 것보다
# * 저장이 안 되고 실패 기록에 남는 쪽이 낫다.
# --------------------------------------------------------------------------
CALL_RESULT_FAILED_FILE = RUNTIME_DIR / "call_results" / "failed.jsonl"
CALL_RESULT_MAX_RETRY_AGE = float(os.environ.get("CALL_RESULT_MAX_RETRY_AGE", str(24 * 3600)))  # 초
RETRY_BACKOFF_MAX = 300.0  # 백오프 상한(초) — 2, 4, 8, … 최대 5분 간격
_TRANSIENT_HTTP_STATUS = {408, 429}

# 일시적 실패 항목의 메모리 상태: id -> {"attempts", "next_at", "first_seen"}.
# * 재시작하면 초기화되지만, 포기 기준은 항목 자체의 filed_at(파일에 남음)이라 재시작해도
# * 하루가 지난 항목은 결국 포기된다.
_retry_state: dict[str, dict] = {}


def _is_permanent_failure(exc: Exception) -> bool:
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        status = exc.response.status_code
        return 400 <= status < 500 and status not in _TRANSIENT_HTTP_STATUS
    # 항목 자체가 깨진 경우(키 누락, 타입 오류) — 다시 보내도 똑같이 실패한다.
    return isinstance(exc, (KeyError, TypeError))


def _describe_error(exc: Exception) -> str:
    text = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        body = (exc.response.text or "")[:500]
        if body:
            # 채점 서비스의 422 응답에는 보낸 대화가 그대로 들어 있을 수 있다. Spring 오류에는 없다.
            from_spring = (exc.response.url or "").startswith(SPRING_BASE_URL)
            text += f" | response body: {body if from_spring else said(body)}"
    return text


def record_call_result_failure(entry_id: str, reason: str, error: str, entry: dict | None = None, raw_line: str | None = None) -> None:
    CALL_RESULT_FAILED_FILE.parent.mkdir(parents=True, exist_ok=True)
    with CALL_RESULT_FAILED_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "id": entry_id,
            "reason": reason,          # permanent | retry_age_exceeded | corrupt_line
            "error": error,
            "failed_at": time.time(),
            "entry": entry,
            "raw_line": raw_line,
        }, ensure_ascii=False) + "\n")
    mark_call_result_processed(entry_id)
    _retry_state.pop(entry_id, None)


def pending_call_results() -> list[dict]:
    if not CALL_RESULT_OUTBOX.exists():
        return []
    processed = load_call_result_processed()
    entries = []
    for line in CALL_RESULT_OUTBOX.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        # * 깨진 줄 하나 때문에 예외가 나면 그 뒤의 모든 통화 결과 전송이 막힌다 —
        # * 그 줄만 실패 기록으로 옮기고 나머지는 계속 처리한다.
        try:
            entry = json.loads(line)
            entry_id = entry["id"]
        except (ValueError, KeyError, TypeError) as e:
            bad_id = _bad_line_id(line)
            if bad_id not in processed:
                log.error("corrupt outbox line skipped (%s): %s", bad_id, e)
                record_call_result_failure(bad_id, "corrupt_line", f"{type(e).__name__}: {e}", raw_line=line)
                processed.add(bad_id)
            continue
        if entry_id not in processed:
            entries.append(entry)
    return entries


def _rewrite(path: Path, lines: list[str]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    os.replace(tmp, path)


def delete_old_transcripts() -> None:
    # * 대화 전체는 전송이 끝나면 바로, 전송하지 못했어도 CALL_RESULT_MAX_RETRY_AGE가 지나면 지운다.
    processed = load_call_result_processed()
    if processed and CALL_RESULT_OUTBOX.exists():
        with OUTBOX_LOCK:
            lines = [x for x in CALL_RESULT_OUTBOX.read_text(encoding="utf-8").splitlines() if x.strip()]
            left = [x for x in lines if _line_id(x) not in processed]
            if len(left) < len(lines):
                _rewrite(CALL_RESULT_OUTBOX, left)
        _rewrite(CALL_RESULT_PROCESSED_FILE, [])  # outbox에서 줄이 사라졌으니 번호도 더 필요 없다

    if CALL_RESULT_FAILED_FILE.exists():
        lines = CALL_RESULT_FAILED_FILE.read_text(encoding="utf-8").splitlines()
        kept = [_strip_if_old(x) for x in lines]
        if kept != lines:
            _rewrite(CALL_RESULT_FAILED_FILE, kept)


def _line_id(line: str) -> str:
    try:
        return json.loads(line)["id"]
    except (ValueError, KeyError, TypeError):
        return _bad_line_id(line)


def _bad_line_id(line: str) -> str:
    return "BAD-" + hashlib.sha1(line.encode("utf-8")).hexdigest()[:12]


def _strip_if_old(line: str) -> str:
    # * 언제, 누구의 결과를 왜 못 보냈는지만 남기고 대화 내용은 뺀다.
    item = json.loads(line)
    entry = item.get("entry") or {}
    if item.get("deleted") or time.time() - (entry.get("filed_at") or item["failed_at"]) < CALL_RESULT_MAX_RETRY_AGE:
        return line
    item["entry"] = {k: entry.get(k) for k in ("id", "recipient_id", "call_log", "filed_at")}
    item["raw_line"], item["deleted"] = None, True
    return json.dumps(item, ensure_ascii=False)


def push_call_result(entry: dict) -> None:
    assessment, adherence_records, incomplete_categories = compute_assessment(
        entry["call_log_entries"], entry["logic_data"], entry["emergencies"],
        entry["call_log"]["ended_at"], entry.get("item_judgments", {}),
    )
    if incomplete_categories is None:
        # 채점 서비스 미연동(placeholder) 경로 — entry 쪽 값으로 대체.
        # 이 필드 없는 예전 outbox 항목과도 하위호환.
        incomplete_categories = entry.get("incomplete_categories", [])
    # * assessment.summary는 Spring의 AssessmentService.checkAndCreateNotification이 그대로
    # * "오늘의 리포트가 도착했어요" 알림의 서브텍스트로 쓰고, 리포트 상세 화면(AssessmentResponse.
    # * summary)에도 노출된다 — 그런데 채점 서비스(ASSESS_URL)가 없으면 이 필드는 "채점
    # * 미연동... placeholder 값입니다" 같은 의미 없는 문구다. entry["summary_sms_text"]에 이미
    # * agent/brain.py가 만든 실제 통화 요약(카테고리별 기존/신규 대조, OO 호소 등)이 있으니,
    # * 있으면 그걸로 덮어써서 대시보드에 진짜 내용이 뜨게 한다.
    assessment.setdefault("evidence", {
        "judgments": {k: v.get("judgment") for k, v in entry["logic_data"].items()},  # 앱의 영역별 상태
    })
    full_summary = entry.get("summary_sms_text")
    if full_summary:
        assessment["summary"] = full_summary
    payload = {
        "result_id": entry["id"],  # 같은 결과를 다시 보내도 Spring이 한 번만 저장하게 한다
        "recipient_id": entry["recipient_id"],
        "call_log": entry["call_log"],
        "call_log_entries": [],  # 대화 전체는 보내지 않는다. 이전 백엔드가 이 필드를 요구해 빈 목록만 남긴다
        "evidence_sentences": entry.get("evidence_sentences", []),
        "assessment": assessment,
        "adherence_records": adherence_records,
        "profile_updates": entry["profile_updates"],  # Spring 원본 스펙엔 없는 확장 필드 — 조율 필요
        "incomplete_categories": incomplete_categories,
        "not_asked_categories": entry.get("not_asked_categories", []),
    }
    resp = requests.post(
        f"{SPRING_BASE_URL}/internal/call-results",
        json=payload,
        headers={"X-API-KEY": os.environ.get("INTERNAL_API_KEY", "")},
        timeout=10.0,
    )
    resp.raise_for_status()


def process_call_results_once() -> int:
    # * 통화 요약 SMS는 여기서 안 보낸다 — server.py가 통화 종료 즉시(brain.write_call_result_outbox
    # * 반환값으로) 직접 보낸다(send_resource_sms와 동일한 패턴). 예전엔 push_call_result(Spring
    # * POST) 성공 후에만 보내서, Spring 전송이 실패하면 guardian_phone_number가 정상인데도 SMS가
    # * 영영 안 나가는 문제가 있었다 — 통화 결과를 Spring에 올리는 것과 보호자에게 SMS를 보내는 건
    # * 서로 무관한 일이라 분리했다.
    handled = 0
    now = time.time()
    for entry in pending_call_results():
        entry_id = entry["id"]
        st = _retry_state.get(entry_id)
        if st and now < st["next_at"]:
            continue  # 백오프 대기 중
        log.info("call result: %s (recipient_id=%s)%s", entry_id, entry.get("recipient_id"),
                 f" — retry #{st['attempts']}" if st else "")
        try:
            push_call_result(entry)
        except Exception as e:
            err = _describe_error(e)
            if _is_permanent_failure(e):
                log.error("call result %s rejected permanently — moved to %s: %s",
                          entry_id, CALL_RESULT_FAILED_FILE.name, err)
                record_call_result_failure(entry_id, "permanent", err, entry=entry)
                continue
            st = _retry_state.setdefault(entry_id, {"attempts": 0, "first_seen": now})
            st["attempts"] += 1
            filed_at = entry.get("filed_at") or st["first_seen"]
            if now - filed_at >= CALL_RESULT_MAX_RETRY_AGE:
                log.error("call result %s still failing after %.0fs (%d attempts) — giving up, moved to %s: %s",
                          entry_id, now - filed_at, st["attempts"], CALL_RESULT_FAILED_FILE.name, err)
                record_call_result_failure(entry_id, "retry_age_exceeded", err, entry=entry)
                continue
            delay = min(POLL_SECONDS * 2 ** (st["attempts"] - 1), RETRY_BACKOFF_MAX)
            st["next_at"] = now + delay
            log.warning("call result %s failed (transient, attempt %d) — retry in %.0fs: %s",
                        entry_id, st["attempts"], delay, err)
            continue
        mark_call_result_processed(entry_id)   # ledger advances ONLY on success
        _retry_state.pop(entry_id, None)
        handled += 1
    delete_old_transcripts()
    return handled


def run_forever() -> None:
    # server.py가 백그라운드 스레드로 이걸 직접 호출한다(같은 프로세스 = 같은 파일시스템이라
    # runtime/ 아래 파일을 server.py와 그대로 공유) — CLI로 별도 실행할 때는 main()이 이걸 부른다.
    log.info("watching %s (Ctrl-C to stop)", CALL_RESULT_OUTBOX)
    while True:
        process_once()
        time.sleep(POLL_SECONDS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Call result worker")
    parser.add_argument("--once", action="store_true", help="drain the backlog and exit")
    args = parser.parse_args()

    if args.once:
        n = process_once()
        log.info("done: %d item(s) processed", n)
        return

    run_forever()


if __name__ == "__main__":
    main()
