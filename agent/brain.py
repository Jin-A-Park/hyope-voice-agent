
# * 통화 state 생성, 통화 결과 파일 기록.
# * 스테이지 상태머신(어떤 스테이지가 우선인지, 질문을 어떻게 고르는지)은 agent/stages.py에 있다 —
# * 이 파일은 그 외 콜 전반의 부가 정보(logic_data/emergencies/call_log_entries 등)와 Spring 전송용
# * 결과 파일 기록만 다룬다. 6개 툴의 실제 구현/스키마는 agent/tools.py에 있다.
# ! 네트워킹(FastAPI, WebSocket, HTTP 클라이언트) & 데이터 주고받기 x

from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from agent import crisis, stages, tools
from agent.privacy import log_conversation

ROOT = Path(__file__).resolve().parent.parent

# worker.py가 전송이 끝난 줄을 지우며 파일을 다시 쓰는 동안 새 결과가 끼어들어 사라지지 않게 한다.
OUTBOX_LOCK = threading.Lock()

# ? inbox/outbox부분 로직 검토 필요
RUNTIME_DIR = ROOT / "runtime" # worker.py가 드레인하는 append 로그/원장류 임시 파일 전용 폴더
CALL_RESULT_OUTBOX = RUNTIME_DIR / "call_results" / "outbox.jsonl" # 통화 종료 시 여기 한 줄 추가 (worker.py가 Spring으로 드레인)
# 로컬 테스트용 — 실제 SMS 발송/Spring 연동과 무관하게, 통화마다 만들어진 요약 SMS 본문을 그대로
# 텍스트 파일로 남긴다. guardian_phone_number가 없거나 SMS 인증정보가 없어도(로컬 개발 환경)
# 요약 내용 자체는 항상 눈으로 확인할 수 있게 하기 위한 디버그 산출물 — Spring/worker.py와 무관.
CALL_SUMMARIES_DIR = RUNTIME_DIR / "call_summaries"
CRISIS_ALERT_INBOX = RUNTIME_DIR / "alerts" / "inbox.jsonl"      # 위기 감지 즉시 한 줄 추가 (worker.py가 발송)
CRISIS_RECORDS_FILE = RUNTIME_DIR / "alerts" / "records.jsonl"   # 위기 종류/안내/전달 결과 — 팀 확인용

def spring_timestamp(dt: datetime | None = None) -> str:
    # * Spring의 LocalDateTime과 맞는 tz 없는 ISO-8601 문자열(예: "2026-06-18T10:00:00").

    dt = dt or datetime.now(ZoneInfo("Asia/Seoul"))
    return dt.replace(tzinfo=None).isoformat(timespec="seconds")

def _default_profile() -> dict:
    # * 어르신 히스토리가 아직 없을 경우, 빈 파일 경로 초기화

    path = ROOT / "static" / "recipient_profile.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

def new_call_state(call_id: str, profile: dict | None) -> dict:
    # * 한 통화의 상태 — 웹소켓 연결 동안만 존재한다. 스테이지 상태머신 자체(_stage_buffer)는
    # * agent/stages.py의 CallStageBuffer가 담당하고, 여기엔 그 외 콜 전반의 부가 정보만 둔다.
    # * profile은 통화 시작 시 넘겨받아 CallStageBuffer 생성 시 INTEREST/EVENT 질문은행 개인화에 쓰인다.

    profile = profile if profile is not None else _default_profile()
    return {
        "_stage_buffer": stages.get_or_create_buffer(call_id, profile),
        "logic_data": {},         # stage_type(value) -> {"judgment", "reason"}, filled by check_in
        "item_judgments": {},     # question_id -> {"judgment", "reason"}, filled by check_in — 문항
                                   # 단위라 "medication_entry"/"meal_entry"처럼 같은 스테이지 안 문항이
                                   # 여럿이어도 서로 안 덮어씀. serve/assess.py의 복약/식사 이행 판단용.
        "emergencies": [],        # agent/crisis.py의 open_crisis가 채운다. 문장이 들어 있어 그대로 내보내면 안 된다(family_view 참고)
        "_crisis_active": None,   # 지금 진행 중인 위기 대응 절차("suicide"/"medical"/"abuse")
        "profile_updates": [],    # [{"action","kind","text"|"hobby_name"|"event_id","reason"}, ...] — filled by
                                   # update_recipient_profile, pushed to Spring at call end, next-call-only
        "call_log_entries": [],   # [{"sequence","question","answer","asked_at"}, ...] for Spring's call_log_entries
        "_last_offered_resources": None,  # check_external_api_necessity가 마지막으로 안내한
                                           # [{"name","phone","address"}, ...] 장소 목록
        "_unresolved_questions": [],  # [{"stage","question_id"}, ...] — fail_count 한계 초과로 포기된 질문
                                       # (사람이 나중에 검토하라는 표시 용도)
        "_last_agent_utterance": None,     # 직전 턴에 에이전트가 실제로 말한 문장 — 다음 어르신 답변과 페어링
        "_last_agent_utterance_at": None,  # 위 발화가 시작된 시각(ISO, tz 없음) — asked_at으로 씀
        "_call_started_at": None,  # browser_ws/call_stream_ws가 세션 열 때 채움 — call_log.started_at
    }

# --------------------------------------------------------------------------
# 통화 결과 파일 기록 (worker.py가 드레인)
# --------------------------------------------------------------------------

def _write_call_summary_debug_file(
    cr_id: str, recipient_id, recipient_name: str, guardian_phone_number: str | None, summary_sms_text: str,
) -> None:
    # * 로컬 테스트용 산출물 — Spring/ClawOps 연동 여부와 무관하게 통화가 끝날 때마다 요약 SMS
    # * 본문을 그대로 파일로 남긴다(runtime/call_summaries/CR-xxxx.txt). guardian_phone_number가
    # * 없어 실제로는 문자가 안 나가는 경우(로컬 개발 환경 등)에도 내용을 눈으로 확인할 수 있다.
    # * 대화 내용이 담기므로 로컬에서 LOG_CONVERSATION=true로 켠 경우에만 만든다.
    if not log_conversation():
        return
    CALL_SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    header = (
        f"call_result_id: {cr_id}\n"
        f"recipient_id: {recipient_id}\n"
        f"recipient_name: {recipient_name}\n"
        f"guardian_phone_number: {guardian_phone_number or '(없음 — 실제 SMS 발송 대상 아님)'}\n"
        f"generated_at: {spring_timestamp()}\n"
        "---\n"
    )
    (CALL_SUMMARIES_DIR / f"{cr_id}.txt").write_text(header + summary_sms_text, encoding="utf-8")


def _append_jsonl(path: Path, item: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


def file_crisis_alert(state: dict, record: dict) -> None:
    # * 통화가 끝나기를 기다리지 않고 바로 남긴다 — 발송은 worker.py의 알림 스레드가 한다.
    metadata = state.get("_metadata") or {}
    profile = metadata.get("profile") or {}
    signal = f"{crisis.LABEL[record['type']]} 신호"
    if record["audience"] == "family" and profile.get("share_crisis_quotes") is True:
        signal += f": {record['sentence']}"
    alert = {
        "id": f"CA-{uuid.uuid4().hex[:12]}",
        "recipient_id": metadata.get("recipient_id"),
        "recipient_name": profile.get("recipient_name") or "대상자",
        "guardian_phone_number": profile.get("guardian_phone_number") if record["audience"] == "family" else None,
        "type": record["type"], "audience": record["audience"], "signal": signal, "filed_at": time.time(),
    }
    record["alert_id"] = alert["id"]
    if alert["recipient_id"] is None:
        return  # 브라우저 데모 — 실제 어르신이 아니므로 아무에게도 알리지 않는다
    _append_jsonl(CRISIS_ALERT_INBOX, alert)


def add_entry(state: dict, answer: str) -> None:
    # * 어르신의 답 하나를 기록한다. 아직 아무 질문도 나가지 않은 상태의 발화는 짝지을 게 없어 버린다.
    question = state.get("_last_agent_utterance")
    if not question or not answer.strip():
        return
    entry = {
        "sequence": len(state["call_log_entries"]) + 1, "question": question, "answer": answer,
        "asked_at": state.get("_last_agent_utterance_at") or spring_timestamp(),
    }
    areas = state.pop("_evidence_for", None)  # agent/tools.py가 이 답을 문제로 판정한 영역
    if areas:
        entry["evidence_for"] = areas
    state["call_log_entries"].append(entry)


def evidence_sentences(state: dict) -> list[dict]:
    # * 대화 전체 대신 백엔드에 저장할, 판단 근거가 된 문장. 백엔드는 이 문장들을 가족용 응답에 넣지 않는다.
    def crisis_sentence(kinds: list[str], sentence: str, said_at: str) -> dict:
        kind = crisis.ABUSE if crisis.ABUSE in kinds else kinds[0]
        return {"kind": "ABUSE" if kind == crisis.ABUSE else "CRISIS", "category": kind,
                "sentence": sentence, "said_at": said_at}

    entries, result = state["call_log_entries"], []
    for e in entries:
        kinds = [e["crisis"]] if e.get("crisis") else crisis.detect(e["answer"])
        if kinds:
            result.append(crisis_sentence(kinds, e["answer"], e["asked_at"]))
        else:
            # 학대 의심 통화의 다른 근거에도 관련 이야기가 섞일 수 있어("지난주에 그랬어요") 같은 등급으로 둔다.
            kind = "ABUSE" if crisis.abuse_seen(state) else "GENERAL"
            result += [{"kind": kind, "category": area, "sentence": e["answer"], "said_at": e["asked_at"]}
                       for area in e.get("evidence_for", [])]
    for record in state["emergencies"]:  # 전사문에는 없고 모델만 들은 말
        if not any(record["sentence"].strip() in e["answer"] for e in entries):
            result.append(crisis_sentence([record["type"]], record["sentence"], record["flagged_at"]))
    return result


def write_call_result_outbox(state: dict, status: str) -> dict | None:
    # * Spring 전송용 원본 데이터를 로컬에 남긴다(실제 POST는 worker.py가 폴링) — recipient_id가
    # * 없는 브라우저 데모는 Spring 아웃박스(아래 CALL_RESULT_OUTBOX 파일)는 건너뛰지만, 로컬
    # * 테스트용 요약 디버그 파일(_write_call_summary_debug_file)은 recipient_id 유무와 무관하게
    # * 항상 남긴다 — 사용자가 주로 브라우저 데모로 로컬 테스트를 하기 때문에, 여기서까지 건너뛰면
    # * 요약 기능을 로컬에서 확인할 방법이 없어진다.
    # *
    # * 반환값: 통화 요약 SMS를 호출부(server.py)가 그 자리에서 바로 보낼 수 있게
    # * {"guardian_phone_number", "recipient_name", "summary_sms_text"}를 돌려준다 — guardian_phone_number가
    # * 없으면(브라우저 데모/보호자 미등록) None. send_resource_sms(도움처 안내 문자)가 Spring/worker.py
    # * 왕복 없이 통화 중 바로 나가는 것과 같은 패턴이다 — 예전엔 이 요약 SMS를 worker.py가
    # * push_call_result(Spring POST) 성공한 뒤에만 보냈는데, Spring 전송이 실패하면(예: 페이로드
    # * 거부, 일시적 5xx) SMS까지 영영 안 나가는 문제가 실제로 있었다(guardian_phone_number는
    # * 정상적으로 채워져 있는데도 문자가 안 감). Spring 전송 성공 여부와 SMS 발송은 서로 무관해야
    # * 하므로 분리한다.

    metadata = state.get("_metadata") or {}
    recipient_id = metadata.get("recipient_id")

    unsaved_answer = state.pop("_unsaved_answer", None)  # 답하신 직후 전화가 끊기면 마지막 답이 남아 있다
    if unsaved_answer:
        add_entry(state, unsaved_answer())
    for record in state["emergencies"]:
        _append_jsonl(CRISIS_RECORDS_FILE, {
            "recipient_id": recipient_id, "ended_at": spring_timestamp(),
            **{k: v for k, v in record.items() if k not in ("sentence", "answers")},  # 말씀은 evidence_sentences로만 보낸다
        })

    # 안 물은 영역은 '미실시'로, 물었어야 하는데 답을 못 얻은 영역은 따로 남겨 앱까지 보낸다.
    tools.mark_not_asked(state["logic_data"])
    incomplete_categories, not_asked_categories = tools.screening_gaps(state["logic_data"])

    # 여기서부터 아래는 전부 가족에게 나가는 내용이다 — state를 직접 읽지 말고 view만 쓴다.
    view = crisis.family_view(state)

    # 통화 종료 시 보호자에게 보낼 요약 — 보호자 전화번호는 통화 시작 시 Spring이 넘겨준 profile에
    # 실려 온다(check_external_api_necessity가 이미 같은 profile에서 address를 읽는 것과 동일한
    # 경로, integrations/dispatch.py 참고). 없으면(Spring이 아직 이 필드를 안 보내주거나 보호자가
    # 미등록인 경우) 아래 호출부가 SMS 발송을 건너뛴다. 예전 emergency-alerts 응답이
    # "010-1234-5678"처럼 하이픈 섞어 내려보냈던 것과 같은 이유로, 여기서도 방어적으로 하이픈/공백을
    # 제거해둔다(ClawOps가 정규화된 번호를 기대함).
    guardian_phone_number = (metadata.get("profile") or {}).get("guardian_phone_number")
    if guardian_phone_number:
        guardian_phone_number = guardian_phone_number.replace("-", "").replace(" ", "")
    recipient_name = (metadata.get("profile") or {}).get("recipient_name") or "대상자"

    # 상세 버전(카테고리별 기존/신규 대조, OO 호소 등)은 디버그 파일/추후 확장용으로만 쓴다 — 실제
    # SMS 본문에 그대로 실으면 ClawOps의 200바이트 제한(clawops.BadRequestError)에 걸려 아예
    # 발송이 거부된다(실제 통화에서 발견됨). SMS엔 build_call_summary_highlights()가 만드는
    # 압축판(문제있음류 카테고리 라벨만 나열)만 싣는다.
    full_summary_text = tools.build_call_summary_text(view["logic_data"], state["_stage_buffer"], metadata.get("profile") or {})
    profile_updates_text = tools.build_profile_updates_text(view["profile_updates"])
    if profile_updates_text:
        full_summary_text += "\n\n[근황/취미 업데이트]\n" + profile_updates_text
    sms_highlights = tools.build_call_summary_highlights(view["logic_data"])
    if view["summary"] is not None:
        full_summary_text = sms_highlights = view["summary"]

    cr_id = f"CR-{uuid.uuid4().hex[:12]}"  # worker.py의 처리완료 원장(ledger) 키 — 요약 디버그 파일명도 같이 씀
    _write_call_summary_debug_file(cr_id, recipient_id, recipient_name, guardian_phone_number, full_summary_text)

    summary_for_sms = (
        {
            "guardian_phone_number": guardian_phone_number,
            "recipient_name": recipient_name,
            "summary_sms_text": sms_highlights,
        }
        if guardian_phone_number
        else None
    )

    if recipient_id is None:
        return summary_for_sms  # 브라우저 데모/테스트 — Spring 아웃박스는 여기서 스킵(디버그 파일은 이미 위에서 남겼음)

    CALL_RESULT_OUTBOX.parent.mkdir(parents=True, exist_ok=True)
    with OUTBOX_LOCK, open(CALL_RESULT_OUTBOX, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "id": cr_id,
            "recipient_id": recipient_id,
            "call_log": {
                "started_at": state.get("_call_started_at"),
                "ended_at": spring_timestamp(),
                "status": status,
            },
            "call_log_entries": view["call_log_entries"],
            "evidence_sentences": evidence_sentences(state),
            "logic_data": view["logic_data"],
            "item_judgments": view["item_judgments"],
            "emergencies": view["emergencies"],
            "profile_updates": view["profile_updates"],
            "incomplete_categories": incomplete_categories,
            "not_asked_categories": not_asked_categories,
            "unresolved_questions": state.get("_unresolved_questions") or [],
            "guardian_phone_number": guardian_phone_number,
            "recipient_name": recipient_name,
            "summary_sms_text": full_summary_text,
            "filed_at": time.time(),
        }, ensure_ascii=False) + "\n")

    return summary_for_sms

def write_minimal_call_result(recipient_id, status: str) -> None:
    # * state 없이(발신 실패, 무응답/통화중 콜백처럼 통화가 시작도 못 한 경우) 빈 값으로 최소 결과만 기록한다.
    # * started_at을 None으로 두면 Spring CallResultService.saveAll()의 필수값 검증(둘 다 non-null)에
    # * 걸려서 이 결과가 영원히 저장 실패 → 재시도 루프에 빠진다. 시도한 시각을 그대로 쓴다(연결이 안
    # * 됐을 뿐 "시도"는 이 시점에 일어났으므로 의미상으로도 맞다).
    # * 통화가 시작도 못 했으니 요약할 내용이 없다 — guardian_phone_number도 없다.

    now = spring_timestamp()
    CALL_RESULT_OUTBOX.parent.mkdir(parents=True, exist_ok=True)
    with OUTBOX_LOCK, open(CALL_RESULT_OUTBOX, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "id": f"CR-{uuid.uuid4().hex[:12]}",
            "recipient_id": recipient_id,
            "call_log": {"started_at": now, "ended_at": now, "status": status},
            "call_log_entries": [], "logic_data": {}, "emergencies": [], "profile_updates": [],
            "guardian_phone_number": None, "recipient_name": None, "summary_sms_text": "",
            "filed_at": time.time(),
        }, ensure_ascii=False) + "\n")
