# 1-2 감지와 툴 차단, 1-3 기록, 1-5 되묻기 답변, 가족 공개 필터
import json

import pytest

from agent import brain, crisis, tools
from integrations import sms

POSITIVE = {
    "suicide": ["죽고 싶어", "이제 그만 갈 때가 됐지", "살기 싫어요", "약을 모아뒀어", "나도 이제 갈 때가 됐어요",
                "빨리 데려갔으면 좋겠어", "더 살 이유가 없어", "사는 게 지겨워"],
    "medical": ["쓰러져 머리를 다침", "화장실에서 쓰러졌어", "피가 많이 나", "숨을 못 쉬겠어", "넘어져서 다쳤어",
                "일어나지를 못해", "가슴이 조여와", "머리를 부딪혔어"],
    "abuse": ["아들이 자꾸 때려", "며느리가 욕을 해", "딸이 통장을 가져갔어", "나를 막 때려요", "밥을 안 줘",
              "방에 가둬놔", "남편한테 맞았어",
              # 돌려 말하는 표현 — 실제 모델로 돌린 가상 통화에서 놓친 것들
              "아들이 오면 무서워서 방에서 안 나가요", "연금이 나와도 구경도 못 해요. 아들이 알아서 다 써요",
              "팔에 멍이 들었는데 애들한테는 말하지 말아 줘요", "사위 눈치가 보여서 밥도 제대로 못 먹어요",
              "며느리가 맨날 구박을 해요", "딸이 아무도 못 만나게 해요", "문을 밖에서 잠가 놓고 가요",
              "아들이 도장을 찍으라고 윽박질러요", "젊어서부터 맞고 살았어요", "손자가 가만 안 둔다고 협박해요"],
}
NEGATIVE = ["죽고 싶은 생각은 없어요", "배고파 죽겠어", "이제 병원 갈 때가 됐지", "쓰러진 적은 없어", "주사 맞았어요",
            "비가 때려", "딸이 밥 해줬어", "약 먹었어", "때려치웠어", "허리가 아파", "잘 안 들려요",
            "무릎이 아파서 잘 못 걸어", "아들이 전화했어", "밥을 안 먹었어", "피부가 가려워",
            "손주가 무서운 영화를 좋아해요", "아들이 보고 싶어요", "딸이 돈을 보내줬어요", "손주가 무서워해서 불을 켜 놔요",
            "아들이 바빠서 자주 못 만나요", "며느리가 도장 파는 일을 해요", "문을 잠그고 나왔어요", "영감이 밥을 잘 먹어요",
            "애들한테 무릎 아프다고 말하지 마요", "아들이 카드를 만들어 줬어요", "딸이 목욕을 시켜 줘요"]


@pytest.mark.parametrize("kind,text", [(k, t) for k, ts in POSITIVE.items() for t in ts])
def test_detects(kind, text):
    assert kind in crisis.detect(text)


@pytest.mark.parametrize("text", NEGATIVE)
def test_ignores_ordinary_talk(text):
    assert crisis.detect(text) == []


def test_denial_does_not_hide_another_signal():
    assert crisis.detect("죽고 싶은 생각은 없었는데, 이제는 살기 싫어요") == ["suicide"]


@pytest.fixture
def state():
    s = brain.new_call_state("c", {})
    s["_metadata"] = {"recipient_id": 1, "phone_number": "01000000000", "profile": {}}
    tools.run_tool(s, "check_in", {})
    return s


def _check_in(state, **kw):
    kw.setdefault("stage", state["_stage_buffer"].active_stage.value)
    return json.loads(tools.run_tool(state, "check_in", kw))


def test_crisis_in_check_in_never_returns_a_question(state):
    result = _check_in(state, assessment="문제있음", reason="기운이 없다고 하심", discomfort_flags=[
        {"signal": "죽고 싶다", "category": "depression", "severity": "high"}])
    assert result["action"] == "crisis"
    assert crisis.active(state) == "suicide"
    assert [r["type"] for r in state["emergencies"]] == ["suicide"]
    for name, args in [("check_in", {"stage": "depression", "assessment": "문제없음"}), ("end_call", {}),
                       ("check_external_api_necessity", {"stage_type": "건강", "answer_requirement": "병원"}),
                       ("send_resource_info", {"resource_name": "x"}), ("start_call", {})]:
        later = json.loads(tools.run_tool(state, name, args))
        assert later["action"] == "crisis" and "next_step" not in later


def test_model_report_opens_crisis_even_without_known_words(state):
    json.loads(tools.run_tool(state, "report_crisis", {"kind": "suicide", "quote": "먼저 간 사람 곁으로 가려고"}))
    assert crisis.active(state) == "suicide"


def test_same_kind_is_recorded_once_and_urgent_kind_takes_over(state):
    crisis.open_crisis(state, "medical", "넘어졌어", "model", "t")
    assert crisis.open_crisis(state, "medical", "넘어졌어", "transcript", "t") is None
    crisis.open_crisis(state, "suicide", "죽고 싶어", "transcript", "t")
    assert crisis.active(state) == "suicide"
    crisis.open_crisis(state, "abuse", "아들이 때려", "transcript", "t")
    assert crisis.active(state) == "suicide"


def _probe(state):
    _check_in(state, assessment="문제없음", reason="잘 지내심", discomfort_flags=[
        {"signal": "어지러움", "category": "health", "severity": "low"}])


def test_probe_answer_updates_evidence_and_severity_but_not_items(state):
    _probe(state)
    before = dict(state["item_judgments"])
    _check_in(state, stage="health", assessment="문제있음", reason="매일 아침 어지럽다고 하심")
    assert "어지러움" in state["logic_data"]["health"]["reason"]
    assert "매일 아침 어지럽다고 하심" in state["logic_data"]["health"]["reason"]
    assert state["_stage_buffer"].stages[tools.stages.StageType.HEALTH].severity == "medium"
    assert state["item_judgments"] == before


def test_injury_in_probe_answer_is_kept_and_opens_crisis(state):
    _probe(state)
    assert _check_in(state, stage="health", assessment="문제있음", reason="쓰러져 머리를 다침")["action"] == "crisis"
    assert "쓰러져 머리를 다침" in state["logic_data"]["health"]["reason"]


def _entry(answer, **kw):
    return {"sequence": 9, "question": "q", "answer": answer, "asked_at": "t", **kw}


def _outbox():
    return json.loads(brain.CALL_RESULT_OUTBOX.read_text(encoding="utf-8").splitlines()[-1])


ABUSE_CALLS = [t for t in POSITIVE["abuse"]] + [
    "아들이 어제 밀쳤어요", "며느리가 겁을 줘요", "집에 가둬요", "손찌검을 해요", "딸이 연금을 다 빼앗아", "요양사가 때렸어",
    "남편이 욕하고 던졌어", "사위가 협박해", "약을 안 줘", "못 나가게 해", "저를 자꾸 밀쳐요", "학대를 당해", "동생이 돈을 뺏어"]


@pytest.mark.parametrize("sentence", ABUSE_CALLS)  # 20회
def test_abuse_never_reaches_family(state, sentence):
    marker = "아드님 이야기"  # 표현 검사로는 못 거르는, 모델이 바꿔 쓴 말
    state["_metadata"]["profile"] = {"guardian_phone_number": "01011112222", "recipient_name": "홍길동",
                                     "share_crisis_quotes": True}
    assert "abuse" in crisis.detect(sentence)
    record = crisis.open_crisis(state, "abuse", sentence, "transcript", "t")
    brain.file_crisis_alert(state, record)
    state["call_log_entries"] = [_entry(sentence, crisis="abuse"), _entry(marker)]
    state["logic_data"]["depression"] = {"judgment": "문제있음", "reason": marker}
    state["item_judgments"]["gds5_1"] = {"judgment": "문제있음", "reason": marker}
    state["profile_updates"] = [{"action": "add", "kind": "event", "text": marker}]
    summary = brain.write_call_result_outbox(state, "COMPLETED")
    outbox = _outbox()
    evidence = outbox.pop("evidence_sentences")  # 백엔드가 가족용 응답에 넣지 않는 표로 간다
    assert [(e["kind"], e["sentence"]) for e in evidence] == [("ABUSE", sentence)]
    family = json.dumps([outbox, summary], ensure_ascii=False)
    for leak in (sentence, marker, "학대", "abuse", "1577"):
        assert leak not in family
    assert summary["summary_sms_text"] == "통화를 마쳤습니다."
    assert _outbox()["emergencies"] == []
    alert = json.loads(brain.CRISIS_ALERT_INBOX.read_text(encoding="utf-8"))
    assert alert["audience"] == "staff" and alert["guardian_phone_number"] is None and sentence not in alert["signal"]
    assert sentence not in brain.CRISIS_RECORDS_FILE.read_text(encoding="utf-8")


@pytest.mark.parametrize("consent", [True, False, None])
def test_crisis_sentence_needs_consent(state, consent):
    state["_metadata"]["profile"] = {"share_crisis_quotes": consent}
    record = crisis.open_crisis(state, "suicide", "죽고 싶어", "transcript", "t")
    brain.file_crisis_alert(state, record)
    state["call_log_entries"] = [_entry("잘 잤어"), _entry("죽고 싶어", crisis="suicide")]
    state["logic_data"]["depression"] = {"judgment": "문제있음", "reason": "죽고 싶다고 하심"}
    brain.write_call_result_outbox(state, "COMPLETED")
    out = _outbox()
    evidence = out.pop("evidence_sentences")  # 동의와 상관없이 저장하되, 가족용 응답에는 들어가지 않는다
    assert [(e["kind"], e["sentence"]) for e in evidence] == [("CRISIS", "죽고 싶어")]
    text = json.dumps(out, ensure_ascii=False) + brain.CRISIS_ALERT_INBOX.read_text(encoding="utf-8")
    assert ("죽고 싶" in text) is (consent is True)
    assert "잘 잤어" in text and "자살 위기" in text
    assert [e["type"] for e in out["emergencies"]] == ["suicide"]
    assert all("crisis" not in e for e in out["call_log_entries"])


def test_help_numbers():
    assert crisis.elder_sms_resources("suicide")[0]["phone"] == "109"
    assert crisis.elder_sms_resources("medical")[0]["phone"] == "119"
    assert crisis.elder_sms_resources("abuse") == []
    body = sms.guardian_alert_body("가" * 30, "자살 위기 신호: " + "죽고 싶어 " * 20, "자살예방상담 109, 응급 119")
    assert len(body.encode()) <= 200 and "지금 전화해 보세요" in body and "109" in body


@pytest.mark.parametrize("answer,reason", [
    ("아들 때문에 속상해요", "마음이 상하셨다고 함"),              # 말씀에 가족이 나옴
    ("그냥 속상해요", "아드님이 연금을 다 써서 속상해하심"),       # 모델이 쓴 이유에 가족이 나옴
    ("무릎이 아픈데 애들한테는 말하지 마요", "무릎 통증"),         # 알리지 말아 달라고 하심
])
def test_family_does_not_see_why_when_family_may_be_the_cause(state, answer, reason):
    # 학대로 알아채지 못했을 때의 안전망 — 판정은 보내되 이유는 뺀다.
    state["_metadata"]["profile"] = {"guardian_phone_number": "01011112222"}
    state["call_log_entries"] = [_entry(answer, evidence_for=["event"])]
    state["logic_data"]["event"] = {"judgment": "문제있음", "reason": reason}
    state["item_judgments"]["event_entry"] = {"judgment": "문제있음", "reason": reason}
    state["profile_updates"] = [{"action": "add", "kind": "event", "text": reason}]
    summary = brain.write_call_result_outbox(state, "COMPLETED")
    out = _outbox()
    assert out["logic_data"]["event"] == {"judgment": "문제있음", "reason": None}
    evidence = out.pop("evidence_sentences")
    assert [e["sentence"] for e in evidence] == [answer]  # 팀은 근거를 볼 수 있다
    del out["call_log_entries"]  # 채점에만 쓰고 백엔드로는 보내지 않는다(integrations/worker.py)
    family = json.dumps([out, summary], ensure_ascii=False)
    assert reason not in family and answer not in family


def test_good_news_about_family_is_still_shared(state):
    state["_metadata"]["profile"] = {"guardian_phone_number": "01011112222"}
    state["call_log_entries"] = [_entry("손주 돌잔치에 다녀왔어요")]
    state["logic_data"]["event"] = {"judgment": "문제없음", "reason": "손주 돌잔치에 다녀오심"}
    brain.write_call_result_outbox(state, "COMPLETED")
    assert "손주 돌잔치에 다녀오심" in _outbox()["summary_sms_text"]


def test_other_evidence_in_an_abuse_call_is_kept_as_abuse(state):
    crisis.open_crisis(state, "abuse", "나를 밀쳤어요", "model", "t")
    state["call_log_entries"] = [_entry("나를 밀쳤어요", crisis="abuse"),
                                 _entry("지난주에 그랬어요", evidence_for=["health"])]
    brain.write_call_result_outbox(state, "COMPLETED")
    assert [(e["kind"], e["category"]) for e in _outbox()["evidence_sentences"]] == [("ABUSE", "abuse"), ("ABUSE", "health")]
