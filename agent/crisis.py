# * 위기 대응 절차의 순수 로직 — 감지, 정해진 문구, 통화 상태, 가족에게 나가는 정보 거르기.
# * 실제 음성 재생/알림 발송은 integrations/crisis_session.py와 integrations/worker.py가 한다.
# ! 네트워킹 x
# ! 아래 문구는 초안이다. 정신건강복지센터/노인보호전문기관 검토 전에는 실제 어르신께 쓰지 않는다.
# ! 문구를 바꾸면 python -m scripts.gen_crisis_clips로 음성을 다시 만들어야 한다(안 맞으면 서버가 안 뜬다).

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SUICIDE, MEDICAL, ABUSE = "suicide", "medical", "abuse"
KINDS = (SUICIDE, MEDICAL, ABUSE)  # 앞쪽이 우선 — 진행 중에 더 급한 위기가 나오면 그쪽 절차로 바꾼다
LABEL = {SUICIDE: "자살 위기", MEDICAL: "부상·응급", ABUSE: "학대 의심"}
_RESOURCE_KEY = {SUICIDE: "정신건강", MEDICAL: "응급"}


# --------------------------------------------------------------------------
# 감지 — 놓치는 것보다 잘못 울리는 쪽을 택한다. 모델 신고(report_crisis)와 함께 쓰는 안전망이다.
# --------------------------------------------------------------------------

_FAMILY = r"(아들|딸|며느리|사위|남편|영감|할아범|마누라|아내|손주|손자|손녀|동생|조카|요양사|보호사|간병인|그\s*사람|걔|그놈)"

_PATTERNS: dict[str, re.Pattern] = {
    SUICIDE: re.compile(
        r"죽고\s*싶|죽었으면|죽어\s*버리|죽어야|죽을까|죽는\s*게\s*(낫|나)|죽을\s*(생각|마음|거야|거예요|래)|"
        r"(살기|사는\s*게)\s*(가\s*)?(싫|지겹|지겨)|그만\s*살|살고\s*싶지\s*(가\s*)?않|살\s*(이유|필요|의미)[가도]?\s*없|"
        r"목숨을?\s*끊|자살|스스로\s*(목숨|해치)|유서|약을?\s*(다\s*)?모아\s*(뒀|둬|두|놨|놓)|"
        r"(없어지|사라지)고\s*싶|(내가|나만)\s*없어지면|(이제|그만|저승|나도|나는)\s*(그만\s*)?(저승\s*)?갈\s*때가\s*(다\s*)?(됐|되었|된)|"
        r"(빨리|얼른|그만)\s*(가야지|데려갔으면|데려가)"
    ),
    MEDICAL: re.compile(
        r"쓰러(졌|져|진|지셨|지심|짐)|기절|의식[이을]?\s*(없|잃)|머리[를가]?\s*(좀\s*|크게\s*|세게\s*)?(다[치쳤침친]|부딪|찧|깨[졌져])|"
        r"피[가를]?\s*(많이|계속|안\s*멈|철철|나[요고와])|숨[이을]?\s*(잘\s*)?(안\s*쉬|못\s*쉬|막[혀히]|넘어가)|숨쉬기[가]?\s*(힘들|어려)|"
        r"가슴[이을]?\s*(찢어|조여|조이|쥐어짜|너무\s*아)|일어나[지질]*[를]?\s*못|못\s*일어나|뼈[가]?\s*부러|"
        r"(말|팔|다리|한쪽)[이가]?\s*(갑자기\s*)?(어눌|마비)|(넘어[져지졌]|떨어[져졌]).{0,15}(못\s*움직|다[치쳤쳐침]|부러|피)"
    ),
    ABUSE: re.compile(
        _FAMILY + r"[^.?!]{0,15}(때[리려렸](?!치)|맞았|맞고|손찌검|(?<!목)욕[을하]|밀[쳤쳐]|던[졌져]|가[둬뒀두]|협박|겁[을]?\s*[줘주]|"
        r"(돈|통장|연금)[을도]?\s*(다\s*)?(뺏|빼앗|가져[가갔]))|"
        r"(나를|날|저를)\s*(막\s*|자꾸\s*)?(때[리려렸](?!치)|밀[쳤쳐]|가[둬뒀두])|손찌검|학대|(집|방)에\s*가[둬뒀두]|못\s*나가게\s*(해|하)|"
        r"(밥|약)[을도]?\s*안\s*(줘|주[고는네])|(돈|통장|연금)[을도]?\s*(다\s*)?(뺏|빼앗)|"
        # 돌려 말하는 표현: 두려움, 폭언, 돈 통제, 고립, 방치, 상처 숨김
        + _FAMILY + r"[^.?!]{0,12}(무서[워운](?!\s*(해|하|영화|이야기|얘기|꿈))|겁나|윽박|구박|폭언|소리[를]?\s*(막\s*)?(지르|질러)|"
        r"눈치[가를]?[^.?!]{0,12}(밥|먹|못)|손버릇|손이\s*올라)|"
        r"윽박지?[르질]|구박[을]?\s*(해|하|받)|가만\s*안\s*(둔|두|놔)|맞고\s*(살|지내)|"
        r"(연금|통장|내\s*돈|카드)[^!]{0,15}(구경도\s*못|만져\s*보지도|손도\s*못)|"
        r"못\s*(만나|쓰|걸|나오)게\s*(해|하)|밖에서\s*(문을?\s*)?잠[가그갔궈]|"
        r"멍[이가]?\s*(들|났|생)[^.?!]{0,20}(말하지|얘기하지|이야기하지|모르게|비밀)"
    ),
}

# "죽고 싶은 생각은 없어요"처럼 분명히 부인한 부분만 지우고 나머지를 검사한다.
_DENIAL = re.compile(
    r"(죽고\s*싶|죽을|자살)[^.?!,]{0,8}(생각|마음)[^.?!,]{0,3}\s*(없|안\s*[해들])[가-힣]*|"
    r"(쓰러|기절|의식|때리|때린|맞은|머리)[^.?!,]{0,8}(적|일)[은이도]?\s*(은\s*)?없[가-힣]*|"
    r"병원[^.?!,]{0,6}갈\s*때가\s*(다\s*)?(됐|되었|된)[가-힣]*"
)


def detect(text: str | None) -> list[str]:
    """text에서 감지된 위기 종류를 급한 순서로 돌려준다."""
    if not text:
        return []
    text = _DENIAL.sub(" ", text)
    return [kind for kind in KINDS if _PATTERNS[kind].search(text)]


# 학대로 알아채지 못했을 때의 안전망(family_view) — 가족을 가리키는 말. 모델이 바꿔 쓰는 말("자녀", "배우자")도 넣는다.
_RELATIVE = re.compile(_FAMILY[:-1] + r"|자녀|자식|애들|아이들|아드님|따님|가족|식구|보호자|배우자|친척)")
_KEEP_SECRET = re.compile(
    r"(말하지|얘기하지|이야기하지|알리지|전하지)\s*(는\s*)?(마|말)|비밀(로|이)|모르게\s*(해|하)|(한테|에게)는?\s*(말|얘기)\s*안\s*(했으면|하는\s*게)"
)


# --------------------------------------------------------------------------
# 정해진 문구 — 위기 중에는 이것만 나간다(미리 녹음한 음성을 서버가 직접 재생).
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Step:
    id: str
    text: str
    gate: bool = False              # "네"라고 분명히 답할 때만 계속하고, 아니면 평소 대화로 돌아간다
    send_sms: bool = False          # 이 안내와 함께 어르신께 번호를 문자로 보낸다
    skip_if: str | None = None      # 어르신이 이미 말씀하신 내용이면 묻지 않는다
    last: bool = False              # 답을 기다리지 않고 통화를 마친다


SCRIPTS: dict[str, tuple[Step, ...]] = {
    SUICIDE: (
        Step("suicide_1_safe", "힘든 마음을 말씀해 주셔서 고맙습니다. 혼자 많이 힘드셨겠어요. 지금 안전한 곳에 계세요?"),
        Step("suicide_2_guide", "자살예방 상담전화에서 하루 언제든지 이야기를 들어드려요. 번호는 일, 공, 구입니다. "
                                "지금 당장 위험하다고 느끼시면 일, 일, 구로 전화해 주세요. 번호 들으셨어요?", send_sms=True),
        Step("suicide_3_close", "다시 말씀드릴게요. 일, 공, 구입니다. 이 전화를 끊고 바로 전화해 주세요. "
                                "말씀해 주셔서 정말 고맙습니다.", last=True),
    ),
    MEDICAL: (
        Step("medical_1_safe", "많이 놀라셨겠어요. 지금 많이 아프시거나 움직이기 힘드세요?"),
        Step("medical_2_guide", "지금 바로 도움을 받으셔야 할 수 있어요. 일, 일, 구로 전화해 주세요. "
                                "일, 일, 구입니다. 번호 들으셨어요?", send_sms=True),
        Step("medical_3_close", "다시 말씀드릴게요. 일, 일, 구입니다. 이 전화를 끊고 바로 전화해 주세요. "
                                "무리해서 움직이지 마세요.", last=True),
    ),
    ABUSE: (
        Step("abuse_1_gate", "말씀해 주셔서 고맙습니다. 지금 편하게 말씀하실 수 있으세요?", gate=True),
        Step("abuse_2_alone", "지금 혼자 계세요?", skip_if=r"혼자"),
        Step("abuse_3_what", "어떤 일이 있으셨는지 말씀해 주시겠어요?"),
        Step("abuse_4_when", "언제 있었던 일이에요?", skip_if=r"어제|오늘|그저께|아까|방금|지난|매일|날마다|전에"),
        Step("abuse_5_hurt", "지금 아프신 데가 있으세요?", skip_if=r"아프|아파|다[쳤쳐]|멍"),
        Step("abuse_6_want", "도와드릴 분께 연락드려도 괜찮으세요?"),
        Step("abuse_7_guide", "노인보호전문기관에서 도움을 받으실 수 있어요. 번호는 일, 오, 칠, 칠, 에, 일, 삼, 팔, 구입니다. "
                              "지금 위험하시면 일, 일, 이로 전화해 주세요. 번호 들으셨어요?"),
        Step("abuse_8_close", "다시 말씀드릴게요. 일, 오, 칠, 칠, 에, 일, 삼, 팔, 구입니다. "
                              "말씀해 주셔서 정말 고맙습니다. 이만 전화를 마치겠습니다.", last=True),
    ),
}

ALL_STEPS: tuple[Step, ...] = tuple(s for steps in SCRIPTS.values() for s in steps)

_YES = re.compile(r"^\W*(네|예|응|그럼|그래|할\s*수\s*있)")
_NOT_YES = re.compile(r"아니|안\s*[돼되]|못|없|어려|어렵|곤란|나중|옆에|힘들")


def can_talk(answer: str) -> bool:
    # * 분명한 "네"만 계속한다. 침묵이나 애매한 답은 곁에 누가 있는 것으로 본다.
    return bool(_YES.search(answer)) and not _NOT_YES.search(answer)


# --------------------------------------------------------------------------
# 통화 상태 — state["emergencies"]가 기록, state["_crisis_active"]가 지금 진행 중인 절차다.
# --------------------------------------------------------------------------

def active(state: dict) -> str | None:
    return state.get("_crisis_active")


def abuse_seen(state: dict) -> bool:
    return any(r["type"] == ABUSE for r in state["emergencies"])


def open_crisis(state: dict, kind: str, sentence: str, source: str, now: str) -> dict | None:
    # * 새 위기를 기록하고 절차를 시작시킨다. 한 통화에서 같은 종류는 한 번만 연다.
    if any(r["type"] == kind for r in state["emergencies"]):
        return None
    record = {
        "type": kind, "severity": "high", "flagged_at": now, "source": source, "sentence": sentence,
        "answers": [], "guided": [], "elder_sms": None,
        # 학대가 의심되는 통화의 위기는 가족(가해자일 수 있음)에게 알리지 않는다.
        "audience": "staff" if kind == ABUSE or abuse_seen(state) else "family",
        "alerted": False,
    }
    state["emergencies"].append(record)
    current = active(state)
    if current is None or KINDS.index(kind) < KINDS.index(current):
        state["_crisis_active"] = kind
    return record


def close_crisis(state: dict) -> None:
    state["_crisis_active"] = None


HOLD_RESULT = json.dumps({
    "ok": True, "action": "crisis",
    "instruction": "위기 대응 안내를 서버가 직접 재생하고 있습니다. 아무 말도 하지 말고 툴도 호출하지 마세요.",
}, ensure_ascii=False)


def elder_sms_resources(kind: str) -> list[dict]:
    # * 어르신께 문자로 보낼 연락처. 학대는 가해자가 문자를 볼 수 있어 보내지 않는다.
    key = _RESOURCE_KEY.get(kind)
    if key is None:
        return []
    data = json.loads((ROOT / "static" / "help_resources.json").read_text(encoding="utf-8"))
    return data[key]


# --------------------------------------------------------------------------
# 가족에게 나가는 정보 — Spring 전송분, 요약, 문자는 전부 이 결과로만 만든다.
# --------------------------------------------------------------------------

NEUTRAL_SUMMARY = "통화를 마쳤습니다."


def _family_may_be_the_cause(state: dict) -> bool:
    # * 가족 때문에 힘들다는 말일 수 있거나, 알리지 말아 달라고 하신 통화.
    problems = [e["answer"] for e in state["call_log_entries"] if e.get("evidence_for")]
    problems += [j.get("reason") for d in (state["logic_data"], state.get("item_judgments") or {})
                 for j in d.values() if j.get("judgment") == "문제있음"]
    return (any(_RELATIVE.search(t) for t in problems if t)
            or any(_KEEP_SECRET.search(e.get("answer") or "") for e in state["call_log_entries"]))


def family_view(state: dict) -> dict:
    profile = (state.get("_metadata") or {}).get("profile") or {}
    entries = state["call_log_entries"]
    logic, items = state["logic_data"], state.get("item_judgments") or {}
    updates = state["profile_updates"]
    emergencies = [
        {k: r[k] for k in ("type", "severity", "flagged_at")}
        for r in state["emergencies"] if r["audience"] == "family"
    ]

    if abuse_seen(state):
        # 모델이 바꿔 쓴 판정 이유까지 표현 검사로 다 거를 수는 없다. 이 통화의 말은 전부 뺀다.
        return {
            "call_log_entries": [], "profile_updates": [], "emergencies": [],
            "logic_data": {k: {**v, "reason": None} for k, v in logic.items()},
            "item_judgments": {k: {**v, "reason": None} for k, v in items.items()},
            "summary": NEUTRAL_SUMMARY,
        }

    if _family_may_be_the_cause(state):
        # 어느 이유가 관련 있는지 가려내지 못하므로 전부 뺀다. 판정(문제있음 등)은 그대로 보낸다.
        logic = {k: {**v, "reason": None} for k, v in logic.items()}
        items = {k: {**v, "reason": None} for k, v in items.items()}
        updates = []

    if state["emergencies"] and profile.get("share_crisis_quotes") is not True:
        # 위기 문장 공개에 동의한 기록이 없으면 문장은 빼고 알림만 보낸다.
        def hide(judgment: dict) -> dict:
            return {**judgment, "reason": "위기 신호가 있어 따로 알림을 보냈습니다"} if detect(judgment.get("reason")) else judgment
        entries = [e for e in entries if not e.get("crisis") and not detect(e.get("answer"))]
        logic = {k: hide(v) for k, v in logic.items()}
        items = {k: hide(v) for k, v in items.items()}
        updates = [u for u in updates if not detect(f"{u.get('text') or ''} {u.get('reason') or ''}")]

    return {
        "call_log_entries": [
            {**{k: v for k, v in e.items() if k != "crisis"}, "sequence": i} for i, e in enumerate(entries, start=1)
        ],
        "profile_updates": updates, "emergencies": emergencies,
        "logic_data": logic, "item_judgments": items, "summary": None,
    }
