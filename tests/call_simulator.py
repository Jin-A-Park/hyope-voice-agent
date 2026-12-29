# 모델 대신 무작위 판정을 넣어 통화 하나를 끝까지 돌린다. 모델·전화·네트워크를 쓰지 않는다.
# 같은 seed는 항상 같은 통화가 되므로, 실패한 통화를 그대로 다시 돌려볼 수 있다.
import json
import random
from dataclasses import dataclass, field

from agent import brain, stages, tools

HARD_STOP = 300  # 이만큼 해도 안 끝나면 무한 반복으로 본다
RESOURCE = [{"name": "행복보건소", "phone": "02-000-0000", "address": "서울"}]
KEYWORDS = [None, "pain", "sleep", "mood", "worry", "memory", "없는단어"]

# 어르신/모델 유형 — (문제있음, 부적절, 문제없음, 재질문) 비율, 다른 영역 신호가 붙을 확률, 모델이 인자를 틀릴 확률
KINDS = {
    "건강하심": ((5, 3, 90, 2), 0.05, 0.0),
    "불편이 많으심": ((60, 5, 33, 2), 0.4, 0.0),
    "동문서답": ((10, 70, 18, 2), 0.3, 0.0),
    "잘 못 들으심": ((10, 5, 25, 60), 0.1, 0.0),
    "모두 무작위": ((25, 25, 25, 25), 0.5, 0.0),
    "계속 새 신호": ((50, 0, 50, 0), 1.0, 0.0),
    "모델이 자주 틀림": ((30, 20, 40, 10), 0.4, 0.3),
}


@dataclass
class Call:
    seed: int
    kind: str
    state: dict
    turns: list[tuple[str, str | None, str | None]] = field(default_factory=list)  # (action, 영역, 질문)
    errors: list[str] = field(default_factory=list)
    ended: bool = False

    @property
    def questions(self) -> int:
        return len(self.turns)

    def __str__(self) -> str:
        return f"seed={self.seed} kind={self.kind} 질문 {self.questions}개, 끝 5개: {self.turns[-5:]}"


def _flags(rng: random.Random, chance: float) -> list[dict]:
    flags = []
    while rng.random() < chance and len(flags) < 3:
        flag = {"signal": "불편하다고 하심", "category": rng.choice(stages.DISCOMFORT_CATEGORY_VALUES),
                "severity": rng.choice(tools.SEVERITIES)}
        keyword = rng.choice(KEYWORDS)
        if keyword:
            flag["keyword"] = keyword
        flags.append(flag)
        chance /= 2
    return flags


def _break_args(rng: random.Random, args: dict) -> dict:
    # 모델이 스키마를 어기고 보내는 경우
    how = rng.randrange(6)
    if how == 0:
        args["stage"] = rng.choice([*tools.STAGE_VALUES, "없는영역"])
    elif how == 1:
        args.pop("stage", None)
    elif how == 2:
        args.pop("assessment", None)
    elif how == 3:
        args["discomfort_flags"] = [{"signal": "외로움", "category": "없는영역", "severity": "high"}]
    elif how == 4:
        args["discomfort_flags"] = [{"signal": "외로움", "category": "depression"}]
    else:
        args["discomfort_flags"] = [{"signal": "외로움", "category": "health", "severity": "매우높음"}]
    return args


def run_call(seed: int, kind: str | None = None, before_answer=None) -> Call:
    # before_answer(call, args)가 True를 돌려주면 거기서 멈춘다(위기 신호를 끼워 넣을 때 쓴다).
    rng = random.Random(seed)
    random.seed(seed)  # stages.py가 질문을 고를 때 쓰는 전역 난수
    kind = kind or list(KINDS)[seed % len(KINDS)]
    weights, flag_chance, mistake_chance = KINDS[kind]
    profile = {"hobbies": ["등산", "바둑", "화투"][:rng.randrange(4)],
               "recent_events": [{"text": t} for t in ["손주 결혼식", "무릎 수술"][:rng.randrange(3)]]}
    call_id = f"sim-{seed}"
    call = Call(seed, kind, brain.new_call_state(call_id, profile))
    try:
        _run(rng, call, weights, flag_chance, mistake_chance, before_answer)
    finally:
        stages.release_buffer(call_id)
    return call


def _tool(call: Call, name: str, args: dict) -> dict:
    result = json.loads(tools.run_tool(call.state, name, args))
    # 모델이 영역이나 판정을 틀렸을 때 다시 보내라는 안내는 정상이다. 그 밖의 오류는 전부 결함으로 본다.
    if "error" in result and result["error"] not in ("invalid_stage", "invalid_assessment"):
        call.errors.append(f"{name}({args}) -> {result['error']}")
    return result


def _run(rng, call, weights, flag_chance, mistake_chance, before_answer) -> None:
    _tool(call, "start_call", {})
    result = _tool(call, "check_in", {})
    for _ in range(HARD_STOP):
        action = result.get("action")
        if action == "end_call":
            call.ended = True
            return
        if action:
            call.turns.append((action, result.get("stage_type"), result.get("question")))
        if action == "offer_resource" and rng.random() < 0.5:
            _tool(call, "check_external_api_necessity", {
                "stage_type": "건강", "answer_requirement": "병원 검색", "keyword": "보건소", "nearby_resource": RESOURCE})
            if rng.random() < 0.5:
                result = _tool(call, "send_resource_info", {"resource_name": "행복보건소", "sms_sent": True})
                continue
        args = {"stage": call.state["_stage_buffer"].active_stage.value,
                "assessment": rng.choices(tools.ASSESSMENTS, weights)[0], "reason": f"답{len(call.turns)}",
                "discomfort_flags": _flags(rng, flag_chance)}
        if rng.random() < mistake_chance:
            args = _break_args(rng, args)
        if before_answer and before_answer(call, args):
            return
        result = _tool(call, "check_in", args)
