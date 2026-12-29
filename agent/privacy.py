# * 운영 로그에 대화 원문(어르신 말씀, AI 답변, 판정 근거, 취미/근황)을 남기지 않기 위한 도구.
# * 로컬에서 대화를 눈으로 봐야 할 때만 LOG_CONVERSATION=true로 켠다. 운영 서버에서는 켜지 않는다.
import os


def log_conversation() -> bool:
    return os.environ.get("LOG_CONVERSATION", "false").strip().lower() == "true"


def said(content: object) -> object:
    # * 로그 인자에 대화 내용이 들어갈 때는 반드시 이걸 거친다.
    return content if log_conversation() else "(원문 생략)"
