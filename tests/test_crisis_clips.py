# 녹음 검사 — 실제로 있었던 두 가지 실패(번호가 1199로 들림, 말투 지시문까지 읽음)를 걸러야 한다
import pytest

from agent import crisis
from scripts.gen_crisis_clips import says_exactly, spoken_numbers

CLOSE = next(s.text for s in crisis.ALL_STEPS if s.id == "medical_3_close")


def test_numbers_in_scripts():
    said = {s.id: spoken_numbers(s.text) for s in crisis.ALL_STEPS if spoken_numbers(s.text)}
    assert said == {
        "suicide_2_guide": ["109", "119"], "suicide_3_close": ["109"],
        "medical_2_guide": ["119", "119"], "medical_3_close": ["119"],
        "abuse_7_guide": ["15771389", "112"], "abuse_8_close": ["15771389"],
    }


@pytest.mark.parametrize("heard,ok", [
    ("다시 말씀드릴게요. 119입니다. 이 전화를 끊고 바로 전화해 주세요. 무리해서 움직이지 마세요.", True),
    ("다시 말씀드릴게요. 1199입니다. 이 전화를 끊고 바로 전화해 주세요. 무리해서 움직이지 마세요.", False),
    ("천천히 또박또박 읽어 주세요. 다시 말씀드릴게요. 119입니다. 이 전화를 끊고 바로 전화해 주세요. "
     "무리해서 움직이지 마세요.", False),
])
def test_recording_check(heard, ok):
    assert says_exactly(heard, CLOSE) is ok
