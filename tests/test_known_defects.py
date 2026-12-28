# 아직 고치지 않은 결함의 재현 테스트. 고치면 XPASS로 테스트가 실패하므로 그때 xfail 표시를 지운다.
import pytest

from agent import tools


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="1-4 안 물은 영역이 '문제없음'이 됨")
def test_unasked_areas_are_not_reported_as_fine():
    logic = {"depression": {"judgment": "문제없음"}, "health": {"judgment": "문제없음"}}
    tools.backfill_implicit_screening(logic)
    assert all(logic.get(k, {}).get("judgment") != "문제없음" for k in ("anxiety", "cognitive"))
