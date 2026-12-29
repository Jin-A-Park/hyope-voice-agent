# hyope-voice-agent

독거노인 안부확인 전화를 실제로 거는 음성 AI 에이전트. xAI Grok Realtime과 Gemini Live 중 하나로
실시간 음성 대화를 진행하며, 정해진 임상 질문(우울·불안·신체건강·인지기능·복약/식사 등)을 자연스러운
대화 흐름 속에서 묻고, 답변을 분석해 통화 종료 후 결과를 메인 서버(hyope-backend, Spring)로 전달한다.

## 데모

https://github.com/user-attachments/assets/74f2c9dc-7948-4661-b43b-f91b0fbcb322







## 구조

```
agent/            순수 로직 — 네트워킹 없음
  brain.py          통화 state, 통화 결과 파일 기록(write_call_result_outbox)
  stages.py         스테이지 상태머신 — 질문은행 읽기, 다음 영역·질문 고르기, 질문 수 상한
  crisis.py         위기 감지, 정해진 안내 문구, 가족에게 나가는 정보 거르기(family_view)
  tools.py          7개 툴(start_call, report_crisis, check_in, check_external_api_necessity,
                     send_resource_info, update_recipient_profile, end_call)의 스키마 + 실제 구현 +
                     run_tool 디스패처
  prompts.py        시스템 프롬프트와 인사말 규칙
  privacy.py        로그에서 대화 원문 가리기

integrations/      네트워킹 — 외부 API 호출
  dispatch.py        agent/tools.run_tool 앞단에서 네트워킹 필요한 툴 호출을 가로채는 허브
  geo.py             카카오 로컬 API — 주소 → 좌표 → 주변 노인복지시설 검색
  sms.py             ClawOps Messages API — 도움처 안내 문자, 통화 후 보호자 요약 문자 발송
  crisis_session.py  위기 중 모델 음성을 막고 녹음된 안내만 재생(xAI/Gemini 공용)
  worker.py          runtime/ 폴링 → 채점 → Spring POST(백그라운드 스레드, server.py가 기동)

server.py          FastAPI 앱. WebSocket(브라우저 데모/실제 전화) 라우팅, ClawOps 웹훅, /call 트리거
gemini_loader.py   전화/브라우저 오디오 ↔ Gemini Live API 브릿지(server.py와 대칭되는 xAI 대안 경로)
sinks.py           오디오 트랜스코딩(G.711 μ-law ↔ PCM16/24k) + 모델 출력 → 클라이언트 어댑터
static/            questions.json(질문은행 원본), help_resources.json(전국 공통 도움처), index.html(브라우저 데모)
runtime/           통화 중 쌓이는 내구성 큐 파일들(git-ignored) — alerts/, call_results/
```

`agent/`는 네트워킹 금지 원칙을 지킨다 — 지오코딩·SMS 등 외부 호출이 필요한 툴도 `agent/tools.py`
자체는 값만 받아서 쓰고, 실제 API 호출은 `integrations/dispatch.py`가 `run_tool` 호출 전에 미리
해결해서 넘겨준다.

## 통화 흐름

1. **발신**: Spring이 `POST /call`(`X-API-KEY` 인증)로 `recipient_id`/`phone_number`/`profile`을 보내면,
   즉시 `{"status": "accepted"}`를 반환하고 백그라운드에서 ClawOps로 실제 발신.
2. **음성 세션**: 전화가 연결되면 `/ws/call-stream` WebSocket으로 오디오가 흐르고, `server.py`(xAI)
   또는 `gemini_loader.py`(Gemini)가 모델과 세션을 중개한다 — 모델은 7개 툴을 호출하며 질문은행을
   따라 대화를 진행한다. `/ws/browser`는 같은 흐름을 전화 없이 브라우저에서 테스트하기 위한 경로.
3. **통화 종료**: `agent/brain.py`의 `write_call_result_outbox()`가 통화 로그·판정 데이터를
   `runtime/call_results/outbox.jsonl`에 한 줄 append(내구성 큐 — 실제 POST와 분리). 대화 전체는 전송이 끝나면 바로, 전송에 실패해도 24시간 뒤에 지운다.
4. **후처리**: `integrations/worker.py`가 같은 프로세스의 백그라운드 스레드(`server.py`의 lifespan에서
   기동)로 이 파일을 2초 간격 폴링 → 채점 서비스(`ASSESS_URL`, 없으면 placeholder 점수) 호출 →
   Spring `POST /internal/call-results`로 전송. 성공해야만 처리완료 원장(ledger)이 전진하므로,
   Spring이 잠시 죽어도 재시도로 결국 전달된다.
5. **위기 신호**: 아래 '위기 대응 절차' 참고.

## 위기 대응 절차

자살 위기, 부상·응급, 학대 의심 신호를 모델의 `report_crisis` 호출, `check_in`의 판정 이유, 서버의 전사문 검사로
함께 찾는다. 하나만 걸려도 절차를 시작한다.

- **통화:** 모델 음성과 다음 질문을 막고, `static/crisis/`에 녹음된 문구만 재생한다. 어르신 답이 없어도 다음 안내로
  넘어간다. 학대 의심은 "편하게 말씀하실 수 있다"고 분명히 답하실 때만 이어가고, 아니면 다른 화제로 돌아간다.
- **알림:** 통화가 끝나기를 기다리지 않고 담당자 문자(`STAFF_ALERT_PHONE_NUMBER`), Spring `POST /internal/emergency-alerts`,
  보호자 문자를 보낸다. 실패한 경로만 다시 시도한다. **학대 의심은 담당자에게만** 보낸다.
- **가족 공개:** 학대가 의심된 통화는 대화·판정 이유·요약을 모두 빼고 "통화를 마쳤습니다."만 보낸다. 그 밖의 위기 문장은
  profile의 `share_crisis_quotes`가 `true`일 때만 보낸다.
  학대로 알아채지 못했어도 불편한 말씀에 가족이 나오거나 "말하지 말아 달라"고 하시면, 판정만 보내고 이유는 뺀다.
- **확인:** `python -X utf8 -m scripts.check_abuse_privacy`가 실제 모델과 가상 통화 20회를 하고 가족에게 나가는 내용을
  검사한다. 감지 표현이나 `report_crisis` 설명을 고치면 다시 돌린다(전화·문자는 나가지 않는다).
- **기록:** `runtime/alerts/`의 `records.jsonl`(종류·안내, 말씀은 넣지 않음), `deliveries.jsonl`(전달 결과)

> 안내 문구는 초안이다. 전문기관 검토 전에는 실제 어르신께 쓰지 않는다. 문구를 바꾸면
> `python -m scripts.gen_crisis_clips`로 음성을 다시 만들고 직접 들어봐야 한다. 문구와 녹음이 다르면 서버가 시작되지 않는다.

## 질문을 고르는 방식

매 답변마다 모델이 `check_in`으로 판정(문제있음/부적절/문제없음/재질문)을 보내면, 다음 질문은 서버가 고른다.

- **기본 순서:** 근황 → 취미 → 건강 → 기분 → 식사 → 복약 → 마무리. 불안과 인지기능은 신호가 있을 때만 묻고,
  묻지 않았으면 `미실시`로 기록한다.
- **새 신호:** 답변에서 다른 영역의 불편이 보이면(`discomfort_flags`) 그 영역을 먼저 묻는다.
- **질문 수 상한:** 20개를 물으면 마무리로 가고, 24개에서는 무조건 끝낸다. 되묻기, 도움처 제안, 다시 말씀드리기도
  센다. 건강·기분·식사·복약은 길어진 통화에서도 먼저 묻는다. 값은 `agent/stages.py`의 `QUESTION_LIMIT`,
  `HARD_QUESTION_LIMIT`에 있다.
- **같은 질문:** 답을 못 얻어도 최대 3번까지만 묻는다("잘 안 들려요"로 다시 말씀드리는 것은 따로 센다).

## 채점 서비스 연동

`integrations/worker.py`의 `compute_assessment()`가 `ASSESS_URL`이 설정돼 있으면 별도 마이크로서비스
(`hyope-ai-server` 저장소 `feature/serve` 브랜치의 `serve/` — KoELECTRA 감정분류기 + 척도 기반 위험도 산출)에 위임하고,
비어 있으면 자체 placeholder 점수(`risk_level: OBSERVE`)를 반환해 파이프라인이 항상 동작하게 한다.

## 실행

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # 필수/선택 값 채우기
uvicorn server:app --reload --port 8000
```

브라우저 데모는 기본으로 꺼져 있다. `.env`에 `ENABLE_BROWSER_DEMO=true`와 `BROWSER_DEMO_TOKEN`을 모두 넣고
서버를 다시 켠 뒤, 데모 페이지에 같은 토큰을 입력한다. 토큰이 비어 있으면 켜지지 않는다.

브라우저 데모: `http://localhost:8000/`(`static/index.html`)에서 `/ws/browser`로 마이크 테스트 가능
(ClawOps/전화 없이 모델·질문은행만 확인).

`integrations/worker.py`는 `server.py` 기동 시 백그라운드 스레드로 자동 실행되므로 별도로 띄울 필요는
없다. 큐만 수동으로 한 번 비우고 싶을 때는:

```bash
python -m integrations.worker --once
```

테스트(외부 호출 없음, Python 3.13 이상):

```bash
pip install -r requirements-dev.txt
python -m pytest
```

`tests/test_state_machine.py`는 모델 대신 무작위 판정을 넣은 가상 통화 1,000회로 질문 순서, 종료, 질문 수 상한을
확인한다. 실패하면 `seed`가 나오며, `tests/call_simulator.py`의 `run_call(seed)`로 같은 통화를 다시 돌릴 수 있다.

## 환경 변수

`.env.example` 참고. 필수: `INTERNAL_API_KEY`, `XAI_API_KEY`, `PUBLIC_BASE_URL`,
`CLAWOPS_API_KEY`/`CLAWOPS_ACCOUNT_ID`/`CLAWOPS_SIGNING_KEY`/`CLAWOPS_FROM_NUMBER`. 그 외
`GEMINI_API_KEY`(Gemini 모델 사용 시), `KAKAO_API_KEY`(없으면 주변 시설 검색 skip, 전국 공통
핫라인만 안내), `SPRING_BASE_URL`, `ASSESS_URL`/`ASSESS_TIMEOUT`(채점 서비스)은 선택.

## 주요 엔드포인트

| Method | Path | 용도 |
|---|---|---|
| WS | `/ws/browser` | 브라우저 마이크로 모델 테스트(전화 없이, 기본 꺼짐·토큰 필요) |
| WS | `/ws/call-stream` | ClawOps가 실제 전화 오디오를 중계하는 경로(발신 때 등록한 callId만 허용) |
| POST | `/call` | Spring → 발신 트리거(`X-API-KEY`) |
| POST | `/voiceml/answer` | ClawOps가 전화 연결 시 부르는 웹훅(서명 검증) |
| POST | `/webhooks/status` | ClawOps 통화 상태 콜백(연결 안 됨/끊김 등) |

## 관련 레포

- `hyope-backend` — Spring 메인 서버. `/call`을 트리거하고 `/internal/call-results`를 수신한다.
- `hyope-frontend` — Flutter 앱. 보호자/사회복지사가 통화 결과·지표를 확인.
- `hyope-ai-server`의 `feature/serve` 브랜치 `serve/` — 별도 배포되는 감정분류 + 위험도 채점 마이크로서비스
  (`ASSESS_URL`로 연동, 무거운 torch/transformers 추론을 실시간 음성 경로에서 분리하기 위해 독립 서비스로 뺐다).
