# Drex Max 8비트 지연 (2026-11-27)

인수인계 1절 3단계. 스크립트 `latency.py`, 원자료 `latency.json`.

## 설치

- 가중치: `hf download nace-ai/drex-max-v1 --local-dir /workspace/weights/drex-max-v1` (49GB, 약 10분)
- 코드: `/workspace/drex-decision-models` (GitHub `nace-ai/drex-decision-models`)
- 환경: `/venv/drex` (Python 3.12). 요구 사항이 torch ≥ 2.14라서 `/venv/main` (torch 2.11)과 따로 만들었다. torch 2.15.0+cu132, transformers 5.17.0, bitsandbytes 0.50.2
- 저장소의 `drex_max/model.py`와 가중치 폴더의 `code/drex_max/model.py`는 내용이 다르다. 측정에는 저장소 쪽을 썼다.

## 측정 (RTX 5090, 8비트, 배치 1, 준비 1회 뒤 5회 중앙값)

| 항목 | 값 |
|---|---|
| 불러오기 | 30.3초, GPU 메모리 25.9GiB (최대 27.1GiB) |
| 예제 요청 (질문 3개 한 배치, 121토큰) | 0.176초 |
| 선택지 255개 질문, 이미지 없음 (3,743토큰) | 0.885초 |
| + 프레임 400×225 (3,829토큰) | 0.915초 |
| + 프레임 800×450 (4,095토큰) | 0.989초 |
| + 프레임 1600×900 (5,145토큰) | 1.365초 |

- 프레임은 Cavebots 기록 프레임 하나 (`runs/20261127_074000_local_agents_random_agent/cavebots/frames/0897.jpg`).
- 선택지 255개(대기 1 + 키 59 + 클릭 195)는 개수만 시작 노트북과 같고, 선택지 문장은 임시로 넣은 것이다 (시작 노트북의 `OPTIONS`는 아직 가져오지 않음).
- 5회 사이의 차이는 0.01초 이하.
- 예제 응답: team billing 0.9992, refund 0.9983, urgency score 1.652. 모델 페이지의 H100 bf16 값 (0.9988, 0.9974, 1.6522)과 0.001 이내.

## 하네스 시간 규칙 (submission/agent.py 설명)

- 게임 20fps, 결정 시점은 4프레임(200ms)마다.
- 관측을 받은 뒤 약 130ms 안에 답하면 다음 결정 시점에 반영된다. 늦으면 도착한 뒤의 첫 결정 시점에 반영된다.

## 주최 측 스타터 노트북 (`martynaplomecka/gga-starter-drex-max-decision-model`)

`kaggle kernels pull`로 받음 (`/workspace/kaggle_nb/starter/`).

- 모든 게임에 같은 255개 선택지를 쓴다. 게임마다 줄이지 않는다.
  - `wait` 1개: 모든 키와 버튼을 뗀다.
  - 키 59개: 단일 키 47개(Space, Enter, 방향키, w a s d, Shift, Control, Escape, Tab, Backspace, 나머지 영문자·숫자)와 조합 12개(방향키 대각선 4, wasd 대각선 4, ArrowLeft/ArrowRight/a/d + Space 4). 선택지 문장은 `hold X` 또는 `hold X and Y`.
  - 클릭 195개: 15 × 13 격자 칸의 중심. 선택지 문장은 `click 3% 4%`처럼 비율.
- 상태 텍스트: `Brief: <description>`, `Controls: <controls>`, `Previous action: <직전 선택지>`. 이미지는 지금 화면 1장을 768×768 안으로 줄여서(1600×900 → 768×432).
- 가장 확률이 높은 선택지를 고른다.
- 행동 변환: 키는 `sequence`(50ms 동안 모두 뗀 뒤 그 키를 다음 턴까지 누름), 클릭은 `click`, wait는 `wait`(release_inputs).
- `REPLY_SECONDS = 1.25`: 화면을 받은 뒤 1.25초가 될 때까지 기다렸다 답한다(재현성용, 필요 없다고 적혀 있음).
- 모델은 bf16으로 불러온다(`--8bit` 안 씀). 대회 GPU는 RTX Pro 6000.
- 평가는 32게임을 실시간으로 하고, 점수가 나오기까지 약 6시간.

## 스타터 질문 그대로의 지연 (8비트, RTX 5090, 배치 1, 준비 1회 뒤 5회 중앙값)

스크립트 `latency_starter.py`, 원자료 `latency_starter.json`. 프레임은 앞과 같은 Cavebots 프레임, 상태 텍스트는 각 게임의 description·controls.

| 게임 상태 텍스트 | 토큰 | 지연 |
|---|---|---|
| Off Line | 3,196 | 0.748초 |
| Asteroid Capitalist | 3,216 | 0.791초 |
| Blarglike | 3,261 | 0.788초 |
| Cavebots | 3,295 | 0.812초 |

## 스타터 노트북의 Kaggle 실행 기록

`kaggle kernels output`으로 받은 실행 로그 (`/workspace/kaggle_nb/starter/out/`, 파일 날짜 2026-11-23). 노트북 설정 `machine_shape: NvidiaRtxPro6000`, bf16.

- 3절 실행 출력: `20 turns, Drex took 1.04 s per decision (median, slowest 3.28 s), frames between screenshots {68: 1, 28: 18}, 0 refused by the game []`
- 게임은 셀 기본값 `asteroid_capitalist`, 30초.
- 이 시간(`thought_s`)은 JPEG 풀기, 768 축소, `model.predict` 전체다. `REPLY_SECONDS = 1.25`로 답을 늦춰서 화면 간격은 대부분 28프레임(1.4초)이다.

## 판단 빈도 시뮬레이션 (Asteroid Capitalist, 3분, 각 1회)

로컬 하네스에 `GGA_SIM_STEPS=S` 추가 (`gga_local/game_sim.py`, 원본 `gga/game.py`와의 차이 3곳): 에이전트가 답할 때까지 게임을 멈추고, 답은 관측 시점에서 S 결정칸(S × 0.2초) 뒤에 반영. 실제 대회는 실시간이라 이 점수는 리더보드와 비교되지 않음.
확인: 무작위 에이전트, Off Line 30초에서 S=1 → 149스텝, S=5 → 30스텝.

| 에이전트 | 판단 간격 | 스텝 | 최고 달러 | 정규화 |
|---|---|---|---|---|
| Drex Max 8비트, 실시간 (결정 0.81초) | 약 0.8초 | 181 | 220 | 0.038 |
| Drex Max 8비트, S=1 | 0.2초 | 899 | 1,050 | 0.182 |
| 무작위, 실시간 (즉시 답함) | 0.2초 | 899 | 290 | 0.050 |
| Valen 9B, 실시간 (결정 0.55초) | 약 0.6초 | 225 | 110 | 0.019 |
| Valen 4B, 실시간 | 약 0.3초 | 443 | 0 (wait만) | 0 |

- 실행 기록: `/workspace/gga/runs/20261127_110259_local_agents_drex_agent` (실시간), `20261127_111840_local_agents_drex_agent` (S=1).
- Drex 두 실행 모두 주로 x 97% 위치 클릭. 시작 단계(PLAY 클릭 2턴)는 `valen_agent.py`의 OPENERS를 같이 씀.
| Valen 9B, S=1 (`20261127_113519_local_agents_valen_agent`) | 0.2초 | 899 | 150 | 0.026 |

- Valen 9B S=1: 899번 중 887번 "hold ArrowRight and Space" (이 게임은 마우스로 쏨).
| SingVL S1 4B, S=1 (`20261127_115643_local_agents_singvl_agent`, 결정 0.21초) | 0.2초 | 899 | 0 | 0 |

- SingVL S1 4B (inclusionAI, 마지막 위치 LM head의 두 글자 코드 토큰 256개로 점수, Drex Max와 같은 형식): wait 625번, "click 50% 50%" 272번.
- 같은 조건에서 10B 이하 결정모델 (Valen 9B, SingVL 4B)은 무작위(290)보다 낮음. Drex Max만 높음.

## 겨냥 분석 (wps-decision-1, Asteroid Capitalist 3분, S=1, 메뉴 보조)

- 로컬 전용 추가: `GGA_EXPOSE_STATE=1` (판독기 상태를 `obs.info["local_state"]`로 줌, 메뉴·게임 끝이면 에이전트가 시작 입력), `GGA_LOG_DETAILS=1` (runner가 매 스텝 판독기 details 기록). Asteroid 판독기 details: 플레이어와 엔티티 위치(화면 픽셀), 스프라이트 이름. 엔티티 목록은 `addEntity` 훅으로 읽음. 확인 결과 목록에 소행성은 없고 적 우주선(`spaceShips_001`, `spaceShips_003`)만 있음.
- 실행 `20261127_131633_local_agents_wps_agent`: 최고 450달러, 899스텝.
- `aim_analysis.py`: 클릭 결정 866개 (직전 스텝에 화면 안 적이 있는 것). 클릭 방향과 가장 가까운 적 방향의 평균 각도 차이 25.1°, 같은 클릭을 다른 스텝의 적 배치와 섞으면 25.2° (200번, 범위 24.5~25.8°). 30° 안 비율 0.819 대 0.728. 화면 안 적 평균 13.7대. 조준이 10° 넘게 바뀐 결정 14%.
- 메뉴 보조 실행 `20261127_130115_local_agents_wps_agent`: 판별 최고 450, 360, …, 최종 450달러.

## 기본형 (wps-decision-1 + Qwen3.5-9B 8비트 보상) 실시간 10분, Asteroid Capitalist, 메뉴 보조

에이전트 `gga_local/local_agents/wps_q_agent.py`. 한 턴 약 1.2초 (행동 0.60초 + 보상 판독 0.40초 + 나머지). 각 1회.

| 실행 | 설정 | 판별 최고 달러 | 최고 | 평균 |
|---|---|---|---|---|
| `20261127_142732` | 학습 없음 (Q_BETA=0, 나머지 같음) | 160, 190, 130, 130, 280, 250, 250, 260, 230, 280, 110 | 280 | 206 |
| `20261127_140351` | 기본형 (리턴 정규화 없음, 메뉴에서 전이 끊음) | 80, 110, 280, 200, 240, 240, 230, 200, 290, 240, 190 | 290 | 209 |
| `20261127_141455` | + 리턴 정규화 (보상을 max(1, S)로 나눔) + 메뉴를 사이에 둔 전이 이음 | 80, 110, 300, 240, 260, 260, 250, 230, 260, 230, 150 | 300 | 215 |

- 마지막 판은 10분에서 잘림.
- 학습 실행 두 개는 초반에 Q가 E를 덮음 (τ 이동평균이 0에서 시작, 첫 갱신 직후 결정모델 확률 0.0001 행동을 정책 확률 1.0으로 고름). 정책이 결정모델 1순위를 고른 비율 8–9%; 학습 없음 실행은 샘플링만이라 비교 대상 아님.
- 수정판의 판 경계 큰 음의 보상 (−3.93) 5번은 0달러 판독 "50"↔"0" 흔들림에서 나온 것으로 보임 (확인 안 함).
