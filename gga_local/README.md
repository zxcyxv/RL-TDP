# 대회 하네스용 로컬 파일

대회 데이터셋(`kaggle competitions download -c generalist-gaming-agent`)에 빠져 있는 것을 채우고, 로컬 비교용 기능을 더한 파일이다. 데이터셋 루트(`/workspace/gga`)에 아래처럼 복사해서 쓴다.

| 이 폴더 | 데이터셋 안 위치 | 내용 |
|---|---|---|
| `readers/__init__.py` | `gga/readers/__init__.py` | 공개 4게임 로컬 점수 판독기. Asteroid는 details에 플레이어·엔티티 위치와 스프라이트 이름 (로컬 분석용) |
| `readers/cavebots.py` | `gga/readers/cavebots.py` | Cavebots 판독기 (WASM 패치) |
| `readers/pause.py` | `gga/readers/pause.py` | 하네스가 불러오는 일시정지 정책의 빈 대체물 |
| `game_sim.py` | `gga/game.py` | 원본 + `GGA_SIM_STEPS` (에이전트를 기다리는 시뮬레이션), `GGA_EXPOSE_STATE` (판독기 상태를 `obs.info["local_state"]`로) |
| `gateway_sim.py` | `gga/gateway.py` | 원본 + `GGA_LOG_DETAILS` (health에 판독기 details) |
| `runner_sim.py` | `gga/runner.py` | 원본 + `GGA_LOG_DETAILS` (매 스텝 판독, details 기록) |
| `local_agents/random_agent.py` | `local_agents/` | 매 턴 무작위 클릭 또는 키 |
| `local_agents/drex_agent.py` | `local_agents/` | Drex Max 스타터 (8비트, 시작 단계) |
| `local_agents/valen_agent.py` | `local_agents/` | Valen-Decision 기준선, 선택지 목록·시작 단계 정의 (다른 에이전트가 가져다 씀) |
| `local_agents/singvl_agent.py` | `local_agents/` | SingVL S1 4B 기준선 |
| `local_agents/wps_agent.py` | `local_agents/` | wps-decision-1 기준선 |
| `local_agents/wps_features.py` | `local_agents/` | wps에서 E(a), 16층 은닉상태, 마지막 은닉상태, readout 꺼내기 |
| `local_agents/wps_q_agent.py` | `local_agents/` | 기본형 (기억 흔적 + 빠른 Q + TD, Qwen3.5 보상 판독) |

로컬 수정 3개 (`game_sim.py`, `gateway_sim.py`, `runner_sim.py`)는 환경변수를 켜지 않으면 원본과 같이 동작한다. 원본은 데이터셋 zip에 있다.

필요한 패키지: `playwright==1.60.0 pillow fastapi uvicorn` (runner), `kaggle six` (다운로드), 모델용은 `/venv/drex` (`../20261127/drex/README.md`).

새 인스턴스에서 다시 세우기: `setup_instance.sh` (설명은 `../20261127/인수인계.md` 8절). `requirements-drex.lock.txt`는 11-27 `/venv/drex`의 `uv pip freeze`.
