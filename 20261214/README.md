# 2026-12-14

- 12-13 세션의 img_window 머리(조준이 오른 판 20261213_101040의 머리)를, 그 세션이 남긴 설명 두 개(사용자가 대화에서 전달)로 다시 짰습니다. 12-13의 코드와 판 기록은 커밋하기 전에 인스턴스가 폐기되어 남아 있지 않습니다.
- 기준은 12-13 마지막 설명의 img_window(키 p만)입니다. 그 앞 설명의 [p; d](시간 차를 더한 키)는 포기한 구조라 넣지 않았습니다. 앞 설명에서는 1–4번(입력, 시각 인코더, 64층, E와 32층 화면 토큰을 꺼내는 법)만 가져왔습니다.

## 바꾼 코드

- `gga_local/local_agents/drex_features.py`: `with_img()`. 같은 순전파에서 E와 32층 출력의 화면 토큰 h [360, 5120]을 냅니다.
    - 화면 토큰 자리는 프롬프트의 이미지 토큰 id로 찾습니다(고정 자리 38–397에 기대지 않음).
    - 격자는 `image_grid_thw`를 병합 크기(2)로 나눠 정하고, 없으면 15 × 24입니다. 찾은 토큰 수가 격자와 다르면 멈춥니다.
    - `with_g()`는 순전파 부분을 `_forward_all()`로 뺐을 뿐 동작은 같습니다.
- `gga_local/local_agents/drex_head_agent.py`: `HEAD_MODE=img_window`. 식과 순서는 파일 머리말에 있습니다(갱신은 `HEAD_UPDATE=ntd`만).

## 확인한 것 (CPU, 가짜 Drex 입력, `imgwin_test/`)

다시 돌리기: `python3 20261214/imgwin_test/test_imgwin.py 20261214/imgwin_test/stubs gga_local/local_agents`

- 처음 두 결정은 PLAY 강제 클릭입니다.
- 창 행렬 [195, 360]의 행 합이 1이고, 창 토큰 수는 9, 12, 15, 20, 25입니다(모서리 9).
- 클릭에서 토큰으로: `click 3% 4%` → 행 0, 열 0, `click 50% 50%` → 행 7, 열 12, `click 97% 96%` → 행 14, 열 23.
- 판 첫 결정의 클릭 키는 모두 0이고, 그다음 결정부터 클릭 키의 길이는 1입니다.
- 클릭과 키의 내적은 0이고, 대기·키 블록은 원-핫입니다.
- 보상은 10점 상승에 2.398, 20점 상승에 3.045입니다.
- 점수가 떨어지면 목숨 끝 갱신(목표 0)을 하고 흔적을 비웁니다.
- mu_pos는 결정 1000개 전까지 중심화한 u의 단순 평균과 같습니다.

## 확인하지 않은 것

- 실제 Drex에서 화면 토큰 360개를 찾는 부분입니다. 인스턴스에서 처음 돌 때 확인해야 합니다.
- 101040과 결정 하나하나까지 같은지입니다. 그 판의 기록이 없어 대조할 수 없습니다.

## 실행 예 (`20261212/정리.md` 4절과 같은 꼴)

    cd /workspace/gga && HEAD_MODE=img_window SAMPLE_SEED=1 HEAD_GAMMA=0.99 HEAD_LAMBDA=0.8 HEAD_BETA=0.5 HEAD_TAU=1 \
      TURN_S=0.2 GGA_SIM_STEPS=1 GGA_LOG_DETAILS=1 GGA_EXPOSE_STATE=1 GGA_HEADLESS=1 \
      /venv/drex/bin/python -m gga.runner --game asteroid_capitalist --agent local_agents/drex_head_agent.py --minutes 3
