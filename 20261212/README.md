# 2026-12-12

- `정리.md`: 이날 요약. 판 결과 표, 알아낸 사실, 사용자 결정, 코드와 데이터 위치, 정하지 않은 것, 다음 목표(one-shot, few-shot).
- `인수인계.md`: 이날 시작 시점의 인수인계. 사용자 결정(Drex 선택지 표현 g(s, a) 위의 공유 선형 머리, 실행 조건, 값, 판정 지표), 변형 후보, 근거 식, 토이 실험 결과, 다음 할 일.
- `기록_실행.md`: 실행 기록 1–13절. 결정 9–11, 코드, 기준선, g 판독, 머리 판별 결과, 대기 원인 분석, RLS, β 0.1, 원샷 유사도 판독.
- `runs/`: 판 기록 8개(run.json, episode.json, steps.jsonl). 프레임과 g는 인스턴스에만 있음.
- `probe/`: 판독 결과 JSON.
- 스크립트: `g_probe.py`, `judge.py`, `enemy_click_rate.py`, `wait_analysis.py`, `life_compare.py`, `oneshot_probe.py`, `oneshot_cell.py`.
- `clicktoy/`: 점 클릭 토이(CPU, numpy). `run.py` 코드, `results.json` 결과(판 20개, 시드 1). 원본은 `claude/intelligent-hamilton-qtp48n` 브랜치의 `clicktoy/`.
