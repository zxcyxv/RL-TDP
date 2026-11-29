# 2026-11-29

- `결정과_후보.md`: Claude 클라우드 세션 대화
    - 결정: τ를 고정한다(11-27 열린 항목, 후보 (다)).
    - 후보: Neural Episodic Control 방식으로 바꾸기. 지금 빠른 시냅스를 KV 기억으로 본 것(dual form)과 비교했다.
- `기록.md`: DRAGO MiniGrid 네 방 순차 과제 실험. 환경, 에이전트, 학습 실행 18개와 softmax 평가 1개, 측정, 사용자 결정, 다시 돌리는 법. 사실만 적었다.
- `drago_cl/`
    - `run.py`: 실험 코드
    - `eval_sample.py`: softmax 샘플링 평가
    - `diag/`: 속도, 무작위 기준선, Q·보상 궤적, 기억 입력 크기, 이동 경로(`traj_view.py`) 확인 스크립트
    - `logs/`: 실행별 `.jsonl`, `.out`. 체크포인트 `.npz`는 저장소에 넣지 않았다.
