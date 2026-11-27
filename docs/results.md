# 실험 결과표 (자동 생성)

`python scripts/summarize_runs.py`가 `runs/*/summary.json`에서 만듭니다. 직접 고치지 마세요.
해석과 결론은 [experiments.md](experiments.md)에 적습니다.

검증셋 164쌍 기준. 입력(noisy) 1.395, 예제 CNN 1.692.

| 순위 | 실행 | 모델 | 기준 config | 바꾼 설정 | Val PESQ-WB | best/전체 epoch | 파라미터(M) | 시간(분) | 상태 | 메모 |
| ---: | :--- | :--- | :--- | :--- | ---: | :---: | ---: | ---: | :--- | :--- |
| 1 | `crn_4060ti_20261127T175008` | crn | crn_4060ti.yaml | - | **2.4302** | 120/120 | 2.20 | 18 | max_epochs |  |
