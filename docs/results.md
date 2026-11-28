# 실험 결과표 (자동 생성)

`python scripts/summarize_runs.py`가 `runs/*/summary.json`에서 만듭니다. 직접 고치지 마세요.
해석과 결론은 [experiments.md](experiments.md)에 적습니다.

검증셋 164쌍 기준. 입력(noisy) 1.395, 예제 CNN 1.692.

| 순위 | 실행 | 모델 | 기준 config | 바꾼 설정 | Val PESQ-WB | best/전체 epoch | 파라미터(M) | 시간(분) | 상태 | 메모 |
| ---: | :--- | :--- | :--- | :--- | ---: | :---: | ---: | ---: | :--- | :--- |
| 1 | `mpsenet_4060_v2_20261128T003729` | mpsenet | mpsenet_4060.yaml | train.epochs=80 | **2.8593** | 78/80 | 1.01 | 194 | max_epochs | MP-SENet 경량판(C48, ff2, Metric 판별기 없음), NaN 수정 후 재실행. epoch당 약 2.5분이라 80 epoch |
| 2 | `crn_ep200_seed1_20261127T202739` | crn | crn_4060ti.yaml | seed=1, train.epochs=200 | **2.5539** | 193/195 | 2.20 | 29 | early_stopping | E5 재확인 + crn_ep200과 앙상블할 두 번째 모델 (제출 후보) |
| 3 | `crn_ep200_20261127T193940` | crn | crn_4060ti.yaml | train.epochs=200 | **2.5531** | 184/200 | 2.20 | 30 | max_epochs | 120 epoch 끝까지 오르고 있었으므로 학습 길이 연장 |
| 4 | `crn_ep200_synth015_20261127T233423` | crn | crn_4060ti.yaml | augment.synth_prob=0.15, train.epochs=200 | **2.5212** | 178/200 | 2.20 | 30 | max_epochs | 전체 잡음 + 합성 잡음 15% + 200 epoch (E10d의 균형점, 제출 후보) |
| 5 | `crn_mix10_20261127T200933` | crn | crn_4060ti.yaml | augment.mix_prob=1.0 | **2.5067** | 120/120 | 2.20 | 18 | max_epochs | 항상 재합성 (원본 쌍을 전혀 보지 않음) |
| 6 | `crn_seed1_20261127T182608` | crn | crn_4060ti.yaml | seed=1 | **2.4870** | 117/120 | 2.20 | 18 | max_epochs | seed만 변경. val 점수의 우연 변동 폭 확인용 |
| 7 | `crn_wide_20261127T190236` | crn | crn_4060ti.yaml | model.kwargs.channels=[32, 64, 128, 256], model.kwargs.rnn_hidden=512 | **2.4869** | 116/120 | 8.78 | 37 | max_epochs | 채널·LSTM 2배 (모델 용량이 부족한지 확인) |
| 8 | `crn_mix08_20261127T184432` | crn | crn_4060ti.yaml | augment.mix_prob=0.8 | **2.4824** | 120/120 | 2.20 | 18 | max_epochs | 동적 잡음 재합성 비율 0.6→0.8 (처음 보는 잡음 조합에 대한 일반화) |
| 9 | `crn_ep200_synth03_20261127T223500` | crn | crn_4060ti.yaml | augment.synth_prob=0.3, train.epochs=200 | **2.4780** | 182/200 | 2.20 | 30 | max_epochs | 전체 잡음 + 합성 잡음 30% + 200 epoch (처음 보는 잡음에 강한 제출 후보) |
| 10 | `crn_mix10_seed1_20261127T205650` | crn | crn_4060ti.yaml | seed=1, augment.mix_prob=1.0 | **2.4712** | 118/120 | 2.20 | 18 | max_epochs | E6 재확인 (seed 1 기준 2.487과 비교). mix_prob 0.6→0.8→1.0 단조 증가 추세 확인 |
| 11 | `crn_noise2_20261127T213302` | crn | crn_4060ti.yaml | augment.second_noise_prob=0.3 | **2.4342** | 116/120 | 2.20 | 18 | max_epochs | 재합성 시 30% 확률로 train 잡음 2개를 동시에 섞음 |
| 12 | `crn_4060ti_20261127T175008` | crn | crn_4060ti.yaml | - | **2.4302** | 120/120 | 2.20 | 18 | max_epochs |  |
| 13 | `crn_synth03_20261127T211454` | crn | crn_4060ti.yaml | augment.synth_prob=0.3 | **2.4077** | 114/120 | 2.20 | 18 | max_epochs | 재합성 잡음의 30%를 합성 유색 잡음으로 (약점인 정상 광대역 잡음 대비) |
| 14 | `lo_synth015_20261127T230506` | crn | crn_4060ti.yaml | data.exclude_categories=['aircraft_cockpit', 'broadband_noise', 'hf_channel', 'water', 'factory', 'bell'], augment.synth_prob=0.15 | **2.3704** | 103/120 | 2.20 | 15 | max_epochs | 모의 unseen + 합성 잡음 15% (본 잡음 손실과의 균형점) |
| 15 | `lo_base_20261127T215109` | crn | crn_4060ti.yaml | data.exclude_categories=['aircraft_cockpit', 'broadband_noise', 'hf_channel', 'water', 'factory', 'bell'] | **2.3358** | 120/120 | 2.20 | 15 | max_epochs | 모의 unseen 기준 |
| 16 | `lo_synth03_noise2_20261127T231945` | crn | crn_4060ti.yaml | data.exclude_categories=['aircraft_cockpit', 'broadband_noise', 'hf_channel', 'water', 'factory', 'bell'], augment.synth_prob=0.3, augment.second_noise_prob=0.3 | **2.3318** | 118/120 | 2.20 | 15 | max_epochs | 모의 unseen + 합성 잡음 30% + 잡음 2개 합성 30% |
| 17 | `lo_synth03_20261127T220545` | crn | crn_4060ti.yaml | data.exclude_categories=['aircraft_cockpit', 'broadband_noise', 'hf_channel', 'water', 'factory', 'bell'], augment.synth_prob=0.3 | **2.3283** | 120/120 | 2.20 | 15 | max_epochs | 모의 unseen + 합성 유색 잡음 30% |
| 18 | `lo_noise2_20261127T222024` | crn | crn_4060ti.yaml | data.exclude_categories=['aircraft_cockpit', 'broadband_noise', 'hf_channel', 'water', 'factory', 'bell'], augment.second_noise_prob=0.3 | **2.3216** | 120/120 | 2.20 | 15 | max_epochs | 모의 unseen + 잡음 2개 동시 합성 30% |
| 19 | `failed_mpsenet_4060_nan_20261128T000425` | mpsenet | failed_mpsenet_4060_nan.yaml | - | **2.1636** | 10/13 |  | 32 | 진행 중 |  |
