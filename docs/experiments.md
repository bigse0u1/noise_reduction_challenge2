# 실험 일지

챌린지 기간(11/18~12/13) 동안 한 실험과 판단 근거를 시간순으로 기록합니다.
**최종 보고서**(진행 과정·실패한 실험·선택 근거)와 **회차별 AI 활용 내역서**(변경 전후 Val PESQ·SNR)를 여기서 바로 옮겨 쓸 수 있도록 적습니다.

- 숫자 결과표(자동 생성): [results.md](results.md)
- 시도할 방법·논문 목록: [methods.md](methods.md)
- 대회 규칙: [notice.md](notice.md)

## 작업 규칙

1. **train으로만 학습하고 validation은 비교에만 씁니다.** (notice 2절) val을 학습에 넣으려면 조교에게 먼저 확인합니다.
2. **외부 데이터·사전학습 가중치는 허용**되지만 출처·버전·사용 범위를 이 문서에 기록합니다. (notice 1절)
3. 히든 테스트(483개)에는 **train/val에 없는 잡음**이 있습니다. val 점수만 보지 말고 일반화를 함께 고려합니다.
4. 제출은 **주 1회**입니다(최초 제출은 제외). 로컬에서 충분히 비교한 뒤 가장 좋은 것만 제출합니다.
5. val 화자는 5명뿐입니다. **0.01~0.02 차이는 우연일 수 있으므로** seed를 바꿔 다시 확인합니다(아래 E2 참고).

## 실험 방법

```bash
# 1) experiments/queue.yaml 에 실험 추가 (name, config, set, note)
# 2) 큐 실행 — 끝난 실험은 건너뛰고, 하나 끝날 때마다 docs/results.md 갱신
nohup python scripts/run_queue.py experiments/queue.yaml > runs/queue.log 2>&1 &
# 3) 결과 해석을 이 문서에 기록
```

- 실험별 결과: `runs/<name>_<UTC시각>/` (config.yaml, history.csv, best.pt, summary.json), 로그는 `runs/logs/<name>.log`
- 잡음 종류·SNR별 분석: `python evaluate.py --ckpt runs/<실행>/best.pt`
- 후처리 실험: `python scripts/sweep_mix.py --ckpt <가중치>`

## 제출 이력

| 회차 | 날짜 | 커밋 | 모델 | Val PESQ-WB | Val SNR (dB) | 이전 대비 변경 |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- |
| 0 (기준) | – | – | 예제 MaskCNN | 1.692 | 13.06 | 배포 노트북 그대로 |
| 1 | 2026-11-28 (예정) | `d051c81` | CRN (2.2M) | **2.430** | 16.23 | 모델 CRN, 복소 마스크, 동적 잡음 재합성, 압축 손실+MR-STFT, EMA |

---

## 2026-11-28

### E0. 예제 CNN 재현 확인
- `weights/baseline_mask_cnn.pt` → val PESQ-WB **1.692**, SNR 9.63 → 13.06 dB. README 값과 일치하므로 평가 파이프라인이 정상입니다.

### E1. CRN 기본 설정 → 제출 1
- 설정: `configs/crn_4060ti.yaml` (seed 42), RTX 4060 8GB, 18분, 120 epoch
- 결과: val PESQ-WB **2.430** (120 epoch에서 최고), SNR 16.23 dB
- 학습 곡선: epoch 20 → 1.96, 40 → 2.20, 60 → 2.33, 80 → 2.38, 100 → 2.41, 120 → 2.43. 끝까지 조금씩 오르고 있었습니다(→ E5 길이 연장).
- 관찰: 초반 6 epoch 동안 val PESQ가 입력보다 낮았습니다(1.22~1.28). EMA(decay 0.999 ≈ 최근 1,000스텝 평균)가 초기 무작위 가중치를 포함하고 있어서이며, 7 epoch부터 정상적으로 올랐습니다.
- **목표 SNR별**: 0 dB에서 가장 약합니다.

| 목표 SNR | 0 dB | 5 dB | 10 dB | 15 dB |
| :--- | ---: | ---: | ---: | ---: |
| 입력 PESQ | 1.080 | 1.218 | 1.358 | 1.635 |
| 출력 PESQ | **1.761** | 2.190 | 2.417 | 2.785 |

- **잡음 종류별**(파일 3개 이상, 낮은 순): hf_channel 1.88 (4개), broadband_noise 1.92 (10), water 1.96 (5), destroyer_engine 2.07 (5), aircraft_cockpit 2.13 (14), machine 2.28 (34), wind 2.33 (26). 높은 쪽은 alarm_siren 3.10 (23), bell 3.11 (3), phone_dialing 4.17 (4).
  → **정상(stationary) 광대역 잡음**(broadband, hf_channel, 엔진·조종석)이 약점입니다. 음성과 주파수 대역이 넓게 겹치기 때문으로 보입니다. 사이렌·벨처럼 협대역·조화음 잡음은 잘 지웁니다.
  (재현: `python evaluate.py --ckpt weights/best.pt`)
- **스펙트로그램 관찰** (val #7 wind, 목표 SNR 5 dB: Noisy 1.14 → 예제 CNN 1.29 → CRN 1.81): CRN은 2 kHz 이상의 바람 잡음을 거의 지우고 4~8 kHz 마찰음도 보존하지만, **1 kHz 이하 저역에 잡음이 남습니다**. 음성의 기본 주파수·제1 포먼트와 겹치는 대역이라 마스크가 보수적으로 남기는 것으로 보입니다. 예제 CNN은 전 대역에 잡음이 고르게 남습니다.
  (그림: `python scripts/plot_compare.py --ckpt weights/baseline_mask_cnn.pt weights/best.pt --labels "예제 CNN" "CRN(제출1)" --index 7` → `runs/figures/`)
- 제출 리허설(`scripts/submission_dry_run.sh`)과 **새로 받은 저장소에서의 추론** 모두 통과했습니다.

### E-post1. 원음 섞기 후처리 (residual mixing) — ❌ 효과 없음
- 가설: 복원 결과에 noisy를 조금 섞으면 과도한 억제로 생긴 음성 왜곡이 줄어 PESQ가 오를 수 있다. ([methods.md](methods.md) 5절)
- 방법: 출력 = (1−α)·복원 + α·noisy, 제출 1 가중치로 val 평가 (`scripts/sweep_mix.py`)

| α | 0 | 0.03 | 0.05 | 0.10 | 0.15 | 0.20 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| PESQ-WB | **2.430** | 2.364 | 2.304 | 2.166 | 2.049 | 1.951 |
| SNR (dB) | **16.23** | 16.17 | 16.12 | 15.91 | 15.65 | 15.33 |

- 결론: 아주 조금만 섞어도 PESQ가 크게 떨어집니다. 이 데이터는 잡음이 강해서(입력 PESQ 1.39) 남은 잡음에 대한 감점이 음성 왜곡 감점보다 큰 것으로 보입니다. **후처리로 쓰지 않습니다.**

### E2~E6. CRN 주변 탐색 (큐 실행 중)
CRN 기본 설정에서 한 가지씩만 바꿔 비교합니다. 결과는 [results.md](results.md)에 자동으로 쌓이고, 해석은 끝난 뒤 아래에 적습니다.

| 실험 | 바꾼 것 | 확인하려는 것 | 결과 |
| :--- | :--- | :--- | :--- |
| E2 `crn_seed1` | seed 42 → 1 | val 점수의 우연 변동 폭 | 진행 중 |
| E3 `crn_mix08` | mix_prob 0.6 → 0.8 | 잡음 재합성을 늘리면 나아지는지 | 대기 |
| E4 `crn_wide` | 채널·LSTM 2배 | 모델 용량이 부족한지 | 대기 |
| E5 `crn_ep200` | 120 → 200 epoch | 더 길게 학습하면 오르는지 | 대기 |
| E6 `crn_mix10` | mix_prob 1.0 | 원본 쌍 없이 항상 재합성 | 대기 |
| E8 `crn_synth03` | 재합성 잡음의 30%를 합성 유색 잡음으로 | 처음 보는 잡음·광대역 잡음 대비 | 대기 |
| E9 `crn_noise2` | 30% 확률로 잡음 2개 동시 합성 | 새로운 잡음 조합 대비 | 대기 |

**E8·E9 배경**: 히든 테스트에는 train/val에 없는 잡음이 있지만, val에는 본 적 있는 잡음만 있습니다. 그래서 일반화를 위한 증강은 **val 점수가 그대로이거나 조금 떨어져도** 히든 테스트에서는 도움이 될 수 있습니다. 판단할 때 val 평균뿐 아니라 약점이었던 광대역 잡음(broadband, hf_channel, 엔진·조종석)의 잡음별 점수도 함께 봅니다.
- 합성 유색 잡음(`augment.synth_prob`): 가우스 잡음에 1/f^β (β∈[0,2], white~brown) 기울기, 8개 대역 무작위 이득(±12 dB), 50% 확률로 느린 진폭 변조(0.2~4 Hz)를 적용해 매번 새로 만듭니다. 외부 데이터가 아닙니다.
- 외부 잡음 폴더(`augment.noise_dirs`, `augment.extra_prob`)도 구현해 두었습니다. 쓸 때는 출처·라이선스·사용 범위를 이 문서에 기록합니다.
- 새 옵션을 모두 끄면 이전 코드와 학습 샘플이 비트 단위까지 같다는 것을 확인했습니다(재현성 유지).

### E7. MP-SENet 경량판 구현 (큐 대기)
- 구현: `src/models/mpsenet.py` (논문 설명을 바탕으로 직접 작성, 공식 코드 미사용), 위상 손실 `phase`를 `src/losses.py`에 추가
  - Y.-X. Lu et al., *MP-SENet*, Interspeech 2023, arXiv:2305.13686
- 8GB에 맞춘 축소: channels 64→48, FFN 배율 4→2, batch 4, 1 epoch = 원본 1바퀴. Metric 판별기·일관성 손실은 아직 없음.
- 측정(큐와 GPU 공유 상태라 대략치): 원래 크기(C64, ff4)는 batch 4에서 OOM, gradient checkpointing을 켜면 2.6GB지만 epoch당 10분 이상 → 4060에서는 비현실적. 경량판 예상 1.5~2분/epoch.
- 설정: `configs/mpsenet_4060.yaml`

---

## 다음 할 일 (우선순위)

1. 큐 결과를 보고 CRN 최적 설정 확정 (E2로 우연 변동 폭을 먼저 확인)
2. MP-SENet 경량판이 CRN보다 나으면 → Metric 판별기(MetricGAN) 추가 검토, 5090(RunPod)에서 원래 크기로 학습
3. **외부 잡음 데이터** (notice상 허용, 출처 기록 필요): 히든 테스트에 처음 보는 잡음이 있으므로 DEMAND·MUSAN 같은 공개 잡음을 동적 재합성에 섞어 일반화를 높이는 방안. 데이터 다운로드와 라이선스 확인이 필요하므로 팀 결정 후 진행.
4. 여러 seed 앙상블 (`--ckpt a.pt b.pt`), 체크포인트 평균
5. 보고서용: 대표 샘플 스펙트로그램 전후 비교, 잡음 종류별 분석 그림
