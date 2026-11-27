# 점수를 올릴 수 있는 방법 정리

평가 지표는 **PESQ-WB 평균**입니다. 이 문서는 시도해 볼 만한 방법을 영역별로 모으고, 이 저장소에 이미 구현됐는지와 우선순위를 표시합니다.

- ✅ 구현됨 · 🔲 아직 구현 안 됨
- 우선순위: ★★★ 먼저 할 것 · ★★ 여유 있으면 · ★ 실험적

> **참고: 이 데이터는 VoiceBank-DEMAND보다 어렵습니다.** 논문 대부분은 VoiceBank-DEMAND(이하 VB)로 PESQ를 보고합니다. VB는 noisy 입력이 1.97점이지만 우리 검증셋은 **1.39점**입니다(0 dB SNR, 사이렌·바람 같은 비정상 잡음 포함). 그래서 논문 수치를 그대로 기대하기보다는 **모델끼리의 상대적인 순위**를 참고하는 용도로 보세요.

---

## 1. 데이터 증강

학습 데이터가 1,296쌍(약 65분)뿐이라 과적합을 막는 게 가장 중요합니다.

| 방법 | 설명 | 상태 | 우선순위 |
| :--- | :--- | :---: | :---: |
| **동적 잡음 재합성 (Dynamic mixing)** | `noise = noisy − clean`으로 잡음만 분리하고, 다른 clean과 임의 SNR로 다시 섞어 매 epoch 새 쌍을 만듭니다. 이 데이터는 이 식이 표본 단위로 정확히 성립합니다. | ✅ `augment.mix_prob` | ★★★ |
| 임의 구간 자르기 + 레벨 변화 | 3초 중 일부 구간을 자르고, ±6 dB로 레벨을 바꿉니다. | ✅ | ★★★ |
| 잡음 순환 이동 | 섞을 잡음을 시간축으로 임의만큼 돌립니다. | ✅ `noise_roll` | ★★ |
| 여러 잡음 동시 합성 | 잡음 2개를 섞어서 더 어려운 조건을 만듭니다. | 🔲 | ★★ |
| SNR 분포 조정 | 약한 조건(0~5 dB, wind/machine)을 더 자주 뽑습니다. | 🔲 (`snr_range`만 있음) | ★★ |
| BandMask | 임의 주파수 대역을 지워서 특정 대역에만 의존하지 않게 합니다. | 🔲 | ★ |
| 속도·피치 변환 | 화자 다양성을 늘립니다(화자가 35명뿐이라서). | 🔲 | ★ |

**논문**
- Dynamic mixing — N. Zeghidour, D. Grangier, *"Wavesplit: End-to-End Speech Separation by Speaker Clustering"*, IEEE/ACM TASLP 2021. arXiv:2002.08933
- Remix / BandMask — A. Défossez, G. Synnaeve, Y. Adi, *"Real Time Speech Enhancement in the Waveform Domain"*, Interspeech 2020. arXiv:2006.12847
- 속도 변환 — T. Ko et al., *"Audio Augmentation for Speech Recognition"*, Interspeech 2015.

---

## 2. 모델 구조

### 2.1 무엇을 예측하는가
| 방식 | 설명 |
| :--- | :--- |
| 실수 마스크 (IRM 등) | 크기만 줄이고 위상은 noisy 그대로 씁니다. 지금 예제 CNN이 이 방식입니다. 구조가 단순하지만, 위상 오류가 남아서 낮은 SNR에서 한계가 있습니다. |
| 복소 마스크 (cRM) | 실수부·허수부 마스크를 함께 예측해서 위상도 보정합니다. 저장소의 CRN이 이 방식입니다. |
| 스펙트럼 직접 예측 (mapping) | 마스크 대신 clean 스펙트럼을 직접 출력합니다. |
| 크기·위상 병렬 예측 | 크기 마스크와 위상을 서로 다른 출력단에서 따로 예측합니다(MP-SENet). 현재 최고 성능 계열입니다. |

- D. Wang, A. Narayanan, D. Wang, *"On Training Targets for Supervised Speech Separation"*, IEEE/ACM TASLP 2014.
- D. Williamson, Y. Wang, D. Wang, *"Complex Ratio Masking for Monaural Speech Separation"*, IEEE/ACM TASLP 2016.

### 2.2 후보 모델 (가벼운 것 → 무거운 것)

| 모델 | 한 줄 설명 | VB PESQ (논문 값) | 상태 | 우선순위 |
| :--- | :--- | :---: | :---: | :---: |
| 예제 MaskCNN | Conv1d 3층, 실수 마스크 | – (우리 val 1.69) | ✅ | 기준점 |
| **CRN** | Conv 인코더/디코더 + LSTM 병목. 저장소 버전은 복소 마스크 + BiLSTM | – | ✅ | ★★★ |
| GCRN | CRN에 게이트 conv를 쓰고 복소 스펙트럼을 직접 예측 | – | 🔲 | ★★ |
| DCCRN | 복소수 conv와 LSTM을 쓰는 CRN. DNS Challenge 2020 상위권 | – | 🔲 | ★★ |
| Demucs (denoiser) | 파형 영역 U-Net + LSTM | 2.93 | 🔲 | ★ |
| PHASEN | 크기·위상 두 갈래 네트워크 | 2.99 | 🔲 | ★ |
| FullSubNet+ | 전대역(full-band)과 부대역(sub-band) 모델을 결합 | 2.88 | 🔲 | ★ |
| DeepFilterNet3 | ERB 대역 이득 + deep filtering, 매우 가벼움 | 3.17 | 🔲 | ★ |
| **CMGAN** | Conformer 블록을 시간·주파수 두 방향으로 쓰고 Metric 판별기를 붙인 모델 | 3.41 | 🔲 | ★★★ |
| **MP-SENet** | Conformer + 크기·위상 병렬 디코더 + Metric 판별기 | 3.50 (확장판 3.60) | ✅ 판별기 제외 `mpsenet` | ★★★ |
| SEMamba | MP-SENet의 Conformer를 Mamba로 바꾼 모델 | 3.55 (PCS 사용 시 3.69) | 🔲 | ★★ |
| SGMSE+ (확산 모델) | score 기반 생성 모델. 듣기에는 자연스럽지만 PESQ 같은 참조 기반 지표에서는 불리한 편 | 2.93 | 🔲 | ★ |

**추천 경로**: CRN으로 증강·손실 실험 → **MP-SENet 또는 CMGAN을 5090에서 학습** → 여력이 있으면 SEMamba.
MP-SENet은 3초 입력, batch 4~8 기준으로 8GB에서는 빠듯하니 5090에서 학습하세요.

**논문**
- CRN — K. Tan, D. Wang, *"A Convolutional Recurrent Neural Network for Real-Time Speech Enhancement"*, Interspeech 2018.
- GCRN — K. Tan, D. Wang, *"Learning Complex Spectral Mapping With Gated Convolutional Recurrent Networks for Monaural Speech Enhancement"*, IEEE/ACM TASLP 2020.
- DCCRN — Y. Hu et al., *"DCCRN: Deep Complex Convolution Recurrent Network for Phase-Aware Speech Enhancement"*, Interspeech 2020. arXiv:2008.00264
- Demucs — A. Défossez et al., *"Real Time Speech Enhancement in the Waveform Domain"*, Interspeech 2020. arXiv:2006.12847
- PHASEN — D. Yin et al., *"PHASEN: A Phase-and-Harmonics-Aware Speech Enhancement Network"*, AAAI 2020. arXiv:1911.04697
- FullSubNet — X. Hao et al., *"FullSubNet: A Full-Band and Sub-Band Fusion Model for Real-Time Single-Channel Speech Enhancement"*, ICASSP 2021. arXiv:2010.15508 / FullSubNet+ — J. Chen et al., ICASSP 2022.
- DeepFilterNet — H. Schröter et al., *"DeepFilterNet: A Low Complexity Speech Enhancement Framework for Full-Band Audio Based on Deep Filtering"*, ICASSP 2022. arXiv:2110.05588 / DeepFilterNet3 — Interspeech 2023.
- CMGAN — R. Cao, S. Abdulatif, B. Yang, *"CMGAN: Conformer-based Metric GAN for Speech Enhancement"*, Interspeech 2022. arXiv:2203.15149
- MP-SENet — Y.-X. Lu, Y. Ai, Z.-H. Ling, *"MP-SENet: A Speech Enhancement Model with Parallel Denoising of Magnitude and Phase Spectra"*, Interspeech 2023. arXiv:2305.13686
- SEMamba — R. Chao et al., *"An Investigation of Incorporating Mamba for Speech Enhancement"*, IEEE SLT 2024. arXiv:2405.06573
- SGMSE+ — J. Richter et al., *"Speech Enhancement and Dereverberation with Diffusion-based Generative Models"*, IEEE/ACM TASLP 2023. arXiv:2208.05830
- Conformer — A. Gulati et al., *"Conformer: Convolution-augmented Transformer for Speech Recognition"*, Interspeech 2020.

---

## 3. 손실 함수

PESQ는 미분할 수 없어서 직접 최적화할 수 없습니다. 대신 PESQ와 상관이 높은 손실을 조합하거나, PESQ를 흉내 내는 네트워크(Metric 판별기)를 씁니다.

| 손실 | 설명 | 상태 | 우선순위 |
| :--- | :--- | :---: | :---: |
| 로그 크기 L1 | 예제 노트북의 손실 | ✅ `log_mag_l1` | 기준 |
| **압축 크기 / 압축 복소 MSE** | \|S\|^0.3으로 압축해서 작은 성분(자음 등)도 학습에 반영합니다. MP-SENet과 CMGAN의 기본 손실입니다. | ✅ `mag`, `complex` | ★★★ |
| 다중 해상도 STFT | 여러 STFT 크기에서 spectral convergence와 로그 크기를 비교합니다. | ✅ `mrstft` | ★★ |
| SI-SDR | 파형 영역 손실. SNR은 잘 오르지만 PESQ와의 상관은 보통입니다. | ✅ `sisdr` | ★ |
| 시간 영역 L1 | 파형 L1 | ✅ `time_l1` | ★ |
| **Metric 판별기 (MetricGAN)** | 판별기가 (clean, 복원) 쌍의 PESQ를 예측하도록 학습하고, 생성기는 그 예측 점수를 1에 가깝게 만들도록 학습합니다. PESQ를 사실상 직접 올리는 방법입니다. | 🔲 | ★★★ |
| 위상 손실 (anti-wrapping) | 위상의 주기성을 고려한 위상·군지연·순시주파수 손실입니다(MP-SENet). | ✅ `phase` | ★★ (MP-SENet과 함께) |
| 일관성 (consistency) 손실 | 복원 스펙트럼 → iSTFT → STFT를 거쳐도 같은 스펙트럼이 나오도록 강제합니다. | 🔲 | ★ |
| PMSQE | PESQ의 계산 과정을 미분 가능하게 근사한 손실입니다(`torch-pesq` 패키지). | 🔲 | ★★ |

**논문**
- 압축 손실 비교 — S. Braun, I. Tashev, *"A Consolidated View of Loss Functions for Supervised Deep Learning-Based Speech Enhancement"*, TSP 2021.
- 다중 해상도 STFT — R. Yamamoto, E. Song, J.-M. Kim, *"Parallel WaveGAN"*, ICASSP 2020. arXiv:1910.11480
- SI-SDR — J. Le Roux et al., *"SDR – Half-baked or Well Done?"*, ICASSP 2019. arXiv:1811.02508
- MetricGAN — S.-W. Fu et al., *"MetricGAN: Generative Adversarial Networks based Black-box Metric Scores Optimization for Speech Enhancement"*, ICML 2019. arXiv:1905.04874
- MetricGAN+ — S.-W. Fu et al., *"MetricGAN+: An Improved Version of MetricGAN for Speech Enhancement"*, Interspeech 2021. arXiv:2104.03538
- PMSQE — J. M. Martín-Doñas et al., *"A Deep Learning Loss Function Based on the Perceptual Evaluation of the Speech Quality"*, IEEE Signal Processing Letters 2018.
- 일관성 — S. Wisdom et al., *"Differentiable Consistency Constraints for Improved Deep Speech Enhancement"*, ICASSP 2019.

---

## 4. 학습 기법

| 방법 | 설명 | 상태 | 우선순위 |
| :--- | :--- | :---: | :---: |
| AdamW + cosine 학습률 (warmup) | 안정적인 기본 설정 | ✅ | ★★★ |
| **EMA 가중치** | 가중치의 지수이동평균으로 검증하고 저장합니다. 거의 공짜로 점수가 오릅니다. | ✅ `ema_decay` | ★★★ |
| bf16 AMP, gradient clipping | 메모리를 줄이고 학습을 안정시킵니다. | ✅ | ★★★ |
| 검증 PESQ로 가중치 선택 | val 164개 전체의 PESQ로 best를 고릅니다. | ✅ | ★★★ |
| SWA / 체크포인트 평균 | 마지막 N개 체크포인트의 가중치를 평균합니다. | 🔲 | ★★ |
| **train+val 합쳐서 재학습** | 하이퍼파라미터를 고정하고, 검증에서 찾은 epoch 수만큼 전체 데이터로 다시 학습합니다. 데이터가 13% 늘어납니다. | ✅ `data.train_splits` | ⚠️ 허용 여부 조교 확인 필요 |
| 여러 seed 학습 | 같은 설정을 seed만 바꿔 학습해서 분산을 확인하고 앙상블에 씁니다. | ✅ (`--set seed=`) | ★★ |

- SWA — P. Izmailov et al., *"Averaging Weights Leads to Wider Optima and Better Generalization"*, UAI 2018.
- AdamW — I. Loshchilov, F. Hutter, *"Decoupled Weight Decay Regularization"*, ICLR 2019.
- Cosine 학습률 — I. Loshchilov, F. Hutter, *"SGDR: Stochastic Gradient Descent with Warm Restarts"*, ICLR 2017.

---

## 5. 추론·후처리

추론은 학습을 다시 하지 않아도 바로 시험해 볼 수 있습니다. 바꿀 때마다 `scripts/submission_dry_run.sh`로 val PESQ를 확인하세요.

| 방법 | 설명 | 상태 | 우선순위 |
| :--- | :--- | :---: | :---: |
| **앙상블** | 여러 모델·seed의 출력 파형을 평균합니다. | ✅ `--ckpt a.pt b.pt` | ★★★ |
| **Perceptual Contrast Stretching (PCS)** | 지각적으로 중요한 대역의 대비를 키우는 후처리입니다. 학습 목표에 적용하거나 출력에 적용합니다. SEMamba는 PCS로 VB PESQ를 3.55에서 3.69로 올렸습니다. | 🔲 | ★★ |
| 원음 섞기 (residual mixing) | `y = ŷ + α·noisy`처럼 noisy를 조금 섞습니다. 과도한 억제로 생긴 음성 왜곡이 줄어서 PESQ가 오를 때가 있습니다. | ❌ 실험함: α=0.05에서 −0.13 ([experiments.md](experiments.md)) | – |
| 시간 이동 TTA | 입력을 조금씩 이동시켜 추론하고, 결과를 되돌려 평균합니다(Demucs의 shift trick). | 🔲 | ★ |

- PCS — R. Chao et al., *"Perceptual Contrast Stretching on Target Feature for Speech Enhancement"*, Interspeech 2022.
- Shift trick — A. Défossez et al., *"Music Source Separation in the Waveform Domain"*, 2019.

---

## 6. 사전학습 모델·외부 데이터 (✅ 허용, 출처 기록 필수)

[notice.md](notice.md) 1절: 외부 데이터·공개 코드·사전학습 가중치 모두 **허용**됩니다. 단, 데이터셋 출처·사용 범위(분할·폴드)·학습/검증 활용 방식, 코드·가중치의 출처·버전·적용 방식을 기록해야 합니다.
히든 테스트에는 **train/val에 없는 잡음**이 들어 있으므로, 외부 잡음으로 다양성을 늘리는 것이 특히 유망합니다.

> ⚠️ **Validation 데이터를 학습에 쓰는 것은 별개 문제**입니다. notice는 "Train으로 학습, Validation으로 비교"라고만 적고 있으므로 조교에게 먼저 확인하세요.

| 방법 | 설명 |
| :--- | :--- |
| VB로 사전학습된 MP-SENet·CMGAN 파인튜닝 | 공식 저장소에서 VB 체크포인트를 받아 우리 데이터로 이어서 학습합니다. 처음부터 학습하는 것보다 훨씬 빠르게 높은 점수에 도달합니다. |
| 외부 잡음·음성 데이터 추가 | DNS Challenge의 잡음과 clean 음성을 동적 합성에 추가합니다. |
| 자기지도학습(SSL) 특징 | WavLM 같은 사전학습 음성 모델의 특징을 입력에 함께 사용합니다. |

추론 중에는 다운로드가 금지되어 있으므로, 사전학습 가중치를 쓰더라도 **최종 가중치 파일 하나에 모두 담아서** 제출해야 합니다.

- VoiceBank-DEMAND — C. Valentini-Botinhao et al., *"Investigating RNN-based Speech Enhancement Methods for Noise-Robust Text-to-Speech"*, SSW 2016.
- DNS Challenge — C. K. A. Reddy et al., *"The INTERSPEECH 2020 Deep Noise Suppression Challenge"*, Interspeech 2020.
- WavLM — S. Chen et al., *"WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing"*, IEEE JSTSP 2022.

---

## 7. 추천 진행 순서

| 단계 | 할 일 | 장비 | 기대 효과 |
| :--- | :--- | :--- | :--- |
| 1 | 기준 CNN으로 첫 제출 (`weights/best.pt`) | – | 제출 흐름 확인 |
| 2 | CRN + 동적 합성 학습 → `mix_prob`, 손실 가중치 비교 | 4060 Ti | 1.69 → 2점대 목표 |
| 3 | 잡음 종류·SNR별 결과(`evaluate.py`)를 보고 약한 조건 보강 | 4060 Ti | |
| 4 | MP-SENet(또는 CMGAN) 구현 + Metric 판별기 | 5090 | 가장 큰 향상 예상 |
| 5 | 원음 섞기·PCS 후처리 실험 | 아무거나 | +α |
| 6 | 여러 seed 앙상블 + train+val 재학습 → 최종 제출 | 5090 | +α |

## 주의할 점
- **val 과적합**: 검증 화자가 5명뿐입니다. val 점수 차이가 0.01~0.02 정도라면 우연일 수 있으니, seed를 바꿔 다시 확인하세요.
- **PESQ의 특성**: PESQ-WB는 잡음이 남는 것보다 **음성이 왜곡되는 것**에 더 큰 감점을 줍니다. 잡음을 과하게 지워서 말소리가 뭉개지면 오히려 점수가 떨어지므로, 스펙트로그램과 청취로 함께 확인하세요.
- **실험 기록**: 제출마다 AI 활용 내역서에 "이전 제출 대비 방법론의 변화"를 써야 하니, `runs/*/config.yaml`과 val 점수를 표로 남겨 두세요.

> 논문의 학회명과 연도는 기억에 의존해 적었습니다. 인용하거나 보고서에 쓸 때는 제목으로 검색해서 확인하세요.
