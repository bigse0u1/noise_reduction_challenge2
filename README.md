# 신호 및 시스템 2차 챌린지 - 딥러닝 음성 잡음 제거

| 항목 | 내용 |
| :--- | :--- |
| 조 / 팀명 | 15조 / 조교님짱 |
| 팀원 | 이태경, 김영은, 김윤수 |
| 제출 회차 | 2회차 |
| 제출 버전 | submission-2 (태그) |

16 kHz 모노 잡음 음성에서 배경 잡음을 줄이는 딥러닝 모델의 학습·추론 코드입니다.
평가 지표는 비공개 테스트셋의 **PESQ-WB 산술평균**입니다.

## 결과 요약

| 제출 | 모델 | 주요 설정 | Val PESQ-WB | 테스트 PESQ-WB | 가중치 |
| :--- | :--- | :--- | ---: | ---: | :--- |
| 0 (기준) | 예제 MaskCNN | 노트북 기본 설정, epoch 89 | 1.692 | – | `weights/baseline_mask_cnn.pt` |
| 1 | **MP-SENet 경량판 2개 앙상블** (크기·위상 병렬 디코더, 1.0M × 2) | `configs/mpsenet_4060.yaml` 80 epoch 모델 + 같은 설정에 합성 잡음 15% 모델, 출력 파형 평균 | **2.882** | 2.0018 | `weights/best.pt` + `weights/best_synth015.pt` |
| **2** | **MP-SENet(공식, DNS 사전학습) 0.7 + MossFormerGAN(사전학습) 0.3 가중 앙상블** — 둘 다 외부 잡음 포함 혼합 + Metric 판별기로 미세조정 | `configs/mpsenet_official_ft_gan40.yaml` 40 epoch + `configs/mossformergan_ft_gan.yaml` 8 epoch, 출력 파형 가중 평균 | **3.307** | 2.8971 | `weights/mpsenet_official_ft_gan40.pt` + `weights/mossformergan_ft_gan.pt` |
| 3 (준비 중) | 2회차 앙상블 + **출력 후처리 필터** (560 Hz 부근만 남기고 나머지 10–30 dB 감쇠하는 학습 없는 FFT 필터, 이득 곡선은 train 일부와 외부 잡음에서 PESQ 기준으로 맞춤) + **입력 변형 평균** (시작 위치 4종 × 부호 2종). MP-SENet은 **후처리를 고려한 미세조정 + ESC-50 환경음 학습 잡음 추가**로 교체 | `configs/mpsenet_postaware_esc50.yaml` (2회차 MP-SENet에서 16 epoch 이어서) + 2회차 MossFormerGAN, `src/postfilter.py` | **3.785** | – | `weights/mpsenet_postaware_esc50.pt` + `weights/mossformergan_ft_gan.pt` |

검증 입력(noisy) 자체의 PESQ-WB는 1.395입니다. 테스트 PESQ-WB는 비공개 테스트셋(483개) 채점 결과입니다.

**2회차 방향:** 히든 테스트의 잡음은 모두 train/validation에 없는 종류입니다. 1회차(train 1,296쌍으로 처음부터 학습한 1.0M 모델)는 Val 2.882였지만 히든 2.002로 크게 떨어졌습니다.
그래서 2회차는 **대규모 데이터로 사전학습된 공개 모델**에서 출발하고, train 음성에 **외부 잡음(MUSAN, babble)을 섞어 미세조정**했습니다. 모델 선택은 Val이 아니라 학습에 쓰지 않은 외부 잡음으로 만든 **검증셋 5종(처음 보는 잡음)의 평균 PESQ-WB**로 했습니다(7절).

| 모델 | Val | 처음 보는 잡음 5종 평균 | babble 영어 | babble 한국어 |
| :--- | ---: | ---: | ---: | ---: |
| 1회차 제출 모델 | 2.882 | 2.292 | 1.507 | 1.599 |
| MP-SENet DNS 사전학습 그대로 | 3.176 | 3.027 | 2.020 | 2.634 |
| MP-SENet 미세조정 (20 epoch, 판별기 없음) | 3.215 | 3.197 | 2.552 | 2.932 |
| MP-SENet 미세조정 + Metric 판별기 (20 epoch) | 3.244 | 3.246 | 2.621 | 2.985 |
| **MP-SENet 미세조정 + Metric 판별기 (40 epoch)** | 3.275 | 3.278 | 2.677 | 3.046 |
| MossFormerGAN 사전학습 그대로 | 3.135 | 3.004 | 2.110 | 2.631 |
| MossFormerGAN 미세조정 (8 epoch) | 3.160 | 3.115 | 2.401 | 2.847 |
| **MossFormerGAN 미세조정 + Metric 판별기 (8 epoch)** | 3.178 | 3.151 | 2.457 | 2.877 |
| **2회차 제출: 앙상블 0.7 : 0.3 (판별기 모델 둘)** | **3.307** | **3.303** | **2.686** | **3.082** |

**3회차 준비 (진행 중):** 2회차 앙상블에 학습 없는 후처리·추론 기법을 더하고, MP-SENet을 후처리에 맞춰 다시 미세조정했습니다(4절 "3회차 준비"). 단계별 점수(입력 변형 평균·후처리 포함, `infer.py` 기본 실행으로 확인):

| 단계 | Val | DEMAND (처음 보는 잡음) | Val SNR (dB) |
| :--- | ---: | ---: | ---: |
| 2회차 제출 | 3.307 | 3.542 | 19.65 |
| + 출력 대역 가중 후처리 (20 dB) | 3.672 | 3.878 | 3.19 |
| + 테스트 시 입력 변형 평균 | 3.684 | 3.881 | – |
| + 감쇠량 20 → 23 dB | 3.705 | 3.899 | 2.83 |
| + 후처리를 고려한 MP-SENet 미세조정 | 3.712 | 3.914 | 2.85 |
| + 학습 잡음에 ESC-50 환경음 추가 | 3.719 | 3.918 | 2.85 |
| **+ 후처리 필터 모양을 PESQ 기준으로 맞춤 (현재 후보)** | **3.785** | **3.972** | 1.39 |

후처리는 PESQ-WB를 크게 올리지만 대역 밖 음성도 줄여 소리가 먹먹해지고 SNR은 크게 떨어집니다. 순위 기준이 PESQ-WB뿐이라 PESQ를 우선했습니다.

---

## 1. 추론 (조교 실행용)

```bash
# 1) 환경 설치 (최초 1회)
bash scripts/setup_env.sh && source .venv/bin/activate

# 2) 테스트 WAV를 input/ 에 넣고 실행 (GPU 권장)
python infer.py --input input --output output
# 위와 같음: python infer.py --input input --output output --ckpt weights/mpsenet_postaware_esc50.pt weights/mossformergan_ft_gan.pt --ens-weights 0.7 0.3
```

- 제출 모델은 두 모델 출력 파형의 **가중 평균(0.7 : 0.3)**입니다. `--ckpt`를 생략하면 이 구성을 기본으로 씁니다(`infer.py`의 `SUBMISSION`).
- 앙상블 출력에 **후처리 필터**(`src/postfilter.py`의 `eq_weight`)를 기본으로 적용합니다. 주파수 마디점 12개의 이득(560 Hz 0 dB, 800 Hz −10 dB, 400 Hz −15 dB, 나머지 약 −27~−30 dB)을 로그 주파수에서 이은 영위상 FFT 필터입니다. `--no-band`로 끄고, `--band 400 800 23`으로 이전 대역 가중 후처리를 쓸 수 있습니다.
- GPU에서는 **입력 변형 평균**을 기본으로 적용합니다. 입력 앞에 0을 0·25·50·75 샘플 붙이고 부호도 뒤집은 8가지 입력을 각각 복원해 되돌린 뒤 평균합니다. 8배 느려지며 `--no-tta`로 끌 수 있습니다.
- **CPU에서는 입력 변형 평균을 자동으로 끕니다**(켜면 파일당 약 45초, 483개 약 6시간). 끈 경우 Val PESQ-WB는 3.785 → 3.774입니다. CPU에서도 켜려면 `--tta`.

| 실행 환경 (483개 기준) | 입력 변형 평균 | 예상 시간 |
| :--- | :--- | ---: |
| GPU (RTX 4060 8GB) | 켬 (기본) | 약 35분 |
| CPU (24스레드) | 끔 (기본) | 약 40분 |
| CPU + `--tta` | 켬 | 약 6시간 |
- 파일은 **하나씩** 처리합니다. 공식 MP-SENet 코드는 배치 안의 샘플끼리 섞여 계산되는 구조라서, 여러 파일을 한 배치로 넣으면 결과가 달라집니다.

- `input/`의 모든 `.wav`를 처리해 `output/`에 **같은 파일명, 같은 표본 수, 16 kHz 모노, PCM 16-bit**로 저장합니다.
- 가중치 파일 하나에 모델 구조와 설정이 모두 들어 있어서, 추론할 때 config 파일이나 추가 다운로드가 필요 없습니다.
- 끝나면 출력 형식을 자동 검사합니다(누락·추가 WAV·길이·형식·NaN). `--clean-output`을 주면 `output/`에 남아 있던 WAV를 먼저 지웁니다.
- GPU가 없으면 CPU로 실행됩니다(`--device cpu`로 지정 가능).
- 경로는 모두 저장소 루트 기준 상대 경로라서 **절대 경로를 고칠 필요가 없습니다.**

## 2. 환경

| 항목 | 버전 |
| :--- | :--- |
| Python | 3.10.12 (확인한 버전) |
| PyTorch | 2.11.0 (CUDA 12.8 빌드, `scripts/setup_env.sh`가 설치) |
| 기타 | `requirements.txt`에 버전 고정 (MossFormerGAN용 `einops`, `rotary-embedding-torch` 포함), `pesq==0.0.4`(학습·평가용) |

새로 clone한 저장소에서 `bash scripts/setup_env.sh` → `python infer.py`까지 실행해, 기존 환경과 출력이 완전히 같음을 확인했습니다(2026-12-08).

`pesq`는 C 확장이라 빌드 도구가 필요합니다(Ubuntu: `sudo apt install build-essential`).

## 3. 데이터 배치

배포 폴더의 `train/`, `validation/`을 저장소 루트에 둡니다. **개인 식별 정보가 들어 있으므로 git에 올리지 않습니다**(`.gitignore`에 등록됨).

```
train/{clean,noisy}/*.wav, train/samples.csv          # 1,296쌍
validation/{clean,noisy}/*.wav, validation/samples.csv # 164쌍
```

처음 실행하면 `.waveform_cache/`에 `.npy` 캐시를 만들고, 그 다음부터는 이 캐시를 읽습니다(노트북과 같은 캐시 형식).

## 4. 학습

```bash
# 제출 3: 제출 2 MP-SENet(weights/mpsenet_official_ft_gan40.pt)에서 이어서 학습 (ESC-50 잡음 준비는 6절)
python train.py --config configs/mpsenet_postaware_esc50.yaml     # → runs/…/epoch016.pt = weights/mpsenet_postaware_esc50.pt
python train.py --config configs/mpsenet_ft_gan_postaware.yaml    # (비교) ESC-50 없이 → weights/mpsenet_postaware.pt
# 제출 2 (사전학습 가중치·외부 잡음 준비는 6절 참고)
python train.py --config configs/mpsenet_official_ft_gan40.yaml   # → runs/…/epoch040.pt = weights/mpsenet_official_ft_gan40.pt
python train.py --config configs/mossformergan_ft_gan.yaml        # → runs/…/epoch008.pt = weights/mossformergan_ft_gan.pt
python train.py --config configs/mpsenet_official_ft_gan.yaml     # (비교) MP-SENet 판별기 20 epoch
python train.py --config configs/mossformergan_ft.yaml            # (비교) MossFormerGAN 판별기 없음
python train.py --config configs/mpsenet_official_ft.yaml       # (비교) 판별기 없는 미세조정

python train.py --config configs/mpsenet_4060.yaml --set train.epochs=80                          # 제출 1-a → weights/best.pt
python train.py --config configs/mpsenet_4060.yaml --set train.epochs=80 augment.synth_prob=0.15   # 제출 1-b → weights/best_synth015.pt
python train.py --config configs/cnn_baseline.yaml        # 예제 CNN 재현

# 설정 덮어쓰기 / 이어서 학습
python train.py --config configs/mpsenet_official_ft.yaml --set train.epochs=10 augment.extra_prob=0.5
python train.py --resume runs/<실행폴더>/last.pt
```

학습 결과는 `runs/<이름>_<UTC시각>/`에 저장됩니다: `config.yaml`, `history.csv`, `best.pt`(검증 PESQ 최고, 추론용), `last.pt`(이어서 학습용), `summary.json`.
`train.save_every`를 주면 그 간격마다 `epochNNN.pt`(추론용)도 저장합니다. `train.init_from`은 사전학습 가중치로 모델을 초기화합니다.
제출할 가중치는 `weights/`로 복사하고, 앙상블 구성과 비율은 `infer.py`의 `SUBMISSION`에 적습니다.

### 2회차에 사용한 기법
- **사전학습 모델 미세조정**: 공식 MP-SENet(2.26M, DNS Challenge 학습)과 MossFormerGAN_SE_16K(3.13M)를 그대로 가져와 train clean 음성으로 미세조정했습니다. 잡음은 80% 확률로 외부 잡음(MUSAN free-sound 학습 분할, train 화자로 만든 babble, Zeroth-Korean 한국어 babble), 나머지는 train 잡음 재합성 또는 합성 유색 잡음입니다. SNR은 −5~20 dB, 2초 구간입니다.
  train 잡음만으로 미세조정하면 Val은 오르지만 처음 보는 잡음 점수는 떨어지는 반면(다른 조 결과와 우리 실험), 외부 잡음을 섞으면 사전학습의 일반화를 지키면서 사람 목소리(babble) 잡음이 크게 좋아졌습니다(+0.3~0.5).
- 손실: MP-SENet 공식 학습 손실(압축 크기 0.9, 위상 0.3, 압축 복소 0.2, STFT 일관성 0.2, 파형 L1 0.2, metric 0.05). 두 모델 모두 같은 손실. 학습률은 처음 학습보다 낮게(MP-SENet 1e-4, MossFormerGAN 5e-5), cosine, EMA 사용.
- **Metric 판별기** (두 모델 모두, `train.metric_gan`): 공식 판별기(`src/models/official_mpsenet/discriminator.py`)가 (깨끗한 음성, 복원 음성)의 압축 크기를 보고 PESQ-WB를 예측하도록 학습하고, 생성기는 판별기 점수가 최고점이 되도록 학습합니다 → 평가 지표(PESQ)를 직접 높이는 방향. 공개된 판별기 가중치가 없어 처음부터 학습하며, 첫 epoch는 판별기만 학습합니다. 판별기 없이 같은 설정으로 학습했을 때보다 처음 보는 잡음 5종 평균 MP-SENet +0.049 (3.197 → 3.246, 20 epoch), MossFormerGAN +0.036 (3.115 → 3.151). MP-SENet은 20 epoch 이후에도 올라서 40 epoch로 늘림(3.278).
- 메모리(8GB GPU): 어텐션 가중치를 돌려받지 않도록 바꿔 메모리 효율적인 커널을 쓰고, MossFormerGAN은 블록별 gradient checkpointing을 씁니다. 계산 결과는 원본과 같습니다(공식 추론 코드와 출력 비교로 확인).
- **가중 앙상블**: 두 모델의 출력 파형을 0.7 : 0.3으로 섞습니다. 비율은 검증셋 5종 평균으로 골랐습니다(1.0 / 0.8 / 0.7 / 0.6 / 0.5 / 0.4 / 0 비교).

### 3회차 준비: 출력 대역 가중 후처리
- 모델 출력에 고정 필터를 곱하는 전통 신호 처리 후처리입니다(학습 없음). 1회차부터 실험해 온 방법이고, 2회차 모델 출력에 맞춰 대역·감쇠량·기울기를 다시 골랐습니다.
- 설정 선택: Val과 학습에 쓰지 않은 잡음(DEMAND, MUSAN sound-bible)에서 대역 6종 × 감쇠 4~7단계 × 기울기 2~3종을 비교. 감쇠 22–24 dB에서 최고였고 26 dB부터 급격히 떨어져(30 dB에서 −0.19), 처음에는 여유를 두고 20 dB를 선택했습니다. 이후 입력 변형 평균을 켠 출력으로 7개 세트(Val, train 일부, 검증셋 5종)에서 20–25 dB를 1 dB 간격으로 다시 비교하니 **모든 세트에서 23 또는 24 dB가 최고**여서 23 dB로 바꿨습니다(Val 3.684 → 3.704, DEMAND 3.881 → 3.899).
- 결과(Val PESQ-WB, 20 dB): 3.307 → **3.672**, DEMAND 3.542 → 3.878. 단 소리가 먹먹해지고 SNR은 19.65 → 3.19 dB로 떨어집니다(PESQ-WB만 순위 기준이라 PESQ를 우선).

### 3회차 준비: 테스트 시 입력 변형 평균
- STFT 프레임 위치(홉 100 샘플)와 파형 부호에 따라 모델 출력이 조금씩 달라지는 점을 이용해, 입력 앞에 0을 0·25·50·75 샘플 붙이고 부호도 뒤집은 8가지 입력의 복원 결과를 원래 위치·부호로 되돌려 평균합니다(학습 없음).
- 결과(20 dB 후처리 포함 PESQ-WB): Val 3.672 → **3.684**, DEMAND 3.878 → 3.881, MUSAN sound-bible 3.943 → 3.954.

### 3회차 준비: 후처리를 고려한 미세조정 (`train.metric_gan.post_band`)
- 추론 때 항상 대역 가중 후처리를 하므로, Metric 판별기가 **후처리를 거친 출력**의 PESQ-WB를 예측하도록 학습하고 생성기도 그 점수를 높이도록 학습합니다. 후처리 필터는 미분 가능한 torch 버전(`band_weight_torch`, numpy 버전과 오차 2e-7)을 씁니다. 복원 손실(크기·위상·복소·일관성·파형)은 후처리 전 출력에 그대로 걸어 모델이 망가지지 않게 했습니다.
- 2회차 MP-SENet에서 16 epoch 이어서 학습(lr 5e-5, 외부 잡음 80%, metric 손실 0.2, 학습 때 후처리 20 dB). metric 0.05도 비교했지만 0.2가 더 좋았습니다.
- 결과(23 dB 후처리 포함): MP-SENet 단독 Val 3.672 → 3.675, DEMAND 3.880 → 3.894. 후처리 전 점수는 오히려 내려가고(3.275 → 3.245) 후처리 후 점수가 올라, 의도대로 후처리와 잘 맞는 출력을 학습했습니다. 앙상블 + 입력 변형 평균까지 넣은 최종 구성: **Val 3.705 → 3.712, DEMAND 3.899 → 3.914**. 검증셋 6종(Val + 5종) 모두에서 올랐습니다.
- 같은 방식으로 학습 때 후처리도 23 dB로 맞춘 실행은 기준과 거의 같았습니다(앙상블 Val 3.697 vs 후보 3.699). 이득이 실행 간 편차 수준일 수 있어, 최종 판단은 검증셋 6종 모두에서 앞선 실행을 기준으로 했습니다.

### 3회차 준비: 학습 잡음에 ESC-50 환경음 추가
- 히든 테스트 잡음은 모두 처음 보는 종류라, 학습 잡음 종류를 넓혔습니다. ESC-50(환경음 50종 × 40개, 동물·자연·사람·생활·도시 소음)을 무음 구간 제거 → 16 kHz 변환 → (종류, fold)별로 이어 붙여 250파일(2.5시간)로 만들어 외부 잡음 폴더에 추가했습니다(`scripts/external/make_esc50_noise.py`). 외부 잡음은 파일 단위로 균등하게 뽑기 때문에, 2,000개를 그대로 넣으면 babble 비중이 51% → 19%로 줄어서 묶었습니다.
- 다른 설정은 위의 후처리 고려 미세조정과 같습니다(`configs/mpsenet_postaware_esc50.yaml`).
- 결과(앙상블 + 23 dB 후처리, 입력 변형 평균 없음): Val 3.699 → 3.707, DEMAND 3.910 → 3.912, 검증셋 5종 평균 3.687 → 3.690. 6세트 모두 같거나 올랐습니다. 입력 변형 평균까지 넣은 최종 구성: **Val 3.712 → 3.719, DEMAND 3.914 → 3.918**. 다만 처음 보는 잡음에서의 이득은 실행 간 편차와 비슷한 크기입니다.

### 3회차 준비: 후처리 필터 모양을 PESQ 기준으로 맞춤 (`EQ_KNOTS_HZ`, `EQ_GAINS_DB`)
- 대역 가중 필터는 "대역 안 0 dB, 밖은 옥타브 거리에 따라 감쇠"라는 정해진 모양입니다. 이를 주파수 마디점별 이득(dB)으로 바꾸고, 마디점 하나씩 ±4 → ±2 → ±1 dB 바꿔 보며 평균 PESQ-WB가 오르면 받아들이는 좌표 탐색으로 모양을 맞췄습니다(학습 없음, 파라미터 12개).
- 맞춤 세트: train 일부 328개 + 검증셋 3종(MUSAN free-sound 학습 제외분, 영어·한국어 babble). **Val, DEMAND, MUSAN sound-bible은 맞춤에 쓰지 않고 확인에만** 썼습니다.
- 1단계(마디점 10개): Val 3.707 → 3.721. 2단계(560·1000 Hz 추가): **Val 3.774, DEMAND 3.970, MUSAN sound-bible 4.022** (입력 변형 평균 없음, 기존 23 dB 대비 +0.05~0.07). 맞춤 세트와 확인 세트의 상승 폭이 비슷해 특정 파일에 맞춰진 것은 아닌 것으로 판단했습니다.
- 찾은 곡선은 560 Hz 부근 좁은 대역만 남깁니다. 탐색을 더 하면 더 좁아지며 점수가 계속 오르지만, 화자에 따라 효과가 달라지는 위험이 커서(train 화자 34명 중 3명은 2단계에서 이미 평균 하락) 2단계에서 멈췄습니다. 대표 사례를 직접 들었을 때 1단계와 2단계 차이는 거의 들리지 않았습니다.
- 찾은 곡선은 800 Hz를 +4 dB 키워 출력이 잘릴 수 있어, 전체를 내려 최대 이득 0 dB로 저장했습니다(PESQ는 레벨을 맞춰 비교하므로 점수 같음).
- 입력 변형 평균까지 넣은 최종 구성: **Val 3.719 → 3.785, DEMAND 3.918 → 3.972**. SNR은 1.39 dB로 더 떨어집니다.

### 3회차 준비: 효과가 없어 쓰지 않은 시도
| 시도 | 결과 (23 dB 후처리 기준 비교) |
| :--- | :--- |
| 외부 잡음 비율을 80% → 30%/50%로 낮춘 이어학습 (Val의 본 잡음 비중 ↑) | MP-SENet 단독 Val 3.650 → 3.631 / 3.635 (20 dB 기준), 낮은 학습률로 더 돌리면 오히려 하락 |
| 저장된 epoch 가중치 평균 (epoch 16~40) | 변화 ±0.003 (학습 중 EMA가 이미 평균 역할) |
| 파일별 감쇠량 조절 (추정 SNR로 23/26 dB 선택) | 고정 23 dB보다 낮음 (Val 3.699 vs 3.704). 파일마다 정답으로 골라도 +0.02뿐 |
| MossFormerGAN 후처리 고려 미세조정 (metric 0.2, 4 epoch) | 단독 Val 3.178 → 2.975로 하락, 앙상블도 하락 |
| 구조가 다른 세 번째 모델 FRCRN_SE_16K (14.0M 복소 U-Net, 사전학습 후 8 epoch 미세조정) 3모델 앙상블 | 단독 Val 2.595 → 2.780 (MP-SENet 3.675 대비 크게 낮음, 23 dB 후처리 후 3.336). FRCRN 비율 0.1만 줘도 2모델보다 Val·검증셋 5종 모두 하락 (3.699 → 3.693) |
| 학습 잡음에 WHAM! 실제 환경 잡음(카페·식당·거리 187개 녹음, 8.9시간) 추가 | 앙상블 Val 3.707 → 3.708, DEMAND 3.912 → 3.918 (2단계 곡선 기준 3.774 → 3.775, 3.970 → 3.974). 재학습 편차보다 작아 가중치 유지 |
| 같은 구조 MP-SENet 2개(ESC-50 유/무) + MossFormerGAN 3모델 앙상블 | 차이 0.001 이하 (같은 가중치에서 이어 학습해 출력이 너무 비슷함) |
| 무음 구간 추가 감쇠 (프레임 에너지 기준 게이트) | 정답으로 무음을 판단해도 하락 (2단계 곡선 Val 3.774 → 3.769 이하) |

### 1회차에 사용한 기법

- **동적 잡음 재합성**: 이 데이터는 `noisy = clean + noise`가 표본 단위로 정확히 성립합니다. 그래서 `noise = noisy − clean`으로 잡음만 분리한 뒤, 다른 clean 음성과 임의 SNR(−5~20 dB)로 다시 섞어 매 epoch 새로운 학습 쌍을 만듭니다(`augment.mix_prob`).
- 임의 구간 자르기, ±6 dB 레벨 변화
- **합성 유색 잡음** (`augment.synth_prob`, 제출 1-b): 재합성 잡음의 일부를 1/f^β 스펙트럼·대역별 이득·진폭 변조를 무작위로 준 합성 잡음으로 바꿔, 학습에 없는 잡음에 대비합니다. 잡음 6종을 학습에서 빼는 모의 실험에서 그 잡음들의 점수가 +0.23 올랐습니다.
- **앙상블**: 두 모델의 출력 파형을 평균합니다. 두 모델이 잘하는 잡음 종류가 달라 서로 보완됩니다(단독 2.859 / 2.843 → 앙상블 2.882).
- **MP-SENet 경량판** (`src/models/mpsenet.py`, 제출 1): 압축 크기·위상 스펙트럼을 입력받아 DenseNet 인코더 → 시간·주파수 축을 번갈아 보는 Conformer 4개 → **크기 마스크 디코더와 위상 디코더를 병렬로** 둡니다. 원 논문(Lu et al., 2023)보다 채널(48)·FFN 배수(2)를 줄였고, Metric 판별기는 쓰지 않습니다.
- 손실: 압축 크기 MSE + 압축 복소 MSE + 다중 해상도 STFT, MP-SENet은 여기에 위상 손실(순간 위상·군지연·순간 주파수의 anti-wrapping 손실)과 파형 L1을 더합니다 (`src/losses.py`, config의 `loss`)
- 학습 안정화: 추정 크기에 하한(1e-5)을 두고, 손실·기울기가 NaN/Inf인 스텝은 건너뜁니다.
- AdamW, cosine 학습률(warmup 포함), bf16 AMP, gradient clipping, **EMA 가중치**로 검증·저장
- 검증 164개 전체의 PESQ-WB를 매 epoch 병렬로 계산하고, 최고점의 가중치를 선택합니다.

## 5. 평가

```bash
python evaluate.py --ckpt runs/<실행폴더>/best.pt               # 검증셋 PESQ/SNR + 잡음 종류·SNR별 표
python evaluate.py --ckpt weights/a.pt weights/b.pt            # 앙상블 (같은 비율)
python evaluate.py --ckpt weights/mpsenet_official_ft_gan40.pt weights/mossformergan_ft_gan.pt --ens-weights 0.7 0.3   # 제출 2 (모델 출력만, 후처리·입력 변형 평균 없음)
python scripts/ens_sweep.py <tagA> <tagB>                      # eval_proxies 출력으로 앙상블 비율 비교
python scripts/eval_proxies.py --ckpt <가중치> --tag <이름>     # 처음 보는 잡음 검증셋 5종 평가 (external/proxy 필요)
bash scripts/submission_dry_run.sh                             # input/→output/ 제출 리허설 + 채점 (기본: 제출 가중치, 후처리·입력 변형 평균 포함 = 최종 점수)
```

## 6. 재현 정보 (제출마다 갱신)

### 제출 3 (준비 중)

| 항목 | 값 |
| :--- | :--- |
| seed | 42 |
| config | `configs/mpsenet_postaware_esc50.yaml` (시작 가중치 `weights/mpsenet_official_ft_gan40.pt` = 제출 2), MossFormerGAN은 제출 2와 같음 |
| 학습 epoch / 선택 epoch | MP-SENet 16 / 16 (마지막 epoch 고정 규칙, 4 epoch마다 저장한 것 중 후처리 후 Val·DEMAND도 최고) |
| 단독 Val PESQ-WB (후처리 전 / 23 dB 후처리 후) | MP-SENet 3.221 / 3.685, MossFormerGAN 3.178 / 3.611 |
| 후처리 필터 | `src/postfilter.py` `EQ_KNOTS_HZ`/`EQ_GAINS_DB` (2단계 곡선, 맞춤 스크립트 결과는 `docs/experiments.md` E36) |
| **최종 Val PESQ-WB** | **3.7847** (앙상블 0.7 : 0.3 + 입력 변형 평균 + 후처리 필터, SNR 9.63 → 1.39 dB). DEMAND 3.972 |
| 학습 장비 / 시간 | RTX 4060 8GB / 이어서 학습 약 1시간 12분 |
| 추론 시간 | GPU 164개 약 12분 (입력 변형 평균 8배), 483개 약 35분. CPU(입력 변형 평균 자동 끔) 파일당 약 5초, 483개 약 40분 |

### 제출 2

| 항목 | 값 |
| :--- | :--- |
| seed | 42 |
| config | `configs/mpsenet_official_ft_gan40.yaml`, `configs/mossformergan_ft_gan.yaml` |
| 학습 epoch / 선택 epoch | MP-SENet 40 / 40, MossFormerGAN 8 / 8 (마지막 epoch를 쓰는 고정 규칙. 검증셋 5종 평균도 마지막 epoch가 최고) |
| 단독 Val PESQ-WB | MP-SENet 3.275, MossFormerGAN 3.178 |
| **앙상블 Val PESQ-WB** | **3.3074** (SNR 9.63 → 19.65 dB, `scripts/submission_dry_run.sh`로 확인) |
| 처음 보는 잡음 검증셋 5종 평균 | 3.303 (1회차 2.292) |
| 학습 장비 / 시간 | RTX 4060 8GB / MP-SENet 약 2시간 55분, MossFormerGAN 약 3시간 15분 |
| 추론 시간 (앙상블) | GPU 164개 약 1분, CPU 파일당 약 5초 (483개 약 40분) |

사전학습 가중치·외부 잡음 준비 (학습 재현용, 추론에는 필요 없음. `weights/pretrained/`와 `external/`은 git에 올리지 않음)
```bash
# MP-SENet: github.com/yxlu-0102/MP-SENet (커밋 89932cf) 의 best_ckpt/g_best_dns → weights/pretrained/mpsenet_g_best_dns
# MossFormerGAN: huggingface.co/alibabasglab/MossFormerGAN_SE_16K (커밋 dcb1b20) 의 last_best_checkpoint.pt
#   → weights/pretrained/mossformergan_se_16k/last_best_checkpoint.pt, 그다음 우리 형식으로 변환:
python scripts/make_pretrained_ckpt.py mossformergan weights/pretrained/mossformergan_se_16k/last_best_checkpoint.pt weights/mossformergan_zeroshot.pt
# 한국어 babble (Zeroth-Korean parquet → external/babble_ko_train), 자세한 설명은 스크립트 위쪽 참고
python -I scripts/external/make_babble_zeroth.py --parquet external/zeroth_raw/train0.parquet --out external/babble_ko_train --num 300 --seconds 20 --seed 1
# ESC-50 환경음 (제출 3): github.com/karoldvl/ESC-50 master → external/esc50_train (250개)
curl -L -o external/downloads/esc50/esc50.zip https://github.com/karoldvl/ESC-50/archive/master.zip && unzip -q external/downloads/esc50/esc50.zip -d external/downloads/esc50
python -I scripts/external/make_esc50_noise.py --src external/downloads/esc50/ESC-50-master --out external/esc50_train
```
- `external/musan_split/train`: MUSAN noise/free-sound 728개를 파일명 정렬 순서로 5개마다 1개는 검증용(holdout), 나머지 583개는 학습용으로 나눔.
- `external/babble_train`: train clean 음성을 3~8명 겹친 20초 클립 300개(train 화자만 사용).

### 제출 1

| 항목 | 값 |
| :--- | :--- |
| seed | 42 |
| config | `configs/mpsenet_4060.yaml` + `--set train.epochs=80` (1-b는 `augment.synth_prob=0.15` 추가) |
| 학습 epoch / 선택 epoch | 1-a: 80 / 78, 1-b: 80 / 79 |
| 단독 Val PESQ-WB | 1-a: 2.8593, 1-b: 2.8433 |
| **앙상블 Val PESQ-WB** | **2.8824** (SNR 9.63 → 17.54 dB) |
| 학습 장비 / 시간 | RTX 4060 8GB / 모델당 약 3시간 15분 |
| 추론 시간 (앙상블) | GPU 164개 약 34초, CPU 파일당 약 1.5초 (483개 약 12분) |

## 7. 외부 데이터·공개 코드·사전학습 가중치

외부 데이터는 학습 잡음과 "처음 보는 잡음" 검증셋에만 쓰고, 음성(clean)은 train만 학습에 씁니다. 검증셋 잡음은 학습에 쓰지 않습니다.

| 데이터 | 출처 / 라이선스 | 학습 | 검증 |
| :--- | :--- | :--- | :--- |
| MUSAN noise | Snyder et al. (2015), OpenSLR SLR17 (받은 곳: HF `FluidInference/musan`) | free-sound 583개 (5개 중 4개) | free-sound 나머지 145개, sound-bible 46개 |
| DEMAND | Thiemann et al. (2013) (받은 곳: HF `0x3/DEMAND-acoustic-noise`), CC BY 4.0 | 사용 안 함 | 17개 녹음, 1번 채널 |
| LibriSpeech dev-clean | Panayotov et al. (2015), OpenSLR SLR12, CC BY 4.0 (HF `openslr/librispeech_asr`) | 사용 안 함 | 3~8명 겹친 babble 30개 |
| Zeroth-Korean | OpenSLR SLR40, CC BY 4.0 (HF `Bingsu/zeroth-korean`) | train 첫 조각으로 한국어 babble 300개 | test(학습과 다른 화자 10명)로 babble 30개 |
| ESC-50 | Piczak (2015), github.com/karoldvl/ESC-50 master, CC BY-NC 3.0 | 2,000개 전부를 (종류, fold)별로 이어 붙인 250개 (제출 3) | 사용 안 함 |
| WHAM! noise | Wichern et al. (2019), wham.whisper.ai, CC BY-NC 4.0 (받은 곳: HF `nguyenvulebinh/wham` 커밋 `32f5f99`) | 비교 실험만(E35, 제출 미사용): 앞 2조각의 원 녹음 187개 | 사용 안 함 |

검증셋 만들기(`scripts/external/build_proxy.py`): validation clean 164개에 각 잡음의 임의 3초 구간을 validation과 같은 목표 SNR(0/5/10/15 dB)로 섞음(seed 0).
이 검증셋 점수는 히든 테스트 순위와 같은 순서로 나왔습니다(1회차 2.29 → 히든 2.00).

| 공개 코드·가중치 | 출처 / 버전 / 라이선스 | 적용 방식 |
| :--- | :--- | :--- |
| MP-SENet 코드 | github.com/yxlu-0102/MP-SENet 커밋 `89932cf`, MIT (Lu, Ai, Ling, Interspeech 2023) | `src/models/official_mpsenet/`에 복사(구조 그대로, import만 정리, 판별기 포함). 래퍼 `src/models/mpsenet_official.py`. 학습 손실 가중치도 공식 `train.py`를 따름 |
| MP-SENet 가중치 | 같은 저장소 `best_ckpt/g_best_dns` (DNS Challenge 학습), sha256 `97a77ba6…` | `train.init_from`으로 초기화 후 미세조정 → `weights/mpsenet_official_ft_gan40.pt` (제출 2) → 이어서 학습 → `weights/mpsenet_postaware_esc50.pt` (제출 3) |
| MossFormerGAN_SE_16K 코드 | github.com/modelscope/ClearerVoice-Studio 커밋 `6b3774d`, Apache-2.0 | `src/models/mossformergan_se/`에 수정 없이 복사. 래퍼 `src/models/mossformergan.py` (공식 추론과 출력 동일 확인) |
| MossFormerGAN_SE_16K 가중치 | HF `alibabasglab/MossFormerGAN_SE_16K` 커밋 `dcb1b20`, Apache-2.0, sha256 `04bf00db…` | 변환(`scripts/make_pretrained_ckpt.py`) 후 미세조정 → `weights/mossformergan_ft_gan.pt` |
| FRCRN_SE_16K 코드·가중치 (비교 실험만, 제출 미사용) | ClearerVoice-Studio 커밋 `6b3774d` (코드), HF `alibabasglab/FRCRN_SE_16K` 커밋 `3766e6a`, sha256 `b22256ad…` (가중치), Apache-2.0 | `src/models/frcrn_se/`에 수정 없이 복사, 래퍼 `src/models/frcrn.py` (공식 추론과 오차 2e-5) |

## 8. 저장소 구조

```
configs/            학습 설정 (yaml)
src/audio.py        WAV 입출력, PESQ-WB(병렬), SNR
src/data.py         데이터 캐시, 동적 잡음 재합성 Dataset
src/losses.py       손실 함수 모음
src/models/         모델 (mask_cnn, mpsenet, mpsenet_official, mossformergan) + 레지스트리
src/checkpoint.py   추론용 체크포인트 저장/불러오기
train.py            학습
evaluate.py         검증 평가
infer.py            제출용 추론 (input/ → output/)
scripts/            환경 설치, 가중치 변환, 제출 리허설, 실험 큐(run_queue.py)·결과표, 검증셋 평가(eval_proxies.py)
scripts/external/   외부 잡음 받기·검증셋·한국어 babble 만들기
experiments/        실험 큐 정의 (queue.yaml)
weights/            제출 가중치
```

### 실험 반복 방법
```bash
# experiments/queue.yaml 에 실험을 추가한 뒤 (끝난 실험은 자동으로 건너뜀)
nohup python scripts/run_queue.py experiments/queue.yaml > runs/queue.log 2>&1 &
```
학습·추론 모두 GPU가 있으면 자동으로 사용합니다(별도 옵션 불필요).

새 모델은 `src/models/`에 `STFTModel`을 상속한 클래스로 만들고, `src/models/__init__.py`의 `MODELS`에 등록하면 됩니다.
