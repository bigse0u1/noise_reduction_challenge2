# 신호 및 시스템 2차 챌린지 - 딥러닝 음성 잡음 제거

| 항목 | 내용 |
| :--- | :--- |
| 조 / 팀명 | 15조 / 조교님짱 |
| 팀원 | 이태경, 김영은, 김윤수 |
| 제출 회차 | 1회차 |
| 제출 버전 | submission-1 |

16 kHz 모노 잡음 음성에서 배경 잡음을 줄이는 딥러닝 모델의 학습·추론 코드입니다.
평가 지표는 비공개 테스트셋의 **PESQ-WB 산술평균**입니다.

## 결과 요약

| 제출 | 모델 | 주요 설정 | Val PESQ-WB | 가중치 |
| :--- | :--- | :--- | ---: | :--- |
| 0 (기준) | 예제 MaskCNN | 노트북 기본 설정, epoch 89 | 1.692 | `weights/baseline_mask_cnn.pt` |
| 1 | **MP-SENet 경량판 2개 앙상블** (크기·위상 병렬 디코더, 1.0M × 2) | `configs/mpsenet_4060.yaml` 80 epoch 모델 + 같은 설정에 합성 잡음 15% 모델, 출력 파형 평균 | **2.882** | `weights/best.pt` + `weights/best_synth015.pt` |
| (미제출 후보) | CRN (복소 마스크, 2.2M) | `configs/crn_4060ti.yaml`, 동적 잡음 재합성, epoch 120 | 2.430 | `weights/crn_candidate.pt` |

검증 입력(noisy) 자체의 PESQ-WB는 1.395입니다.

---

## 1. 추론 (조교 실행용)

```bash
# 1) 환경 설치 (최초 1회)
bash scripts/setup_env.sh && source .venv/bin/activate

# 2) 테스트 WAV를 input/ 에 넣고 실행
python infer.py --input input --output output --ckpt weights/best.pt weights/best_synth015.pt
```

- 제출 모델은 MP-SENet 2개의 **앙상블**입니다. `--ckpt`를 생략해도 기본값으로 두 가중치를 함께 씁니다.

- `input/`의 모든 `.wav`를 처리해 `output/`에 **같은 파일명, 같은 표본 수, 16 kHz 모노, PCM 16-bit**로 저장합니다.
- 가중치 파일 하나에 모델 구조와 설정이 모두 들어 있어서, 추론할 때 config 파일이나 추가 다운로드가 필요 없습니다.
- 끝나면 출력 형식을 자동 검사합니다(누락·추가 WAV·길이·형식·NaN). `--clean-output`을 주면 `output/`에 남아 있던 WAV를 먼저 지웁니다.
- GPU가 없으면 CPU로 실행됩니다(`--device cpu`).
- 경로는 모두 저장소 루트 기준 상대 경로라서 **절대 경로를 고칠 필요가 없습니다.**

## 2. 환경

| 항목 | 버전 |
| :--- | :--- |
| Python | 3.10 – 3.12 권장 |
| PyTorch | 2.4 이상 (RTX 5090은 CUDA 12.8 이상 빌드) |
| 기타 | `requirements.txt`, `pesq==0.0.4` |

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
python train.py --config configs/mpsenet_4060.yaml --set train.epochs=80                          # 제출 1-a → weights/best.pt
python train.py --config configs/mpsenet_4060.yaml --set train.epochs=80 augment.synth_prob=0.15   # 제출 1-b → weights/best_synth015.pt
python train.py --config configs/crn_4060ti.yaml          # CRN 후보 (RTX 4060 Ti 8GB)
python train.py --config configs/crn_5090.yaml            # RTX 5090 32GB (RunPod)
python train.py --config configs/cnn_baseline.yaml        # 예제 CNN 재현

# 설정 덮어쓰기 / 이어서 학습
python train.py --config configs/crn_4060ti.yaml --set train.batch_size=8 augment.mix_prob=0.8
python train.py --resume runs/<실행폴더>/last.pt
```

학습 결과는 `runs/<이름>_<UTC시각>/`에 저장됩니다: `config.yaml`, `history.csv`, `best.pt`(검증 PESQ 최고, 추론용), `last.pt`(이어서 학습용), `summary.json`.
제출할 가중치는 `weights/`로 복사하고, 앙상블 구성은 `infer.py`의 `SUBMISSION_CKPTS`에 적습니다.

### 사용한 기법
- **동적 잡음 재합성**: 이 데이터는 `noisy = clean + noise`가 표본 단위로 정확히 성립합니다. 그래서 `noise = noisy − clean`으로 잡음만 분리한 뒤, 다른 clean 음성과 임의 SNR(−5~20 dB)로 다시 섞어 매 epoch 새로운 학습 쌍을 만듭니다(`augment.mix_prob`).
- 임의 구간 자르기, ±6 dB 레벨 변화
- **합성 유색 잡음** (`augment.synth_prob`, 제출 1-b): 재합성 잡음의 일부를 1/f^β 스펙트럼·대역별 이득·진폭 변조를 무작위로 준 합성 잡음으로 바꿔, 학습에 없는 잡음에 대비합니다. 잡음 6종을 학습에서 빼는 모의 실험에서 그 잡음들의 점수가 +0.23 올랐습니다.
- **앙상블**: 두 모델의 출력 파형을 평균합니다. 두 모델이 잘하는 잡음 종류가 달라 서로 보완됩니다(단독 2.859 / 2.843 → 앙상블 2.882).
- **MP-SENet 경량판** (`src/models/mpsenet.py`, 제출 1): 압축 크기·위상 스펙트럼을 입력받아 DenseNet 인코더 → 시간·주파수 축을 번갈아 보는 Conformer 4개 → **크기 마스크 디코더와 위상 디코더를 병렬로** 둡니다. 원 논문(Lu et al., 2023)보다 채널(48)·FFN 배수(2)를 줄였고, Metric 판별기는 쓰지 않습니다.
- **CRN** (`src/models/crn.py`, 비교용 후보): 2D Conv U-Net 인코더/디코더 + BiLSTM 병목 구조이고, 크기를 [0,1)로 제한한 복소 마스크를 출력해 위상도 보정합니다.
- 손실: 압축 크기 MSE + 압축 복소 MSE + 다중 해상도 STFT, MP-SENet은 여기에 위상 손실(순간 위상·군지연·순간 주파수의 anti-wrapping 손실)과 파형 L1을 더합니다 (`src/losses.py`, config의 `loss`)
- 학습 안정화: 추정 크기에 하한(1e-5)을 두고, 손실·기울기가 NaN/Inf인 스텝은 건너뜁니다.
- AdamW, cosine 학습률(warmup 포함), bf16 AMP, gradient clipping, **EMA 가중치**로 검증·저장
- 검증 164개 전체의 PESQ-WB를 매 epoch 병렬로 계산하고, 최고점의 가중치를 선택합니다.

## 5. 평가

```bash
python evaluate.py --ckpt runs/<실행폴더>/best.pt               # 검증셋 PESQ/SNR + 잡음 종류·SNR별 표
python evaluate.py --ckpt weights/a.pt weights/b.pt            # 앙상블
bash scripts/submission_dry_run.sh                             # input/→output/ 제출 리허설 + 채점 (기본: 제출 가중치)
```

## 6. 재현 정보 (제출마다 갱신)

| 항목 | 값 |
| :--- | :--- |
| seed | 42 |
| config | `configs/mpsenet_4060.yaml` + `--set train.epochs=80` (1-b는 `augment.synth_prob=0.15` 추가) |
| 학습 epoch / 선택 epoch | 1-a: 80 / 78, 1-b: 80 / 79 |
| 단독 Val PESQ-WB | 1-a: 2.8593, 1-b: 2.8433 |
| **앙상블 Val PESQ-WB** | **2.8824** (SNR 9.63 → 17.54 dB) |
| 학습 장비 / 시간 | RTX 4060 8GB / 모델당 약 3시간 15분 |
| 추론 시간 (앙상블) | GPU 164개 약 34초, CPU 파일당 약 1.5초 (483개 약 12분) |

## 7. 저장소 구조

```
configs/            학습 설정 (yaml)
src/audio.py        WAV 입출력, PESQ-WB(병렬), SNR
src/data.py         데이터 캐시, 동적 잡음 재합성 Dataset
src/losses.py       손실 함수 모음
src/models/         모델 (mask_cnn, crn, mpsenet) + 레지스트리
src/checkpoint.py   추론용 체크포인트 저장/불러오기
train.py            학습
evaluate.py         검증 평가
infer.py            제출용 추론 (input/ → output/)
scripts/            환경 설치, 기준 가중치 변환, 제출 리허설, 실험 큐(run_queue.py)·결과표(summarize_runs.py)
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
