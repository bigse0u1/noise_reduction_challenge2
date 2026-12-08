# 신호 및 시스템 2차 챌린지 - 딥러닝 음성 잡음 제거

| 항목 | 내용 |
| :--- | :--- |
| 조 / 팀명 | 15조 / 조교님짱 |
| 팀원 | 이태경, 김영은, 김윤수 |
| 제출 회차 | 3회차 |
| 제출 버전 | submission-3 (태그) |

16 kHz 모노 잡음 음성에서 배경 잡음을 줄이는 딥러닝 모델의 학습·추론 코드입니다. 평가 지표는 비공개 테스트셋의 **PESQ-WB 산술평균**입니다.
회차별 기법 설명과 실험 결과는 [HISTORY.md](HISTORY.md)에 있습니다.

## 결과 요약

| 제출 | 모델 | Val PESQ-WB | Val SNR (dB) | 테스트 PESQ-WB | 가중치 |
| :--- | :--- | ---: | ---: | ---: | :--- |
| 0 (기준) | 예제 MaskCNN | 1.692 | 13.06 | – | `weights/baseline_mask_cnn.pt` |
| 1 | MP-SENet 경량판(1.0M) 2개 앙상블, train만으로 학습 | 2.882 | 17.54 | 2.0018 | `weights/best.pt` + `weights/best_synth015.pt` |
| 2 | 사전학습 MP-SENet 0.7 + MossFormerGAN 0.3, 외부 잡음 + Metric 판별기로 미세조정 | 3.307 | 19.65 | 2.8971 | `weights/mpsenet_official_ft_gan40.pt` + `weights/mossformergan_ft_gan.pt` |
| **3** | 2회차 앙상블(MP-SENet은 후처리 고려 + ESC-50 잡음으로 이어 학습) + 입력 변형 평균 + **출력 후처리 필터** | **3.785** | 1.39 | – | `weights/mpsenet_postaware_esc50.pt` + `weights/mossformergan_ft_gan.pt` |

검증 입력(noisy) 자체는 PESQ-WB 1.395, SNR 9.63 dB입니다. 테스트 PESQ-WB는 비공개 테스트셋(483개) 채점 결과입니다.

**3회차 구성과 선택 근거**
- **모델**: 2회차와 같은 두 모델의 출력 파형 가중 평균(0.7 : 0.3). MP-SENet만 교체했습니다. 2회차 가중치에서 16 epoch 이어 학습했고, 이때 판별기는 후처리를 거친 출력을 보도록 했고 학습 잡음에는 ESC-50을 더했습니다.
- **출력 후처리 필터** (학습 없음, `src/postfilter.py`): 560 Hz 부근만 남기고 나머지를 10–30 dB 줄이는 영위상 FFT 필터입니다. 마디점 12개의 이득을 train 일부와 외부 잡음 검증셋에서 PESQ-WB 기준으로 맞췄습니다.
- **선택 근거**: Val과, 학습·필터 맞춤에 쓰지 않은 처음 보는 잡음(DEMAND)에서 함께 오르는 변경만 채택했습니다. 2회차 3.307 → 3.785, DEMAND 3.542 → 3.972. 단계별 근거는 [HISTORY.md](HISTORY.md)에 있습니다.
- **대가**: 후처리는 PESQ-WB를 크게 올리지만 음성 고역도 줄여 소리가 먹먹해지고 SNR은 19.65 → 1.39 dB로 떨어집니다. 순위 기준이 PESQ-WB뿐이라 PESQ를 우선했습니다.

---

## 1. 추론 (조교 실행용)

```bash
# 1) 환경 설치 (최초 1회)
bash scripts/setup_env.sh && source .venv/bin/activate

# 2) 테스트 WAV를 input/ 에 넣고 실행 (GPU 권장)
python infer.py --input input --output output
```

- `input/`의 모든 `.wav`를 처리해 `output/`에 **같은 파일명, 같은 표본 수, 16 kHz 모노, PCM 16-bit**로 저장합니다. 끝나면 출력 형식(누락·추가 WAV·길이·형식·NaN)을 자동 검사합니다.
- 제출 가중치는 `weights/mpsenet_postaware_esc50.pt`(0.7)와 `weights/mossformergan_ft_gan.pt`(0.3)입니다(`infer.py`의 `SUBMISSION`). 가중치 파일에 모델 구조와 설정이 모두 들어 있어, config 파일이나 추가 다운로드가 필요 없습니다.
- 경로는 모두 저장소 루트 기준 상대 경로입니다. 파일은 하나씩 처리합니다(공식 MP-SENet 코드는 배치 안 샘플끼리 섞여 계산되는 구조).
- 기본 처리: 앙상블 → 입력 변형 평균(GPU에서만) → 출력 후처리 필터. 옵션은 다음과 같습니다.
  - `--no-band`: 후처리를 끕니다.
  - `--no-tta`: 입력 변형 평균을 끕니다.
  - `--tta`: CPU에서도 입력 변형 평균을 켭니다.
  - `--device cpu`: CPU로 실행합니다.
  - `--band 400 800 23`: 3회차 초기의 대역 가중 후처리로 바꿉니다.
  - `--clean-output`: `output/`에 남아 있던 WAV를 먼저 지웁니다.

| 실행 환경 (483개 기준) | 입력 변형 평균 | 예상 시간 | Val PESQ-WB |
| :--- | :--- | ---: | ---: |
| GPU (RTX 4060 8GB) | 켬 (기본) | 약 35분 | 3.785 |
| CPU (24스레드) | 끔 (기본) | 약 40분 | 3.774 |
| CPU + `--tta` | 켬 | 약 6시간 | 3.785 |

## 2. 환경

| 항목 | 버전 |
| :--- | :--- |
| Python | 3.10.12 (확인한 버전) |
| PyTorch | 2.11.0 (CUDA 12.8 빌드, `scripts/setup_env.sh`가 설치) |
| 기타 | `requirements.txt`에 버전 고정, `pesq==0.0.4`(학습·평가용, 빌드 도구 필요: `sudo apt install build-essential`) |

새로 clone한 저장소에서 `bash scripts/setup_env.sh` → `python infer.py`까지 실행해, 기존 환경과 출력이 완전히 같음을 확인했습니다(2026-12-08).

## 3. 데이터 배치

배포 폴더의 `train/`, `validation/`을 저장소 루트에 둡니다. **개인 식별 정보가 들어 있으므로 git에 올리지 않습니다**(`.gitignore`에 등록됨).

```
train/{clean,noisy}/*.wav, train/samples.csv          # 1,296쌍
validation/{clean,noisy}/*.wav, validation/samples.csv # 164쌍
```

## 4. 학습

```bash
# 제출 3 MP-SENet: 제출 2 가중치(weights/mpsenet_official_ft_gan40.pt)에서 이어서 학습
python train.py --config configs/mpsenet_postaware_esc50.yaml     # → runs/…/epoch016.pt = weights/mpsenet_postaware_esc50.pt
# 제출 2 (MossFormerGAN은 제출 3에서도 그대로 사용)
python train.py --config configs/mpsenet_official_ft_gan40.yaml   # → runs/…/epoch040.pt = weights/mpsenet_official_ft_gan40.pt
python train.py --config configs/mossformergan_ft_gan.yaml        # → runs/…/epoch008.pt = weights/mossformergan_ft_gan.pt
# 제출 1 / 예제 CNN
python train.py --config configs/mpsenet_4060.yaml --set train.epochs=80                          # → weights/best.pt
python train.py --config configs/mpsenet_4060.yaml --set train.epochs=80 augment.synth_prob=0.15   # → weights/best_synth015.pt
python train.py --config configs/cnn_baseline.yaml
# 출력 후처리 필터 곡선 맞춤 (학습 없음, 사용법은 스크립트 위쪽 설명)
python scripts/fit_postfilter.py --help
```

**주요 학습 설정 (제출 3 MP-SENet)**

| 항목 | 값 |
| :--- | :--- |
| 데이터 | train clean 음성만 사용. 잡음은 80% 확률로 외부 잡음(MUSAN free-sound 583개, train 화자 babble 300개, 한국어 babble 300개, ESC-50 250개), 나머지는 train 잡음 재합성·합성 유색 잡음. SNR −5~20 dB, 2초 구간 |
| 손실 | MP-SENet 공식 학습 손실: 압축 크기 0.9, 위상 0.3, 압축 복소 0.2, STFT 일관성 0.2, 파형 L1 0.2 + Metric 판별기 0.2 (판별기는 후처리 필터를 거친 출력의 PESQ-WB를 예측) |
| 최적화 | AdamW(0.8, 0.99), lr 5e-5 cosine, 배치 2, bf16, EMA 0.999, 16 epoch, seed 42 |
| 가중치 선택 | 마지막 epoch 고정 규칙(Val로 epoch를 고르지 않음). 4 epoch마다 저장한 것 중 Val·DEMAND도 마지막이 최고 |
| 장비 / 시간 | RTX 4060 8GB / 약 1시간 12분 |

학습 결과는 `runs/<이름>_<UTC시각>/`에 저장됩니다(`config.yaml`, `history.csv`, `epochNNN.pt`, `last.pt`, `summary.json`). `--set`으로 설정을 덮어쓰고, `--resume runs/<실행폴더>/last.pt`로 이어서 학습합니다.

## 5. 평가

```bash
bash scripts/submission_dry_run.sh                               # input/→output/ 제출 리허설 + 채점 (= 최종 점수)
python evaluate.py --enhanced-dir output                         # 이미 만든 출력 폴더 평가 (PESQ-WB, SNR, 잡음 종류·SNR별 표)
python evaluate.py --ckpt weights/a.pt weights/b.pt --ens-weights 0.7 0.3   # 가중치로 직접 평가 (모델 출력만)
python scripts/eval_proxies.py --ckpt <가중치> --tag <이름>       # 처음 보는 잡음 검증셋 5종 (external/proxy 필요)
```

**제출 3 Validation 결과** (164쌍, `infer.py` 기본 실행): PESQ-WB **3.7847**, SNR 1.39 dB.
- 목표 SNR별 PESQ-WB: 0 dB 3.30 · 5 dB 3.57 · 10 dB 3.81 · 15 dB 4.03.
- 처음 보는 잡음 DEMAND: 3.972.

## 6. 외부 데이터·공개 코드·사전학습 가중치

외부 데이터는 학습 잡음과 "처음 보는 잡음" 검증셋에만 쓰고, 음성(clean)은 train만 학습에 씁니다. 검증셋 잡음은 학습과 후처리 곡선 맞춤에 쓰지 않습니다(곡선 맞춤에 쓴 3종은 아래 표 참고).

| 데이터 | 출처 / 라이선스 | 학습 | 검증 |
| :--- | :--- | :--- | :--- |
| MUSAN noise | Snyder et al. (2015), OpenSLR SLR17 (받은 곳: HF `FluidInference/musan`) | free-sound 583개 (파일명 순서로 5개 중 4개) | free-sound 나머지 145개*, sound-bible 46개 |
| DEMAND | Thiemann et al. (2013) (받은 곳: HF `0x3/DEMAND-acoustic-noise`), CC BY 4.0 | 사용 안 함 | 17개 녹음, 1번 채널 |
| LibriSpeech dev-clean | Panayotov et al. (2015), OpenSLR SLR12, CC BY 4.0 (HF `openslr/librispeech_asr`) | 사용 안 함 | 3~8명 겹친 babble 30개* |
| Zeroth-Korean | OpenSLR SLR40, CC BY 4.0 (HF `Bingsu/zeroth-korean`) | train 첫 조각으로 한국어 babble 300개 | test(학습과 다른 화자 10명)로 babble 30개* |
| ESC-50 | Piczak (2015), github.com/karoldvl/ESC-50 master, CC BY-NC 3.0 | 2,000개 전부를 (종류, fold)별로 이어 붙인 250개 (제출 3) | 사용 안 함 |
| WHAM! noise | Wichern et al. (2019), wham.whisper.ai, CC BY-NC 4.0 (HF `nguyenvulebinh/wham` 커밋 `32f5f99`) | 비교 실험만(제출 미사용) | 사용 안 함 |

\* 후처리 곡선 맞춤에 사용(train 일부 328개와 함께). Val, DEMAND, MUSAN sound-bible은 확인에만 사용.
검증셋 만들기(`scripts/external/build_proxy.py`): validation clean 164개에 각 잡음의 임의 3초 구간을 validation과 같은 목표 SNR로 섞음(seed 0). `external/babble_train`은 train 화자 음성으로만 만든 babble입니다.

| 공개 코드·가중치 | 출처 / 버전 / 라이선스 | 적용 방식 |
| :--- | :--- | :--- |
| MP-SENet 코드 | github.com/yxlu-0102/MP-SENet 커밋 `89932cf`, MIT (Lu, Ai, Ling, Interspeech 2023) | `src/models/official_mpsenet/`에 복사(구조 그대로, 판별기 포함). 래퍼 `src/models/mpsenet_official.py` |
| MP-SENet 가중치 | 같은 저장소 `best_ckpt/g_best_dns` (DNS Challenge 학습), sha256 `97a77ba6…` | 초기화 후 미세조정 → 제출 2 → 이어서 학습 → 제출 3 |
| MossFormerGAN_SE_16K 코드 | github.com/modelscope/ClearerVoice-Studio 커밋 `6b3774d`, Apache-2.0 | `src/models/mossformergan_se/`에 수정 없이 복사. 래퍼 `src/models/mossformergan.py` |
| MossFormerGAN_SE_16K 가중치 | HF `alibabasglab/MossFormerGAN_SE_16K` 커밋 `dcb1b20`, Apache-2.0, sha256 `04bf00db…` | 변환 후 미세조정 → `weights/mossformergan_ft_gan.pt` |
| FRCRN_SE_16K 코드·가중치 (비교 실험만) | ClearerVoice-Studio 커밋 `6b3774d`, HF `alibabasglab/FRCRN_SE_16K` 커밋 `3766e6a`, Apache-2.0 | `src/models/frcrn_se/`에 수정 없이 복사, 래퍼 `src/models/frcrn.py` |

사전학습 가중치·외부 잡음 준비 (학습 재현용, 추론에는 필요 없음. `weights/pretrained/`와 `external/`은 git에 올리지 않음)
```bash
# MP-SENet: github.com/yxlu-0102/MP-SENet (커밋 89932cf) 의 best_ckpt/g_best_dns → weights/pretrained/mpsenet_g_best_dns
# MossFormerGAN: huggingface.co/alibabasglab/MossFormerGAN_SE_16K (커밋 dcb1b20) 의 last_best_checkpoint.pt → weights/pretrained/mossformergan_se_16k/
python scripts/make_pretrained_ckpt.py mossformergan weights/pretrained/mossformergan_se_16k/last_best_checkpoint.pt weights/mossformergan_zeroshot.pt
python -I scripts/external/make_babble_zeroth.py --parquet external/zeroth_raw/train0.parquet --out external/babble_ko_train --num 300 --seconds 20 --seed 1
curl -L -o external/downloads/esc50/esc50.zip https://github.com/karoldvl/ESC-50/archive/master.zip && unzip -q external/downloads/esc50/esc50.zip -d external/downloads/esc50
python -I scripts/external/make_esc50_noise.py --src external/downloads/esc50/ESC-50-master --out external/esc50_train
```

## 7. 저장소 구조

```
infer.py            제출용 추론 (input/ → output/)
train.py            학습
evaluate.py         검증 평가
configs/            학습 설정 (yaml)
src/models/         모델 (mask_cnn, mpsenet, mpsenet_official, mossformergan, frcrn) + 레지스트리
src/postfilter.py   출력 후처리 필터
src/audio.py, data.py, losses.py, checkpoint.py   입출력·PESQ, 데이터·잡음 재합성, 손실, 체크포인트
scripts/            환경 설치, 가중치 변환, 제출 리허설, 실험 큐, 검증셋 평가, 후처리 곡선 맞춤
scripts/external/   외부 잡음 받기·정리, 검증셋 만들기
experiments/        실험 큐 정의 (queue.yaml, 실행: python scripts/run_queue.py experiments/queue.yaml)
weights/            제출 가중치
HISTORY.md          회차별 기법과 실험 결과
```
