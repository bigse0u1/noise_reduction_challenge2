# RunPod (RTX 5090) 사용법

## 1. Pod 만들기
- 템플릿: **PyTorch** (CUDA 12.8 이상, RTX 5090 Blackwell 지원 버전)
- **Network Volume**을 `/workspace`에 연결하세요. Pod를 지워도 데이터와 체크포인트가 남습니다.
- 디스크는 10–20GB면 충분합니다(데이터 약 270MB, 캐시 약 540MB).

## 2. 코드와 데이터 옮기기
```bash
# Pod 안에서: 코드
cd /workspace && git clone <저장소 URL> dlnr && cd dlnr
USE_SYSTEM=1 bash scripts/setup_env.sh      # 템플릿에 있는 torch를 그대로 사용

# 로컬(Ubuntu)에서: 데이터는 git에 없으므로 rsync로 전송 (RunPod 'Connect' 메뉴의 SSH 정보 사용)
rsync -avz -e "ssh -p <PORT> -i ~/.ssh/id_ed25519" train validation root@<IP>:/workspace/dlnr/
```

## 3. 학습 (SSH가 끊겨도 계속 돌도록 tmux 사용)
```bash
tmux new -s train
python train.py --config configs/crn_5090.yaml 2>&1 | tee train.log
# Ctrl-b d 로 빠져나오기, tmux attach -t train 으로 다시 붙기
nvidia-smi -l 5          # GPU 사용률 / 메모리 확인
```
- GPU 사용률이 낮으면 CPU 쪽(DataLoader, PESQ)이 병목이에요. `train.num_workers`, `train.pesq_workers`를 vCPU 수에 맞춰 늘리세요.
- 중단됐다면 `python train.py --resume runs/<실행폴더>/last.pt`로 이어서 학습하세요.

## 4. 결과 가져오기
```bash
# 로컬에서
rsync -avz -e "ssh -p <PORT>" root@<IP>:/workspace/dlnr/runs/<실행폴더> runs/
```
학습이 끝나면 **Pod를 Stop/Terminate** 하세요. 시간당 과금됩니다.

## 장비 나눠 쓰기
| 작업 | 장비 |
| :--- | :--- |
| 코드 디버깅, 작은 모델, 하이퍼파라미터 탐색 | 4060 Ti 8GB (`configs/crn_4060ti.yaml`) |
| 큰 모델 본 학습, 여러 seed, 앙상블 | RunPod 5090 (`configs/crn_5090.yaml`) |
