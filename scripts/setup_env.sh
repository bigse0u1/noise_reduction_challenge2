#!/usr/bin/env bash
# Ubuntu 데스크탑 / RunPod 환경 설치.
#   bash scripts/setup_env.sh          # .venv 생성 후 설치
#   USE_SYSTEM=1 bash scripts/setup_env.sh   # RunPod PyTorch 템플릿처럼 torch가 이미 있으면 시스템 파이썬 사용
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "${USE_SYSTEM:-0}" != "1" ]]; then
  python3 -m venv .venv
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
python -m pip install -U pip

# torch: 이미 CUDA 빌드가 있으면 건너뜀. RTX 5090(Blackwell)은 CUDA 12.8 이상 빌드가 필요합니다.
if ! python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
fi

python -m pip install -r requirements.txt
# PESQ는 C 확장이라 numpy 헤더로 빌드합니다 (build-essential 필요: sudo apt install build-essential)
python -m pip install setuptools wheel Cython
python -m pip install --no-build-isolation pesq==0.0.4

python - <<'EOF'
import torch, pesq
print("torch", torch.__version__, "| CUDA", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
EOF
