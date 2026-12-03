#!/usr/bin/env bash
# 제출 리허설: 검증 noisy를 input/에 복사 → infer.py → 출력 검사 → PESQ 평가.
# 조교가 실행하는 흐름과 똑같이 input/ → output/ 을 거쳐 점수를 확인합니다.
#   bash scripts/submission_dry_run.sh [가중치 경로...]   (기본: infer.py의 제출 가중치)
set -euo pipefail
cd "$(dirname "$0")/.."

DRY=dry_run
rm -rf "$DRY"
mkdir -p "$DRY/input"
cp validation/noisy/*.wav "$DRY/input/"

python infer.py --input "$DRY/input" --output "$DRY/output" ${1:+--ckpt "$@"}   # 비율 지정은 infer.py --ens-weights
python evaluate.py --enhanced-dir "$DRY/output" --out "$DRY/eval"
