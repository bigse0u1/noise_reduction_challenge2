"""ESC-50 환경음을 학습 잡음 폴더로 정리합니다.

ESC-50 (Piczak 2015, github.com/karoldvl/ESC-50, CC BY-NC 3.0): 50종 × 40개 5초 클립(44.1 kHz).
- 클립마다 앞뒤 무음(|x| < 1e-4)을 잘라내고 16 kHz로 바꾼 뒤, 같은 (종류, fold) 클립 8개를 이어 붙여 파일 하나로 만듭니다
  → 50종 × 5 fold = 250개. (클립 2,000개를 그대로 넣으면 잡음을 '파일 단위'로 고르는 학습 코드에서
  ESC-50 비중이 63%가 되어 babble 등 기존 잡음 비중이 크게 줄어들기 때문)
- 학습 잡음으로만 씁니다(검증셋에는 쓰지 않음).

  python -I scripts/external/make_esc50_noise.py --src external/downloads/esc50/ESC-50-master --out external/esc50_train
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly


def trim(x, th=1e-4):
    idx = np.flatnonzero(np.abs(x) > th)
    return x[idx[0]: idx[-1] + 1] if idx.size else x[:0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    meta = pd.read_csv(args.src / "meta" / "esc50.csv")
    args.out.mkdir(parents=True, exist_ok=True)
    total = 0.0
    for (cat, fold), g in meta.groupby(["category", "fold"]):
        parts = []
        for f in sorted(g.filename):
            x, sr = sf.read(str(args.src / "audio" / f), dtype="float32", always_2d=True)
            x = trim(x.mean(1))
            if x.size < 0.2 * sr:
                continue
            parts.append(resample_poly(x, 160, sr // 100).astype(np.float32))
        if not parts:
            continue
        y = np.concatenate(parts)
        y = y / max(np.abs(y).max(), 1e-8) * 0.9
        sf.write(str(args.out / f"{cat}_f{fold}.wav"), y, 16000, subtype="PCM_16")
        total += y.size / 16000
    print(f"{len(list(args.out.glob('*.wav')))}개, 총 {total / 3600:.2f}시간 → {args.out}")


if __name__ == "__main__":
    main()
