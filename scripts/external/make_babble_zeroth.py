"""한국어 babble 잡음 만들기: Zeroth-Korean(CC BY 4.0) 음성을 여러 명 겹칩니다.

  python -I scripts/external/make_babble_zeroth.py --parquet external/zeroth_raw/train0.parquet \
      --out external/babble_ko_train --num 300 --seconds 20 --seed 1     # 학습용
  python -I scripts/external/make_babble_zeroth.py --parquet external/zeroth_raw/test.parquet \
      --out external/babble_ko_test --num 30 --seconds 30 --seed 2       # 검증셋용 (test 화자, 학습과 겹치지 않음)

원본: Hugging Face Bingsu/zeroth-korean (OpenSLR SLR40, 16 kHz). 클립마다 3~8명, 화자별 음량 ±3 dB.
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

SR = 16000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--num", type=int, default=300)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--talkers", type=int, nargs=2, default=(3, 8))
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    utts = []
    for f in args.parquet:
        for a in pq.read_table(f, columns=["audio"]).column("audio").to_pylist():
            x, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
            if sr == SR and x.ndim == 1 and np.mean(x ** 2) > 1e-7:
                utts.append(x)
    print(f"발화 {len(utts)}개")

    rng = np.random.default_rng(args.seed)
    n = int(args.seconds * SR)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(args.num):
        mix = np.zeros(n, np.float64)
        for _ in range(int(rng.integers(args.talkers[0], args.talkers[1] + 1))):
            track, pos = np.zeros(n, np.float64), int(rng.integers(0, SR))  # 화자마다 시작을 0~1초 어긋나게
            while pos < n:
                u = utts[int(rng.integers(len(utts)))]
                k = min(len(u), n - pos)
                track[pos:pos + k] = u[:k]
                pos += k + int(rng.integers(0, SR // 4))
            track /= np.sqrt(np.mean(track ** 2)) + 1e-8
            mix += track * 10 ** (rng.uniform(-3, 3) / 20)
        mix *= 0.5 / (np.abs(mix).max() + 1e-8)
        sf.write(out / f"babble_ko_{i:03d}.wav", mix.astype(np.float32), SR, subtype="PCM_16")
    print(f"저장: {out} ({args.num}개 × {args.seconds:.0f}초)")


if __name__ == "__main__":
    main()
