"""'처음 보는 잡음' 검증셋 만들기: validation의 clean 164개에 외부 잡음을 섞습니다.

히든 테스트는 잡음 원본이 train/val과 겹치지 않으므로, 학습에 쓰지 않은 외부 잡음으로
val과 같은 목표 SNR(0/5/10/15 dB)의 noisy를 만들어 히든과 비슷한 조건에서 모델을 비교합니다.

  python scripts/external/build_proxy.py --name demand --noise-dir external/demand
  python scripts/external/build_proxy.py --name musan_sb --noise-dir external/musan/sound-bible

결과: external/proxy/<name>/{clean,noisy}/*.wav, samples.csv (validation과 같은 형식)
평가: python evaluate.py --root external/proxy --split <name> --enhanced-dir <출력 폴더>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.audio import SAMPLE_RATE, read_wav, write_wav  # noqa: E402
from src.data import load_noise_dirs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--noise-dir", required=True, nargs="+")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    val = pd.read_csv(ROOT / "validation" / "samples.csv", encoding="utf-8-sig")
    noise_paths = sorted(p for d in args.noise_dir for p in Path(d).rglob("*.wav"))
    noises = [c.numpy() for c in load_noise_dirs(args.noise_dir, min_seconds=3.0)]
    print(f"잡음 {len(noises)}개 (파일 {len(noise_paths)}개 중 3초 이상)")

    out = ROOT / "external" / "proxy" / args.name
    (out / "clean").mkdir(parents=True, exist_ok=True)
    (out / "noisy").mkdir(parents=True, exist_ok=True)
    rows = []
    for row in val.itertuples(index=False):
        clean = read_wav(ROOT / row.clean_path)
        n = len(clean)
        k = int(rng.integers(len(noises)))
        src = noises[k]
        start = int(rng.integers(0, len(src) - n + 1))
        noise = src[start:start + n].astype(np.float64)
        # 무음에 가까운 구간이면 다른 위치를 다시 뽑음
        for _ in range(20):
            if np.mean(noise ** 2) > 1e-8:
                break
            start = int(rng.integers(0, len(src) - n + 1))
            noise = src[start:start + n].astype(np.float64)
        snr = float(row.target_snr_db)
        scale = np.sqrt(np.mean(clean.astype(np.float64) ** 2) / (np.mean(noise ** 2) * 10 ** (snr / 10)))
        noisy = clean + scale * noise
        peak = np.abs(noisy).max()
        if peak > 0.99:  # 클리핑 방지: clean과 noisy를 같은 비율로 줄여 SNR 유지
            clean, noisy = clean * (0.99 / peak), noisy * (0.99 / peak)
        sid = row.segment_id
        write_wav(out / "clean" / f"{sid}.wav", clean.astype(np.float32))
        write_wav(out / "noisy" / f"{sid}_noisy.wav", noisy.astype(np.float32))
        rows.append({"segment_id": sid, "clean_path": f"{args.name}/clean/{sid}.wav",
                     "noisy_path": f"{args.name}/noisy/{sid}_noisy.wav", "sample_rate_hz": SAMPLE_RATE,
                     "num_samples": n, "noise_category": f"{args.name}_{k:03d}", "noise_collection": args.name,
                     "noise_code": k, "noise_difficulty": "unknown", "target_snr_db": snr, "split": args.name})
    pd.DataFrame(rows).to_csv(out / "samples.csv", index=False, encoding="utf-8-sig")
    print(f"저장: {out} ({len(rows)}개)")


if __name__ == "__main__":
    main()
