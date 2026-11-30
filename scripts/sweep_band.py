"""출력 대역 가중(1차 챌린지의 후처리)을 복원 결과 폴더에 적용해 PESQ-WB/SNR을 비교합니다.

  python scripts/sweep_band.py --enhanced dry_run/output [--split validation]

대역 [low, high] Hz 안은 0 dB, 바깥은 대역 경계로부터의 옥타브 거리 d에 따라
-atten·(1 - e^(-slope·d)) dB로 감쇠하는 영위상 필터입니다(1차 챌린지 denoise.py와 같은 식).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.audio import SAMPLE_RATE, pesq_wb_batch, read_wav, snr_db  # noqa: E402


def band_weight(y: np.ndarray, low: float, high: float, atten_db: float, slope: float = 2.0,
                sr: int = SAMPLE_RATE) -> np.ndarray:
    pad = min(2048, y.size - 1)
    padded = np.pad(y, pad, mode="reflect") if pad > 0 else y
    n = int(2 ** np.ceil(np.log2(padded.size)))
    log_f = np.log2(np.maximum(np.fft.rfftfreq(n, 1 / sr), 1.0))
    octaves = np.maximum(np.log2(low) - log_f, 0.0) + np.maximum(log_f - np.log2(high), 0.0)
    gain = 10 ** (-atten_db * (1 - np.exp(-slope * octaves)) / 20)
    return np.fft.irfft(np.fft.rfft(padded, n) * gain, n)[pad:pad + y.size].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enhanced", required=True)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--files", nargs="*", help="이 파일명만 평가 (예: 모의 unseen)")
    args = ap.parse_args()
    enh_dir = Path(args.enhanced)
    names = sorted(p.name for p in enh_dir.glob("*.wav"))
    if args.files:
        names = [n for n in names if n in set(args.files)]
    clean = np.stack([read_wav(ROOT / args.split / "clean" / n.replace("_noisy", "")) for n in names])
    enh = np.stack([read_wav(enh_dir / n) for n in names])
    noisy = np.stack([read_wav(ROOT / args.split / "noisy" / n) for n in names])

    def report(tag, est):
        p = pesq_wb_batch(clean, est).mean()
        s = np.mean([snr_db(c, e) for c, e in zip(clean, est)])
        print(f"{tag:32s} PESQ-WB {p:.4f}  SNR {s:6.2f} dB", flush=True)

    report("noisy", noisy)
    report("모델 출력 (가중 없음)", enh)
    for low, high in [(350, 600), (300, 1000), (250, 2000), (150, 3000), (100, 5000)]:
        for atten in [10, 20, 30]:
            report(f"band {low}-{high} Hz, -{atten} dB", np.stack([band_weight(e, low, high, atten) for e in enh]))


if __name__ == "__main__":
    main()
