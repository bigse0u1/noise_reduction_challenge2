"""후처리 실험: 복원 음성에 noisy 원음을 조금 섞기 (residual mixing).

  python scripts/sweep_mix.py --ckpt weights/best.pt [--alphas 0 0.05 0.1 0.15 0.2]

출력 = (1 − α)·복원 + α·noisy. 과하게 지워져 말소리가 뭉개진 부분을 되살려 PESQ가 오를 수 있습니다.
여러 가중치를 주면 파형 평균 앙상블에 적용합니다. 검증셋 PESQ-WB·SNR 평균을 α별로 출력합니다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.audio import pesq_wb_batch, snr_db  # noqa: E402
from src.checkpoint import load_model  # noqa: E402
from src.data import PairedSpeech  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", nargs="+", required=True)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.0, 0.05, 0.1, 0.15, 0.2, 0.3])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    data = PairedSpeech(".", "validation")
    noisy, clean = data.waveforms[:, 0], data.waveforms[:, 1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = [load_model(c, device)[0] for c in args.ckpt]
    enhanced = np.empty_like(noisy)
    with torch.inference_mode():
        for s in range(0, len(noisy), 8):
            batch = torch.from_numpy(noisy[s:s + 8]).to(device)
            enhanced[s:s + 8] = torch.stack([m.enhance(batch) for m in models]).mean(0).cpu().numpy()

    print("alpha | PESQ-WB | SNR(dB)")
    for a in args.alphas:
        out = np.clip((1 - a) * enhanced + a * noisy, -1, 1)
        pesq = np.nanmean(pesq_wb_batch(clean, out, args.workers))
        snr = np.mean([snr_db(c, o) for c, o in zip(clean, out)])
        print(f"{a:5.2f} | {pesq:.4f} | {snr:.2f}", flush=True)


if __name__ == "__main__":
    main()
