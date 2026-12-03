"""검증셋 평가 (PESQ-WB, SNR) + 잡음 종류·SNR별 요약.

예시
  python evaluate.py --ckpt runs/xxx/best.pt                 # 가중치로 직접 추론해 평가
  python evaluate.py --ckpt weights/a.pt weights/b.pt        # 앙상블 평가 (같은 비율)
  python evaluate.py --ckpt weights/a.pt weights/b.pt --ens-weights 0.7 0.3   # 가중 앙상블
  python evaluate.py --enhanced-dir output                   # 이미 만든 출력 폴더 평가 (제출 리허설)

결과: <--out>/per_file.csv, by_category.csv, by_snr.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from src.audio import pesq_wb_batch, read_wav, snr_db
from src.checkpoint import load_model
from src.data import PairedSpeech
from infer import ensemble_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ckpt", nargs="+")
    source.add_argument("--enhanced-dir", type=Path, help="noisy 파일명과 같은 이름의 복원 WAV가 있는 폴더")
    parser.add_argument("--ens-weights", nargs="+", type=float, help="앙상블 비율 (infer.py와 같음)")
    parser.add_argument("--root", default=".", type=Path)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--out", type=Path, help="결과 폴더 (기본: 가중치 옆 eval_<split>/ 또는 <enhanced-dir>_eval/)")
    parser.add_argument("--workers", type=int, default=8, help="PESQ 병렬 프로세스 수")
    args = parser.parse_args()

    data = PairedSpeech(args.root, args.split)
    manifest = data.manifest
    noisy_all, clean_all = data.waveforms[:, 0], data.waveforms[:, 1]

    if args.ckpt:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        models = [load_model(c, device)[0] for c in args.ckpt]
        ens = ensemble_weights(args.ckpt, args.ens_weights).to(device)
        enhanced = np.empty_like(noisy_all)
        # 파일 하나씩 처리: 공식 MP-SENet은 배치 안 샘플끼리 섞여 계산되므로 배치 추론하면 점수가 달라집니다 (infer.py와 같음)
        with torch.inference_mode():
            for i in tqdm(range(len(noisy_all)), desc="추론"):
                wave = torch.from_numpy(noisy_all[i:i + 1]).to(device)
                outs = torch.stack([m.enhance(wave)[0] for m in models])
                enhanced[i] = (outs * ens[:, None]).sum(0).clamp(-1, 1).cpu().numpy()
        out_dir = args.out or Path(args.ckpt[0]).parent / f"eval_{args.split}"
    else:
        enhanced = np.stack([read_wav(args.enhanced_dir / Path(p).name) for p in manifest.noisy_path])
        out_dir = args.out or args.enhanced_dir.with_name(args.enhanced_dir.name + "_eval")

    print("PESQ 계산 중...")
    input_pesq = pesq_wb_batch(clean_all, noisy_all, args.workers)
    output_pesq = pesq_wb_batch(clean_all, enhanced, args.workers)
    detail = pd.DataFrame({
        "segment_id": manifest.segment_id, "noise_category": manifest.noise_category,
        "noise_difficulty": manifest.noise_difficulty, "target_snr_db": manifest.target_snr_db,
        "input_pesq_wb": input_pesq, "output_pesq_wb": output_pesq, "delta_pesq_wb": output_pesq - input_pesq,
        "input_snr_db": [snr_db(c, n) for c, n in zip(clean_all, noisy_all)],
        "output_snr_db": [snr_db(c, e) for c, e in zip(clean_all, enhanced)],
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    detail.to_csv(out_dir / "per_file.csv", index=False, encoding="utf-8-sig")
    cols = ["input_pesq_wb", "output_pesq_wb", "delta_pesq_wb", "output_snr_db"]
    by_cat = detail.groupby("noise_category")[cols].mean().assign(n=detail.noise_category.value_counts())
    by_cat = by_cat.sort_values("output_pesq_wb")
    by_snr = detail.groupby("target_snr_db")[cols].mean()
    by_cat.to_csv(out_dir / "by_category.csv", encoding="utf-8-sig")
    by_snr.to_csv(out_dir / "by_snr.csv", encoding="utf-8-sig")

    pd.set_option("display.width", 120)
    print("\n[목표 SNR별]\n", by_snr.round(3))
    print("\n[잡음 종류별, 낮은 순]\n", by_cat.round(3))
    print(f"\n평균 PESQ-WB  입력 {np.nanmean(input_pesq):.4f} → 출력 {np.nanmean(output_pesq):.4f} "
          f"(+{np.nanmean(output_pesq - input_pesq):.4f}) | 실패 {int(np.isnan(output_pesq).sum())}개")
    print(f"평균 SNR      입력 {detail.input_snr_db.mean():.2f} → 출력 {detail.output_snr_db.mean():.2f} dB")
    print(f"저장: {out_dir}")


if __name__ == "__main__":
    main()
