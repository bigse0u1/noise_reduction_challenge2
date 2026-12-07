"""가중치(또는 앙상블)를 val과 '처음 보는 잡음' 검증셋들에서 한 번에 평가합니다.

  python scripts/eval_proxies.py --ckpt weights/best.pt weights/best_synth015.pt --tag sub1
  python scripts/eval_proxies.py --ckpt runs/mpsenet_ext05_*/best.pt --tag ext05 --band 350 600 30

히든 테스트는 잡음 원본이 train/val과 겹치지 않으므로, 모델 선택은 'unseen 평균'(검증셋 4개 평균)을 기준으로 합니다.
결과: runs/proxy_eval/<tag>.csv 와 화면 표. pesq는 모델 출력 그대로(infer.py --no-band), pesq_band는 대역 가중 후처리(기본: 제출 설정)를 적용한 점수입니다.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.postfilter import DEFAULT_BAND, band_weight  # noqa: E402
from src.audio import pesq_wb_batch, read_wav, snr_db  # noqa: E402

PROXIES = ["demand", "musan_sb", "musan_fs", "babble_ls", "babble_ko"]


def score(clean, est):
    return float(pesq_wb_batch(clean, est).mean()), float(np.mean([snr_db(c, e) for c, e in zip(clean, est)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--band", nargs=3, type=float, default=list(DEFAULT_BAND), metavar=("LOW", "HIGH", "ATTEN_DB"),
                    help="pesq_band에 쓸 후처리 설정 (기본: 제출 설정)")
    args = ap.parse_args()

    work = ROOT / "runs" / "proxy_eval" / args.tag
    sets = [("validation", ROOT, "validation")] + [(p, ROOT / "external" / "proxy", p) for p in PROXIES]
    rows = []
    for name, root, split in sets:
        manifest = pd.read_csv(root / split / "samples.csv", encoding="utf-8-sig")
        out_dir = work / name
        subprocess.run([sys.executable, "infer.py", "--input", str(root / split / "noisy"), "--output", str(out_dir),
                        "--clean-output", "--no-band", "--no-tta", "--ckpt", *args.ckpt], cwd=ROOT, check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        clean = np.stack([read_wav(root / p) for p in manifest.clean_path])
        noisy = np.stack([read_wav(root / p) for p in manifest.noisy_path])
        est = np.stack([read_wav(out_dir / Path(p).name) for p in manifest.noisy_path])
        row = {"set": name}
        row["input_pesq"], _ = score(clean, noisy)
        row["pesq"], row["snr"] = score(clean, est)
        if args.band:
            low, high, atten = args.band
            row["pesq_band"], row["snr_band"] = score(clean, np.stack([band_weight(e, low, high, atten) for e in est]))
        rows.append(row)
        print(f"{name:12s} " + "  ".join(f"{k} {v:.3f}" for k, v in row.items() if k != "set"), flush=True)

    df = pd.DataFrame(rows)
    unseen = df[df.set.isin(PROXIES)].mean(numeric_only=True)
    df = pd.concat([df, pd.DataFrame([{"set": "unseen_mean", **unseen.to_dict()}])], ignore_index=True)
    (ROOT / "runs" / "proxy_eval").mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(ROOT / "runs" / "proxy_eval" / f"{args.tag}.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
