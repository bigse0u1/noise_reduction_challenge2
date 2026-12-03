"""두 모델 앙상블 비율 비교: eval_proxies.py가 저장한 출력 WAV를 비율별로 섞어 val·검증셋 점수를 냅니다.

  python scripts/ens_sweep.py oft_e020 mft_e008                    # A 비율 1, .8, .7, .6, .5, .4, 0
  python scripts/ens_sweep.py oft_e020 mft_e008 --weights 0.75 0.65

먼저 각 모델을 eval_proxies.py --tag 로 평가해 runs/proxy_eval/<tag>/<세트>/ 에 출력이 있어야 합니다.
결과: runs/proxy_eval/ens_<A>__<B>.csv (unseen = 검증셋 5종 평균)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.eval_proxies import PROXIES  # noqa: E402
from src.audio import pesq_wb_batch, read_wav  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag_a")
    ap.add_argument("tag_b")
    ap.add_argument("--weights", nargs="+", type=float, default=[1.0, 0.8, 0.7, 0.6, 0.5, 0.4, 0.0],
                    help="모델 A 비율 목록 (B는 1-A)")
    args = ap.parse_args()

    work = ROOT / "runs" / "proxy_eval"
    sets = [("validation", ROOT / "validation")] + [(p, ROOT / "external" / "proxy" / p) for p in PROXIES]
    rows = {w: {"w_A": w} for w in args.weights}
    for name, root in sets:
        manifest = pd.read_csv(root / "samples.csv", encoding="utf-8-sig")
        names = [Path(p).name for p in manifest.noisy_path]
        clean = np.stack([read_wav(root.parent / p) for p in manifest.clean_path])
        a = np.stack([read_wav(work / args.tag_a / name / n) for n in names])
        b = np.stack([read_wav(work / args.tag_b / name / n) for n in names])
        for w in args.weights:
            rows[w][name] = float(np.nanmean(pesq_wb_batch(clean, w * a + (1 - w) * b)))
        print(name, {w: round(rows[w][name], 3) for w in args.weights}, flush=True)

    df = pd.DataFrame(list(rows.values()))
    df["unseen"] = df[PROXIES].mean(axis=1)
    df.round(4).to_csv(work / f"ens_{args.tag_a}__{args.tag_b}.csv", index=False)
    print(f"\n{args.tag_a} (A) + {args.tag_b} (B)")
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
