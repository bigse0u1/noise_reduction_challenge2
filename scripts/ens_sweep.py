"""앙상블 비율 비교: eval_proxies.py가 저장한 출력 WAV를 비율별로 섞어 val·검증셋 점수를 냅니다.

  python scripts/ens_sweep.py oft_e020 mft_e008                    # 2개: A 비율 1, .8, .7, .6, .5, .4, 0
  python scripts/ens_sweep.py oft_e020 mft_e008 --weights 0.75 0.65
  python scripts/ens_sweep.py tagA tagB tagC                       # 3개: 0.1 간격 모든 비율 (unseen 상위 10개 출력)
  python scripts/ens_sweep.py oft_e020 mft_e008 --band             # 제출 후처리 적용 후 채점

먼저 각 모델을 eval_proxies.py --tag 로 평가해 runs/proxy_eval/<tag>/<세트>/ 에 출력이 있어야 합니다.
결과: runs/proxy_eval/ens_<A>__<B>[__<C>].csv (unseen = 검증셋 5종 평균)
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
from src.postfilter import DEFAULT_BAND, band_weight  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+", help="eval_proxies.py 태그 2개 또는 3개")
    ap.add_argument("--weights", nargs="+", type=float, default=[1.0, 0.8, 0.7, 0.6, 0.5, 0.4, 0.0],
                    help="(2개일 때) 모델 A 비율 목록 (B는 1-A)")
    ap.add_argument("--band", action="store_true", help="섞은 뒤 제출 후처리(대역 가중, 기본 설정)를 적용해 채점")
    args = ap.parse_args()
    if len(args.tags) == 2:
        combos = [(w, round(1 - w, 4)) for w in args.weights]
    elif len(args.tags) == 3:
        combos = [(a / 10, b / 10, (10 - a - b) / 10) for a in range(11) for b in range(11 - a)]
    else:
        raise SystemExit("태그는 2개 또는 3개")

    work = ROOT / "runs" / "proxy_eval"
    sets = [("validation", ROOT / "validation")] + [(p, ROOT / "external" / "proxy" / p) for p in PROXIES]
    rows = {c: {f"w_{'ABC'[i]}": w for i, w in enumerate(c)} for c in combos}
    for name, root in sets:
        manifest = pd.read_csv(root / "samples.csv", encoding="utf-8-sig")
        names = [Path(p).name for p in manifest.noisy_path]
        clean = np.stack([read_wav(root.parent / p) for p in manifest.clean_path])
        outs = [np.stack([read_wav(work / t / name / n) for n in names]) for t in args.tags]
        for c in combos:
            mix = sum(w * o for w, o in zip(c, outs))
            if args.band:
                mix = np.stack([band_weight(x, *DEFAULT_BAND) for x in mix])
            rows[c][name] = float(np.nanmean(pesq_wb_batch(clean, mix)))
        print(name, "완료", flush=True)

    df = pd.DataFrame(list(rows.values()))
    df["unseen"] = df[PROXIES].mean(axis=1)
    df.round(4).to_csv(work / ("ens_" + "__".join(args.tags) + ("_band" if args.band else "") + ".csv"), index=False)
    print("\n" + " + ".join(f"{t} ({'ABC'[i]})" for i, t in enumerate(args.tags)))
    if len(args.tags) == 3:
        df = df.sort_values("unseen", ascending=False).head(10)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
