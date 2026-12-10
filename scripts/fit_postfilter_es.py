"""후처리 마디점 이득 곡선을 train만으로 맞춥니다 (E43, 진화 탐색, 마디점 20개).

  python scripts/fit_postfilter_es.py --csv runs/eqfit/train_sub.csv --est runs/eqfit/train_sub3
준비: --csv는 train/samples.csv의 일부(segment_id 순 정렬 후 4개마다 1개, 324개), --est는 그 noisy를
      infer.py --no-band --no-tta 로 복원한 폴더. 짝수 번째 162개로 맞추고 홀수 번째 162개로 확인합니다.
제출 곡선: seed 0의 30번째 세대 평균점 (확인 162개에서 가장 높음). validation은 사용하지 않습니다.
(E36의 scripts/fit_postfilter.py는 validation 음성으로 만든 검증셋이 맞춤에 섞여 있어 3회차까지만 사용)
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pesq import pesq  # noqa: E402
from src.audio import read_wav  # noqa: E402
from src.postfilter import eq_weight  # noqa: E402

KNOTS = np.array([62.5, 125, 250, 320, 400, 450, 500, 560, 630, 710, 800, 900, 1000, 1250, 1600, 2000, 3150, 4000, 5000, 8000])
START_K = np.array([62.5, 125, 250, 400, 560, 800, 1000, 1250, 2000, 3150, 5000, 8000])   # 3회차 곡선에서 시작
START_G = np.array([-26.9, -28.2, -28.1, -15.0, 0.0, -10.0, -30.3, -28.7, -29.4, -28.6, -26.9, -28.0])
DATA = []


def score(a):
    c, y = DATA[a[0]]
    z = eq_weight(y, tuple(KNOTS), tuple(a[1]))
    try:
        return pesq(16000, c, z / max(1, np.abs(z).max()), "wb")
    except Exception:
        return 1.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", required=True); ap.add_argument("--est", type=Path, required=True)
    ap.add_argument("--generations", type=int, default=70); args = ap.parse_args()
    m = pd.read_csv(args.csv, encoding="utf-8-sig")
    DATA = [(read_wav(ROOT / c), read_wav(args.est / Path(n).name)) for c, n in zip(m.clean_path, m.noisy_path)]
    rng, n = np.random.default_rng(0), len(KNOTS)
    fit, chk = list(range(0, len(DATA), 2)), list(range(1, len(DATA), 2))
    with Pool(21) as p:
        mean = lambda g, I: float(np.mean(p.map(score, [(i, g) for i in I], chunksize=4)))  # noqa: E731
        mu, C, sig, lam, top = np.interp(np.log2(KNOTS), np.log2(START_K), START_G), np.eye(n), 3.0, 20, 8
        w = np.log(top + .5) - np.log(np.arange(1, top + 1)); w /= w.sum()
        print("시작 맞춤", round(mean(mu, fit), 4), "확인", round(mean(mu, chk), 4), flush=True)
        for t in range(args.generations):
            X = mu + sig * (rng.normal(size=(lam, n)) @ np.linalg.cholesky(C + 1e-6 * np.eye(n)).T)
            X = np.maximum(X - X.max(1, keepdims=True), -60)
            f = np.array(p.map(score, [(i, g) for g in X for i in fit], chunksize=8)).reshape(lam, -1).mean(1)
            o = np.argsort(-f); E = (X[o[:top]] - mu) / sig; mu = w @ X[o[:top]]
            C = .8 * C + .2 * (E.T * w) @ E; C /= np.trace(C) / n; sig *= .965
            if t % 10 == 9:
                print(t + 1, "세대 | 평균점 확인", round(mean(mu, chk), 4), np.round(mu - mu.max(), 1).tolist(), flush=True)
