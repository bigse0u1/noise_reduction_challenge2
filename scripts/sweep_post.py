"""대역 가중 대신 쓸 수 있는 '먹먹하지 않은' 후처리 비교.

  python scripts/sweep_post.py --tag sub1      # runs/proxy_eval/<tag>/<set>/ 의 출력 사용 (eval_proxies.py 결과)

1) 마스크 강화: 모델이 줄인 비율 m = |E|/|Y| 를 STFT 칸마다 구해, E에 m^alpha 를 한 번 더 곱함
   (모델이 잡음이라고 본 칸만 더 줄고, 말소리 칸(m≈1)은 거의 그대로 → 음색 유지)
2) 잡음 게이트: 출력의 프레임 에너지가 파일 최댓값보다 thr dB 이상 낮은 프레임(쉼)을 depth dB 줄임
3) 대역 가중(비교용): 350–600 Hz, −30 dB
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.eval_proxies import PROXIES, score  # noqa: E402
from scripts.sweep_band import band_weight  # noqa: E402
from src.audio import read_wav  # noqa: E402

N_FFT, HOP = 512, 128
WIN = torch.hann_window(N_FFT)


def stft(x):
    return torch.stft(torch.from_numpy(x), N_FFT, HOP, window=WIN, return_complex=True)


def istft(z, n):
    return torch.istft(z, N_FFT, HOP, window=WIN, length=n).numpy().astype(np.float32)


def mask_sharpen(noisy, enh, alpha):
    Y, E = stft(noisy), stft(enh)
    m = (E.abs() / (Y.abs() + 1e-8)).clamp(0, 1)
    return istft(E * m ** alpha, len(enh))


def noise_gate(enh, thr_db, depth_db):
    E = stft(enh)
    e = 10 * torch.log10(E.abs().pow(2).sum(0) + 1e-10)
    quiet = (e < e.max() - thr_db).float()
    # 프레임 경계가 튀지 않도록 앞뒤 3프레임 평활
    quiet = torch.nn.functional.avg_pool1d(quiet[None, None], 7, 1, 3)[0, 0]
    gain = 1 - quiet * (1 - 10 ** (-depth_db / 20))
    return istft(E * gain, len(enh))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="sub1")
    args = ap.parse_args()
    work = ROOT / "runs" / "proxy_eval" / args.tag
    methods = {"없음": lambda n, e: e,
               "대역 350-600 -30dB": lambda n, e: band_weight(e, 350, 600, 30)}
    for a in (0.5, 1.0, 2.0):
        methods[f"마스크 강화 a={a}"] = (lambda a: lambda n, e: mask_sharpen(n, e, a))(a)
    for thr, depth in ((30, 10), (30, 20), (20, 20)):
        methods[f"게이트 {thr}dB/-{depth}dB"] = (lambda t, d: lambda n, e: noise_gate(e, t, d))(thr, depth)
    methods["마스크 a=1 + 게이트 30/-20"] = lambda n, e: noise_gate(mask_sharpen(n, e, 1.0), 30, 20)

    res = {}
    for name, root, split in [("validation", ROOT, "validation")] + [(p, ROOT / "external" / "proxy", p) for p in PROXIES]:
        m = pd.read_csv(root / split / "samples.csv", encoding="utf-8-sig")
        clean = np.stack([read_wav(root / p) for p in m.clean_path])
        noisy = np.stack([read_wav(root / p) for p in m.noisy_path])
        enh = np.stack([read_wav(work / name / Path(p).name) for p in m.noisy_path])
        for meth, f in methods.items():
            p, s = score(clean, np.stack([f(n, e) for n, e in zip(noisy, enh)]))
            res.setdefault(meth, {})[name] = (p, s)
        print("완료", name, flush=True)
    rows = []
    for meth, d in res.items():
        r = {"방법": meth, **{k: round(v[0], 3) for k, v in d.items()}}
        r["unseen평균"] = round(np.mean([d[p][0] for p in PROXIES]), 3)
        r["unseen SNR"] = round(np.mean([d[p][1] for p in PROXIES]), 2)
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
