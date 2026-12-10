"""후처리 필터 모양(마디점 이득 곡선)을 PESQ-WB 기준으로 맞춥니다 (E36, 학습 없음, 좌표 탐색).

준비: 앙상블의 '후처리 전' 출력이 세트별 폴더에 있어야 합니다(입력 변형 평균 없음).
  - 검증셋: python scripts/eval_proxies.py --ckpt <MP-SENet> --tag A ; ... --ckpt <MossFormerGAN> --tag B
            → runs/proxy_eval/{A,B}/<세트>/ (이 스크립트가 0.7 : 0.3으로 섞음)
  - train 일부: python infer.py --input <train noisy 일부> --output <폴더> --no-band --no-tta  (+ 같은 파일의 samples.csv)

  # 1단계 (마디점 10개, 현재 대역 가중 곡선에서 시작)
  python scripts/fit_postfilter.py --a A --b B --train-csv train_sub.csv --train-out train_sub_out --steps 4 2 1
  # 3모델 앙상블 (E41): --a/--b 대신 --tags A B C --ws 0.5 0.2 0.3, train 일부는 infer.py --ens-weights 0.5 0.2 0.3 출력
  # 2단계 (560·1000 Hz 추가, 1단계 결과에서 시작)
  python scripts/fit_postfilter.py --a A --b B --train-csv train_sub.csv --train-out train_sub_out \
      --knots 62.5 125 250 400 560 800 1000 1250 2000 3150 5000 8000 --init-from-stage1 --steps 2 1

[주의] musan_fs·babble_ls·babble_ko는 validation 음성으로 만든 세트라 4회차부터는 scripts/fit_postfilter_es.py(train만)를 씁니다.
맞춤 세트: train 일부 + musan_fs + babble_ls + babble_ko. 확인 세트(맞춤에 안 씀): validation, demand, musan_sb.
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

FIT, TEST = ["train_sub", "musan_fs", "babble_ls", "babble_ko"], ["validation", "demand", "musan_sb"]
STAGE1_KNOTS = (62.5, 125, 250, 400, 800, 1250, 2000, 3150, 5000, 8000)
STAGE1_GAINS = (-22.9, -26.2, -23.1, -4.0, 0.0, -28.7, -25.4, -26.6, -24.9, -25.0)
N = 65536  # 3초(48,000) + 반사 패딩 4,096 → 2의 거듭제곱
LOGF = np.log2(np.maximum(np.fft.rfftfreq(N, 1 / 16000), 1.0))
DATA, KNOTS = {}, None


def load(args):
    for name in FIT + TEST:
        if name == "train_sub":
            m, base = pd.read_csv(args.train_csv, encoding="utf-8-sig"), ROOT
        elif name == "validation":
            m, base = pd.read_csv(ROOT / "validation/samples.csv", encoding="utf-8-sig"), ROOT
        else:
            m, base = pd.read_csv(ROOT / f"external/proxy/{name}/samples.csv", encoding="utf-8-sig"), ROOT / "external/proxy"
        items = []
        for cp, npth in zip(m.clean_path, m.noisy_path):
            f = Path(npth).name
            if name == "train_sub":
                y = read_wav(args.train_out / f)
            else:
                pe = ROOT / "runs/proxy_eval"
                y = sum(w * read_wav(pe / t / name / f) for t, w in zip(args.tags, args.ws))
            pad = min(2048, y.size - 1)
            items.append((read_wav(base / cp), np.fft.rfft(np.pad(y, pad, mode="reflect"), N), pad, y.size))
        DATA[name] = items


def job(a):
    name, i, g_db = a
    c, Y, pad, n = DATA[name][i]
    out = np.fft.irfft(Y * 10 ** (np.interp(LOGF, np.log2(KNOTS), g_db) / 20), N)[pad:pad + n].astype(np.float32)
    try:
        return pesq(16000, c, out, "wb")
    except Exception:
        return np.nan


def score(pool, g, sets):
    r = np.array(pool.map(job, [(s, i, g) for s in sets for i in range(len(DATA[s]))], chunksize=8))
    out, k = {}, 0
    for s in sets:
        out[s] = round(float(np.nanmean(r[k:k + len(DATA[s])])), 4); k += len(DATA[s])
    out["mean"] = round(float(np.mean([out[s] for s in sets])), 4)
    return out


def main():
    global KNOTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--a"); ap.add_argument("--b"); ap.add_argument("--wa", type=float, default=0.7)
    ap.add_argument("--tags", nargs="+", help="모델 3개 이상일 때: eval_proxies 태그들 (--a/--b 대신)")
    ap.add_argument("--ws", nargs="+", type=float, help="--tags와 같은 개수의 앙상블 비율")
    ap.add_argument("--train-csv", type=Path, required=True); ap.add_argument("--train-out", type=Path, required=True)
    ap.add_argument("--knots", nargs="+", type=float, default=list(STAGE1_KNOTS))
    ap.add_argument("--init-from-stage1", action="store_true", help="1단계 결과를 새 마디점에 보간해 시작 (기본: 400–800 Hz 23 dB 대역 곡선)")
    ap.add_argument("--init", nargs="+", type=float, help="시작 이득(dB), --knots와 같은 개수 (예: 2단계 결과에서 이어서)")
    ap.add_argument("--steps", nargs="+", type=float, default=[4, 2, 1])
    ap.add_argument("--workers", type=int, default=22)
    args = ap.parse_args()
    if not args.tags:
        if not (args.a and args.b):
            ap.error("--a/--b 또는 --tags/--ws가 필요합니다")
        args.tags, args.ws = [args.a, args.b], [args.wa, 1 - args.wa]
    if not args.ws or len(args.ws) != len(args.tags):
        ap.error("--ws는 --tags와 같은 개수여야 합니다")
    KNOTS = np.array(args.knots)
    k = np.log2(KNOTS)
    if args.init:
        g = np.array(args.init, dtype=float)
    elif args.init_from_stage1:
        g = np.round(np.interp(k, np.log2(STAGE1_KNOTS), STAGE1_GAINS), 1)
    else:
        g = -23.0 * (1 - np.exp(-2 * (np.maximum(np.log2(400) - k, 0) + np.maximum(k - np.log2(800), 0))))
    load(args)
    with Pool(args.workers) as pool:
        best = score(pool, g, FIT)["mean"]
        print("시작", np.round(g, 1).tolist(), "맞춤", best, "확인", score(pool, g, TEST), flush=True)
        for step in args.steps:
            improved = True
            while improved:
                improved = False
                for j in range(len(KNOTS)):
                    for d in (+step, -step):
                        cand = g.copy(); cand[j] += d
                        s = score(pool, cand, FIT)["mean"]
                        if s > best + 1e-4:
                            best, g, improved = s, cand, True
                            print(f"  ±{step}: {KNOTS[j]:g} Hz {d:+g} dB → 맞춤 {best:.4f}", flush=True)
                            break
            print(f"±{step} 끝: {np.round(g, 1).tolist()} 맞춤 {best:.4f} 확인 {score(pool, g, TEST)}", flush=True)
    print("최대 0 dB로 맞춘 곡선 (PESQ 같음):", np.round(g - g.max(), 1).tolist())


if __name__ == "__main__":
    main()
