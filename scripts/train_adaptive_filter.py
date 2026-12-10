"""시간별 적응형 필터 학습 (E46). train 음성만 사용하고 validation은 쓰지 않습니다.

  python scripts/train_adaptive_filter.py mix                # train 음성 1,296개에 새 잡음을 섞어 runs/adapt/noisy, meta.csv 생성
  python infer.py --input runs/adapt/noisy --output runs/adapt/est --no-band --no-tta
  python scripts/train_adaptive_filter.py train              # → runs/adapt/adaptive_filter.pt (CPU 24스레드 약 20분)

이득에 대칭 섭동(±σ)을 주어 실제 PESQ-WB를 재고, 점수가 오르는 방향으로 학습합니다(정책 기울기).
train 화자 35명 중 28명으로 학습, 7명으로 확인. 마지막 epoch을 사용합니다.
"""
import os
os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.adaptive_filter import GainNet, apply_gains, features  # noqa: E402
from src.audio import read_wav, write_wav  # noqa: E402
from src.postfilter import eq_weight  # noqa: E402

OUT, DATA = ROOT / "runs/adapt", []
NOISE = ["musan_split/train", "babble_train", "babble_ko_train", "esc50_train"]


def mix():
    from src.data import PairedSpeech, load_noise_dirs
    s = PairedSpeech(ROOT, "train"); w = s.waveforms; rng = np.random.default_rng(7)
    ext = [c.numpy() for c in load_noise_dirs([ROOT / "external" / d for d in NOISE], 3.0)]
    (OUT / "noisy").mkdir(parents=True, exist_ok=True); rows = []
    for i, r in enumerate(s.manifest.itertuples(index=False)):
        c = w[i, 1]
        for _ in range(30):   # 절반은 외부 학습용 잡음, 절반은 다른 train 파일의 잡음
            if rng.random() < .5:
                x = ext[rng.integers(len(ext))]; k = rng.integers(len(x) - 48000 + 1); n = x[k:k + 48000]
            else:
                j = rng.integers(len(w)); n = np.roll(w[j, 0] - w[j, 1], int(rng.integers(48000)))
            if (n ** 2).mean() > 1e-8:
                break
        snr = float(rng.choice([0, 5, 10, 15]))
        y = c + n * np.sqrt((c ** 2).mean() / ((n ** 2).mean() * 10 ** (snr / 10)))
        f = r.segment_id + ".wav"
        write_wav(OUT / "noisy" / f, (y * min(1, .99 / np.abs(y).max())).astype(np.float32))
        rows.append((r.segment_id.split("_")[0], r.clean_path, f, snr))
    pd.DataFrame(rows, columns=["spk", "clean_path", "file", "snr"]).to_csv(OUT / "meta.csv", index=False)


def score(a):
    from pesq import pesq
    c, y, _ = DATA[a[0]]
    try:
        return pesq(16000, c, apply_gains(y, a[1]), "wb")
    except Exception:
        return np.nan


def train(epochs=12, batch=32, pairs=6, sigma=1.5):
    torch.manual_seed(0); rng = np.random.default_rng(0); torch.set_num_threads(3)
    m = pd.read_csv(OUT / "meta.csv")
    for c, f in zip(m.clean_path, m.file):
        e, x = read_wav(OUT / "est" / f), read_wav(OUT / "noisy" / f)
        DATA.append((read_wav(ROOT / c), eq_weight(e), features(e, x)))
    hold = m.spk.isin(sorted(m.spk.unique())[::5]).to_numpy()
    tr, ho = np.flatnonzero(~hold), np.flatnonzero(hold)
    X = torch.tensor(np.stack([d[2] for d in DATA])); net = GainNet()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * (len(tr) // batch))
    with Pool(20) as p:
        def check():
            net.eval()
            with torch.no_grad():
                A = net(X[ho]).numpy()
            return np.nanmean(p.map(score, list(zip(ho, A)), chunksize=4))
        print("시작", round(check(), 4), flush=True)
        for ep in range(epochs):
            net.train(); perm = rng.permutation(tr)
            for b in range(len(tr) // batch):
                i = perm[b * batch:(b + 1) * batch]; mu = net(X[i]); M = mu.detach().numpy()
                E = rng.normal(size=(batch, pairs) + M.shape[1:])
                r = np.array(p.map(score, [(i[a], M[a] + s * sigma * E[a, k]) for a in range(batch) for k in range(pairs) for s in (1, -1)], chunksize=4))
                d = r.reshape(batch, pairs, 2); d = np.nan_to_num(d[..., 0] - d[..., 1]) / 2
                g = (d[..., None, None] * E).mean(1) / sigma
                loss = -(mu * torch.tensor(g, dtype=torch.float32)).sum((1, 2)).mean() * 10
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
            print(ep + 1, round(check(), 4), flush=True)
    torch.save({"net": net.state_dict()}, OUT / "adaptive_filter.pt")


if __name__ == "__main__":
    {"mix": mix, "train": train}[sys.argv[1]]()
