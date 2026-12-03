"""보고서용 스펙트로그램 비교 그림: Noisy · Clean · 모델별 복원을 같은 축·색 범위로 나란히 그립니다.

  python scripts/plot_compare.py --ckpt weights/baseline_mask_cnn.pt weights/best.pt --labels CNN MP-SENet
  python scripts/plot_compare.py --ckpt weights/best.pt --index 12 40      # 검증셋 행 번호 지정
  python scripts/plot_compare.py --ckpt weights/best.pt --worst 3           # 개선량이 가장 작은 3개

--index/--worst를 주지 않으면 잡음 종류마다 한 개씩(파일 수가 많은 순으로 --per-category개) 고릅니다.
그림은 runs/figures/ 에 저장됩니다 (학습 음성에서 나온 그림이므로 기본 경로는 git에 올라가지 않습니다).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.audio import SAMPLE_RATE, pesq_wb_batch, snr_db  # noqa: E402
from src.checkpoint import load_model  # noqa: E402
from src.data import PairedSpeech  # noqa: E402

def _use_korean_font() -> None:
    """설치된 한글 글꼴(나눔고딕·맑은 고딕·Noto CJK)을 찾아 등록합니다. 없으면 기본 글꼴을 씁니다."""
    from matplotlib import font_manager

    for path in font_manager.findSystemFonts():
        name = Path(path).name.lower()
        if any(k in name for k in ("nanumgothic", "malgun", "notosanscjk-regular", "notosanscjkkr-regular")):
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


_use_korean_font()


def log_spec(wave: np.ndarray, n_fft: int = 512, hop: int = 128) -> np.ndarray:
    spec = torch.stft(torch.from_numpy(wave), n_fft, hop, window=torch.hann_window(n_fft), return_complex=True)
    return 20 * np.log10(spec.abs().numpy() + 1e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--index", nargs="+", type=int)
    parser.add_argument("--worst", type=int, help="마지막 모델의 PESQ 개선량이 가장 작은 N개")
    parser.add_argument("--per-category", type=int, default=6, help="자동 선택 시 잡음 종류 수")
    parser.add_argument("--out", type=Path, default=Path("runs/figures"))
    args = parser.parse_args()
    labels = args.labels or [Path(c).stem for c in args.ckpt]

    data = PairedSpeech(".", "validation")
    man, noisy, clean = data.manifest, data.waveforms[:, 0], data.waveforms[:, 1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    outs = []
    for c in args.ckpt:
        model = load_model(c, device)[0]
        with torch.inference_mode():
            outs.append(np.concatenate([model.enhance(torch.from_numpy(noisy[s:s + 8]).to(device)).clamp(-1, 1)
                                        .cpu().numpy() for s in range(0, len(noisy), 8)]))

    if args.index:
        picks = args.index
    elif args.worst:
        delta = pesq_wb_batch(clean, outs[-1]) - pesq_wb_batch(clean, noisy)
        picks = list(np.argsort(delta)[:args.worst])
    else:
        top = man.noise_category.value_counts().index[:args.per_category]
        picks = [int(man.index[man.noise_category == cat][0]) for cat in top]

    args.out.mkdir(parents=True, exist_ok=True)
    for i in picks:
        waves = [("Noisy", noisy[i]), ("Clean", clean[i])] + [(lab, o[i]) for lab, o in zip(labels, outs)]
        scores = pesq_wb_batch(np.stack([clean[i]] * len(waves)), np.stack([w for _, w in waves]))
        specs = [log_spec(w) for _, w in waves]
        vmax = max(s.max() for s in specs)
        fig, axes = plt.subplots(len(waves), 1, figsize=(8, 2.1 * len(waves)), sharex=True)
        extent = [0, len(noisy[i]) / SAMPLE_RATE, 0, SAMPLE_RATE / 2000]
        for ax, (name, w), spec, sc in zip(axes, waves, specs, scores):
            im = ax.imshow(spec, origin="lower", aspect="auto", extent=extent, vmin=vmax - 80, vmax=vmax,
                           cmap="magma")
            title = name if name == "Clean" else f"{name} | PESQ-WB {sc:.2f} | SNR {snr_db(clean[i], w):.1f} dB"
            ax.set_title(title, fontsize=9, loc="left")
            ax.set_ylabel("kHz")
        axes[-1].set_xlabel("시간 (s)")
        fig.colorbar(im, ax=axes, label="dB", shrink=0.6)
        row = man.iloc[i]
        fig.suptitle(f"val #{i} | {row.noise_category} | 목표 SNR {row.target_snr_db:g} dB", fontsize=10)
        path = args.out / f"val{i:03d}_{row.noise_category}.png"
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"저장: {path}")


if __name__ == "__main__":
    main()
