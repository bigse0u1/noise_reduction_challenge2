"""최종 보고서용 표·그림 만들기 (Validation 기준).

runs/report/val_<이름>/ 에 각 제출본의 Validation 출력이 있어야 합니다. 예:
  python infer.py --input validation/noisy --output runs/report/val_sub2 --no-band --no-tta \
      --ckpt weights/mpsenet_official_ft_gan40.pt weights/mossformergan_ft_gan.pt --ens-weights 0.7 0.3
  python infer.py --input validation/noisy --output runs/report/val_sub3          # 현재 제출 구성
  python scripts/report_figures.py --out docs/final_report

결과: <out>/tables/*.csv·*.md (전체·잡음 종류별·SNR별·난이도별 PESQ-WB/SNR),
      <out>/figures/*.png (대표 사례 스펙트로그램, 잡음 종류별 막대그래프, 후처리 이득 곡선)
음성 파일은 만들지 않습니다(개인 식별 정보 보호: 그림과 수치만 저장).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.audio import pesq_wb_batch, read_wav, snr_db  # noqa: E402
from src.postfilter import DEFAULT_BAND, EQ_GAINS_DB, EQ_KNOTS_HZ, band_weight  # noqa: E402

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
SYSTEMS = [("baseline", "예제 CNN"), ("sub1", "1회차"), ("sub2", "2회차"), ("sub3", "3회차 후보")]


def spec_db(x, n_fft=512, hop=128):
    w = np.hanning(n_fft)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, n_fft // 2), n_fft)[::hop] * w
    return 20 * np.log10(np.abs(np.fft.rfft(frames, axis=1)).T + 1e-6)


def to_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [str(int(v)) if c == "개수" else f"{v:.3f}" if isinstance(v, float)
                                                      else str(v) for c, v in zip(cols, row)]) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "final_report")
    args = ap.parse_args()
    (args.out / "tables").mkdir(parents=True, exist_ok=True)
    (args.out / "figures").mkdir(parents=True, exist_ok=True)

    man = pd.read_csv(ROOT / "validation" / "samples.csv", encoding="utf-8-sig")
    clean = np.stack([read_wav(ROOT / p) for p in man.clean_path])
    noisy = np.stack([read_wav(ROOT / p) for p in man.noisy_path])
    outs = {"noisy": noisy}
    for key, _ in SYSTEMS:
        d = ROOT / "runs" / "report" / f"val_{key}"
        outs[key] = np.stack([read_wav(d / Path(p).name) for p in man.noisy_path])

    per = man[["segment_id", "noise_category", "noise_difficulty", "target_snr_db"]].copy()
    for key, y in outs.items():
        per[f"pesq_{key}"] = pesq_wb_batch(clean, y)
        per[f"snr_{key}"] = [snr_db(c, e) for c, e in zip(clean, y)]
    per.to_csv(args.out / "tables" / "per_file.csv", index=False)

    keys = ["noisy"] + [k for k, _ in SYSTEMS]
    names = {"noisy": "입력(noisy)", **dict(SYSTEMS)}
    overall = pd.DataFrame({"PESQ-WB": [per[f"pesq_{k}"].mean() for k in keys],
                            "SNR (dB)": [per[f"snr_{k}"].mean() for k in keys]}, index=[names[k] for k in keys])
    overall.index.name = "시스템"
    md = ["## 전체 (Validation 164개)", to_md(overall)]
    for col, title in [("noise_category", "잡음 종류별 PESQ-WB"), ("target_snr_db", "입력 SNR별 PESQ-WB"),
                       ("noise_difficulty", "난이도별 PESQ-WB")]:
        g = per.groupby(col)
        t = pd.DataFrame({names[k]: g[f"pesq_{k}"].mean() for k in keys})
        t.insert(0, "개수", g.size())
        if col == "noise_category":
            t = t.sort_values(names["sub3"])
        t.index.name = col
        t.to_csv(args.out / "tables" / f"by_{col}.csv")
        md += [f"## {title}", to_md(t)]
    (args.out / "tables" / "validation_tables.md").write_text("\n\n".join(md) + "\n", encoding="utf-8")

    # 잡음 종류별 막대그래프 (3개 이상인 종류)
    g = per.groupby("noise_category")
    cats = [c for c in g.size().index if g.size()[c] >= 3]
    cats = sorted(cats, key=lambda c: g[f"pesq_sub3"].mean()[c])
    fig, ax = plt.subplots(figsize=(11, 4.5))
    w = 0.2
    for i, k in enumerate(["noisy", "sub1", "sub2", "sub3"]):
        ax.bar(np.arange(len(cats)) + (i - 1.5) * w, [g[f"pesq_{k}"].mean()[c] for c in cats], w, label=names[k])
    ax.set_xticks(np.arange(len(cats)), [f"{c}\n(n={g.size()[c]})" for c in cats], fontsize=8)
    ax.set_ylabel("PESQ-WB")
    ax.set_title("잡음 종류별 Validation PESQ-WB (3개 이상인 종류)")
    ax.legend(ncol=4, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out / "figures" / "pesq_by_noise_category.png", dpi=150)
    plt.close(fig)

    # 대표 사례: 3회차 개선 폭이 큰 것, 중간, 3회차 점수가 가장 낮은 것
    gain = per["pesq_sub3"] - per["pesq_noisy"]
    # 대표 사례는 처음 고른 3개(23 dB 후처리 후보 기준: 개선 폭 최대 / 중간 / 최저)로 고정 → 청취 결과와 같은 파일
    fixed = {"개선 폭 최대": "speaker040_utt01_seg0009", "중간 사례": "speaker015_utt02_seg0013",
             "가장 어려운 사례": "speaker016_utt02_seg0010"}
    picks = {k: int(per.index[per["segment_id"] == v][0]) for k, v in fixed.items()}
    rows = []
    for label, i in picks.items():
        r = per.loc[i]
        fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
        for ax, (k, title) in zip(axes, [("noisy", "입력(noisy)"), ("clean", "정답(clean)"), ("sub2", "2회차"), ("sub3", "3회차 후보")]):
            x = clean[i] if k == "clean" else outs[k][i]
            ax.imshow(spec_db(x), origin="lower", aspect="auto", cmap="magma", vmin=-60, vmax=40,
                      extent=[0, len(x) / 16000, 0, 8])
            sub = "" if k == "clean" else f"\nPESQ {r[f'pesq_{k}']:.2f} / SNR {r[f'snr_{k}']:.1f} dB"
            ax.set_title(title + sub, fontsize=10)
            ax.set_xlabel("시간 (s)")
        axes[0].set_ylabel("주파수 (kHz)")
        fig.suptitle(f"{label}: {r.noise_category}, 입력 SNR {r.target_snr_db:.0f} dB ({r.segment_id})", fontsize=11)
        fig.tight_layout()
        fname = f"spec_{['best', 'median', 'worst'][list(picks).index(label)]}.png"
        fig.savefig(args.out / "figures" / fname, dpi=140)
        plt.close(fig)
        rows.append({"사례": label, "파일": r.segment_id, "잡음": r.noise_category, "입력 SNR": r.target_snr_db,
                     "noisy": r.pesq_noisy, "2회차": r.pesq_sub2, "3회차 후보": r.pesq_sub3, "그림": fname})
    pd.DataFrame(rows).to_csv(args.out / "tables" / "representative_cases.csv", index=False)

    # 후처리 필터 응답 그림: 처음 쓴 대역 가중 곡선 vs 제출 곡선(마디점, E36)
    f = np.linspace(20, 8000, 2000)
    low, high, atten = DEFAULT_BAND
    oct_ = np.maximum(np.log2(low) - np.log2(f), 0) + np.maximum(np.log2(f) - np.log2(high), 0)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.semilogx(f, -atten * (1 - np.exp(-2 * oct_)), label=f"대역 가중 400–800 Hz, 최대 {atten:.0f} dB (3회차 초기)")
    stage1 = ((62.5, 125, 250, 400, 800, 1250, 2000, 3150, 5000, 8000),
              (-22.9, -26.2, -23.1, -4.0, 0.0, -28.7, -25.4, -26.6, -24.9, -25.0))
    ax.semilogx(f, np.interp(np.log2(f), np.log2(stage1[0]), stage1[1]), "--", label="맞춘 곡선 1단계 (마디점 10개)")
    ax.semilogx(f, np.interp(np.log2(f), np.log2(EQ_KNOTS_HZ), EQ_GAINS_DB), label="맞춘 곡선 2단계 (제출)", lw=2)
    ax.plot(EQ_KNOTS_HZ, EQ_GAINS_DB, "o", ms=3, color="C2")
    ax.set_xlabel("주파수 (Hz)"); ax.set_ylabel("이득 (dB)"); ax.set_title("출력 후처리 필터 응답")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(args.out / "figures" / "postfilter_response.png", dpi=150); plt.close(fig)

    print(overall.round(3).to_string())
    print("대표 사례:", picks)


if __name__ == "__main__":
    main()
