"""제출용 추론: input/ 의 모든 WAV → output/ 에 같은 파일명, 같은 표본 수, 16 kHz 모노로 저장.

예시
  python infer.py                                         # 제출 모델(MP-SENet 0.5 + MossFormerGAN 0.2 + ZipEnhancer 0.3 앙상블), input/ → output/
  python infer.py --ckpt weights/mpsenet_official_ft_gan40.pt weights/mossformergan_ft_gan.pt --ens-weights 0.7 0.3
  python infer.py --ckpt weights/a.pt weights/b.pt        # 여러 가중치의 파형 평균 (가중치 생략 시 같은 비율)

기본으로 보정 신경망과 출력 후처리 곡선을 적용합니다. 끄려면 --no-corrector, --no-band.
  마디점 이득 곡선 (src/postfilter.py): 630 Hz 부근을 남기고 나머지를 최대 약 30 dB 감쇠
그 앞에 세밀한 보정 신경망(src/corrector.py, 4개 평균)이 세 모델의 출력을 시간-주파수별로 섞어 크기·위상을 고칩니다.
--no-corrector를 쓰면 4회차 방식(고정 비율 앙상블 + 시간별 적응형 필터 src/adaptive_filter.py)으로 처리합니다.

추론 중 네트워크 다운로드는 없습니다. 실행이 끝나면 출력 형식을 자동 검사합니다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.adaptive_filter import AdaptiveFilter  # noqa: E402
from src.audio import SAMPLE_RATE, read_wav, write_wav  # noqa: E402
from src.checkpoint import load_model  # noqa: E402
from src.corrector import Corrector  # noqa: E402
from src.postfilter import EQ_GAINS_DB, EQ_KNOTS_HZ, band_weight, eq_weight  # noqa: E402

# 제출 모델: 출력 파형의 가중 평균. 비율은 외부 잡음 검증셋 5종 평균 PESQ로 고름 (2모델 E21–E24, 3모델 E41)
SUBMISSION = (("mpsenet_postaware_esc50.pt", 0.5), ("mossformergan_ft_gan.pt", 0.2), ("zipenhancer_postaware.pt", 0.3))
ADAPTIVE = "adaptive_filter.pt"   # 시간별 적응형 필터 (공통 곡선 뒤에 적용)
CORRECTOR = "corrector.pt"        # 세밀한 보정 신경망 4개 (출력 평균)
OUTPUT_GAIN = 2.0                 # 후처리로 작아진 소리를 키워 16비트 저장 손실을 줄임 (PESQ는 전체 음량과 무관)
MIN_SAMPLES = SAMPLE_RATE // 10  # 0.1초보다 짧은 입력은 0으로 늘려서 처리


# 테스트 시 입력 변형 평균: 입력 앞에 0을 붙여 STFT 프레임 위치를 바꾸고(샘플 수), 부호도 뒤집어
# 각각 복원한 뒤 되돌려 평균합니다. (감쇠 20 dB 기준 val 3.672 → 3.684, DEMAND 3.878 → 3.881)
TTA_SHIFTS = (0, 25, 50, 75)
TTA_SIGNS = (1.0, -1.0)


def enhance_tta(models, wave: torch.Tensor, tta: bool) -> torch.Tensor:
    """[1, T] 파형 → [모델 수, T] 모델별 복원 파형. tta=True면 시작 위치·부호 변형 결과를 평균."""
    variants = [(s, g) for s in TTA_SHIFTS for g in TTA_SIGNS] if tta else [(0, 1.0)]
    n = wave.shape[-1]
    acc = torch.zeros(len(models), n, device=wave.device)
    for shift, sign in variants:
        x = torch.nn.functional.pad(wave * sign, (shift, 0))
        outs = torch.stack([m.enhance(x)[0] for m in models])
        acc += sign * outs[:, shift: shift + n]
    return acc / len(variants)


def ensemble_weights(ckpts: list[str], weights: list[float] | None) -> torch.Tensor:
    """앙상블 비율 (합 1). weights가 없으면 같은 비율."""
    if weights is None:
        return torch.full((len(ckpts),), 1.0 / len(ckpts))
    if len(weights) != len(ckpts) or min(weights) < 0 or sum(weights) <= 0:
        raise SystemExit(f"--ens-weights는 --ckpt와 같은 개수({len(ckpts)})의 0 이상 값이어야 합니다: {weights}")
    w = torch.tensor(weights, dtype=torch.float32)
    return w / w.sum()


def list_wavs(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".wav")


def check_outputs(inputs: list[Path], output_dir: Path) -> list[str]:
    problems = []
    produced = {p.name for p in list_wavs(output_dir)}
    expected = {p.name for p in inputs}
    for name in sorted(expected - produced):
        problems.append(f"누락: {name}")
    for name in sorted(produced - expected):
        problems.append(f"추가 WAV (입력에 없음): {name}")
    for src in inputs:
        dst = output_dir / src.name
        if not dst.exists():
            continue
        si, so = sf.info(str(src)), sf.info(str(dst))
        if so.samplerate != SAMPLE_RATE or so.channels != 1:
            problems.append(f"형식 오류 ({so.samplerate} Hz, {so.channels}ch): {dst.name}")
        if so.frames != si.frames:
            problems.append(f"길이 불일치 ({si.frames} → {so.frames}): {dst.name}")
        data, _ = sf.read(str(dst), dtype="float32")
        if not np.isfinite(data).all():
            problems.append(f"NaN/Inf 포함: {dst.name}")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="input", type=Path)
    parser.add_argument("--output", default="output", type=Path)
    parser.add_argument("--ckpt", nargs="+", default=None,
                        help="가중치 경로들 (생략 시 제출 모델 SUBMISSION)")
    parser.add_argument("--ens-weights", nargs="+", type=float, default=None,
                        help="앙상블 비율 (--ckpt와 같은 개수, 합이 1이 되도록 자동 정규화). 생략 시 같은 비율")
    parser.add_argument("--band", nargs=3, type=float, default=None, metavar=("LOW", "HIGH", "ATTEN_DB"),
                        help="이전 대역 가중 후처리로 바꿉니다 (예: 400 800 23 = 3회차 초기 설정). 기본은 마디점 이득 곡선")
    parser.add_argument("--no-band", action="store_true", help="후처리를 끕니다 (모델 출력 그대로)")
    parser.add_argument("--no-adaptive", action="store_true", help="시간별 적응형 필터를 끕니다")
    parser.add_argument("--no-corrector", action="store_true", help="세밀한 보정 신경망을 끕니다 (4회차 방식)")
    tta = parser.add_mutually_exclusive_group()
    tta.add_argument("--no-tta", action="store_true",
                     help="테스트 시 입력 변형 평균(시작 위치 4종 × 부호 2종)을 끕니다 (8배 빠름)")
    tta.add_argument("--tta", action="store_true",
                     help="CPU에서도 입력 변형 평균을 켭니다 (기본: GPU에서만 켬. CPU는 파일당 약 45초)")
    parser.add_argument("--device", default="auto", help="auto | cuda | cpu")
    parser.add_argument("--subtype", default="PCM_16",
                        help="저장 형식 (PCM_16 | FLOAT | same: 입력과 같게). 기본 PCM_16")
    parser.add_argument("--clean-output", action="store_true",
                        help="실행 전 output/ 안의 기존 WAV를 지웁니다 (추가 WAV로 인한 채점 보류 방지)")
    args = parser.parse_args()
    use_corrector = not (args.no_corrector or args.no_band or args.band or args.ckpt or args.ens_weights)
    if args.ckpt is None:
        args.ckpt = [str(ROOT / "weights" / n) for n, _ in SUBMISSION]
        args.ens_weights = args.ens_weights or [w for _, w in SUBMISSION]
    ens = ensemble_weights(args.ckpt, args.ens_weights)

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if not args.tta and not args.no_tta and device.type != "cuda":
        args.no_tta = True  # CPU에서 입력 변형 평균은 483개 약 6시간 → 기본으로 끔 (Val PESQ-WB 약 −0.01)
    inputs = list_wavs(args.input)
    if not inputs:
        raise SystemExit(f"{args.input}에 WAV 파일이 없습니다.")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.clean_output:
        for p in list_wavs(args.output):
            p.unlink()

    models = []
    for ckpt in args.ckpt:
        model, meta = load_model(ckpt, device)
        models.append(model)
        score = meta.get("val_pesq_wb")
        print(f"가중치 {ckpt} | {meta['model']['name']} | val PESQ-WB "
              f"{score:.4f}" if score is not None else f"가중치 {ckpt} | {meta['model']['name']}")
    print("앙상블 비율", " / ".join(f"{Path(c).name} {w:.2f}" for c, w in zip(args.ckpt, ens.tolist())))
    if args.no_band:
        post, post_desc = None, "없음"
    elif args.band:
        post, post_desc = (lambda y: band_weight(y, *args.band)), "대역 가중 {:.0f}–{:.0f} Hz, {:.0f} dB".format(*args.band)
    else:
        post = eq_weight
        post_desc = "마디점 이득 곡선 " + ", ".join(f"{k:g} Hz {g:+.1f}" for k, g in zip(EQ_KNOTS_HZ, EQ_GAINS_DB))
    adaptive = None
    corrector = Corrector(ROOT / "weights" / CORRECTOR, device) if use_corrector else None
    if post is eq_weight and not args.no_adaptive and corrector is None:
        adaptive = AdaptiveFilter(ROOT / "weights" / ADAPTIVE)
        post_desc += " + 시간별 적응형 필터"
    print("보정 신경망", f"{len(corrector.nets)}개 평균" if corrector else "없음")
    print("후처리", post_desc)
    print("입력 변형 평균", "없음" if args.no_tta else f"시작 위치 {TTA_SHIFTS} × 부호 {TTA_SIGNS}")
    print(f"장치 {device} | 입력 {len(inputs)}개 | {args.input} → {args.output}")

    with torch.inference_mode():
        for path in tqdm(inputs, desc="추론"):
            noisy = read_wav(path)
            try:
                # STFT 반사 패딩은 입력이 n_fft보다 짧으면 실패하므로, 아주 짧은 파일은 0으로 늘렸다가 자릅니다.
                padded = np.pad(noisy, (0, max(0, MIN_SAMPLES - len(noisy))))
                wave = torch.from_numpy(padded).unsqueeze(0).to(device)
                est = enhance_tta(models, wave, not args.no_tta)
                if corrector:
                    mixed = corrector(wave[0], est)
                else:
                    mixed = (est * ens.to(est)[:, None]).sum(0)
                enhanced = mixed.float().cpu().numpy()[: len(noisy)]
                if post is not None:
                    filtered = post(enhanced)
                    enhanced = adaptive(enhanced, noisy, filtered) if adaptive else filtered
                if corrector:
                    enhanced = enhanced * OUTPUT_GAIN
                    enhanced = enhanced / max(1.0, float(np.abs(enhanced).max()) / 0.99)   # 저장할 때 잘리지 않도록
                if enhanced.shape != noisy.shape or not np.isfinite(enhanced).all():
                    raise ValueError(f"출력 이상 (shape {enhanced.shape}, 유한값 {np.isfinite(enhanced).all()})")
            except Exception as e:  # 한 파일 때문에 전체가 멈추지 않도록 입력을 그대로 저장
                print(f"경고: {path.name} 처리 실패 → 입력을 그대로 저장합니다 ({e})")
                enhanced = noisy
            subtype = sf.info(str(path)).subtype if args.subtype == "same" else args.subtype
            write_wav(args.output / path.name, enhanced, subtype=subtype)

    problems = check_outputs(inputs, args.output)
    if problems:
        print("출력 검사 실패:")
        for p in problems:
            print("  -", p)
        raise SystemExit(1)
    print(f"완료: {len(inputs)}개 저장, 출력 검사 통과 (파일명·16 kHz·모노·표본 수·유한값)")


if __name__ == "__main__":
    main()
