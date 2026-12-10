"""모델 학습.

예시
  python train.py --config configs/crn_4060ti.yaml
  python train.py --config configs/crn_4060ti.yaml --set train.batch_size=8 train.lr=5e-4
  python train.py --resume runs/crn_4060ti_20261127T120000/last.pt   # 중단된 학습 이어서

결과는 runs/<이름>_<시각>/ 에 저장됩니다.
  config.yaml   실제 사용한 설정
  history.csv   epoch별 손실·검증 PESQ·학습률
  best.pt       검증 PESQ 최고 가중치 (추론용, infer.py에 바로 사용)
  last.pt       이어서 학습하기 위한 전체 상태
  summary.json  최종 요약
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from pesq import pesq
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.audio import pesq_wb_batch
from src.checkpoint import save_inference_checkpoint
from src.data import EvalDataset, PairedSpeech, TrainDataset, concat_splits
from src.losses import EnhancementLoss
from src.postfilter import band_weight_torch, eq_weight_torch
from src.models import build_model
from src.models.official_mpsenet.discriminator import MetricDiscriminator


# ───────────────────────── 설정 ─────────────────────────
def load_config(path: str, overrides: list[str]) -> dict:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for item in overrides:
        key, _, value = item.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    return cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_scheduler(optimizer, cfg: dict, steps_per_epoch: int):
    kind = cfg.get("scheduler", "cosine")
    if kind == "cosine":
        warmup = int(cfg.get("warmup_epochs", 0) * steps_per_epoch)
        total = cfg["epochs"] * steps_per_epoch
        floor = cfg.get("min_lr", 1e-5) / cfg["lr"]

        def factor(step):
            if step < warmup:
                return (step + 1) / warmup
            progress = min(1.0, (step - warmup) / max(1, total - warmup))
            return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor), "step"
    if kind == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=cfg.get("lr_factor", 0.5), patience=cfg.get("lr_patience", 5),
            threshold=cfg.get("min_delta", 0.001), threshold_mode="abs", min_lr=cfg.get("min_lr", 1e-5)), "val"
    raise ValueError(f"scheduler는 cosine 또는 plateau: {kind}")


# ───────────────────────── 학습/검증 ─────────────────────────
def compute_loss(model, criterion, noisy, clean):
    est_spec = model(noisy)
    clean_spec = model.stft(clean)
    est_wave = model.istft(est_spec, noisy.shape[-1])
    est_spec_hat = model.stft(est_wave) if "consistency" in criterion.weights else None
    loss, parts = criterion(est_spec, clean_spec, est_wave, clean, est_spec_hat)
    return loss, parts, est_wave


class MetricGAN:
    """MP-SENet 공식 학습의 Metric 판별기 (train.metric_gan).

    판별기 D(깨끗한 크기, 비교 크기)는 정규화 PESQ (PESQ-1)/3.5를 맞히도록 학습하고 (깨끗한 음성끼리는 1),
    생성기는 D(깨끗한, 복원)이 1이 되도록 하는 손실을 weight만큼 더합니다 → PESQ를 직접 높이는 방향.
    공식 코드와 같이 판별기 입력은 에너지 정규화(입력 noisy 기준)한 파형의 압축 크기(^0.3)입니다.
    """

    def __init__(self, cfg: dict, model, device, lr: float, betas):
        self.weight = float(cfg.get("weight", 0.05))
        self.start_epoch = int(cfg.get("start_epoch", 1))  # 이 epoch부터 생성기에 metric 손실 적용 (그 전엔 판별기만 학습)
        self.compress = float(cfg.get("compress", 0.3))
        self.disc = MetricDiscriminator().to(device)
        self.optim = torch.optim.AdamW(self.disc.parameters(), lr=float(cfg.get("lr", lr)), betas=tuple(betas))
        self.model = model
        # post_band: [low, high, atten_db] → 판별기·PESQ·생성기 metric 손실을 '대역 가중 후처리를 거친 출력' 기준으로
        # (추론 때 항상 후처리를 하므로, 후처리 뒤 PESQ가 높아지는 출력을 내도록 학습). 복원 손실은 원래 출력 그대로.
        # post_band: "eq" → 제출 후처리 필터(마디점 이득 곡선, src/postfilter.py EQ_*) 기준 (E38)
        self.post_band = cfg.get("post_band")

    def _mag(self, wave, nf):
        with torch.autocast(device_type=wave.device.type, enabled=False):
            spec = self.model.stft(wave.float() * nf[:, None])
            return torch.sqrt(spec.real ** 2 + spec.imag ** 2 + 1e-9).pow(self.compress)

    def step(self, noisy, clean, est_wave, epoch):
        """판별기 1스텝 학습 후, 생성기에 더할 metric 손실(또는 None)과 기록값을 돌려줍니다."""
        nf = self.model._norm(noisy) if hasattr(self.model, "_norm") else noisy.new_ones(noisy.shape[0])
        nf = nf.detach().float()
        if self.post_band == "eq":
            est_wave = eq_weight_torch(est_wave.float())
        elif self.post_band:
            est_wave = band_weight_torch(est_wave.float(), *self.post_band)
        clean_mag, est_mag = self._mag(clean, nf), self._mag(est_wave, nf)
        c, e = clean.detach().float().cpu().numpy(), est_wave.detach().float().cpu().numpy()
        q = []
        for ci, ei in zip(c, e):
            try:
                q.append(pesq(16000, ci, ei, "wb"))
            except Exception:  # 무음 구간 등으로 계산 실패 → 이번 배치는 PESQ 항 없이
                q = None
                break
        ones = torch.ones(noisy.shape[0], device=noisy.device)

        self.disc.train()
        self.optim.zero_grad(set_to_none=True)
        loss_d = F.mse_loss(self.disc(clean_mag, clean_mag).flatten(), ones)
        if q is not None:
            target = (torch.tensor(q, device=noisy.device, dtype=torch.float32) - 1) / 3.5
            loss_d = loss_d + F.mse_loss(self.disc(clean_mag, est_mag.detach()).flatten(), target)
        loss_d.backward()
        self.optim.step()

        logs = {"disc": float(loss_d.detach())}
        if q is not None:
            logs["pesq_seg"] = float(np.mean(q))
        if epoch < self.start_epoch:
            return None, logs
        loss_g = F.mse_loss(self.disc(clean_mag, est_mag).flatten(), ones)
        logs["metric"] = float(loss_g.detach())
        return self.weight * loss_g, logs

    def state_dict(self):
        return {"disc": self.disc.state_dict(), "optim": self.optim.state_dict()}

    def load_state_dict(self, state):
        self.disc.load_state_dict(state["disc"])
        self.optim.load_state_dict(state["optim"])


def train_one_epoch(model, ema, loader, criterion, optimizer, scheduler, sched_mode, amp_dtype,
                    grad_clip, device, epoch, gan: MetricGAN | None = None):
    model.train()
    totals, count, skipped = {}, 0, 0
    bar = tqdm(loader, desc=f"epoch {epoch}", leave=False, dynamic_ncols=True)
    for noisy, clean in bar:
        noisy, clean = noisy.to(device, non_blocking=True), clean.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32,
                            enabled=amp_dtype is not None):
            loss, parts, est_wave = compute_loss(model, criterion, noisy, clean)
        if gan is not None:
            loss_metric, gan_logs = gan.step(noisy, clean, est_wave, epoch)
            parts.update(gan_logs)
            if loss_metric is not None:
                loss = loss + loss_metric
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip or float("inf"))
        if not (torch.isfinite(loss) and torch.isfinite(grad_norm)):
            # 손실이나 기울기가 NaN/inf인 스텝은 건너뜁니다 (가중치·EMA 오염 방지). 계속 나오면 중단.
            skipped += 1
            optimizer.zero_grad(set_to_none=True)
            if skipped > max(10, len(loader) // 10):
                raise RuntimeError(f"epoch {epoch}: NaN/inf 스텝이 {skipped}번 발생해 학습을 중단합니다.")
            continue
        optimizer.step()
        if sched_mode == "step":
            scheduler.step()
        if ema is not None:
            ema.update_parameters(model)

        n = noisy.size(0)
        count += n
        for k, v in {"loss": float(loss.detach()), **parts}.items():
            totals[k] = totals.get(k, 0.0) + v * n
        bar.set_postfix(loss=f"{totals['loss'] / count:.4f}")
    if skipped:
        print(f"  경고: epoch {epoch}에서 NaN/inf 스텝 {skipped}개를 건너뜀", flush=True)
    return {k: v / count for k, v in totals.items()}


@torch.inference_mode()
def validate(model, loader, criterion, device, pesq_workers):
    model.eval()
    total_loss, refs, outs = 0.0, [], []
    for noisy, clean in loader:
        noisy, clean = noisy.to(device), clean.to(device)
        est_spec = model(noisy)
        est_wave = model.istft(est_spec, noisy.shape[-1])
        loss, _ = criterion(est_spec, model.stft(clean), est_wave, clean)
        total_loss += float(loss) * noisy.size(0)
        refs.append(clean.cpu().numpy())
        outs.append(est_wave.clamp(-1, 1).cpu().numpy())
    scores = pesq_wb_batch(np.concatenate(refs), np.concatenate(outs), workers=pesq_workers)
    failed = int(np.isnan(scores).sum())
    if failed:
        print(f"  경고: PESQ 계산 실패 {failed}개 (평균에서 제외)")
    return total_loss / len(loader.dataset), float(np.nanmean(scores))


# ───────────────────────── 메인 ─────────────────────────
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="configs/*.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="설정 덮어쓰기 (점 표기)")
    parser.add_argument("--resume", help="이어서 학습할 last.pt")
    parser.add_argument("--name", help="실행 이름 (기본: config 파일명)")
    args = parser.parse_args()

    resume_state = None
    if args.resume:
        resume_state = torch.load(args.resume, map_location="cpu", weights_only=False)
        cfg = resume_state["config"]
        run_dir = Path(args.resume).parent
    else:
        if not args.config:
            parser.error("--config 또는 --resume이 필요합니다.")
        cfg = load_config(args.config, args.set)
        name = args.name or Path(args.config).stem
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        run_dir = Path(cfg.get("run_root", "runs")) / f"{name}_{stamp}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                                             encoding="utf-8")

    tcfg, dcfg = cfg["train"], cfg["data"]
    seed_everything(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(tcfg.get("amp", "none"))
    if amp_dtype is not None and device.type != "cuda":
        amp_dtype = None  # CPU 디버깅 시에는 AMP 끔
    if amp_dtype == torch.float16:
        raise ValueError("fp16은 GradScaler가 필요합니다. 4060 Ti/5090은 bf16을 사용하세요.")

    # 데이터
    root = Path(dcfg.get("root", "."))
    parts = [PairedSpeech(root, s, dcfg.get("cache_dir")) for s in dcfg.get("train_splits", ["train"])]
    train_manifest, train_waves = concat_splits(parts)
    exclude = dcfg.get("exclude_categories") or []
    if exclude:
        # '처음 보는 잡음' 모의 실험: 이 잡음 종류의 학습 파일을 통째로 뺍니다 (scripts/unseen_report.py로 분석)
        keep = ~train_manifest.noise_category.isin(exclude).to_numpy()
        train_waves = train_waves[keep]
        print(f"학습에서 제외한 잡음 종류 {exclude}: {int((~keep).sum())}쌍 제외")
    val_split = PairedSpeech(root, "validation", dcfg.get("cache_dir"))
    train_set = TrainDataset(train_waves, **cfg.get("augment", {}))
    workers = tcfg.get("num_workers", 4)
    train_loader = DataLoader(train_set, batch_size=tcfg["batch_size"], shuffle=True, drop_last=True,
                              num_workers=workers, pin_memory=device.type == "cuda",
                              persistent_workers=workers > 0)
    val_loader = DataLoader(EvalDataset(val_split.waveforms), batch_size=tcfg.get("val_batch_size", 16),
                            shuffle=False)

    # 모델·손실·최적화
    model = build_model(cfg["model"]["name"], **cfg["model"].get("kwargs", {})).to(device)
    if tcfg.get("init_from") and resume_state is None:
        # 사전학습 가중치로 시작 (공식 MP-SENet 체크포인트는 {'generator': ...} 형식 → model.net 에 넣음)
        init = torch.load(tcfg["init_from"], map_location="cpu", weights_only=True)
        if "generator" in init:
            model.net.load_state_dict(init["generator"])
        else:
            model.load_state_dict(init.get("state_dict", init))
        print(f"초기 가중치: {tcfg['init_from']}")
    n_params = sum(p.numel() for p in model.parameters())
    criterion = EnhancementLoss(cfg["loss"], **cfg.get("loss_options", {}))
    optimizer = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], betas=tuple(tcfg.get("betas", (0.9, 0.999))),
                                  weight_decay=tcfg.get("weight_decay", 0.0))
    scheduler, sched_mode = make_scheduler(optimizer, tcfg, len(train_loader))
    ema_decay = tcfg.get("ema_decay")
    ema = (AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(ema_decay), use_buffers=True)
           if ema_decay else None)
    gan = (MetricGAN(tcfg["metric_gan"], model, device, tcfg["lr"], tcfg.get("betas", (0.8, 0.99)))
           if tcfg.get("metric_gan") else None)

    start_epoch, best_pesq, best_epoch, stale, history = 1, -math.inf, 0, 0, []
    if resume_state is not None:
        model.load_state_dict(resume_state["model"])
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])
        if ema is not None and resume_state.get("ema"):
            ema.load_state_dict(resume_state["ema"])
        if gan is not None and resume_state.get("metric_gan"):
            gan.load_state_dict(resume_state["metric_gan"])
        start_epoch = resume_state["epoch"] + 1
        best_pesq, best_epoch = resume_state["best_pesq"], resume_state["best_epoch"]
        stale, history = resume_state["stale"], resume_state["history"]

    print(f"실행 폴더 {run_dir} | 장치 {device} | AMP {amp_dtype} | 파라미터 {n_params / 1e6:.2f}M")
    print(f"학습 {len(train_set)}개/epoch (원본 {len(train_waves)}쌍) | 검증 {len(val_split)}쌍")

    val_every = tcfg.get("val_every", 1)
    patience = tcfg.get("early_stop_patience")  # 검증 횟수 기준
    min_delta = tcfg.get("min_delta", 0.001)
    stop_reason = "max_epochs"
    started = time.perf_counter()
    for epoch in range(start_epoch, tcfg["epochs"] + 1):
        lr = optimizer.param_groups[0]["lr"]
        train_stats = train_one_epoch(model, ema, train_loader, criterion, optimizer, scheduler, sched_mode,
                                      amp_dtype, tcfg.get("grad_clip"), device, epoch, gan)
        row = {"epoch": epoch, "lr": lr, **{f"train_{k}": v for k, v in train_stats.items()}}

        if epoch % val_every == 0 or epoch == tcfg["epochs"]:
            eval_model = ema.module if ema is not None else model
            val_loss, val_pesq = validate(eval_model, val_loader, criterion, device, tcfg.get("pesq_workers", 8))
            row.update(val_loss=val_loss, val_pesq_wb=val_pesq)
            if sched_mode == "val":
                scheduler.step(val_pesq)
            if val_pesq > best_pesq:
                stale = 0 if val_pesq >= best_pesq + min_delta else stale + 1
                best_pesq, best_epoch = val_pesq, epoch
                save_inference_checkpoint(run_dir / "best.pt", eval_model, cfg["model"], epoch=epoch,
                                          val_pesq_wb=val_pesq, ema=ema is not None, config=cfg)
            else:
                stale += 1
            if tcfg.get("save_every") and epoch % tcfg["save_every"] == 0:
                # val(본 잡음) 최고 ≠ 처음 보는 잡음 최고일 수 있어, 에폭별 가중치를 남겨 검증셋으로 고름
                save_inference_checkpoint(run_dir / f"epoch{epoch:03d}.pt", eval_model, cfg["model"], epoch=epoch,
                                          val_pesq_wb=val_pesq, ema=ema is not None, config=cfg)
            print(f"epoch {epoch:3d} | lr {lr:.2e} | train {train_stats['loss']:.4f} | val {val_loss:.4f} | "
                  f"PESQ {val_pesq:.4f} | best {best_pesq:.4f} @ {best_epoch}", flush=True)

        row.update(best_pesq_wb=best_pesq, best_epoch=best_epoch, elapsed_s=time.perf_counter() - started)
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        torch.save({"config": cfg, "epoch": epoch, "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "ema": ema.state_dict() if ema is not None else None, "best_pesq": best_pesq,
                    "metric_gan": gan.state_dict() if gan is not None else None,
                    "best_epoch": best_epoch, "stale": stale, "history": history}, run_dir / "last.pt")

        if patience and epoch >= tcfg.get("min_epochs", 0) and stale >= patience:
            stop_reason = "early_stopping"
            break

    summary = {"run_dir": str(run_dir), "stop_reason": stop_reason, "epochs_completed": epoch,
               "best_epoch": best_epoch, "best_val_pesq_wb": best_pesq, "params": n_params,
               "elapsed_seconds": time.perf_counter() - started, "device": str(device),
               "torch_version": torch.__version__, "config": copy.deepcopy(cfg)}
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"학습 종료 ({stop_reason}) | best epoch {best_epoch} | val PESQ-WB {best_pesq:.4f} | {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
