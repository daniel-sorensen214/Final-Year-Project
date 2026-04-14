"""
Training script for LoRA fine-tuning of RAFT-Stereo.

Usage:
    python train.py                          # uses config.yaml
    python train.py --config config.yaml     # explicit config path
    python train.py --dataset augmented      # override dataset_name at CLI

Swapping datasets:
    Edit config.yaml  →  dataset_name: "original"  or  "augmented"
    Or pass            →  --dataset augmented
"""

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.amp import GradScaler, autocast

from dataset import build_dataloaders
from lora import get_lora_params, save_lora_weights
from model import load_model


def sequence_loss(disp_preds: list, disp_gt: torch.Tensor, gamma: float = 0.9) -> torch.Tensor:
    """
    Multi-scale supervision over RAFT-Stereo's iterative predictions.
    Later predictions weighted more heavily (geometric schedule).
    Ignores invalid pixels (disp <= 0).
    """
    valid = (disp_gt > 0).float()
    n = len(disp_preds)
    loss = 0.0
    for i, pred in enumerate(disp_preds):
        weight = gamma ** (n - 1 - i)
        # pred shape: B x 1 x H x W  (negative disparity convention in RAFT-Stereo)
        # Take abs(pred) to match positive ground truth magnitudes
        l1 = (pred.abs() - disp_gt).abs()
        loss += weight * (valid * l1).mean()
    # Normalize by 100 to bring loss to reasonable scale (disparities in pixels)
    return loss / 100.0


@torch.no_grad()
def compute_metrics(disp_pred: torch.Tensor, disp_gt: torch.Tensor) -> dict:
    """EPE and D1 (bad pixel > 3px) on valid pixels."""
    valid = disp_gt > 0
    if valid.sum() == 0:
        return {"epe": float("nan"), "d1": float("nan")}
    # Take abs of prediction to match positive ground truth
    err = (disp_pred.abs()[valid] - disp_gt[valid]).abs()
    epe = err.mean().item()
    d1  = (err > 3.0).float().mean().item() * 100
    return {"epe": epe, "d1": d1}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(cfg: dict):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Device: {device}")
    set_seed(cfg.get("seed", 42))

    use_amp = cfg.get("mixed_precision", True) and device.type == "cuda"
    if cfg.get("mixed_precision", True) and not use_amp:
        print("[Train] Mixed precision requested but CUDA is unavailable; using full precision.")

    # Output dirs
    run_name  = f"lora_{cfg['dataset_name']}_r{cfg['lora_rank']}"
    out_dir   = Path(cfg.get("output_dir", "outputs")) / run_name
    ckpt_dir  = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Model
    model = load_model(cfg).to(device)
    model.train()

    # Optimizer — only LoRA params
    lora_params = get_lora_params(model)
    optimizer = torch.optim.AdamW(
        lora_params,
        lr=cfg.get("lr", 1e-4),
        weight_decay=cfg.get("weight_decay", 1e-5),
    )

    # Cosine LR schedule
    epochs      = cfg.get("epochs", 20)
    dataloaders = build_dataloaders(cfg)
    steps_per_epoch = len(dataloaders["train"])
    total_steps = epochs * steps_per_epoch

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=1e-6
    )

    scaler  = GradScaler("cuda", enabled=use_amp)
    iters   = cfg.get("raft_iters", 22)   # RAFT-Stereo inference iterations
    gamma   = cfg.get("loss_gamma", 0.9)
    log_every = cfg.get("log_every", 50)
    grad_accum_steps = max(1, int(cfg.get("grad_accum_steps", 1)))

    best_epe  = float("inf")
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(dataloaders["train"], 1):
            left  = batch["left"].to(device)
            right = batch["right"].to(device)
            disp_gt = batch["disp"].to(device)

            with autocast(device_type=device.type, enabled=use_amp):
                disp_preds = model(left, right, iters=iters, test_mode=False)
                loss = sequence_loss(disp_preds, disp_gt, gamma=gamma)
                loss_for_backward = loss / grad_accum_steps

            scaler.scale(loss_for_backward).backward()

            should_step = (step % grad_accum_steps == 0) or (step == steps_per_epoch)
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(lora_params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            epoch_loss += loss.item()
            global_step += 1

            if step % log_every == 0:
                avg = epoch_loss / step
                lr  = scheduler.get_last_lr()[0]
                print(f"  [Epoch {epoch}/{epochs}  Step {step}/{steps_per_epoch}]  "
                      f"loss={avg:.4f}  lr={lr:.2e}")

        # ── Validation ──
        val_epe, val_d1 = evaluate(model, dataloaders["val"], device, iters, cfg)
        elapsed = time.time() - t0

        print(f"[Epoch {epoch}/{epochs}]  "
              f"train_loss={epoch_loss/steps_per_epoch:.4f}  "
              f"val_epe={val_epe:.3f}  val_d1={val_d1:.2f}%  "
              f"time={elapsed:.0f}s")

        # Save every epoch (LoRA weights only — small files)
        save_lora_weights(model, str(ckpt_dir / f"lora_epoch{epoch:03d}.pth"))

        # Save best
        if val_epe < best_epe:
            best_epe = val_epe
            save_lora_weights(model, str(out_dir / "lora_best.pth"))
            print(f"  ★ New best EPE: {best_epe:.4f}")

    print(f"\n[Done] Best val EPE: {best_epe:.4f}")
    print(f"       Outputs saved to: {out_dir}")


@torch.no_grad()
def evaluate(model, loader, device, iters: int, cfg: dict) -> tuple[float, float]:
    model.eval()
    total_epe, total_d1, n = 0.0, 0.0, 0

    for batch in loader:
        left    = batch["left"].to(device)
        right   = batch["right"].to(device)
        disp_gt = batch["disp"].to(device)

        with autocast(device_type=device.type, enabled=cfg.get("mixed_precision", True) and device.type == "cuda"):
            disp_preds = model(left, right, iters=iters, test_mode=False)

        disp_pred = disp_preds[-1]  # final prediction
        m = compute_metrics(disp_pred, disp_gt)
        total_epe += m["epe"]
        total_d1  += m["d1"]
        n += 1

    model.train()
    return total_epe / max(n, 1), total_d1 / max(n, 1)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",  default="config.yaml")
    parser.add_argument("--dataset", default=None,
                        help="Override dataset_name (original | augmented)")
    return parser.parse_args()

# Run python3 train.py --config config.yaml --dataset original
if __name__ == "__main__":
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.dataset:
        cfg["dataset_name"] = args.dataset
        print(f"[Config] dataset_name overridden to: {args.dataset}")

    print("[Config]", cfg)
    train(cfg)
