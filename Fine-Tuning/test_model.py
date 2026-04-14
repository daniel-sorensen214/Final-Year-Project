"""
Evaluate pretrained or LoRA-adapted RAFT-Stereo on a dataset split or dataset directory.

Examples:
    python test_model.py --dataset augmented --split test
    python test_model.py --dataset augmented --split test \
        --lora-path outputs/lora_augmented_r8/lora_best.pth
    python test_model.py --dataset-dir /path/to/SQUID/Satil
    python test_model.py --dataset-dir /path/to/SQUID/Satil --lora-path outputs/lora_augmented_r8/lora_best.pth
    python test_model.py --dataset SQUID --test-squid
    python test_model.py --dataset SQUID --site Satil
"""

import argparse
import sys
from pathlib import Path

import torch
import yaml
from torch.amp import autocast

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset import build_dataloader_for_split
from lora import load_lora_weights
from model import load_model


@torch.no_grad()
def compute_metrics(disp_pred: torch.Tensor, disp_gt: torch.Tensor) -> dict:
    valid = disp_gt > 0
    if valid.sum() == 0:
        return {"epe": float("nan"), "d1": float("nan"), "mae": float("nan"), "count": 0}

    err = (disp_pred.abs()[valid] - disp_gt[valid]).abs()
    return {
        "epe": err.mean().item(),
        "d1": (err > 3.0).float().mean().item() * 100.0,
        "mae": err.mean().item(),
        "count": int(valid.sum().item()),
    }


@torch.no_grad()
def evaluate(cfg: dict, split: str, lora_path: str | None):
    log_every = 10  # Log every N batches

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.get("mixed_precision", True) and device.type == "cuda"
    iters = cfg.get("raft_iters", 22)

    print(f"[Test] Device: {device}")
    loader = build_dataloader_for_split(cfg, split=split, shuffle=False)

    model = load_model(cfg)
    if lora_path:
        print(f"[Test] Loading LoRA weights from: {lora_path}")
        model = load_lora_weights(model, lora_path)
    else:
        print("[Test] Evaluating pretrained RAFT-Stereo weights only.")

    model = model.to(device)
    model.eval()

    total_epe = 0.0
    total_d1 = 0.0
    total_mae = 0.0
    num_batches = 0
    num_samples = 0

    for batch in loader:
        left = batch["left"].to(device)
        right = batch["right"].to(device)
        disp_gt = batch["disp"].to(device)

        with autocast(device_type=device.type, enabled=use_amp):
            disp_preds = model(left, right, iters=iters, test_mode=False)

        disp_pred = disp_preds[-1]
        metrics = compute_metrics(disp_pred, disp_gt)
        total_epe += metrics["epe"]
        total_d1 += metrics["d1"]
        total_mae += metrics["mae"]
        num_batches += 1
        num_samples += left.shape[0]

        if num_batches % log_every == 0:
            print(
                f"[Batch {num_batches}, Total EPE: {total_epe}, Total D1: {total_d1}, Total MAE: {total_mae}] "
                f"[Log] Current EPE: {total_epe / max(num_batches, 1):.4f}, D1: {total_d1 / max(num_batches, 1):.2f}%, MAE: {total_mae / max(num_batches, 1):.4f}"
            )

    mean_epe = total_epe / max(num_batches, 1)
    mean_d1 = total_d1 / max(num_batches, 1)
    mean_mae = total_mae / max(num_batches, 1)

    dataset_label = cfg.get("dataset_name") or Path(cfg.get("dataset_dir", cfg["dataset_root"])).name
    print(
        f"[Results] dataset={dataset_label} split={split} samples={num_samples} "
        f"epe={mean_epe:.4f} d1={mean_d1:.2f}% mae={mean_mae:.4f}"
    )

    return {
        "dataset": dataset_label,
        "split": split,
        "samples": num_samples,
        "epe": mean_epe,
        "d1": mean_d1,
        "mae": mean_mae,
    }


def test_squid(cfg: dict, lora_path: str | None):
    squid_root = Path(cfg.get("dataset_dir", Path(cfg["dataset_root"]) / "SQUID"))
    site_dirs = sorted([
        path for path in squid_root.iterdir()
        if path.is_dir()
        and (path / "left").exists()
        and (path / "right").exists()
        and (path / "disparity").exists()
    ])

    if not site_dirs:
        raise FileNotFoundError(
            f"No processed SQUID site folders found in {squid_root}. "
            "Expected each site to contain left/, right/, and disparity/."
        )

    all_results = []
    total_samples = 0
    weighted_epe = 0.0
    weighted_d1 = 0.0
    weighted_mae = 0.0

    print(f"[SQUID] Found {len(site_dirs)} site folders in {squid_root}")
    for site_dir in site_dirs:
        site_cfg = dict(cfg)
        site_cfg["dataset_dir"] = str(site_dir)
        site_cfg["dataset_name"] = None

        print(f"\n[SQUID] Testing site: {site_dir.name}")
        result = evaluate(site_cfg, split="test", lora_path=lora_path)
        all_results.append(result)

        total_samples += result["samples"]
        weighted_epe += result["epe"] * result["samples"]
        weighted_d1 += result["d1"] * result["samples"]
        weighted_mae += result["mae"] * result["samples"]

    print("\n[SQUID Summary]")
    for result in all_results:
        print(
            f"  {result['dataset']}: "
            f"samples={result['samples']} epe={result['epe']:.4f} "
            f"d1={result['d1']:.2f}% mae={result['mae']:.4f}"
        )

    overall_epe = weighted_epe / max(total_samples, 1)
    overall_d1 = weighted_d1 / max(total_samples, 1)
    overall_mae = weighted_mae / max(total_samples, 1)
    print(
        f"[SQUID Overall] samples={total_samples} "
        f"epe={overall_epe:.4f} d1={overall_d1:.2f}% mae={overall_mae:.4f}"
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dataset", default=None,
                        help="Dataset name under dataset_root, e.g. original or augmented.")
    parser.add_argument("--dataset-dir", default=None,
                        help="Direct path to a dataset root or split directory, e.g. a SQUID test set.")
    parser.add_argument("--site", default=None,
                        help="Optional SQUID site name for processed Datasets/SQUID/<site> evaluation.")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--lora-path", default=None,
                        help="Optional path to a LoRA checkpoint (.pth).")
    parser.add_argument("--test-squid", action="store_true",
                        help="Evaluate all SQUID site folders under --dataset-dir.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    with open(PROJECT_ROOT / args.config) as f:
        cfg = yaml.safe_load(f)

    if args.dataset_dir:
        cfg["dataset_dir"] = args.dataset_dir
        cfg["dataset_name"] = None
        print(f"[Config] dataset_dir overridden to: {args.dataset_dir}")
    elif args.dataset:
        if args.dataset.lower() == "squid":
            if args.site:
                cfg["dataset_dir"] = str(PROJECT_ROOT / cfg["dataset_root"] / "SQUID" / args.site)
                cfg["dataset_name"] = None
                print(f"[Config] SQUID site overridden to: {args.site}")
            elif args.test_squid:
                cfg["dataset_dir"] = str(PROJECT_ROOT / cfg["dataset_root"] / "SQUID")
                cfg["dataset_name"] = None
                print(f"[Config] SQUID root overridden to: {cfg['dataset_dir']}")
            else:
                raise ValueError("For dataset SQUID, use either --test-squid or --site <site_name>.")
        else:
            cfg["dataset_name"] = args.dataset
            print(f"[Config] dataset_name overridden to: {args.dataset}")

    if args.lora_path is not None:
        lora_path = Path(args.lora_path)
        if not lora_path.exists():
            raise FileNotFoundError(f"LoRA checkpoint not found: {lora_path}")
    else:
        lora_path = None

    print("[Config]", cfg)
    if args.test_squid:
        test_squid(cfg, lora_path=str(lora_path) if lora_path else None)
    else:
        evaluate(cfg, split=args.split, lora_path=str(lora_path) if lora_path else None)
