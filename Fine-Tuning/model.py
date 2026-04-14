"""
Loads RAFT-Stereo and injects LoRA adapters.

On first run, clones the RAFT-Stereo repo if not already present.
Downloads the latest pretrained checkpoint if not already cached.
"""

import sys
import subprocess
from pathlib import Path

import torch
import torch.nn as nn

from lora import inject_lora, count_params


RAFT_STEREO_REPO = "https://github.com/princeton-vl/RAFT-Stereo.git"
RAFT_STEREO_DIR  = Path("RAFT-Stereo")

# Latest pretrained checkpoint (ETH3D from the official repo release)
CHECKPOINT_URL = (
    "https://github.com/princeton-vl/RAFT-Stereo/releases/download/"
    "v0.2/raftstereo-middlebury.pth"
)
CHECKPOINT_PATH = Path("checkpoints/raftstereo-middlebury.pth")


def _ensure_raft_stereo():
    """Clone RAFT-Stereo repo if not present and add to sys.path."""
    if not RAFT_STEREO_DIR.exists():
        print("[Model] Cloning RAFT-Stereo...")
        subprocess.run(
            ["git", "clone", "--depth", "1", RAFT_STEREO_REPO, str(RAFT_STEREO_DIR)],
            check=True,
        )
        print("[Model] Cloned RAFT-Stereo.")

    raft_core = str(RAFT_STEREO_DIR / "core")
    if raft_core not in sys.path:
        sys.path.insert(0, raft_core)
        sys.path.insert(0, str(RAFT_STEREO_DIR))


def _download_checkpoint():
    """Download the pretrained checkpoint if not cached."""
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not CHECKPOINT_PATH.exists():
        print(f"[Model] Downloading checkpoint from {CHECKPOINT_URL} ...")
        import urllib.request
        urllib.request.urlretrieve(CHECKPOINT_URL, str(CHECKPOINT_PATH))
        print(f"[Model] Saved to {CHECKPOINT_PATH}")
    else:
        print(f"[Model] Using cached checkpoint: {CHECKPOINT_PATH}")


def load_model(cfg: dict) -> nn.Module:
    """
    Load RAFT-Stereo with pretrained weights and inject LoRA.

    Config keys used:
        lora_rank, lora_alpha, lora_target_modules,
        checkpoint (optional path override),
        mixed_precision (bool)
    """
    _ensure_raft_stereo()

    checkpoint_path = cfg.get("checkpoint") or str(CHECKPOINT_PATH)
    if not Path(checkpoint_path).exists():
        _download_checkpoint()
        checkpoint_path = str(CHECKPOINT_PATH)

    # Import RAFT-Stereo after path setup
    from raft_stereo import RAFTStereo  # noqa: E402

    # Build model with default args that match the eth3d checkpoint
    # (slow-fast GRU, hidden dim 128)
    class Args:
        hidden_dims = [128] * 3
        context_dims = [128] * 3
        corr_implementation = cfg.get("corr_implementation", "alt")
        shared_backbone = False
        corr_levels = 4
        corr_radius = 4
        n_downsample = 2
        slow_fast_gru = True
        n_gru_layers = 3
        context_norm = "batch"
        mixed_precision = cfg.get("mixed_precision", False) and torch.cuda.is_available()

    model = RAFTStereo(Args())

    # Load pretrained weights
    state = torch.load(checkpoint_path, map_location="cpu")
    # Handle DataParallel-wrapped checkpoints
    state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[Model] Missing keys ({len(missing)}): {missing[:5]}...")
    if unexpected:
        print(f"[Model] Unexpected keys ({len(unexpected)}): {unexpected[:5]}...")
    print("[Model] Loaded pretrained RAFT-Stereo weights.")

    # Inject LoRA
    rank    = cfg.get("lora_rank", 8)
    alpha   = cfg.get("lora_alpha", 16.0)
    targets = cfg.get("lora_target_modules", ["fnet", "cnet", "update_block"])

    model = inject_lora(model, rank=rank, alpha=alpha, target_modules=targets)

    stats = count_params(model)
    print(
        f"[LoRA] rank={rank}, alpha={alpha}, targets={targets}\n"
        f"       trainable={stats['trainable']:,} / total={stats['total']:,} "
        f"({stats['trainable_pct']:.2f}%)"
    )

    return model
