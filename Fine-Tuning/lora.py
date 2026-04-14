"""
LoRA (Low-Rank Adaptation) for Conv2d and Linear layers.
Supports injection into RAFT-Stereo's feature encoder, context network, and update operator.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class LoRAConv2d(nn.Module):
    """LoRA wrapper for Conv2d layers."""

    def __init__(self, conv: nn.Conv2d, rank: int, alpha: float):
        super().__init__()
        self.conv = conv
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        in_channels = conv.in_channels
        out_channels = conv.out_channels
        kernel_size = conv.kernel_size[0] if isinstance(conv.kernel_size, tuple) else conv.kernel_size

        # LoRA A: projects down to rank, B: projects back up
        self.lora_A = nn.Parameter(torch.zeros(rank, in_channels, kernel_size, kernel_size))
        self.lora_B = nn.Parameter(torch.zeros(out_channels, rank, 1, 1))

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        # Freeze base conv
        for param in self.conv.parameters():
            param.requires_grad = False

    def forward(self, x):
        base_out = self.conv(x)
        # LoRA path: x -> lora_A conv -> lora_B conv
        lora_out = F.conv2d(
            x,
            self.lora_A,
            stride=self.conv.stride,
            padding=self.conv.padding,
            dilation=self.conv.dilation,
            groups=self.conv.groups,
        )
        lora_out = F.conv2d(
            lora_out,
            self.lora_B,
            stride=1,
            padding=0,
            dilation=1,
            groups=1,
        )
        return base_out + self.scaling * lora_out
        

class LoRALinear(nn.Module):
    """LoRA wrapper for Linear layers (used in GRU internals)."""

    def __init__(self, linear: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.linear = linear
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        self.lora_A = nn.Parameter(torch.zeros(rank, linear.in_features))
        self.lora_B = nn.Parameter(torch.zeros(linear.out_features, rank))

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        for param in self.linear.parameters():
            param.requires_grad = False

    def forward(self, x):
        return self.linear(x) + self.scaling * F.linear(F.linear(x, self.lora_A), self.lora_B)


def inject_lora(module: nn.Module, rank: int, alpha: float, target_modules: list[str]) -> nn.Module:
    """
    Recursively inject LoRA into a module, targeting specific submodule names.

    Args:
        module: The model to inject into.
        rank: LoRA rank (e.g. 4, 8, 16).
        alpha: LoRA alpha scaling factor.
        target_modules: List of submodule name substrings to target (e.g. ['encoder', 'update_block']).
    
    Returns:
        Module with LoRA layers injected and base weights frozen.
    """

    def _should_inject(name: str) -> bool:
        return any(t in name for t in target_modules)

    def _inject_recursive(parent: nn.Module, prefix: str = ""):
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name

            if _should_inject(full_name):
                if isinstance(child, nn.Conv2d) and child.kernel_size[0] > 0:
                    setattr(parent, child_name, LoRAConv2d(child, rank, alpha))
                elif isinstance(child, nn.Linear):
                    setattr(parent, child_name, LoRALinear(child, rank, alpha))
                else:
                    _inject_recursive(child, full_name)
            else:
                _inject_recursive(child, full_name)

    # Freeze everything first
    for param in module.parameters():
        param.requires_grad = False

    _inject_recursive(module)
    return module


def get_lora_params(model: nn.Module) -> list:
    """Return only LoRA parameters (the ones that require grad)."""
    return [p for p in model.parameters() if p.requires_grad]


def count_params(model: nn.Module) -> dict:
    """Report trainable vs total param counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "trainable_pct": 100 * trainable / total if total > 0 else 0,
    }


def save_lora_weights(model: nn.Module, path: str):
    """Save only the LoRA adapter weights (very lightweight checkpoint)."""
    lora_state = {k: v for k, v in model.state_dict().items() if "lora_" in k}
    torch.save(lora_state, path)
    print(f"Saved {len(lora_state)} LoRA tensors to {path}")


def load_lora_weights(model: nn.Module, path: str):
    """Load LoRA adapter weights into an already-injected model."""
    lora_state = torch.load(path, map_location="cpu")
    missing, unexpected = model.load_state_dict(lora_state, strict=False)
    print(f"Loaded LoRA weights. Missing: {len(missing)}, Unexpected: {len(unexpected)}")
    return model
