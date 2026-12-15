"""Opt-in LoRA and spatial grounding heads for FastWAM feasibility training."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    """Frozen original projection plus a zero-initialized low-rank update."""

    def __init__(self, base: nn.Linear, rank: int):
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        self.base.requires_grad_(False)
        self.rank = int(rank)
        # Float32 master adapters preserve small optimizer updates under BF16.
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original = self.base(x)
        update = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B)
        return original + update.to(original.dtype)


def add_video_attention_lora(video_expert: nn.Module, rank: int) -> None:
    for block in video_expert.blocks:
        for attention in (block.self_attn, block.cross_attn):
            for name in ("q", "k", "v", "o"):
                base = getattr(attention, name)
                if not isinstance(base, nn.Linear):
                    raise TypeError(f"Expected unadapted Linear at {name}, got {type(base)}")
                setattr(attention, name, LoRALinear(base, rank))


def spatial_head_logits(feature, head, grid_shape, subcells=4):
    """Unpack row-major (dy, dx) subcells within each spatial token."""
    h, w = grid_shape
    if feature.ndim != 3 or feature.shape[1] != h * w:
        raise ValueError("Grounding features must match the spatial token grid")
    if subcells not in (1, 4) or head.out_features != subcells * subcells:
        raise ValueError("Grounding head/subcell geometry differs")
    logits = head(feature.to(head.weight.dtype))
    # [batch, token_y, token_x, dy, dx] -> [batch, token_y, dy, token_x, dx]
    return logits.reshape(feature.shape[0], h, w, subcells, subcells).permute(
        0, 1, 3, 2, 4).reshape(feature.shape[0], h * subcells, w * subcells)


def grounding_loss(features, heads, layers, target, valid, grid_shape, weight=None, subcells=4):
    """Binary spatial localization on explicitly labeled, valid camera cells."""
    h, w = grid_shape
    expected = (features[0].shape[0], h * subcells, w * subcells)
    if len(features) != len(layers):
        raise ValueError("Missing grounding block outputs")
    if tuple(target.shape) != expected or tuple(valid.shape) != expected:
        raise ValueError(f"Grounding target/valid must both be {expected}; got {target.shape}/{valid.shape}")
    target = target.to(device=features[0].device, dtype=torch.float32)
    valid = valid.to(device=target.device, dtype=torch.bool)
    if not torch.isfinite(target).all() or ((target < 0) | (target > 1)).any():
        raise ValueError("Grounding labels must be finite and in [0,1]")
    if not valid.flatten(1).any(1).all():
        raise ValueError("Every sample needs explicitly valid grounding cells")
    if not ((target > 0) & valid).flatten(1).any(1).all():
        raise ValueError("Every sample needs a positive labeled target in the valid camera region")
    if weight is None:
        weight = valid.to(torch.float32)
    else:
        if tuple(weight.shape) != expected:
            raise ValueError(f"Grounding weights must be {expected}")
        weight = weight.to(device=target.device, dtype=torch.float32)
        if not torch.isfinite(weight).all() or (weight < 0).any():
            raise ValueError("Grounding weights must be finite and nonnegative")
        weight = weight * valid
    if not (weight.flatten(1).sum(1) > 0).all():
        raise ValueError("Every grounding sample needs positive weight")
    losses = []
    for layer, feature in zip(layers, features):
        logits = spatial_head_logits(feature, heads[str(layer)], grid_shape, subcells)
        pixel_loss = F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none")
        losses.append((pixel_loss * weight).flatten(1).sum(1) / weight.flatten(1).sum(1))
    return torch.stack(losses).mean()
