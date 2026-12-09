"""Small, readable implementations with explicit tensor and cache contracts.

These exercises are not a replacement for the GPU VLM experiment.
Run: python -m exercises.day1_primitives --output experiments/primitives.json
"""
from __future__ import annotations

import argparse
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def stable_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    shifted = x - x.amax(dim=dim, keepdim=True)
    exps = shifted.exp()
    return exps / exps.sum(dim=dim, keepdim=True)


def stable_cross_entropy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 2 or labels.shape != (logits.shape[0],):
        raise ValueError("Expected logits [B,C] and labels [B]")
    shifted = logits - logits.amax(dim=-1, keepdim=True)
    log_probs = shifted - shifted.logsumexp(dim=-1, keepdim=True)
    return -log_probs.gather(1, labels[:, None]).mean()


def rope(x: torch.Tensor, positions: torch.Tensor, base: float = 10000) -> torch.Tensor:
    """Interleaved pair convention: x [B,H,S,D], positions [S]."""
    if x.shape[-1] % 2 or positions.shape != (x.shape[-2],):
        raise ValueError("RoPE needs even head dimension and one position per token")
    inv_freq = base ** (-torch.arange(0, x.shape[-1], 2, device=x.device).float() / x.shape[-1])
    angles = positions.to(x.device).float()[:, None] * inv_freq
    c, s = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * c - odd * s, even * s + odd * c), -1).flatten(-2)


class GroupedQueryAttention(nn.Module):
    """Causal self-attention with compact, un-repeated KV cache.

    Cache: pair of [B,Hkv,S_cached,Dhead] tensors, after RoPE.
    Multi-token cached decoding uses absolute query positions in its mask.
    """
    def __init__(self, dim: int, heads: int, kv_heads: int, use_rope: bool = True):
        super().__init__()
        if min(dim, heads, kv_heads) <= 0 or dim % heads or heads % kv_heads:
            raise ValueError("dim must be divisible by heads; heads must be divisible by kv_heads")
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, dim // heads
        if use_rope and self.head_dim % 2:
            raise ValueError("RoPE requires even head_dim")
        self.use_rope = use_rope
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x, cache=None):
        b, s, _ = x.shape
        if s == 0:
            raise ValueError("Empty token sequence")
        q = self.q_proj(x).view(b, s, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, s, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.kv_heads, self.head_dim).transpose(1, 2)
        offset = 0
        if cache is not None:
            ck, cv = cache
            if ck.shape != cv.shape or ck.ndim != 4 or ck.shape[:2] != (b, self.kv_heads) or ck.shape[-1] != self.head_dim:
                raise ValueError("Invalid KV cache shape")
            offset = ck.shape[-2]
        positions = torch.arange(offset, offset + s, device=x.device)
        if self.use_rope:
            q, k = rope(q, positions), rope(k, positions)
        if cache is not None:
            k, v = torch.cat((ck, k), -2), torch.cat((cv, v), -2)
        new_cache = (k, v)
        groups = self.heads // self.kv_heads
        keys, values = k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1)
        logits = q @ keys.transpose(-1, -2) / math.sqrt(self.head_dim)
        allowed = torch.arange(k.shape[-2], device=x.device)[None, :] <= positions[:, None]
        weights = stable_softmax(logits.float().masked_fill(~allowed, float("-inf"))).to(q.dtype)
        output = (weights @ values).transpose(1, 2).contiguous().view(b, s, -1)
        return self.out_proj(output), new_cache


class CLIPLoss(nn.Module):
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / temperature)))

    def forward(self, image, text):
        if image.shape != text.shape or image.ndim != 2 or not len(image):
            raise ValueError("Paired nonempty embeddings [B,D] required")
        scale = self.logit_scale.clamp(max=math.log(100)).exp()
        logits = scale * (F.normalize(image, dim=-1) @ F.normalize(text, dim=-1).T)
        labels = torch.arange(len(image), device=image.device)
        return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


class SigLIPLoss(nn.Module):
    def __init__(self, temperature: float = 0.1, bias: float = -10):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / temperature)))
        self.bias = nn.Parameter(torch.tensor(float(bias)))

    def forward(self, image, text):
        if image.shape != text.shape or image.ndim != 2 or not len(image):
            raise ValueError("Paired nonempty embeddings [B,D] required")
        logits = self.logit_scale.exp() * (F.normalize(image, dim=-1) @ F.normalize(text, dim=-1).T) + self.bias
        labels = 2 * torch.eye(len(image), device=image.device, dtype=image.dtype) - 1
        return -F.logsigmoid(labels * logits).sum() / len(image)


class PatchEmbed(nn.Module):
    def __init__(self, patch_size=14, in_channels=3, dim=64):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, image):
        if image.shape[-2] % self.patch_size or image.shape[-1] % self.patch_size:
            raise ValueError("Image dimensions must be divisible by patch size; resize explicitly")
        return self.proj(image).flatten(2).transpose(1, 2)


def interpolate_position_embeddings(position, old_grid, new_grid, has_cls=True):
    """position [1, H_old*W_old + optional CLS, D]; CLS remains unchanged."""
    extra = int(has_cls)
    if position.shape[0] != 1 or position.shape[1] != math.prod(old_grid) + extra:
        raise ValueError("Position embedding and grid sizes disagree")
    grid = position[:, extra:].reshape(1, *old_grid, -1).permute(0, 3, 1, 2)
    resized = F.interpolate(grid.float(), size=new_grid, mode="bicubic", align_corners=False).to(position.dtype)
    resized = resized.permute(0, 2, 3, 1).reshape(1, math.prod(new_grid), -1)
    return torch.cat((position[:, :extra], resized), 1)


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank=4, alpha=8):
        super().__init__()
        if rank < 1:
            raise ValueError("rank must be positive")
        self.base = base.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=base.weight.dtype))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=base.weight.dtype))
        nn.init.normal_(self.a, std=0.02)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b) * self.scale


def train_accumulated(model, batches, *, device="cpu", epochs=1, accumulation=2, lr=0.01, warmup_steps=2):
    """Sample-weighted accumulation including a partial final group.

    BF16 autocast is used only on CUDA; no CUDA run is implied by CPU results.
    BF16 does not need FP16's GradScaler. The scheduler advances per optimizer step.
    """
    if not batches or accumulation < 1 or epochs < 1:
        raise ValueError("Nonempty batches, epochs and accumulation required")
    device = torch.device(device)
    if device.type == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("CUDA BF16 unavailable")
    model.to(device).train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)
    total_steps = math.ceil(len(batches) / accumulation) * epochs
    warmup_steps = min(warmup_steps, max(0, total_steps - 1))

    def schedule(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    history = []
    for epoch in range(epochs):
        for start in range(0, len(batches), accumulation):
            group = batches[start:start + accumulation]
            samples = sum(len(labels) for _, labels in group)
            if samples == 0:
                raise ValueError("Empty batch group")
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for features, labels in group:
                with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    loss = F.cross_entropy(model(features.to(device)), labels.to(device), reduction="sum") / samples
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                loss.backward()
                loss_sum += loss.detach().float().item()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            actual_lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            history.append({"epoch": epoch, "step": len(history) + 1, "loss": loss_sum, "lr": actual_lr, "grad_norm": float(grad_norm), "samples": samples})
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Refusing to overwrite an existing experiment; choose a new output")
    torch.manual_seed(42)
    features = torch.randn(128, 8)
    labels = (features[:, 0] + features[:, 1] > 0).long()
    batches = list(zip(features.split(19), labels.split(19)))
    model = nn.Linear(8, 2)
    history = train_accumulated(model, batches, device=args.device, epochs=20, accumulation=3, lr=0.03)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"kind": "synthetic_primitives_smoke", "not_vlm_training": True,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "seed": 42, "python": platform.python_version(),
        "torch": torch.__version__, "device": args.device, "history": history}, indent=2), encoding="utf-8")
    print(json.dumps({"steps": len(history), "first_loss": history[0]["loss"], "last_loss": history[-1]["loss"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
