"""采样器模块：支持 Greedy / Temperature / Top-K / Top-P (Nucleus) Sampling。

设计原则：
- 纯 GPU 向量化实现，支持批量 logits (B, V) 与可复现随机数生成器 `torch.Generator`；
- `temperature == 0.0` 时走零开销 Greedy `argmax`，与前序对拍基线 100% 一致。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class SamplingParams:
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    seed: Optional[int] = None


def sample_next_tokens(
    logits: torch.Tensor,
    params: Optional[SamplingParams] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """从 (B, V) logits 采样下一批 token IDs，返回 (B,) int64 GPU Tensor。"""
    if params is None or params.temperature <= 0.0:
        return torch.argmax(logits, dim=-1)

    # 在 FP32 下做温度缩放与 softmax，避免 FP16 溢出
    scaled = logits.to(torch.float32) / params.temperature  # (B, V)

    # 1. Top-K 过滤
    if params.top_k > 0 and params.top_k < scaled.shape[-1]:
        kth_vals = torch.topk(scaled, params.top_k, dim=-1).values[:, -1:]
        scaled = torch.where(scaled < kth_vals, torch.full_like(scaled, -float("inf")), scaled)

    # 2. Top-P (Nucleus) 过滤
    if 0.0 < params.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        # 保留累计概率刚超过 top_p 的那个边界 token（右移 1 位）
        remove_mask = (cum_probs - sorted_probs) > params.top_p
        sorted_logits = sorted_logits.masked_fill(remove_mask, -float("inf"))
        scaled = torch.empty_like(scaled).scatter_(-1, sorted_indices, sorted_logits)

    probs = torch.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
