"""Stage 3: Triton 融合算子 — Fused Residual Add + RMSNorm。

改造自 ops-lab/kernels/07_layernorm.py（单趟归约思路）。

为什么要融合 Residual Add + RMSNorm（面试高频考点）：
- 非融合写法：
    1) Kernel 1: h = x + residual   （读 x, residual；写 h）
    2) Kernel 2: y = rmsnorm(h, w)  （再读 h, w；写 y）
    总 HBM 访存 = 5 * N * sizeof(fp16) + 2 次 Kernel Launch
- 融合写法（本算子）：
    单 Kernel 一次读入 x, residual, w；在寄存器内完成 FP32 加法 + 平方均值归约 + 归一化，
    同时写出更新后的 residual_out (= x + residual) 与归一化结果 y：
    总 HBM 访存 = 4 * N * sizeof(fp16) + 1 次 Kernel Launch（省 20% 显存流量 + 减半启动开销）

Qwen2.5-0.5B 中 hidden_size = 896，BLOCK_N = next_pow2(896) = 1024，单行完全装入寄存器。
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    stride_x,
    stride_o,
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    """独立 RMSNorm（用于第 0 层无 residual 输入时），内部 FP32 归约，FP16 读写。"""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    # 单趟计算均方值（mask 外的 0 不影响 sum，除以真实 N）
    mean_sq = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(mean_sq + eps)
    y = (x * rstd).to(tl.float16) * w.to(tl.float16)

    tl.store(out_ptr + row * stride_o + offs, y, mask=mask)


@triton.jit
def _fused_add_rmsnorm_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    res_out_ptr,
    stride_x,
    stride_r,
    stride_o,
    stride_ro,
    N,
    eps,
    BLOCK_N: tl.constexpr,
):
    """Fused Residual Add + RMSNorm：
        res_out = x + residual
        out     = rmsnorm(res_out) * weight
    """
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N

    x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(res_ptr + row * stride_r + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    # 1. 残差相加（先按 FP16 语义对齐后写回 res_out，保证与非融合路径数值一致）
    h_fp16 = (x + r).to(tl.float16)
    tl.store(res_out_ptr + row * stride_ro + offs, h_fp16, mask=mask)

    # 2. 直接在寄存器中用 h 计算 RMSNorm，零二次 HBM 读取
    h = h_fp16.to(tl.float32)
    mean_sq = tl.sum(h * h, axis=0) / N
    rstd = tl.rsqrt(mean_sq + eps)
    y = (h * rstd).to(tl.float16) * w.to(tl.float16)

    tl.store(out_ptr + row * stride_o + offs, y, mask=mask)


def rmsnorm_triton(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Triton RMSNorm，支持任意前导维度 (..., H)。"""
    orig_shape = x.shape
    N = orig_shape[-1]
    x_2d = x.contiguous().view(-1, N)
    M = x_2d.shape[0]
    out = torch.empty_like(x_2d)

    BLOCK_N = triton.next_power_of_2(N)
    _rmsnorm_kernel[(M,)](
        x_2d, weight, out,
        x_2d.stride(0), out.stride(0),
        N, eps,
        BLOCK_N=BLOCK_N,
        num_warps=4,
    )
    return out.view(orig_shape)


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Triton Fused Add + RMSNorm，返回 (normed, updated_residual)。"""
    orig_shape = x.shape
    N = orig_shape[-1]
    x_2d = x.contiguous().view(-1, N)
    r_2d = residual.contiguous().view(-1, N)
    M = x_2d.shape[0]

    out = torch.empty_like(x_2d)
    res_out = torch.empty_like(r_2d)

    BLOCK_N = triton.next_power_of_2(N)
    _fused_add_rmsnorm_kernel[(M,)](
        x_2d, r_2d, weight, out, res_out,
        x_2d.stride(0), r_2d.stride(0), out.stride(0), res_out.stride(0),
        N, eps,
        BLOCK_N=BLOCK_N,
        num_warps=4,
    )
    return out.view(orig_shape), res_out.view(orig_shape)
