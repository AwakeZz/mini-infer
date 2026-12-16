"""Stage 5 附带小融合：Fused SiLU * Mul（SwiGLU 激活融合）。

将 MLP 中的 `F.silu(gate) * up` 合并为单次 HBM 读写（读 gate/up 各 1 次，写 out 1 次），
消除中间 `silu(gate)` 张量落盘，每层减少 1 次 Kernel Launch（24 层共减 24 次）。
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_silu_mul_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements

    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    silu_g = g * tl.sigmoid(g)
    out = (silu_g * u).to(tl.float16)
    tl.store(out_ptr + offs, out, mask=mask)


def fused_silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    assert gate.shape == up.shape
    g_c = gate.contiguous()
    u_c = up.contiguous()
    out = torch.empty_like(g_c)
    n = g_c.numel()
    BLOCK_SIZE = 1024
    _fused_silu_mul_kernel[(triton.cdiv(n, BLOCK_SIZE),)](
        g_c, u_c, out, n, BLOCK_SIZE=BLOCK_SIZE, num_warps=4
    )
    return out
