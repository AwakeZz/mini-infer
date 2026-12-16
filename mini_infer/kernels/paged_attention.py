"""Stage 2: Multi-Batch + GQA + Split-KV + LSE Merge Triton PagedAttention。

改造自 ops-lab 中的 19_paged_attention.py（分页间接寻址 + 零 .item() 同步）
与 17_gqa_decode.py（GQA 同组 Q head 复用 K/V 访存），并扩展为支持 Multi-Batch。

张量布局：
    q            : (B, HQ, D)           fp16   Decode 阶段每条序列 1 个新 token 的 Query
    k_cache      : (NB, HKV, BS, D)     fp16   分页物理块池（NB 块, HKV 个 KV head, 每块 BS token）
    v_cache      : (NB, HKV, BS, D)     fp16
    block_tables : (B, max_num_blocks)  int32  逻辑块号 -> 物理块号映射表
    seqlens      : (B,)                 int32  每条序列当前有效 KV 长度（设备端 Tensor，绝不 .item()）
    out          : (B, HQ, D)           fp16   输出结果

关键设计亮点（面试高频考点）：
1. GQA 带宽复用：grid=(B, HKV, NSPLIT)，同一个 program 内一次性加载同一 KV head 对应的
   GROUP (= HQ // HKV = 7) 个 Q head，K/V 物理块只从 HBM 读一次，在寄存器中复用 7 次。
2. 非 2 的幂 GROUP=7 处理：Qwen2.5-0.5B 中 HQ=14, HKV=2 -> GROUP=7，而 Triton `tl.dot`
   要求矩阵维度 >= 16。我们将 M 维 pad 到 BM = max(16, next_pow2(GROUP)) = 16，用 mask 兜住多余行，
   既走 Tensor Core 又零额外分支。
3. 零 CPU-GPU 同步：热路径绝不调用 `seqlens.item()` 或 `seqlens.max().item()`；
   NSPLIT 由静态元数据 `block_tables.shape[1]` 决定，真实 `seqlen` 在 Kernel 内部由
   `tl.load(seqlens_ptr + pid_b)` 读取。天然兼容 Stage 4 的 CUDA Graph！
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


# Workspace 缓冲区缓存：按 (B, nsplit, HQ, D, device) 复用，避免热路径反复 malloc
_WORKSPACE_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_workspace(
    batch_size: int,
    nsplit: int,
    num_q_heads: int,
    head_dim: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (batch_size, nsplit, num_q_heads, head_dim, device)
    buf = _WORKSPACE_CACHE.get(key)
    if buf is None:
        # partial_o: (B, NSPLIT, HQ, D) fp32, partial_lse: (B, NSPLIT, HQ) fp32
        partial_o = torch.empty((batch_size, nsplit, num_q_heads, head_dim), device=device, dtype=torch.float32)
        partial_lse = torch.empty((batch_size, nsplit, num_q_heads), device=device, dtype=torch.float32)
        _WORKSPACE_CACHE[key] = buf = (partial_o, partial_lse)
    return buf


@triton.jit
def _paged_gqa_split_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    bt_ptr,
    seqlens_ptr,
    op_ptr,
    lse_ptr,
    # strides
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_ks, stride_kd,
    stride_bt_b, stride_bt_blk,
    stride_op_b, stride_op_s, stride_op_h, stride_op_d,
    stride_lse_b, stride_lse_s, stride_lse_h,
    # runtime scalars
    scale,
    # compile-time constants
    GROUP: tl.constexpr,
    BM: tl.constexpr,
    BS: tl.constexpr,
    BD: tl.constexpr,
    D: tl.constexpr,
    NSPLIT: tl.constexpr,
):
    """Phase 1: 对每条序列的逻辑块切分为 NSPLIT 段，每段内做 Online Softmax + 分页间接寻址。"""
    pid_b = tl.program_id(0)   # batch 索引
    pid_kv = tl.program_id(1)  # kv head 索引 (0 .. HKV-1)
    pid_s = tl.program_id(2)   # split 段索引 (0 .. NSPLIT-1)

    offs_g = tl.arange(0, BM)  # (BM,) 其中前 GROUP 个有效
    offs_d = tl.arange(0, BD)  # (BD,)
    offs_b = tl.arange(0, BS)  # (BS,)

    mask_g = offs_g < GROUP
    mask_d = offs_d < D

    # GPU 端读取当前序列的真实有效长度（零 CPU-GPU 同步）
    seqlen = tl.load(seqlens_ptr + pid_b)
    nlb = tl.cdiv(seqlen, BS)
    per = tl.cdiv(nlb, NSPLIT)
    b0 = pid_s * per
    b1 = tl.minimum(b0 + per, nlb)

    # 加载该 KV head 对应的 GROUP 个 Q head: (BM, BD)
    q_head_ids = pid_kv * GROUP + offs_g
    q_ptrs = q_ptr + pid_b * stride_qb + q_head_ids[:, None] * stride_qh + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=mask_g[:, None] & mask_d[None, :], other=0.0)

    # Online Softmax 状态（FP32 累加防溢出）
    m_i = tl.full((BM,), -float("inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, BD), tl.float32)

    bt_row_ptr = bt_ptr + pid_b * stride_bt_b
    k_head_base = k_cache_ptr + pid_kv * stride_kh
    v_head_base = v_cache_ptr + pid_kv * stride_kh

    for blk in range(b0, b1):
        # 核心：查 block_table 做逻辑块 -> 物理块间接寻址
        phys = tl.load(bt_row_ptr + blk * stride_bt_blk)
        offs_t = blk * BS + offs_b
        mask_t = offs_t < seqlen

        # 物理块 (BS, BD) 只读一次，供组内全部 GROUP 个 Q head 复用
        kv_offs = phys * stride_kb + offs_b[:, None] * stride_ks + offs_d[None, :] * stride_kd
        kv_mask = mask_t[:, None] & mask_d[None, :]
        k = tl.load(k_head_base + kv_offs, mask=kv_mask, other=0.0)
        v = tl.load(v_head_base + kv_offs, mask=kv_mask, other=0.0)

        # qk: (BM, BS) = q (BM, BD) @ k^T (BD, BS)
        qk = tl.dot(q, tl.trans(k)) * scale
        qk = tl.where(mask_t[None, :], qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        # 空块防御：若 m_new 仍为 -inf，避免 (-inf) - (-inf) = NaN
        m_safe = tl.where(m_new > -float("inf"), m_new, 0.0)
        alpha = tl.exp(m_i - m_safe)
        p = tl.where(mask_t[None, :], tl.exp(qk - m_safe[:, None]), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(tl.float16), v, acc)
        m_i = m_new

    # 归一化本段输出并写回 partial_o / partial_lse
    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    o = acc / l_safe[:, None]
    lse = tl.where(l_i > 0.0, m_i + tl.log(l_safe), -float("inf"))

    op_ptrs = (
        op_ptr
        + pid_b * stride_op_b
        + pid_s * stride_op_s
        + q_head_ids[:, None] * stride_op_h
        + offs_d[None, :] * stride_op_d
    )
    tl.store(op_ptrs, o, mask=mask_g[:, None] & mask_d[None, :])

    lse_ptrs = lse_ptr + pid_b * stride_lse_b + pid_s * stride_lse_s + q_head_ids * stride_lse_h
    tl.store(lse_ptrs, lse, mask=mask_g)


@triton.jit
def _paged_gqa_merge_kernel(
    op_ptr,
    lse_ptr,
    out_ptr,
    stride_op_b, stride_op_s, stride_op_h, stride_op_d,
    stride_lse_b, stride_lse_s, stride_lse_h,
    stride_ob, stride_oh, stride_od,
    D: tl.constexpr,
    BD: tl.constexpr,
    NSPLIT: tl.constexpr,
    NSP: tl.constexpr,
):
    """Phase 2: 对每个 (batch, q_head) 跨 NSPLIT 段按 LSE 加权合并，写回 FP16 输出。"""
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)

    offs_s = tl.arange(0, NSP)
    offs_d = tl.arange(0, BD)
    mask_s = offs_s < NSPLIT
    mask_d = offs_d < D

    lse_all = tl.load(
        lse_ptr + pid_b * stride_lse_b + offs_s * stride_lse_s + pid_h * stride_lse_h,
        mask=mask_s,
        other=-float("inf"),
    )  # (NSP,)
    M = tl.max(lse_all, axis=0)
    M = tl.where(M > -float("inf"), M, 0.0)
    w = tl.where(mask_s, tl.exp(lse_all - M), 0.0)  # (NSP,)

    op_all = tl.load(
        op_ptr
        + pid_b * stride_op_b
        + offs_s[:, None] * stride_op_s
        + pid_h * stride_op_h
        + offs_d[None, :] * stride_op_d,
        mask=mask_s[:, None] & mask_d[None, :],
        other=0.0,
    )  # (NSP, BD)

    num = tl.sum(op_all * w[:, None], axis=0)  # (BD,)
    den = tl.sum(w, axis=0)
    den = tl.where(den > 0.0, den, 1.0)
    out = (num / den).to(tl.float16)

    tl.store(
        out_ptr + pid_b * stride_ob + pid_h * stride_oh + offs_d * stride_od,
        out,
        mask=mask_d,
    )


def paged_attention_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seqlens: torch.Tensor,
    out: torch.Tensor | None = None,
    nsplit: int | None = None,
) -> torch.Tensor:
    """执行 Multi-Batch GQA PagedAttention（Split-KV + LSE Merge）。

    Args:
        q            : (B, HQ, D) fp16
        k_cache      : (NB, HKV, BS, D) fp16
        v_cache      : (NB, HKV, BS, D) fp16
        block_tables : (B, max_num_blocks) int32
        seqlens      : (B,) int32 (GPU tensor)
        out          : 可选预分配输出 (B, HQ, D) fp16
        nsplit       : 可选固定切分段数（CUDA Graph 模式下建议固定）
    """
    B, HQ, D = q.shape
    _, HKV, BS, _ = k_cache.shape
    assert HQ % HKV == 0, f"HQ={HQ} 必须能被 HKV={HKV} 整除"
    GROUP = HQ // HKV
    BM = max(16, triton.next_power_of_2(GROUP))
    BD = triton.next_power_of_2(D)
    scale = 1.0 / (D ** 0.5)

    if out is None:
        out = torch.empty_like(q)

    # 由静态元数据决定 NSPLIT（零 CPU-GPU 同步！绝不读 seqlens.item()）
    if nsplit is None:
        max_blks = max(1, block_tables.shape[1])
        nsm = torch.cuda.get_device_properties(q.device).multi_processor_count
        # 目标：让 B * HKV * nsplit 尽量填满 GPU 的 SM（3050 Ti = 20 SMs）
        target = triton.cdiv(nsm * 2, max(1, B * HKV))
        nsplit = max(1, min(max_blks, triton.next_power_of_2(target), 16))
    nsp = triton.next_power_of_2(nsplit)

    op, lse = _get_workspace(B, nsplit, HQ, D, q.device)

    _paged_gqa_split_kernel[(B, HKV, nsplit)](
        q, k_cache, v_cache, block_tables, seqlens, op, lse,
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        block_tables.stride(0), block_tables.stride(1),
        op.stride(0), op.stride(1), op.stride(2), op.stride(3),
        lse.stride(0), lse.stride(1), lse.stride(2),
        scale,
        GROUP=GROUP,
        BM=BM,
        BS=BS,
        BD=BD,
        D=D,
        NSPLIT=nsplit,
        num_warps=4,
        num_stages=2,
    )

    _paged_gqa_merge_kernel[(B, HQ)](
        op, lse, out,
        op.stride(0), op.stride(1), op.stride(2), op.stride(3),
        lse.stride(0), lse.stride(1), lse.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        D=D,
        BD=BD,
        NSPLIT=nsplit,
        NSP=nsp,
        num_warps=4,
    )
    return out
