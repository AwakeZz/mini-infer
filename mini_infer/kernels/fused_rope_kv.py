"""Stage 3: Triton 融合算子 — Fused RoPE + Paged KV Cache 原地写入。

为什么要融合 RoPE + KV Cache 写入（面试高频考点）：
- 非融合 PyTorch 写法每层需要启动 10+ 个零碎小算子：
    cos/sin 索引查表 (2) -> transpose (2) -> rotate_half 切片拼接 (4) -> 乘加 (4)
    -> reshape (2) -> slot_mapping 除法取模索引写 K/V Cache (2+)
  24 层合计超过 240 次小 Kernel Launch，在 Decode 单 token 场景下 Python/CPU 发射开销巨大！
- 融合写法（本算子）：
  1 个 Triton Kernel 完成全部工作：
    1) 按 token 索引 `pid` 读取 `pos = position_ids[pid]` 与 `slot = slot_mapping[pid]`；
    2) 只从 HBM 读一次该位置的 `cos[pos, :D/2]`、`sin[pos, :D/2]`（NeoX 前后半维共享同一组 cos/sin）；
    3) 对全部 HQ 个 Q head 原地施加 RoPE 旋转写回 `q`；
    4) 对全部 HKV 个 K head 施加 RoPE 旋转后，连同 V 一起直接写入分页池 `k_cache[phys, :, off, :]` / `v_cache[phys, :, off, :]`。

全设备端寻址（零 `.item()` 同步），天然支持 Stage 4 CUDA Graph！
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_rope_kv_write_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    slot_ptr,
    k_cache_ptr,
    v_cache_ptr,
    # strides
    stride_qt, stride_qh, stride_qd,
    stride_kt, stride_kh, stride_kd,
    stride_vt, stride_vh, stride_vd,
    stride_cos_t, stride_cos_d,
    stride_kc_b, stride_kc_h, stride_kc_s, stride_kc_d,
    # compile-time constants
    HQ: tl.constexpr,
    HKV: tl.constexpr,
    HALF_D: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    """每个 program 负责 1 个 token 的全部 Q head RoPE + 全部 KV head RoPE & Paged Write。"""
    pid = tl.program_id(0)

    pos = tl.load(pos_ptr + pid)
    slot = tl.load(slot_ptr + pid)
    phys_blk = slot // PAGE_SIZE
    blk_off = slot % PAGE_SIZE

    offs_h = tl.arange(0, HALF_D)  # 0 .. D/2 - 1 (Qwen2.5 D=64 -> HALF_D=32, 恰好是 2 的幂)

    # cos_cache / sin_cache 前半段与后半段相同（emb = cat([freqs, freqs])），只需加载前 HALF_D 个
    cos = tl.load(cos_ptr + pos * stride_cos_t + offs_h * stride_cos_d).to(tl.float32)
    sin = tl.load(sin_ptr + pos * stride_cos_t + offs_h * stride_cos_d).to(tl.float32)

    # ---- 1. 对所有 HQ 个 Q head 原地做 RoPE ----
    q_tok_base = q_ptr + pid * stride_qt
    for h in tl.static_range(HQ):
        q_head_ptr = q_tok_base + h * stride_qh
        q1 = tl.load(q_head_ptr + offs_h * stride_qd).to(tl.float32)
        q2 = tl.load(q_head_ptr + (offs_h + HALF_D) * stride_qd).to(tl.float32)
        out1 = (q1 * cos - q2 * sin).to(tl.float16)
        out2 = (q2 * cos + q1 * sin).to(tl.float16)
        tl.store(q_head_ptr + offs_h * stride_qd, out1)
        tl.store(q_head_ptr + (offs_h + HALF_D) * stride_qd, out2)

    # ---- 2. 对所有 HKV 个 K head 做 RoPE，并与 V 一起直接写入 Paged KV Cache ----
    k_tok_base = k_ptr + pid * stride_kt
    v_tok_base = v_ptr + pid * stride_vt
    kc_base = k_cache_ptr + phys_blk * stride_kc_b + blk_off * stride_kc_s
    vc_base = v_cache_ptr + phys_blk * stride_kc_b + blk_off * stride_kc_s

    for h in tl.static_range(HKV):
        k_head_ptr = k_tok_base + h * stride_kh
        v_head_ptr = v_tok_base + h * stride_vh
        kc_head_ptr = kc_base + h * stride_kc_h
        vc_head_ptr = vc_base + h * stride_kc_h

        k1 = tl.load(k_head_ptr + offs_h * stride_kd).to(tl.float32)
        k2 = tl.load(k_head_ptr + (offs_h + HALF_D) * stride_kd).to(tl.float32)
        k_out1 = (k1 * cos - k2 * sin).to(tl.float16)
        k_out2 = (k2 * cos + k1 * sin).to(tl.float16)

        tl.store(kc_head_ptr + offs_h * stride_kc_d, k_out1)
        tl.store(kc_head_ptr + (offs_h + HALF_D) * stride_kc_d, k_out2)

        v1 = tl.load(v_head_ptr + offs_h * stride_vd)
        v2 = tl.load(v_head_ptr + (offs_h + HALF_D) * stride_vd)
        tl.store(vc_head_ptr + offs_h * stride_kc_d, v1)
        tl.store(vc_head_ptr + (offs_h + HALF_D) * stride_kc_d, v2)


def fused_rope_and_write_kv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    position_ids: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> None:
    """原地对 q 施加 RoPE，并对 k 施加 RoPE 后将 k/v 直接写入 Paged KV Cache。

    Args:
        q            : (N, HQ, D) fp16（原地修改）
        k, v         : (N, HKV, D) fp16
        cos_cache    : (max_seq_len, D) fp16
        sin_cache    : (max_seq_len, D) fp16
        position_ids : (N,) int64/int32
        slot_mapping : (N,) int32
        k_cache      : (NB, HKV, BS, D) fp16
        v_cache      : (NB, HKV, BS, D) fp16
    """
    N, HQ, D = q.shape
    HKV = k.shape[1]
    HALF_D = D // 2
    PAGE_SIZE = k_cache.shape[2]
    assert HALF_D & (HALF_D - 1) == 0, f"HALF_D={HALF_D} 必须是 2 的幂"

    _fused_rope_kv_write_kernel[(N,)](
        q, k, v,
        cos_cache, sin_cache,
        position_ids, slot_mapping,
        k_cache, v_cache,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        cos_cache.stride(0), cos_cache.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        HQ=HQ,
        HKV=HKV,
        HALF_D=HALF_D,
        PAGE_SIZE=PAGE_SIZE,
        num_warps=2,
    )
