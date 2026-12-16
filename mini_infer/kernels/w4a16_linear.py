"""Stage 5: W4A16 权重量化（Group-wise INT4）+ 手写 Triton 反量化融合 GEMV/GEMM 算子。

核心设计（对标 Marlin / AWQ / GPTQ 思路，面向 RTX 3050 Ti sm_86）：
1. 离线 Group-wise 非对称 INT4 量化（group_size = 128）：
   - 将每个线性层权重 W (N, K) FP16 沿 K 维按每 128 个元素分为一组；
   - 计算每组的 scale = (max - min) / 15、zero = -min / scale（保留为 FP16，避免整数 zero 舍入误差）；
   - 量化值 q = clamp(round(W / scale + zero), 0, 15) ∈ [0, 15]（4-bit 无符号整数）；
   - **压缩打包布局**：沿 K 维将连续 8 个 4-bit 权重打包进 1 个 `int32`，
     张量形状为 `qweight: (K // 8, N) int32`（最内维为 N！）。
     理由：Kernel 按 N 维切块加载时，同一 Warp 内相邻线程访问相邻的 N 列，
     实现 100% 合并访存（Coalesced Memory Access）；
   - 压缩比：FP16 (16 bit) -> INT4 (4 bit) + 2*FP16/128 (0.25 bit) = 4.25 bit/param（~3.76x 显存与带宽压缩）。

2. 单 Triton Kernel 融合解包 + 反量化 + 矩阵乘（W4A16）：
   - 绝不将反量化后的 FP16 权重写回 HBM！
   - 在寄存器内用位移与掩码 `(qw >> shifts) & 0xF` 解包出 8 个 INT4，
     就地乘 `scale` 减 `zero` 还原为 FP16 权重块，直接送入 Ampere Tensor Core (`tl.dot`) 累加；
   - 支持 Split-K（当 M 较小且 N 较小时切分 K 维打满 20 个 SM），全设备端计算、零 `.item()` 同步，
     天然兼容 Stage 4 的 CUDA Graph！
"""

from __future__ import annotations

import torch
import torch.nn as nn
import triton
import triton.language as tl


def quantize_weight_w4a16(
    weight: torch.Tensor,
    group_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """将 FP16 权重 W (N, K) 量化并打包为 W4A16 格式。

    Args:
        weight     : (N, K) fp16/fp32，线性层原始权重
        group_size : 沿 K 维的分组大小（Qwen2.5-0.5B 所有 K 均为 128 的整数倍）
    Returns:
        qweight : (K // 8, N) int32，每 1 个 int32 打包沿 K 维连续 8 个 uint4
        scales  : (K // group_size, N) fp16
        zeros   : (K // group_size, N) fp16（反量化公式: w = (q - zero) * scale）
    """
    N, K = weight.shape
    assert K % group_size == 0, f"K={K} 必须是 group_size={group_size} 的整数倍"
    assert group_size % 8 == 0, "group_size 必须是 8 的整数倍"

    # 转置为 (K, N) 并在 FP32 下求每组 min/max
    w_kn = weight.detach().to(torch.float32).t().contiguous()  # (K, N)
    num_groups = K // group_size
    w_grp = w_kn.view(num_groups, group_size, N)  # (G, gs, N)

    w_min = w_grp.amin(dim=1)  # (G, N)
    w_max = w_grp.amax(dim=1)  # (G, N)

    # 非对称量化到 [0, 15]：w ≈ (q - zero) * scale
    scales = ((w_max - w_min) / 15.0).clamp(min=1e-8)          # (G, N) fp32
    zeros = (-w_min / scales)                                  # (G, N) fp32

    q = torch.round(w_grp / scales[:, None, :] + zeros[:, None, :]).clamp(0, 15).to(torch.int32)
    q = q.view(K // 8, 8, N)  # (K//8, 8, N)

    # 将 8 个 4-bit 打包进 1 个 int32：低 4 位放第 0 个，高 4 位放第 7 个
    shifts = torch.arange(8, device=weight.device, dtype=torch.int32) * 4  # (8,)
    qweight = torch.sum(q << shifts[None, :, None], dim=1, dtype=torch.int32).contiguous()  # (K//8, N)

    return qweight, scales.to(torch.float16).contiguous(), zeros.to(torch.float16).contiguous()


def dequantize_weight_w4a16(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """PyTorch 参考反量化（仅用于单元测试对拍），返回还原的 W (N, K) fp32。"""
    K_pack, N = qweight.shape
    K = K_pack * 8
    shifts = torch.arange(8, device=qweight.device, dtype=torch.int32) * 4
    q = ((qweight[:, None, :] >> shifts[None, :, None]) & 0xF).reshape(K, N).to(torch.float32)
    num_groups = K // group_size
    w_kn = (q.view(num_groups, group_size, N) - zeros.float()[:, None, :]) * scales.float()[:, None, :]
    return w_kn.view(K, N).t().contiguous()


@triton.jit
def _w4a16_matmul_kernel(
    a_ptr,
    qw_ptr,
    scales_ptr,
    zeros_ptr,
    bias_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am, stride_ak,
    stride_qwk, stride_qwn,
    stride_sk, stride_sn,
    stride_cm, stride_cn,
    HAS_BIAS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """W4A16 反量化融合矩阵乘：C[M, N] = A[M, K] @ dequant(QW[K//8, N]) + bias[N]。

    当 SPLIT_K > 1 时，使用 atomic_add 累加到 FP32 输出缓冲后再转回 FP16，
    以在 Decode 小 M 场景下打满 RTX 3050 Ti 的 20 个 SM。
    """
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N

    # BLOCK_K 必须是 8 的整数倍且整除 GROUP_SIZE（默认 BLOCK_K = 64, GROUP_SIZE = 128）
    PACK_K: tl.constexpr = BLOCK_K // 8
    offs_kp = tl.arange(0, PACK_K)
    offs_k = tl.arange(0, BLOCK_K)
    shifts = tl.arange(0, 8) * 4

    num_k_tiles = tl.cdiv(K, BLOCK_K)
    tiles_per_split = tl.cdiv(num_k_tiles, SPLIT_K)
    tile_start = pid_k * tiles_per_split
    tile_end = tl.minimum(tile_start + tiles_per_split, num_k_tiles)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for kt in range(tile_start, tile_end):
        k_base = kt * BLOCK_K
        kp_base = k_base // 8
        grp_id = k_base // GROUP_SIZE

        # 1. 加载激活块 A: (BLOCK_M, BLOCK_K) fp16
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + (k_base + offs_k[None, :]) * stride_ak
        a = tl.load(a_ptrs, mask=mask_m[:, None] & ((k_base + offs_k[None, :]) < K), other=0.0)

        # 2. 合并加载打包权重 QW: (PACK_K, BLOCK_N) int32
        qw_ptrs = qw_ptr + (kp_base + offs_kp[:, None]) * stride_qwk + offs_n[None, :] * stride_qwn
        qw = tl.load(qw_ptrs, mask=mask_n[None, :], other=0)

        # 3. 加载本组 scale 与 zero: (BLOCK_N,) fp16
        sc = tl.load(scales_ptr + grp_id * stride_sk + offs_n * stride_sn, mask=mask_n, other=1.0)
        zp = tl.load(zeros_ptr + grp_id * stride_sk + offs_n * stride_sn, mask=mask_n, other=0.0)

        # 4. 寄存器内原地位运算解包 INT4 -> 反量化为 FP16: (BLOCK_K, BLOCK_N)
        q_unpacked = ((qw[:, None, :] >> shifts[None, :, None]) & 0xF).to(tl.float16)
        q_2d = tl.reshape(q_unpacked, (BLOCK_K, BLOCK_N))
        w = (q_2d - zp[None, :]) * sc[None, :]

        # 5. Tensor Core FP16 乘加 + FP32 累加
        acc = tl.dot(a, w, acc)

    if SPLIT_K == 1:
        if HAS_BIAS:
            b = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc + b[None, :]
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, acc.to(tl.float16), mask=mask_m[:, None] & mask_n[None, :])
    else:
        if HAS_BIAS and pid_k == 0:
            b = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc + b[None, :]
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.atomic_add(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


def w4a16_matmul(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    bias: torch.Tensor | None = None,
    group_size: int = 128,
) -> torch.Tensor:
    """W4A16 融合反量化矩阵乘入口，支持任意前导维度 (..., K) -> (..., N)。"""
    orig_shape = x.shape
    K = orig_shape[-1]
    N = qweight.shape[1]
    x_2d = x.contiguous().view(-1, K)
    M = x_2d.shape[0]

    # 按 M/K/N 选实测最优块参数（针对 RTX 3050 Ti 20 SMs 调优）
    if M <= 16:
        BLOCK_M = 16
        if N >= 4096:
            # gate_up (9728) / gate (4864): 大 N 已有足够 block 填满 20 SMs，无需 Split-K
            BLOCK_N = 128
            BLOCK_K = 64
            SPLIT_K = 1
        elif K >= 2048:
            # down_proj (K=4864, N=896): 必须 Split-K 切分长 K 维以打满 SM
            BLOCK_N = 32
            BLOCK_K = 128
            SPLIT_K = 4
        else:
            # qkv (1152) / o_proj (896): 中小尺寸，BK=128 单次读完一整组 scale/zero
            BLOCK_N = 32
            BLOCK_K = 128
            SPLIT_K = 1
        num_warps = 4
        num_stages = 2
    else:
        BLOCK_M = 64
        BLOCK_N = 64
        BLOCK_K = 64
        SPLIT_K = 1
        num_warps = 4
        num_stages = 3

    # 确保 BLOCK_K 不超过 group_size（支持 gs=32/64/128 任意分组粒度）
    BLOCK_K = min(BLOCK_K, group_size)

    has_bias = bias is not None
    bias_arg = bias if has_bias else scales  # dummy valid pointer when HAS_BIAS=False

    grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(M, BLOCK_M), SPLIT_K)

    if SPLIT_K == 1:
        out = torch.empty((M, N), device=x.device, dtype=torch.float16)
        _w4a16_matmul_kernel[grid](
            x_2d, qweight, scales, zeros, bias_arg, out,
            M, N, K,
            x_2d.stride(0), x_2d.stride(1),
            qweight.stride(0), qweight.stride(1),
            scales.stride(0), scales.stride(1),
            out.stride(0), out.stride(1),
            HAS_BIAS=has_bias,
            GROUP_SIZE=group_size,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            SPLIT_K=1,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return out.view(*orig_shape[:-1], N)

    # Split-K 路径：FP32 缓冲做原子累加，最后转回 FP16
    out_fp32 = torch.zeros((M, N), device=x.device, dtype=torch.float32)
    _w4a16_matmul_kernel[grid](
        x_2d, qweight, scales, zeros, bias_arg, out_fp32,
        M, N, K,
        x_2d.stride(0), x_2d.stride(1),
        qweight.stride(0), qweight.stride(1),
        scales.stride(0), scales.stride(1),
        out_fp32.stride(0), out_fp32.stride(1),
        HAS_BIAS=has_bias,
        GROUP_SIZE=group_size,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        SPLIT_K=SPLIT_K,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out_fp32.to(torch.float16).view(*orig_shape[:-1], N)


class W4A16Linear(nn.Module):
    """可直接替换 nn.Linear 的 W4A16 量化线性层。"""

    def __init__(
        self,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        bias: torch.Tensor | None = None,
        group_size: int = 128,
    ) -> None:
        super().__init__()
        self.group_size = group_size
        self.register_buffer("qweight", qweight)
        self.register_buffer("scales", scales)
        self.register_buffer("zeros", zeros)
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.float16).contiguous())
        else:
            self.bias = None

    @classmethod
    def from_linear(cls, linear: nn.Linear, group_size: int = 128) -> "W4A16Linear":
        qweight, scales, zeros = quantize_weight_w4a16(linear.weight.data, group_size=group_size)
        return cls(qweight, scales, zeros, bias=linear.bias, group_size=group_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return w4a16_matmul(x, self.qweight, self.scales, self.zeros, self.bias, self.group_size)
