"""Stage 5 算子单元测试 + 带宽与 cuBLAS 对比基准：
1. W4A16 量化反量化融合线性层：对照 FP32 参考实现校验精度（allclose + L2 相对误差），
   并对比 FP16 cuBLAS (nn.Linear) 在 Qwen2.5-0.5B 真实形状下的加速比与实测带宽占比。
2. Fused SiLU * Mul 精度与带宽验证。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

import mini_infer  # noqa: F401
from benchmarks.bench_common import PEAK_BW_GBPS, measure_cuda_ms
from mini_infer.kernels.fused_silu_mul import fused_silu_mul
from mini_infer.kernels.w4a16_linear import (
    dequantize_weight_w4a16,
    quantize_weight_w4a16,
    w4a16_matmul,
)


def test_w4a16_accuracy_and_speed() -> None:
    print("--- [Test 1] W4A16 Triton 算子精度对拍 & vs FP16 cuBLAS 测速 ---")
    torch.manual_seed(42)
    group_size = 128

    # 覆盖 Qwen2.5-0.5B 全部线性层形状，含 Decode (M=1, 4, 8) 与 Prefill (M=128)
    cases = [
        ("gate/up B=1", 1, 896, 4864, False),
        ("down    B=1", 1, 4864, 896, False),
        ("q/o     B=1", 1, 896, 896, True),
        ("k/v     B=1", 1, 896, 128, True),
        ("gate/up B=4", 4, 896, 4864, False),
        ("down    B=4", 4, 4864, 896, False),
        ("gate/up B=8", 8, 896, 4864, False),
        ("down    B=8", 8, 4864, 896, False),
        ("Prefill 128", 128, 896, 4864, False),
    ]

    for label, M, K, N, use_bias in cases:
        x = torch.randn((M, K), device="cuda", dtype=torch.float16) * 0.5
        w_fp16 = torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.05
        bias = torch.randn((N,), device="cuda", dtype=torch.float16) * 0.05 if use_bias else None

        qw, sc, zp = quantize_weight_w4a16(w_fp16, group_size=group_size)
        w_deq_fp32 = dequantize_weight_w4a16(qw, sc, zp, group_size=group_size)

        # 1. FP32 精确参考（严格对拍解包 + 反量化 + 矩阵乘逻辑）
        y_ref = F.linear(x.float(), w_deq_fp32, bias.float() if bias is not None else None)
        y_tri = w4a16_matmul(x, qw, sc, zp, bias, group_size=group_size).float()

        max_diff = (y_tri - y_ref).abs().max().item()
        l2_rel = (torch.norm(y_tri - y_ref) / torch.norm(y_ref).clamp(min=1e-6)).item()
        assert torch.allclose(y_tri, y_ref, atol=2e-2, rtol=2e-2), (
            f"{label} mismatch: max_diff={max_diff}, l2_rel={l2_rel}"
        )

        # 2. 测速：W4A16 Triton vs FP16 cuBLAS
        ms_w4 = measure_cuda_ms(lambda: w4a16_matmul(x, qw, sc, zp, bias, group_size), warmup=10, repeat=50)
        ms_fp16 = measure_cuda_ms(lambda: F.linear(x, w_fp16, bias), warmup=10, repeat=50)

        # W4A16 实际 HBM 流量：读 A(M*K*2) + 读 QW(K*N/2) + 读 scales/zeros(2*(K/gs)*N*2) + 写 C(M*N*2)
        bytes_w4 = (M * K + M * N) * 2 + (K * N) // 2 + 2 * (K // group_size) * N * 2
        bw_gbps = (bytes_w4 / 1e9) / (ms_w4 / 1e3)
        bw_pct = bw_gbps / PEAK_BW_GBPS * 100.0
        speedup = ms_fp16 / ms_w4

        print(
            f"[PASS] {label:11s} ({M:3d}x{K:4d}->{N:4d}) | "
            f"L2_rel={l2_rel:.5f} | W4A16={ms_w4:.4f} ms ({bw_gbps:5.1f} GB/s, {bw_pct:4.1f}% 峰值) "
            f"vs FP16={ms_fp16:.4f} ms ({speedup:.2f}x)"
        )


def test_fused_silu_mul() -> None:
    print("\n--- [Test 2] Fused SiLU * Mul 精度与带宽 ---")
    torch.manual_seed(0)
    gate = torch.randn((1024, 4864), device="cuda", dtype=torch.float16)
    up = torch.randn((1024, 4864), device="cuda", dtype=torch.float16)

    y_ref = F.silu(gate.float()) * up.float()
    y_tri = fused_silu_mul(gate, up).float()
    l2_rel = (torch.norm(y_tri - y_ref) / torch.norm(y_ref)).item()
    assert torch.allclose(y_tri, y_ref, atol=1e-2, rtol=1e-2)

    ms_tri = measure_cuda_ms(lambda: fused_silu_mul(gate, up), warmup=10, repeat=50)
    ms_ref = measure_cuda_ms(lambda: F.silu(gate) * up, warmup=10, repeat=50)
    total_bytes = 3 * gate.numel() * 2
    bw_gbps = (total_bytes / 1e9) / (ms_tri / 1e3)
    print(
        f"[PASS] Fused SiLU*Mul (1024x4864): L2_rel={l2_rel:.6f} | "
        f"Triton={ms_tri:.4f} ms ({bw_gbps:.1f} GB/s, {bw_gbps / PEAK_BW_GBPS * 100:.1f}% 峰值) "
        f"vs PyTorch={ms_ref:.4f} ms ({ms_ref / ms_tri:.2f}x)"
    )


if __name__ == "__main__":
    test_w4a16_accuracy_and_speed()
    test_fused_silu_mul()
    print("\nALL PASSED: Stage 5 单算子验收通过!")
