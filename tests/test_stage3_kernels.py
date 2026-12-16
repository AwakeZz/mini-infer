"""Stage 3 融合算子单元测试 + 带宽基准 + 端到端对拍。

验收标准：
1. Fused Add + RMSNorm 对照 FP32 参考实现：校验 allclose + 全局 L2 相对误差 + 实测带宽百分比（分母 180.5 GB/s）。
2. Fused RoPE + Paged KV Write 对照 FP32 参考实现：校验 Q / K_cache / V_cache 的 allclose + L2 相对误差 + 实测带宽百分比。
3. 端到端开启 `use_fused_rmsnorm=True, use_fused_rope_kv=True` 与 Stage 1 基线逐 Token 100% 一致。
"""

from __future__ import annotations

import gc
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

import mini_infer  # noqa: F401
from benchmarks.bench_common import PEAK_BW_GBPS, measure_cuda_ms
from mini_infer.config import EngineConfig
from mini_infer.kernels.fused_rmsnorm import fused_add_rmsnorm, rmsnorm_triton
from mini_infer.kernels.fused_rope_kv import fused_rope_and_write_kv
from mini_infer.model.qwen2 import RotaryEmbedding, apply_rope
from mini_infer.runtime.engine import MiniInferEngine


def test_fused_add_rmsnorm() -> None:
    print("--- [Test 1] Fused Add + RMSNorm (精度对拍 + 实测带宽) ---")
    torch.manual_seed(0)
    M, N = 4096, 896  # N=896 与 Qwen2.5-0.5B hidden_size 完全一致（非 2 的幂）
    eps = 1e-6

    x = torch.randn((M, N), device="cuda", dtype=torch.float16)
    res = torch.randn((M, N), device="cuda", dtype=torch.float16)
    w = torch.randn((N,), device="cuda", dtype=torch.float16)

    # 1. FP32 精确参考
    h_ref = x.float() + res.float()
    var = h_ref.pow(2).mean(dim=-1, keepdim=True)
    y_ref = h_ref * torch.rsqrt(var + eps) * w.float()

    # 2. Triton Fused
    y_tri, r_tri = fused_add_rmsnorm(x, res, w, eps)
    y_t, r_t = y_tri.float(), r_tri.float()

    max_diff_y = (y_t - y_ref).abs().max().item()
    l2_rel_y = (torch.norm(y_t - y_ref) / torch.norm(y_ref)).item()
    max_diff_r = (r_t - h_ref).abs().max().item()
    l2_rel_r = (torch.norm(r_t - h_ref) / torch.norm(h_ref)).item()

    assert torch.allclose(y_t, y_ref, atol=1e-2, rtol=1e-2), f"y mismatch: max={max_diff_y}, l2={l2_rel_y}"
    assert torch.allclose(r_t, h_ref, atol=1e-2, rtol=1e-2), f"r mismatch: max={max_diff_r}, l2={l2_rel_r}"

    # 独立 rmsnorm_triton 也做一次对拍
    y0_tri = rmsnorm_triton(x, w, eps).float()
    y0_ref = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()
    assert torch.allclose(y0_tri, y0_ref, atol=1e-2, rtol=1e-2)

    # 3. 实测有效带宽：读 x (M*N) + 读 res (M*N) + 读 w (N) + 写 out (M*N) + 写 res_out (M*N)
    total_bytes = (4 * M * N + N) * 2
    ms_fused = measure_cuda_ms(lambda: fused_add_rmsnorm(x, res, w, eps), warmup=10, repeat=50)
    bw_gbps = (total_bytes / 1e9) / (ms_fused / 1e3)
    pct = bw_gbps / PEAK_BW_GBPS * 100.0

    # 对比非融合 PyTorch 耗时
    def _unfused():
        h = x + res
        xf = h.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).half() * w, h

    ms_unfused = measure_cuda_ms(_unfused, warmup=10, repeat=50)
    print(
        f"[PASS] Fused Add+RMSNorm ({M}x{N}): max_diff={max_diff_y:.5f}, L2_rel={l2_rel_y:.6f} | "
        f"Triton={ms_fused:.4f} ms ({bw_gbps:.1f} GB/s, {pct:.1f}% 实测峰值) vs PyTorch={ms_unfused:.4f} ms "
        f"({ms_unfused / ms_fused:.2f}x)"
    )


def test_fused_rope_kv_write() -> None:
    print("--- [Test 2] Fused RoPE + Paged KV Cache Write (精度对拍 + 实测带宽) ---")
    torch.manual_seed(1)
    N, HQ, HKV, D = 2048, 14, 2, 64
    NB, BS = 256, 16  # 4096 slots

    q = torch.randn((N, HQ, D), device="cuda", dtype=torch.float16)
    k = torch.randn((N, HKV, D), device="cuda", dtype=torch.float16)
    v = torch.randn((N, HKV, D), device="cuda", dtype=torch.float16)
    q_orig = q.clone()

    rope = RotaryEmbedding(head_dim=D, max_seq_len=4096, theta=1000000.0, device="cuda", dtype=torch.float16)
    pos_ids = torch.randint(0, 2048, (N,), device="cuda", dtype=torch.long)

    # 随机不重复的物理槽位，验证散列写入正确性
    slots_py = list(range(NB * BS))
    random.Random(7).shuffle(slots_py)
    slot_mapping = torch.tensor(slots_py[:N], device="cuda", dtype=torch.int32)

    k_cache = torch.zeros((NB, HKV, BS, D), device="cuda", dtype=torch.float16)
    v_cache = torch.zeros((NB, HKV, BS, D), device="cuda", dtype=torch.float16)

    # 1. 运行 Triton Fused Kernel
    fused_rope_and_write_kv(
        q, k, v, rope.cos_cache, rope.sin_cache, pos_ids, slot_mapping, k_cache, v_cache
    )

    # 2. FP32 参考实现
    cos_ref = rope.cos_cache[pos_ids].float().unsqueeze(1)  # (N, 1, D)
    sin_ref = rope.sin_cache[pos_ids].float().unsqueeze(1)
    q_ref, k_ref = apply_rope(q_orig.float(), k.float(), cos_ref, sin_ref)

    phys = (slot_mapping // BS).long()
    off = (slot_mapping % BS).long()
    k_written = k_cache[phys, :, off, :].float()
    v_written = v_cache[phys, :, off, :].float()

    max_diff_q = (q.float() - q_ref).abs().max().item()
    l2_rel_q = (torch.norm(q.float() - q_ref) / torch.norm(q_ref)).item()
    max_diff_k = (k_written - k_ref).abs().max().item()
    l2_rel_k = (torch.norm(k_written - k_ref) / torch.norm(k_ref)).item()
    max_diff_v = (v_written - v.float()).abs().max().item()

    assert torch.allclose(q.float(), q_ref, atol=5e-3, rtol=5e-3), f"Q mismatch: {max_diff_q}"
    assert torch.allclose(k_written, k_ref, atol=5e-3, rtol=5e-3), f"K mismatch: {max_diff_k}"
    assert max_diff_v == 0.0, f"V 应为无损搬运，实际 max_diff={max_diff_v}"

    # 3. 实测带宽：读 Q(N,HQ,D) + 写 Q(N,HQ,D) + 读 K,V(2*N,HKV,D) + 写 K,V(2*N,HKV,D) + 读 cos/sin(2*N,D/2)
    total_bytes = (2 * N * HQ * D + 4 * N * HKV * D + N * D) * 2
    ms_fused = measure_cuda_ms(
        lambda: fused_rope_and_write_kv(
            q, k, v, rope.cos_cache, rope.sin_cache, pos_ids, slot_mapping, k_cache, v_cache
        ),
        warmup=10,
        repeat=50,
    )
    bw_gbps = (total_bytes / 1e9) / (ms_fused / 1e3)
    pct = bw_gbps / PEAK_BW_GBPS * 100.0
    print(
        f"[PASS] Fused RoPE+KV Write (N={N}, HQ={HQ}, HKV={HKV}, D={D}): "
        f"Q_L2={l2_rel_q:.6f}, K_L2={l2_rel_k:.6f}, V_diff={max_diff_v:.1f} | "
        f"{ms_fused:.4f} ms ({bw_gbps:.1f} GB/s, {pct:.1f}% 实测峰值)"
    )


def test_e2e_stage3_align() -> None:
    print("--- [Test 3] 端到端 Stage 3 (Paged + 融合算子) vs Stage 1 逐 Token 对拍 ---")
    prompts = [
        "Explain what PagedAttention is in one concise paragraph.",
        "请用简洁的语言解释什么是 GPU 的 Memory-Bound 与 Compute-Bound。",
    ]
    max_new_tokens = 64

    eng_s1 = MiniInferEngine(EngineConfig(use_paged_attention=False))
    ref_ids = [eng_s1.generate(p, max_new_tokens=max_new_tokens).output_ids for p in prompts]
    del eng_s1
    gc.collect()
    torch.cuda.empty_cache()

    eng_s3 = MiniInferEngine(
        EngineConfig(
            use_paged_attention=True,
            enable_prefix_caching=True,
            use_fused_rmsnorm=True,
            use_fused_rope_kv=True,
        )
    )
    res_s3 = eng_s3.generate_batch(prompts, max_new_tokens=max_new_tokens)

    for i, (r, ref) in enumerate(zip(res_s3, ref_ids)):
        assert r.output_ids == ref, f"Prompt #{i} 不一致!\n  S3:  {r.output_ids[:15]}\n  Ref: {ref[:15]}"
        print(f"[PASS] Prompt #{i}: {len(r.output_ids)} tokens 与 Stage 1 基线 100% 一致")


if __name__ == "__main__":
    test_fused_add_rmsnorm()
    test_fused_rope_kv_write()
    test_e2e_stage3_align()
    print("\nALL PASSED: Stage 3 融合算子精度、带宽与端到端对拍全部通过!")
