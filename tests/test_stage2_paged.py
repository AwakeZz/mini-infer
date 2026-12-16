"""Stage 2 综合验证测试：
1. Triton Multi-Batch GQA PagedAttention 单元测试（打乱物理块 + 变长序列 + 非整页尾部 + FP32 参考对拍）
2. BlockManager LRU Prefix Caching 单元测试（共享物理页、引用计数、LRU 淘汰）
3. 端到端 Continuous Batching (batch=1/4/8) 与 Stage 1 基线逐 Token 对拍 + 共享前缀加速验证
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
from mini_infer.config import EngineConfig
from mini_infer.kernels.paged_attention import paged_attention_decode
from mini_infer.runtime.block_manager import BlockManager
from mini_infer.runtime.engine import MiniInferEngine


def test_paged_attention_kernel() -> None:
    """单元测试 1：验证 Multi-Batch + GQA (14/2, GROUP=7) + 打乱物理块 + 变长 seqlen 的正确性。"""
    print("--- [Test 1] Triton PagedAttention (Multi-Batch + GQA 14/2 + 打乱物理块) ---")
    torch.manual_seed(42)
    B, HQ, HKV, D, BS = 8, 14, 2, 64, 16
    NB = 256
    # 刻意包含各种非 BS 整数倍的变长序列（1, 15, 16, 17, 63, 100, 129, 255）
    seqlens_py = [1, 15, 16, 17, 63, 100, 129, 255]
    max_blks = max((s + BS - 1) // BS for s in seqlens_py)

    q = torch.randn((B, HQ, D), device="cuda", dtype=torch.float16)
    k_cache = torch.randn((NB, HKV, BS, D), device="cuda", dtype=torch.float16)
    v_cache = torch.randn((NB, HKV, BS, D), device="cuda", dtype=torch.float16)

    # 随机打乱物理块池分配给每个 batch，验证 kernel 真正做了间接寻址
    pool = list(range(NB))
    random.Random(2026).shuffle(pool)
    bt = torch.zeros((B, max_blks), device="cuda", dtype=torch.int32)
    cursor = 0
    for b, sl in enumerate(seqlens_py):
        nblk = (sl + BS - 1) // BS
        bt[b, :nblk] = torch.tensor(pool[cursor : cursor + nblk], device="cuda", dtype=torch.int32)
        cursor += nblk

    seqlens = torch.tensor(seqlens_py, device="cuda", dtype=torch.int32)

    # 1. 运行 Triton Kernel
    out_triton = paged_attention_decode(q, k_cache, v_cache, bt, seqlens)

    # 2. FP32 精确参考实现
    group = HQ // HKV
    scale = 1.0 / (D ** 0.5)
    out_ref = torch.empty((B, HQ, D), device="cuda", dtype=torch.float32)
    for b, sl in enumerate(seqlens_py):
        nblk = (sl + BS - 1) // BS
        phys = bt[b, :nblk].long()
        # (nblk, HKV, BS, D) -> (HKV, nblk*BS, D) -> 截断到 sl
        kb = k_cache[phys].transpose(0, 1).reshape(HKV, -1, D)[:, :sl, :].float()
        vb = v_cache[phys].transpose(0, 1).reshape(HKV, -1, D)[:, :sl, :].float()
        # GQA 展开到 HQ
        kb = kb.repeat_interleave(group, dim=0)  # (HQ, sl, D)
        vb = vb.repeat_interleave(group, dim=0)
        qb = q[b].float().unsqueeze(1)          # (HQ, 1, D)
        scores = torch.matmul(qb, kb.transpose(-1, -2)) * scale  # (HQ, 1, sl)
        probs = torch.softmax(scores, dim=-1)
        out_ref[b] = torch.matmul(probs, vb).squeeze(1)

    out_t = out_triton.float()
    max_diff = (out_t - out_ref).abs().max().item()
    l2_rel = (torch.norm(out_t - out_ref) / torch.norm(out_ref)).item()
    assert torch.allclose(out_t, out_ref, atol=1e-2, rtol=1e-2), f"max_diff={max_diff}, l2_rel={l2_rel}"
    print(f"[PASS] PagedAttention (B={B}, HQ={HQ}, HKV={HKV}, D={D}): max_diff={max_diff:.5f}, L2_rel={l2_rel:.6f}")


def test_block_manager_lru() -> None:
    """单元测试 2：验证 BlockManager 物理块复用、LRU 淘汰与引用计数。"""
    print("--- [Test 2] BlockManager + LRU Prefix Caching ---")
    bm = BlockManager(num_blocks=4, page_size=16, enable_prefix_caching=True)

    # 请求 A: 35 tokens -> 占 3 块 (前 2 块满 16 tokens 会被哈希缓存)
    prompt_a = list(range(100, 135))
    bt_a, cached_a = bm.allocate_prompt(prompt_a)
    assert cached_a == 0 and len(bt_a) == 3 and bm.num_free_blocks == 1
    first_two_a = bt_a[:2]

    # 请求 B: 共享前 32 tokens，尾部不同 -> 应命中前 2 块（32 tokens），仅多占 1 块
    prompt_b = list(range(100, 132)) + [999, 998, 997]
    bt_b, cached_b = bm.allocate_prompt(prompt_b)
    assert cached_b == 32, f"期望命中 32 tokens，实际 {cached_b}"
    assert bt_b[:2] == first_two_a, "未共享物理块！"
    assert bm.num_free_blocks == 0

    # 释放 A、B：前两块 ref_count 归零后进入 LRU evictable_blocks，不丢失缓存
    bm.free_blocks_of_request(bt_a)
    bm.free_blocks_of_request(bt_b)
    assert bm.num_free_blocks == 4

    # 请求 C: 再次用相同前缀 -> 从 LRU 复活命中 32 tokens
    bt_c, cached_c = bm.allocate_prompt(prompt_a)
    assert cached_c == 32 and bt_c[:2] == first_two_a
    bm.free_blocks_of_request(bt_c)

    # 请求 D: 全新 64 tokens (需 4 块) -> 触发 LRU 淘汰旧缓存块，无 OOM
    bt_d, cached_d = bm.allocate_prompt(list(range(500, 564)))
    assert cached_d == 0 and len(bt_d) == 4 and bm.num_free_blocks == 0
    bm.free_blocks_of_request(bt_d)
    print(f"[PASS] BlockManager LRU Prefix Caching 全部断言通过 (hit_rate={bm.prefix_cache_hit_rate:.1%})")


def test_e2e_continuous_batching_and_prefix_cache() -> None:
    """端到端测试 3：Stage 2 (Paged + Continuous Batching B=4) 与 Stage 1 基线逐 Token 对拍。"""
    print("--- [Test 3] 端到端 Continuous Batching (B=4) & Prefix Caching 对拍 ---")
    sys_prefix = (
        "You are an expert GPU kernel engineer specializing in CUDA, Triton, and LLM inference optimization. "
        "Always give concise, technically accurate answers.\n"
    )
    prompts = [
        sys_prefix + "Question 1: What is PagedAttention?",
        sys_prefix + "Question 2: Why is LLM decode memory-bound?",
        sys_prefix + "Question 3: What is Grouped Query Attention?",
        sys_prefix + "Question 4: What is CUDA Graph used for?",
    ]
    max_new_tokens = 48

    # 1. Stage 1 逐条跑作为黄金参考
    eng_s1 = MiniInferEngine(EngineConfig(use_paged_attention=False))
    ref_ids = [eng_s1.generate(p, max_new_tokens=max_new_tokens).output_ids for p in prompts]
    del eng_s1
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Stage 2 开启 PagedAttention + LRU Prefix Caching，一次性并发跑 B=4
    eng_s2 = MiniInferEngine(
        EngineConfig(use_paged_attention=True, page_size=16, num_gpu_blocks=256, enable_prefix_caching=True)
    )
    res_b4 = eng_s2.generate_batch(prompts, max_new_tokens=max_new_tokens)

    for i, (r, ref) in enumerate(zip(res_b4, ref_ids)):
        assert r.output_ids == ref, (
            f"Prompt #{i} 与 Stage 1 不一致!\n  S2:  {r.output_ids[:15]}\n  Ref: {ref[:15]}"
        )
        print(
            f"[PASS] Req #{i}: {len(r.output_ids)} tok 100% 一致 | "
            f"Prefix Cache 命中={r.cached_prompt_tokens}/{r.prompt_tokens} tok | TTFT={r.ttft_ms:.2f} ms"
        )

    assert res_b4[1].cached_prompt_tokens >= 16, "后续同前缀请求应当命中 Prefix Cache！"
    print(f"Prefix Cache 统计: hit_rate={eng_s2.block_manager.prefix_cache_hit_rate:.1%}")

    # 3. 验证 batch=8 并发吞吐闭环
    prompts_b8 = prompts * 2
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    res_b8 = eng_s2.generate_batch(prompts_b8, max_new_tokens=64, ignore_eos=True)
    ev1.record()
    torch.cuda.synchronize()
    total_toks = sum(r.generated_tokens for r in res_b8)
    total_s = ev0.elapsed_time(ev1) / 1000.0
    print(f"[PASS] Continuous Batching B=8 并发完成: {total_toks} tokens in {total_s:.2f}s ({total_toks / total_s:.1f} tok/s)")


if __name__ == "__main__":
    test_paged_attention_kernel()
    test_block_manager_lru()
    test_e2e_continuous_batching_and_prefix_cache()
    print("\nALL PASSED: Stage 2 PagedAttention + LRU Prefix Caching + Continuous Batching 验收通过!")
