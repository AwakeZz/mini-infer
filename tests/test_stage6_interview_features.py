"""Stage 6 面试高频特性全量验收与实测对比：
1. Sampler (Temperature / Top-K / Top-P / Seed 复现)
2. Chunked Prefill：正确性 100% 对拍 + 1024-token 长 Prompt 突发插入时的 Decode Max ITL 毛刺对比
3. LIFO Preemption (Recompute)：极限显存池触发抢占重算，验证零 OOM + 输出 100% 逐 Token 一致
4. Zero-Sync Device-Side CUDA Graph Decode：正确性 100% 对拍 + B=1/4/8 实测提速
"""

from __future__ import annotations

import gc
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

import mini_infer  # noqa: F401
from mini_infer.config import EngineConfig
from mini_infer.runtime.engine import MiniInferEngine
from mini_infer.runtime.sampler import SamplingParams, sample_next_tokens


def test_sampler() -> None:
    print("--- [Test 1] Sampler (Greedy / Top-K / Top-P / Seed) ---")
    torch.manual_seed(0)
    logits = torch.randn((4, 1000), device="cuda", dtype=torch.float16)

    # Greedy == argmax
    g1 = sample_next_tokens(logits, SamplingParams(temperature=0.0))
    assert torch.equal(g1, torch.argmax(logits, dim=-1))

    # Top-K=1 == argmax
    g2 = sample_next_tokens(logits, SamplingParams(temperature=0.8, top_k=1))
    assert torch.equal(g2, torch.argmax(logits, dim=-1))

    # Top-K + Top-P 同 seed 可 100% 复现
    gen_a = torch.Generator(device="cuda").manual_seed(12345)
    gen_b = torch.Generator(device="cuda").manual_seed(12345)
    s1 = sample_next_tokens(logits, SamplingParams(temperature=0.7, top_k=20, top_p=0.9), gen_a)
    s2 = sample_next_tokens(logits, SamplingParams(temperature=0.7, top_k=20, top_p=0.9), gen_b)
    assert torch.equal(s1, s2)
    print("[PASS] Sampler 全部断言通过")


def test_chunked_prefill_and_itl_spike() -> None:
    print("\n--- [Test 2] Chunked Prefill 正确性 & 1024-token 突发插入 ITL 毛刺对比 ---")

    def _run_scenario(chunk_size: int):
        eng = MiniInferEngine(
            EngineConfig(
                use_paged_attention=True,
                enable_prefix_caching=False,
                use_fused_rmsnorm=True,
                use_fused_rope_kv=True,
                use_cuda_graph=True,
                use_w4a16=True,
                max_prefill_chunk_size=chunk_size,
            )
        )
        tok = eng.tokenizer
        short_p1 = tok.encode("Explain PagedAttention briefly:", add_special_tokens=True)
        short_p2 = tok.encode("Explain CUDA Graph briefly:", add_special_tokens=True)
        long_text = (
            "Large language model inference serving requires balancing latency and throughput. " * 120
        )
        long_p = tok.encode(long_text, add_special_tokens=True)[:1024]

        sched = eng.scheduler
        # Warmup 一次
        eng.generate_ids(short_p1, max_new_tokens=8, ignore_eos=True)

        # 先放 2 个在线短请求开始 Decode
        r1 = sched.add_request(short_p1, max_new_tokens=40, ignore_eos=True)
        r2 = sched.add_request(short_p2, max_new_tokens=40, ignore_eos=True)
        for _ in range(5):
            sched.step()

        # 第 5 步时突发插入 1024-token 长 Prompt！
        r_long = sched.add_request(long_p, max_new_tokens=16, ignore_eos=True)
        done = sched.run_until_done()
        by_id = {r.req_id: r for r in done}

        max_itl_r1 = max(by_id[r1.req_id].itl_ms)
        p50_itl_r1 = statistics.median(by_id[r1.req_id].itl_ms)
        out_long = by_id[r_long.req_id].output_ids
        out_r1 = by_id[r1.req_id].output_ids

        del eng
        gc.collect()
        torch.cuda.empty_cache()
        return out_r1, out_long, p50_itl_r1, max_itl_r1

    r1_off, long_off, p50_off, max_off = _run_scenario(chunk_size=0)
    r1_on, long_on, p50_on, max_on = _run_scenario(chunk_size=64)

    assert r1_off == r1_on, "Chunked Prefill 短请求输出不一致!"
    assert long_off == long_on, "Chunked Prefill 长请求输出不一致!"
    print(
        f"[PASS] Chunked Prefill (chunk=64) 与整段 Prefill 逐 Token 100% 一致!\n"
        f"       1024-tok 长 Prompt 插入时在线请求 ITL 对比：\n"
        f"         - 关闭 Chunked Prefill: P50={p50_off:.2f} ms, Max 毛刺={max_off:.2f} ms\n"
        f"         - 开启 Chunked Prefill: P50={p50_on:.2f} ms, Max 毛刺={max_on:.2f} ms "
        f"(尾延迟毛刺降低 {max_off / max_on:.2f}x!)"
    )


def test_lifo_preemption() -> None:
    print("\n--- [Test 3] LIFO Preemption (Recompute) 极限显存抢占与恢复 ---")
    prompts = [
        "Explain what KV cache quantization does in one sentence.",
        "What is the roofline model in GPU performance analysis?",
        "Why does Decode stage suffer from memory bandwidth bottleneck?",
        "How does Continuous Batching improve GPU utilization?",
    ]
    max_new_tokens = 48

    # 1. 充足显存基线 (256 blocks)
    eng_big = MiniInferEngine(
        EngineConfig(
            use_paged_attention=True,
            num_gpu_blocks=256,
            enable_prefix_caching=False,
            use_fused_rmsnorm=True,
            use_fused_rope_kv=True,
            use_w4a16=True,
        )
    )
    ref_res = eng_big.generate_batch(prompts, max_new_tokens=max_new_tokens, ignore_eos=True)
    del eng_big
    gc.collect()
    torch.cuda.empty_cache()

    # 2. 极限小显存池 (仅 14 blocks = 224 tokens 空间，4 条请求总需求 ~260 tokens，必触发抢占!)
    eng_tight = MiniInferEngine(
        EngineConfig(
            use_paged_attention=True,
            num_gpu_blocks=14,
            enable_prefix_caching=False,
            use_fused_rmsnorm=True,
            use_fused_rope_kv=True,
            use_w4a16=True,
        )
    )
    preempt_res = eng_tight.generate_batch(prompts, max_new_tokens=max_new_tokens, ignore_eos=True)
    n_preempts = eng_tight.scheduler.total_preemptions
    del eng_tight
    gc.collect()
    torch.cuda.empty_cache()

    assert n_preempts > 0, "极限显存池下应当触发至少 1 次 LIFO Preemption！"
    for i, (r_p, r_ref) in enumerate(zip(preempt_res, ref_res)):
        assert r_p.output_ids == r_ref.output_ids, f"抢占恢复后 Req #{i} 输出不一致!"
    print(
        f"[PASS] 极限显存 (num_gpu_blocks=14) 零 OOM 完成 4 并发请求："
        f"自动触发 LIFO 抢占重算 {n_preempts} 次，全部 4x{max_new_tokens} tokens 与大显存基线 100% 一致!"
    )


def test_zero_sync_cuda_graph() -> None:
    print("\n--- [Test 4] Zero-Sync Device-Side CUDA Graph Decode (对拍 + 提速对比) ---")
    eng = MiniInferEngine(
        EngineConfig(
            use_paged_attention=True,
            enable_prefix_caching=False,
            use_fused_rmsnorm=True,
            use_fused_rope_kv=True,
            use_cuda_graph=True,
            use_w4a16=True,
        )
    )
    base = (
        "In modern large language model inference, the prefill phase is compute-bound "
        "while the decode phase is memory-bandwidth-bound due to loading weights and KV cache. "
    )
    prompt_ids = eng.tokenizer.encode(base * 20, add_special_tokens=True)[:128]
    gen_len = 128

    for bsz in [1, 4, 8]:
        batch = [prompt_ids for _ in range(bsz)]
        # Warmup
        eng.generate_batch_ids(batch, max_new_tokens=gen_len, ignore_eos=True)
        eng.generate_ids_zero_sync(batch, max_new_tokens=gen_len)

        # 1. Stage 5 逐 token 同步版
        sync_tpots = []
        sync_out = None
        for _ in range(3):
            res_s = eng.generate_batch_ids(batch, max_new_tokens=gen_len, ignore_eos=True)
            sync_tpots.append(res_s[0].tpot_ms)
            sync_out = [r.output_ids for r in res_s]

        # 2. Stage 6 全设备端零同步版
        zs_tpots = []
        zs_out = None
        for _ in range(3):
            res_z = eng.generate_ids_zero_sync(batch, max_new_tokens=gen_len)
            zs_tpots.append(res_z[0].tpot_ms)
            zs_out = [r.output_ids for r in res_z]

        assert sync_out == zs_out, f"B={bsz} Zero-Sync 输出与常规 CUDA Graph 不一致!"
        t_sync = statistics.median(sync_tpots)
        t_zs = statistics.median(zs_tpots)
        tps_zs = bsz / (t_zs / 1000.0)
        print(
            f"[PASS] B={bsz} ({bsz}x{gen_len} tok 100% 一致) | "
            f"每步同步 TPOT={t_sync:.2f} ms -> 零同步 TPOT={t_zs:.2f} ms "
            f"({t_sync / t_zs:.2f}x, 纯 Decode 吞吐={tps_zs:.1f} tok/s)"
        )


if __name__ == "__main__":
    test_sampler()
    test_chunked_prefill_and_itl_spike()
    test_lifo_preemption()
    test_zero_sync_cuda_graph()
    print("\nALL PASSED: Stage 6 全部面试高频特性验收通过!")
