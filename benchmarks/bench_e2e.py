"""端到端四组性能对比脚本：
    1. HF transformers 原生 generate() (FP16)
    2. Stage 1: 手写 PyTorch + 连续 KV Cache
    3. Stage 2+3: PagedAttention + Triton 融合算子 (Fused Add+RMSNorm & Fused RoPE+KV Write)
    4. Stage 4: Stage 2+3 + Decode CUDA Graph（含 B=1 延迟对比 & B=4/8 Continuous Batching 吞吐对比）

用法：
    python benchmarks/bench_e2e.py --stages hf stage1 stage2_3 stage4 --prompt-len 128 --gen-len 128
"""

from __future__ import annotations

import argparse
import gc
import statistics
import sys
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import mini_infer  # noqa: F401
from benchmarks.bench_common import (
    BenchMetrics,
    format_markdown_table,
    get_peak_vram_mb,
    reset_peak_vram,
)
from mini_infer.config import EngineConfig
from mini_infer.loader import resolve_model_dir
from mini_infer.runtime.engine import MiniInferEngine


def make_prompt_ids(tokenizer, target_len: int) -> List[int]:
    """构造固定长度的真实英文 token 序列，确保四组对比输入完全一致。"""
    base = (
        "In modern large language model inference, the prefill phase is compute-bound "
        "while the decode phase is memory-bandwidth-bound due to loading weights and KV cache. "
    )
    ids = tokenizer.encode(base * 20, add_special_tokens=True)
    return ids[:target_len]


def bench_hf(model_dir: Path, prompt_ids: List[int], gen_len: int, warmup: int, repeat: int) -> BenchMetrics:
    hf_model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        dtype=torch.float16,
    ).to("cuda")
    hf_model.eval()

    input_tensor = torch.tensor([prompt_ids], device="cuda", dtype=torch.long)
    attn_mask = torch.ones_like(input_tensor)

    def _run_once() -> tuple[float, float]:
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev2 = torch.cuda.Event(enable_timing=True)

        with torch.inference_mode():
            ev0.record()
            _ = hf_model.generate(
                input_ids=input_tensor,
                attention_mask=attn_mask,
                max_new_tokens=1,
                min_new_tokens=1,
                do_sample=False,
                repetition_penalty=1.0,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=hf_model.config.eos_token_id,
            )
            ev1.record()
            _ = hf_model.generate(
                input_ids=input_tensor,
                attention_mask=attn_mask,
                max_new_tokens=gen_len,
                min_new_tokens=gen_len,
                do_sample=False,
                repetition_penalty=1.0,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=hf_model.config.eos_token_id,
            )
            ev2.record()
        torch.cuda.synchronize()
        ttft = ev0.elapsed_time(ev1)
        total = ev1.elapsed_time(ev2)
        return ttft, max(0.01, total - ttft)

    for _ in range(warmup):
        _run_once()

    reset_peak_vram()
    ttfts, decodes = [], []
    for _ in range(repeat):
        t_p, t_d = _run_once()
        ttfts.append(t_p)
        decodes.append(t_d)

    peak_mb = get_peak_vram_mb()
    ttft_med = statistics.median(ttfts)
    decode_med = statistics.median(decodes)
    tpot = decode_med / max(1, gen_len - 1)
    tps = gen_len / ((ttft_med + decode_med) / 1000.0)

    del hf_model
    gc.collect()
    torch.cuda.empty_cache()

    return BenchMetrics(
        name="HF transformers (FP16)",
        batch_size=1,
        prompt_len=len(prompt_ids),
        gen_len=gen_len,
        ttft_ms=ttft_med,
        tpot_ms=tpot,
        throughput_tok_s=tps,
        peak_vram_mb=peak_mb,
    )


def bench_engine_b1(
    name: str,
    cfg: EngineConfig,
    prompt_ids: List[int],
    gen_len: int,
    warmup: int,
    repeat: int,
) -> BenchMetrics:
    engine = MiniInferEngine(cfg)

    for _ in range(warmup):
        engine.generate_ids(prompt_ids, max_new_tokens=gen_len, ignore_eos=True)

    reset_peak_vram()
    ttfts, decodes = [], []
    for _ in range(repeat):
        res = engine.generate_ids(prompt_ids, max_new_tokens=gen_len, ignore_eos=True)
        ttfts.append(res.ttft_ms)
        decodes.append(res.decode_ms)

    peak_mb = get_peak_vram_mb()
    ttft_med = statistics.median(ttfts)
    decode_med = statistics.median(decodes)
    tpot = decode_med / max(1, gen_len - 1)
    tps = gen_len / ((ttft_med + decode_med) / 1000.0)

    del engine
    gc.collect()
    torch.cuda.empty_cache()

    return BenchMetrics(
        name=name,
        batch_size=1,
        prompt_len=len(prompt_ids),
        gen_len=gen_len,
        ttft_ms=ttft_med,
        tpot_ms=tpot,
        throughput_tok_s=tps,
        peak_vram_mb=peak_mb,
    )


def bench_engine_batch(
    name: str,
    cfg: EngineConfig,
    prompt_ids: List[int],
    batch_size: int,
    gen_len: int,
    warmup: int,
    repeat: int,
) -> BenchMetrics:
    engine = MiniInferEngine(cfg)
    batch_prompts = [prompt_ids for _ in range(batch_size)]

    for _ in range(warmup):
        engine.generate_batch_ids(batch_prompts, max_new_tokens=gen_len, ignore_eos=True)

    reset_peak_vram()
    totals_ms, ttfts, decodes = [], [], []
    for _ in range(repeat):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        results = engine.generate_batch_ids(batch_prompts, max_new_tokens=gen_len, ignore_eos=True)
        ev1.record()
        torch.cuda.synchronize()
        totals_ms.append(ev0.elapsed_time(ev1))
        ttfts.append(statistics.mean(r.ttft_ms for r in results))
        decodes.append(statistics.mean(r.decode_ms for r in results))

    peak_mb = get_peak_vram_mb()
    total_med_s = statistics.median(totals_ms) / 1000.0
    ttft_med = statistics.median(ttfts)
    decode_med = statistics.median(decodes)
    tpot = decode_med / max(1, gen_len - 1)
    tps = (batch_size * gen_len) / total_med_s

    del engine
    gc.collect()
    torch.cuda.empty_cache()

    return BenchMetrics(
        name=name,
        batch_size=batch_size,
        prompt_len=len(prompt_ids),
        gen_len=gen_len,
        ttft_ms=ttft_med,
        tpot_ms=tpot,
        throughput_tok_s=tps,
        peak_vram_mb=peak_mb,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="mini-infer 四阶段端到端 Benchmark")
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["hf", "stage1", "stage2_3", "stage4", "stage5", "stage5_b4", "stage5_b8"],
        choices=[
            "hf", "stage1", "stage2_3", "stage4", "stage4_b4", "stage4_b8",
            "stage5", "stage5_b4", "stage5_b8",
        ],
    )
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--gen-len", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()

    model_dir = resolve_model_dir()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    prompt_ids = make_prompt_ids(tokenizer, args.prompt_len)

    rows: List[BenchMetrics] = []
    if "hf" in args.stages:
        print("Running [1] HF transformers (FP16)...")
        rows.append(bench_hf(model_dir, prompt_ids, args.gen_len, args.warmup, args.repeat))
    if "stage1" in args.stages:
        print("Running [2] Stage 1: PyTorch Contiguous KV...")
        rows.append(
            bench_engine_b1(
                "Stage 1: PyTorch 连续 KV",
                EngineConfig(use_paged_attention=False),
                prompt_ids,
                args.gen_len,
                args.warmup,
                args.repeat,
            )
        )
    if "stage2_3" in args.stages:
        print("Running [3] Stage 2+3: PagedAttention + Fused Triton Kernels...")
        rows.append(
            bench_engine_b1(
                "Stage 2+3: Paged + 融合算子",
                EngineConfig(
                    use_paged_attention=True,
                    enable_prefix_caching=False,  # 公平测单次冷启动 TTFT
                    use_fused_rmsnorm=True,
                    use_fused_rope_kv=True,
                    use_cuda_graph=False,
                ),
                prompt_ids,
                args.gen_len,
                args.warmup,
                args.repeat,
            )
        )
    if "stage4" in args.stages:
        print("Running [4] Stage 4: + Decode CUDA Graph (B=1)...")
        rows.append(
            bench_engine_b1(
                "Stage 4: + CUDA Graph",
                EngineConfig(
                    use_paged_attention=True,
                    enable_prefix_caching=False,
                    use_fused_rmsnorm=True,
                    use_fused_rope_kv=True,
                    use_cuda_graph=True,
                ),
                prompt_ids,
                args.gen_len,
                args.warmup,
                args.repeat,
            )
        )
    if "stage4_b4" in args.stages:
        print("Running [5] Stage 4: Continuous Batching + CUDA Graph (B=4)...")
        rows.append(
            bench_engine_batch(
                "Stage 4: + CUDA Graph (B=4)",
                EngineConfig(
                    use_paged_attention=True,
                    enable_prefix_caching=False,
                    use_fused_rmsnorm=True,
                    use_fused_rope_kv=True,
                    use_cuda_graph=True,
                ),
                prompt_ids,
                4,
                args.gen_len,
                args.warmup,
                args.repeat,
            )
        )
    if "stage4_b8" in args.stages:
        print("Running [6] Stage 4: Continuous Batching + CUDA Graph (B=8)...")
        rows.append(
            bench_engine_batch(
                "Stage 4: + CUDA Graph (B=8)",
                EngineConfig(
                    use_paged_attention=True,
                    enable_prefix_caching=False,
                    use_fused_rmsnorm=True,
                    use_fused_rope_kv=True,
                    use_cuda_graph=True,
                ),
                prompt_ids,
                8,
                args.gen_len,
                args.warmup,
                args.repeat,
            )
        )
    if "stage5" in args.stages:
        print("Running [7] Stage 5: W4A16 INT4 + CUDA Graph (B=1)...")
        rows.append(
            bench_engine_b1(
                "Stage 5: W4A16 + CUDA Graph",
                EngineConfig(
                    use_paged_attention=True,
                    enable_prefix_caching=False,
                    use_fused_rmsnorm=True,
                    use_fused_rope_kv=True,
                    use_cuda_graph=True,
                    use_w4a16=True,
                ),
                prompt_ids,
                args.gen_len,
                args.warmup,
                args.repeat,
            )
        )
    if "stage5_b4" in args.stages:
        print("Running [8] Stage 5: W4A16 + CUDA Graph (B=4)...")
        rows.append(
            bench_engine_batch(
                "Stage 5: W4A16 + CUDA Graph (B=4)",
                EngineConfig(
                    use_paged_attention=True,
                    enable_prefix_caching=False,
                    use_fused_rmsnorm=True,
                    use_fused_rope_kv=True,
                    use_cuda_graph=True,
                    use_w4a16=True,
                ),
                prompt_ids,
                4,
                args.gen_len,
                args.warmup,
                args.repeat,
            )
        )
    if "stage5_b8" in args.stages:
        print("Running [9] Stage 5: W4A16 + CUDA Graph (B=8)...")
        rows.append(
            bench_engine_batch(
                "Stage 5: W4A16 + CUDA Graph (B=8)",
                EngineConfig(
                    use_paged_attention=True,
                    enable_prefix_caching=False,
                    use_fused_rmsnorm=True,
                    use_fused_rope_kv=True,
                    use_cuda_graph=True,
                    use_w4a16=True,
                ),
                prompt_ids,
                8,
                args.gen_len,
                args.warmup,
                args.repeat,
            )
        )

    print("\n=== mini-infer 五阶段端到端性能对比 ===")
    print(format_markdown_table(rows))


if __name__ == "__main__":
    main()
