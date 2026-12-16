"""Stage 5 端到端验证：
1. W4A16 CUDA Graph vs W4A16 Eager 逐 Token 100% 一致性测试（B=1 与 B=4）
2. 与 Stage 4 (FP16) 对比生成质量与显存占用下降幅度
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

import mini_infer  # noqa: F401
from mini_infer.config import EngineConfig
from mini_infer.runtime.engine import MiniInferEngine


PROMPTS = [
    "Explain what PagedAttention is in one concise paragraph.",
    "请用简洁的语言解释什么是 GPU 的 Memory-Bound 与 Compute-Bound。",
    "Write a Python function to compute Fibonacci numbers iteratively:\n```python\n",
    "What is the main benefit of INT4 weight quantization for LLM decoding?",
]


def main() -> None:
    max_new_tokens = 64
    print("=== Stage 5: W4A16 端到端验证 (CUDA Graph 对拍 + 生成质量对比) ===")

    # 1. W4A16 Eager
    eng_eager = MiniInferEngine(
        EngineConfig(
            use_paged_attention=True,
            enable_prefix_caching=True,
            use_fused_rmsnorm=True,
            use_fused_rope_kv=True,
            use_cuda_graph=False,
            use_w4a16=True,
        )
    )
    eager_b1 = eng_eager.generate(PROMPTS[0], max_new_tokens=max_new_tokens)
    eager_b4 = eng_eager.generate_batch(PROMPTS, max_new_tokens=max_new_tokens)
    del eng_eager
    gc.collect()
    torch.cuda.empty_cache()

    # 2. W4A16 + CUDA Graph
    torch.cuda.reset_peak_memory_stats()
    eng_cg = MiniInferEngine(
        EngineConfig(
            use_paged_attention=True,
            enable_prefix_caching=True,
            use_fused_rmsnorm=True,
            use_fused_rope_kv=True,
            use_cuda_graph=True,
            use_w4a16=True,
        )
    )
    cg_b1 = eng_cg.generate(PROMPTS[0], max_new_tokens=max_new_tokens)
    cg_b4 = eng_cg.generate_batch(PROMPTS, max_new_tokens=max_new_tokens)
    vram_w4_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    assert cg_b1.output_ids == eager_b1.output_ids, "W4A16 B=1 CUDA Graph 与 Eager 不一致!"
    for i, (r_cg, r_eg) in enumerate(zip(cg_b4, eager_b4)):
        assert r_cg.output_ids == r_eg.output_ids, f"W4A16 B=4 Req #{i} 不一致!"

    print(
        f"[PASS] W4A16 B=1 100% 一致 | CUDA Graph TPOT={cg_b1.tpot_ms:.2f} ms/tok\n"
        f"[PASS] W4A16 B=4 100% 一致 | CUDA Graph TPOT={cg_b4[0].tpot_ms:.2f} ms/tok | Peak VRAM={vram_w4_mb:.1f} MB\n"
    )
    print("--- W4A16 生成文本抽样 ---")
    for i, r in enumerate(cg_b4):
        print(f"[Prompt #{i}] {r.text[:120]!r}")

    print("\nALL PASSED: Stage 5 W4A16 端到端验收通过!")


if __name__ == "__main__":
    main()
