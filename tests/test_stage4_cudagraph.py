"""Stage 4 正确性验证：Decode CUDA Graph vs Eager 逐 Token 100% 一致性测试（B=1 与 B=4）。"""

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
    "Explain what CUDA Graph does in LLM inference decoding.",
    "请简要介绍 PagedAttention 的核心思想。",
    "What is the difference between TTFT and TPOT?",
    "Write a one-line Python expression to reverse a string.",
]


def main() -> None:
    max_new_tokens = 64
    print("=== Stage 4: CUDA Graph vs Eager 逐 Token 对拍 (B=1 & B=4) ===")

    # 1. Stage 2+3 Eager 参考
    eng_eager = MiniInferEngine(
        EngineConfig(
            use_paged_attention=True,
            enable_prefix_caching=True,
            use_fused_rmsnorm=True,
            use_fused_rope_kv=True,
            use_cuda_graph=False,
        )
    )
    eager_b1 = eng_eager.generate(PROMPTS[0], max_new_tokens=max_new_tokens)
    eager_b4 = eng_eager.generate_batch(PROMPTS, max_new_tokens=max_new_tokens)
    del eng_eager
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Stage 4 CUDA Graph
    eng_cg = MiniInferEngine(
        EngineConfig(
            use_paged_attention=True,
            enable_prefix_caching=True,
            use_fused_rmsnorm=True,
            use_fused_rope_kv=True,
            use_cuda_graph=True,
        )
    )
    cg_b1 = eng_cg.generate(PROMPTS[0], max_new_tokens=max_new_tokens)
    cg_b4 = eng_cg.generate_batch(PROMPTS, max_new_tokens=max_new_tokens)

    assert cg_b1.output_ids == eager_b1.output_ids, "B=1 CUDA Graph 输出与 Eager 不一致!"
    print(
        f"[PASS] B=1 ({len(cg_b1.output_ids)} tok) 100% 一致 | "
        f"Eager TPOT={eager_b1.tpot_ms:.2f} ms -> CUDA Graph TPOT={cg_b1.tpot_ms:.2f} ms "
        f"({eager_b1.tpot_ms / cg_b1.tpot_ms:.2f}x)"
    )

    for i, (r_cg, r_eg) in enumerate(zip(cg_b4, eager_b4)):
        assert r_cg.output_ids == r_eg.output_ids, f"B=4 Req #{i} 不一致!"
    print(
        f"[PASS] B=4 (4x{max_new_tokens} tok) 100% 一致 | "
        f"Eager TPOT={eager_b4[0].tpot_ms:.2f} ms -> CUDA Graph TPOT={cg_b4[0].tpot_ms:.2f} ms "
        f"({eager_b4[0].tpot_ms / cg_b4[0].tpot_ms:.2f}x)"
    )
    print("\nALL PASSED: Stage 4 CUDA Graph 验收通过!")


if __name__ == "__main__":
    main()
