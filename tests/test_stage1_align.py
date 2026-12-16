"""Stage 1 正确性对拍测试：手写 Qwen2ForCausalLM vs HuggingFace transformers。

验收标准：
    在多条中英文 Prompt 上执行 Greedy Decode（max_new_tokens=64），
    输出的每一个 token ID 与 HuggingFace `AutoModelForCausalLM.generate(do_sample=False)`
    100% 完全一致。
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

# 确保可以直接运行 `python tests/test_stage1_align.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import mini_infer  # noqa: F401  (设置 TRITON_CACHE_DIR)
from mini_infer.config import EngineConfig
from mini_infer.runtime.engine import MiniInferEngine


TEST_PROMPTS = [
    "Explain what PagedAttention is in one concise paragraph.",
    "请用简洁的语言解释什么是 GPU 的 Memory-Bound 与 Compute-Bound。",
    "Write a Python function to compute Fibonacci numbers iteratively:\n```python\n",
]


def run_hf_greedy(model_dir: Path, prompts: list[str], max_new_tokens: int = 64) -> list[list[int]]:
    """使用 HuggingFace 原生 FP16 模型跑 Greedy Decode，拿到黄金参考 token IDs。"""
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    hf_model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        dtype=torch.float16,
    ).to("cuda")
    hf_model.eval()

    results = []
    with torch.inference_mode():
        for prompt in prompts:
            inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
            prompt_len = inputs["input_ids"].shape[1]
            out = hf_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.0,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.eos_token_id,
            )
            results.append(out[0, prompt_len:].tolist())

    # 释放 4 GB 显存，避免同时常驻两份模型 OOM
    del hf_model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def main() -> None:
    max_new_tokens = 64
    print("=== Stage 1: 对拍手写 Qwen2ForCausalLM vs HuggingFace transformers ===")

    # 1. 先跑 mini-infer（会自动下载/定位模型目录）
    engine = MiniInferEngine(EngineConfig())
    model_dir = engine.model_dir
    mini_outputs: list[list[int]] = []
    mini_texts: list[str] = []

    for i, prompt in enumerate(TEST_PROMPTS):
        res = engine.generate(prompt, max_new_tokens=max_new_tokens)
        mini_outputs.append(res.output_ids)
        mini_texts.append(res.text)
        print(
            f"[mini-infer #{i}] prompt={res.prompt_tokens} tok, gen={res.generated_tokens} tok | "
            f"TTFT={res.ttft_ms:.2f} ms, TPOT={res.tpot_ms:.2f} ms/tok"
        )

    # 释放 mini-infer 显存再加载 HF 模型（RTX 3050 Ti 仅 4 GB 显存）
    del engine
    gc.collect()
    torch.cuda.empty_cache()

    # 2. 跑 HF 黄金基线
    hf_outputs = run_hf_greedy(model_dir, TEST_PROMPTS, max_new_tokens=max_new_tokens)

    # 3. 逐 Prompt、逐 Token 校验
    all_pass = True
    for i, (m_ids, h_ids) in enumerate(zip(mini_outputs, hf_outputs)):
        if m_ids == h_ids:
            print(f"[PASS] Prompt #{i}: {len(m_ids)} tokens 100% 一致")
            print(f"       输出预览: {mini_texts[i][:100]!r}")
        else:
            all_pass = False
            first_diff = next((j for j, (a, b) in enumerate(zip(m_ids, h_ids)) if a != b), min(len(m_ids), len(h_ids)))
            print(f"[FAIL] Prompt #{i}: 首个不一致位置={first_diff}")
            print(f"       mini-infer (len={len(m_ids)}): {m_ids[:first_diff + 5]}")
            print(f"       HF         (len={len(h_ids)}): {h_ids[:first_diff + 5]}")

    if not all_pass:
        sys.exit(1)
    print("\nALL PASSED: Stage 1 手写底座与 HuggingFace 逐 Token 100% 对齐!")


if __name__ == "__main__":
    main()
