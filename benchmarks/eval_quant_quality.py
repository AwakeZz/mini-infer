"""W4A16 量化精度定量评测脚本（面试必备数据）：

对比 FP16 基线 vs W4A16 (group_size = 128 / 64 / 32) 在多领域语料（英文技术 + 中文 + Python 代码）上的：
    1. Perplexity (PPL) 与 PPL 相对增量
    2. Next-Token Top-1 / Top-5 预测一致率
    3. Logits 分布平均 KL 散度 KL(P_fp16 || P_w4a16)
    4. 权重压缩比与稳态显存对比

用法：
    python benchmarks/eval_quant_quality.py
"""

from __future__ import annotations

import gc
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

import mini_infer  # noqa: F401
from mini_infer.config import EngineConfig
from mini_infer.model.kv_cache import ContiguousKVCache
from mini_infer.runtime.engine import MiniInferEngine


EVAL_TEXTS = [
    # 1. 英文 AI Infra 技术段落
    (
        "PagedAttention solves the memory fragmentation problem in large language model serving "
        "by partitioning the KV cache of each sequence into fixed-size physical blocks. "
        "A logical-to-physical block table enables non-contiguous storage, eliminates internal "
        "over-reservation, and allows multiple requests sharing a common system prompt to share "
        "identical physical blocks via copy-on-write and LRU prefix caching. During the decode phase, "
        "grouped-query attention shares each key-value head across multiple query heads, reducing "
        "memory bandwidth pressure on memory-bound GPUs."
    ),
    # 2. 中文技术段落
    (
        "大语言模型推理分为预填充（Prefill）和解码（Decode）两个阶段。预填充阶段一次处理全部输入提示词，"
        "属于计算密集型（Compute-Bound），可以通过增大批大小和利用 Tensor Core 提升算力利用率；"
        "而解码阶段每次仅自回归生成一个新 Token，需要完整读取模型权重与历史 KV Cache，"
        "属于访存带宽受限型（Memory-Bound）。通过 W4A16 权重量化将权重从 FP16 压缩至 INT4，"
        "并在 GPU 寄存器内完成实时反量化与矩阵乘融合，可以显著降低 HBM 访存流量，从而突破 FP16 的带宽物理墙。"
    ),
    # 3. Python 代码段落
    (
        "def binary_search(arr: list[int], target: int) -> int:\n"
        "    left, right = 0, len(arr) - 1\n"
        "    while left <= right:\n"
        "        mid = left + (right - left) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
        "        elif arr[mid] < target:\n"
        "            left = mid + 1\n"
        "        else:\n"
        "            right = mid - 1\n"
        "    return -1\n"
    ),
]


@torch.inference_mode()
def collect_logits(cfg: EngineConfig, tokenized: list[list[int]]) -> tuple[list[torch.Tensor], float]:
    """用连续前向（last_token_only=False）收集每条文本的全序列 logits (S-1, V) 与模型显存。"""
    engine = MiniInferEngine(cfg)
    model = engine.model
    vram_mb = torch.cuda.memory_allocated() / (1024 ** 2)

    all_logits: list[torch.Tensor] = []
    for ids in tokenized:
        inp = torch.tensor([ids], device="cuda", dtype=torch.long)  # (1, S)
        if cfg.use_w4a16:
            # 走分页前向，一次性 Prefill 全序列拿全部 token logits
            from mini_infer.model.qwen2 import PagedForwardMeta

            s = len(ids)
            ps = engine.block_manager.page_size
            bt, _ = engine.block_manager.allocate_prompt(ids)
            slots = [bt[pos // ps] * ps + (pos % ps) for pos in range(s)]
            meta = PagedForwardMeta(
                is_prefill=True,
                position_ids=torch.arange(s, device="cuda", dtype=torch.long).unsqueeze(0),
                slot_mapping=torch.tensor(slots, device="cuda", dtype=torch.int32),
                block_tables=torch.tensor([bt], device="cuda", dtype=torch.int32),
                seqlens=torch.tensor([s], device="cuda", dtype=torch.int32),
                prefill_start_pos=0,
                prefill_total_len=s,
            )
            logits = model.forward_paged(
                inp,
                engine.paged_kv_cache,
                meta,
                last_token_only=False,
                use_fused_rmsnorm=True,
                use_fused_rope_kv=True,
            )[0, :-1, :].float().cpu()
            engine.block_manager.free_blocks_of_request(bt)
        else:
            kv = ContiguousKVCache(
                num_layers=engine.model_cfg.num_hidden_layers,
                batch_size=1,
                num_kv_heads=engine.model_cfg.num_key_value_heads,
                max_seq_len=len(ids) + 16,
                head_dim=engine.model_cfg.head_dim,
            )
            logits = model(inp, kv, start_pos=0, last_token_only=False)[0, :-1, :].float().cpu()
        all_logits.append(logits)

    del engine
    gc.collect()
    torch.cuda.empty_cache()
    return all_logits, vram_mb


def compute_metrics(
    logits_list: list[torch.Tensor],
    ref_logits_list: list[torch.Tensor],
    tokenized: list[list[int]],
) -> dict[str, float]:
    total_nll = 0.0
    total_tokens = 0
    top1_match = 0
    top5_match = 0
    total_kl = 0.0

    for logits, ref_logits, ids in zip(logits_list, ref_logits_list, tokenized):
        targets = torch.tensor(ids[1:], dtype=torch.long)  # (S-1,)
        n = targets.numel()

        # 1. Cross-Entropy NLL -> PPL
        nll = F.cross_entropy(logits, targets, reduction="sum").item()
        total_nll += nll
        total_tokens += n

        # 2. Top-1 / Top-5 与 FP16 预测一致率
        ref_top1 = ref_logits.argmax(dim=-1)
        cur_top1 = logits.argmax(dim=-1)
        top1_match += (cur_top1 == ref_top1).sum().item()

        cur_top5 = torch.topk(logits, 5, dim=-1).indices  # (S-1, 5)
        top5_match += (cur_top5 == ref_top1.unsqueeze(-1)).any(dim=-1).sum().item()

        # 3. KL(P_fp16 || P_cur)
        log_p_ref = F.log_softmax(ref_logits, dim=-1)
        p_ref = log_p_ref.exp()
        log_p_cur = F.log_softmax(logits, dim=-1)
        kl = (p_ref * (log_p_ref - log_p_cur)).sum(dim=-1).sum().item()
        total_kl += kl

    ppl = math.exp(total_nll / total_tokens)
    return {
        "ppl": ppl,
        "top1": top1_match / total_tokens * 100.0,
        "top5": top5_match / total_tokens * 100.0,
        "kl": total_kl / total_tokens,
        "tokens": total_tokens,
    }


def main() -> None:
    from mini_infer.loader import resolve_model_dir

    model_dir = resolve_model_dir()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    tokenized = [tokenizer.encode(t, add_special_tokens=True) for t in EVAL_TEXTS]
    total_toks = sum(len(x) - 1 for x in tokenized)
    print(f"=== W4A16 量化精度定量评测 (共 {len(EVAL_TEXTS)} 段语料, {total_toks} 个预测 token) ===")

    # 1. FP16 黄金基线
    ref_logits, ref_vram = collect_logits(EngineConfig(use_paged_attention=False), tokenized)
    ref_m = compute_metrics(ref_logits, ref_logits, tokenized)

    rows = [("FP16 基线", ref_m, ref_vram)]

    # 2. 扫描 W4A16 不同 group_size (128 / 64 / 32)
    for gs in [128, 64, 32]:
        cfg = EngineConfig(
            use_paged_attention=True,
            enable_prefix_caching=False,
            use_fused_rmsnorm=True,
            use_fused_rope_kv=True,
            use_w4a16=True,
            w4a16_group_size=gs,
        )
        cur_logits, cur_vram = collect_logits(cfg, tokenized)
        cur_m = compute_metrics(cur_logits, ref_logits, tokenized)
        rows.append((f"W4A16 (gs={gs})", cur_m, cur_vram))

    print("\n| 量化配置 | PPL (越低越好) | ΔPPL | Top-1 一致率 | Top-5 一致率 | 平均 KL 散度 | 静态显存 (MB) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for name, m, vram in rows:
        dppl = m["ppl"] - ref_m["ppl"]
        dppl_str = "—" if name == "FP16 基线" else f"{dppl:+.3f} ({dppl / ref_m['ppl'] * 100:+.1f}%)"
        print(
            f"| {name} | {m['ppl']:.3f} | {dppl_str} | "
            f"{m['top1']:.1f}% | {m['top5']:.1f}% | {m['kl']:.4f} | {vram:.1f} |"
        )


if __name__ == "__main__":
    main()
