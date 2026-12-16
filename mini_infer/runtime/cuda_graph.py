"""Stage 4: Decode 阶段 CUDA Graph 固化模块。

为什么 Decode 阶段需要 CUDA Graph（面试核心考点）：
- Decode 阶段每步只算 1 个 token（对 0.5B 模型，单步实际 GPU 计算/访存仅约 5~8 ms），
  但在 Python Eager 模式下，24 层 Transformer 每步要发射 150~250 个小 Kernel，
  CPU 侧 Python 调度 + CUDA Driver Launch 开销高达 20~30 ms，导致 GPU 大量时间在“等活干”（Launch Gap）。
- CUDA Graph 将整步 Decode（Embedding -> 24 层 Fused RMSNorm/QKV/Fused RoPE+KV/PagedAttn/MLP -> LM Head）
  捕获为一张静态计算图：
  1) 所有动态输入（input_ids / position_ids / slot_mapping / block_tables / seqlens）
     预先分配为静态 GPU Buffer，每步仅原地 `.copy_()` 更新内容，指针地址保持不变；
  2) 因为我们的 Triton PagedAttention 和 Fused RoPE+KV Kernel 均在 GPU 端通过指针读
     `seqlens` / `position_ids` / `slot_mapping`（热路径零 `.item()` 同步），
     整张图可以一次 `graph.replay()` 无缝回放！
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import torch
import triton
import triton.language as tl

from mini_infer.model.kv_cache import PagedKVCache
from mini_infer.model.qwen2 import PagedForwardMeta, Qwen2ForCausalLM


@triton.jit
def _advance_decode_state_kernel(
    next_tok_ptr,
    input_ids_ptr,
    pos_ids_ptr,
    seqlens_ptr,
    slot_ptr,
    bt_ptr,
    out_tokens_ptr,
    step_idx,
    stride_bt_b,
    stride_out_b,
    PAGE_SIZE: tl.constexpr,
):
    """全设备端步进 Kernel（Zero-Sync Decode 核心）：
    在 GPU 端原地完成 token 记录 + input_ids/pos_ids/seqlens/slot_mapping 更新，
    整个多步 Decode 循环期间零 CPU-GPU 同步！
    """
    b = tl.program_id(0)
    tok = tl.load(next_tok_ptr + b)
    tl.store(out_tokens_ptr + b * stride_out_b + step_idx, tok)
    tl.store(input_ids_ptr + b, tok)

    next_pos = tl.load(pos_ids_ptr + b) + 1
    tl.store(pos_ids_ptr + b, next_pos)
    tl.store(seqlens_ptr + b, tl.load(seqlens_ptr + b) + 1)

    blk_idx = next_pos // PAGE_SIZE
    blk_off = next_pos % PAGE_SIZE
    phys = tl.load(bt_ptr + b * stride_bt_b + blk_idx)
    tl.store(slot_ptr + b, phys * PAGE_SIZE + blk_off)


@dataclass
class _CapturedGraphEntry:
    batch_size: int
    graph: torch.cuda.CUDAGraph
    # 静态输入缓冲区（地址固定，每步原地 copy_）
    input_ids: torch.Tensor      # (B, 1) int64
    position_ids: torch.Tensor   # (B, 1) int64
    slot_mapping: torch.Tensor   # (B,) int32
    block_tables: torch.Tensor   # (B, max_num_blocks) int32
    seqlens: torch.Tensor        # (B,) int32
    # 静态输出缓冲区
    logits_out: torch.Tensor     # (B, 1, vocab_size) fp16


class DecodeCudaGraphRunner:
    """按 Batch Size 捕获并复用 Decode 阶段 CUDA Graph。"""

    def __init__(
        self,
        model: Qwen2ForCausalLM,
        kv_cache: PagedKVCache,
        max_num_blocks: int,
        use_fused_rmsnorm: bool = True,
        use_fused_rope_kv: bool = True,
        capture_batch_sizes: Iterable[int] = (1, 4, 8),
    ) -> None:
        self.model = model
        self.kv_cache = kv_cache
        self.max_num_blocks = max_num_blocks
        self.use_fused_rmsnorm = use_fused_rmsnorm
        self.use_fused_rope_kv = use_fused_rope_kv
        self.device = next(model.parameters()).device

        self.graphs: Dict[int, _CapturedGraphEntry] = {}
        for bsz in capture_batch_sizes:
            self.capture(bsz)

    @staticmethod
    def _fixed_nsplit(batch_size: int) -> int:
        # 固定 Split-KV 段数，确保图内 grid 尺寸与 workspace 形状恒定
        if batch_size == 1:
            return 8
        if batch_size <= 4:
            return 4
        return 2

    @torch.inference_mode()
    def capture(self, batch_size: int) -> None:
        """为指定 batch_size 捕获 Decode 计算图（应在 KV Cache 为空时调用）。"""
        input_ids = torch.zeros((batch_size, 1), device=self.device, dtype=torch.long)
        position_ids = torch.zeros((batch_size, 1), device=self.device, dtype=torch.long)
        slot_mapping = torch.zeros((batch_size,), device=self.device, dtype=torch.int32)
        block_tables = torch.zeros((batch_size, self.max_num_blocks), device=self.device, dtype=torch.int32)
        seqlens = torch.ones((batch_size,), device=self.device, dtype=torch.int32)

        meta = PagedForwardMeta(
            is_prefill=False,
            position_ids=position_ids,
            slot_mapping=slot_mapping,
            block_tables=block_tables,
            seqlens=seqlens,
            nsplit=self._fixed_nsplit(batch_size),
        )

        # 1. 在独立 CUDA Stream 上 Warmup 3 次（触发 Triton JIT 编译与 cuBLAS 初始化）
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                _ = self.model.forward_paged(
                    input_ids=input_ids,
                    kv_cache=self.kv_cache,
                    meta=meta,
                    last_token_only=True,
                    use_fused_rmsnorm=self.use_fused_rmsnorm,
                    use_fused_rope_kv=self.use_fused_rope_kv,
                )
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize()

        # 2. 正式捕获 CUDA Graph
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            logits_out = self.model.forward_paged(
                input_ids=input_ids,
                kv_cache=self.kv_cache,
                meta=meta,
                last_token_only=True,
                use_fused_rmsnorm=self.use_fused_rmsnorm,
                use_fused_rope_kv=self.use_fused_rope_kv,
            )
        torch.cuda.synchronize()

        self.graphs[batch_size] = _CapturedGraphEntry(
            batch_size=batch_size,
            graph=g,
            input_ids=input_ids,
            position_ids=position_ids,
            slot_mapping=slot_mapping,
            block_tables=block_tables,
            seqlens=seqlens,
            logits_out=logits_out,
        )

    @torch.inference_mode()
    def decode(self, input_ids: torch.Tensor, meta: PagedForwardMeta) -> torch.Tensor:
        """执行 Decode：若当前 batch_size 已捕获则原地拷贝 + Graph Replay，否则平滑回退 Eager。"""
        bsz = input_ids.shape[0]
        entry: Optional[_CapturedGraphEntry] = self.graphs.get(bsz)
        cur_blks = meta.block_tables.shape[1]

        if entry is None or cur_blks > self.max_num_blocks:
            return self.model.forward_paged(
                input_ids=input_ids,
                kv_cache=self.kv_cache,
                meta=meta,
                last_token_only=True,
                use_fused_rmsnorm=self.use_fused_rmsnorm,
                use_fused_rope_kv=self.use_fused_rope_kv,
            )

        # 原地更新静态缓冲区（零 malloc、零指针变更）
        entry.input_ids.copy_(input_ids)
        entry.position_ids.copy_(meta.position_ids)
        entry.slot_mapping.copy_(meta.slot_mapping)
        entry.seqlens.copy_(meta.seqlens)
        entry.block_tables[:, :cur_blks].copy_(meta.block_tables)

        entry.graph.replay()
        return entry.logits_out

    @torch.inference_mode()
    def decode_zero_sync_loop(
        self,
        init_input_ids: torch.Tensor,     # (B, 1) int64
        init_position_ids: torch.Tensor,  # (B, 1) int64
        init_slot_mapping: torch.Tensor,  # (B,) int32
        block_tables: torch.Tensor,       # (B, num_blks) int32 (已预分配完整长度所需物理块)
        init_seqlens: torch.Tensor,       # (B,) int32
        num_steps: int,
    ) -> tuple[torch.Tensor, float]:
        """全设备端零同步自回归 Decode 循环（对标 vLLM V1 / SGLang 零同步调度思想）。

        整个 `num_steps` 步生成期间 CPU 仅异步提交 `graph.replay() + argmax + _advance_decode_state_kernel`，
        全程零 `.item()` / `.tolist()` / `cudaStreamSynchronize`，仅在全部步完成后同步 1 次！
        """
        bsz = init_input_ids.shape[0]
        entry = self.graphs.get(bsz)
        if entry is None:
            raise ValueError(f"batch_size={bsz} 未捕获 CUDA Graph")

        cur_blks = block_tables.shape[1]
        assert cur_blks <= self.max_num_blocks
        page_size = self.kv_cache.page_size

        # 一次性写入初始静态状态
        entry.input_ids.copy_(init_input_ids)
        entry.position_ids.copy_(init_position_ids)
        entry.slot_mapping.copy_(init_slot_mapping)
        entry.seqlens.copy_(init_seqlens)
        entry.block_tables[:, :cur_blks].copy_(block_tables)

        out_tokens = torch.empty((bsz, num_steps), device=self.device, dtype=torch.long)

        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for step in range(num_steps):
            entry.graph.replay()
            next_tok = torch.argmax(entry.logits_out[:, -1, :], dim=-1)  # (B,) int64 on GPU
            _advance_decode_state_kernel[(bsz,)](
                next_tok,
                entry.input_ids,
                entry.position_ids,
                entry.seqlens,
                entry.slot_mapping,
                entry.block_tables,
                out_tokens,
                step,
                entry.block_tables.stride(0),
                out_tokens.stride(0),
                PAGE_SIZE=page_size,
                num_warps=1,
            )
        ev1.record()
        torch.cuda.synchronize()
        return out_tokens, ev0.elapsed_time(ev1)
