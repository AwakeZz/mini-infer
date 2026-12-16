"""Stage 2 + Stage 6: Iteration-level Continuous Batching 调度器。

支持的现代推理引擎核心调度特性：
1. Iteration-level Continuous Batching：每步迭代结束后立即回收已完成请求物理块并接纳新请求。
2. LRU Prefix Caching：命中共享前缀块时跳过重复 Prefill。
3. Chunked Prefill（max_prefill_chunk_size > 0）：将长 Prompt 切分为固定大小的 Chunk，
   每次迭代仅 Prefill 1 个 Chunk 并立即穿插推进正在 Running 的 Decode Batch，
   大幅压低长 Prompt 插入时对在线 Decode 请求的 ITL（Inter-Token Latency）尾延迟毛刺。
4. LIFO Preemption (Recompute)：当并发 Decode 导致 GPU 物理块耗尽时，不 OOM 崩溃，
   而是按 LIFO 抢占最新进入的请求、释放其全部物理块并将进度放回 waiting 队首，
   待其他请求结束归还显存后自动恢复重算，输出与无抢占 100% 逐 Token 一致。
5. Sampling：支持 Greedy / Temperature / Top-K / Top-P 采样。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, List, Optional

import torch

from mini_infer.model.kv_cache import PagedKVCache
from mini_infer.model.qwen2 import PagedForwardMeta, Qwen2ForCausalLM
from mini_infer.runtime.block_manager import BlockManager
from mini_infer.runtime.sampler import SamplingParams, sample_next_tokens


@dataclass
class InferenceRequest:
    req_id: int
    prompt_ids: List[int]
    max_new_tokens: int
    ignore_eos: bool = False
    sampling_params: Optional[SamplingParams] = None

    block_table: List[int] = field(default_factory=list)
    num_cached_tokens: int = 0
    prefill_offset: int = 0  # Chunked Prefill 当前已完成预填充的 token 数
    output_ids: List[int] = field(default_factory=list)
    finished: bool = False
    ttft_ms: float = 0.0
    decode_ms: float = 0.0
    # 记录每个 Decode token 实际经历的 ITL（含同迭代内 Chunked Prefill 耗时）
    itl_ms: List[float] = field(default_factory=list)
    preempted_count: int = 0

    @property
    def all_token_ids(self) -> List[int]:
        return self.prompt_ids + self.output_ids

    @property
    def cur_kv_len(self) -> int:
        """当前已写入 KV Cache 的 token 数（Prefill 完成后 = prompt_len + len(output_ids) - 1）。"""
        return len(self.prompt_ids) + max(0, len(self.output_ids) - 1)


class ContinuousBatchingScheduler:
    """支持 Chunked Prefill + LIFO Preemption + Sampler 的 Continuous Batching 调度器。"""

    def __init__(
        self,
        model: Qwen2ForCausalLM,
        kv_cache: PagedKVCache,
        block_manager: BlockManager,
        eos_token_id: int,
        max_batch_size: int = 8,
        max_prefill_chunk_size: int = 0,
        use_fused_rmsnorm: bool = False,
        use_fused_rope_kv: bool = False,
        decode_fn: Optional[Callable[[torch.Tensor, PagedForwardMeta], torch.Tensor]] = None,
    ) -> None:
        self.model = model
        self.kv_cache = kv_cache
        self.block_manager = block_manager
        self.eos_token_id = eos_token_id
        self.max_batch_size = max_batch_size
        self.max_prefill_chunk_size = max_prefill_chunk_size
        self.use_fused_rmsnorm = use_fused_rmsnorm
        self.use_fused_rope_kv = use_fused_rope_kv
        self.decode_fn = decode_fn
        self.device = next(model.parameters()).device

        self.waiting: Deque[InferenceRequest] = deque()
        self.prefilling: Deque[InferenceRequest] = deque()
        self.running: List[InferenceRequest] = []
        self.finished: List[InferenceRequest] = []
        self._next_req_id = 0
        self.total_preemptions: int = 0

    def add_request(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 64,
        ignore_eos: bool = False,
        sampling_params: Optional[SamplingParams] = None,
    ) -> InferenceRequest:
        req = InferenceRequest(
            req_id=self._next_req_id,
            prompt_ids=list(prompt_ids),
            max_new_tokens=max_new_tokens,
            ignore_eos=ignore_eos,
            sampling_params=sampling_params,
        )
        self._next_req_id += 1
        self.waiting.append(req)
        return req

    def _make_generator(self, params: Optional[SamplingParams]) -> Optional[torch.Generator]:
        if params is None or params.seed is None:
            return None
        gen = torch.Generator(device=self.device)
        gen.manual_seed(params.seed)
        return gen

    def _run_prefill_chunk(self, req: InferenceRequest) -> float:
        """执行 1 个 Prefill Chunk（若关闭 Chunked Prefill 则一次性跑完剩余全部 Prompt）。

        Returns:
            本步 Chunk Prefill 实际 GPU 耗时 (ms)。
        """
        ps = self.block_manager.page_size
        full_tokens = req.all_token_ids
        target_len = len(full_tokens)
        start_pos = req.prefill_offset

        if self.max_prefill_chunk_size > 0:
            end_pos = min(start_pos + self.max_prefill_chunk_size, target_len)
        else:
            end_pos = target_len

        is_last_chunk = (end_pos == target_len)
        chunk_ids = full_tokens[start_pos:end_pos]

        slots = [req.block_table[pos // ps] * ps + (pos % ps) for pos in range(start_pos, end_pos)]
        input_ids = torch.tensor([chunk_ids], device=self.device, dtype=torch.long)
        pos_ids = torch.arange(start_pos, end_pos, device=self.device, dtype=torch.long).unsqueeze(0)
        slot_mapping = torch.tensor(slots, device=self.device, dtype=torch.int32)
        block_tables = torch.tensor([req.block_table], device=self.device, dtype=torch.int32)
        seqlens = torch.tensor([end_pos], device=self.device, dtype=torch.int32)

        meta = PagedForwardMeta(
            is_prefill=True,
            position_ids=pos_ids,
            slot_mapping=slot_mapping,
            block_tables=block_tables,
            seqlens=seqlens,
            prefill_start_pos=start_pos,
            prefill_total_len=end_pos,
        )

        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        logits = self.model.forward_paged(
            input_ids=input_ids,
            kv_cache=self.kv_cache,
            meta=meta,
            last_token_only=True,
            use_fused_rmsnorm=self.use_fused_rmsnorm,
            use_fused_rope_kv=self.use_fused_rope_kv,
        )
        next_tok = None
        if is_last_chunk:
            gen = self._make_generator(req.sampling_params)
            next_tok = int(sample_next_tokens(logits[:, -1, :], req.sampling_params, gen).item())
        ev1.record()
        torch.cuda.synchronize()

        chunk_ms = ev0.elapsed_time(ev1)
        req.prefill_offset = end_pos
        # 仅在首次 Prefill（非抢占重算）累计 TTFT
        if req.preempted_count == 0:
            req.ttft_ms += chunk_ms

        if is_last_chunk:
            self.prefilling.popleft()
            assert next_tok is not None
            req.output_ids.append(next_tok)
            if len(req.output_ids) >= req.max_new_tokens or (
                not req.ignore_eos and next_tok == self.eos_token_id
            ):
                req.finished = True
                self.block_manager.free_blocks_of_request(req.block_table)
                self.finished.append(req)
            else:
                self.running.append(req)

        return chunk_ms

    def _ensure_decode_slots_with_preemption(self) -> None:
        """为所有 running 请求分配下一步物理块；若显存池耗尽则触发 LIFO 抢占（Recompute）。"""
        i = 0
        while i < len(self.running):
            req = self.running[i]
            pos = req.cur_kv_len
            ok = self.block_manager.ensure_slot_for_next_token(req.block_table, pos, req.all_token_ids)
            if ok:
                i += 1
            else:
                # GPU KV 物理块耗尽：按 LIFO 抢占最新进入的请求并归还其全部物理块
                if len(self.running) <= 1:
                    raise RuntimeError("单条序列所需物理块已超过 num_gpu_blocks 上限，无法抢占！")
                victim = self.running.pop()
                self.block_manager.free_blocks_of_request(victim.block_table)
                victim.prefill_offset = 0
                victim.num_cached_tokens = 0
                victim.preempted_count += 1
                self.total_preemptions += 1
                self.waiting.appendleft(victim)

    def _run_decode_step(self, prefill_overhead_ms: float = 0.0) -> None:
        """对当前所有 running 请求执行 1 步 Batched Decode。"""
        if not self.running:
            return

        self._ensure_decode_slots_with_preemption()
        if not self.running:
            return

        ps = self.block_manager.page_size
        batch_reqs = self.running
        bsz = len(batch_reqs)

        input_tokens: List[int] = []
        positions: List[int] = []
        slots: List[int] = []
        seqlens_list: List[int] = []

        for req in batch_reqs:
            pos = req.cur_kv_len
            input_tokens.append(req.output_ids[-1])
            positions.append(pos)
            slots.append(req.block_table[pos // ps] * ps + (pos % ps))
            seqlens_list.append(pos + 1)

        max_blks = max(len(r.block_table) for r in batch_reqs)
        bt_padded = [r.block_table + [0] * (max_blks - len(r.block_table)) for r in batch_reqs]

        input_ids = torch.tensor(input_tokens, device=self.device, dtype=torch.long).view(bsz, 1)
        pos_ids = torch.tensor(positions, device=self.device, dtype=torch.long).view(bsz, 1)
        slot_mapping = torch.tensor(slots, device=self.device, dtype=torch.int32)
        block_tables = torch.tensor(bt_padded, device=self.device, dtype=torch.int32)
        seqlens = torch.tensor(seqlens_list, device=self.device, dtype=torch.int32)

        meta = PagedForwardMeta(
            is_prefill=False,
            position_ids=pos_ids,
            slot_mapping=slot_mapping,
            block_tables=block_tables,
            seqlens=seqlens,
        )

        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        if self.decode_fn is not None:
            logits = self.decode_fn(input_ids, meta)
        else:
            logits = self.model.forward_paged(
                input_ids=input_ids,
                kv_cache=self.kv_cache,
                meta=meta,
                last_token_only=True,
                use_fused_rmsnorm=self.use_fused_rmsnorm,
                use_fused_rope_kv=self.use_fused_rope_kv,
            )

        # 采样（全部为 Greedy 时走一次向量化 argmax，带采样参数时逐请求采样）
        all_greedy = all(r.sampling_params is None or r.sampling_params.temperature <= 0.0 for r in batch_reqs)
        if all_greedy:
            next_tokens = torch.argmax(logits[:, -1, :], dim=-1).tolist()
        else:
            next_tokens = []
            for idx, r in enumerate(batch_reqs):
                gen = self._make_generator(r.sampling_params)
                tok = int(sample_next_tokens(logits[idx : idx + 1, -1, :], r.sampling_params, gen).item())
                next_tokens.append(tok)

        ev1.record()
        torch.cuda.synchronize()
        step_ms = ev0.elapsed_time(ev1)
        itl_ms = step_ms + prefill_overhead_ms

        still_running: List[InferenceRequest] = []
        for req, tok in zip(batch_reqs, next_tokens):
            req.decode_ms += step_ms
            req.itl_ms.append(itl_ms)
            req.output_ids.append(int(tok))
            done = len(req.output_ids) >= req.max_new_tokens or (
                not req.ignore_eos and tok == self.eos_token_id
            )
            if done:
                req.finished = True
                self.block_manager.free_blocks_of_request(req.block_table)
                self.finished.append(req)
            else:
                still_running.append(req)
        self.running = still_running

    @torch.inference_mode()
    def step(self) -> None:
        """执行单步调度迭代（支持外部按步动态插入新请求，用于 Chunked Prefill 尾延迟实验）。"""
        # 1. 准入阶段：只要显存块和并发槽位足够，接纳新请求进入 prefilling 队列
        while self.waiting and (len(self.running) + len(self.prefilling)) < self.max_batch_size:
            nxt = self.waiting[0]
            if not self.block_manager.can_allocate_prompt(len(nxt.all_token_ids)):
                break
            req = self.waiting.popleft()
            req.block_table, req.num_cached_tokens = self.block_manager.allocate_prompt(req.all_token_ids)
            req.prefill_offset = req.num_cached_tokens
            self.prefilling.append(req)

        # 2. Prefill 阶段：
        #    - 开启 Chunked Prefill 时，每次迭代仅推进 1 个 Chunk，不阻塞正在 Decode 的请求；
        #    - 未开启 Chunked Prefill 时，一次性将刚接纳的请求全部 Prefill 完毕。
        prefill_ms = 0.0
        if self.max_prefill_chunk_size > 0:
            if self.prefilling:
                prefill_ms += self._run_prefill_chunk(self.prefilling[0])
        else:
            while self.prefilling:
                prefill_ms += self._run_prefill_chunk(self.prefilling[0])

        # 3. Batched Decode 阶段
        if self.running:
            self._run_decode_step(prefill_overhead_ms=prefill_ms)

    @torch.inference_mode()
    def run_until_done(self) -> List[InferenceRequest]:
        """持续调度直到所有 waiting / prefilling / running 请求全部完成。"""
        while self.waiting or self.prefilling or self.running:
            self.step()

        results = sorted(self.finished, key=lambda r: r.req_id)
        self.finished.clear()
        return results
