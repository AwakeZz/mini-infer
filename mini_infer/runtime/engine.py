"""mini-infer 推理引擎主入口（统一支持 Stage 1 ~ Stage 4）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
from transformers import AutoTokenizer

from mini_infer.config import EngineConfig
from mini_infer.loader import load_config_and_weights
from mini_infer.model.kv_cache import ContiguousKVCache, PagedKVCache
from mini_infer.model.qwen2 import Qwen2ForCausalLM
from mini_infer.runtime.block_manager import BlockManager
from mini_infer.runtime.cuda_graph import DecodeCudaGraphRunner
from mini_infer.runtime.sampler import SamplingParams
from mini_infer.runtime.scheduler import ContinuousBatchingScheduler


@dataclass
class GenerateResult:
    """单条请求生成结果与细分耗时统计（单位：ms）。"""

    output_ids: List[int]
    text: str
    prompt_tokens: int
    generated_tokens: int
    ttft_ms: float
    decode_ms: float
    cached_prompt_tokens: int = 0

    @property
    def tpot_ms(self) -> float:
        decode_steps = max(1, self.generated_tokens - 1)
        return self.decode_ms / decode_steps

    @property
    def throughput_tok_s(self) -> float:
        total_s = (self.ttft_ms + self.decode_ms) / 1000.0
        return self.generated_tokens / total_s if total_s > 0 else 0.0


class MiniInferEngine:
    """统一推理引擎（通过 EngineConfig 切换 Stage 1 / 2 / 3 / 4）。"""

    def __init__(self, engine_cfg: Optional[EngineConfig] = None) -> None:
        self.engine_cfg = engine_cfg or EngineConfig()
        self.device = self.engine_cfg.device
        self.dtype = getattr(torch, self.engine_cfg.dtype)

        model_dir, self.model_cfg, weights = load_config_and_weights(
            model_id=self.engine_cfg.model_id,
            device=self.device,
            dtype=self.dtype,
        )
        self.model_dir = model_dir
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)

        with torch.device(self.device):
            self.model = Qwen2ForCausalLM(
                config=self.model_cfg,
                max_seq_len=self.engine_cfg.max_seq_len,
                device=self.device,
                dtype=self.dtype,
            ).to(dtype=self.dtype)
        self.model.load_weights(weights)
        self.model.eval()
        del weights
        if self.engine_cfg.use_w4a16:
            self.model.quantize_w4a16(group_size=self.engine_cfg.w4a16_group_size)
        torch.cuda.empty_cache()

        # 按模式初始化 KV Cache
        self.kv_cache: Optional[ContiguousKVCache] = None
        self.paged_kv_cache: Optional[PagedKVCache] = None
        self.block_manager: Optional[BlockManager] = None
        self.cuda_graph_runner: Optional[DecodeCudaGraphRunner] = None
        self.scheduler: Optional[ContinuousBatchingScheduler] = None

        if self.engine_cfg.use_paged_attention:
            self.paged_kv_cache = PagedKVCache(
                num_layers=self.model_cfg.num_hidden_layers,
                num_blocks=self.engine_cfg.num_gpu_blocks,
                num_kv_heads=self.model_cfg.num_key_value_heads,
                page_size=self.engine_cfg.page_size,
                head_dim=self.model_cfg.head_dim,
                device=self.device,
                dtype=self.dtype,
            )
            self.block_manager = BlockManager(
                num_blocks=self.engine_cfg.num_gpu_blocks,
                page_size=self.engine_cfg.page_size,
                enable_prefix_caching=self.engine_cfg.enable_prefix_caching,
            )
            decode_fn = None
            if self.engine_cfg.use_cuda_graph:
                max_blks = (self.engine_cfg.max_seq_len + self.engine_cfg.page_size - 1) // self.engine_cfg.page_size
                self.cuda_graph_runner = DecodeCudaGraphRunner(
                    model=self.model,
                    kv_cache=self.paged_kv_cache,
                    max_num_blocks=max_blks,
                    use_fused_rmsnorm=self.engine_cfg.use_fused_rmsnorm,
                    use_fused_rope_kv=self.engine_cfg.use_fused_rope_kv,
                    capture_batch_sizes=(1, 4, 8),
                )
                decode_fn = self.cuda_graph_runner.decode

            self.scheduler = ContinuousBatchingScheduler(
                model=self.model,
                kv_cache=self.paged_kv_cache,
                block_manager=self.block_manager,
                eos_token_id=self.model_cfg.eos_token_id,
                max_batch_size=8,
                max_prefill_chunk_size=self.engine_cfg.max_prefill_chunk_size,
                use_fused_rmsnorm=self.engine_cfg.use_fused_rmsnorm,
                use_fused_rope_kv=self.engine_cfg.use_fused_rope_kv,
                decode_fn=decode_fn,
            )
        else:
            self.kv_cache = ContiguousKVCache(
                num_layers=self.model_cfg.num_hidden_layers,
                batch_size=1,
                num_kv_heads=self.model_cfg.num_key_value_heads,
                max_seq_len=self.engine_cfg.max_seq_len,
                head_dim=self.model_cfg.head_dim,
                device=self.device,
                dtype=self.dtype,
            )

    @torch.inference_mode()
    def generate_ids(
        self,
        input_ids: List[int],
        max_new_tokens: int = 64,
        ignore_eos: bool = False,
    ) -> GenerateResult:
        """单条请求生成入口（自动分发到 Stage 1 连续路径或 Stage 2~4 分页路径）。"""
        if self.engine_cfg.use_paged_attention:
            return self.generate_batch_ids([input_ids], max_new_tokens=max_new_tokens, ignore_eos=ignore_eos)[0]

        assert self.kv_cache is not None
        self.kv_cache.reset()
        prompt_len = len(input_ids)
        if prompt_len + max_new_tokens > self.engine_cfg.max_seq_len:
            raise ValueError(
                f"序列总长 {prompt_len + max_new_tokens} 超过 max_seq_len={self.engine_cfg.max_seq_len}"
            )

        ev_start = torch.cuda.Event(enable_timing=True)
        ev_prefill_end = torch.cuda.Event(enable_timing=True)
        ev_decode_end = torch.cuda.Event(enable_timing=True)

        prompt_tensor = torch.tensor([input_ids], device=self.device, dtype=torch.long)
        ev_start.record()
        logits = self.model(prompt_tensor, self.kv_cache, start_pos=0, last_token_only=True)
        next_token = torch.argmax(logits[:, -1, :], dim=-1)
        ev_prefill_end.record()

        self.kv_cache.advance(prompt_len)
        generated: List[int] = [int(next_token.item())]

        cur_pos = prompt_len
        for _ in range(max_new_tokens - 1):
            if not ignore_eos and generated[-1] == self.model_cfg.eos_token_id:
                break
            step_input = next_token.view(1, 1)
            logits = self.model(step_input, self.kv_cache, start_pos=cur_pos, last_token_only=True)
            next_token = torch.argmax(logits[:, -1, :], dim=-1)
            self.kv_cache.advance(1)
            cur_pos += 1
            generated.append(int(next_token.item()))

        ev_decode_end.record()
        torch.cuda.synchronize()

        ttft_ms = ev_start.elapsed_time(ev_prefill_end)
        decode_ms = ev_prefill_end.elapsed_time(ev_decode_end)
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        return GenerateResult(
            output_ids=generated,
            text=text,
            prompt_tokens=prompt_len,
            generated_tokens=len(generated),
            ttft_ms=ttft_ms,
            decode_ms=decode_ms,
        )

    @torch.inference_mode()
    def generate_batch_ids(
        self,
        batch_input_ids: List[List[int]],
        max_new_tokens: int = 64,
        ignore_eos: bool = False,
        sampling_params: Optional[SamplingParams] = None,
    ) -> List[GenerateResult]:
        """Stage 2~6 Continuous Batching 并发生成入口（支持 Chunked Prefill / Preemption / Sampler）。"""
        if not self.engine_cfg.use_paged_attention or self.scheduler is None:
            raise RuntimeError("generate_batch_ids 需要开启 use_paged_attention=True")

        for ids in batch_input_ids:
            self.scheduler.add_request(
                ids,
                max_new_tokens=max_new_tokens,
                ignore_eos=ignore_eos,
                sampling_params=sampling_params,
            )
        reqs = self.scheduler.run_until_done()

        results: List[GenerateResult] = []
        for req in reqs:
            text = self.tokenizer.decode(req.output_ids, skip_special_tokens=True)
            results.append(
                GenerateResult(
                    output_ids=req.output_ids,
                    text=text,
                    prompt_tokens=len(req.prompt_ids),
                    generated_tokens=len(req.output_ids),
                    ttft_ms=req.ttft_ms,
                    decode_ms=req.decode_ms,
                    cached_prompt_tokens=req.num_cached_tokens,
                )
            )
        return results

    @torch.inference_mode()
    def generate_ids_zero_sync(
        self,
        batch_input_ids: List[List[int]],
        max_new_tokens: int = 64,
    ) -> List[GenerateResult]:
        """Stage 6: 全设备端零同步 CUDA Graph Decode（消除每步末尾 .tolist() 同步）。"""
        if self.cuda_graph_runner is None or self.block_manager is None or self.paged_kv_cache is None:
            raise RuntimeError("generate_ids_zero_sync 需要同时开启 use_paged_attention=True 与 use_cuda_graph=True")

        from mini_infer.model.qwen2 import PagedForwardMeta

        bsz = len(batch_input_ids)
        ps = self.block_manager.page_size
        block_tables_py: List[List[int]] = []
        first_tokens: List[int] = []
        ttfts: List[float] = []
        prompt_lens: List[int] = []

        # 1. 为每条请求预分配总长度（prompt + max_new_tokens）所需物理块并执行 Prefill
        for ids in batch_input_ids:
            p_len = len(ids)
            prompt_lens.append(p_len)
            bt, cached = self.block_manager.allocate_prompt(ids)
            total_blks = (p_len + max_new_tokens + ps - 1) // ps
            while len(bt) < total_blks:
                bt.append(self.block_manager._alloc_one_block())
            block_tables_py.append(bt)

            uncached = ids[cached:]
            slots = [bt[pos // ps] * ps + (pos % ps) for pos in range(cached, p_len)]
            meta = PagedForwardMeta(
                is_prefill=True,
                position_ids=torch.arange(cached, p_len, device=self.device, dtype=torch.long).unsqueeze(0),
                slot_mapping=torch.tensor(slots, device=self.device, dtype=torch.int32),
                block_tables=torch.tensor([bt], device=self.device, dtype=torch.int32),
                seqlens=torch.tensor([p_len], device=self.device, dtype=torch.int32),
                prefill_start_pos=cached,
                prefill_total_len=p_len,
            )
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            logits = self.model.forward_paged(
                torch.tensor([uncached], device=self.device, dtype=torch.long),
                self.paged_kv_cache,
                meta,
                last_token_only=True,
                use_fused_rmsnorm=self.engine_cfg.use_fused_rmsnorm,
                use_fused_rope_kv=self.engine_cfg.use_fused_rope_kv,
            )
            first_tok = int(torch.argmax(logits[0, -1, :]).item())
            ev1.record()
            torch.cuda.synchronize()
            first_tokens.append(first_tok)
            ttfts.append(ev0.elapsed_time(ev1))

        # 2. 全设备端零同步 Decode 循环（全程无 CPU-GPU 同步！）
        decode_steps = max(0, max_new_tokens - 1)
        max_blks = max(len(bt) for bt in block_tables_py)
        bt_padded = [bt + [0] * (max_blks - len(bt)) for bt in block_tables_py]

        if decode_steps > 0:
            init_input_ids = torch.tensor(first_tokens, device=self.device, dtype=torch.long).view(bsz, 1)
            init_pos_ids = torch.tensor(prompt_lens, device=self.device, dtype=torch.long).view(bsz, 1)
            init_slots = [bt[p // ps] * ps + (p % ps) for bt, p in zip(block_tables_py, prompt_lens)]
            init_slot_t = torch.tensor(init_slots, device=self.device, dtype=torch.int32)
            bt_t = torch.tensor(bt_padded, device=self.device, dtype=torch.int32)
            init_seqlens = torch.tensor([p + 1 for p in prompt_lens], device=self.device, dtype=torch.int32)

            out_tokens_gpu, decode_ms = self.cuda_graph_runner.decode_zero_sync_loop(
                init_input_ids=init_input_ids,
                init_position_ids=init_pos_ids,
                init_slot_mapping=init_slot_t,
                block_tables=bt_t,
                init_seqlens=init_seqlens,
                num_steps=decode_steps,
            )
            out_tokens_cpu = out_tokens_gpu.tolist()
        else:
            decode_ms = 0.0
            out_tokens_cpu = [[] for _ in range(bsz)]

        # 3. 释放物理块并打包结果
        results: List[GenerateResult] = []
        for i in range(bsz):
            self.block_manager.free_blocks_of_request(block_tables_py[i])
            gen_ids = [first_tokens[i]] + out_tokens_cpu[i]
            results.append(
                GenerateResult(
                    output_ids=gen_ids,
                    text=self.tokenizer.decode(gen_ids, skip_special_tokens=True),
                    prompt_tokens=prompt_lens[i],
                    generated_tokens=len(gen_ids),
                    ttft_ms=ttfts[i],
                    decode_ms=decode_ms,
                )
            )
        return results

    def generate(self, prompt: str, max_new_tokens: int = 64, ignore_eos: bool = False) -> GenerateResult:
        input_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        return self.generate_ids(input_ids, max_new_tokens=max_new_tokens, ignore_eos=ignore_eos)

    def generate_batch(
        self,
        prompts: List[str],
        max_new_tokens: int = 64,
        ignore_eos: bool = False,
    ) -> List[GenerateResult]:
        batch_ids = [self.tokenizer.encode(p, add_special_tokens=True) for p in prompts]
        return self.generate_batch_ids(batch_ids, max_new_tokens=max_new_tokens, ignore_eos=ignore_eos)
