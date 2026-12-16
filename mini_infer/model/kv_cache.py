"""KV Cache 管理模块。

Stage 1: ContiguousKVCache（连续预分配显存，按 max_seq_len 预留，作为对比基线）
Stage 2: 将在此文件新增 PagedKVCache（固定物理块池，配合 BlockManager 与 Triton PagedAttention）
"""

from __future__ import annotations

import torch


class ContiguousKVCache:
    """Stage 1 标准连续 KV Cache。

    张量布局（每层）：
        k_cache[layer]: (batch_size, num_kv_heads, max_seq_len, head_dim)
        v_cache[layer]: (batch_size, num_kv_heads, max_seq_len, head_dim)

    说明：
    - 布局采用 (B, HKV, S, D)，与 PyTorch SDPA 期望的 (B, H, S, D) 对齐，
      Decode 阶段切片 `k_cache[:, :, :cur_len, :]` 零拷贝、零转置。
    - 缺点（正是 Stage 2 PagedAttention 要解决的痛点）：
      1) 必须按 max_seq_len 预分配，短序列严重浪费显存；
      2) 多请求长度不一时产生外部碎片；
      3) 相同前缀无法共享物理显存。
    """

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ) -> None:
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.seq_len = 0  # 当前已写入的有效 token 数

        shape = (batch_size, num_kv_heads, max_seq_len, head_dim)
        self.k_cache = [torch.empty(shape, device=device, dtype=dtype) for _ in range(num_layers)]
        self.v_cache = [torch.empty(shape, device=device, dtype=dtype) for _ in range(num_layers)]

    def reset(self) -> None:
        """清空逻辑长度指针（复用已有显存，避免重复 malloc）。"""
        self.seq_len = 0

    def update(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        start_pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """写入新 token 的 K/V，并返回 [0 : start_pos + seq_len_new] 的完整视图。

        Args:
            k_new, v_new: (B, HKV, S_new, D)
            start_pos: 本次写入的起始位置
        Returns:
            k_full, v_full: (B, HKV, end_pos, D)
        """
        s_new = k_new.shape[2]
        end_pos = start_pos + s_new
        if end_pos > self.max_seq_len:
            raise ValueError(f"KV Cache 溢出: end_pos={end_pos} > max_seq_len={self.max_seq_len}")

        self.k_cache[layer_idx][:, :, start_pos:end_pos, :] = k_new
        self.v_cache[layer_idx][:, :, start_pos:end_pos, :] = v_new
        return (
            self.k_cache[layer_idx][:, :, :end_pos, :],
            self.v_cache[layer_idx][:, :, :end_pos, :],
        )

    def advance(self, num_tokens: int) -> None:
        self.seq_len += num_tokens

    def memory_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k_cache) * 2


class PagedKVCache:
    """Stage 2 分页物理 KV Cache 池（配合 BlockManager 与 Triton PagedAttention）。

    张量布局（每层）：
        k_cache[layer]: (num_blocks, num_kv_heads, page_size, head_dim) fp16
        v_cache[layer]: (num_blocks, num_kv_heads, page_size, head_dim) fp16

    布局选择理由（面试考点）：
        Triton PagedAttention 按 (batch, kv_head, split) 划分 program，
        每个 program 每次只读取一个 (phys_block, kv_head) 的 (page_size, head_dim) 块。
        把 (page_size, head_dim) 放在最内侧两维，使每次物理块加载都是 100% 连续的合并访存。
    """

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        num_kv_heads: int,
        page_size: int,
        head_dim: int,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ) -> None:
        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.num_kv_heads = num_kv_heads
        self.page_size = page_size
        self.head_dim = head_dim

        shape = (num_blocks, num_kv_heads, page_size, head_dim)
        self.k_cache = [torch.empty(shape, device=device, dtype=dtype) for _ in range(num_layers)]
        self.v_cache = [torch.empty(shape, device=device, dtype=dtype) for _ in range(num_layers)]

    def write_kv(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """将新计算的 K/V 写入指定物理槽位。

        Args:
            k, v         : (num_tokens, HKV, D) fp16
            slot_mapping : (num_tokens,) int32/int64，值 = phys_block * page_size + offset_in_block
        """
        phys_blocks = (slot_mapping // self.page_size).long()
        offsets = (slot_mapping % self.page_size).long()
        # k_cache[layer]: (NB, HKV, BS, D) -> 索引 [phys, :, off, :] 形状为 (num_tokens, HKV, D)
        self.k_cache[layer_idx][phys_blocks, :, offsets, :] = k
        self.v_cache[layer_idx][phys_blocks, :, offsets, :] = v

    def gather_kv(
        self,
        layer_idx: int,
        block_table: torch.Tensor,
        seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """仅用于 Prefill（特别是 Prefix Cache 命中后）：按 block_table 拼出连续 (1, HKV, seq_len, D) 视图。"""
        num_blks = (seq_len + self.page_size - 1) // self.page_size
        phys = block_table[:num_blks].long()
        # (num_blks, HKV, BS, D) -> (HKV, num_blks * BS, D) -> 切片到 seq_len
        k = self.k_cache[layer_idx][phys].transpose(0, 1).reshape(self.num_kv_heads, -1, self.head_dim)[:, :seq_len, :]
        v = self.v_cache[layer_idx][phys].transpose(0, 1).reshape(self.num_kv_heads, -1, self.head_dim)[:, :seq_len, :]
        return k.unsqueeze(0), v.unsqueeze(0)

    def memory_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k_cache) * 2

