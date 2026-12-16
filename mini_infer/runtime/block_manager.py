"""Stage 2: 分页显存块管理器（BlockManager）+ LRU Prefix Caching。

核心职责：
1. 维护固定页大小 `page_size=16` 的物理块池（0 .. num_blocks - 1）。
2. 为每个请求按需分配/追加物理块，维护 `block_table`（逻辑块号 -> 物理块号）。
3. 实现基于链式哈希 + LRU 的 Automatic Prefix Caching（共享系统提示词物理页）：
   - 仅对**写满 page_size 个 token 的完整块**计算链式哈希 `hash((parent_hash, tuple(block_tokens)))`；
   - 多个请求命中相同前缀块时共享同一物理块（`ref_count += 1`），跳过该前缀的 Prefill 计算；
   - 请求结束释放物理块时，若 `ref_count` 降为 0 且该块有哈希，则不立即清空，而是进入
     `evictable_blocks`（LRU 队列），后续请求命中可直接复活，显存不足时按 LRU 淘汰最久未用块。
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class PhysicalBlock:
    block_id: int
    ref_count: int = 0
    block_hash: Optional[int] = None


class BlockManager:
    """分页物理块管理器（支持 LRU Prefix Caching）。"""

    def __init__(
        self,
        num_blocks: int = 256,
        page_size: int = 16,
        enable_prefix_caching: bool = True,
    ) -> None:
        self.num_blocks = num_blocks
        self.page_size = page_size
        self.enable_prefix_caching = enable_prefix_caching

        self.blocks: List[PhysicalBlock] = [PhysicalBlock(i) for i in range(num_blocks)]
        # 尚未绑定哈希的完全空闲块（优先分配，避免无谓淘汰已缓存前缀）
        self.free_blocks: List[int] = list(range(num_blocks - 1, -1, -1))
        # ref_count == 0 但保留了 KV 数据的可淘汰缓存块：队首最久未用（LRU），队尾最新（MRU）
        self.evictable_blocks: OrderedDict[int, None] = OrderedDict()
        # block_hash -> block_id
        self.hash_to_block: Dict[int, int] = {}

        # Prefix Cache 命中统计
        self.prefix_cache_lookups: int = 0
        self.prefix_cache_hits: int = 0

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_blocks) + len(self.evictable_blocks)

    @property
    def prefix_cache_hit_rate(self) -> float:
        if self.prefix_cache_lookups == 0:
            return 0.0
        return self.prefix_cache_hits / self.prefix_cache_lookups

    @staticmethod
    def _compute_block_hash(parent_hash: int, token_ids: Tuple[int, ...]) -> int:
        return hash((parent_hash, token_ids))

    def _alloc_one_block(self) -> int:
        """分配 1 个物理块：优先取无哈希空闲块，其次按 LRU 淘汰缓存块。"""
        if self.free_blocks:
            bid = self.free_blocks.pop()
        elif self.evictable_blocks:
            # LRU 淘汰队首最久未使用的缓存块
            bid, _ = self.evictable_blocks.popitem(last=False)
            old_hash = self.blocks[bid].block_hash
            if old_hash is not None and self.hash_to_block.get(old_hash) == bid:
                del self.hash_to_block[old_hash]
            self.blocks[bid].block_hash = None
        else:
            raise RuntimeError("GPU KV Cache 物理块耗尽！请增大 num_gpu_blocks 或控制并发度。")

        blk = self.blocks[bid]
        blk.ref_count = 1
        return bid

    def _touch_cached_block(self, bid: int) -> None:
        """命中缓存块：增加引用计数，并从可淘汰队列移出。"""
        blk = self.blocks[bid]
        if blk.ref_count == 0:
            self.evictable_blocks.pop(bid, None)
        blk.ref_count += 1

    def can_allocate_prompt(self, prompt_len: int) -> bool:
        """保守检查当前剩余物理块是否足以容纳该 Prompt（按全 miss 估算）。"""
        needed = (prompt_len + self.page_size - 1) // self.page_size
        return self.num_free_blocks >= needed

    def allocate_prompt(self, token_ids: List[int]) -> Tuple[List[int], int]:
        """为新请求的 Prompt 分配物理块表，并尝试命中 LRU Prefix Cache。

        Returns:
            block_table       : 逻辑块 -> 物理块 ID 列表
            num_cached_tokens : 命中 Prefix Cache 且可跳过 Prefill 的 token 数
                                （注意：至少保留最后 1 个 token 不跳过，以确保产出首 token logits）
        """
        ps = self.page_size
        num_tokens = len(token_ids)
        num_blocks_needed = (num_tokens + ps - 1) // ps

        # 若完整 Prompt 恰好是 page_size 整数倍，最后一个块不能跳过计算（需要算末位 logits）
        max_cacheable_blocks = (num_tokens - 1) // ps if num_tokens > 0 else 0

        block_table: List[int] = []
        num_cached_tokens = 0
        parent_hash = 0
        prefix_matching = self.enable_prefix_caching

        for blk_idx in range(num_blocks_needed):
            start = blk_idx * ps
            end = min(start + ps, num_tokens)
            is_full_block = (end - start) == ps
            chunk = tuple(token_ids[start:end])

            if prefix_matching and blk_idx < max_cacheable_blocks and is_full_block:
                self.prefix_cache_lookups += 1
                h = self._compute_block_hash(parent_hash, chunk)
                cached_bid = self.hash_to_block.get(h)
                if cached_bid is not None:
                    self._touch_cached_block(cached_bid)
                    block_table.append(cached_bid)
                    num_cached_tokens += ps
                    self.prefix_cache_hits += 1
                    parent_hash = h
                    continue
                else:
                    prefix_matching = False

            # Cache Miss 或不可缓存块：分配新物理块
            bid = self._alloc_one_block()
            block_table.append(bid)

            # 若是完整块且开启前缀缓存，立即注册哈希供后续请求共享
            if self.enable_prefix_caching and is_full_block:
                h = self._compute_block_hash(parent_hash, chunk)
                if h not in self.hash_to_block:
                    self.blocks[bid].block_hash = h
                    self.hash_to_block[h] = bid
                parent_hash = h
            else:
                prefix_matching = False

        return block_table, num_cached_tokens

    def ensure_slot_for_next_token(self, block_table: List[int], cur_seq_len: int, all_token_ids: List[int]) -> bool:
        """Decode 阶段写入第 `cur_seq_len`（0-indexed）个 token 前，检查是否需要新分配物理块。

        如果上一块刚写满且开启 Prefix Caching，同时为其注册哈希。
        Returns:
            True 表示成功（或无需新块），False 表示物理块耗尽。
        """
        ps = self.page_size
        # 如果刚写满一个完整块，补注册该块的 Prefix Cache 哈希
        if self.enable_prefix_caching and cur_seq_len > 0 and cur_seq_len % ps == 0:
            last_blk_idx = cur_seq_len // ps - 1
            last_bid = block_table[last_blk_idx]
            if self.blocks[last_bid].block_hash is None:
                parent_hash = 0
                if last_blk_idx > 0:
                    parent_hash = self.blocks[block_table[last_blk_idx - 1]].block_hash or 0
                chunk = tuple(all_token_ids[last_blk_idx * ps : (last_blk_idx + 1) * ps])
                h = self._compute_block_hash(parent_hash, chunk)
                if h not in self.hash_to_block:
                    self.blocks[last_bid].block_hash = h
                    self.hash_to_block[h] = last_bid

        needed_blocks = (cur_seq_len + 1 + ps - 1) // ps
        if needed_blocks > len(block_table):
            if self.num_free_blocks < 1:
                return False
            block_table.append(self._alloc_one_block())
        return True

    def free_blocks_of_request(self, block_table: List[int]) -> None:
        """请求结束后归还物理块：ref_count 归零时按是否有哈希决定进入 LRU 队列还是空闲池。"""
        for bid in block_table:
            blk = self.blocks[bid]
            blk.ref_count -= 1
            if blk.ref_count == 0:
                if self.enable_prefix_caching and blk.block_hash is not None:
                    # 放入 MRU 端，等待复用或未来 LRU 淘汰
                    self.evictable_blocks[bid] = None
                    self.evictable_blocks.move_to_end(bid)
                else:
                    self.free_blocks.append(bid)
        block_table.clear()
