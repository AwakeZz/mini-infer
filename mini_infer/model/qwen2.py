"""手写 Qwen2.5 Decoder-Only Transformer（零黑盒、张量形状全程标注）。

支持四个阶段的平滑演进（通过开关控制，不破坏前序阶段）：
    Stage 1: 连续 KV Cache + PyTorch SDPA
    Stage 2: PagedKVCache + Triton Multi-Batch GQA PagedAttention (Split-KV + LSE Merge)
    Stage 3: 融合算子替换 (Fused Add + RMSNorm, Fused RoPE + Paged KV Write)
    Stage 4: Decode 静态缓冲区 + CUDA Graph 固化

Qwen2.5-0.5B-Instruct 关键规格：
    vocab_size        = 151936
    hidden_size (H)   = 896
    intermediate (FF) = 4864
    num_layers        = 24
    num_q_heads (HQ)  = 14
    num_kv_heads(HKV) = 2   (GQA group = 7)
    head_dim (D)      = 64
    rms_norm_eps      = 1e-6
    rope_theta        = 1,000,000.0
    tie_word_embed    = True (lm_head 与 embed_tokens 共享同一份权重显存，省 260 MB)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_infer.config import Qwen2Config
from mini_infer.kernels.paged_attention import paged_attention_decode
from mini_infer.model.kv_cache import ContiguousKVCache, PagedKVCache


@dataclass
class PagedForwardMeta:
    """Stage 2/3/4 分页前向所需的元数据（全部为 GPU Tensor，热路径零 .item() 同步）。"""

    is_prefill: bool
    position_ids: torch.Tensor   # (B, S) int64
    slot_mapping: torch.Tensor   # (B * S,) int32，每个 token 写入的物理槽位 = phys * BS + off
    block_tables: torch.Tensor   # (B, max_num_blocks) int32
    seqlens: torch.Tensor        # (B,) int32，写入本次 token 后的总有效 KV 长度
    # Prefill 专用（非热路径，单条 Prefill 时的 Python int，用于 prefix cache 续写切片）
    prefill_start_pos: int = 0
    prefill_total_len: int = 0
    # 可选固定 Split-KV 段数（Stage 4 CUDA Graph 固化时使用）
    nsplit: Optional[int] = None


class RMSNorm(nn.Module):
    """均方根归一化：y = x * rsqrt(mean(x^2) + eps) * weight。"""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        x_norm = x_fp32 * torch.rsqrt(variance + self.eps)
        return self.weight * x_norm.to(input_dtype)


class RotaryEmbedding(nn.Module):
    """预计算 RoPE cos/sin 查找表（NeoX 风格：前后半维配对旋转）。

    cos_cache, sin_cache: (max_seq_len, head_dim)
    """

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int,
        theta: float = 1000000.0,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
        )
        positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # (max_seq_len, D/2)
        emb = torch.cat([freqs, freqs], dim=-1)   # (max_seq_len, D)
        self.register_buffer("cos_cache", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cache", emb.sin().to(dtype), persistent=False)

    def get_cos_sin(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cos_cache[position_ids], self.sin_cache[position_ids]


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """对 Q、K 施加 RoPE 旋转位置编码（标准 PyTorch 实现）。"""
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class Qwen2Attention(nn.Module):
    """带 GQA 的自注意力层，同时支持 Stage 1 连续 KV 与 Stage 2/3 分页 KV。"""

    def __init__(self, config: Qwen2Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_q_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim

        self.q_proj = nn.Linear(self.hidden_size, self.num_q_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_q_heads * self.head_dim, self.hidden_size, bias=False)
        # Stage 5 W4A16 模式下将 q/k/v 合并为单个 qkv_proj，减少 2 次线性层启动
        self.qkv_proj: Optional[nn.Module] = None

    def quantize_w4a16(self, group_size: int = 128) -> None:
        """Stage 5: 合并 q/k/v 为单个 W4A16 qkv_proj，并将 o_proj 量化为 W4A16，释放 FP16 权重。"""
        from mini_infer.kernels.w4a16_linear import W4A16Linear, quantize_weight_w4a16

        w_qkv = torch.cat([self.q_proj.weight.data, self.k_proj.weight.data, self.v_proj.weight.data], dim=0)
        b_qkv = torch.cat([self.q_proj.bias.data, self.k_proj.bias.data, self.v_proj.bias.data], dim=0)
        qw, sc, zp = quantize_weight_w4a16(w_qkv, group_size=group_size)
        self.qkv_proj = W4A16Linear(qw, sc, zp, bias=b_qkv, group_size=group_size)
        self.o_proj = W4A16Linear.from_linear(self.o_proj, group_size=group_size)
        # 释放旧 FP16 权重显存
        self.q_proj = None
        self.k_proj = None
        self.v_proj = None

    def forward_contiguous(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: ContiguousKVCache,
        start_pos: int,
    ) -> torch.Tensor:
        """Stage 1 连续 KV Cache 路径。"""
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin)
        k_full, v_full = kv_cache.update(self.layer_idx, k, v, start_pos)

        is_causal = seq_len > 1 and start_pos == 0
        attn_mask = None
        if seq_len > 1 and start_pos > 0:
            total_len = k_full.shape[2]
            q_pos = torch.arange(start_pos, start_pos + seq_len, device=q.device)[:, None]
            k_pos = torch.arange(total_len, device=q.device)[None, :]
            attn_mask = k_pos <= q_pos

        attn_out = F.scaled_dot_product_attention(
            q, k_full, v_full, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=True
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
        return self.o_proj(attn_out)

    def forward_paged(
        self,
        hidden_states: torch.Tensor,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        cos: Optional[torch.Tensor],
        sin: Optional[torch.Tensor],
        kv_cache: PagedKVCache,
        meta: PagedForwardMeta,
        use_fused_rope_kv: bool = False,
    ) -> torch.Tensor:
        """Stage 2/3/4 分页 KV Cache 路径。

        - Prefill (单条请求，支持 Prefix Cache 命中后仅计算未命中后缀)：
          将新 token 写入物理页，按 block_table 聚齐完整前缀 K/V 后走因果 SDPA。
        - Decode (Multi-Batch, 每条请求 S=1)：
          写入物理页后直接调用 Triton `paged_attention_decode`（GQA + Split-KV + LSE Merge）。
        """
        bsz, seq_len, _ = hidden_states.shape
        if self.qkv_proj is not None:
            qkv = self.qkv_proj(hidden_states)  # (B, S, (HQ + 2*HKV) * D)
            q_dim = self.num_q_heads * self.head_dim
            kv_dim = self.num_kv_heads * self.head_dim
            q, k, v = torch.split(qkv, [q_dim, kv_dim, kv_dim], dim=-1)
            q = q.contiguous().view(bsz, seq_len, self.num_q_heads, self.head_dim)
            k = k.contiguous().view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            v = v.contiguous().view(bsz, seq_len, self.num_kv_heads, self.head_dim)
        else:
            q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_q_heads, self.head_dim)
            k = self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)

        if use_fused_rope_kv:
            # Stage 3: 单 Triton Kernel 完成 RoPE + 原地写入 Paged KV Cache
            from mini_infer.kernels.fused_rope_kv import fused_rope_and_write_kv

            q_flat = q.view(bsz * seq_len, self.num_q_heads, self.head_dim)
            k_flat = k.view(bsz * seq_len, self.num_kv_heads, self.head_dim)
            v_flat = v.view(bsz * seq_len, self.num_kv_heads, self.head_dim)
            fused_rope_and_write_kv(
                q_flat,
                k_flat,
                v_flat,
                cos_cache,
                sin_cache,
                meta.position_ids.view(-1),
                meta.slot_mapping,
                kv_cache.k_cache[self.layer_idx],
                kv_cache.v_cache[self.layer_idx],
            )
        else:
            # Stage 2: 标准 PyTorch RoPE + 写入分页 KV Cache
            # q/k: (B, S, H, D) -> transpose -> (B, H, S, D)
            q_t = q.transpose(1, 2)
            k_t = k.transpose(1, 2)
            q_t, k_t = apply_rope(q_t, k_t, cos, sin)
            q = q_t.transpose(1, 2)  # (B, S, HQ, D)
            k_flat = k_t.transpose(1, 2).reshape(bsz * seq_len, self.num_kv_heads, self.head_dim)
            v_flat = v.reshape(bsz * seq_len, self.num_kv_heads, self.head_dim)
            kv_cache.write_kv(self.layer_idx, k_flat, v_flat, meta.slot_mapping)

        if meta.is_prefill:
            # Prefill: 单条请求 (B=1, S=uncached_len)
            assert bsz == 1
            k_full, v_full = kv_cache.gather_kv(
                self.layer_idx, meta.block_tables[0], meta.prefill_total_len
            )  # (1, HKV, total_len, D)
            q_sdpa = q.transpose(1, 2)  # (1, HQ, S, D)

            if meta.prefill_start_pos == 0:
                attn_out = F.scaled_dot_product_attention(
                    q_sdpa, k_full, v_full, is_causal=True, enable_gqa=True
                )
            else:
                # Prefix Cache 命中：新 token 位置为 [start_pos, total_len)，需下三角 causal mask
                q_pos = torch.arange(
                    meta.prefill_start_pos, meta.prefill_total_len, device=q.device
                )[:, None]
                k_pos = torch.arange(meta.prefill_total_len, device=q.device)[None, :]
                attn_mask = k_pos <= q_pos
                attn_out = F.scaled_dot_product_attention(
                    q_sdpa, k_full, v_full, attn_mask=attn_mask, enable_gqa=True
                )
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)
            return self.o_proj(attn_out)

        # Decode: Multi-Batch (B, 1, HQ, D) -> (B, HQ, D) -> Triton PagedAttention
        q_dec = q.squeeze(1).contiguous()  # (B, HQ, D)
        attn_out = paged_attention_decode(
            q=q_dec,
            k_cache=kv_cache.k_cache[self.layer_idx],
            v_cache=kv_cache.v_cache[self.layer_idx],
            block_tables=meta.block_tables,
            seqlens=meta.seqlens,
            nsplit=meta.nsplit,
        )  # (B, HQ, D)
        return self.o_proj(attn_out.view(bsz, 1, self.hidden_size))


class Qwen2MLP(nn.Module):
    """SwiGLU 前馈网络：down_proj(silu(gate_proj(x)) * up_proj(x))。"""

    def __init__(self, config: Qwen2Config) -> None:
        super().__init__()
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        # Stage 5 W4A16 模式下合并 gate/up 为单个 gate_up_proj + Fused SiLU*Mul
        self.gate_up_proj: Optional[nn.Module] = None

    def quantize_w4a16(self, group_size: int = 128) -> None:
        from mini_infer.kernels.w4a16_linear import W4A16Linear, quantize_weight_w4a16

        w_gu = torch.cat([self.gate_proj.weight.data, self.up_proj.weight.data], dim=0)
        qw, sc, zp = quantize_weight_w4a16(w_gu, group_size=group_size)
        self.gate_up_proj = W4A16Linear(qw, sc, zp, bias=None, group_size=group_size)
        self.down_proj = W4A16Linear.from_linear(self.down_proj, group_size=group_size)
        self.gate_proj = None
        self.up_proj = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.gate_up_proj is not None:
            from mini_infer.kernels.fused_silu_mul import fused_silu_mul

            gu = self.gate_up_proj(x)
            gate, up = torch.split(gu, [self.intermediate_size, self.intermediate_size], dim=-1)
            return self.down_proj(fused_silu_mul(gate, up))
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen2DecoderLayer(nn.Module):
    """单层 Transformer Decoder Block（Pre-Norm 残差结构）。"""

    def __init__(self, config: Qwen2Config, layer_idx: int) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Qwen2Attention(config, layer_idx)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Qwen2MLP(config)

    def forward_contiguous(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: ContiguousKVCache,
        start_pos: int,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn.forward_contiguous(hidden_states, cos, sin, kv_cache, start_pos)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states

    def forward_paged(
        self,
        hidden_states: torch.Tensor,
        residual: Optional[torch.Tensor],
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        cos: Optional[torch.Tensor],
        sin: Optional[torch.Tensor],
        kv_cache: PagedKVCache,
        meta: PagedForwardMeta,
        use_fused_rmsnorm: bool = False,
        use_fused_rope_kv: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """分页前向（同时支持 Stage 3 残差 + RMSNorm 算子融合）。"""
        if use_fused_rmsnorm:
            from mini_infer.kernels.fused_rmsnorm import fused_add_rmsnorm, rmsnorm_triton

            if residual is None:
                residual = hidden_states
                normed = rmsnorm_triton(hidden_states, self.input_layernorm.weight, self.input_layernorm.eps)
            else:
                normed, residual = fused_add_rmsnorm(
                    hidden_states, residual, self.input_layernorm.weight, self.input_layernorm.eps
                )
            attn_out = self.self_attn.forward_paged(
                normed, cos_cache, sin_cache, cos, sin, kv_cache, meta, use_fused_rope_kv
            )
            normed, residual = fused_add_rmsnorm(
                attn_out, residual, self.post_attention_layernorm.weight, self.post_attention_layernorm.eps
            )
            mlp_out = self.mlp(normed)
            return mlp_out, residual

        # 非融合路径（Stage 2）
        if residual is not None:
            hidden_states = hidden_states + residual
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)
        attn_out = self.self_attn.forward_paged(
            normed, cos_cache, sin_cache, cos, sin, kv_cache, meta, use_fused_rope_kv
        )
        hidden_states = residual + attn_out
        residual = hidden_states
        normed = self.post_attention_layernorm(hidden_states)
        mlp_out = self.mlp(normed)
        return mlp_out, residual


class Qwen2Model(nn.Module):
    """Qwen2 主干网络（Embedding + N 层 DecoderLayer + Final RMSNorm）。"""

    def __init__(self, config: Qwen2Config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Qwen2DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward_contiguous(
        self,
        input_ids: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: ContiguousKVCache,
        start_pos: int,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden_states = layer.forward_contiguous(hidden_states, cos, sin, kv_cache, start_pos)
        return self.norm(hidden_states)

    def forward_paged(
        self,
        input_ids: torch.Tensor,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        cos: Optional[torch.Tensor],
        sin: Optional[torch.Tensor],
        kv_cache: PagedKVCache,
        meta: PagedForwardMeta,
        use_fused_rmsnorm: bool = False,
        use_fused_rope_kv: bool = False,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual: Optional[torch.Tensor] = None
        for layer in self.layers:
            hidden_states, residual = layer.forward_paged(
                hidden_states,
                residual,
                cos_cache,
                sin_cache,
                cos,
                sin,
                kv_cache,
                meta,
                use_fused_rmsnorm=use_fused_rmsnorm,
                use_fused_rope_kv=use_fused_rope_kv,
            )
        if use_fused_rmsnorm:
            from mini_infer.kernels.fused_rmsnorm import fused_add_rmsnorm

            hidden_states, _ = fused_add_rmsnorm(
                hidden_states, residual, self.norm.weight, self.norm.eps
            )
            return hidden_states
        return self.norm(hidden_states + residual)


class Qwen2ForCausalLM(nn.Module):
    """完整因果语言模型（Qwen2Model + LM Head）。"""

    def __init__(
        self,
        config: Qwen2Config,
        max_seq_len: int = 2048,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        self.config = config
        self.model = Qwen2Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            # 权重共享：与 embed_tokens 共用同一显存，立省 151936 * 896 * 2 ≈ 260 MB 显存
            self.lm_head.weight = self.model.embed_tokens.weight

        self.rotary_emb = RotaryEmbedding(
            head_dim=config.head_dim,
            max_seq_len=max_seq_len,
            theta=config.rope_theta,
            device=device,
            dtype=dtype,
        )

    def load_weights(self, state_dict: Dict[str, torch.Tensor]) -> None:
        """从 safetensors 权重字典加载参数。"""
        if self.config.tie_word_embeddings:
            state_dict.pop("lm_head.weight", None)

        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        missing = [
            k for k in missing
            if "rotary_emb" not in k and not (self.config.tie_word_embeddings and k == "lm_head.weight")
        ]
        if missing or unexpected:
            raise RuntimeError(f"权重加载不匹配! missing={missing}, unexpected={unexpected}")

        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def quantize_w4a16(self, group_size: int = 128) -> None:
        """Stage 5: 将全部 24 层 Transformer 线性层原地量化为 W4A16（保留 embed_tokens/lm_head 为 FP16）。"""
        for layer in self.model.layers:
            layer.self_attn.quantize_w4a16(group_size=group_size)
            layer.mlp.quantize_w4a16(group_size=group_size)
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        kv_cache: ContiguousKVCache,
        start_pos: int,
        last_token_only: bool = True,
    ) -> torch.Tensor:
        """Stage 1 连续 KV 前向。"""
        bsz, seq_len = input_ids.shape
        pos_ids = torch.arange(start_pos, start_pos + seq_len, device=input_ids.device, dtype=torch.long)
        pos_ids = pos_ids.unsqueeze(0).expand(bsz, -1)
        cos, sin = self.rotary_emb.get_cos_sin(pos_ids)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)

        hidden = self.model.forward_contiguous(input_ids, cos, sin, kv_cache, start_pos)
        if last_token_only:
            hidden = hidden[:, -1:, :]
        return self.lm_head(hidden)

    @torch.inference_mode()
    def forward_paged(
        self,
        input_ids: torch.Tensor,
        kv_cache: PagedKVCache,
        meta: PagedForwardMeta,
        last_token_only: bool = True,
        use_fused_rmsnorm: bool = False,
        use_fused_rope_kv: bool = False,
    ) -> torch.Tensor:
        """Stage 2/3/4 分页 KV 前向（支持 Prefill 与 Multi-Batch Decode）。"""
        cos = sin = None
        if not use_fused_rope_kv:
            cos, sin = self.rotary_emb.get_cos_sin(meta.position_ids)  # (B, S, D)
            cos = cos.unsqueeze(1)  # (B, 1, S, D)
            sin = sin.unsqueeze(1)

        hidden = self.model.forward_paged(
            input_ids=input_ids,
            cos_cache=self.rotary_emb.cos_cache,
            sin_cache=self.rotary_emb.sin_cache,
            cos=cos,
            sin=sin,
            kv_cache=kv_cache,
            meta=meta,
            use_fused_rmsnorm=use_fused_rmsnorm,
            use_fused_rope_kv=use_fused_rope_kv,
        )
        if last_token_only:
            hidden = hidden[:, -1:, :]
        return self.lm_head(hidden)
