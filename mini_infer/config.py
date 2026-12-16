"""模型结构配置与推理引擎运行配置。"""

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass
class Qwen2Config:
    """Qwen2.5-0.5B-Instruct 模型超参数（从 config.json 解析）。"""

    vocab_size: int = 151936
    hidden_size: int = 896
    intermediate_size: int = 4864
    num_hidden_layers: int = 24
    num_attention_heads: int = 14
    num_key_value_heads: int = 2
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    tie_word_embeddings: bool = True
    eos_token_id: int = 151645

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_kv_groups(self) -> int:
        # GQA 分组数：Qwen2.5-0.5B 中 14 / 2 = 7 个 Q head 共享 1 个 KV head
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_json(cls, path: str | Path) -> "Qwen2Config":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        eos = raw.get("eos_token_id", 151645)
        if isinstance(eos, list):
            eos = eos[0]
        return cls(
            vocab_size=raw["vocab_size"],
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            num_hidden_layers=raw["num_hidden_layers"],
            num_attention_heads=raw["num_attention_heads"],
            num_key_value_heads=raw["num_key_value_heads"],
            max_position_embeddings=raw.get("max_position_embeddings", 32768),
            rms_norm_eps=raw.get("rms_norm_eps", 1e-6),
            rope_theta=raw.get("rope_theta", 1000000.0),
            tie_word_embeddings=raw.get("tie_word_embeddings", True),
            eos_token_id=eos,
        )


@dataclass
class EngineConfig:
    """推理引擎运行配置（控制 Stage 1 ~ Stage 4 的各阶段特性开关）。"""

    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    device: str = "cuda"
    dtype: str = "float16"
    # Stage 1 连续 KV Cache 最大长度（4 GB 显存下 2048 非常宽裕）
    max_seq_len: int = 2048
    # Stage 2 分页配置
    use_paged_attention: bool = False
    page_size: int = 16
    num_gpu_blocks: int = 256  # 256 * 16 = 4096 tokens 物理显存池
    enable_prefix_caching: bool = False
    # Chunked Prefill 分块大小（0 表示关闭、整段 Prefill；>0 如 64/128 表示按块穿插 Decode）
    max_prefill_chunk_size: int = 0
    # Stage 3 Triton 融合算子开关
    use_fused_rmsnorm: bool = False
    use_fused_rope_kv: bool = False
    # Stage 4 Decode CUDA Graph 开关
    use_cuda_graph: bool = False
    # Stage 5 W4A16 (INT4 权重量化 + Triton 反量化融合线性层 + QKV/GateUp 合并 + Fused SiLU*Mul)
    use_w4a16: bool = False
    w4a16_group_size: int = 128
