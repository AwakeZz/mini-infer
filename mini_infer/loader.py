"""模型下载与权重加载模块。

设计原则：
1. 优先支持国内镜像 `HF_ENDPOINT=https://hf-mirror.com`，失败时自动回退 ModelScope。
2. 推理时直接用 `safetensors` 加载权重到我们手写的 Qwen2Model，不套 HF 模型黑盒。
3. HF `transformers` 仅用于加载 tokenizer 以及单元测试中的黄金基线对拍。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

import torch
from safetensors.torch import load_file

from mini_infer.config import Qwen2Config

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


def resolve_model_dir(model_id: str = DEFAULT_MODEL_ID) -> Path:
    """返回本地模型目录；若本地未缓存则自动下载（优先 ModelScope，回退 hf-mirror）。"""
    local_path = Path(model_id)
    if local_path.is_dir() and (local_path / "config.json").exists():
        return local_path

    # 1. 优先尝试 ModelScope（国内阿里云 CDN 稳定且快）
    ms_err = None
    if os.environ.get("MINI_INFER_SOURCE", "modelscope").lower() == "modelscope":
        try:
            from modelscope import snapshot_download as ms_download

            path = ms_download(model_id)
            return Path(path)
        except Exception as e:
            ms_err = e
            print(f"[loader] ModelScope 不可用 ({e})，回退到 hf-mirror...")

    # 2. 回退到 HuggingFace 镜像
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    try:
        from huggingface_hub import snapshot_download

        path = snapshot_download(
            repo_id=model_id,
            allow_patterns=["*.json", "*.safetensors", "vocab.*", "merges.txt", "tokenizer.*"],
        )
        return Path(path)
    except Exception as hf_err:
        raise RuntimeError(
            f"模型 {model_id} 下载失败。\n"
            f"  - modelscope 错误: {ms_err}\n"
            f"  - hf-mirror 错误: {hf_err}"
        ) from hf_err


def load_safetensors_weights(model_dir: Path, device: str = "cuda", dtype: torch.dtype = torch.float16) -> Dict[str, torch.Tensor]:
    """从 safetensors 文件加载所有权重到指定设备与精度。"""
    st_files = sorted(model_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"在 {model_dir} 中未找到 .safetensors 权重文件")

    state_dict: Dict[str, torch.Tensor] = {}
    for st_file in st_files:
        # 先加载到 CPU 再统一 cast + 搬运到 GPU，避免临时显存峰值翻倍
        tensors = load_file(str(st_file), device="cpu")
        for k, v in tensors.items():
            state_dict[k] = v.to(device=device, dtype=dtype)
    return state_dict


def load_config_and_weights(
    model_id: str = DEFAULT_MODEL_ID,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
) -> tuple[Path, Qwen2Config, Dict[str, torch.Tensor]]:
    """一站式返回 (模型目录, Qwen2Config, 权重字典)。"""
    model_dir = resolve_model_dir(model_id)
    config = Qwen2Config.from_json(model_dir / "config.json")
    weights = load_safetensors_weights(model_dir, device=device, dtype=dtype)
    return model_dir, config, weights
