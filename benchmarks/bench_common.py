"""统一 Benchmark 工具模块（Warmup + torch.cuda.Event 精准计时 + 峰值显存统计）。"""

from __future__ import annotations

from dataclasses import dataclass
import statistics
from typing import Callable, List

import torch


# 本机 RTX 3050 Ti 实测硬件基线（来自 ops-lab/check.py）
PEAK_BW_GBPS = 180.5
PEAK_TFLOPS_FP16_TC = 18.2


@dataclass
class BenchMetrics:
    """端到端推理基准指标汇总。"""

    name: str
    batch_size: int
    prompt_len: int
    gen_len: int
    ttft_ms: float
    tpot_ms: float
    throughput_tok_s: float
    peak_vram_mb: float


def measure_cuda_ms(fn: Callable[[], None], warmup: int = 5, repeat: int = 20) -> float:
    """使用 torch.cuda.Event 精确测量 GPU 函数的中位数耗时（ms）。"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times: List[float] = []
    for _ in range(repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def reset_peak_vram() -> None:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()


def get_peak_vram_mb() -> float:
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def format_markdown_table(rows: List[BenchMetrics]) -> str:
    """将多组端到端指标格式化为 Markdown 对比表。"""
    lines = [
        "| 引擎 / 阶段 | Batch | Prompt | Gen | TTFT (ms) | TPOT (ms/tok) | 吞吐 (tok/s) | 峰值显存 (MB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r.name} | {r.batch_size} | {r.prompt_len} | {r.gen_len} | "
            f"{r.ttft_ms:.2f} | {r.tpot_ms:.2f} | {r.throughput_tok_s:.1f} | {r.peak_vram_mb:.1f} |"
        )
    return "\n".join(lines)
