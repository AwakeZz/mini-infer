# mini-infer

极简、可运行、面试级可深挖的端到端大模型推理引擎（纯 PyTorch + 手写 Triton 算子，零 vLLM/SGLang 黑盒）。

在单卡 **NVIDIA RTX 3050 Ti Laptop GPU（4 GB 显存，Ampere sm_86，实测峰值带宽 180.5 GB/s）** 上运行 **Qwen2.5-0.5B-Instruct**：
- **FP16 路径（Stage 1 → 4）**：将单流 TPOT 从 HF 基线 `39.86 ms/tok` 优化至 **`6.41 ms/tok`**（6.22x 加速，达 FP16 理论访存带宽极限 `5.54 ms/tok` 的 **~86%**）；
- **W4A16 量化路径（Stage 5）**：通过手写 **Group-wise INT4 反量化融合 GEMV/GEMM Triton 算子 + QKV/Gate-Up 合并 + Fused SiLU×Mul**，直接突破 FP16 物理带宽墙：
  - `B=1` TPOT 降至 **`3.94 ms/tok`**（相对 HF **10.1x** 加速，单流 **`239.0 tok/s`**），稳态峰值显存降至 **`628.4 MB`**（比 FP16 省 40.3%）；
  - `B=8` Continuous Batching 并发吞吐突破 **`1,090.5 tok/s`**（相对 HF 单流 **43.4x**），峰值显存仅 **`677.2 MB`**。

---

## 1. 五阶段演进与端到端性能对比

测试条件：`Qwen2.5-0.5B-Instruct`，`prompt_len=128`，`gen_len=128`，Warmup=2，Repeat=5（中位数，`torch.cuda.Event` 计时，冷启动无 Prefix Cache 复用）：

| 引擎 / 阶段 | Batch | Prompt | Gen | TTFT (ms) | TPOT (ms/tok) | 吞吐 (tok/s) | 峰值显存 (MB) | 相对 HF 加速 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| HF transformers (FP16) | 1 | 128 | 128 | 46.23 | 39.86 | 25.1 | 966.8 | 1.00x |
| Stage 1: PyTorch 连续 KV | 1 | 128 | 128 | 37.62 | 36.19 | 27.6 | 990.2 | 1.10x |
| Stage 2+3: Paged + 融合算子 | 1 | 128 | 128 | 33.78 | 20.94 | 47.5 | 1014.9 | 1.89x |
| Stage 4: FP16 + CUDA Graph | 1 | 128 | 128 | 34.67 | 6.42 | 150.7 | 1053.2 | 6.00x (TPOT 6.21x) |
| Stage 4: FP16 + CUDA Graph (B=4) | 4 | 128 | 128 | 33.35 | 7.00 | 459.7 | 1082.4 | 18.3x |
| Stage 4: FP16 + CUDA Graph (B=8) | 8 | 128 | 128 | 32.54 | 7.12 | 819.2 | 1109.7 | 32.6x |
| **Stage 5: W4A16 + CUDA Graph** | **1** | **128** | **128** | **35.61** | **3.94** | **239.0** | **628.4** | **9.52x (TPOT 10.1x)** |
| **Stage 5: W4A16 + CUDA Graph (B=4)** | **4** | **128** | **128** | **34.90** | **4.30** | **664.0** | **653.3** | **26.5x** |
| **Stage 5: W4A16 + CUDA Graph (B=8)** | **8** | **128** | **128** | **36.92** | **4.39** | **1090.5** | **677.2** | **43.4x** |

### Roofline 理论下界分析
- **FP16 物理墙**：Qwen2.5-0.5B FP16 权重 `~1.0 GB`，RTX 3050 Ti 实测有效带宽 `180.5 GB/s` → `B=1` 理论下界 `1.0 GB / 180.5 GB/s ≈ 5.54 ms/tok`（Stage 4 跑出 `6.42 ms/tok`，达理论上限 ~86%）。
- **W4A16 破墙原理**：将 24 层 Transformer 线性层（716 MB）量化为 Group-wise INT4（`group_size=128`，压缩为 ~190 MB），保留 `embed_tokens/lm_head` 为 FP16（272 MB，与 AWQ/vLLM 工业实践一致以保精度），总每步权重要求带宽从 `988 MB` 降至 `462 MB`，理论下界骤降至 **`2.56 ms/tok`**（实测 `3.94 ms/tok`，成功突破 FP16 物理极限！）。

---

## 2. 手写 Triton 算子精度与带宽实测

对照 PyTorch FP32 参考实现（分母采用本机实测显存带宽 `180.5 GB/s`）：

| 算子 | 形状 | 全局 L2 相对误差 | 实测耗时 | 实测带宽 / 加速 |
| :--- | :--- | :---: | :---: | :--- |
| `paged_attention_decode` (Multi-Batch + GQA 14/2 + Split-KV) | `B=8, HQ=14, HKV=2, D=64, BS=16` | `0.000140` | — | 零 `.item()` 同步，兼容 CUDA Graph |
| `fused_add_rmsnorm` | `4096 × 896` (FP16) | `0.000370` | `0.1649 ms` | **178.1 GB/s (98.7% 峰值)**，vs PyTorch **5.32x** |
| `fused_rope_and_write_kv` | `N=2048, HQ=14, HKV=2, D=64` | `0.000208` | `0.0686 ms` | **141.4 GB/s (78.3% 峰值)**，含随机分页散写 |
| `fused_silu_mul` | `1024 × 4864` (FP16) | `0.000207` | `0.1679 ms` | **178.0 GB/s (98.6% 峰值)**，vs PyTorch **1.67x** |
| `w4a16_matmul` (`gate_up`, `group_size=128`) | `1 × 896 → 9728` (INT4→FP16) | `0.00029` | `0.0425 ms` | **109.3 GB/s (60.6% 峰值)**，vs FP16 cuBLAS **2.31x** |
| `w4a16_matmul` (`down`, `SPLIT_K=4`) | `8 × 4864 → 896` (INT4→FP16) | `0.00030` | `0.0358 ms` | vs FP16 cuBLAS **1.86x** |

---

## 3. Stage 6 生产级/面试高频特性实测

### 3.1 W4A16 量化精度定量评测（`benchmarks/eval_quant_quality.py`）
在中英文技术与 Python 代码混合语料（339 个预测 token）上对比不同 `group_size` 的精度-显存权衡：

| 量化配置 | PPL (越低越好) | ΔPPL | Top-1 一致率 | Top-5 一致率 | 平均 KL 散度 | 静态显存 (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| FP16 基线 | 22.064 | — | 100.0% | 100.0% | 0.0000 | 974.4 |
| W4A16 (`gs=128`) | 26.051 | +3.987 (+18.1%) | 77.9% | 97.9% | 0.2538 | 500.0 |
| W4A16 (`gs=64`) | 25.082 | +3.017 (+13.7%) | 79.1% | 96.2% | 0.2119 | 512.2 |
| W4A16 (`gs=32`) | 24.529 | +2.464 (+11.2%) | 83.2% | 98.5% | 0.1703 | 535.0 |

### 3.2 Chunked Prefill 压低长 Prompt 尾延迟毛刺（ITL）
在线 2 条 Decode 请求运行到第 5 步时突发插入 1024-token 长 Prompt：
- **关闭 Chunked Prefill**：在线请求 `Max ITL` 尖峰 **`362.34 ms`**；
- **开启 Chunked Prefill (`chunk=64`)**：在线请求 `Max ITL` 尖峰降至 **`78.78 ms`**（**尾延迟毛刺降低 4.60x**，且生成结果 100% 逐 Token 一致）。

### 3.3 LIFO Preemption（显存抢占与重计算恢复）
在极限显存池（`num_gpu_blocks=14`，仅 224 tokens 容量）上并发运行 4 条总需求 ~260 tokens 的请求：
- 零 OOM 自动触发 LIFO 抢占与重算恢复，全部 `4 × 48` tokens 与大显存基线 **100% 逐 Token 一致**。

### 3.4 Zero-Sync Device-Side CUDA Graph Decode（全设备端零同步闭环）
通过手写 `_advance_decode_state_kernel` 在 GPU 端原地推进 `input_ids / position_ids / seqlens / slot_mapping`，消除每步末尾 `.tolist()` 触发的 `cudaStreamSynchronize`：
- **B=1**：TPOT `3.99 ms → 3.78 ms/tok`（相对 HF **10.5x** 加速，纯 Decode 吞吐 **`264.5 tok/s`**）
- **B=4**：TPOT `4.28 ms → 4.06 ms/tok`（纯 Decode 吞吐 **`985.2 tok/s`**）
- **B=8**：TPOT `4.43 ms → 4.19 ms/tok`（纯 Decode 吞吐 **`1,910.1 tok/s`**）

---

## 4. 项目目录结构

```text
mini-infer/
├── mini_infer/
│   ├── __init__.py                  # 自动修正空 TRITON_CACHE_DIR
│   ├── config.py                    # Qwen2Config & EngineConfig (Stage 1~5 开关)
│   ├── loader.py                    # ModelScope 优先 / hf-mirror 回退 + safetensors 加载
│   ├── model/
│   │   ├── kv_cache.py              # ContiguousKVCache (S1) + PagedKVCache (S2)
│   │   └── qwen2.py                 # 手写 Qwen2ForCausalLM (含 tie_word_embeddings & W4A16 替换)
│   ├── kernels/
│   │   ├── paged_attention.py       # Stage 2: Multi-Batch + GQA(14/2) + Split-KV + LSE Merge
│   │   ├── fused_rmsnorm.py         # Stage 3: Fused Residual Add + RMSNorm
│   │   ├── fused_rope_kv.py         # Stage 3: Fused RoPE + Paged KV Cache 原地写入
│   │   ├── w4a16_linear.py          # Stage 5: Group-wise INT4 量化打包 + Triton 融合反量化 GEMV/GEMM
│   │   └── fused_silu_mul.py        # Stage 5: Fused SiLU * Mul (SwiGLU)
│   └── runtime/
│       ├── block_manager.py         # Stage 2: page_size=16 物理块池 + 链式哈希 LRU Prefix Caching
│       ├── sampler.py               # Stage 6: Greedy / Temperature / Top-K / Top-P 采样器
│       ├── scheduler.py             # Stage 2/6: Continuous Batching + Chunked Prefill + LIFO Preemption
│       ├── cuda_graph.py            # Stage 4/6: Decode CUDA Graph + 全设备端零同步步进 Kernel
│       └── engine.py                # 统一推理入口
├── tests/
│   ├── test_stage1_align.py         # Stage 1 vs HF 逐 Token 100% 对拍
│   ├── test_stage2_paged.py         # PagedAttn 乱序块 + LRU Prefix Cache + B=4/8 对拍
│   ├── test_stage3_kernels.py       # 融合算子 FP32 精度、带宽与端到端对拍
│   ├── test_stage4_cudagraph.py     # CUDA Graph vs Eager (B=1/4) 逐 Token 对拍
│   ├── test_stage5_w4a16.py         # W4A16 & Fused SiLU*Mul 精度 + 带宽 vs cuBLAS
│   ├── test_stage5_e2e.py           # W4A16 CUDA Graph 对拍与端到端生成质量抽样
│   └── test_stage6_interview_features.py  # Sampler / Chunked Prefill / Preemption / Zero-Sync 验收
└── benchmarks/
    ├── bench_common.py              # Warmup + torch.cuda.Event 计时与峰值显存统计
    ├── bench_e2e.py                 # 五阶段端到端性能对比脚本
    ├── eval_quant_quality.py        # W4A16 (gs=128/64/32) PPL / Top-1 / Top-5 / KL 定量评测
    └── profile_nsys.ps1             # Nsight Systems 抓时间线脚本（对比 Launch Gap）
```

---

## 5. 快速运行与验证

```powershell
$PY = "G:\venvs\triton\Scripts\python.exe"

# 逐阶段验收测试
& $PY tests/test_stage1_align.py
& $PY tests/test_stage2_paged.py
& $PY tests/test_stage3_kernels.py
& $PY tests/test_stage4_cudagraph.py
& $PY tests/test_stage5_w4a16.py
& $PY tests/test_stage5_e2e.py
& $PY tests/test_stage6_interview_features.py

# W4A16 量化精度定量评测 (PPL / Top-1 / Top-5 / KL)
& $PY benchmarks/eval_quant_quality.py

# 五阶段端到端性能对比
& $PY benchmarks/bench_e2e.py --stages hf stage1 stage2_3 stage4 stage5 stage5_b4 stage5_b8 --prompt-len 128 --gen-len 128

# 抓取 Nsight Systems 时间线 (生成 benchmarks/profiles/eager_decode.nsys-rep & graph_decode.nsys-rep)
powershell -ExecutionPolicy Bypass -File benchmarks/profile_nsys.ps1
```
