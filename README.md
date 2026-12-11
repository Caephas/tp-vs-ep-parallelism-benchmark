# Tensor Parallelism (`TP`) vs. Pipeline Parallelism (`PP`) vs. Expert Parallelism (`EP`) at Scale

Empirical multi-GPU serving benchmark (`2× NVIDIA Tesla T4` over `PHB` PCIe Host Bridge + `NVIDIA A100-SXM4-40GB` silicon calibration) and calibrated Roofline communication simulator (`PCIe PHB` vs. `NVLink 4` vs. `2× 8×H100 NDR InfiniBand`) for selecting optimal parallelism strategies across **Dense** and **Mixture-of-Experts (`MoE`)** LLMs.

---

## 1. Key Engineering Findings (`30` Hardware Sweeps + `24` `NCCL` Wire Probes)

1. **`PHB` PCIe Host Bridge Chokes `AllReduce` to `4.01 GB/s` (`2.58×` Slower Than `P2P`):**
   * Direct `torch.distributed` `NCCL` probing across `2× Tesla T4` (`nvidia-smi topo -m` → `PHB`, no NVLink) measured **`0.153 ms` (`153 µs`)** latency per small-tensor `AllReduce` (`4–64 KB`) and **`4.01 GB/s`** peak bidirectional bus bandwidth (`112×` slower than `H100 NVLink`).
   * Unidirectional `P2P Send/Recv` (used by `PP=2`) reached **`10.36 GB/s`** (`2.58×` faster) and executes only **once per token** (`0.103 ms`) instead of **`56–72×` per token**.
2. **The `PHB` Tensor-Parallelism Regression (`-41.1%` Slower Than 1 GPU):**
   * Serving **`Qwen2.5-3B-Instruct` (`36` layers, fits on `1× T4`)**: enabling `TP=2` across `PHB` dropped `C=1` speed by **`-39.5%`** (`16.67 → 10.08 tok/s`, `TPOT 60.0 → 101.2 ms`) and `C=32` throughput by **`-41.1%`** (`442.66 → 260.78 tok/s` — **`3.39×` slower** than `2×` independent `TP=1` Data Parallel replicas).
   * **`PP=2`** beat `TP=2` by **`2.03×` at `C=1`** (`20.50` vs. `10.08 tok/s`) and **`+25.9%` at `C=32`** (`328.33` vs. `260.78 tok/s`).
3. **Layer-Depth Dominates Over Parameter Count Under `PHB` `TP=2` (`7B` Beats `3B` by `28%`):**
   * Under `TP=2`, **`Qwen2.5-7B-Instruct` (`7.6B` params, `28` layers → `56` `AllReduce` syncs/token)** ran **`22%–28%` faster** than **`Qwen2.5-3B-Instruct` (`3.1B` params, `36` layers → `72` `AllReduce` syncs/token)**: `12.30` vs. `10.08 tok/s` at `C=1` and `334.23` vs. `260.78 tok/s` at `C=32`. Eliminating `16` `PHB` sync barriers per token outweighed reading `2.5×` more weights.
4. **Empirical MoE Active-Expert Saturation (`A100-SXM4-40GB`) vs. `PHB` `EP=2` Collapse (`2× T4`):**
   * On **`NVIDIA A100-SXM4-40GB`** (`1,380 GB/s` measured HBM2e, `277 TFLOPS` BF16), Dense `Qwen2.5-7B` held flat TPOT from `C=1 → 8` (`12.03 → 12.22 ms`), while **`OLMoE-1B-7B` (`64` experts, `top-8`)** scaled `2.37×` in TPOT (`2.75 → 6.51 ms`) as unique active experts jumped from `8 → ~42/64`, reaching **`8,980 tok/s`** at `C=128` (`1.41×` faster than Dense `7B`, `2.64×` faster than Dense `14B`).
   * On **`2× T4 (PHB)`**, `OLMoE-1B-7B` with **`EP=2`** collapsed to **`6.03 tok/s` (`C=1`)** and **`39.51 tok/s` (`C=32`, `TPOT 646.6 ms`, `TTFT 21.5 s`)** due to `PHB` `AllToAll` overhead compounded by missing Turing `fused_moe` tuning configs (`E=64,N=512,device_name=Tesla_T4.json`).
5. **Calibrated `2× 8×H100` (`NDR InfiniBand`) Multi-Node Projections (`12.2%` MAPE on A100):**
   * **`Llama-3.1-405B (FP8)` at `C=32`:** Naive cross-node `TP=16` spends **`73.7%`** of decode time in `AllReduce` (`40.8 ms` TPOT, `784 tok/s`). Hybrid **`TP=8 (NVLink) + PP=2 (InfiniBand)`** cuts TPOT to **`28.3 ms`** and boosts throughput **`2.3×` to `1,806 tok/s`**.
   * **`DeepSeek-V3 (671B-A37B FP8)`:** Hybrid **`TP=8 + EP=16, DP=2`** delivers lowest latency for `C=1..64` (`3.9–23.3 ms`), while **`Attn DP=16 + EP=16`** overtakes at `C=128` (`27.0 ms` TPOT, `4,750 tok/s`).

---

## 2. Empirical Hardware Results

### A. Dual-T4 Multi-GPU Sweeps (`2× NVIDIA Tesla T4`, `PHB`, `vLLM 0.35.0`, `FP16`)

Full raw telemetry: [`results/benchmark_summary.csv`](results/benchmark_summary.csv) & [`results/nccl_telemetry.csv`](results/nccl_telemetry.csv).

| Model | Type | Strategy | `C` | System `tok/s` | User `tok/s` | TTFT P50 (`ms`) | TPOT P50 (`ms`) | TPOT P99 (`ms`) | VRAM (`GPU0+GPU1 MiB`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen2.5-3B`** (`36L`) | Dense | **`TP=1`** | `1` | `16.67` | `16.68` | **`64.9`** | `60.0` | `60.5` | `12,275 + 0` |
| **`Qwen2.5-3B`** (`36L`) | Dense | **`TP=1`** | `8` | `129.43` | `16.52` | `222.6` | `60.5` | `61.0` | `12,289 + 0` |
| **`Qwen2.5-3B`** (`36L`) | Dense | **`TP=1`** | `32` | **`442.66`** | `14.73` | `624.9` | `67.8` | `69.7` | `12,405 + 0` |
| **`Qwen2.5-3B`** (`36L`) | Dense | `TP=2` | `1` | `10.08` | `10.11` | `106.2` | `101.2` | `103.1` | `11,997 + 11,997` |
| **`Qwen2.5-3B`** (`36L`) | Dense | `TP=2` | `8` | `78.04` | `9.93` | `310.9` | `100.8` | `104.2` | `12,019 + 12,019` |
| **`Qwen2.5-3B`** (`36L`) | Dense | `TP=2` | `32` | `260.78` | `8.45` | `659.5` | `118.4` | `119.7` | `12,103 + 12,103` |
| **`Qwen2.5-3B`** (`36L`) | Dense | `PP=2` | `1` | **`20.50`** | **`20.65`** | `93.1` | **`48.9`** | `49.4` | `12,219 + 12,409` |
| **`Qwen2.5-3B`** (`36L`) | Dense | `PP=2` | `8` | `85.19` | `10.75` | **`163.3`** | `92.9` | `93.9` | `12,235 + 12,445` |
| **`Qwen2.5-3B`** (`36L`) | Dense | `PP=2` | `32` | `328.33` | `10.68` | **`599.2`** | `93.4` | `95.8` | `12,343 + 12,553` |
| **`Qwen2.5-7B`** (`28L`) | Dense | `TP=2` | `1` | `12.30` | `12.32` | **`90.4`** | `81.6` | `82.2` | `11,939 + 11,939` |
| **`Qwen2.5-7B`** (`28L`) | Dense | `TP=2` | `8` | **`95.14`** | **`12.17`** | `312.2` | **`82.3`** | `83.4` | `11,979 + 11,979` |
| **`Qwen2.5-7B`** (`28L`) | Dense | `TP=2` | `32` | **`334.23`** | `11.12` | **`822.9`** | `89.9` | `92.4` | `12,081 + 12,081` |
| **`Qwen2.5-7B`** (`28L`) | Dense | `PP=2` | `1` | **`17.41`** | **`17.50`** | `94.3` | **`57.1`** | `57.2` | `12,101 + 12,283` |
| **`Qwen2.5-7B`** (`28L`) | Dense | `PP=2` | `8` | `91.72` | `11.74` | **`310.7`** | `85.7` | `86.9` | `12,129 + 12,321` |
| **`Qwen2.5-7B`** (`28L`) | Dense | `PP=2` | `32` | `328.10` | **`11.24`** | `1,210.6` | **`88.6`** | `95.3` | `12,303 + 12,515` |
| **`OLMoE-1B-7B`** (`64E`) | MoE | `EP=2` | `1` | `6.03` | `6.46` | `938.6` | `154.7` | `155.4` | `12,629 + 12,629` |
| **`OLMoE-1B-7B`** (`64E`) | MoE | `EP=2` | `8` | `13.50` | `1.83` | `4,928.2` | `544.0` | `591.8` | `12,635 + 12,635` |
| **`OLMoE-1B-7B`** (`64E`) | MoE | `EP=2` | `32` | `39.51` | `1.54` | `21,532.0` | `646.6` | `738.0` | `12,675 + 12,675` |

### B. Single-GPU Silicon Calibration (`NVIDIA A100-SXM4-40GB`, `vLLM 0.35.0`, `BF16`)

Measured HBM2e copy bandwidth: **`1,380.0 GB/s`** (`88.7%` of spec) · Measured BF16 GEMM: **`277.0 TFLOPS`** (`88.8%` of spec). Full CSV: [`results/a100_calibration.csv`](results/a100_calibration.csv).

| Model (`BF16`) | Type | `C` | System `tok/s` | User `tok/s` | TTFT P50 (`ms`) | TPOT P50 (`ms`) | Roofline Sim (`ms`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen2.5-7B`** | Dense | `1` / `8` / `32` / `128` | `82.5` / `633.2` / `2,229.5` / `6,361.3` | `83.1` / `81.8` / `75.6` / `60.5` | `22.8` / `62.7` / `124.7` / `407.8` | `12.03` / `12.22` / `13.34` / `16.70` | `12.07` / `12.11` / `12.25` / `12.81` |
| **`Qwen2.5-14B`** | Dense | `1` / `8` / `32` / `128` | `42.7` / `333.3` / `1,163.9` / `3,399.0` | `42.9` / `42.6` / `38.8` / `31.1` | `34.9` / `90.5` / `193.1` / `743.2` | `23.31` / `23.45` / `25.96` / `31.75` | `23.36` / `23.50` / `23.98` / `25.90` |
| **`OLMoE-1B-7B`** | MoE | `1` / `8` / `32` / `128` | `344.9` / `1,175.3` / `1,623.7` / **`8,980.0`** | **`360.8`** / `153.5` / `118.9` / `87.2` | `18.5` / `42.7` / `1,436.1` / `330.5` | **`2.75`** / `6.51` / `8.41` / `11.43` | `2.02` / `7.55` / `11.24` / `12.66` |

---

## 3. Visualizations

![PHB NCCL Telemetry](results/plots/nccl_phb_telemetry.png)
![Empirical Dual-T4 Sweeps](results/plots/empirical_dual_t4.png)
![A100 Dense vs MoE Calibration](results/plots/a100_dense_vs_moe_calibration.png)
![PCIe vs NVLink Roofline](results/plots/pcie_vs_nvlink_roofline.png)
![MoE Scaling 16x H100](results/plots/tp_vs_ep_moe_scaling.png)

---

## 4. Quick Reproduction

```bash
# Run unit & physics invariant selftests locally
PYTHONPATH=. python3 -m harness.selftest

# Regenerate all calibrated Roofline & empirical plots
PYTHONPATH=. python3 scripts/plot.py --results-dir results

# Dual-GPU T4 (Kaggle GPU T4 x2) — import scripts/kaggle/dual_t4_benchmark.ipynb
```

Full architectural analysis, failure modes, and production rubric: [`docs/writeup.md`](docs/writeup.md) · Plain-English concept guide: [`docs/project_guide.md`](docs/project_guide.md).
