# Tensor Parallelism vs. Pipeline Parallelism vs. Expert Parallelism at Scale

**Summary:** Empirical multi-GPU interconnect & serving benchmark (`2× NVIDIA Tesla T4` over `PHB` PCIe Host Bridge + `NVIDIA A100-SXM4-40GB` silicon calibration) paired with a calibrated Hockney $\alpha\text{–}\beta$ Roofline simulator projecting **Dense** (`Qwen2.5`, `Llama-3.1-70B/405B`) and **Mixture-of-Experts** (`OLMoE-1B-7B`, `DeepSeek-V3`) parallelism tradeoffs across `PCIe`, `NVLink 4`, and `2× 8×H100 NDR InfiniBand` clusters.

---

## 1. Problem Statement & Hardware Topology First

Multi-GPU LLM serving failures rarely stem from model weights—they stem from matching the wrong parallelism primitive (`TP`, `PP`, or `EP`) to the physical interconnect topology reported by `nvidia-smi topo -m`:

```text
      GPU0   GPU1   CPU Affinity   NUMA Affinity
GPU0   X     PHB    0-3            0
GPU1  PHB     X     0-3            0
```

When two GPUs are connected by **`PHB`** (PCIe Host Bridge via the CPU root complex) rather than **`NV#`** (NVLink), every collective synchronization pays PCIe + Host Bridge arbitration latency. Yet default deployment guides routinely recommend `--tensor-parallel-size N` unconditionally—causing severe throughput regressions on PCIe servers and cross-node InfiniBand clusters.

---

## 2. Empirical Hardware Verification (`30` Sweeps + `24` `NCCL` Probes)

### 2.1 Direct `NCCL` Wire Telemetry on `2× Tesla T4 (PHB)`

Using `scripts/kaggle/nccl_microbench.py` (`torchrun --nproc_per_node=2`, `FP16`, `40` timed iterations per size from `4 KB` to `64 MB`):

| Collective | Parallelism Mode | `4 KB` P50 (`ms`) | `64 KB` P50 (`ms`) | `1 MB` P50 (`ms`) | `64 MB` P50 (`ms`) | Peak Bus BW (`GB/s`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`AllReduce`** | `TP = 2` | `0.153` | `0.152` | `0.392` | `16.722` | **`4.01`** |
| **`AllToAll`** | `EP = 2` | `0.090` | `0.097` | `0.229` | `7.715` | **`4.35`** |
| **`P2P Send/Recv`** | `PP = 2` | `0.103` | `0.114` | `0.160` | `6.673` | **`10.36`** |

**Physical Root Cause:** Over a virtualized `PHB` root complex, unidirectional `P2P Send/Recv` sustains **`10.36 GB/s`**, whereas bidirectional `AllReduce` suffers root-complex contention and saturates at **`4.01 GB/s`** (`2.58×` slower than `P2P`, `112×` slower than H100 `NVLink 4`). At single-token decode sizes (`4–64 KB`), every `AllReduce` costs **`0.153 ms`**, which repeats `2 × num_layers` times per generated token.

---

### 2.2 Discovery #1 — The `PHB` Tensor-Parallelism Regression (`Qwen2.5-3B`)

When `Qwen2.5-3B-Instruct` (`6.2 GB` FP16, `36` layers) fits cleanly on a single `16 GB` T4:
* **`TP=1` (1 GPU):** `16.67 tok/s` (`C=1`, `TPOT 60.0 ms`) → **`442.66 tok/s` (`C=32`, `TPOT 67.8 ms`)**.
* **`TP=2` (2 GPUs):** **`10.08 tok/s` (`C=1`, `TPOT 101.2 ms`)** → **`260.78 tok/s` (`C=32`, `TPOT 118.4 ms`)**.
* **`PP=2` (2 GPUs):** **`20.50 tok/s` (`C=1`, `TPOT 48.9 ms`)** → **`328.33 tok/s` (`C=32`, `TPOT 93.4 ms`)**.

**Verdict:** Enabling `TP=2` over `PHB` degraded throughput by **`-41.1%` vs. a single GPU** (and **`3.39×` worse** than running two independent `TP=1` Data Parallel replicas at `~885 tok/s`). Even when comparing two 2-GPU modes directly, `PP=2` beat `TP=2` by **`2.03×` at `C=1`** and **`+25.9%` at `C=32`** because `PP=2` crosses `PHB` once instead of `72` times per token.

---

### 2.3 Discovery #2 — Why a `7.6B` Model Beat a `3.1B` Model Under `TP=2` (`Layer-Depth Dominance`)

Under `TP=2` on `2× T4`, **`Qwen2.5-7B-Instruct` (`7.6B` params, `28` layers)** outperformed **`Qwen2.5-3B-Instruct` (`3.1B` params, `36` layers)** across every concurrency tier:
* **`C=1`:** `12.30 tok/s` (`81.6 ms` TPOT) vs. `10.08 tok/s` (`101.2 ms` TPOT) — **`+22.0%` faster**
* **`C=32`:** `334.23 tok/s` (`89.9 ms` TPOT) vs. `260.78 tok/s` (`118.4 ms` TPOT) — **`+28.2%` faster**

**First-Principles Explanation:** Because `TP=2` executes two `AllReduce` barriers per transformer layer, `Qwen2.5-3B` incurs **`72` `PHB` syncs/token** while `Qwen2.5-7B` incurs only **`56` `PHB` syncs/token**. In the latency-bound `PHB` regime, cutting `16` collective barriers per token outweighs reading `2.5×` more model weights from `320 GB/s` GDDR6.

When `Qwen2.5-7B` (`15.2 GB` FP16) physically overflows a single T4 (`15.0 GiB`):
* At **`C=1`**, **`PP=2` beats `TP=2` by `+41.5%`** (`17.41` vs. `12.30 tok/s`, `57.1` vs. `81.6 ms` TPOT).
* At **`C=32`**, **`TP=2`** pulls ahead on prefill latency (**`TTFT 822.9 ms` vs. `1,210.6 ms`**) and matches steady-state throughput (`334.23` vs. `328.10 tok/s`) because `28` wide layers provide enough compute per `AllReduce` to amortize the `PHB` sync during heavy batched prefill.

---

### 2.4 Discovery #3 — Empirical MoE Active-Expert Saturation (`A100`) vs. `PHB` `EP=2` Collapse (`2× T4`)

1. **On `NVIDIA A100-SXM4-40GB` (`1,380.0 GB/s` measured HBM2e, `277.0 TFLOPS` BF16):**
   * Dense `Qwen2.5-7B` (`15.2 GB`) and `Qwen2.5-14B` (`29.4 GB`) tracked our HBM Roofline within **`0.2%–0.9%`** at `C=1..8` (`12.03 ms` and `23.31 ms` TPOT), staying flat from `C=1 → C=8` (`+1.6%`).
   * Sparse **`OLMoE-1B-7B` (`64` experts, `top-8`, `1.3B` active / `6.9B` total)** jumped **`2.37×`** in TPOT from `C=1 → C=8` (`2.75 ms → 6.51 ms`) as expected unique active experts per batch rose from `8` to $64(1 - (56/64)^8) = 42.0$, saturating at `11.43 ms` (`8,980.0 tok/s` system throughput at `C=128`, beating Dense `7B` by `1.41×` and Dense `14B` by `2.64×`).
2. **On `2× Tesla T4 (PHB)` with `--enable-expert-parallel` (`EP=2`):**
   * `OLMoE-1B-7B` collapsed to **`6.03 tok/s` (`C=1`, `TPOT 154.7 ms`)** and **`39.51 tok/s` (`C=32`, `TPOT 646.6 ms`, `TTFT 21.5 s`)**—**`41×` slower than `1× A100`** (`1,623.7 tok/s`) and **`8.5×` slower than Dense `Qwen2.5-7B`** on the same `2× T4` GPUs.
   * **Root Cause Verified in Server Logs:** vLLM logged `Config file not found at .../fused_moe/configs/E=64,N=512,device_name=Tesla_T4.json`, falling back to untuned default Triton MoE tile configs while paying `16×` per-layer `PHB` `AllToAll` token dispatch/combine syncs. **Lesson:** Expert Parallelism requires both fast interconnects (`NVLink` / `NDR IB`) and architecture-tuned `fused_moe` kernels (`sm_80+`).

---

## 3. Calibrated Multi-Node Scaling (`2× 8×H100`, `400 Gbps` NDR InfiniBand)

Calibrated against our A100 silicon telemetry (`81.2%` effective HBM2e vs. datasheet, **`12.2%` overall MAPE** across all 12 A100 sweeps) and hierarchical intra-NVLink / inter-IB collectives in [`sim/parallelism_roofline.py`](../sim/parallelism_roofline.py):

| Cluster & Model | Strategy | `C` | Cluster `tok/s` | TPOT (`ms`) | Comm Share (`%`) | Dominant Regime |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`2× 8×H100` · `Llama-3.1-405B (FP8)`** | `TP=16` *(Cross-Node IB)* | `32` | `784` | `40.8` | **`73.7%`** | `COMM_BOUND` *(Avoid)* |
| **`2× 8×H100` · `Llama-3.1-405B (FP8)`** | **`TP=8, PP=2`** *(NVLink + IB)* | `32` | **`1,806`** | **`28.3`** | `25.1%` | **Interactive SLA Winner (`≤35 ms`)** |
| **`2× 8×H100` · `Llama-3.1-405B (FP8)`** | `TP=4, PP=4` | `32` | `2,192` | `46.5` | `8.6%` | Batch-Throughput Winner |
| **`2× 8×H100` · `DeepSeek-V3 (671B FP8)`** | `TP=16` *(Cross-Node IB)* | `128` | `3,570` | `35.8` | `46.9%` | `COMM_BOUND` + Small-GEMM Loss |
| **`2× 8×H100` · `DeepSeek-V3 (671B FP8)`** | **`TP=8 + EP=16, DP=2`** | `64` | `2,740` | **`23.3`** | `18.4%` | **Best Interactive MoE (`C ≤ 64`)** |
| **`2× 8×H100` · `DeepSeek-V3 (671B FP8)`** | **`Attn DP=16 + EP=16`** | `128` | **`4,750`** | **`27.0`** | `14.1%` | **Best High-Batch MoE (`C ≥ 128`)** |

---

## 4. Production Decision Rubric

1. **Always run `nvidia-smi topo -m` first.** Never turn on `TP > 1` blindly on `PHB`/`SYS` PCIe topologies.
2. **If the model fits on 1 GPU (`VRAM < GPU Capacity`):** Run **`TP=1` with `DP` replicas** behind a router. Zero collective overhead (`442.7 tok/s` per T4 vs. `260.8 tok/s` for `TP=2`).
3. **If a Dense model overflows 1 GPU over `PHB` PCIe:** Use **`PP=2`** for low concurrency (`+41.5%` faster at `C=1`) and deep models (`36+` layers); only consider `TP=2` for wide, shallow models (`≤28` layers) with heavy batched prefill (`C ≥ 32`).
4. **Across multi-node `8× H100` clusters:** Keep **`TP ≤ 8`** strictly inside `NVLink`; bridge nodes with **`PP`** (Dense) or hierarchical **`EP`** (`DeepSeek-V3` / high-expert MoE).
5. **For sparse MoE (`64–256` experts):** Verify tuned `fused_moe` kernel profiles exist for the target GPU architecture (`sm_80+`) before enabling `EP`; otherwise untuned MoE dispatch + PCIe `AllToAll` collapses throughput below dense baselines.
