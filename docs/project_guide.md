# First-Principles Guide: Multi-GPU LLM Parallelism (`TP` vs. `PP` vs. `EP`)

## 1. The Core Problem: Why One GPU Is Not Enough

A compact 7B-class model quantized to 4-bit (~4.6 GB) fits comfortably on a single 16 GB GPU. In production, two constraints force deployments onto **2, 4, 8, or 16 GPUs working together**:

1. **The Model Is Too Big for One GPU's Memory (VRAM):**
   - A **70-billion parameter model (`Llama-3-70B`)** in 16-bit precision (`FP16`, 2 bytes per parameter) requires $70 \times 2 = \mathbf{140\text{ GB}}$ just to hold the weights—plus another `20–60 GB` for the **KV Cache** (the conversation memory for active users). Even a `$30,000` **NVIDIA H100 (`80 GB` VRAM)** cannot hold `140 GB` on a single chip.
   - Or on budget cloud hardware: a **14B–32B parameter model** (even in 4-bit or 8-bit) requires `16–24 GB` of VRAM, which overflows a single **16 GB NVIDIA T4**, forcing you to combine **two 16 GB T4 GPUs (`32 GB` total VRAM)**.
2. **One GPU Is Too Slow for the Required Latency:**
   - Even if a model barely fits on one GPU, a single GPU has a fixed memory bandwidth (e.g., `320 GB/s` on a T4). If you split the model's weights across 2 or 4 GPUs, all GPUs read their piece of the weights **simultaneously**, multiplying your theoretical memory bandwidth—**if and only if** the GPUs don't spend all their time waiting to talk to each other over the wire.

That *"waiting to talk to each other over the wire"* is the entire battleground of multi-GPU inference. This project proves **when splitting a model across GPUs makes it faster, when it makes it slower, and which splitting strategy (`TP`, `PP`, or `EP`) wins on each type of hardware.**

---

## 2. Plain-English Glossary of Every Abbreviation

Before looking at architectures, here is what every term and acronym actually means in plain English:

### A. Model Architectures: `Dense` vs. `MoE`

| Term | Full Name | Plain-English Meaning | Real-World Example |
| :--- | :--- | :--- | :--- |
| **Dense Model** | Dense Transformer | Every single word (token) generated must pass through **100% of the model's parameters (weights)**. If the model has 70 billion parameters, the GPU must read all 70 billion numbers from memory for every single word. | `Llama-3-70B`, `Gemma 4 E4B`, `Qwen2.5-14B` |
| **MoE** | **M**ixture **o**f **E**xperts | Instead of one giant neural network block in each layer, the layer is split into **many small "Experts"** (e.g., 8, 64, or 128 mini feed-forward networks) plus a lightweight traffic cop called a **Router (Gate)**. For each word, the Router picks **only the top 2 or 8 Experts** that are needed. That means a model might have **30 billion total parameters** sitting in memory, but only uses **3 billion active parameters** per word—making it fast like a 3B model while smart like a 30B model. | `Qwen3-30B-A3B` (30B total, 3B active), `Mixtral 8x7B`, `DeepSeek-V3`, `OLMoE-1B-7B` |

---

### B. The 3 Ways to Split a Model Across GPUs (`TP`, `PP`, `EP`)

Imagine an LLM is an **assembly line with 32 floors (layers)** in a factory, and you have **2 workers (GPU 0 and GPU 1)**. How do you divide the work?

| Strategy | Full Name | How It Splits the Model | The Catch (Communication Cost) |
| :--- | :--- | :--- | :--- |
| **`TP`** | **T**ensor **P**arallelism | **Splits every single layer in half horizontally (`Intra-Layer`).** Both GPU 0 and GPU 1 work on Floor 1 together (each holding 50% of Floor 1's matrices), combine their math results, then move to Floor 2 together, and so on up to Floor 32. | **High chatter:** GPU 0 and GPU 1 must stop and exchange partial sums **twice on every single floor** (`2 × 32 = 64` syncs per generated word!). Requires an ultra-fast cable between GPUs. |
| **`PP`** | **P**ipeline **P**arallelism | **Splits the floors sequentially (`Inter-Layer`).** GPU 0 owns Floors `1–16` completely. GPU 1 owns Floors `17–32` completely. GPU 0 processes a request through Floors `1–16`, sends the intermediate result across the wire **once** to GPU 1, and GPU 1 finishes Floors `17–32`. | **Tiny chatter (`1` hop instead of `64`), BUT creates "Pipeline Bubbles":** If there is only 1 user (`C=1`), GPU 1 sits completely idle (`0%` utilization) while GPU 0 works on Floors `1–16`. Only becomes efficient when many concurrent requests (`C=8, 32`) keep both GPUs busy like a real assembly line. |
| **`EP`** | **E**xpert **P**arallelism | **For `MoE` models only: puts different Experts on different GPUs.** If a layer has 8 Experts (`E0..E7`), GPU 0 holds `E0..E3` and GPU 1 holds `E4..E7`. When the Router decides which Expert a token needs, it sends the token to the GPU that owns that Expert, runs the math, and sends the result back. | **Avoids splitting small matrices:** Instead of chopping every small Expert in half (which wastes GPU efficiency), each GPU runs whole Experts and swaps tokens via an **`AllToAll`** exchange. |

```mermaid
flowchart TB
    subgraph TP_Box["1. Tensor Parallelism (TP=2): Split Every Layer in Half"]
        direction TB
        T_In["Input Token"] --> T_L1_0["GPU 0: Layer 1 (Left Half)"] & T_L1_1["GPU 1: Layer 1 (Right Half)"]
        T_L1_0 & T_L1_1 --> T_Sync1{{"AllReduce Sync (2x per Layer!)"}}
        T_Sync1 --> T_L2_0["GPU 0: Layer 2 (Left Half)"] & T_L2_1["GPU 1: Layer 2 (Right Half)"]
    end

    subgraph PP_Box["2. Pipeline Parallelism (PP=2): Split Layers by Stage"]
        direction TB
        P_In["Input Token"] --> P_G0["GPU 0: Layers 1 to 16 (Full Layers)"]
        P_G0 --> P_Send{{"1x Point-to-Point Send/Recv"}}
        P_Send --> P_G1["GPU 1: Layers 17 to 32 (Full Layers)"]
    end

    subgraph EP_Box["3. Expert Parallelism (EP=2, MoE Only): Split Experts Across GPUs"]
        direction TB
        E_In["Batch of Tokens"] --> E_Router["MoE Router (Picks Top-K Experts)"]
        E_Router --> E_A2A_1{{"AllToAll Token Dispatch"}}
        E_A2A_1 --> E_G0["GPU 0: Experts 0, 1, 2, 3"] & E_G1["GPU 1: Experts 4, 5, 6, 7"]
        E_G0 & E_G1 --> E_A2A_2{{"AllToAll Token Combine"}}
    end

    classDef gpu fill:#171b15,stroke:#a3e635,stroke-width:1.5px,color:#f3f5ef;
    classDef comm fill:#2b1919,stroke:#dc2626,stroke-width:1.5px,color:#fecaca;
    classDef io fill:#1c2019,stroke:#6b7280,stroke-width:1px,color:#d2d8cb;

    class T_L1_0,T_L1_1,T_L2_0,T_L2_1,P_G0,P_G1,E_G0,E_G1 gpu;
    class T_Sync1,P_Send,E_A2A_1,E_A2A_2 comm;
    class T_In,P_In,E_In,E_Router io;
```

---

### C. Hardware Interconnects & Communication Primitives (How GPUs Talk)

When GPU 0 needs to send numbers to GPU 1, what physical wire does the data travel across, and what software handles it?

| Term | What It Is | Typical Speed & Latency | Analogy |
| :--- | :--- | :--- | :--- |
| **`PCIe`** (Peripheral Component Interconnect Express) | The standard motherboard slot that connects GPUs to the CPU and to each other on cheaper servers (like AWS `g4dn`, GCP `T4`, or **Kaggle `2× T4`**). | **Slow & High Latency:**<br>• PCIe Gen3: `~12–16 GB/s`, `~10–25 µs` latency per hop<br>• PCIe Gen4: `~28–32 GB/s` | A two-lane country road with traffic lights (`CPU root complex`) in the middle. |
| **`NVLink` / `NVSwitch`** | NVIDIA's proprietary high-speed bridge soldered directly between high-end GPUs (`A100`, `H100`, `B200`) inside a single 8-GPU server node. | **Blazing Fast & Low Latency:**<br>• H100 NVLink 4: **`900 GB/s`** bidirectional, `~1–2 µs` latency | A 16-lane private superhighway directly between GPUs. |
| **`InfiniBand (IB)` / `RoCE`** | High-speed network cables connecting **separate 8-GPU servers (nodes)** across a datacenter rack (e.g., connecting Node 1's 8 H100s to Node 2's 8 H100s). | **Medium Speed:**<br>• NDR InfiniBand (`400 Gbps`): **`50 GB/s`** per NIC, `~2–5 µs` latency | A high-speed train connecting two different cities. |
| **`NCCL`** (pronounced *"Nickel"*) | **N**VIDIA **C**ollective **C**ommunications **L**ibrary | The C++/CUDA software library inside PyTorch, `vLLM`, and `SGLang` that executes multi-GPU data transfers over PCIe, NVLink, or InfiniBand. | The postal service / traffic controller for GPUs. |
| **`AllReduce`** | Used by **Tensor Parallelism (`TP`)**. Every GPU has a partial array of numbers; `AllReduce` sums them all together and gives every GPU the complete final sum. | Runs **twice per transformer layer** (`64–160 times` per generated token!). | Every worker in a room shouts their partial number so everyone can add them up before moving to the next step. |
| **`AllToAll`** | Used by **Expert Parallelism (`EP`)**. Each GPU sends specific tokens to whichever GPU holds the Expert those tokens need. | Runs twice per MoE layer, but only sends the tokens that routed to remote GPUs. | Sorting mail by zip code and sending each bag to the right post office. |
| **`P2P Send/Recv`** | **P**oint-**t**o-**P**oint Send/Receive. Used by **Pipeline Parallelism (`PP`)**. GPU 0 sends the hidden state at Layer 16 directly to GPU 1. | Runs **only once per pipeline boundary** per micro-batch! | Handing a baton to the next runner in a relay race. |

---

## 3. The Physics (Why Engineers Get Burned by `TP` on PCIe & Multi-Node)

Here is the core mathematical insight of this project—explained simply.

Every time GPUs communicate over a wire (`PCIe`, `NVLink`, or `InfiniBand`), the time it takes has **two parts** (known as the **$\alpha\text{–}\beta$ Hockney Communication Model**):

$$T_{\text{comm}} = \underbrace{\alpha}_{\text{Fixed Startup Latency per Hop}} + \underbrace{\frac{\text{Bytes Transferred}}{\beta_{\text{bandwidth}}}}_{\text{Data Transfer Time}}$$

1. **$\alpha$ (Alpha — Fixed Per-Message Latency):** Even if you send just **1 byte** across PCIe, waking up `NCCL`, crossing the PCIe bus, and synchronizing the two GPUs takes roughly **`10 to 20 microseconds` (`0.015 ms`)**.
2. **Now multiply that by `TP = 2` on a 32-layer model:**
   - In **Tensor Parallelism (`TP`)**, `NCCL AllReduce` is called **twice per layer** (once after Self-Attention, once after the MLP/Feed-Forward block).
   - For a 32-layer model, generating **one single token** requires $2 \times 32 = \mathbf{64\text{ separate }AllReduce\text{ synchronizations}}$.
   - Even if the data is small, $64\text{ syncs} \times 0.25\text{ ms}$ of PCIe P2P overhead adds **`~15 to 25 ms` of pure communication dead-time to every single token**!
3. **Compare that to Pipeline Parallelism (`PP = 2`):**
   - GPU 0 runs Layers `1..16` locally with **zero** cross-GPU syncs.
   - Then it performs **1 single P2P transfer** to GPU 1.
   - GPU 1 runs Layers `17..32` locally with **zero** cross-GPU syncs.
   - Instead of paying the PCIe latency penalty **64 times per token**, `PP = 2` pays it **1 time**!

```mermaid
sequenceDiagram
    autonumber
    participant G0 as GPU 0 (T4 #1)
    participant Bus as PCIe Bus (No NVLink)
    participant G1 as GPU 1 (T4 #2)

    Note over G0,G1: Tensor Parallelism (TP=2): 2 AllReduce Syncs on EVERY Layer (64x for 32 Layers)
    activate G0
    activate G1
    G0->>Bus: Layer 1 Attention Partial Sum
    G1->>Bus: Layer 1 Attention Partial Sum
    Bus-->>G0: AllReduce Summed Result (PCIe Latency Hit #1)
    Bus-->>G1: AllReduce Summed Result
    G0->>Bus: Layer 1 MLP Partial Sum
    G1->>Bus: Layer 1 MLP Partial Sum
    Bus-->>G0: AllReduce Summed Result (PCIe Latency Hit #2)
    Bus-->>G1: AllReduce Summed Result
    Note over G0,G1: ... Repeats for Layers 2..32 (64 Total PCIe Syncs per Token!) ...
    deactivate G0
    deactivate G1

    Note over G0,G1: Pipeline Parallelism (PP=2): Local Math, Only 1 Transfer at Layer 16!
    activate G0
    G0->>G0: Compute Layers 1..16 Locally (Zero PCIe Traffic!)
    G0->>Bus: Send Layer 16 Activation Tensor (1x Transfer)
    deactivate G0
    activate G1
    Bus->>G1: Receive Layer 16 Activation Tensor
    G1->>G1: Compute Layers 17..32 Locally (Zero PCIe Traffic!)
    deactivate G1
```

---

## 4. What We Are Going to Build & Prove in This Project

This project has **two complementary tracks** so that our findings cover both **real physical multi-GPU hardware (`2× NVIDIA T4` on Kaggle)** and **datacenter-scale clusters (`2× 8×H100` nodes with NVLink + InfiniBand)**:

### Track 1: Empirical Multi-GPU Hardware Benchmark (`2× NVIDIA Tesla T4`, `32 GB` Total VRAM)

Using **`2× NVIDIA Tesla T4 GPUs` (`16 GB` each = `32 GB` total VRAM)** connected via **PCIe Host Bridge (`PHB`, No NVLink)**, we run **vLLM** across a `C = 1, 8, 32` concurrency ladder to verify **3 concrete production laws**:

1. **Experiment A — The PCIe Tensor-Parallel Tax (`TP = 1` vs. `TP = 2` vs. `PP = 2` on Dense Models):**
   - Take a model that fits on 1 GPU (`Gemma 4 E4B` / `Qwen2.5-7B-AWQ`) and compare running it on **`1 GPU (TP=1)`** vs. **`2 GPUs Tensor Parallel (TP=2)`** vs. **`2 GPUs Pipeline Parallel (PP=2)`**.
   - **What we will prove:** Over PCIe without NVLink, blindly turning on `--tensor-parallel-size 2` for a model that already fits on 1 GPU actually **hurts single-user latency (`C=1`)** because the `2 × L` PCIe `AllReduce` latency penalty outweighs the extra memory bandwidth—whereas at `C = 32` (or when a larger model like `Qwen2.5-14B` *requires* 2 GPUs to fit in VRAM), **`TP=2` vs. `PP=2`** exhibits a sharp throughput and TTFT crossover!
2. **Experiment B — Dense vs. Mixture-of-Experts (`MoE`) Multi-GPU Scaling (`TP = 2` vs. `EP = 2`):**
   - Run an open-weight **MoE model** (such as `OLMoE-1B-7B` or `Qwen1.5-MoE-A2.7B` / `Qwen3-30B-A3B`) across the `2× T4` GPUs comparing standard **Tensor Parallelism (`TP=2`)** against **Expert Parallelism (`--enable-expert-parallel` / `EP=2`)**.
   - **What we will prove:** Show why slicing already-small MoE expert matrices with `TP` underutilizes GPU cores and triggers excessive `AllReduce` traffic, whereas `EP` keeps expert matrices intact and routes tokens across GPUs.
3. **Experiment C — Direct `NCCL` Hardware Bandwidth & Latency Microbenchmark (`torch.distributed`):**
   - Measure the exact physical **`AllReduce`**, **`AllToAll`**, and **`P2P Send/Recv`** latency ($\alpha$) and effective bus bandwidth ($\beta$) between the two T4 GPUs across tensor sizes from `4 KB` (single-token decode) to `64 MB` (batched prefill).

---

### Track 2: Multi-Node Roofline & Parallelism Decision Simulator (`sim/`)

Because a client with **`2× 8×H100` nodes (`16 GPUs`)** serving **`Llama-3.1-405B` (Dense)** or **`DeepSeek-V3` / `Qwen3-235B-A22B` (MoE)** needs to know whether to configure `TP=8, PP=2` or `TP=16` or `EP=16`, we will build a calibrated **First-Principles Roofline & Collective Communication Simulator** (`sim/parallelism_roofline.py`) anchored by our empirical `NCCL` measurements:

- Takes any model spec (`Dense` or `MoE`, layers, hidden dimension, experts, active top-$k$) and any cluster topology (`PCIe`, `NVLink 900 GB/s`, `InfiniBand 400 Gbps`).
- Computes exact **Compute Time + Memory-Bandwidth Time + Collective Communication Time (`AllReduce` / `AllToAll` / `P2P`) + Pipeline Bubble Overhead**.
- Generates **regime decision maps** showing the exact crossover points between:
  1. **`TP` vs. `PP`** across interconnect speeds (`PCIe` vs. `NVLink` vs. cross-node `InfiniBand`).
  2. **`TP` vs. `EP`** as the number of MoE experts scales from `8` to `128`.
  3. **Hybrid `TP=8 (Intra-Node NVLink) + PP=2 (Inter-Node InfiniBand)`** vs. naive `TP=16` across two 8×H100 nodes.

---

## 5. Summary of the Final Decision Rubric We Will Produce

By the end of this project, our data and plots will establish four clear engineering rules:

| Scenario | Winner | Why (First-Principles Reason) |
| :--- | :--- | :--- |
| **Model fits on 1 GPU (`VRAM < GPU Capacity`)** | **`TP = 1` (Data Parallelism / Replicas)** | Never split a model across GPUs if it fits on one GPU and passes your TTFT SLA. Running **2 independent `TP=1` replicas** behind a load balancer gives **$2\times$ throughput with zero (`0 ms`) inter-GPU communication overhead**. |
| **Multi-GPU inside a single node WITH `NVLink` (`8× H100` / `8× A100`) — Dense Model** | **`TP = 2, 4, 8`** | `NVLink` (`900 GB/s`, `~1 µs` latency) makes `AllReduce` nearly free, so `TP` cuts both single-user latency (`TPOT`) and prefill (`TTFT`) nearly linearly. |
| **Multi-GPU WITHOUT `NVLink` (PCIe `2× T4` / `L4`) OR Cross-Node over Ethernet/InfiniBand** | **`PP` inside slow links** (or **`TP` intra-node + `PP` inter-node**) | `TP` across slow PCIe or cross-node network links stalls `2 × num_layers` times per token. `PP` crosses the slow link **only once per pipeline stage**, winning at moderate-to-high concurrency (`C ≥ 8`). |
| **MoE Model with many experts (`16–128` experts) at high concurrency (`C ≥ 16`)** | **Expert Parallelism (`EP`)** | `TP` slices each small expert matrix into tiny shards that starve GPU Tensor Cores. `EP` keeps full expert matrices on each GPU and uses `AllToAll` token dispatch. |
