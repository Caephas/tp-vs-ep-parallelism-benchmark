from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


Regime = Literal[
    "VRAM_OOM",
    "COMM_BOUND",
    "MEM_BW_BOUND",
    "COMPUTE_BOUND",
    "PIPELINE_BUBBLE_BOUND",
]


@dataclass(frozen=True)
class InterconnectSpec:
    name: str
    bandwidth_gb_s: float
    latency_us: float


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    gpu_model: str
    vram_gb: float
    hbm_bw_gb_s: float
    fp16_tflops: float
    gpus_per_node: int
    intra_node: InterconnectSpec
    inter_node: InterconnectSpec


@dataclass(frozen=True)
class ModelSpec:
    name: str
    is_moe: bool
    num_layers: int
    hidden_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    ffn_dim: int
    total_params_b: float
    active_params_b: float
    num_experts: int = 1
    top_k_experts: int = 1
    bytes_per_param: float = 2.0
    kv_bytes_per_elem: float = 2.0

    @property
    def weights_gb(self) -> float:
        return self.total_params_b * self.bytes_per_param

    @property
    def active_weights_gb(self) -> float:
        return self.active_params_b * self.bytes_per_param


@dataclass(frozen=True)
class ParallelismConfig:
    tp: int = 1
    pp: int = 1
    ep: int = 1
    dp: int = 1

    @property
    def total_gpus(self) -> int:
        # In vLLM/SGLang, EP spans TP x DP (experts distributed across the non-PP pool)
        # or is explicitly orthogonal when dp=1, ep=tp. Total GPU count is tp * pp * dp.
        return self.tp * self.pp * self.dp

    @property
    def label(self) -> str:
        parts = [f"TP={self.tp}", f"PP={self.pp}"]
        if self.ep > 1:
            parts.append(f"EP={self.ep}")
        if self.dp > 1:
            parts.append(f"DP={self.dp}")
        return " ".join(parts)


@dataclass(frozen=True)
class SimulationResult:
    hardware: str
    model: str
    config: ParallelismConfig
    concurrency: int
    prompt_tokens: int
    output_tokens: int
    fits_in_vram: bool
    weights_per_gpu_gb: float
    kv_cache_per_gpu_gb: float
    total_vram_per_gpu_gb: float
    ttft_ms: float
    tpot_ms: float
    e2e_ms: float
    system_throughput_tok_s: float
    per_user_tok_s: float
    decode_compute_ms: float
    decode_hbm_ms: float
    decode_comm_ms: float
    decode_bubble_ms: float
    comm_overhead_pct: float
    dominant_regime: Regime


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "t4_pcie_2x": HardwareProfile(
        name="t4_pcie_2x",
        gpu_model="NVIDIA Tesla T4 (16GB)",
        vram_gb=15.0,
        hbm_bw_gb_s=320.0,
        fp16_tflops=65.0,
        gpus_per_node=2,
        intra_node=InterconnectSpec(
            name="PCIe Host Bridge PHB (Measured NCCL)",
            bandwidth_gb_s=4.01,
            latency_us=76.3,
        ),
        inter_node=InterconnectSpec(
            name="25GbE Ethernet",
            bandwidth_gb_s=3.0,
            latency_us=45.0,
        ),
    ),
    "l40s_pcie_4x": HardwareProfile(
        name="l40s_pcie_4x",
        gpu_model="NVIDIA L40S (48GB)",
        vram_gb=46.0,
        hbm_bw_gb_s=864.0,
        fp16_tflops=362.0,
        gpus_per_node=4,
        intra_node=InterconnectSpec(
            name="PCIe Gen4 x16 (No NVLink)",
            bandwidth_gb_s=26.0,
            latency_us=14.0,
        ),
        inter_node=InterconnectSpec(
            name="100GbE RoCE",
            bandwidth_gb_s=12.5,
            latency_us=18.0,
        ),
    ),
    "a100_sxm_40gb": HardwareProfile(
        name="a100_sxm_40gb",
        gpu_model="NVIDIA A100-SXM4-40GB",
        vram_gb=39.5,
        hbm_bw_gb_s=1555.0,
        fp16_tflops=312.0,
        gpus_per_node=8,
        intra_node=InterconnectSpec(
            name="NVLink 3 (NVSwitch)",
            bandwidth_gb_s=300.0,
            latency_us=2.5,
        ),
        inter_node=InterconnectSpec(
            name="200Gbps HDR InfiniBand",
            bandwidth_gb_s=25.0,
            latency_us=6.0,
        ),
    ),
    "h100_sxm_8x": HardwareProfile(
        name="h100_sxm_8x",
        gpu_model="NVIDIA H100 SXM5 (80GB)",
        vram_gb=78.0,
        hbm_bw_gb_s=3350.0,
        fp16_tflops=989.0,
        gpus_per_node=8,
        intra_node=InterconnectSpec(
            name="NVLink 4 (NVSwitch)",
            bandwidth_gb_s=450.0,
            latency_us=2.0,
        ),
        inter_node=InterconnectSpec(
            name="400Gbps NDR InfiniBand",
            bandwidth_gb_s=50.0,
            latency_us=5.0,
        ),
    ),
    "h100_cluster_2x8": HardwareProfile(
        name="h100_cluster_2x8",
        gpu_model="2x 8x NVIDIA H100 SXM5 (80GB)",
        vram_gb=78.0,
        hbm_bw_gb_s=3350.0,
        fp16_tflops=989.0,
        gpus_per_node=8,
        intra_node=InterconnectSpec(
            name="NVLink 4 (NVSwitch)",
            bandwidth_gb_s=450.0,
            latency_us=2.0,
        ),
        inter_node=InterconnectSpec(
            name="400Gbps NDR InfiniBand",
            bandwidth_gb_s=50.0,
            latency_us=5.0,
        ),
    ),
}


MODEL_SPECS: dict[str, ModelSpec] = {
    "qwen2.5_7b_fp16": ModelSpec(
        name="Qwen2.5-7B-Instruct (FP16)",
        is_moe=False,
        num_layers=28,
        hidden_dim=3584,
        num_heads=28,
        num_kv_heads=4,
        head_dim=128,
        ffn_dim=18944,
        total_params_b=7.6,
        active_params_b=7.6,
        bytes_per_param=2.0,
    ),
    "qwen2.5_14b_bf16": ModelSpec(
        name="Qwen2.5-14B-Instruct (BF16)",
        is_moe=False,
        num_layers=48,
        hidden_dim=5120,
        num_heads=40,
        num_kv_heads=8,
        head_dim=128,
        ffn_dim=13824,
        total_params_b=14.7,
        active_params_b=14.7,
        bytes_per_param=2.0,
    ),
    "qwen2.5_14b_awq4": ModelSpec(
        name="Qwen2.5-14B-Instruct (AWQ-4bit)",
        is_moe=False,
        num_layers=48,
        hidden_dim=5120,
        num_heads=40,
        num_kv_heads=8,
        head_dim=128,
        ffn_dim=13824,
        total_params_b=14.7,
        active_params_b=14.7,
        bytes_per_param=0.55,
    ),
    "olmoe_1b_7b_fp16": ModelSpec(
        name="OLMoE-1B-7B-Instruct (FP16)",
        is_moe=True,
        num_layers=16,
        hidden_dim=2048,
        num_heads=16,
        num_kv_heads=16,
        head_dim=128,
        ffn_dim=1024,
        total_params_b=6.9,
        active_params_b=1.3,
        num_experts=64,
        top_k_experts=8,
        bytes_per_param=2.0,
    ),
    "mixtral_8x7b_fp16": ModelSpec(
        name="Mixtral-8x7B (FP16)",
        is_moe=True,
        num_layers=32,
        hidden_dim=4096,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        ffn_dim=14336,
        total_params_b=46.7,
        active_params_b=12.9,
        num_experts=8,
        top_k_experts=2,
        bytes_per_param=2.0,
    ),
    "llama3_70b_fp16": ModelSpec(
        name="Llama-3.1-70B (FP16)",
        is_moe=False,
        num_layers=80,
        hidden_dim=8192,
        num_heads=64,
        num_kv_heads=8,
        head_dim=128,
        ffn_dim=28672,
        total_params_b=70.6,
        active_params_b=70.6,
        bytes_per_param=2.0,
    ),
    "llama3_405b_fp8": ModelSpec(
        name="Llama-3.1-405B (FP8)",
        is_moe=False,
        num_layers=126,
        hidden_dim=16384,
        num_heads=128,
        num_kv_heads=8,
        head_dim=128,
        ffn_dim=53248,
        total_params_b=405.0,
        active_params_b=405.0,
        bytes_per_param=1.0,
        kv_bytes_per_elem=1.0,
    ),
    "deepseek_v3_fp8": ModelSpec(
        name="DeepSeek-V3 671B-A37B (FP8)",
        is_moe=True,
        num_layers=61,
        hidden_dim=7168,
        num_heads=128,
        # MLA compresses KV cache to 576 elements/layer (~2.25 equivalent GQA heads of dim 128).
        num_kv_heads=4,
        head_dim=128,
        ffn_dim=2048,
        total_params_b=671.0,
        active_params_b=37.0,
        num_experts=256,
        top_k_experts=8,
        bytes_per_param=1.0,
        kv_bytes_per_elem=1.0,
    ),
}
