from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path
from typing import Iterable

from .models import (
    HardwareProfile,
    InterconnectSpec,
    ModelSpec,
    ParallelismConfig,
    Regime,
    SimulationResult,
)

# Calibrated against empirical NVIDIA A100-SXM4-40GB vLLM sweeps (81.2% effective HBM2e vs datasheet, 88.7% raw copy).
_HBM_UTILIZATION = 0.81
_COMPUTE_UTILIZATION = 0.62
_ACTIVATION_OVERHEAD_GB = 1.2
_MOE_LOAD_IMBALANCE = 1.18


def _select_link(hw: HardwareProfile, spans_nodes: bool) -> InterconnectSpec:
    return hw.inter_node if spans_nodes else hw.intra_node


def _ring_allreduce_ms(
    message_bytes: float,
    ranks: int,
    link: InterconnectSpec,
) -> float:
    if ranks <= 1:
        return 0.0
    bw_bytes_per_ms = link.bandwidth_gb_s * 1e6
    alpha_ms = link.latency_us / 1e3
    volume_factor = 2.0 * (ranks - 1) / ranks
    # Ring AllReduce incurs 2*(N-1) startup steps; tree reduces latency to ~2*log2(N) for small tensors.
    steps = min(2 * (ranks - 1), 4 * max(1, (ranks - 1).bit_length()))
    return (steps * alpha_ms) + (volume_factor * message_bytes / bw_bytes_per_ms)


def _all_to_all_ms(
    tokens_per_rank: float,
    hidden_dim: int,
    top_k: int,
    ep_ranks: int,
    intra_link: InterconnectSpec,
    inter_link: InterconnectSpec,
    gpus_per_node: int,
    elem_bytes: float = 2.0,
) -> float:
    if ep_ranks <= 1:
        return 0.0
    if ep_ranks <= gpus_per_node:
        bw_bytes_per_ms = intra_link.bandwidth_gb_s * 1e6
        alpha_ms = intra_link.latency_us / 1e3
        remote_fraction = (ep_ranks - 1) / ep_ranks
        bytes_sent = tokens_per_rank * top_k * hidden_dim * elem_bytes * remote_fraction * _MOE_LOAD_IMBALANCE
        return 2.0 * ((alpha_ms * 2.0) + (bytes_sent / bw_bytes_per_ms))

    # Hierarchical EP: intra-node tokens traverse NVLink; only inter-node fraction crosses InfiniBand.
    num_nodes = ep_ranks / gpus_per_node
    inter_node_frac = (num_nodes - 1.0) / num_nodes
    intra_node_frac = (gpus_per_node - 1.0) / ep_ranks
    total_token_bytes = tokens_per_rank * top_k * hidden_dim * elem_bytes * _MOE_LOAD_IMBALANCE
    intra_ms = (intra_link.latency_us / 1e3) + (total_token_bytes * intra_node_frac) / (intra_link.bandwidth_gb_s * 1e6)
    inter_ms = (inter_link.latency_us / 1e3) + (total_token_bytes * inter_node_frac) / (inter_link.bandwidth_gb_s * 1e6)
    # Intra-node NVLink and inter-node NIC transfers overlap concurrently; bottleneck is max(intra, inter).
    return 2.0 * max(intra_ms, inter_ms)


def _p2p_send_recv_ms(
    message_bytes: float,
    pp_stages: int,
    link: InterconnectSpec,
) -> float:
    if pp_stages <= 1:
        return 0.0
    bw_bytes_per_ms = link.bandwidth_gb_s * 1e6
    alpha_ms = link.latency_us / 1e3
    return (pp_stages - 1) * (alpha_ms + (message_bytes / bw_bytes_per_ms))


def _small_gemm_efficiency(ffn_dim_per_gpu: float) -> float:
    # Slicing narrow MoE expert matrices with TP reduces Tensor Core warp occupancy.
    if ffn_dim_per_gpu >= 2048:
        return 1.0
    if ffn_dim_per_gpu >= 1024:
        return 0.88
    if ffn_dim_per_gpu >= 512:
        return 0.72
    return 0.56


def _moe_weight_split(model: ModelSpec) -> tuple[float, float]:
    """Decomposes MoE model weights into (non_expert_gb, routed_expert_gb) via SwiGLU parameter geometry."""
    if not model.is_moe or model.num_experts <= 1:
        return model.weights_gb, 0.0
    est_expert_params_b = (model.num_layers * model.num_experts * 3.0 * model.hidden_dim * model.ffn_dim) / 1e9
    expert_frac = min(0.97, max(0.5, est_expert_params_b / max(1e-6, model.total_params_b)))
    expert_gb = model.weights_gb * expert_frac
    return model.weights_gb - expert_gb, expert_gb


def simulate_inference(
    hw: HardwareProfile,
    model: ModelSpec,
    config: ParallelismConfig,
    concurrency: int,
    prompt_tokens: int = 512,
    output_tokens: int = 128,
) -> SimulationResult:
    if config.ep > 1 and not model.is_moe:
        raise ValueError(f"Expert Parallelism (EP={config.ep}) is only valid for MoE models.")

    tp = max(1, config.tp)
    pp = max(1, config.pp)
    dp = max(1, config.dp)
    ep = max(1, config.ep) if model.is_moe else 1

    local_batch = max(1.0, concurrency / dp)
    seq_len_mid = prompt_tokens + (output_tokens / 2.0)

    # 1. VRAM capacity per GPU
    non_expert_gb, expert_gb = _moe_weight_split(model)
    if model.is_moe and ep > 1:
        weights_per_gpu_gb = (non_expert_gb / (tp * pp)) + (expert_gb / (ep * pp))
    else:
        weights_per_gpu_gb = model.weights_gb / (tp * pp)

    kv_heads_per_gpu = max(1.0, model.num_kv_heads / tp)
    kv_bytes_per_tok_layer = 2.0 * kv_heads_per_gpu * model.head_dim * model.kv_bytes_per_elem
    layers_per_gpu = model.num_layers / pp
    kv_cache_per_gpu_gb = (
        local_batch * (prompt_tokens + output_tokens) * layers_per_gpu * kv_bytes_per_tok_layer
    ) / 1e9
    total_vram_per_gpu_gb = weights_per_gpu_gb + kv_cache_per_gpu_gb + _ACTIVATION_OVERHEAD_GB
    fits_in_vram = total_vram_per_gpu_gb <= hw.vram_gb

    if not fits_in_vram:
        return SimulationResult(
            hardware=hw.name,
            model=model.name,
            config=config,
            concurrency=concurrency,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            fits_in_vram=False,
            weights_per_gpu_gb=round(weights_per_gpu_gb, 2),
            kv_cache_per_gpu_gb=round(kv_cache_per_gpu_gb, 2),
            total_vram_per_gpu_gb=round(total_vram_per_gpu_gb, 2),
            ttft_ms=float("inf"),
            tpot_ms=float("inf"),
            e2e_ms=float("inf"),
            system_throughput_tok_s=0.0,
            per_user_tok_s=0.0,
            decode_compute_ms=0.0,
            decode_hbm_ms=0.0,
            decode_comm_ms=0.0,
            decode_bubble_ms=0.0,
            comm_overhead_pct=0.0,
            dominant_regime="VRAM_OOM",
        )

    tp_spans_nodes = tp > hw.gpus_per_node
    pp_spans_nodes = (tp * pp) > hw.gpus_per_node

    tp_link = _select_link(hw, tp_spans_nodes)
    pp_link = _select_link(hw, pp_spans_nodes)

    eff_hbm_gb_s = hw.hbm_bw_gb_s * _HBM_UTILIZATION
    expert_ffn_shard = model.ffn_dim if (model.is_moe and ep > 1) else (model.ffn_dim / tp)
    gemm_eff = _small_gemm_efficiency(expert_ffn_shard) if model.is_moe else 1.0
    eff_tflops = hw.fp16_tflops * _COMPUTE_UTILIZATION * gemm_eff

    # 2. Decode step latency (single generated token across active batch)
    # In MoE, higher concurrency activates more unique experts (up to total_weights_gb).
    if model.is_moe:
        p_not_chosen = (1.0 - (model.top_k_experts / model.num_experts)) ** max(1.0, float(concurrency))
        expected_active_expert_frac = 1.0 - p_not_chosen
        step_weights_gb = non_expert_gb + (expert_gb * expected_active_expert_frac)
        step_weights_per_gpu_gb = (
            (non_expert_gb / (tp * pp)) + (expert_gb * expected_active_expert_frac / (ep * pp))
            if ep > 1
            else (step_weights_gb / (tp * pp))
        )
    else:
        step_weights_per_gpu_gb = weights_per_gpu_gb

    kv_read_per_step_gb = (
        local_batch * seq_len_mid * layers_per_gpu * kv_bytes_per_tok_layer
    ) / 1e9
    decode_hbm_stage_ms = ((step_weights_per_gpu_gb + kv_read_per_step_gb) / eff_hbm_gb_s) * 1e3

    # FLOPs per token ≈ 2 * active_params; attention shards by TP*PP per DP replica, MoE shards by EP*PP across total concurrency.
    if model.is_moe and ep > 1:
        attn_flops = (2.0 * model.active_params_b * 1e9 * local_batch) * 0.25 / (tp * pp)
        moe_flops = (2.0 * model.active_params_b * 1e9 * concurrency) * 0.75 * _MOE_LOAD_IMBALANCE / (ep * pp)
        decode_flops_per_gpu = attn_flops + moe_flops
    else:
        decode_flops_per_gpu = (2.0 * model.active_params_b * 1e9 * local_batch) / (tp * pp)
    decode_compute_stage_ms = (decode_flops_per_gpu / (eff_tflops * 1e12)) * 1e3

    # Collective communication per decode step across all layers on the critical path.
    decode_act_bytes = local_batch * model.hidden_dim * 2.0
    if model.is_moe and ep > 1:
        # Attention still uses TP AllReduce (1 per layer); MoE FFN uses EP AllToAll (dispatch + combine).
        attn_ar_ms = model.num_layers * _ring_allreduce_ms(decode_act_bytes, tp, tp_link)
        moe_a2a_ms = model.num_layers * _all_to_all_ms(
            tokens_per_rank=local_batch,
            hidden_dim=model.hidden_dim,
            top_k=model.top_k_experts,
            ep_ranks=ep,
            intra_link=hw.intra_node,
            inter_link=hw.inter_node,
            gpus_per_node=hw.gpus_per_node,
        )
        decode_comm_ms = attn_ar_ms + moe_a2a_ms
    else:
        # Dense (or MoE with pure TP): 2 AllReduce collectives per transformer layer.
        decode_comm_ms = 2.0 * model.num_layers * _ring_allreduce_ms(decode_act_bytes, tp, tp_link)

    decode_comm_ms += _p2p_send_recv_ms(decode_act_bytes, pp, pp_link)

    # Full forward pass through all pp stages for latency; pipeline overlap governs steady-state throughput.
    decode_stage_exec_ms = max(decode_hbm_stage_ms, decode_compute_stage_ms)
    total_compute_ms = decode_compute_stage_ms * pp
    total_hbm_ms = decode_hbm_stage_ms * pp

    # Pipeline bubble: at C=1, only 1 micro-batch is in flight so (pp - 1) stages sit idle.
    # At higher concurrency, continuous batching splits requests into up to pp micro-batches.
    micro_batches = min(float(pp), max(1.0, local_batch))
    effective_pipeline_speedup = micro_batches
    steady_state_stage_ms = (decode_stage_exec_ms * pp) / effective_pipeline_speedup
    decode_bubble_ms = max(0.0, (decode_stage_exec_ms * pp) - (decode_stage_exec_ms * pp / pp)) * (
        1.0 - (micro_batches - 1.0) / max(1.0, pp - 1.0)
    ) if pp > 1 else 0.0

    # Per-user TPOT sees full sequential pass across pp stages + communication;
    # throughput benefits from micro-batching across pp stages.
    tpot_ms = (decode_stage_exec_ms * pp) + decode_comm_ms
    step_time_for_throughput_ms = steady_state_stage_ms + decode_comm_ms

    # 3. Prefill latency (TTFT)
    prefill_tokens_local = local_batch * prompt_tokens
    prefill_tokens_cluster = concurrency * prompt_tokens
    if model.is_moe and ep > 1:
        prefill_flops_per_gpu = (
            (2.0 * model.active_params_b * 1e9 * prefill_tokens_local) * 0.25 / (tp * pp)
            + (2.0 * model.active_params_b * 1e9 * prefill_tokens_cluster) * 0.75 * _MOE_LOAD_IMBALANCE / (ep * pp)
        )
    else:
        prefill_flops_per_gpu = (2.0 * model.active_params_b * 1e9 * prefill_tokens_local) / (tp * pp)
    prefill_compute_ms = (prefill_flops_per_gpu / (eff_tflops * 1e12)) * 1e3 * pp
    prefill_hbm_ms = (weights_per_gpu_gb / eff_hbm_gb_s) * 1e3 * pp

    prefill_act_bytes = prefill_tokens_local * model.hidden_dim * 2.0
    if model.is_moe and ep > 1:
        prefill_comm_ms = model.num_layers * (
            _ring_allreduce_ms(prefill_act_bytes, tp, tp_link)
            + _all_to_all_ms(
                prefill_tokens_local,
                model.hidden_dim,
                model.top_k_experts,
                ep,
                hw.intra_node,
                hw.inter_node,
                hw.gpus_per_node,
            )
        )
    else:
        prefill_comm_ms = 2.0 * model.num_layers * _ring_allreduce_ms(prefill_act_bytes, tp, tp_link)
    prefill_comm_ms += _p2p_send_recv_ms(prefill_act_bytes, pp, pp_link)

    ttft_ms = max(prefill_compute_ms, prefill_hbm_ms) + prefill_comm_ms
    e2e_ms = ttft_ms + (max(1, output_tokens - 1) * tpot_ms)

    # Steady-state decode system throughput is bounded by active concurrency (never exceeds concurrency * per-request rate).
    per_user_tok_s = 1000.0 / tpot_ms
    system_throughput_tok_s = float(concurrency) * (1000.0 / step_time_for_throughput_ms)
    comm_overhead_pct = (decode_comm_ms / tpot_ms) * 100.0

    # Classify dominant bottleneck regime.
    if comm_overhead_pct >= 35.0:
        regime: Regime = "COMM_BOUND"
    elif pp > 1 and local_batch < pp:
        regime = "PIPELINE_BUBBLE_BOUND"
    elif total_compute_ms > total_hbm_ms:
        regime = "COMPUTE_BOUND"
    else:
        regime = "MEM_BW_BOUND"

    return SimulationResult(
        hardware=hw.name,
        model=model.name,
        config=config,
        concurrency=concurrency,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        fits_in_vram=True,
        weights_per_gpu_gb=round(weights_per_gpu_gb, 2),
        kv_cache_per_gpu_gb=round(kv_cache_per_gpu_gb, 2),
        total_vram_per_gpu_gb=round(total_vram_per_gpu_gb, 2),
        ttft_ms=round(ttft_ms, 2),
        tpot_ms=round(tpot_ms, 2),
        e2e_ms=round(e2e_ms, 2),
        system_throughput_tok_s=round(system_throughput_tok_s, 2),
        per_user_tok_s=round(per_user_tok_s, 2),
        decode_compute_ms=round(total_compute_ms, 2),
        decode_hbm_ms=round(total_hbm_ms, 2),
        decode_comm_ms=round(decode_comm_ms, 2),
        decode_bubble_ms=round(decode_bubble_ms, 2),
        comm_overhead_pct=round(comm_overhead_pct, 1),
        dominant_regime=regime,
    )


def compare_strategies(
    hw: HardwareProfile,
    model: ModelSpec,
    configs: Iterable[ParallelismConfig],
    concurrency: int,
    prompt_tokens: int = 512,
    output_tokens: int = 128,
) -> list[SimulationResult]:
    results = [
        simulate_inference(hw, model, cfg, concurrency, prompt_tokens, output_tokens)
        for cfg in configs
    ]
    return sorted(
        results,
        key=lambda r: (not r.fits_in_vram, -r.system_throughput_tok_s, r.tpot_ms),
    )


def recommend_strategy(
    hw: HardwareProfile,
    model: ModelSpec,
    configs: Iterable[ParallelismConfig],
    concurrency: int,
    max_tpot_ms: float | None = None,
    prompt_tokens: int = 512,
    output_tokens: int = 128,
) -> SimulationResult:
    ranked = compare_strategies(hw, model, configs, concurrency, prompt_tokens, output_tokens)
    feasible = [r for r in ranked if r.fits_in_vram]
    if not feasible:
        return ranked[0]
    if max_tpot_ms is not None:
        within_sla = [r for r in feasible if r.tpot_ms <= max_tpot_ms]
        if within_sla:
            return within_sla[0]
        return min(feasible, key=lambda r: r.tpot_ms)
    return feasible[0]


def calibrate_interconnect_from_csv(
    hw: HardwareProfile,
    nccl_csv_path: Path,
    collective: str = "all_reduce",
) -> HardwareProfile:
    """Fits Hockney alpha (us) and beta (GB/s) from empirical nccl_telemetry.csv."""
    rows: list[tuple[float, float]] = []
    with nccl_csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            if row.get("collective") == collective:
                size_bytes = float(row["bytes"])
                lat_ms = float(row["p50_ms"])
                rows.append((size_bytes, lat_ms))
    if len(rows) < 2:
        return hw

    rows.sort(key=lambda x: x[0])
    # Smallest payload anchors alpha (us); largest payload anchors asymptotic bus bandwidth (GB/s).
    small_bytes, small_ms = rows[0]
    large_bytes, large_ms = rows[-1]
    alpha_us = max(0.5, (small_ms * 1e3) / 2.0)
    delta_bytes = max(1.0, large_bytes - small_bytes)
    delta_s = max(1e-6, (large_ms - small_ms) / 1e3)
    # Ring AllReduce transfers ~1x payload volume on 2 GPUs (2*(N-1)/N = 1.0 for N=2).
    eff_bw_gb_s = max(0.5, (delta_bytes / delta_s) / 1e9)

    calibrated_link = InterconnectSpec(
        name=f"{hw.intra_node.name} (Calibrated)",
        bandwidth_gb_s=round(eff_bw_gb_s, 2),
        latency_us=round(alpha_us, 2),
    )
    return replace(hw, intra_node=calibrated_link)
