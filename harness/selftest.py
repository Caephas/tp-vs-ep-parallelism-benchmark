from __future__ import annotations

import tempfile
from pathlib import Path

from harness.client import parse_sse_chunk
from harness.metrics import GpuTelemetrySnapshot, RequestSample, summarize_sweep
from sim import (
    HARDWARE_PROFILES,
    MODEL_SPECS,
    ParallelismConfig,
    calibrate_interconnect_from_csv,
    compare_strategies,
    recommend_strategy,
    simulate_inference,
)


def _test_sse_and_metrics() -> None:
    done, delta, usage = parse_sse_chunk(
        'data: {"choices":[{"delta":{"content":"hello"}}],"usage":{"prompt_tokens":12,"completion_tokens":4}}'
    )
    assert not done and delta == "hello" and usage == {"prompt_tokens": 12, "completion_tokens": 4}
    done2, delta2, _ = parse_sse_chunk("data: [DONE]")
    assert done2 and delta2 == ""

    samples = [
        RequestSample(0, True, "", 64, 100, 120.0, 20.0, 20.0, 2100.0, 50.0),
        RequestSample(1, True, "", 64, 100, 180.0, 25.0, 25.0, 2655.0, 40.0),
        RequestSample(2, True, "", 64, 100, 240.0, 30.0, 30.0, 3210.0, 33.33),
    ]
    snap = GpuTelemetrySnapshot(2, (11200.0, 10950.0), 15360.0, (92.0, 90.0))
    summary = summarize_sweep(
        hardware="t4_pcie_2x",
        model="Qwen2.5-7B",
        model_type="dense",
        strategy="TP=2",
        tp=2,
        pp=1,
        ep=1,
        concurrency=8,
        wall_time_s=4.0,
        samples=samples,
        telemetry=snap,
    )
    assert summary.succeeded == 3
    assert summary.system_throughput_tok_s == 75.0
    assert summary.ttft_p50_ms == 180.0
    assert summary.gpu0_vram_mib == 11200.0 and summary.gpu1_vram_mib == 10950.0


def _test_roofline_physics_invariants() -> None:
    # 1. Llama-3.1-405B (FP8 = 405 GB) must OOM on 1x H100 (78 GB) and fit on TP=8, PP=2 (16x H100).
    h100_cluster = HARDWARE_PROFILES["h100_cluster_2x8"]
    llama_405b = MODEL_SPECS["llama3_405b_fp8"]
    r_oom = simulate_inference(h100_cluster, llama_405b, ParallelismConfig(tp=1, pp=1), concurrency=16)
    assert not r_oom.fits_in_vram and r_oom.dominant_regime == "VRAM_OOM"

    # 2. Cross-node 2x 8xH100 (InfiniBand): Hybrid TP=8, PP=2 must outperform naive cross-node TP=16.
    r_tp16 = simulate_inference(h100_cluster, llama_405b, ParallelismConfig(tp=16, pp=1), concurrency=32)
    r_tp8_pp2 = simulate_inference(h100_cluster, llama_405b, ParallelismConfig(tp=8, pp=2), concurrency=32)
    assert r_tp16.fits_in_vram and r_tp8_pp2.fits_in_vram
    assert r_tp8_pp2.system_throughput_tok_s > r_tp16.system_throughput_tok_s
    assert r_tp8_pp2.decode_comm_ms < r_tp16.decode_comm_ms

    # 3. Single-node 8xH100 NVLink (Llama-3-70B): TP=8 must beat PP=8 on C=1 single-user latency (no bubble).
    h100_8x = HARDWARE_PROFILES["h100_sxm_8x"]
    llama_70b = MODEL_SPECS["llama3_70b_fp16"]
    r_nv_tp8 = simulate_inference(h100_8x, llama_70b, ParallelismConfig(tp=8, pp=1), concurrency=1)
    r_nv_pp8 = simulate_inference(h100_8x, llama_70b, ParallelismConfig(tp=1, pp=8), concurrency=1)
    assert r_nv_tp8.tpot_ms < r_nv_pp8.tpot_ms

    # 4. PCIe 2x T4 (No NVLink): PP=2 must have lower communication time than TP=2 at C=32.
    t4_2x = HARDWARE_PROFILES["t4_pcie_2x"]
    qwen_14b = MODEL_SPECS["qwen2.5_14b_awq4"]
    r_t4_tp2 = simulate_inference(t4_2x, qwen_14b, ParallelismConfig(tp=2, pp=1), concurrency=32)
    r_t4_pp2 = simulate_inference(t4_2x, qwen_14b, ParallelismConfig(tp=1, pp=2), concurrency=32)
    assert r_t4_pp2.decode_comm_ms < r_t4_tp2.decode_comm_ms

    # 5. MoE Expert Parallelism (DeepSeek-V3 on 2x 8xH100 at C=128): EP=16 must beat naive TP=16.
    deepseek = MODEL_SPECS["deepseek_v3_fp8"]
    r_ds_tp16 = simulate_inference(h100_cluster, deepseek, ParallelismConfig(tp=16, pp=1, ep=1), concurrency=128)
    r_ds_ep16 = simulate_inference(h100_cluster, deepseek, ParallelismConfig(tp=1, pp=1, ep=16, dp=16), concurrency=128)
    assert r_ds_ep16.fits_in_vram and r_ds_tp16.fits_in_vram
    assert r_ds_ep16.system_throughput_tok_s > r_ds_tp16.system_throughput_tok_s

    # 6. Recommender Pareto frontier: under an interactive SLA (<=35ms TPOT), TP=8, PP=2 wins;
    #    pure throughput prefers deeper pipelining (TP=4, PP=4); naive cross-node TP=16 loses on both axes.
    best_interactive = recommend_strategy(
        h100_cluster,
        llama_405b,
        [ParallelismConfig(tp=16, pp=1), ParallelismConfig(tp=8, pp=2), ParallelismConfig(tp=4, pp=4)],
        concurrency=32,
        max_tpot_ms=35.0,
    )
    assert best_interactive.config == ParallelismConfig(tp=8, pp=2)
    best_batch = recommend_strategy(
        h100_cluster,
        llama_405b,
        [ParallelismConfig(tp=16, pp=1), ParallelismConfig(tp=8, pp=2), ParallelismConfig(tp=4, pp=4)],
        concurrency=32,
    )
    assert best_batch.config == ParallelismConfig(tp=4, pp=4)
    assert best_batch.system_throughput_tok_s > 2.0 * r_tp16.system_throughput_tok_s
    ranked = compare_strategies(h100_cluster, llama_405b, [ParallelismConfig(tp=1, pp=1), ParallelismConfig(tp=8, pp=2)], 16)
    assert ranked[0].fits_in_vram and not ranked[1].fits_in_vram

    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "nccl.csv"
        csv_path.write_text(
            "collective,bytes,p50_ms,bus_bw_gb_s\n"
            "all_reduce,4096,0.060,0.07\n"
            "all_reduce,67108864,6.770,9.91\n",
            encoding="utf-8",
        )
        cal = calibrate_interconnect_from_csv(t4_2x, csv_path)
        assert 9.0 <= cal.intra_node.bandwidth_gb_s <= 11.0
        assert 25.0 <= cal.intra_node.latency_us <= 35.0


def main() -> None:
    _test_sse_and_metrics()
    _test_roofline_physics_invariants()
    print("ALL SELFTESTS PASSED (SSE harness + Roofline TP/PP/EP physics invariants)")


if __name__ == "__main__":
    main()
