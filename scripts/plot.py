from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sim import (
    HARDWARE_PROFILES,
    MODEL_SPECS,
    ParallelismConfig,
    calibrate_interconnect_from_csv,
    simulate_inference,
)

BG = "#111310"
PANEL = "#171b15"
GRID = "#262c22"
TEXT = "#f3f5ef"
MUTED = "#a8b09f"
ACCENT = "#a3e635"
BLUE = "#38bdf8"
AMBER = "#f59e0b"
RED = "#ef4444"


def _apply_style(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED, labelsize=9.5)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.grid(True, color=GRID, linestyle="--", linewidth=0.7, alpha=0.8)


def plot_pcie_vs_nvlink_breakdown(plots_dir: Path, nccl_csv: Path | None = None) -> Path:
    t4 = HARDWARE_PROFILES["t4_pcie_2x"]
    if nccl_csv and nccl_csv.exists():
        t4 = calibrate_interconnect_from_csv(t4, nccl_csv)
    h100_cluster = HARDWARE_PROFILES["h100_cluster_2x8"]

    scenarios = [
        ("2× T4 PCIe\nQwen-14B\nTP=2 (C=32)", t4, MODEL_SPECS["qwen2.5_14b_awq4"], ParallelismConfig(tp=2, pp=1), 32),
        ("2× T4 PCIe\nQwen-14B\nPP=2 (C=32)", t4, MODEL_SPECS["qwen2.5_14b_awq4"], ParallelismConfig(tp=1, pp=2), 32),
        ("2× 8×H100 IB\nLlama-405B\nTP=16 (C=32)", h100_cluster, MODEL_SPECS["llama3_405b_fp8"], ParallelismConfig(tp=16, pp=1), 32),
        ("2× 8×H100 IB\nLlama-405B\nTP=8, PP=2 (C=32)", h100_cluster, MODEL_SPECS["llama3_405b_fp8"], ParallelismConfig(tp=8, pp=2), 32),
    ]

    results = [simulate_inference(hw, m, cfg, c) for _, hw, m, cfg, c in scenarios]
    labels = [s[0] for s in scenarios]

    exec_ms = [max(r.decode_hbm_ms, r.decode_compute_ms) for r in results]
    comm_ms = [r.decode_comm_ms for r in results]
    totals = [e + c for e, c in zip(exec_ms, comm_ms)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=160)
    fig.patch.set_facecolor(BG)

    x = np.arange(len(labels))
    w = 0.54
    _apply_style(ax1)
    ax1.bar(x, exec_ms, width=w, label="Compute / HBM Execution (ms)", color=BLUE)
    ax1.bar(x, comm_ms, width=w, bottom=exec_ms, label="Interconnect Collective Comm (ms)", color=RED)
    for i, (tot, r) in enumerate(zip(totals, results)):
        ax1.text(
            i,
            tot + max(totals) * 0.025,
            f"{tot:.1f} ms\n({r.comm_overhead_pct:.0f}% comm)",
            ha="center",
            va="bottom",
            color=TEXT,
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, color=TEXT, fontsize=8.5)
    ax1.set_ylabel("Per-Token Decode Latency — TPOT (ms)", color=TEXT, fontsize=10)
    ax1.set_title("Decode Latency Breakdown: Execution vs. Collective Comm", color=TEXT, fontsize=11.5, fontweight="bold", pad=12)
    ax1.set_ylim(0, max(totals) * 1.24)
    ax1.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5, loc="upper right")

    _apply_style(ax2)
    tps = [r.system_throughput_tok_s for r in results]
    colors = [AMBER, ACCENT, RED, ACCENT]
    ax2.bar(x, tps, width=w, color=colors)
    for i, val in enumerate(tps):
        ax2.text(i, val + max(tps) * 0.025, f"{val:,.0f} tok/s", ha="center", va="bottom", color=TEXT, fontsize=9, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, color=TEXT, fontsize=8.5)
    ax2.set_ylabel("Cluster System Throughput (tok/s)", color=TEXT, fontsize=10)
    ax2.set_title("System Throughput: Avoiding Slow-Link AllReduce", color=TEXT, fontsize=11.5, fontweight="bold", pad=12)
    ax2.set_ylim(0, max(tps) * 1.20)

    fig.suptitle(
        "Parallelism Roofline: Why TP Across PCIe or Cross-Node InfiniBand Loses to PP / Hybrid TP+PP",
        color=TEXT,
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    out_path = plots_dir / "pcie_vs_nvlink_roofline.png"
    plt.savefig(out_path, facecolor=BG)
    plt.close(fig)
    return out_path


def plot_tp_vs_ep_moe_scaling(plots_dir: Path) -> Path:
    cluster = HARDWARE_PROFILES["h100_cluster_2x8"]
    deepseek = MODEL_SPECS["deepseek_v3_fp8"]
    concurrencies = [1, 4, 8, 16, 32, 64, 128]

    configs = [
        ("Naive TP=16 (Cross-Node IB)", ParallelismConfig(tp=16, pp=1, ep=1, dp=1), RED, "--"),
        ("Hybrid TP=8, PP=2 (NVLink + IB)", ParallelismConfig(tp=8, pp=2, ep=1, dp=1), AMBER, "-."),
        ("TP=8 + EP=16, DP=2 (Hybrid MoE)", ParallelismConfig(tp=8, pp=1, ep=16, dp=2), BLUE, "-"),
        ("Attn DP=16 + EP=16 (Pure MoE EP)", ParallelismConfig(tp=1, pp=1, ep=16, dp=16), ACCENT, "-"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=160)
    fig.patch.set_facecolor(BG)
    _apply_style(ax1)
    _apply_style(ax2)

    for label, cfg, color, ls in configs:
        res = [simulate_inference(cluster, deepseek, cfg, c) for c in concurrencies]
        tps = [r.system_throughput_tok_s for r in res]
        tpot = [r.tpot_ms for r in res]
        ax1.plot(concurrencies, tps, marker="o", linewidth=2.2, linestyle=ls, color=color, label=label)
        ax2.plot(concurrencies, tpot, marker="o", linewidth=2.2, linestyle=ls, color=color, label=label)

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(concurrencies)
    ax1.set_xticklabels([str(c) for c in concurrencies], color=TEXT)
    ax1.set_xlabel("Concurrent Requests (C)", color=TEXT, fontsize=10)
    ax1.set_ylabel("Cluster Decode Throughput (tok/s)", color=TEXT, fontsize=10)
    ax1.set_title("DeepSeek-V3 (671B-A37B FP8) Throughput on 2× 8×H100", color=TEXT, fontsize=11, fontweight="bold")
    ax1.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5, loc="upper left")

    ax2.set_xscale("log", base=2)
    ax2.set_xticks(concurrencies)
    ax2.set_xticklabels([str(c) for c in concurrencies], color=TEXT)
    ax2.set_xlabel("Concurrent Requests (C)", color=TEXT, fontsize=10)
    ax2.set_ylabel("Per-User Latency — TPOT (ms)", color=TEXT, fontsize=10)
    ax2.set_title("Per-User Latency Tradeoff (Lower Is Better)", color=TEXT, fontsize=11, fontweight="bold")
    ax2.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5, loc="upper left")

    fig.suptitle(
        "MoE Scaling on 16× H100 (2× 8×H100 NDR IB): Tensor Parallelism vs. Expert Parallelism",
        color=TEXT,
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    out_path = plots_dir / "tp_vs_ep_moe_scaling.png"
    plt.savefig(out_path, facecolor=BG)
    plt.close(fig)
    return out_path


def plot_cluster_decision_matrix(plots_dir: Path) -> Path:
    h100_8x = HARDWARE_PROFILES["h100_sxm_8x"]
    h100_16x = HARDWARE_PROFILES["h100_cluster_2x8"]
    t4_2x = HARDWARE_PROFILES["t4_pcie_2x"]

    rows = [
        ("2× T4 PCIe\nQwen-7B FP16 (>1 T4)", t4_2x, MODEL_SPECS["qwen2.5_7b_fp16"], [
            ("TP=2", ParallelismConfig(tp=2, pp=1)),
            ("PP=2", ParallelismConfig(tp=1, pp=2)),
        ]),
        ("8× H100 NVLink\nLlama-70B FP16", h100_8x, MODEL_SPECS["llama3_70b_fp16"], [
            ("TP=8", ParallelismConfig(tp=8, pp=1)),
            ("TP=4, PP=2", ParallelismConfig(tp=4, pp=2)),
            ("PP=8", ParallelismConfig(tp=1, pp=8)),
        ]),
        ("2× 8×H100 IB\nLlama-405B FP8", h100_16x, MODEL_SPECS["llama3_405b_fp8"], [
            ("TP=16", ParallelismConfig(tp=16, pp=1)),
            ("TP=8, PP=2", ParallelismConfig(tp=8, pp=2)),
            ("TP=4, PP=4", ParallelismConfig(tp=4, pp=4)),
        ]),
        ("2× 8×H100 IB\nDeepSeek-V3 MoE", h100_16x, MODEL_SPECS["deepseek_v3_fp8"], [
            ("TP=16", ParallelismConfig(tp=16, pp=1, ep=1)),
            ("TP=8, EP=16", ParallelismConfig(tp=8, pp=1, ep=16, dp=2)),
            ("DP=16, EP=16", ParallelismConfig(tp=1, pp=1, ep=16, dp=16)),
        ]),
    ]

    concurrencies = [1, 8, 32, 128]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), dpi=160)
    fig.patch.set_facecolor(BG)
    palette = [RED, ACCENT, BLUE]

    for ax, (title, hw, model, strategies) in zip(axes.flat, rows):
        _apply_style(ax)
        for (s_label, cfg), color in zip(strategies, palette):
            vals = [simulate_inference(hw, model, cfg, c).system_throughput_tok_s for c in concurrencies]
            ax.plot(concurrencies, vals, marker="o", linewidth=2.2, color=color, label=s_label)
        ax.set_xscale("log", base=2)
        ax.set_xticks(concurrencies)
        ax.set_xticklabels([str(c) for c in concurrencies], color=TEXT)
        ax.set_title(title, color=TEXT, fontsize=11, fontweight="bold")
        ax.set_xlabel("Concurrency (C)", color=MUTED, fontsize=9)
        ax.set_ylabel("System Throughput (tok/s)", color=MUTED, fontsize=9)
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5, loc="upper left")

    fig.suptitle(
        "Multi-GPU Parallelism Decision Matrix Across PCIe, NVLink, and Multi-Node InfiniBand",
        color=TEXT,
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    out_path = plots_dir / "cluster_decision_matrix.png"
    plt.savefig(out_path, facecolor=BG)
    plt.close(fig)
    return out_path


def plot_empirical_dual_t4(summary_csv: Path, plots_dir: Path) -> Path | None:
    if not summary_csv.exists():
        return None
    with summary_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None

    groups: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in rows:
        key = (row["model"].split("/")[-1], row["strategy"])
        groups.setdefault(key, []).append(row)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=160)
    fig.patch.set_facecolor(BG)
    _apply_style(ax1)
    _apply_style(ax2)

    palette = [ACCENT, BLUE, AMBER, RED, "#c084fc", "#2dd4bf", "#fb7185"]
    for idx, ((model_short, strategy), items) in enumerate(sorted(groups.items())):
        items.sort(key=lambda r: int(r["concurrency"]))
        cs = [int(r["concurrency"]) for r in items]
        tps = [float(r["system_throughput_tok_s"]) for r in items]
        tpot = [float(r["tpot_p50_ms"]) for r in items]
        color = palette[idx % len(palette)]
        label = f"{model_short} · {strategy}"
        ax1.plot(cs, tps, marker="o", linewidth=2.2, color=color, label=label)
        ax2.plot(cs, tpot, marker="o", linewidth=2.2, color=color, label=label)

    for ax in (ax1, ax2):
        ax.set_xlabel("Concurrent Requests (C)", color=TEXT, fontsize=10)
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8, loc="best")
    ax1.set_ylabel("Measured System Throughput (tok/s)", color=TEXT, fontsize=10)
    ax1.set_title("Empirical 2× Tesla T4 (PCIe) Throughput", color=TEXT, fontsize=11, fontweight="bold")
    ax2.set_ylabel("Measured P50 TPOT (ms)", color=TEXT, fontsize=10)
    ax2.set_title("Empirical 2× Tesla T4 (PCIe) Decode Latency", color=TEXT, fontsize=11, fontweight="bold")

    fig.suptitle("Empirical Dual-T4 Hardware Sweeps: TP vs. PP vs. EP over PCIe", color=TEXT, fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    out_path = plots_dir / "empirical_dual_t4.png"
    plt.savefig(out_path, facecolor=BG)
    plt.close(fig)
    return out_path


def plot_a100_calibration(a100_csv: Path, plots_dir: Path) -> Path | None:
    if not a100_csv.exists():
        return None
    with a100_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None

    model_map = {
        "Qwen/Qwen2.5-7B-Instruct": ("Qwen2.5-7B (Dense BF16)", "qwen2.5_7b_fp16", BLUE),
        "Qwen/Qwen2.5-14B-Instruct": ("Qwen2.5-14B (Dense BF16)", "qwen2.5_14b_bf16", AMBER),
        "allenai/OLMoE-1B-7B-0924-Instruct": ("OLMoE-1B-7B (MoE 64E, Top-8)", "olmoe_1b_7b_fp16", ACCENT),
    }
    a100 = HARDWARE_PROFILES["a100_sxm_40gb"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=160)
    fig.patch.set_facecolor(BG)
    _apply_style(ax1)
    _apply_style(ax2)

    grouped: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        grouped.setdefault(r["model"], []).append(r)

    for model_id, (label, spec_key, color) in model_map.items():
        items = sorted(grouped.get(model_id, []), key=lambda x: int(x["concurrency"]))
        if not items:
            continue
        cs = [int(x["concurrency"]) for x in items]
        meas_tpot = [float(x["tpot_p50_ms"]) for x in items]
        meas_tps = [float(x["system_throughput_tok_s"]) for x in items]
        sim_tpot = [
            simulate_inference(a100, MODEL_SPECS[spec_key], ParallelismConfig(tp=1, pp=1), c, prompt_tokens=64, output_tokens=128).tpot_ms
            for c in cs
        ]

        ax1.plot(cs, meas_tpot, marker="o", linewidth=2.3, color=color, label=f"{label} (Measured)")
        ax1.plot(cs, sim_tpot, linestyle="--", linewidth=1.6, color=color, alpha=0.75, label=f"{label} (Roofline Sim)")
        ax2.plot(cs, meas_tps, marker="o", linewidth=2.3, color=color, label=label)

    for ax in (ax1, ax2):
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 8, 32, 128])
        ax.set_xticklabels(["1", "8", "32", "128"], color=TEXT)
        ax.set_xlabel("Concurrent Requests (C)", color=TEXT, fontsize=10)

    ax1.set_ylabel("Per-Token Decode Latency — P50 TPOT (ms)", color=TEXT, fontsize=10)
    ax1.set_title("Empirical A100-SXM4 vs. Calibrated Roofline Model", color=TEXT, fontsize=11, fontweight="bold")
    ax1.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=7.8, loc="upper left")

    ax2.set_ylabel("Measured System Throughput (tok/s)", color=TEXT, fontsize=10)
    ax2.set_title("A100-SXM4 Throughput: MoE Reaches 8,980 tok/s at C=128", color=TEXT, fontsize=11, fontweight="bold")
    ax2.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5, loc="upper left")

    fig.suptitle(
        "Empirical NVIDIA A100-SXM4-40GB Calibration (Measured HBM2e: 1,380 GB/s · BF16: 277 TFLOPS)",
        color=TEXT,
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    out_path = plots_dir / "a100_dense_vs_moe_calibration.png"
    plt.savefig(out_path, facecolor=BG)
    plt.close(fig)
    return out_path


def plot_nccl_telemetry(nccl_csv: Path, plots_dir: Path) -> Path | None:
    if not nccl_csv.exists():
        return None
    with nccl_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None

    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(row["collective"], []).append(row)

    labels = {
        "all_reduce": ("AllReduce (TP=2)", RED),
        "all_to_all": ("AllToAll (EP=2)", AMBER),
        "p2p_send_recv": ("P2P Send/Recv (PP=2)", ACCENT),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=160)
    fig.patch.set_facecolor(BG)
    _apply_style(ax1)
    _apply_style(ax2)

    for key, (label, color) in labels.items():
        items = sorted(groups.get(key, []), key=lambda r: int(r["bytes"]))
        if not items:
            continue
        kbs = [int(r["bytes"]) / 1024.0 for r in items]
        lat_ms = [float(r["p50_ms"]) for r in items]
        bw = [float(r["bus_bw_gb_s"]) for r in items]
        ax1.plot(kbs, lat_ms, marker="o", linewidth=2.3, color=color, label=label)
        ax2.plot(kbs, bw, marker="o", linewidth=2.3, color=color, label=label)

    for ax in (ax1, ax2):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Payload Size (KB, FP16 Tensor)", color=TEXT, fontsize=10)
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=9, loc="upper left")

    ax1.set_yscale("log")
    ax1.set_ylabel("Measured P50 Collective Latency (ms)", color=TEXT, fontsize=10)
    ax1.set_title("PHB Collective Latency (4 KB Decode → 64 MB Prefill)", color=TEXT, fontsize=11, fontweight="bold")
    ax2.set_ylabel("Measured Effective Bus Bandwidth (GB/s)", color=TEXT, fontsize=10)
    ax2.set_title("PHB Bus Bandwidth: P2P Hits 10.36 GB/s vs. AllReduce 4.01 GB/s", color=TEXT, fontsize=11, fontweight="bold")

    fig.suptitle(
        "Empirical 2× NVIDIA Tesla T4 (PHB Topology) NCCL Wire Telemetry",
        color=TEXT,
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    out_path = plots_dir / "nccl_phb_telemetry.png"
    plt.savefig(out_path, facecolor=BG)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate parallelism Roofline & empirical benchmark plots.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    plots_dir = args.results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    nccl_csv = args.results_dir / "nccl_telemetry.csv"
    summary_csv = args.results_dir / "benchmark_summary.csv"
    a100_csv = args.results_dir / "a100_calibration.csv"

    generated = [
        plot_pcie_vs_nvlink_breakdown(plots_dir, nccl_csv if nccl_csv.exists() else None),
        plot_tp_vs_ep_moe_scaling(plots_dir),
        plot_cluster_decision_matrix(plots_dir),
    ]
    for maybe in (
        plot_a100_calibration(a100_csv, plots_dir),
        plot_nccl_telemetry(nccl_csv, plots_dir),
        plot_empirical_dual_t4(summary_csv, plots_dir),
    ):
        if maybe:
            generated.append(maybe)

    for p in generated:
        print(f"Generated {p}")


if __name__ == "__main__":
    main()
