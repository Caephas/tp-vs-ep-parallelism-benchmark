from __future__ import annotations

import argparse
import asyncio
import csv
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from harness import (
    append_summary_csv,
    run_sweep,
    summarize_sweep,
    wait_for_server,
    write_samples_jsonl,
)


@dataclass(frozen=True)
class H100Case:
    case_id: str
    model: str
    model_type: str
    dtype: str = "bfloat16"
    max_model_len: int = 2048
    gpu_mem_util: float = 0.88


H100_CASES: tuple[H100Case, ...] = (
    H100Case("h100_qwen7b_bf16", "Qwen/Qwen2.5-7B-Instruct", "dense", dtype="bfloat16"),
    H100Case("h100_qwen14b_bf16", "Qwen/Qwen2.5-14B-Instruct", "dense", dtype="bfloat16"),
    H100Case("h100_olmoe_bf16", "allenai/OLMoE-1B-7B-0924-Instruct", "moe", dtype="bfloat16"),
)

CONCURRENCY_LADDER: tuple[tuple[int, int], ...] = (
    (1, 6),
    (8, 16),
    (32, 32),
    (128, 128),
)


def run_gpu_microbench(out_csv: Path) -> dict[str, object]:
    """Empirically measures real single-GPU HBM bandwidth (GB/s) and BF16 GEMM TFLOPS."""
    assert torch.cuda.is_available(), "CUDA GPU not available"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024**3)
    cc = f"sm_{props.major}{props.minor}"

    # 1. HBM copy bandwidth (1 GiB tensor copy = 2 GiB read+write traffic)
    num_elems = 256 * 1024 * 1024  # 256M float32 = 1.0 GiB
    src = torch.empty(num_elems, dtype=torch.float32, device=device)
    dst = torch.empty_like(src)
    for _ in range(10):
        dst.copy_(src)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    iters = 40
    start.record()
    for _ in range(iters):
        dst.copy_(src)
    end.record()
    torch.cuda.synchronize()
    copy_ms = start.elapsed_time(end) / iters
    hbm_bw_gb_s = (2.0 * num_elems * 4.0) / (copy_ms / 1e3) / 1e9
    del src, dst
    torch.cuda.empty_cache()

    # 2. BF16 GEMM compute throughput (8192 x 8192)
    n = 8192
    a = torch.randn((n, n), dtype=torch.bfloat16, device=device)
    b = torch.randn((n, n), dtype=torch.bfloat16, device=device)
    for _ in range(10):
        _ = a @ b
    torch.cuda.synchronize()
    start.record()
    for _ in range(40):
        _ = a @ b
    end.record()
    torch.cuda.synchronize()
    gemm_ms = start.elapsed_time(end) / 40
    bf16_tflops = (2.0 * (n**3)) / (gemm_ms / 1e3) / 1e12
    del a, b
    torch.cuda.empty_cache()

    row = {
        "gpu_name": gpu_name,
        "compute_capability": cc,
        "vram_gb": round(vram_gb, 2),
        "measured_hbm_bw_gb_s": round(hbm_bw_gb_s, 1),
        "measured_bf16_tflops": round(bf16_tflops, 1),
    }
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=tuple(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    print(f"=== GPU Hardware Microbench ===\n{row}")
    return row


def _launch_vllm(case: H100Case, port: int, log_path: Path) -> subprocess.Popen[bytes]:
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        case.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        case.dtype,
        "--max-model-len",
        str(case.max_model_len),
        "--gpu-memory-utilization",
        str(case.gpu_mem_util),
        "--tensor-parallel-size",
        "1",
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_path.open("wb")
    return subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True)


def _stop_process(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=15)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    time.sleep(3.0)


async def _run_case(
    case: H100Case,
    port: int,
    results_dir: Path,
    max_tokens: int,
    hardware_label: str,
) -> None:
    base_url = f"http://127.0.0.1:{port}"
    log_path = results_dir / "raw" / f"{case.case_id}_server.log"
    summary_csv = results_dir / "h100_calibration.csv"

    print(f"\n=== Starting {case.case_id}: {case.model} (1x H100, {case.dtype}) ===")
    proc = _launch_vllm(case, port, log_path)
    try:
        await wait_for_server(base_url, timeout_s=360.0)
        for concurrency, num_requests in CONCURRENCY_LADDER:
            print(f"  -> Sweeping C={concurrency} ({num_requests} requests, max_tokens={max_tokens})...")
            samples, wall_s, telemetry = await run_sweep(
                base_url=base_url,
                model_name=case.model,
                concurrency=concurrency,
                num_requests=num_requests,
                max_tokens=max_tokens,
            )
            write_samples_jsonl(results_dir / "raw" / f"{case.case_id}_c{concurrency}.jsonl", samples)
            summary = summarize_sweep(
                hardware=hardware_label,
                model=case.model,
                model_type=case.model_type,
                strategy="TP=1",
                tp=1,
                pp=1,
                ep=1,
                concurrency=concurrency,
                wall_time_s=wall_s,
                samples=samples,
                telemetry=telemetry,
            )
            append_summary_csv(summary_csv, summary)
            print(
                f"     OK={summary.succeeded}/{summary.num_requests} | "
                f"Sys={summary.system_throughput_tok_s:>7.2f} tok/s | "
                f"User={summary.mean_user_tok_s:>6.2f} tok/s | "
                f"TTFT P50={summary.ttft_p50_ms:>6.1f}ms | "
                f"TPOT P50={summary.tpot_p50_ms:>5.1f}ms | "
                f"VRAM={summary.gpu0_vram_mib:.0f} MiB"
            )
    except Exception as exc:
        print(f"  [ERROR] {case.case_id} failed: {exc}")
        if log_path.exists():
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
            print("\n".join(tail))
    finally:
        _stop_process(proc)


async def _amain(args: argparse.Namespace) -> None:
    hw_info = run_gpu_microbench(args.results_dir / "h100_hw_microbench.csv")
    hw_label = str(hw_info["gpu_name"])
    selected = [c for c in H100_CASES if not args.cases or c.case_id in args.cases]
    for case in selected:
        await _run_case(case, args.port, args.results_dir, args.max_tokens, hw_label)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-GPU H100 Roofline calibration suite.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--cases", nargs="*")
    args = parser.parse_args()
    asyncio.run(_amain(args))


if __name__ == "__main__":
    main()
