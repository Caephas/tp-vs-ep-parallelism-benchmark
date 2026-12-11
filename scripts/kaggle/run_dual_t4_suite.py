from __future__ import annotations

import argparse
import asyncio
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from harness import (
    append_summary_csv,
    run_sweep,
    summarize_sweep,
    wait_for_server,
    write_samples_jsonl,
)


@dataclass(frozen=True)
class ExperimentCase:
    case_id: str
    model: str
    model_type: str
    strategy: str
    tp: int
    pp: int
    ep: int
    max_model_len: int = 2048
    gpu_mem_util: float = 0.85


EXPERIMENTS: tuple[ExperimentCase, ...] = (
    # Track A1: Fits on 1x T4 (6.2 GB FP16) — isolates the PCIe AllReduce tax vs single-GPU baseline.
    ExperimentCase("qwen3b_tp1", "Qwen/Qwen2.5-3B-Instruct", "dense", "TP=1", tp=1, pp=1, ep=1),
    ExperimentCase("qwen3b_tp2", "Qwen/Qwen2.5-3B-Instruct", "dense", "TP=2", tp=2, pp=1, ep=1),
    ExperimentCase("qwen3b_pp2", "Qwen/Qwen2.5-3B-Instruct", "dense", "PP=2", tp=1, pp=2, ep=1),
    # Track A2: Overflows 1x T4 (15.2 GB FP16 > 14.56 GB) — compares mandatory 2-GPU TP vs PP over PCIe.
    ExperimentCase("qwen7b_tp2", "Qwen/Qwen2.5-7B-Instruct", "dense", "TP=2", tp=2, pp=1, ep=1),
    ExperimentCase("qwen7b_pp2", "Qwen/Qwen2.5-7B-Instruct", "dense", "PP=2", tp=1, pp=2, ep=1),
    # Track B: Sparse MoE (64 experts, top-8 active, ~13.8 GB FP16) — TP=2 vs Expert Parallelism (EP=2).
    ExperimentCase("olmoe_tp2", "allenai/OLMoE-1B-7B-0924-Instruct", "moe", "TP=2", tp=2, pp=1, ep=1),
    ExperimentCase("olmoe_ep2", "allenai/OLMoE-1B-7B-0924-Instruct", "moe", "EP=2", tp=2, pp=1, ep=2),
)

CONCURRENCY_LADDER: tuple[tuple[int, int], ...] = (
    (1, 6),
    (8, 16),
    (32, 32),
)


def _launch_vllm(case: ExperimentCase, port: int, log_path: Path) -> subprocess.Popen[bytes]:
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
        "float16",
        "--max-model-len",
        str(case.max_model_len),
        "--gpu-memory-utilization",
        str(case.gpu_mem_util),
        "--tensor-parallel-size",
        str(case.tp),
        "--pipeline-parallel-size",
        str(case.pp),
        "--distributed-executor-backend",
        "mp",
        "--enforce-eager",
    ]
    if case.ep > 1:
        cmd.append("--enable-expert-parallel")

    env = os.environ.copy()
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    if case.tp == 1 and case.pp == 1:
        env["CUDA_VISIBLE_DEVICES"] = "0"
    else:
        env["CUDA_VISIBLE_DEVICES"] = "0,1"

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_path.open("wb")
    return subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)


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
    case: ExperimentCase,
    port: int,
    results_dir: Path,
    max_tokens: int,
    hardware_label: str,
) -> None:
    base_url = f"http://127.0.0.1:{port}"
    log_path = results_dir / "raw" / f"{case.case_id}_server.log"
    summary_csv = results_dir / "benchmark_summary.csv"

    print(f"\n=== Starting {case.case_id}: {case.model} ({case.strategy}) ===")
    proc = _launch_vllm(case, port, log_path)
    try:
        await wait_for_server(base_url, timeout_s=300.0)
        for concurrency, num_requests in CONCURRENCY_LADDER:
            print(f"  -> Sweeping C={concurrency} ({num_requests} requests, max_tokens={max_tokens})...")
            samples, wall_s, telemetry = await run_sweep(
                base_url=base_url,
                model_name=case.model,
                concurrency=concurrency,
                num_requests=num_requests,
                max_tokens=max_tokens,
            )
            raw_path = results_dir / "raw" / f"{case.case_id}_c{concurrency}.jsonl"
            write_samples_jsonl(raw_path, samples)
            summary = summarize_sweep(
                hardware=hardware_label,
                model=case.model,
                model_type=case.model_type,
                strategy=case.strategy,
                tp=case.tp,
                pp=case.pp,
                ep=case.ep,
                concurrency=concurrency,
                wall_time_s=wall_s,
                samples=samples,
                telemetry=telemetry,
            )
            append_summary_csv(summary_csv, summary)
            print(
                f"     OK={summary.succeeded}/{summary.num_requests} | "
                f"Sys={summary.system_throughput_tok_s:>6.2f} tok/s | "
                f"User={summary.mean_user_tok_s:>5.2f} tok/s | "
                f"TTFT P50={summary.ttft_p50_ms:>7.1f}ms | "
                f"TPOT P50={summary.tpot_p50_ms:>6.1f}ms | "
                f"VRAM=({summary.gpu0_vram_mib:.0f}+{summary.gpu1_vram_mib:.0f}) MiB"
            )
    except Exception as exc:
        print(f"  [ERROR] {case.case_id} failed: {exc}. Inspect {log_path}")
        if log_path.exists():
            tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-25:]
            print("\n".join(tail))
    finally:
        _stop_process(proc)


async def _amain(args: argparse.Namespace) -> None:
    selected = [
        c for c in EXPERIMENTS if not args.cases or c.case_id in args.cases
    ]
    for case in selected:
        await _run_case(case, args.port, args.results_dir, args.max_tokens, args.hardware)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 2x Tesla T4 multi-GPU parallelism benchmark suite.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--hardware", type=str, default="2x NVIDIA T4 (PCIe)")
    parser.add_argument("--cases", nargs="*", help="Optional subset of case_ids to run.")
    args = parser.parse_args()
    asyncio.run(_amain(args))


if __name__ == "__main__":
    main()
