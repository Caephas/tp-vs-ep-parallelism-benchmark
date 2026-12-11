from __future__ import annotations

import argparse
import csv
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

PAYLOAD_BYTES: tuple[int, ...] = (
    4_096,
    16_384,
    65_536,
    262_144,
    1_048_576,
    4_194_304,
    16_777_216,
    67_108_864,
)


def _log_topology() -> str:
    try:
        proc = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, check=True)
        print("=== GPU Interconnect Topology (nvidia-smi topo -m) ===")
        print(proc.stdout.strip())
        return proc.stdout.strip()
    except (FileNotFoundError, subprocess.SubprocessError) as exc:
        print(f"Could not read nvidia-smi topology: {exc}")
        return ""


def _bench_collective(
    name: str,
    size_bytes: int,
    rank: int,
    world_size: int,
    device: torch.device,
    warmup: int = 10,
    iters: int = 40,
) -> tuple[float, float, float]:
    num_elems = max(world_size, size_bytes // 2)
    # Round to multiple of world_size for clean all_to_all_single splits.
    num_elems = (num_elems // world_size) * world_size
    actual_bytes = num_elems * 2

    buf = torch.ones(num_elems, dtype=torch.float16, device=device)
    out = torch.empty_like(buf) if name == "all_to_all" else None

    def _op() -> None:
        if name == "all_reduce":
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        elif name == "all_to_all":
            assert out is not None
            dist.all_to_all_single(out, buf)
        elif name == "p2p_send_recv":
            if rank == 0:
                dist.send(buf, dst=1)
            elif rank == 1:
                dist.recv(buf, src=0)
        else:
            raise ValueError(f"Unknown collective: {name}")

    for _ in range(warmup):
        _op()
    torch.cuda.synchronize(device)
    dist.barrier()

    times_ms: list[float] = []
    for _ in range(iters):
        dist.barrier()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter_ns()
        _op()
        torch.cuda.synchronize(device)
        t1 = time.perf_counter_ns()
        times_ms.append((t1 - t0) / 1e6)

    p50_ms = float(np.percentile(times_ms, 50))
    p99_ms = float(np.percentile(times_ms, 99))

    # Effective bus bandwidth (GB/s) per NCCL standard formulas.
    if name == "all_reduce":
        bus_factor = 2.0 * (world_size - 1) / world_size
    elif name == "all_to_all":
        bus_factor = (world_size - 1) / world_size
    else:
        bus_factor = 1.0

    bus_bw_gb_s = (actual_bytes * bus_factor) / (p50_ms / 1e3) / 1e9 if p50_ms > 0 else 0.0
    return p50_ms, p99_ms, bus_bw_gb_s


def main() -> None:
    parser = argparse.ArgumentParser(description="2-GPU NCCL collective latency & bandwidth microbenchmark.")
    parser.add_argument("--out", type=Path, default=Path("results/nccl_telemetry.csv"))
    parser.add_argument("--iters", type=int, default=40)
    args = parser.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    if rank == 0:
        _log_topology()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        print(f"Running NCCL microbenchmark across {world_size} GPUs...")

    rows: list[dict[str, object]] = []
    for collective in ("all_reduce", "all_to_all", "p2p_send_recv"):
        for size_bytes in PAYLOAD_BYTES:
            p50_ms, p99_ms, bus_bw = _bench_collective(
                collective, size_bytes, rank, world_size, device, iters=args.iters
            )
            if rank == 0:
                print(
                    f"  {collective:<14} | {size_bytes / 1024:>8.1f} KB | "
                    f"P50={p50_ms:>7.3f} ms | P99={p99_ms:>7.3f} ms | BusBW={bus_bw:>6.2f} GB/s"
                )
                rows.append(
                    {
                        "collective": collective,
                        "world_size": world_size,
                        "bytes": size_bytes,
                        "p50_ms": round(p50_ms, 4),
                        "p99_ms": round(p99_ms, 4),
                        "bus_bw_gb_s": round(bus_bw, 3),
                    }
                )

    if rank == 0:
        with args.out.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=("collective", "world_size", "bytes", "p50_ms", "p99_ms", "bus_bw_gb_s")
            )
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved NCCL telemetry to {args.out}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
