from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class GpuTelemetrySnapshot:
    gpu_count: int
    vram_used_per_gpu_mib: tuple[float, ...]
    vram_total_mib: float
    util_pct_per_gpu: tuple[float, ...]

    @property
    def max_vram_used_mib(self) -> float:
        return max(self.vram_used_per_gpu_mib) if self.vram_used_per_gpu_mib else 0.0

    @property
    def sum_vram_used_mib(self) -> float:
        return sum(self.vram_used_per_gpu_mib)


@dataclass(frozen=True)
class RequestSample:
    request_id: int
    ok: bool
    error: str
    prompt_tokens: int
    output_tokens: int
    ttft_ms: float
    tpot_ms: float
    mean_itl_ms: float
    e2e_ms: float
    per_user_tok_s: float


@dataclass(frozen=True)
class SweepSummary:
    hardware: str
    model: str
    model_type: str
    strategy: str
    tp: int
    pp: int
    ep: int
    concurrency: int
    num_requests: int
    succeeded: int
    wall_time_s: float
    system_throughput_tok_s: float
    mean_user_tok_s: float
    ttft_p50_ms: float
    ttft_p90_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p90_ms: float
    tpot_p99_ms: float
    e2e_p50_ms: float
    e2e_p99_ms: float
    gpu0_vram_mib: float
    gpu1_vram_mib: float
    total_vram_mib: float


CSV_COLUMNS: tuple[str, ...] = (
    "hardware",
    "model",
    "model_type",
    "strategy",
    "tp",
    "pp",
    "ep",
    "concurrency",
    "num_requests",
    "succeeded",
    "wall_time_s",
    "system_throughput_tok_s",
    "mean_user_tok_s",
    "ttft_p50_ms",
    "ttft_p90_ms",
    "ttft_p99_ms",
    "tpot_p50_ms",
    "tpot_p90_ms",
    "tpot_p99_ms",
    "e2e_p50_ms",
    "e2e_p99_ms",
    "gpu0_vram_mib",
    "gpu1_vram_mib",
    "total_vram_mib",
)


def _pct(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def summarize_sweep(
    *,
    hardware: str,
    model: str,
    model_type: str,
    strategy: str,
    tp: int,
    pp: int,
    ep: int,
    concurrency: int,
    wall_time_s: float,
    samples: Sequence[RequestSample],
    telemetry: GpuTelemetrySnapshot | None = None,
) -> SweepSummary:
    ok_samples = [s for s in samples if s.ok and s.output_tokens > 0]
    total_out_tokens = sum(s.output_tokens for s in ok_samples)
    sys_tps = total_out_tokens / wall_time_s if wall_time_s > 0 else 0.0

    ttfts = [s.ttft_ms for s in ok_samples]
    tpots = [s.tpot_ms for s in ok_samples if s.tpot_ms > 0]
    e2es = [s.e2e_ms for s in ok_samples]
    user_tps = [s.per_user_tok_s for s in ok_samples if s.per_user_tok_s > 0]

    vram_list = telemetry.vram_used_per_gpu_mib if telemetry else ()
    gpu0 = vram_list[0] if len(vram_list) >= 1 else 0.0
    gpu1 = vram_list[1] if len(vram_list) >= 2 else 0.0
    total_vram = sum(vram_list)

    return SweepSummary(
        hardware=hardware,
        model=model,
        model_type=model_type,
        strategy=strategy,
        tp=tp,
        pp=pp,
        ep=ep,
        concurrency=concurrency,
        num_requests=len(samples),
        succeeded=len(ok_samples),
        wall_time_s=round(wall_time_s, 3),
        system_throughput_tok_s=round(sys_tps, 2),
        mean_user_tok_s=round(float(np.mean(user_tps)) if user_tps else 0.0, 2),
        ttft_p50_ms=round(_pct(ttfts, 50), 2),
        ttft_p90_ms=round(_pct(ttfts, 90), 2),
        ttft_p99_ms=round(_pct(ttfts, 99), 2),
        tpot_p50_ms=round(_pct(tpots, 50), 2),
        tpot_p90_ms=round(_pct(tpots, 90), 2),
        tpot_p99_ms=round(_pct(tpots, 99), 2),
        e2e_p50_ms=round(_pct(e2es, 50), 2),
        e2e_p99_ms=round(_pct(e2es, 99), 2),
        gpu0_vram_mib=round(gpu0, 1),
        gpu1_vram_mib=round(gpu1, 1),
        total_vram_mib=round(total_vram, 1),
    )


def write_samples_jsonl(path: Path, samples: Sequence[RequestSample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps(asdict(sample)) + "\n")


def append_summary_csv(path: Path, summary: SweepSummary) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(asdict(summary))
