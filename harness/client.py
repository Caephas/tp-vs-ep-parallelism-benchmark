from __future__ import annotations

import asyncio
import json
import subprocess
import time
from typing import Sequence

import httpx

from .metrics import GpuTelemetrySnapshot, RequestSample

DEFAULT_PROMPTS: tuple[str, ...] = (
    "Explain the difference between Ring AllReduce and Tree AllReduce in multi-GPU neural network inference.",
    "Why does PCIe latency dominate single-batch Tensor Parallelism compared to NVLink interconnects?",
    "Describe how Mixture-of-Experts routing balances token dispatch across distributed GPU ranks.",
    "Compare Pipeline Parallelism micro-batching bubbles against Tensor Parallelism activation broadcasts.",
    "Summarize how KV cache sharding interacts with Grouped Query Attention across multiple GPUs.",
    "Outline the Roofline arithmetic intensity crossover between memory-bandwidth-bound and compute-bound decode.",
    "Explain why slicing narrow MoE expert matrices under Tensor Parallelism degrades Tensor Core occupancy.",
    "Detail the telemetry signals required to diagnose NCCL collective stalls in production LLM clusters.",
)


def sample_gpu_telemetry() -> GpuTelemetrySnapshot | None:
    cmd = [
        "nvidia-smi",
        "--query-gpu=memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=True)
    except (FileNotFoundError, subprocess.SubprocessError):
        return None

    used: list[float] = []
    totals: list[float] = []
    utils: list[float] = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            continue
        used.append(float(parts[0]))
        totals.append(float(parts[1]))
        utils.append(float(parts[2]))

    if not used:
        return None
    return GpuTelemetrySnapshot(
        gpu_count=len(used),
        vram_used_per_gpu_mib=tuple(used),
        vram_total_mib=totals[0],
        util_pct_per_gpu=tuple(utils),
    )


async def wait_for_server(base_url: str, timeout_s: float = 240.0) -> None:
    deadline = time.monotonic() + timeout_s
    async with httpx.AsyncClient(timeout=5.0) as client:
        while time.monotonic() < deadline:
            try:
                resp = await client.get(f"{base_url.rstrip('/')}/health")
                if resp.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(2.0)
    raise TimeoutError(f"vLLM server at {base_url} did not become healthy within {timeout_s}s.")


def parse_sse_chunk(raw_line: str) -> tuple[bool, str, dict[str, int] | None]:
    """Parses one SSE line. Returns (is_done, content_delta, usage_dict_or_none)."""
    line = raw_line.strip()
    if not line.startswith("data:"):
        return False, "", None
    payload = line[5:].strip()
    if payload == "[DONE]":
        return True, "", None
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        return False, "", None

    usage = obj.get("usage")
    choices = obj.get("choices") or []
    delta_text = ""
    if choices:
        delta = choices[0].get("delta") or {}
        delta_text = delta.get("content") or delta.get("reasoning_content") or ""
    return False, delta_text, usage


async def _send_streaming_request(
    client: httpx.AsyncClient,
    endpoint: str,
    model_name: str,
    prompt: str,
    max_tokens: int,
    request_id: int,
) -> RequestSample:
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    t_start = time.perf_counter_ns()
    token_timestamps_ns: list[int] = []
    prompt_tokens = 0
    completion_tokens = 0

    try:
        async with client.stream("POST", endpoint, json=payload) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")[:200]
                return RequestSample(
                    request_id=request_id,
                    ok=False,
                    error=f"HTTP {resp.status_code}: {body}",
                    prompt_tokens=0,
                    output_tokens=0,
                    ttft_ms=0.0,
                    tpot_ms=0.0,
                    mean_itl_ms=0.0,
                    e2e_ms=0.0,
                    per_user_tok_s=0.0,
                )

            async for line in resp.aiter_lines():
                is_done, delta_text, usage = parse_sse_chunk(line)
                if usage:
                    prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                    completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                if delta_text:
                    token_timestamps_ns.append(time.perf_counter_ns())
                if is_done:
                    break
    except Exception as exc:
        return RequestSample(
            request_id=request_id,
            ok=False,
            error=str(exc)[:200],
            prompt_tokens=0,
            output_tokens=0,
            ttft_ms=0.0,
            tpot_ms=0.0,
            mean_itl_ms=0.0,
            e2e_ms=0.0,
            per_user_tok_s=0.0,
        )

    t_end = time.perf_counter_ns()
    if not token_timestamps_ns:
        return RequestSample(
            request_id=request_id,
            ok=False,
            error="No token chunks received",
            prompt_tokens=prompt_tokens,
            output_tokens=0,
            ttft_ms=0.0,
            tpot_ms=0.0,
            mean_itl_ms=0.0,
            e2e_ms=0.0,
            per_user_tok_s=0.0,
        )

    out_tokens = completion_tokens if completion_tokens > 0 else len(token_timestamps_ns)
    ttft_ms = (token_timestamps_ns[0] - t_start) / 1e6
    e2e_ms = (t_end - t_start) / 1e6
    decode_ms = max(0.0, (token_timestamps_ns[-1] - token_timestamps_ns[0]) / 1e6)
    tpot_ms = decode_ms / max(1, out_tokens - 1) if out_tokens > 1 else 0.0

    if len(token_timestamps_ns) > 1:
        itls = [
            (token_timestamps_ns[i] - token_timestamps_ns[i - 1]) / 1e6
            for i in range(1, len(token_timestamps_ns))
        ]
        mean_itl_ms = sum(itls) / len(itls)
    else:
        mean_itl_ms = 0.0

    per_user_tps = 1000.0 / tpot_ms if tpot_ms > 0 else 0.0
    return RequestSample(
        request_id=request_id,
        ok=True,
        error="",
        prompt_tokens=prompt_tokens,
        output_tokens=out_tokens,
        ttft_ms=round(ttft_ms, 2),
        tpot_ms=round(tpot_ms, 2),
        mean_itl_ms=round(mean_itl_ms, 2),
        e2e_ms=round(e2e_ms, 2),
        per_user_tok_s=round(per_user_tps, 2),
    )


async def run_sweep(
    base_url: str,
    model_name: str,
    concurrency: int,
    num_requests: int,
    max_tokens: int = 128,
    prompts: Sequence[str] = DEFAULT_PROMPTS,
    warmup_requests: int = 2,
) -> tuple[list[RequestSample], float, GpuTelemetrySnapshot | None]:
    endpoint = f"{base_url.rstrip('/')}/v1/chat/completions"
    limits = httpx.Limits(max_connections=concurrency + 16, max_keepalive_connections=concurrency + 8)
    timeout = httpx.Timeout(connect=15.0, read=180.0, write=30.0, pool=30.0)

    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        for i in range(warmup_requests):
            await _send_streaming_request(
                client, endpoint, model_name, prompts[i % len(prompts)], max_tokens=16, request_id=-1 - i
            )

        semaphore = asyncio.Semaphore(concurrency)

        async def _worker(idx: int) -> RequestSample:
            async with semaphore:
                return await _send_streaming_request(
                    client,
                    endpoint,
                    model_name,
                    prompts[idx % len(prompts)],
                    max_tokens=max_tokens,
                    request_id=idx,
                )

        t0 = time.perf_counter()
        samples = await asyncio.gather(*(_worker(i) for i in range(num_requests)))
        wall_time_s = time.perf_counter() - t0
        telemetry = sample_gpu_telemetry()

    return list(samples), wall_time_s, telemetry
