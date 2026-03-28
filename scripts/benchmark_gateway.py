import argparse
import asyncio
import base64
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Load test JanusVLN OpenAI-compatible gateway")
    parser.add_argument("--gateway_base", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--model_name", type=str, default="janusvln")
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--total_requests", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_samples(input_jsonl: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def image_to_data_url(path: str) -> str:
    data = Path(path).read_bytes()
    suffix = Path(path).suffix.lower().lstrip(".")
    fmt = suffix if suffix in {"png", "jpeg", "jpg", "webp"} else "png"
    b64 = base64.b64encode(data).decode("utf-8")
    if fmt == "jpg":
        fmt = "jpeg"
    return f"data:image/{fmt};base64,{b64}"


def build_payload(sample: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    content = [{"type": "text", "text": sample["task"]}]
    for image_path in sample.get("images", []):
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": image_to_data_url(image_path)},
            }
        )

    gen_kwargs = sample.get("gen_kwargs", {})
    return {
        "model": model_name,
        "messages": [{"role": "user", "content": content}],
        "temperature": gen_kwargs.get("temperature", 0),
        "top_p": gen_kwargs.get("top_p", None),
        "max_tokens": gen_kwargs.get("max_new_tokens", 24),
        "n": 1,
        "stream": False,
    }


def percentile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int((len(sorted_vals) - 1) * q)
    return sorted_vals[idx]


async def run_one(
    client: httpx.AsyncClient,
    url: str,
    payload: Dict[str, Any],
    timeout: float,
    sem: asyncio.Semaphore,
) -> Dict[str, Any]:
    async with sem:
        t0 = time.perf_counter()
        try:
            resp = await client.post(url, json=payload, timeout=timeout)
            latency = time.perf_counter() - t0
            if resp.status_code == 200:
                return {"ok": True, "latency": latency}
            return {"ok": False, "latency": latency, "status": resp.status_code}
        except Exception:
            latency = time.perf_counter() - t0
            return {"ok": False, "latency": latency, "status": -1}


async def main_async(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    samples = load_samples(args.input_jsonl)
    if not samples:
        raise ValueError("input_jsonl is empty")

    payloads = [build_payload(s, args.model_name) for s in samples]
    url = f"{args.gateway_base.rstrip('/')}/v1/chat/completions"

    sem = asyncio.Semaphore(args.concurrency)
    tasks = []

    started = time.perf_counter()
    async with httpx.AsyncClient() as client:
        for _ in range(args.total_requests):
            payload = random.choice(payloads)
            tasks.append(run_one(client, url, payload, args.timeout, sem))
        results = await asyncio.gather(*tasks)
    elapsed = time.perf_counter() - started

    latencies = sorted([r["latency"] for r in results])
    ok_count = sum(1 for r in results if r["ok"])
    fail_count = len(results) - ok_count
    qps = len(results) / elapsed if elapsed > 0 else 0.0

    print(f"Total requests: {len(results)}")
    print(f"Success: {ok_count}")
    print(f"Fail: {fail_count}")
    print(f"Elapsed(s): {elapsed:.3f}")
    print(f"QPS: {qps:.3f}")
    print(f"Latency avg(ms): {statistics.mean(latencies) * 1000:.2f}")
    print(f"Latency p50(ms): {percentile(latencies, 0.50) * 1000:.2f}")
    print(f"Latency p90(ms): {percentile(latencies, 0.90) * 1000:.2f}")
    print(f"Latency p95(ms): {percentile(latencies, 0.95) * 1000:.2f}")
    print(f"Latency p99(ms): {percentile(latencies, 0.99) * 1000:.2f}")


def main() -> None:
    args = parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
