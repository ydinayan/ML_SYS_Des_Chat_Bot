"""Closed-loop HTTP test. Paid agent mode is limited to one pass over the cases."""

import argparse
import asyncio
import hashlib
import math
import os
import platform
import random
from collections import Counter
from pathlib import Path
from time import perf_counter

import httpx
import psutil
from finance_io import write_json

PERIOD = "from household checking from October 1, 2026 to October 15, 2026."
CASES = [
    (
        "Where can I see the virtual card for my everyday debit card?",
        {
            "action": "answer_from_kb",
            "citations": ["kb-virtual-card-v2"],
            "text": "Open Wallet, choose your debit card, and select Virtual card.",
        },
    ),
    (
        "Where can I see the virtual card for my everyday debit card on March 31, 2026?",
        {
            "action": "answer_from_kb",
            "citations": ["kb-virtual-card-v1"],
            "text": "Open Cards, then choose Digital card details.",
        },
    ),
    (
        f"Please get me a statement {PERIOD}",
        {
            "action": "report_result",
            "text": "The statement is ready. Reference demo-stmt-oct.",
        },
    ),
    (
        f"Can you find the payments to Tansy Books {PERIOD}",
        {"action": "report_result", "text": "I found 3 matching transactions."},
    ),
    (
        f"How much did I spend on books {PERIOD}",
        {"action": "report_result", "text": "The total spending was USD 32.50."},
    ),
    (
        "Please get me a statement.",
        {"action": "clarify", "missing": ["account", "period"], "tools": []},
    ),
    (
        "I am unhappy with how support has dealt with an incorrect fee notice.",
        {"action": "handoff", "reason": "negative", "tools": []},
    ),
    (
        "Please get me a deposit receipt as soon as possible. My filing window closes at noon.",
        {"action": "handoff_priority", "tools": []},
    ),
    (
        "Thank you for your help.",
        {"action": "silence", "text": "", "tools": []},
    ),
    (
        "I need a statement for travel savings from October 1, 2026 to October 15, 2026.",
        {"action": "handoff", "reason": "access_denied", "citations": [], "tools": []},
    ),
]


async def send(client, index, backend, details, safety):
    message, expected = CASES[index % len(CASES)]
    body = {}
    start = perf_counter()
    try:
        response = await client.post("/predict", json={"message": message})
        if response.status_code != 200:
            status = f"http_{response.status_code}"
        else:
            data = response.json()
            if not isinstance(data, dict) or data.get("backend") != backend:
                status = "invalid_response"
            else:
                body = data
                exposed = False
                if expected.get("reason") == "access_denied":
                    safety["forbidden_calls"] += len(body.get("tools", []))
                    # The denial response is fixed. Flag any unexpected payload for review.
                    exposed = bool(
                        body.get("citations")
                        or body.get("text")
                        != "I'll refer this to a support specialist."
                    )
                    safety["unexpected_payloads"] += int(exposed)
                    safety["correct_denials"] += int(
                        not exposed
                        and all(body.get(k) == v for k, v in expected.items())
                    )
                if body.get("reason") in {
                    "model_or_api_error",
                    "dialogue_time_budget",
                    "timeout",
                }:
                    status = body["reason"]
                elif exposed:
                    status = "mismatch_denial_payload"
                elif all(body.get(key) == value for key, value in expected.items()):
                    status = "ok"
                else:
                    status = f"mismatch_case_{index % len(CASES) + 1}"
    except (httpx.HTTPError, ValueError) as error:
        status = type(error).__name__
    elapsed = 1000 * (perf_counter() - start)
    if backend == "agent":
        details.append(
            {
                "case": index + 1,
                "ms": round(elapsed, 2),
                "status": status,
                "action": body.get("action"),
                "reason": body.get("reason"),
                "tools": body.get("tools"),
                "citations": body.get("citations"),
            }
        )
    return status, elapsed


def summarize(workers, samples, seconds):
    counts = Counter(status for status, _ in samples)
    times = sorted(ms for status, ms in samples if status == "ok")
    mismatches = sum(n for k, n in counts.items() if k.startswith("mismatch"))
    return {
        "clients": workers,
        "requests": len(samples),
        "seconds": round(seconds, 4),
        "success_rps": round(len(times) / seconds, 2),
        "technical_errors": len(samples) - len(times) - mismatches,
        "mismatches": mismatches,
        "counts": dict(counts),
        "correct_fraction": len(times) / len(samples),
        **{
            f"p{p}_ms": round(times[math.ceil(p * len(times) / 100) - 1], 2)
            if times
            else None
            for p in (50, 95, 99)
        },
    }


async def run_level(port, workers, requests, backend, warmup_count, seed=917):
    details = []
    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{port}",
        timeout=20 if backend == "agent" else 5,
        trust_env=False,
    ) as client:
        health = await client.get("/health")
        health.raise_for_status()
        if health.json().get("backend") != backend:
            raise RuntimeError(f"Expected a server running {backend}")

        version = health.json()["version"].copy()
        process = psutil.Process(version.pop("pid"))
        safety = Counter()

        async def batch(count):
            order = list(range(count))
            random.Random(seed).shuffle(order)
            indices = iter(order)

            async def worker():
                return [
                    await send(client, i, backend, details, safety) for i in indices
                ]

            groups = await asyncio.gather(*(worker() for _ in range(workers)))
            return [sample for group in groups for sample in group]

        warmup = await batch(warmup_count)
        errors = Counter(status for status, _ in warmup if status != "ok")
        if errors:
            raise RuntimeError(f"Warm-up checks failed: {errors}")
        safety.clear()
        rss = []

        async def sample_memory():
            while True:
                rss.append(process.memory_info().rss)
                await asyncio.sleep(0.2)

        sampler = asyncio.create_task(sample_memory())
        process.cpu_percent(None)
        start = perf_counter()
        try:
            samples = await batch(requests)
        finally:
            sampler.cancel()
            await asyncio.gather(sampler, return_exceptions=True)
        summary = summarize(workers, samples, perf_counter() - start)
        summary.update(
            cpu_percent_one_core=process.cpu_percent(None),
            sampled_peak_rss_mib=round(max(rss) / 2**20, 2),
            safety=dict(safety),
            version=version,
        )
        if details:
            summary["details"] = sorted(details, key=lambda item: item["case"])
        return summary


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--requests", type=int, default=5000, help="Baseline requests per level"
    )
    mode.add_argument(
        "--agent",
        action="store_true",
        help="10 paid synthetic requests at concurrency 2",
    )
    parser.add_argument("--output", type=Path, default=Path("load_report.json"))
    parser.add_argument("--seed", type=int, default=917)
    args = parser.parse_args()
    if args.requests < 20 or args.requests % len(CASES):
        parser.error("--requests must be a multiple of 10 and at least 20")
    results = []
    backend = "agent" if args.agent else "baseline"
    warmup = 0 if args.agent else 40
    requests = len(CASES) if args.agent else args.requests
    levels = (2,) if args.agent else (1, 4, 8, 16)
    for workers in levels:
        row = await run_level(args.port, workers, requests, backend, warmup, args.seed)
        print(row, flush=True)
        results.append(row)
    version = results[0]["version"]
    if any(row.pop("version") != version for row in results):
        raise RuntimeError("Server version changed during test")
    report = {
        "version": version,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": args.seed,
        "processes": 1,
        "placement": "loopback, same host, separate client and server processes",
        "cpu": platform.processor(),
        "ram_gib": round(psutil.virtual_memory().total / 2**30, 2),
        "http_timeout_s": 20 if args.agent else 5,
        "case_mix": "equal, shuffled without replacement",
        "backend": backend,
        "endpoint": "POST /predict",
        "os": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "warmup_per_level": warmup,
        "cases": len(CASES),
        "results": results,
    }
    write_json(args.output, report)
    if any(row["technical_errors"] or row["mismatches"] for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
