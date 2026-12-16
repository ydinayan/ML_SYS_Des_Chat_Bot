"""Scheduled loopback HTTP experiment. Only synthetic cases and local providers."""

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter, sleep
from unittest.mock import patch

import finance_api
import httpx
import numpy as np
import uvicorn
from finance_inference import SingleTurnGraph
from finance_io import OUTPUT, write_json
from finance_runtime import BOOK, bank_intent
from langchain_core.messages import AIMessage
from load_test_finance import CASES
from openai import APIConnectionError, RateLimitError
from validate_finance_mvp import load_notebook

DELAYS = {"planner": 0.65, "retrieval": 0.25, "evidence": 0.60}
LIMIT = 6
SEED = 917
RATES = (0.5, 1, 2, 5)


class SimulatedProvider:
    """Replace only the remote services. The graph still constructs and checks calls."""

    def __init__(self, runtime):
        self.runtime = runtime
        self.fault = None
        self.calls = Counter()
        self.stages = defaultdict(list)

    def invoke(self, messages):
        payload = json.loads(messages[-1].content)
        if "sources" in payload:
            sleep(DELAYS["evidence"])
            cid, quote = next(iter(payload["sources"].items()))
            return {
                "raw": AIMessage(content=""),
                "parsed": {
                    "status": "supported",
                    "chunk_id": cid,
                    "evidence_quote": quote,
                },
            }
        self.calls["planner"] += 1
        sleep(2 if self.fault == "slow" else DELAYS["planner"])
        if self.fault == "429":
            req = httpx.Request("POST", "http://localhost/stub")
            raise RateLimitError(
                "synthetic", response=httpx.Response(429, request=req), body=None
            )
        text = payload["history"][-1][1].lower()
        tool = "search_kb" if "virtual card" in text else bank_intent(text)
        urgent = "as soon as possible" in text
        negative = "unhappy" in text
        label = 0 if negative else 1 if urgent else 3 if "thank" in text else 2
        args = {
            "label": label,
            "urgent": urgent,
            "negative": negative,
            "topic": "virtual_card" if tool == "search_kb" else tool or "other",
            "goal_scope": "single",
        }
        if tool:
            args.update(dict.fromkeys(self.runtime["RAG_FIELDS"][tool], "untrusted"))
        else:
            tool = self.runtime["CONTROL"]
            args.update(
                route="silence" if label == 3 else "handoff", ask=[], intended_tool=None
            )
        return AIMessage(
            content="", tool_calls=[{"id": "local", "name": tool, "args": args}]
        )

    def embed_query(self, text):
        self.calls["embedding"] += 1
        sleep(DELAYS["retrieval"])
        if self.fault == "embedding":
            raise APIConnectionError(
                request=httpx.Request("POST", "http://localhost/stub")
            )
        # At most one eligible article in the demo. No semantic quality claim.
        return [1.0, 0.0]

    @contextmanager
    def load(self, backend):
        if backend != "agent_stub":
            raise ValueError("This runner accepts only agent_stub")
        graph = SingleTurnGraph(self.runtime["build_graph"]())
        profile = self.runtime["active_profile"]()
        index = self.runtime["RagIndex"](
            self, np.tile([1.0, 0.0], (len(BOOK), 1)), BOOK, 0
        )
        with ThreadPoolExecutor(max_workers=LIMIT) as io:

            def run(chat):
                if self.fault == "bank":
                    chat.session.failure = "timeout"
                self.runtime["run_dialogue"](
                    graph, (self, index, None, self), chat, io=io, **profile["settings"]
                )
                for key, values in chat.stage_seconds.items():
                    self.stages[key].extend(values)

            yield run


def percentiles(values):
    times = sorted(values)
    return {
        f"p{p}_ms": round(times[math.ceil(p * len(times) / 100) - 1] * 1000, 2)
        if times
        else None
        for p in (50, 95)
    }


async def scheduled(client, provider, rate, duration):
    count = int(rate * duration)
    indices = [i % len(CASES) for i in range(count)]
    random.Random(SEED).shuffle(indices)
    starts, ends = [], []
    statuses = Counter()
    provider.stages.clear()
    active = set()

    async def request(index, due):
        message, expected = CASES[index]
        starts.append(perf_counter() - due)
        try:
            response = await client.post("/predict", json={"message": message})
            response.raise_for_status()
            body = response.json()
            if body.get("reason") in {
                "model_or_api_error",
                "dialogue_time_budget",
                "timeout",
            }:
                statuses["technical"] += 1
            elif all(body.get(field) == v for field, v in expected.items()):
                statuses["ok"] += 1
            else:
                statuses["mismatch"] += 1
        except (ValueError, httpx.HTTPError):
            statuses["technical"] += 1
        ends.append(perf_counter() - due)

    start = perf_counter()
    for i, index in enumerate(indices):
        due = start + i / rate
        await asyncio.sleep(max(0, due - perf_counter()))
        if len(active) >= LIMIT:
            statuses["lost"] += 1
            continue
        task = asyncio.create_task(request(index, due))
        active.add(task)
        task.add_done_callback(active.discard)
    await asyncio.gather(*active)
    await asyncio.sleep(max(0, start + duration - perf_counter()))
    seconds = perf_counter() - start
    assert sum(statuses.values()) == count
    return {
        "scheduled_rps": rate,
        "planned": count,
        "elapsed_s": round(seconds, 3),
        "counts": dict(statuses),
        "success_rps_with_drain": round(statuses["ok"] / seconds, 3),
        "dispatch_lag": percentiles(starts),
        "elapsed_from_due": percentiles(ends),
        "stages": {k: percentiles(v) for k, v in provider.stages.items()},
    }


async def faults(client, provider):
    rows = []
    for fault, index, reason in [
        ("slow", 2, None),
        ("429", 2, "model_or_api_error"),
        ("embedding", 0, "model_or_api_error"),
        ("bank", 2, "timeout"),
        (None, 2, None),
    ]:
        provider.fault = fault
        provider.calls.clear()
        start = perf_counter()
        body = (
            (await client.post("/predict", json={"message": CASES[index][0]}))
            .raise_for_status()
            .json()
        )
        expected = "handoff" if reason else "report_result"
        if body["reason"] != reason or body["action"] != expected:
            raise RuntimeError(f"Unexpected result for {fault}")
        if (
            fault in ("429", "embedding")
            and provider.calls["planner" if fault == "429" else "embedding"] != 2
        ):
            raise RuntimeError("Expected exactly one provider retry")
        rows.append(
            {
                "fault": fault or "recovery",
                "calls": dict(provider.calls),
                "reason": reason,
                "action": body["action"],
                "tools": body["tools"],
                "ms": round(1000 * (perf_counter() - start), 2),
            }
        )
    return rows


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=300)
    parser.add_argument("--port", type=int, default=18746)
    parser.add_argument("--rates", nargs="+", type=float, choices=RATES, default=RATES)
    args = parser.parse_args()
    if args.seconds < 2:
        parser.error("Use at least two seconds per level")
    with patch("tiktoken.encoding_for_model"):
        runtime = load_notebook()
    provider = SimulatedProvider(runtime)
    report = {
        "backend": "agent_stub",
        "profile": runtime["active_profile"]()["sha256"],
        "seed": SEED,
        "seconds_per_level": args.seconds,
        "delays_s": DELAYS,
        "limit": LIMIT,
        "error_rate_during_load": 0,
        "levels": [],
    }
    with (
        patch.dict(os.environ, FINANCE_BACKEND="agent_stub"),
        patch.object(finance_api, "load_predictor", provider.load),
    ):
        server = uvicorn.Server(
            uvicorn.Config(
                finance_api.app,
                host="127.0.0.1",
                port=args.port,
                log_level="warning",
                access_log=False,
            )
        )
        serving = asyncio.create_task(server.serve())
        try:
            while not server.started:
                if serving.done():
                    raise RuntimeError("Server failed to start")
                await asyncio.sleep(0.05)
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{args.port}", trust_env=False, timeout=20
            ) as client:
                health = (await client.get("/health")).json()
                if health["backend"] != "agent_stub":
                    raise RuntimeError("Backend mismatch")
                report["version"] = {
                    k: v for k, v in health["version"].items() if k != "pid"
                }
                report["generator_sha256"] = hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest()
                report["faults"] = await faults(client, provider)
                for rate in args.rates:
                    row = await scheduled(client, provider, rate, args.seconds)
                    print(row, flush=True)
                    report["levels"].append(row)
                    write_json(OUTPUT / ".runs" / "graph_schedule.json", report)
        finally:
            server.should_exit = True
            await serving


if __name__ == "__main__":
    asyncio.run(main())
