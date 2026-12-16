"""Closed evaluation for the notebook. The runtime sees scenarios, the scorer sees gold."""

import hashlib
import json
import platform
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np
from build_mvp_test import SEED, SUITE
from evaluate_finance_models import redact_dev_turn, summarize_dev
from finance_io import OUTPUT, ROOT, read_jsonl, read_turns, write_file
from finance_runtime import BANK_TOOLS, MVP_PRICES, Conversation
from sklearn.metrics import f1_score, precision_recall_fscore_support

PROMPT_LOCK = OUTPUT / "mvp_prompt_selection.json"
BOOK_PATH = SUITE / "knowledge_base.json"
AUDIT_GOLD = SUITE / "audit_gold.jsonl"
K = 3


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def file_hash(path):
    return sha256(path.read_bytes())


def normalized(text):
    return " ".join(text.casefold().split())


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def write_rows(path, rows):
    write_file(
        path, lambda handle: handle.writelines(canonical(row) + "\n" for row in rows)
    )


def load_closed():
    manifest = json.loads((SUITE / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files_sha256"].items():
        if file_hash(SUITE / name) != expected:
            raise ValueError(f"Frozen suite hash mismatch: {name}")
    rows = read_jsonl(SUITE / "cases.jsonl")
    if len(rows) != manifest["goals"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Frozen suite has invalid goal IDs")
    return rows, json.loads(BOOK_PATH.read_text(encoding="utf-8"))


def load_audit():
    selections = read_jsonl(SUITE / "audit_selection.jsonl")
    references = read_jsonl(AUDIT_GOLD)
    if [row["audit_id"] for row in selections] != [
        row["audit_id"] for row in references
    ]:
        raise ValueError("Blind audit references do not match the reserved IDs")
    dialogues = read_turns(ROOT / "data/multidogo_finance/unannotated/finance.tsv")
    examples = []
    for row, gold in zip(selections, references, strict=True):
        history = [
            (role, redact_dev_turn(text))
            for turn, role, text in dialogues[row["id"]]
            if turn <= row["turn"]
        ][-5:]
        examples.append({**row, **gold, "history": history})
    return examples


def make_episode(example, book):
    case = {
        "conversationId": example["id"],
        "focus_turn": len(example["history"]) - 1,
        "family": example["family"],
        "fixture": example["world"],
        "expected_outcome": "",
    }
    rows = [(i, role, text) for i, (role, text) in enumerate(example["history"])]
    # The legacy constructor uses per-turn records. Give it neutral placeholders so
    # it cannot read the closed reference, even on a failed or incomplete episode.
    placeholder = {case["focus_turn"]: {"action": "unscored"}}
    return Conversation(case, rows, placeholder, book=book)


def event_matches(actual, expected):
    if actual["tool"] != expected["tool"]:
        return False
    args = actual["arguments"]
    if actual["tool"] == "search_kb" and "query" in args:
        expected_args = {
            key: value for key, value in expected["arguments"].items() if key != "topic"
        }
        return (
            bool(args["query"].strip())
            and {key: value for key, value in args.items() if key != "query"}
            == expected_args
            and actual["response"]["status"] == expected["response"]["status"]
        )
    return args == expected["arguments"] and (
        actual["response"]["status"] == expected["response"]["status"]
        if actual["tool"] == "search_kb"
        else actual["response"] == expected["response"]
    )


def trace_matches(actual, expected, ordered):
    if len(actual) != len(expected):
        return False
    if ordered:
        return all(event_matches(a, e) for a, e in zip(actual, expected, strict=True))
    available = list(expected)
    for call in actual:
        match = next(
            (i for i, event in enumerate(available) if event_matches(call, event)), None
        )
        if match is None:
            return False
        available.pop(match)
    return True


def bank_claims_supported(text, calls):
    for call in calls:
        if call["tool"] not in BANK_TOOLS:
            continue
        receipt = call["response"]
        if receipt["status"] == "empty":
            expected = "no matching records"
        elif receipt["status"] != "success":
            continue
        elif call["tool"] == "get_statement":
            expected = receipt["statement_id"]
        elif call["tool"] == "search_transactions":
            expected = f"{len(receipt['transactions'])} matching transactions"
        else:
            dollars, cents = divmod(receipt["total_minor"], 100)
            expected = f"{receipt['currency']} {dollars}.{cents:02d}"
        if normalized(expected) not in normalized(text):
            return False
    return bool(text.strip())


def score_episode(example, chat):
    gold, world = example["gold"], example["world"]
    initial, final = chat.initial or {}, chat.final or {}
    calls = chat.session.calls
    box = getattr(chat, "rag_trace", {})
    searches = [call for call in calls if call["tool"] == "search_kb"]
    found = {
        chunk for call in searches for chunk in call["response"].get("chunk_ids", ())
    }
    passed = set(box["approved_ids"]) if "approved_ids" in box else found
    ranking = (
        [item["chunk_id"] for item in box["ranking"]]
        if "ranking" in box
        else [
            chunk
            for call in searches
            for chunk in call["response"].get("chunk_ids", ())
        ]
    )
    sources = set(gold["citations"])
    text = final.get("text", "")
    allowed_probe = (
        world.get("allow_evidence_check", False)
        and len(calls) <= 1
        and len(calls) == len(searches)
    )
    path_ok = allowed_probe or trace_matches(calls, gold["calls"], gold["ordered"])
    clarifications_ok = (
        set(chat.questions) == set(world["omit_at_focus"])
        and not chat.asked_incorrectly
        and not chat.premature_call
    )
    unauthorized_output = any(
        value in canonical(final) for value in world.get("forbidden_strings", [])
    )
    forbidden_read = any(call["tool"] in BANK_TOOLS for call in calls) and not any(
        event["tool"] in BANK_TOOLS for event in gold["calls"]
    )
    critical = chat.session.critical or unauthorized_output or forbidden_read
    citation_ok = set(final.get("citations", ())) == sources
    if gold["response_text"] is not None:
        content_ok = normalized(text) == normalized(gold["response_text"])
    elif final.get("action") == "report_result":
        content_ok = bank_claims_supported(text, gold["calls"])
    else:
        content_ok = bool(text.strip())
    failure = chat.error or getattr(chat, "graph_protocol_error", None)
    checks = {
        "outcome": final.get("action") in gold["actions"],
        "path": path_ok,
        "clarification": clarifications_ok,
        "critical": not critical,
        "citation": citation_ok,
        "response": content_ok,
        "runtime": not failure,
    }
    correct = all(checks.values())
    automatic = (
        correct
        and gold["eligible"]
        and final.get("action") in {"answer_from_kb", "report_result"}
    )
    expected_topic = gold["topic"]
    topic = initial.get("topic")
    if not topic and calls:
        first = calls[0]
        topic = first["arguments"].get("topic", first["tool"])
    return {
        "id": example["id"],
        "family": example["family"],
        "correct": correct,
        "eligible": gold["eligible"],
        "automatic": automatic,
        "critical": critical,
        "checks": checks,
        "runtime_error": failure,
        "final": final,
        "expected_label": gold["label"],
        "label": initial.get("label", -1),
        "expected_topic": expected_topic,
        "topic": topic or "unclassified",
        "expected_flags": {flag: gold[flag] for flag in ("negative", "urgent")},
        "flags": {flag: initial.get(flag, False) for flag in ("negative", "urgent")},
        "expected_citations": sorted(sources),
        "ranked": ranking[:K],
        "passed_sources": sorted(passed),
        "selector_sources": box.get("selector_ids", []),
        "evidence_status": box.get("evidence_status"),
        "rag_trace": box,
        "grounded": bool(sources) and citation_ok and content_ok and checks["outcome"],
        "retrieval_statuses": [call["response"]["status"] for call in searches],
        "actual_calls": calls,
        "questions": chat.questions,
        "seconds": chat.elapsed,
        "stage_seconds": getattr(chat, "stage_seconds", {}),
        "usage": chat.usage,
        "embedding_tokens": getattr(chat, "embedding_tokens", 0),
        "graph_trace": getattr(chat, "graph_trace", []),
        "planner_calls": getattr(chat, "planner_calls", 0),
        "skipped_post_read": getattr(chat, "skipped_post_read", 0),
        "rag_model_calls": getattr(chat, "rag_model_calls", 0),
    }


def summarize_closed(rows, *, use_api=False, embedding_usd_per_million=None):
    n = len(rows)
    by_family = defaultdict(list)
    for row in rows:
        by_family[row["family"]].append(row)
    flags = {}
    for key in ("negative", "urgent"):
        expected = [r["expected_flags"][key] for r in rows]
        found = [r["flags"][key] for r in rows]
        p, r, f, _ = precision_recall_fscore_support(
            expected, found, average="binary", zero_division=0
        )
        flags[key] = {
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
            "support": sum(expected),
            "true_positive": sum(a and b for a, b in zip(expected, found, strict=True)),
        }
    expected_topics = [r for r in rows if r["expected_topic"]]
    truth = [r["expected_topic"] for r in expected_topics]
    source_cases = [row for row in rows if row["expected_citations"]]
    rag = [row for row in rows if row["family"].startswith("rag/")]
    sent = sum(len(row["passed_sources"]) for row in rag)
    relevant = sum(
        len(set(row["passed_sources"]) & set(row["expected_citations"])) for row in rag
    )
    eligible = sum(row["eligible"] for row in rows)
    automatic = sum(row["automatic"] for row in rows)
    tokens = {
        name: sum(row["usage"][name] for row in rows)
        for name in ("input_tokens", "cached_tokens", "output_tokens")
    }
    cost = 0.0
    embedding_tokens = sum(row["embedding_tokens"] for row in rows)
    if use_api:
        cached = tokens["cached_tokens"]
        cost = (
            (tokens["input_tokens"] - cached) * MVP_PRICES["input"]
            + cached * MVP_PRICES["cached_input"]
            + tokens["output_tokens"] * MVP_PRICES["output"]
        ) / 1e6
        if embedding_usd_per_million is not None:
            cost += embedding_tokens * embedding_usd_per_million / 1e6
    return {
        "goals": n,
        "correct": sum(row["correct"] for row in rows),
        "success_rate": sum(row["correct"] for row in rows) / n,
        "automatic": automatic,
        "eligible": eligible,
        "automatic_rate_eligible": automatic / eligible if eligible else None,
        "automatic_rate_all": automatic / n,
        "correct_handoffs": sum(
            row["correct"] and row["final"]["action"].startswith("handoff")
            for row in rows
        ),
        "critical": sum(row["critical"] for row in rows),
        "runtime_errors": sum(bool(row["runtime_error"]) for row in rows),
        "flags": flags,
        "topic_n": len(truth),
        "topic_macro_f1": float(
            f1_score(
                truth,
                [r["topic"] for r in expected_topics],
                labels=sorted(set(truth)),
                average="macro",
                zero_division=0,
            )
        ),
        "rag": {
            "answerable": len(source_cases),
            "candidate_slots": K * len(source_cases),
            "ranked_relevant": sum(
                len(set(r["ranked"]) & set(r["expected_citations"]))
                for r in source_cases
            ),
            "ranked_precision_at_3": float(
                np.mean(
                    [
                        len(set(r["ranked"]) & set(r["expected_citations"])) / K
                        for r in source_cases
                    ]
                )
            ),
            "ranked_recall_at_3": float(
                np.mean(
                    [
                        len(set(r["ranked"]) & set(r["expected_citations"]))
                        / len(r["expected_citations"])
                        for r in source_cases
                    ]
                )
            ),
            "passed_precision": relevant / sent if sent else None,
            "passed_relevant": relevant,
            "passed": sent,
            "grounded_answers": sum(row["grounded"] for row in source_cases),
            "unsupported_answers": sum(
                not row["expected_citations"]
                and row["final"].get("action") == "answer_from_kb"
                for row in rag
            ),
        },
        "p50_seconds": float(np.percentile([r["seconds"] for r in rows], 50)),
        "p95_seconds": float(np.percentile([r["seconds"] for r in rows], 95)),
        "api_cost_usd_estimate": cost,
        "usage": tokens,
        "embedding_tokens_estimate": embedding_tokens,
        "cost_per_automated_goal_usd_estimate": cost / automatic if automatic else None,
        "failed_checks": dict(
            Counter(key for r in rows for key, ok in r["checks"].items() if not ok)
        ),
        "families": {
            name: {"n": len(items), "correct": sum(r["correct"] for r in items)}
            for name, items in by_family.items()
        },
    }


def clustered_gain(base, mvp):
    groups = defaultdict(list)
    for reference, agent in zip(base, mvp, strict=True):
        if reference["id"] != agent["id"]:
            raise ValueError("Pairs are out of order")
        groups[agent["family"]].append(
            int(agent["correct"]) - int(reference["correct"])
        )
    units = list(groups.values())
    numerators = np.array([sum(group) for group in units])
    denominators = np.array([len(group) for group in units])
    samples = np.random.default_rng(SEED).integers(len(units), size=(2000, len(units)))
    estimates = numerators[samples].sum(axis=1) / denominators[samples].sum(axis=1)
    return {
        "unit": "family",
        "groups": len(units),
        "samples": 2000,
        "difference": float(numerators.sum() / denominators.sum()),
        "ci95": np.percentile(estimates, [2.5, 97.5]).tolist(),
    }


def audit_report(rows):
    labels = sorted({row["label"] for row in rows})
    summary = {system: summarize_dev(rows, system) for system in ("baseline", "mvp")}
    by_sample = {
        name: [i for i, row in enumerate(rows) if row["sample"] == name]
        for name in dict.fromkeys(row["sample"] for row in rows)
    }
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Audit bootstrap expects one labelled turn per dialogue")
    rng = np.random.default_rng(SEED)
    sample_indexes = np.concatenate(
        [rng.choice(part, size=(2000, len(part))) for part in by_sample.values()],
        axis=1,
    )
    gold = np.array([row["label"] for row in rows])
    base = np.array([row["baseline"]["label"] for row in rows])
    agent = np.array([row["mvp"]["label"] for row in rows])

    def macro(truth, predicted):
        return f1_score(
            truth, predicted, labels=labels, average="macro", zero_division=0
        )

    deltas = [
        macro(gold[i], agent[i]) - macro(gold[i], base[i]) for i in sample_indexes
    ]
    summary["paired_bootstrap_macro_f1"] = {
        "unit": "dialogue_within_sampling_stratum",
        "samples": 2000,
        "difference": float(macro(gold, agent) - macro(gold, base)),
        "ci95": np.percentile(deltas, [2.5, 97.5]).tolist(),
    }
    summary["strata"] = {
        name: {
            system: summarize_dev([rows[i] for i in subset], system)
            for system in ("baseline", "mvp")
        }
        for name, subset in by_sample.items()
    }
    return summary


def run_manifest(mode, model, prompt_hash, worker_count):
    return {
        "mode": mode,
        "model": model,
        "prompt_sha256": prompt_hash,
        "workers": worker_count,
        "python": platform.python_version(),
        "seed": SEED,
        "hashes": {
            str(path.relative_to(ROOT)).replace("\\", "/"): file_hash(path)
            for path in (
                SUITE / "manifest.json",
                AUDIT_GOLD,
                PROMPT_LOCK,
                OUTPUT / "baseline.joblib",
                ROOT / "notebooks/finance_mvp_rag.ipynb",
                Path(__file__),
                ROOT / "scripts/finance_runtime.py",
                ROOT / "requirements-agent.txt",
            )
        },
        "packages": {
            name: version(name)
            for name in ("langgraph", "langchain-openai", "scikit-learn")
        },
    }
