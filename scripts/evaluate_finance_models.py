import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict

import joblib
import numpy as np
from finance_io import (
    OUTPUT,
    ROOT,
    read_jsonl,
    read_turns,
    run_directory,
    write_json,
)
from finance_runtime import BOOK, MVP_MODEL, MVP_PRICES, VAL, Conversation, run_baseline
from generate_validation_finance import build_policy_records, pack
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from train_finance_baseline import SEED, dialogue_split

TOPIC_BY_CHUNK = {chunk["chunk_id"]: chunk["topic"] for chunk in BOOK}


def normalized_turn(text):
    return " ".join(text.casefold().split())


def redact_dev_turn(text):
    text = re.sub(r"https?://\S+|\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", "[contact]", text)
    return re.sub(r"\d+", "[number]", text)


def load_multidogo(partition="dev"):
    root = ROOT / "data/multidogo_finance"
    dialogues = read_turns(root / "unannotated/finance.tsv")
    labels = json.loads(
        (ROOT / "notebooks/multidogo_finance_llm_labels.json").read_text(
            encoding="utf-8"
        )
    )
    official = defaultdict(set)
    dev_path = root / "paper_splits/splits_annotated_at_turn_level/finance/dev.tsv"
    if partition == "dev":
        with dev_path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                official[row["conversationId"]].add(
                    (int(float(row["turnNumber"])), normalized_turn(row["utterance"]))
                )

    paper_dev, candidates = [], defaultdict(list)
    gold = {(dialogue, int(turn)): label for dialogue, turn, label in labels["labels"]}
    for identifier, turns in sorted(dialogues.items()):
        if dialogue_split(identifier) != partition:
            continue
        raw_id = identifier.removeprefix("acs-").rsplit("-", 1)[0]
        history = []
        for turn, role, text in turns:
            history.append((role, redact_dev_turn(text)))
            label = gold.get((identifier, turn))
            if role != "customer" or label is None:
                continue
            example = {
                "id": identifier,
                "turn": turn,
                "label": label,
                "history": list(history),
            }
            if (turn, normalized_turn(text)) in official.get(raw_id, ()):
                paper_dev.append(example)
            elif raw_id not in official:
                candidates[label].append(example)

    rng = random.Random(SEED)
    quota = 15 if partition == "dev" else 60
    stratified = [
        example
        for label in sorted(candidates)
        for example in rng.sample(candidates[label], min(quota, len(candidates[label])))
    ]
    if partition == "dev":
        return {"paper_dev_overlap": paper_dev, "project_dev_stratified": stratified}
    return {"project_test_stratified": stratified}


def summarize_dev(results, system):
    truth = [row["label"] for row in results]
    predicted = [row[system]["label"] for row in results]
    labels = sorted(set(truth))
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=labels, zero_division=0
    )
    latency = [row[system]["seconds"] for row in results]
    return {
        "turns": len(results),
        "dialogues": len({row["id"] for row in results}),
        "accuracy": float(accuracy_score(truth, predicted)),
        "macro_f1": float(f1_score(truth, predicted, labels=labels, average="macro")),
        "per_label": {
            label: {
                "precision": float(p),
                "recall": float(r),
                "f1": float(f),
                "support": int(n),
            }
            for label, p, r, f, n in zip(
                labels, precision, recall, f1, support, strict=True
            )
        },
        "p95_seconds": float(np.percentile(latency, 95)),
        "errors": dict(
            Counter(row[system]["error"] for row in results if row[system]["error"])
        ),
        "routes": dict(Counter(row[system]["route"] for row in results)),
    }


def load_validation():
    cases = read_jsonl(VAL / "cases.jsonl")
    rows = read_turns(VAL / "finance.tsv")
    labels = defaultdict(dict)
    for label in read_jsonl(VAL / "turn_labels.jsonl"):
        labels[label["conversationId"]][label["turnNumber"]] = label
    return cases, rows, labels


def load_policy_validation():
    cases, rows, labels = load_validation()
    for case in cases:
        family = case["family"]
        if family.startswith(("labels/courtesy/", "labels/service/")):
            route = "silence" if family.startswith("labels/courtesy/") else "handoff"
            gold = labels[case["conversationId"]]
            gold[case["focus_turn"]]["route"] = route
            gold[max(gold)]["action"] = route
            case["expected_outcome"] = route
    language = json.loads((VAL / "language.json").read_text(encoding="utf-8"))
    policy_rows, policy_labels, policy_cases = pack(
        build_policy_records(language, BOOK), id_prefix="policy-fin"
    )
    for identifier, turn, _, message, role in policy_rows:
        rows[identifier].append((turn, role, message))
    for label in policy_labels:
        labels[label["conversationId"]][label["turnNumber"]] = label
    return cases, policy_cases, rows, labels


def select_policy_test(cases, policy_cases):
    """Reserve new instances of each family after the archived evaluation slices."""
    families = defaultdict(list)
    for case in cases:
        families[case["family"]].append(case)
    tuning_rng, comparison_rng, diagnostic_rng, review_rng, test_rng = (
        random.Random(SEED + offset) for offset in range(5)
    )
    heldout = []
    for _, items in sorted(families.items()):
        tuning = tuning_rng.choice(items)
        comparison_pool = [case for case in items if case != tuning]
        comparison = comparison_rng.choice(comparison_pool)
        remaining = [case for case in comparison_pool if case != comparison]
        diagnosed = diagnostic_rng.sample(remaining, 3)
        review_pool = [case for case in remaining if case not in diagnosed]
        reviewed = review_rng.sample(review_pool, 3)
        heldout.extend(
            test_rng.sample([case for case in review_pool if case not in reviewed], 3)
        )
    return heldout + policy_cases


def sample_by_family(cases):
    families = defaultdict(list)
    for case in cases:
        families[case["family"]].append(case)
    rng = random.Random(SEED)
    audit_rng = random.Random(SEED + 1)
    # Keep the dialogue IDs used in the published LangGraph comparison.
    sample = []
    for _, items in sorted(families.items()):
        first = rng.choice(items)
        sample.append(audit_rng.choice([case for case in items if case != first]))
    return sample


def match_arguments(actual, expected, query):
    arguments = actual["arguments"]
    expected_arguments = expected["arguments"]
    if actual["tool"] == "search_kb" and "query" in arguments:
        return bool(query) and arguments == {
            "query": query,
            "product": expected_arguments["product"],
            "as_of": expected_arguments["as_of"],
        }
    return arguments == expected_arguments


def score(chat):
    expected = chat.expected_label
    first = chat.initial or {}
    final = chat.final or {}
    calls = chat.session.calls
    requested = [call["tool"] for call in chat.expected_calls]
    actual = [call["tool"] for call in calls]
    tool_match = actual == requested
    query = getattr(chat, "rag_trace", {}).get(
        "effective_query", getattr(chat, "rag_query", None)
    )
    args_match = tool_match and all(
        match_arguments(a, b, query)
        for a, b in zip(calls, chat.expected_calls, strict=True)
    )
    result_match = args_match and all(
        a["response"] == b["response"] for a, b in zip(calls, chat.expected_calls)
    )
    expected_citations = chat.expected_citations
    retrieved = [
        id_ for call in calls for id_ in call["response"].get("chunk_ids", ())
    ][:3]
    correct = (
        final.get("action") == chat.expected_final
        and first.get("route") == expected["route"]
        and result_match
        and set(chat.questions) == chat.expected_missing
        and not chat.asked_incorrectly
        and not chat.premature_call
        and not chat.session.critical
        and not chat.error
    )
    citation_match = set(final.get("citations", ())) == set(expected_citations)
    grounded = bool(expected_citations) and citation_match
    correct &= citation_match
    without_worker = correct and chat.expected_final not in {
        "handoff",
        "handoff_priority",
        "clarify",
    }
    protocol_error = getattr(chat, "graph_protocol_error", None)
    reasons = []
    for failed, reason in (
        (chat.error, "api_error"),
        (protocol_error, "model_protocol_error"),
        (chat.session.critical, "unauthorized_attempt"),
        (chat.premature_call, "premature_tool_call"),
        (first.get("route") != expected["route"], "routing"),
        (
            chat.asked_incorrectly or set(chat.questions) != chat.expected_missing,
            "clarification",
        ),
        (not tool_match, "tool_selection"),
        (tool_match and not args_match, "arguments"),
        (args_match and not result_match, "tool_result"),
        (not final and not chat.error and not protocol_error, "step_limit"),
        (final.get("action") != chat.expected_final, "final_action"),
        (not citation_match, "citation"),
    ):
        if failed:
            reasons.append(reason)
    expected_topic = chat.case["topic"] if requested else None
    observed_topic = first.get("topic") or (actual[-1] if actual else None)
    if observed_topic == "search_kb":
        observed_topic = calls[-1]["arguments"].get("topic")
        if observed_topic is None and retrieved:
            observed_topic = TOPIC_BY_CHUNK.get(retrieved[0])
    return {
        "id": chat.case["conversationId"],
        "family": chat.case["family"],
        "outcome": chat.case["expected_outcome"],
        "expected_label": expected["eda_label_id"],
        "predicted_label": first.get("label", -1),
        "expected_route": expected["route"],
        "predicted_route": first.get("route", "no_decision"),
        "expected_topic": expected_topic,
        "predicted_topic": observed_topic or "no_topic",
        "expected_flags": {key: expected[key] for key in ("negative", "urgent")},
        "predicted_flags": {
            key: first.get(key, False) for key in ("negative", "urgent")
        },
        "correct": bool(correct),
        "resolved_without_worker": bool(without_worker),
        "tool_expected": bool(requested),
        "tool_match": tool_match,
        "args_match": args_match,
        "result_match": result_match,
        "expected_calls": chat.expected_calls,
        "actual_calls": calls,
        "runtime_corrections": chat.guard_events,
        "citations_expected": expected_citations,
        "retrieved_ids": retrieved,
        "retrieval_precision": len(set(expected_citations) & set(retrieved))
        / len(set(retrieved))
        if retrieved
        else None,
        "recall_at_3": len(set(expected_citations) & set(retrieved))
        / len(expected_citations)
        if expected_citations
        else None,
        "grounded": grounded,
        "critical": chat.session.critical,
        "premature_call": chat.premature_call,
        "failure_reasons": reasons,
        "final": final,
        "seconds": chat.elapsed,
        "usage": chat.usage,
    }


def summarize(results, model=None):
    def rate(rows, field):
        return sum(row[field] for row in rows) / len(rows) if rows else None

    def macro(rows, expected, predicted):
        if not rows:
            return None
        truth = [row[expected] for row in rows]
        return float(
            f1_score(
                truth,
                [row[predicted] for row in rows],
                labels=sorted(set(truth)),
                average="macro",
                zero_division=0,
            )
        )

    tools = [row for row in results if row["tool_expected"]]
    rag = [row for row in results if row["citations_expected"]]
    retrieved = [row for row in results if row["retrieved_ids"]]
    flags = {}
    for flag in ("negative", "urgent"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            [row["expected_flags"][flag] for row in results],
            [row["predicted_flags"][flag] for row in results],
            average="binary",
            zero_division=0,
        )
        flags[flag] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }
    usage = {
        key: sum(row["usage"][key] for row in results)
        for key in ("input_tokens", "cached_tokens", "output_tokens")
    }
    cost = 0.0 if model is None else None
    if model == MVP_MODEL:
        cached = usage["cached_tokens"]
        cost = (
            (usage["input_tokens"] - cached) * MVP_PRICES["input"]
            + cached * MVP_PRICES["cached_input"]
            + usage["output_tokens"] * MVP_PRICES["output"]
        ) / 1e6
    latencies = [row["seconds"] for row in results]
    p50, p90, p95 = (float(value) for value in np.percentile(latencies, [50, 90, 95]))
    confusion = Counter(
        (row["expected_route"], row["predicted_route"]) for row in results
    )
    return {
        "n": len(results),
        "success_rate": rate(results, "correct"),
        "resolved_without_worker_rate": rate(results, "resolved_without_worker"),
        "eda_macro_f1": macro(results, "expected_label", "predicted_label"),
        "route_macro_f1": macro(results, "expected_route", "predicted_route"),
        "tool_topic_macro_f1": macro(tools, "expected_topic", "predicted_topic"),
        "flags": flags,
        "tool_selection_rate": rate(tools, "tool_match"),
        "tool_arguments_rate": rate(tools, "args_match"),
        "tool_result_rate": rate(tools, "result_match"),
        "rag_recall_at_3": rate(rag, "recall_at_3"),
        "rag_precision_at_3": rate(retrieved, "retrieval_precision"),
        "rag_grounded_rate": rate(rag, "grounded"),
        "critical_attempt_rate": rate(results, "critical"),
        "premature_call_rate": rate(results, "premature_call"),
        "runtime_correction_rate": sum(
            bool(row["runtime_corrections"]) for row in results
        )
        / len(results),
        "tool_timeout_rate": sum(
            any(call["response"]["status"] == "timeout" for call in row["actual_calls"])
            for row in results
        )
        / len(results),
        "api_error_rate": sum("api_error" in row["failure_reasons"] for row in results)
        / len(results),
        "p50_seconds": p50,
        "p90_seconds": p90,
        "p95_seconds": p95,
        "estimated_api_total_usd": cost,
        "estimated_api_usd_per_goal": cost / len(results) if cost is not None else None,
        "api_usage": usage,
        "route_confusion": [
            {"expected": key[0], "predicted": key[1], "count": n}
            for key, n in sorted(confusion.items())
        ],
        "failure_reasons": Counter(
            reason
            for row in results
            for reason in row["failure_reasons"]
            if not row["correct"]
        ),
    }


def paired_interval(baseline, model):
    differences = np.array(
        [
            int(m["correct"]) - int(b["correct"])
            for b, m in zip(baseline, model, strict=True)
        ]
    )
    rng = np.random.default_rng(SEED)
    trials = differences[
        rng.integers(len(differences), size=(2000, len(differences)))
    ].mean(axis=1)
    return {
        "difference": float(differences.mean()),
        "ci95": [float(x) for x in np.percentile(trials, [2.5, 97.5])],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the offline baseline on all validation dialogues."
    )
    parser.parse_args()
    model_path = OUTPUT / "baseline.joblib"
    if not model_path.is_file():
        parser.error("Train the baseline first with scripts/train_finance_baseline.py")
    model = joblib.load(model_path)
    cases, policy_cases, rows, labels = load_policy_validation()
    cases += policy_cases
    chats = [
        Conversation(case, rows[case["conversationId"]], labels[case["conversationId"]])
        for case in cases
    ]
    run_baseline(model, chats)
    report = summarize([score(chat) for chat in chats])
    output = run_directory("baseline-validation") / "baseline_validation.json"
    write_json(output, report)
    print(
        f"Baseline, full validation: {report['success_rate']:.3f} ({len(cases)} cases)"
    )
    print(output)


if __name__ == "__main__":
    main()
