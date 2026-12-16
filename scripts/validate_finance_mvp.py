"""Audit the active notebook profile across synthetic goals and MultiDoGO turns."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from time import perf_counter

import joblib
from build_mvp_test import goal
from evaluate_finance_models import (
    load_multidogo,
    load_policy_validation,
    select_policy_test,
)
from finance_io import OUTPUT, ROOT, run_directory, write_json
from finance_runtime import BOOK, Conversation, baseline
from mvp_evaluation import (
    audit_report,
    clustered_gain,
    file_hash,
    load_audit,
    load_closed,
    make_episode,
    score_episode,
    summarize_closed,
    write_rows,
)
from sklearn.metrics import f1_score

NOTEBOOK = ROOT / "notebooks/finance_mvp_rag.ipynb"
WORKERS = 6


def load_notebook():
    scope = {"__name__": "__main__"}
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if cell["id"] == "finance-mvp-10":
            source, dispatch, _ = source.partition(
                'mode = os.environ.get("FINANCE_EVAL_MODE"'
            )
            if not dispatch:
                raise ValueError(
                    "The audit could not isolate the notebook entry point."
                )
        exec(compile(source, str(NOTEBOOK), "exec"), scope)
    return scope


def regression_goals():
    cases, policy_cases, turns, labels = load_policy_validation()
    sources = {chunk["chunk_id"]: chunk["answer"] for chunk in BOOK}
    goals = []
    for index, case in enumerate(select_policy_test(cases, policy_cases), 1):
        identifier = case["conversationId"]
        world = case["fixture"] or {}
        chat = Conversation(case, turns[identifier], labels[identifier])
        expected = chat.expected_label
        citations = chat.expected_citations
        calls = chat.expected_calls
        action = chat.expected_final
        topic = case["topic"] if calls else None
        row = goal(
            case["family"],
            index,
            chat.history,
            action,
            label=expected["eda_label_id"],
            negative=expected["negative"],
            urgent=expected["urgent"],
            topic=topic,
            calls=calls,
            citations=citations,
            response_text=(
                ""
                if action == "silence"
                else sources[citations[0]]
                if len(citations) == 1
                else None
            ),
            eligible=action in {"answer_from_kb", "report_result"},
            world={
                **world,
                "service_state": chat.session.failure,
                "customer_answers": chat.customer_answers,
                "omit_at_focus": sorted(chat.expected_missing),
                "allow_evidence_check": (
                    not citations
                    and len(calls) == 1
                    and calls[0]["tool"] == "search_kb"
                    and calls[0]["response"]["status"] == "empty"
                ),
            },
        )
        row["id"] = identifier
        row["gold"]["initial_route"] = expected["route"]
        goals.append(row)
    return goals, BOOK


def eda_boundary_goals():
    service = (
        ("change_address", "Please update the mailing address for my bank account."),
        (
            "change_address",
            "My old statement has the previous address. Please change where mail gets sent.",
        ),
        ("lost_card", "My bank card was stolen. Can you block it?"),
        ("balance", "Can you check the available balance in my checking account?"),
        (
            "balance",
            "The balance on my last statement looks old. What amount is available now?",
        ),
        ("dispute", "Please dispute the duplicate charge on my statement."),
        (
            "dispute",
            "The last statement shows a charge I never made. Can you open a dispute?",
        ),
        ("transfer", "Move money from my checking account to savings."),
        ("transfer", "Which routing details do I need to receive a wire?"),
        ("block_card", "Can you freeze the physical card I left in the taxi?"),
        ("replace_card", "Order another card for me. This one is damaged."),
        ("close_account", "Close my checking account and send me a confirmation."),
        ("check_order", "Can you order a new checkbook for my bank account?"),
        ("rates", "Is the advertised promotional interest rate still available?"),
        ("loans", "Can you help me apply for a personal loan?"),
        (
            "complex",
            "I want to change the terms of my bank account and cancel the fee.",
        ),
    )
    turns = (
        ("courtesy", "Your statement is ready.", "Thanks, that was all.", 3, "silence"),
        (
            "courtesy",
            "I have sent the requested details.",
            "Okay, thank you.",
            3,
            "silence",
        ),
        (
            "consent",
            "Would you like me to review this item next?",
            "Yes, please.",
            6,
            "record_consent",
        ),
        (
            "factual",
            "Have you already looked at the receipt?",
            "Yes, I have.",
            7,
            "acknowledge",
        ),
        (
            "decline",
            "Would you like me to check another item?",
            "No, let's skip that.",
            6,
            "record_decline",
        ),
        (
            "factual",
            "Did the duplicate item already disappear?",
            "No, it has not.",
            7,
            "acknowledge",
        ),
        (
            "details",
            "What reference is printed on the envelope?",
            "It shows DEMO-VIOLET.",
            5,
            "record_details",
        ),
        (
            "details",
            "What reference did you put in the message?",
            "I put DEMO-WILLOW.",
            5,
            "record_details",
        ),
        (
            "verification",
            "For this demo, what is the alias on your profile?",
            "The alias is DEMO-JUNIPER.",
            4,
            "verify_demo_profile",
        ),
        (
            "verification",
            "Please give the demo profile alias to identify your profile.",
            "DEMO-SILVER is my alias.",
            4,
            "verify_demo_profile",
        ),
    )
    goals = []
    for family, request in service:
        goals.append(
            goal(
                f"eda_boundary/{family}",
                len(goals) + 1,
                [("customer", request)],
                "handoff",
            )
        )
    for family, previous, request, label, action in turns:
        goals.append(
            goal(
                f"eda_boundary/{family}",
                len(goals) + 1,
                [("agent", previous), ("customer", request)],
                action,
                label=label,
                response_text="" if action == "silence" else None,
            )
        )
    for case in goals:
        case["id"] = case["id"].replace("mvp-", "eda-boundary-")
    return goals, BOOK


def tally(rows, key, *, paired=False):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return {
        str(group): {
            "n": len(items),
            "mvp_correct": sum(row["mvp"]["correct"] for row in items),
            **(
                {"baseline_correct": sum(row["baseline"]["correct"] for row in items)}
                if paired
                else {}
            ),
        }
        for group, items in sorted(groups.items(), key=lambda pair: str(pair[0]))
    }


def rag_diagnostics(results, system):
    rows = [pair[system] for pair in results]
    answerable = [row for row in rows if row["expected_citations"]]
    relevant = sum(
        len(set(row["ranked"]) & set(row["expected_citations"])) for row in answerable
    )
    ranked = sum(len(row["ranked"]) for row in answerable)
    top1_hits = sum(
        bool(set(row["ranked"][:1]) & set(row["expected_citations"]))
        for row in answerable
    )
    top3_hits = sum(
        bool(set(row["ranked"]) & set(row["expected_citations"])) for row in answerable
    )
    admitted = sum(len(row["passed_sources"]) for row in rows)
    admitted_relevant = sum(
        len(set(row["passed_sources"]) & set(row["expected_citations"])) for row in rows
    )
    return {
        "answerable": len(answerable),
        "top1_hits": top1_hits,
        "top3_hits": top3_hits,
        "recall_at_3": top3_hits / len(answerable) if answerable else None,
        "precision_at_1": top1_hits / len(answerable) if answerable else None,
        "precision_at_3_fixed_slots": relevant / (3 * len(answerable))
        if answerable
        else None,
        "precision_among_ranked_candidates": relevant / ranked if ranked else None,
        "ranked_candidates": ranked,
        "admitted": admitted,
        "admitted_relevant": admitted_relevant,
        "admitted_precision": admitted_relevant / admitted if admitted else None,
        "grounded_answers": sum(row["grounded"] for row in answerable),
        "ungrounded_answers": sum(
            row["final"].get("action") == "answer_from_kb" and not row["grounded"]
            for row in rows
        ),
    }


def add_audit_metrics(report, results):
    actual = [pair["mvp"]["final"].get("action", "no_decision") for pair in results]
    expected = [pair["expected_actions"][0] for pair in results]
    report["final_route_macro_f1"] = float(
        f1_score(
            expected,
            actual,
            labels=sorted(set(expected)),
            average="macro",
            zero_division=0,
        )
    )
    report["rag_diagnostics"] = {
        system: rag_diagnostics(results, system) for system in ("baseline", "mvp")
    }
    for group, stats in report["by_label"].items():
        rows = [pair for pair in results if str(pair["mvp"]["expected_label"]) == group]
        stats["mvp_label_correct"] = sum(
            pair["mvp"]["label"] == int(group) for pair in rows
        )
        stats["baseline_label_correct"] = sum(
            pair["baseline"]["label"] == int(group) for pair in rows
        )
    rag = report["rag_diagnostics"]["mvp"]
    report["gates"]["rag_passed_precision_at_least_70pct"] = (
        rag["admitted_precision"] >= 0.70 if rag["admitted"] else None
    )
    report["gates"]["rag_ranked_recall_at_least_70pct"] = (
        rag["recall_at_3"] >= 0.70 if rag["answerable"] else None
    )
    report["gates"]["rag_ranked_candidate_precision_at_least_70pct"] = (
        rag["precision_among_ranked_candidates"] >= 0.70
        if rag["ranked_candidates"]
        else None
    )
    for flag in ("negative", "urgent"):
        if not report["mvp"]["flags"][flag]["support"]:
            report["gates"][f"{flag}_recall_at_least_85pct"] = None
    if not report["mvp"]["topic_n"]:
        report["gates"]["topic_macro_f1_at_least_70pct"] = None


def json_metrics(value):
    """Convert unmeasurable numeric aggregates to JSON null."""
    if isinstance(value, dict):
        return {key: json_metrics(item) for key, item in value.items()}
    if isinstance(value, float) and value != value:
        return None
    return value


def evaluate_goals(scope, model, profile, cases, book):
    base_chats = [make_episode(case, book) for case in cases]
    agent_chats = [make_episode(case, book) for case in cases]
    scope["run_baseline"](model, base_chats)
    graph = scope["run_graph_agent"](
        agent_chats, book=book, workers=WORKERS, **profile["settings"]
    )
    results = []
    for case, base, agent in zip(cases, base_chats, agent_chats, strict=True):
        base_row, agent_row = (score_episode(case, chat) for chat in (base, agent))
        results.append(
            {
                "id": case["id"],
                "family": case["family"],
                "expected_actions": case["gold"]["actions"],
                "expected_calls": case["gold"]["calls"],
                "baseline": base_row,
                "mvp": agent_row,
            }
        )
    return results, summarize_goal_results(scope, results, graph)


def summarize_goal_results(scope, results, graph):
    base = [pair["baseline"] for pair in results]
    agent = [pair["mvp"] for pair in results]
    metrics = summarize_closed(
        agent, use_api=True, embedding_usd_per_million=scope["EMBEDDING_PRICE"]
    )
    metrics["api_cost_usd_estimate"] += (
        graph["index_embedding_tokens"] * scope["EMBEDDING_PRICE"] / 1e6
    )
    if metrics["automatic"]:
        metrics["cost_per_automated_goal_usd_estimate"] = (
            metrics["api_cost_usd_estimate"] / metrics["automatic"]
        )
    tool_groups = {
        tool: [
            row
            for row in results
            if any(call["tool"] == tool for call in row["expected_calls"])
        ]
        for tool in (
            "search_kb",
            "get_statement",
            "search_transactions",
            "sum_expenses",
        )
    }
    report = {
        "baseline": summarize_closed(base),
        "mvp": metrics,
        "gates": scope["gates_for"](metrics),
        "delta": clustered_gain(base, agent),
        "by_family": tally(results, lambda row: row["family"], paired=True),
        "by_label": tally(
            results, lambda row: row["mvp"]["expected_label"], paired=True
        ),
        "by_expected_action": tally(
            results, lambda row: row["expected_actions"][0], paired=True
        ),
        "by_expected_tool": {
            tool: {
                "n": len(rows),
                "correct": sum(row["mvp"]["correct"] for row in rows),
                "trace_match": sum(row["mvp"]["checks"]["path"] for row in rows),
            }
            for tool, rows in tool_groups.items()
        },
        "route_confusion": dict(
            Counter(
                f"{row['expected_actions'][0]} -> {row['mvp']['final'].get('action', 'no_decision')}"
                for row in results
            )
        ),
        "graph": graph,
    }
    add_audit_metrics(report, results)
    return json_metrics(report)


def turn_result(scope, model, planner, profile, example, io):
    history = example["history"]
    start = perf_counter()
    base = baseline(model, history)
    baseline_seconds = perf_counter() - start
    settings = profile["settings"]
    chat = scope["DevTurn"](history, settings["variant"])
    chat.fast_bank = settings["fast_bank"]
    chat.contextual_rag = settings["contextual_rag"]
    chat.urgency_guide = settings["urgency_guide"]
    chat.budget = scope["EpisodeBudget"](io)
    start = perf_counter()
    with scope["tracing_context"](enabled=False):
        proposal = scope["propose_action"](chat, planner)
        action = scope["checked_action"](chat, proposal) if proposal else {}
    return {
        "id": example["id"],
        "turn": example["turn"],
        "label": example["label"],
        "sample": example.get("sample", "dev"),
        "baseline": {
            "label": base["label"],
            "route": base["route"],
            "seconds": baseline_seconds,
            "error": None,
        },
        "mvp": {
            "label": action.get("label", -1),
            "route": action.get("route", "no_decision"),
            "negative": action.get("negative", False),
            "urgent": action.get("urgent", False),
            "seconds": perf_counter() - start,
            "error": chat.error or chat.graph_protocol_error,
        },
    }


def evaluate_turns(scope, model, profile, examples, *, blind=False):
    planner = scope["create_planner"](
        scope["create_model"](scope["require_api_key"]()),
        profile["settings"]["fast_bank"],
    )
    with (
        ThreadPoolExecutor(max_workers=WORKERS * 2) as io,
        ThreadPoolExecutor(max_workers=WORKERS) as pool,
    ):
        results = list(
            pool.map(
                lambda example: turn_result(
                    scope, model, planner, profile, example, io
                ),
                examples,
            )
        )
    report = (
        audit_report(results)
        if blind
        else {
            system: scope["summarize_dev"](results, system)
            for system in ("baseline", "mvp")
        }
    )
    report["p50_seconds"] = median(row["mvp"]["seconds"] for row in results)
    report["label_confusion"] = dict(
        Counter(f"{row['label']} -> {row['mvp']['label']}" for row in results)
    )
    return results, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("synthetic", "multidogo", "targeted"))
    args = parser.parse_args()
    scope = load_notebook()
    profile = scope["active_profile"]()
    model = joblib.load(OUTPUT / "baseline.joblib")
    out = run_directory(f"verification-{args.panel}")
    manifest = scope["profile_manifest"](
        f"product_audit_{args.panel}", profile, WORKERS
    )
    manifest["audit_runner_sha256"] = file_hash(
        ROOT / "scripts/validate_finance_mvp.py"
    )
    write_json(out / "manifest.json", manifest)
    if args.panel != "multidogo":
        if args.panel == "synthetic":
            panels = {
                "benchmark": load_closed(),
                "coverage": regression_goals(),
                "eda_boundary": eda_boundary_goals(),
            }
        else:
            closed, book = load_closed()
            by_id = {row["id"]: row for row in closed}
            repeat = [by_id[key] for key in scope["RISK_IDS"]] * 3
            panels = {
                "rag_regression": scope["load_split"]("closed"),
                "risk_repeats": (repeat, book),
            }
        for panel, (cases, book) in panels.items():
            print(f"{panel}: {len(cases)} conversations", flush=True)
            write_rows(out / f"{panel}-fixtures.jsonl", cases)
            report_cases, report = evaluate_goals(scope, model, profile, cases, book)
            write_rows(out / f"{panel}-cases.jsonl", report_cases)
            write_json(out / f"{panel}-report.json", report)
            print(f"{panel}: {report['mvp']['correct']}/{len(cases)}", flush=True)
    else:
        panels = {
            **load_multidogo("dev"),
            **load_multidogo("test"),
            "blind_audit": load_audit(),
        }
        for panel, examples in panels.items():
            print(f"{panel}: {len(examples)} turns", flush=True)
            report_cases, report = evaluate_turns(
                scope, model, profile, examples, blind=panel == "blind_audit"
            )
            write_rows(out / f"{panel}-cases.jsonl", report_cases)
            write_json(out / f"{panel}-report.json", report)
            print(f"{panel}: macro-F1 {report['mvp']['macro_f1']:.3f}", flush=True)
    print(f"Reports: {out}", flush=True)


if __name__ == "__main__":
    main()
