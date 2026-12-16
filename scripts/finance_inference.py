"""One shadow-mode request, with no simulator answers or evaluation labels."""

import hashlib
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import finance_runtime
import joblib
from finance_goals import DEADLINE, prepare_goal
from finance_io import OUTPUT, ROOT, read_key
from finance_runtime import (
    BANK_TOOLS,
    BOOK,
    VAL,
    Conversation,
    decision,
    render,
)

logger = logging.getLogger("uvicorn.error")


def baseline_path():
    return Path(os.getenv("FINANCE_BASELINE_PATH", OUTPUT / "baseline.joblib"))


def service_version(backend):
    files = [
        "finance_api",
        "finance_inference",
        "finance_goals",
        "finance_runtime",
        "train_finance_baseline",
        "finance_io",
        "agent_pipeline",
        "validate_finance_mvp",
    ]
    sources = [ROOT / "scripts" / f"{name}.py" for name in files]
    if backend != "baseline":
        sources.append(ROOT / "notebooks/finance_mvp_rag.ipynb")
    model = (
        baseline_path()
        if backend == "baseline"
        else OUTPUT / "mvp_runtime_profile.json"
    )
    return {
        "code_sha256": hashlib.sha256(
            b"".join(p.read_bytes() for p in sources)
        ).hexdigest(),
        "model_or_profile_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "kb_sha256": hashlib.sha256(
            (VAL / "knowledge_base.json").read_bytes()
        ).hexdigest(),
        "pid": os.getpid(),
    }


ACCOUNT = "demo-household-checking"
LEDGER = [
    {
        "id": f"oct-txn-{i}",
        "account_id": ACCOUNT,
        "date": date,
        "merchant": merchant,
        "category": category,
        "amount_minor": amount,
        "currency": "USD",
    }
    for i, (date, merchant, category, amount) in enumerate(
        [
            ("2026-10-01", "Tansy Books", "books", -1250),
            ("2026-10-03", "Tansy Books", "books", 500),
            ("2026-10-07", "Elmbridge Transit", "rail travel", -600),
            ("2026-10-15", "Tansy Books", "books", -2000),
        ],
        start=1,
    )
]


class DemoConversation(Conversation):
    """Keep the original classifier inputs separate from normalized tool arguments."""

    def __init__(self, message, history, previous_session, clarification):
        goal = prepare_goal(message, clarification)
        self.goal = goal
        self.classification_history = [*history, ("customer", message)]
        self.goal_turns = goal.turns
        if clarification:
            if len(goal.turns) > 1:
                self.classification_history.append(goal.turns[1])
            self.classification_history.append(("customer", clarification))
        turns = [*history, *goal.turns]
        focus = len(turns) - 1
        case = {
            "focus_turn": focus,
            "family": "demo",
            "expected_outcome": "",
            "fixture": {
                "authorized": True,
                "owned_account_id": ACCOUNT,
                "input_ledger": LEDGER,
                "previous_session": previous_session,
                "customer_answers": {},
            },
        }
        super().__init__(
            case,
            [(i, *turn) for i, turn in enumerate(turns)],
            {focus: {"action": "unscored"}},
        )
        self.request_offset = len(history)
        if clarification:
            self.pending_tool = goal.tool
        self.stage_seconds = {}

    def call_tool(self, route, arguments):
        if route in BANK_TOOLS and (
            not self.session.authorized
            or arguments.get("account_id") != self.session.account
        ):
            return {
                "tool": route,
                "response": {"status": "access_denied"},
                "retryable": False,
            }
        return super().call_tool(route, arguments)

    def transfer(self, reason, urgent=False):
        action = "handoff_priority" if urgent else "handoff"
        self.final = {
            "action": action,
            "text": render(action),
            "citations": [],
            "reason": reason,
        }


def classify(model, classification_history):
    labels, flags = finance_runtime.predict_labels(model, [classification_history])
    return int(labels[0]), bool(flags[0][0]), bool(flags[1][0])


def local_predict(model, chat):
    goal = chat.goal
    label, negative, urgent = classify(model, chat.classification_history)
    negative = negative or label == 0
    urgent = urgent or label == 1
    message = chat.goal_turns[0][1]
    # A requested accounting period is not by itself a deadline.
    deadline = bool(DEADLINE.search(message))
    if (
        goal.tool in BANK_TOOLS
        and label == 2
        and not negative
        and not deadline
        and "start_date" in goal.arguments
    ):
        urgent = False
    urgent = urgent or deadline
    if negative or (urgent and goal.tool != "search_kb"):
        chat.transfer(
            "negative" if negative else "outside_scope_or_no_evidence", urgent
        )
        return
    if goal.tool:
        route = "clarify" if goal.missing else goal.tool
        choice = decision(label, negative, urgent, route, goal.arguments, goal.missing)
    else:
        route = {
            2: "handoff",
            3: "silence",
            4: "verify_demo_profile",
            5: "record_details",
            6: "record_consent",
        }.get(label, "acknowledge")
        if label == 6 and message.lower().startswith(
            ("no", "i'd rather", "please don't", "let's skip")
        ):
            route = "record_decline"
        choice = decision(label, negative, urgent, route)
    chat.apply(choice)
    if chat.feedback:
        # No new customer input was received. Reuse the same flags for the retry.
        if chat.feedback["retryable"]:
            chat.feedback = None
            chat.apply(choice)
        if chat.feedback:
            chat.transfer(chat.feedback["response"]["status"], urgent)


class SingleTurnGraph:
    """Stop before the notebook's simulated customer replies to a question."""

    def __init__(self, graph):
        self.graph = graph

    def stream(self, *args, context, **kwargs):
        chat = context.dialogue
        if chat.pending_tool:
            chat.rag_query = chat.goal_turns[0][1]
            chat.bank_goal_text = chat.goal_turns[0][1]
        for update in self.graph.stream(
            *args, context=context, interrupt_before=["clarify"], **kwargs
        ):
            if update.get("validate", {}).get("phase") == "clarify":
                context.dialogue.apply(update["validate"]["action"])
            yield update


@contextmanager
def load_predictor(backend):
    if backend == "baseline":
        path = baseline_path()
        if not path.is_file():
            raise FileNotFoundError(
                "Run python scripts/train_finance_baseline.py first"
            )
        model = joblib.load(path)
        yield lambda chat: local_predict(model, chat)
        return
    if backend != "agent":
        raise ValueError("FINANCE_BACKEND must be baseline or agent")
    key = read_key()
    if not key:
        raise RuntimeError("The agent requires OPENAI_API_KEY")

    # Reuse the audited loader and hash checks, without running notebook experiments.
    from langsmith import tracing_context
    from validate_finance_mvp import load_notebook

    runtime = load_notebook()
    settings = runtime["active_profile"]()["settings"]
    graph = SingleTurnGraph(runtime["build_graph"]())
    model = runtime["create_model"](key)
    with tracing_context(enabled=False):
        services = (
            runtime["create_planner"](model, settings["fast_bank"]),
            runtime["RagIndex"].create(key, BOOK),
            *runtime["create_answer_tools"](model),
        )
    with ThreadPoolExecutor(max_workers=16) as io:
        yield lambda chat: runtime["run_dialogue"](
            graph, services, chat, io=io, **settings
        )


def predict(
    predictor,
    message,
    history,
    previous_session,
    clarification=None,
    *,
    request_id=None,
    started=None,
):
    begin = perf_counter()
    chat = DemoConversation(message, history, previous_session, clarification)
    urgent = bool(DEADLINE.search(message) or DEADLINE.search(clarification or ""))
    if chat.goal.reason:
        chat.transfer(chat.goal.reason, urgent)
    elif (
        chat.goal.arguments.get("account_id", chat.session.account)
        != chat.session.account
    ):
        chat.transfer("access_denied", urgent)
    else:
        predictor(chat)
    if chat.final["action"] == "handoff" and urgent:
        chat.transfer(chat.final.get("reason", "outside_scope_or_no_evidence"), True)
    if chat.final["action"] == "clarify" and clarification:
        chat.transfer("clarification_failed", urgent or chat.initial["urgent"])
    final = chat.final
    route = final["action"]
    missing = chat.initial["ask"] if route == "clarify" else []
    reason = final.get("reason")
    if route.startswith("handoff") and not reason:
        reason = "outside_scope_or_no_evidence"
    if (
        reason == "unconfirmed_result"
        and chat.feedback
        and chat.feedback["response"]["status"] == "empty"
    ):
        reason = "empty"
    logger.info(
        "request_id=%s queue_ms=%.2f stages_s=%s",
        request_id,
        1000 * (begin - (started or begin)),
        chat.stage_seconds,
    )
    return {
        "action": route,
        "text": chat.goal.question(missing) if missing else final["text"],
        "citations": final["citations"],
        "missing": missing,
        "reason": reason,
        "tools": [
            {"name": call["tool"], "status": call["response"]["status"]}
            for call in chat.session.calls
        ],
    }
