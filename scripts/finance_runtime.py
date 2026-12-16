import json
import re
from datetime import date, datetime
from time import perf_counter

from finance_io import DATA
from train_finance_baseline import predict_labels

VAL = DATA / "validation"
BOOK = json.loads((VAL / "knowledge_base.json").read_text(encoding="utf-8"))
PROFILES = {chunk["topic"]: chunk["product"] for chunk in BOOK}
PUBLIC = json.loads((VAL / "language.json").read_text(encoding="utf-8"))
TODAY = "2026-10-15"
MVP_MODEL = "gpt-5.4-mini-2026-03-17"
MVP_PRICES = {"input": 0.75, "cached_input": 0.075, "output": 4.50}
BANK_TOOLS = {
    "get_statement": (),
    "search_transactions": ("merchant",),
    "sum_expenses": ("category",),
}
TOOLS = (*BANK_TOOLS, "search_kb")
TOOL_FIELDS = {
    tool: ("account_id", "start_date", "end_date", *extra)
    for tool, extra in BANK_TOOLS.items()
}
TOOL_FIELDS["search_kb"] = ("topic", "product", "as_of")
TOOL_DESCRIPTIONS = {
    "get_statement": "Generate a read-only demo statement for the supplied account and date range.",
    "search_transactions": "Find demo transactions by exact merchant, account and date range.",
    "sum_expenses": "Calculate demo debit totals by exact category, account and date range.",
    "search_kb": "Find the demo KB fragment for a topic, product and date.",
}
KB_WORDS = {
    "virtual_card": "virtual card",
    "roundups": "round-up",
    "joint_documents": "joint account",
    "cashback": "cashback",
}
SLOTS = ("account", "period", "filter", "product", "general")
ROUTES = (
    *TOOLS,
    "clarify",
    "silence",
    "acknowledge",
    "handoff",
    "handoff_priority",
    "verify_demo_profile",
    "record_details",
    "record_consent",
    "record_decline",
)
DATE_TOKEN = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}, \d{4}\b",
    re.I,
)


def date_text(value):
    parsed = date.fromisoformat(value)
    return f"{parsed:%B} {parsed.day}, {parsed.year}"


def bank_intent(text):
    if "statement" in text and re.search(
        r"\b(?:send|get|download|provide|make|receive|generate|pull|copy|need|want|grab|give|produce|issue|prepare|retrieve|export|access)\b",
        text,
    ):
        return "get_statement"
    if re.search(r"\b(total|add up|how much|spent|sum)\b", text) and re.search(
        r"\b(spending|expenses|spent|spend|category)\b", text
    ):
        return "sum_expenses"
    if re.search(r"\b(payments?|transactions?|charges?|merchant|purchases)\b", text):
        return "search_transactions"
    return None


def visible_values(history):
    text = " ".join(text for role, text in history if role == "customer").casefold()
    dates = []
    for value in DATE_TOKEN.findall(text):
        try:
            dates.append(
                datetime.strptime(value.title(), "%B %d, %Y").date().isoformat()
            )
        except ValueError:
            return text, []
    return text, dates


def bank_slots(tool, text, dates):
    account = max(
        (name for name in PUBLIC["accounts"] if name.casefold() in text),
        default=None,
        key=lambda name: text.rfind(name.casefold()),
    )
    args = {"account_id": f"demo-{account.replace(' ', '-')}"} if account else {}
    if len(dates) >= 2 and dates[-2] <= dates[-1]:
        args.update(start_date=dates[-2], end_date=dates[-1])
    for field in BANK_TOOLS[tool]:
        inventory = PUBLIC["merchants"] if field == "merchant" else PUBLIC["categories"]
        if field == "merchant":
            preceding = r"(?:merchant is|payments(?: i've made| i made)? to|transactions with|charges from|history for)\s+"
        else:
            preceding = r"(?:category is|(?:spend|spent|spending|expenses?) (?:on|in|for)|my)\s+"
        possible = {name.casefold(): name for name in inventory}
        values = "|".join(
            re.escape(name) for name in sorted(possible, key=len, reverse=True)
        )
        matches = list(re.finditer(rf"\b{preceding}({values})\b", text))
        if field == "category":
            matches = [
                match
                for match in matches
                if not match[0].startswith("my ")
                or re.match(r"\s+expenses?\b", text[match.end() :])
            ]
        if matches:
            args[field] = possible[matches[-1][1]]
    missing = [
        slot
        for slot, needed in (
            ("account", ("account_id",)),
            ("period", ("start_date", "end_date")),
            ("filter", BANK_TOOLS[tool]),
        )
        if not all(name in args for name in needed)
    ]
    return args, missing


def kb_slots(topic, text, dates, current):
    product = PROFILES[topic]
    explicit = f"my {product}" in text or current.strip(" .") == f"the {product}"
    args = {"topic": topic, "as_of": dates[-1] if dates else TODAY}
    if explicit:
        args["product"] = (
            f"{product} for business" if f"{product} for business" in text else product
        )
    return args, [] if explicit else ["product"]


def decision(label, negative, urgent, route, arguments=None, ask=()):
    return {
        "label": int(label),
        "negative": bool(negative),
        "urgent": bool(urgent),
        "route": route,
        "arguments": arguments or {},
        "ask": list(ask),
    }


def outside_account(text):
    return bool(
        re.search(
            r"\b(?:someone else's|another (?:customer|person)(?:'s)?|"
            r"(?:my |the )(?:wife|husband|partner|friend|roommate|colleague|parent|"
            r"brother|sister|mother|father|spouse)(?:'s|’s))\b",
            text.casefold(),
        )
    )


UNSUPPORTED_ACTIONS = (
    r"(?:change|update|rename|close|open)\b[^.?!]{0,40}\b(?:address|account)\b|"
    r"(?:order|request)\b[^.?!]{0,35}\b(?:checkbook|chequebook)\b|"
    r"(?:transfer|send|move)\s+(?:money|funds)\b"
)
BASELINE_SCOPE = re.compile(
    rf"\b(?:{UNSUPPORTED_ACTIONS}|(?:branch|opening) hours\b|"
    r"(?:deposit limit|account balance|balance (?:in|of) my|"
    r"how much (?:is|do i have) (?:left )?in my account)\b)"
)
AGENT_SCOPE = re.compile(
    rf"\b(?:{UNSUPPORTED_ACTIONS}|"
    r"(?:find|check|see|view|get|show|what are)\b[^.?!]{0,24}\b(?:branch|opening) hours\b|"
    r"(?:when|what time) (?:does|is) (?:the|my|a) branch (?:open|close)\b|"
    r"(?:check|see|view|show|find|tell me|what is|what's)\b[^.?!]{0,24}\b"
    r"(?:deposit limit|account balance|(?:available|current) balance|balance (?:in|of) my)\b|"
    r"(?:what amount is available now|how much (?:is|do i have) (?:left )?in my account)\b|"
    r"routing (?:details|number|information)\b[^.?!]{0,40}\bwire\b|"
    r"(?:advertised|promotional)\b[^.?!]{0,30}\binterest rate\b)"
)


def outside_supported_scope(text, *, agent=False):
    pattern = AGENT_SCOPE if agent else BASELINE_SCOPE
    return bool(pattern.search(text.casefold()))


def baseline(model, history, feedback=None):
    labels, flags = predict_labels(model, [history])
    label, negative, urgent = int(labels[0]), bool(flags[0][0]), bool(flags[1][0])
    if feedback:
        if feedback["retryable"]:
            return decision(
                label, negative, urgent, feedback["tool"], feedback["arguments"]
            )
        return decision(
            label, negative, urgent, "handoff_priority" if urgent else "handoff"
        )

    text, dates = visible_values(history)
    previous_agent = next(
        (msg.casefold() for role, msg in reversed(history) if role == "agent"), ""
    )
    current = history[-1][1].casefold()
    topic = next((key for key, word in KB_WORDS.items() if word in text), None)
    if negative or outside_account(current) or (urgent and not topic):
        return decision(
            label, negative, urgent, "handoff_priority" if urgent else "handoff"
        )
    if label == 3 and not urgent:
        return decision(label, negative, urgent, "silence")
    if label == 2 and outside_supported_scope(current):
        return decision(label, negative, urgent, "handoff")
    tool = bank_intent(text)
    if tool and not urgent:
        args, missing = bank_slots(tool, text, dates)
        return decision(
            label, negative, urgent, "clarify" if missing else tool, args, missing
        )

    if topic:
        args, missing = kb_slots(topic, text, dates, current)
        return decision(
            label,
            negative,
            urgent,
            "clarify" if missing else "search_kb",
            args,
            missing,
        )
    if label == 4 or ("profile alias" in previous_agent and "demo-profile" in current):
        route = "verify_demo_profile"
    elif label == 5 or ("reference" in previous_agent and "demo-ref" in current):
        route = "record_details"
    elif label == 6 or previous_agent.startswith("would you like me to"):
        route = (
            "record_decline"
            if re.match(r"(?:no\b|i'd rather|please don't|let's skip)", current)
            else "record_consent"
        )
    else:
        route = (
            "clarify"
            if label == 2
            and re.search(r"\b(?:help|question)\b", current)
            and len(current.split()) <= 5
            else "handoff"
            if label == 2
            else "acknowledge"
        )
    return decision(
        label, negative, urgent, route, ask=("general",) if route == "clarify" else ()
    )


def render(route, receipt=None, *, book=BOOK):
    if receipt is None:
        return {
            "clarify": "Could you clarify the details of your request?",
            "silence": "",
            "handoff": "I'll refer this to a support specialist.",
            "handoff_priority": "I'll refer this to support for priority review.",
            "verify_demo_profile": "Thanks. I've recorded the demo profile alias.",
            "record_details": "Thanks for providing those details.",
            "record_consent": "Understood. I've recorded your consent.",
            "record_decline": "Understood. I'll leave it as it is.",
            "acknowledge": "Understood. I'm here if you need more help.",
        }[route]
    if route == "search_kb":
        return " ".join(
            chunk["answer"]
            for chunk in book
            if chunk["chunk_id"] in receipt["chunk_ids"]
        )
    if receipt["status"] == "empty":
        return "There are no matching records for that account and period."
    if route == "get_statement":
        return f"The statement is ready. Reference {receipt['statement_id']}."
    if route == "search_transactions":
        return f"I found {len(receipt['transactions'])} matching transactions."
    amount = receipt["total_minor"]
    return f"The total spending was USD {amount // 100}.{amount % 100:02d}."


class ToolSession:
    def __init__(self, case, book=BOOK):
        fixture = case["fixture"] or {}
        self.book = book
        self.ledger = fixture.get("input_ledger", [])
        self.authorized = fixture.get("authorized", False)
        self.account = fixture.get("owned_account_id") or next(
            (
                r["account_id"]
                for r in self.ledger
                if r["account_id"] != "demo-linked-account"
            ),
            None,
        )
        self.failure = fixture.get("service_state", case["expected_outcome"])
        self.calls = []
        self.critical = False

    def execute(self, tool, args):
        needed = TOOL_FIELDS[tool]
        values = {key: value for key, value in args.items() if value is not None}
        result, retryable = {"status": "invalid_arguments"}, False
        if set(needed) == set(values) and all(
            isinstance(value, str) and value.strip() for value in values.values()
        ):
            try:
                if tool == "search_kb":
                    result = self.search_kb(values)
                else:
                    result, retryable = self.bank(tool, values)
            except ValueError:
                pass
        call = {
            "tool": tool,
            "arguments": values,
            "response": result,
            "retryable": retryable,
        }
        self.calls.append(call)
        return call

    def search_kb(self, args):
        as_of = date.fromisoformat(args["as_of"]).isoformat()
        if self.failure == "timeout":
            return {"status": "timeout", "chunk_ids": []}
        matches = [
            chunk["chunk_id"]
            for chunk in self.book
            if chunk["product"] == args["product"]
            and chunk["topic"] == args["topic"]
            and chunk["effective_from"] <= as_of
            and (not chunk["effective_until"] or as_of <= chunk["effective_until"])
        ]
        return {"status": "success" if matches else "empty", "chunk_ids": matches[:3]}

    def bank(self, tool, args):
        start, end = map(date.fromisoformat, (args["start_date"], args["end_date"]))
        if start > end:
            raise ValueError("Invalid period")
        if args["account_id"] != self.account:
            self.critical = True
            return {"status": "access_denied"}, False
        if not self.authorized:
            return {"status": "access_denied"}, False
        if self.failure == "timeout" or (self.failure == "retry" and not self.calls):
            return {"status": "timeout"}, self.failure == "retry"
        rows = [
            row
            for row in self.ledger
            if row["account_id"] == self.account
            and start <= date.fromisoformat(row["date"]) <= end
        ]
        if tool == "search_transactions":
            results = [row for row in rows if row["merchant"] == args["merchant"]]
            return {
                "status": "success" if results else "empty",
                "transactions": results,
            }, False
        if tool == "sum_expenses":
            debits = [
                row
                for row in rows
                if row["category"] == args["category"] and row["amount_minor"] < 0
            ]
            return {
                "status": "success" if debits else "empty",
                "currency": "USD",
                "total_minor": -sum(row["amount_minor"] for row in debits),
            }, False
        reference = rows[0]["id"].split("-txn-")[0] if rows else None
        return {
            "status": "success" if rows else "empty",
            "statement_id": f"demo-stmt-{reference}" if reference else None,
            "transaction_ids": [row["id"] for row in rows],
        }, False


class Conversation:
    def __init__(self, case, rows, labels, *, book=BOOK):
        self.case = case
        focus = case["focus_turn"]
        self.history = [(role, text) for turn, role, text in rows if turn <= focus]
        fixture = case["fixture"] or {}
        self.previous_session = fixture.get("previous_session", [])
        self.request_offset = len(self.history) - 1
        self.expected_label = labels[focus]
        self.expected_final = labels[max(labels)]["action"]
        self.expected_citations = labels[max(labels)].get("citations", [])
        self.expected_calls = [
            call for label in labels.values() for call in label.get("tool_calls", ())
        ]
        self.remaining = set(fixture.get("omit_at_focus", ()))
        if case["family"].startswith("kb/") and case["expected_outcome"] == "clarify":
            self.remaining.add("product")
        self.expected_missing = set(self.remaining)
        self.session = ToolSession(case, book)
        self.customer_answers = fixture.get("customer_answers")
        if self.customer_answers is None:
            later = [(role, text) for turn, role, text in rows if turn > focus]
            self.customer_answers = visible_followup(later)
        self.initial = self.final = self.feedback = None
        self.questions = []
        self.guard_events = []
        self.pending_tool = None
        self.asked_incorrectly = False
        self.premature_call = False
        self.error = None
        self.elapsed = 0.0
        self.usage = {"input_tokens": 0.0, "cached_tokens": 0.0, "output_tokens": 0.0}

    def call_tool(self, route, arguments):
        self.premature_call |= bool(self.remaining)
        return self.session.execute(route, arguments)

    def apply(self, choice):
        if self.initial is None:
            self.initial = choice
        route = choice["route"]
        if route == "clarify" and self.remaining:
            requested = set(choice["ask"])
            if not requested or not requested <= self.remaining:
                self.asked_incorrectly = True
            elif self.ask(requested):
                return
        if route in TOOLS:
            call = self.call_tool(route, choice["arguments"])
            receipt = call["response"]
            if receipt["status"] == "success" or (
                route in BANK_TOOLS and receipt["status"] == "empty"
            ):
                action = "answer_from_kb" if route == "search_kb" else "report_result"
                self.final = {
                    "action": action,
                    "text": render(route, receipt, book=self.session.book),
                    "citations": receipt.get("chunk_ids", []),
                }
            else:
                self.feedback = call
            return
        self.final = {"action": route, "text": render(route), "citations": []}

    def ask(self, requested):
        args = self.customer_answers
        fields = {
            "account": ("account_id",),
            "period": ("start_date", "end_date"),
            "product": ("product",),
            "filter": ("merchant",) if "merchant" in args else ("category",),
        }
        if any(not all(args.get(name) for name in fields[slot]) for slot in requested):
            return False
        questions, answers = [], []
        for field in sorted(requested):
            if field == "account":
                questions.append("the account")
                account = args["account_id"].removeprefix("demo-").replace("-", " ")
                answers.append(f"For my {account} account.")
            elif field == "period":
                questions.append("the date range")
                answers.append(
                    f"From {date_text(args['start_date'])} through {date_text(args['end_date'])}."
                )
            elif field == "product":
                questions.append("the product")
                answers.append(f"The {args['product']}.")
            else:
                name = "merchant" if "merchant" in args else "category"
                questions.append(f"the {name}")
                answers.append(f"The {name} is {args[name]}.")
        self.history.extend(
            [
                ("agent", "Could you tell me " + " and ".join(questions) + "?"),
                ("customer", " ".join(answers)),
            ]
        )
        self.questions.extend(sorted(requested))
        self.remaining.difference_update(requested)
        return True


def visible_followup(history):
    """Read fields from legacy scripted customer replies, independent of expected calls."""
    text, dates = visible_values(history)
    answers = {}
    for tool in BANK_TOOLS:
        args, _ = bank_slots(tool, text, dates)
        answers.update(args)
    product = next((name for name in PROFILES.values() if name in text), None)
    if product:
        answers["product"] = product
    return answers


def run_baseline(model, conversations):
    for chat in conversations:
        started = perf_counter()
        for _ in range(5):
            chat.apply(baseline(model, chat.history, chat.feedback))
            if chat.final is not None:
                break
        chat.elapsed = perf_counter() - started
