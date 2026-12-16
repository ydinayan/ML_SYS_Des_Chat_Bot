"""Parse a single HTTP goal without executing reads or consulting earlier goals."""

import re
from dataclasses import dataclass, field
from datetime import date, datetime

from finance_runtime import (
    BANK_TOOLS,
    KB_WORDS,
    PROFILES,
    PUBLIC,
    TODAY,
    bank_intent,
    bank_slots,
    date_text,
    outside_account,
    outside_supported_scope,
)

MONTHS = "|".join(date(2026, m, 1).strftime("%B") for m in range(1, 13))
DATE = re.compile(
    rf"\b(?:\d{{4}}-\d{{1,2}}-\d{{1,2}}|(?:{MONTHS}) \d{{1,2}},? \d{{4}})\b", re.I
)
BAD_DATE = re.compile(
    rf"\b(?:\d{{1,4}}[-/]\d{{1,2}}(?:[-/]\d{{1,4}})?|(?:{MONTHS}) \d+|\d{{1,2}}\.\d{{1,2}}\.\d{{4}}|yesterday|last (?:week|month|year))\b",
    re.I,
)
CANCEL = re.compile(
    r"\b(?:cancel|never mind|nevermind|stop|do not|don['’]t|no longer|not interested|forget it)\b",
    re.I,
)
DEADLINE = re.compile(
    r"\b(?:urgent(?:ly)?|immediately|asap|as soon as possible|deadline|(?:before|by) (?:noon|tomorrow|today|\d)|right now|prioriti[sz]e)\b",
    re.I,
)
FACTS = {
    "virtual_card": r"\b(where|view|see|locate|find|display|access)\b",
    "cashback": r"\b(when|how long|what day|which day|how soon|timing)\b",
    "roundups": r"\b(when|how long|how often|what day|which day|how soon)\b",
    "joint_documents": r"\b(confirmation|letter|document)\b",
}
CATALOG = {"merchant": PUBLIC["merchants"], "category": PUBLIC["categories"]}
FIELDS = {
    "account": "account",
    "period": "date range",
    "product": "product",
    "general": "request",
}


def names(text, catalog):
    return [
        v for v in catalog if re.search(rf"(?<!\w){re.escape(v)}(?!\w)", text, re.I)
    ]


def normalize_dates(text):
    dates = []

    def convert(match):
        value = match[0]
        day = (
            date.fromisoformat(value)
            if value[0].isdigit()
            else datetime.strptime(value.replace(",", "").title(), "%B %d %Y").date()
        )
        dates.append(day.isoformat())
        return date_text(day.isoformat())

    if BAD_DATE.search(DATE.sub(" ", text)):
        raise ValueError("unrecognized date")
    return DATE.sub(convert, text), dates


@dataclass
class Goal:
    turns: list
    tool: str | None = None
    topic: str | None = None
    arguments: dict = field(default_factory=dict)
    missing: list = field(default_factory=list)
    reason: str | None = None

    def question(self, missing):
        fields = {
            **FIELDS,
            "filter": "merchant"
            if self.tool == "search_transactions"
            else "expense category",
        }
        if missing == ["filter"]:
            return f"Which {fields['filter']} should I use?"
        return (
            "Could you specify the "
            + " and ".join(fields[key] for key in missing)
            + "?"
        )

    def reject(self, reason):
        self.reason = reason
        return self


def parse_turn(message):
    goal = Goal([("customer", message)])
    try:
        normalized, dates = normalize_dates(message)
    except ValueError:
        return goal.reject("invalid_date")
    goal.turns = [("customer", normalized)]
    text = normalized.casefold()
    if outside_account(text):
        return goal.reject("third_party")
    if CANCEL.search(text):
        return goal.reject("cancelled")
    if outside_supported_scope(text, agent=True):
        return goal.reject("unsupported_request")
    goal.tool = bank_intent(text)
    goal.topic = next((k for k, word in KB_WORDS.items() if word in text), None)
    if len(dates) > 2 or (len(dates) == 2 and dates[0] > dates[1]):
        return goal.reject("invalid_date")
    if len(names(text, PUBLIC["accounts"])) > 1:
        return goal.reject("conflicting_accounts")
    if goal.tool:
        if goal.tool == "get_statement" and re.search(
            r"\b(?:also|and|then)\b.*\b(?:payments|spent|spend|expenses|transactions)\b",
            text,
        ):
            return goal.reject("multiple_actions")
        for key in BANK_TOOLS[goal.tool]:
            if len(names(text, CATALOG[key])) > 1:
                return goal.reject("multiple_filters")
        goal.arguments, goal.missing = bank_slots(goal.tool, text, dates)
    elif goal.topic:
        if len(dates) > 1:
            return goal.reject("invalid_date")
        if not re.search(FACTS[goal.topic], text) or re.search(
            r"\b(rate|percentage|fee|cost|price|limit)\b", text
        ):
            return goal.reject("unsupported_fact")
        goal.tool = "search_kb"
        products = names(text, PROFILES.values())
        goal.arguments = {"topic": goal.topic, "as_of": dates[0] if dates else TODAY}
        if not products:
            goal.missing = ["product"]
        elif products != [PROFILES[goal.topic]] or "for business" in text:
            return goal.reject("unsupported_product")
        else:
            goal.arguments["product"] = products[0]
    return goal


def prepare_goal(message, clarification):
    goal = parse_turn(message)
    if not clarification or goal.reason:
        return goal
    answer = clarification.strip(" \t\r\n.,!?").casefold()
    if (
        not goal.missing
        or CANCEL.search(answer)
        or outside_account(answer)
        or outside_supported_scope(answer, agent=True)
        or bank_intent(re.sub(r"\bmerchant is\b", "", answer))
        or re.search(
            r"\b(instead|actually|rather|not|no|forget|change|statement|also)\b", answer
        )
    ):
        return goal.reject("clarification_failed")
    try:
        normalized, dates = normalize_dates(clarification)
    except ValueError:
        return goal.reject("clarification_failed")
    if goal.tool == "search_kb":
        product = PROFILES[goal.topic]
        if answer not in {product, "the " + product, "my " + product}:
            return goal.reject("clarification_failed")
        normalized = f"The {product}."
        goal.arguments["product"] = product
    else:
        if len(names(answer, PUBLIC["accounts"])) > 1 or len(dates) > 2:
            return goal.reject("clarification_failed")
        if any(word in answer for word in KB_WORDS.values()):
            return goal.reject("clarification_failed")
        for key in BANK_TOOLS[goal.tool]:
            matches = names(answer, CATALOG[key])
            if len(matches) > 1:
                return goal.reject("clarification_failed")
            if (
                goal.missing == ["filter"]
                and matches
                and answer == matches[0].casefold()
            ):
                normalized = f"The {key} is {matches[0]}."
        supplied, _ = bank_slots(goal.tool, normalized.casefold(), dates)
        if any(
            k in goal.arguments and goal.arguments[k] != v for k, v in supplied.items()
        ):
            return goal.reject("clarification_failed")
        if dates and ("period" not in goal.missing or len(dates) != 2):
            return goal.reject("clarification_failed")
        goal.arguments.update(supplied)
        required = {"account_id", "start_date", "end_date", *BANK_TOOLS[goal.tool]}
        if set(goal.arguments) != required:
            return goal.reject("clarification_failed")
    goal.turns.extend(
        [("agent", goal.question(goal.missing)), ("customer", normalized)]
    )
    goal.missing = []
    return goal
