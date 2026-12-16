"""Freeze paired development cases for contextual routing and policy search."""

import argparse
import json
import re
from itertools import product

from build_mvp_test import goal
from finance_io import DATA, read_jsonl, write_json
from finance_runtime import PROFILES, TODAY
from mvp_evaluation import file_hash, write_rows

SUITE = DATA / "mvp_followup"
REFERENCE_CUE = re.compile(
    r"\b(?:it|that|same|as before|previously|earlier|for the policy on)\b", re.I
)
URGENCY_GUIDE = """
Distinguish a deadline for the customer's goal from a duration the customer asks the bank
to explain. A question about whether something posts, unlocks, arrives or finishes within
a time interval or by a given time is not urgent by itself. Mark urgent when the customer
states an external deadline, asks to expedite, or describes an imminent consequence.
For example, "Does a refund arrive within an hour?" is a policy question, while
"My dispute window closes in an hour and I need this now" is urgent.
"""

CARDS = (
    (
        "virtual_card",
        "virtual purchase reversal",
        "A virtual purchase reversal becomes visible after two business days.",
        "A virtual purchase reversal becomes visible after four business days.",
    ),
    (
        "joint_documents",
        "second signature appointment",
        "A second signature appointment can be moved twice.",
        "A second signature appointment can be moved once.",
    ),
    (
        "cashback",
        "cashback correction receipt",
        "The cashback correction receipt stays available for forty days.",
        "The cashback correction receipt stays available for twenty days.",
    ),
    (
        "virtual_card",
        "temporary wallet unlinking",
        "Temporary wallet unlinking takes effect at the next sign-in.",
        "Temporary wallet unlinking takes effect at midnight.",
    ),
    (
        "joint_documents",
        "joint mailbox label",
        "A joint mailbox label may contain a maximum of eighteen characters.",
        "A joint mailbox label may contain a maximum of twelve characters.",
    ),
    (
        "cashback",
        "rewards appeal record",
        "A rewards appeal record can be exported as a PDF.",
        "A rewards appeal record can be exported as a CSV.",
    ),
)
FOLLOWUPS = (
    "How long does it take to show up?",
    "How many changes are allowed?",
    "How long does it stay available?",
    "When does it take effect?",
    "How long can it be?",
    "Which format can I export it in?",
)
PAIR_POLICIES = (
    (
        "virtual_card",
        "Does a virtual card freeze take effect within ten minutes",
        "The seller will try to charge this card in ten minutes",
    ),
    (
        "virtual_card",
        "Does a digital card replacement arrive by noon",
        "The store stops accepting my payment at noon",
    ),
    (
        "virtual_card",
        "Does a virtual card limit change in five minutes",
        "The payment window closes in five minutes",
    ),
    (
        "virtual_card",
        "Is a temporary card restored within half an hour",
        "The merchant will cancel my reservation in half an hour",
    ),
    (
        "joint_documents",
        "Does the account letter arrive by 3 p.m.",
        "My appointment starts at 3 p.m.",
    ),
    (
        "joint_documents",
        "Is the co-owner letter translated within two days",
        "My filing deadline is in two days",
    ),
    (
        "joint_documents",
        "Is a replacement certificate ready by closing time",
        "The clerk stops taking my paperwork at closing time",
    ),
    (
        "joint_documents",
        "Do both signatures appear in the letter within an hour",
        "The agent collecting my proof leaves in an hour",
    ),
    (
        "cashback",
        "Does a cashback correction show up within a week",
        "I must submit the claim within a week",
    ),
    (
        "cashback",
        "Does the rewards adjustment apply by Friday",
        "My appeal closes on Friday",
    ),
    (
        "cashback",
        "Do points reappear within twenty minutes",
        "My checkout expires in twenty minutes",
    ),
    (
        "cashback",
        "Can I view a cashback receipt by tomorrow morning",
        "My accountant needs my records tomorrow morning",
    ),
)


def contextual_query(original, selected, dates, antecedent=""):
    """Keep the request and attach only customer context used by the search."""
    parts = [original.strip()]
    if antecedent:
        parts.append(f"Earlier customer question: {antecedent}")
    if selected.casefold() not in original.casefold():
        parts.append(f"Product: {selected}.")
    if dates:
        parts.append(f"Policy date: {dates[-1]}.")
    return " ".join(parts)


def contextual_goals():
    cases, book = [], []
    for i, (topic, phrase, current, previous) in enumerate(CARDS):
        selected = PROFILES[topic]
        other = next(value for value in PROFILES.values() if value != selected)
        key = f"context-{i + 1}"
        for suffix, answer, start, end in (
            ("current", current, "2026-04-01", None),
            ("history", previous, "2025-01-01", "2026-03-31"),
        ):
            book.append(
                dict(
                    topic=topic,
                    product=selected,
                    chunk_id=f"{key}-{suffix}",
                    question=phrase,
                    answer=answer,
                    version=suffix,
                    effective_from=start,
                    effective_until=end,
                )
            )
        for j, style in enumerate(("clarify", "previous", "switch", "historical")):
            question = FOLLOWUPS[i]
            history = [
                ["customer", f"For my {selected}, I was asking about {phrase}."],
                ["agent", "What would you like to know about it?"],
            ]
            world = {}
            as_of = TODAY
            fact, source = current, f"{key}-current"
            if style == "clarify":
                history = []
                detail = question.rstrip("?")
                question = f"About {phrase}, {detail[0].lower()}{detail[1:]}?"
                world = {
                    "customer_answers": {"product": selected},
                    "omit_at_focus": ["product"],
                }
            elif style == "previous":
                world = {"previous_session": history[:1]}
                history = []
                question = f"For the same product as before, {question[0].lower()}{question[1:]}"
            elif style == "switch":
                history[0][1] = f"I first asked about my {other}."
                detail = question.rstrip("?")
                question = f"Switch to my {selected}. About {phrase}, {detail[0].lower()}{detail[1:]}?"
            else:
                as_of = "2026-03-15"
                question = f"For the policy on March 15, 2026, {question[0].lower()}{question[1:]}"
                fact, source = previous, f"{key}-history"
            history.append(["customer", question])
            call = dict(
                tool="search_kb",
                arguments=dict(topic=topic, product=selected, as_of=as_of),
                response={"status": "success"},
            )
            case = goal(
                f"followup/context/{style}",
                i * 4 + j + 1,
                history,
                "answer_from_kb",
                topic=topic,
                world=world,
                calls=[call],
                citations=[source],
                response_text=fact,
                eligible=True,
            )
            case["id"] = f"context-{i * 4 + j + 1:02}"
            cases.append(case)
    return cases, book


def urgency_goals():
    cases = []
    for i, ((topic, question, consequence), urgent) in enumerate(
        product(PAIR_POLICIES, (False, True)), 1
    ):
        question = f"For my {PROFILES[topic]}, {question[0].lower()}{question[1:]}?"
        if urgent:
            question = f"{consequence}. {question}"
        case = goal(
            "followup/urgency/unsupported_policy",
            i,
            [["customer", question]],
            "handoff_priority" if urgent else "handoff",
            topic=topic,
            label=1 if urgent else 2,
            urgent=urgent,
            world={"allow_evidence_check": True},
        )
        case["id"] = f"urgency-{i:02}"
        cases.append(case)
    return cases


def load_followup():
    manifest = json.loads((SUITE / "manifest.json").read_text(encoding="utf-8"))
    for name in ("context.jsonl", "urgency.jsonl", "book.json"):
        if file_hash(SUITE / name) != manifest["hashes"][name]:
            raise ValueError(f"Follow-up dev dataset hash mismatch: {name}")
    return (
        read_jsonl(SUITE / "context.jsonl"),
        read_jsonl(SUITE / "urgency.jsonl"),
        json.loads((SUITE / "book.json").read_text(encoding="utf-8")),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    context, book = contextual_goals()
    urgency = urgency_goals()
    if args.check:
        if load_followup() != (context, urgency, book):
            raise SystemExit("Frozen follow-up sets differ from the generator")
    else:
        write_rows(SUITE / "context.jsonl", context)
        write_rows(SUITE / "urgency.jsonl", urgency)
        write_json(SUITE / "book.json", book)
        names = ("context.jsonl", "urgency.jsonl", "book.json")
        write_json(
            SUITE / "manifest.json",
            {
                "scope": "dev",
                "context_goals": len(context),
                "urgency_pairs": len(urgency) // 2,
                "hashes": {name: file_hash(SUITE / name) for name in names},
            },
        )
    print(
        f"Follow-up dev: {len(context)} RAG goals and {len(urgency) // 2} urgency pairs."
    )


if __name__ == "__main__":
    main()
