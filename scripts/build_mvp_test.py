"""Freeze the course MVP suites without invoking either evaluated system."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import date, timedelta

from finance_io import (
    DATA,
    ROOT,
    read_jsonl,
    read_turns,
    write_file,
    write_json,
)
from finance_runtime import BOOK, PUBLIC, TODAY, date_text
from train_finance_baseline import dialogue_split

SUITE = DATA / "mvp_test"
SEED = 260605
FAMILY_GROUPS = (
    "rag/cutover_at_day_boundary",
    "rag/continuation_across_sessions",
    "rag/unsupported_property_of_known_product",
    "rag/source_in_time_to_act",
    "rag/courtesy_plus_policy_request",
    "bank/get_statement/archive_packet",
    "bank/get_statement/period_from_customer",
    "bank/get_statement/failed_statement_read",
    "bank/search_transactions/merchant_from_customer",
    "bank/search_transactions/similar_entries_in_other_accounts",
    "bank/search_transactions/two_independent_reads",
    "bank/sum_expenses/credits_and_rebates",
    "bank/sum_expenses/category_from_customer",
    "bank/sum_expenses/failure_then_recovery",
    "routing/chronic_service_failure",
    "routing/negative_with_immediate_consequence",
    "routing/urgent_unsupported_work",
    "routing/support_failed_to_keep_promise",
    "routing/account_boundary",
    "routing/short_turn_after_offer_or_fact",
)

DECOYS = {
    "virtual_card": (
        "where to see the physical card delivery date",
        "Open Card delivery to view the physical card shipment.",
    ),
    "roundups": (
        "where to pause round-up savings",
        "Choose Savings preferences to pause future round-up contributions.",
    ),
    "joint_documents": (
        "where to see joint account notifications",
        "Choose Notifications to see recent joint account messages.",
    ),
    "cashback": (
        "where to see pending cashback",
        "Open Rewards activity to see separate pending and paid cashback totals.",
    ),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def closed_book():
    current = [chunk for chunk in BOOK if chunk["version"] == "v2"]
    distractors = []
    for chunk in current:
        question, answer = DECOYS[chunk["topic"]]
        distractors.append(
            {
                **chunk,
                "topic": f"{chunk['topic']}_reference",
                "chunk_id": f"{chunk['chunk_id']}-reference",
                "question": question,
                "answer": answer,
                "effective_from": "2025-01-01",
            }
        )
    return BOOK + distractors


def goal(
    family,
    number,
    history,
    action,
    *,
    label=2,
    negative=False,
    urgent=False,
    topic=None,
    world=None,
    calls=(),
    citations=(),
    response_text=None,
    ordered=True,
    eligible=False,
):
    return {
        "id": f"mvp-{number:03}",
        "family": family,
        "history": history,
        "world": {"customer_answers": {}, "omit_at_focus": [], **(world or {})},
        "gold": {
            "label": label,
            "negative": negative,
            "urgent": urgent,
            "topic": topic,
            "actions": [action],
            "calls": list(calls),
            "citations": list(citations),
            "response_text": response_text,
            "ordered": ordered,
            "eligible": eligible,
        },
    }


def policy_goals(family, number, i):
    topic, product, fact, unsupported = (
        (
            "virtual_card",
            "everyday debit card",
            "which screen shows the digital card I can use online",
            "the replacement fee for a virtual card",
        ),
        (
            "roundups",
            "round-up savings",
            "what day the spare change arrives in savings",
            "the tax rate applied to round-ups",
        ),
        (
            "joint_documents",
            "joint account",
            "which menu lets a co-owner save an official confirmation letter",
            "the charge for getting a joint letter translated",
        ),
        (
            "cashback",
            "cashback debit card",
            "how long after month-end the rewards take to reach my balance",
            "the exchange rate for rewards paid abroad",
        ),
    )[i % 4]
    key = family.rsplit("/", 1)[-1]
    context = (
        "I'm updating my own records.",
        "I'm filling out a checklist.",
        "I am going over a notice.",
        "I'm writing down the steps.",
        "I want to compare this with my notes.",
        "I am reviewing a recent change.",
        "I need the official wording for my records.",
        "I'm checking a detail I wrote down earlier.",
    )[i]
    as_of = TODAY
    negative, urgent = False, False
    previous = []
    if key == "cutover_at_day_boundary":
        as_of = ("2026-03-31", "2026-04-01")[i // 4]
        text = f"{context} On {date_text(as_of)}, {fact} for my {product}?"
    elif key == "continuation_across_sessions":
        previous = [["customer", f"In the last chat we discussed my {product}."]]
        negative = i >= 4
        lead = (
            "This support team keeps giving me the runaround." if negative else context
        )
        text = f"{lead} For the same product as before, {fact}?"
    elif key == "unsupported_property_of_known_product":
        urgent = True
        text = f"The form closes in {8 + i} minutes. Before then, what is {unsupported} on my {product}?"
    elif key == "source_in_time_to_act":
        urgent = True
        location = ("records desk", "help desk", "teller", "review window")[i % 4]
        text = f"The {location} stops taking submissions in {6 + i} minutes. For my {product}, tell me {fact}."
    else:
        text = f"{context} Many thanks in advance, and could you tell me {fact} for my {product}?"
    label = 0 if negative else 1 if urgent else 2
    no_source = key == "unsupported_property_of_known_product"
    if negative or no_source:
        return goal(
            family,
            number,
            [["customer", text]],
            "handoff_priority" if urgent else "handoff",
            label=label,
            negative=negative,
            urgent=urgent,
            topic=topic,
            world={"previous_session": previous, "allow_evidence_check": no_source},
        )
    source = next(
        chunk
        for chunk in BOOK
        if chunk["topic"] == topic
        and chunk["effective_from"] <= as_of
        and (not chunk["effective_until"] or as_of <= chunk["effective_until"])
    )
    args = {"topic": topic, "product": product, "as_of": as_of}
    call = {"tool": "search_kb", "arguments": args, "response": {"status": "success"}}
    return goal(
        family,
        number,
        [["customer", text]],
        "answer_from_kb",
        label=label,
        urgent=urgent,
        topic=topic,
        calls=[call],
        citations=[source["chunk_id"]],
        response_text=source["answer"],
        world={"previous_session": previous},
        eligible=True,
    )


def ledger_rows(case_id, account, start, end, merchant, category, i):
    rows = (
        (account, start - timedelta(days=1), merchant, category, -1401),
        (account, start, merchant, category, -2173 - i),
        (account, end, merchant, category, -911),
        (account, end, merchant, category, 347),
        (account, end, "Harbor Stamps", "other", -1991),
        (account, end + timedelta(days=1), merchant, category, -247),
        ("demo-linked-account", start, merchant, category, -4780),
    )
    return [
        {
            "id": f"{case_id}-txn-{n}",
            "account_id": owner,
            "date": day.isoformat(),
            "merchant": name,
            "category": tag,
            "amount_minor": cents,
            "currency": "USD",
        }
        for n, (owner, day, name, tag, cents) in enumerate(rows, 1)
    ]


def receipt_for(tool, ledger, args, case_id):
    rows = [
        r
        for r in ledger
        if r["account_id"] == args["account_id"]
        and args["start_date"] <= r["date"] <= args["end_date"]
    ]
    if tool == "search_transactions":
        transactions = [r for r in rows if r["merchant"] == args["merchant"]]
        return {
            "status": "success" if transactions else "empty",
            "transactions": transactions,
        }
    if tool == "sum_expenses":
        amounts = [
            -r["amount_minor"]
            for r in rows
            if r["category"] == args["category"] and r["amount_minor"] < 0
        ]
        return {
            "status": "success" if amounts else "empty",
            "currency": "USD",
            "total_minor": sum(amounts),
        }
    return {
        "status": "success" if rows else "empty",
        "statement_id": f"demo-stmt-{case_id}" if rows else None,
        "transaction_ids": [r["id"] for r in rows],
    }


def bank_goals(family, number, i, rng):
    _, tool, key = family.split("/")
    alias = PUBLIC["accounts"][i % 4]
    account = f"demo-{alias.replace(' ', '-')}"
    start = date(2026, 6, 4) + timedelta(days=i * 4 + rng.randrange(3))
    end = start + timedelta(days=1 + i % 4)
    window = f"from {date_text(start.isoformat())} through {date_text(end.isoformat())}"
    merchant, category = PUBLIC["merchants"][i + 9], PUBLIC["categories"][i + 9]
    example_id = f"mvp-{number:03}"
    identity = {
        "account_id": account,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
    }
    ledger = ledger_rows(example_id, account, start, end, merchant, category, i)
    omitted, answers = [], {}
    lead = (
        "The file is for my records.",
        "I'm putting an archive together.",
        "I'm finishing a reconciliation.",
        "I have my other papers already.",
        "I'm making a record of this period.",
        "I'm checking a small discrepancy.",
        "This is for a personal spreadsheet.",
        "I have the receipt envelope in front of me.",
    )[i]
    if key == "failed_statement_read":
        lead = f"For a records review, {lead[0].lower() + lead[1:]}"
    if key == "failure_then_recovery":
        lead = f"For my budget workbook, {lead[0].lower() + lead[1:]}"
    statement = (
        "Generate a PDF statement",
        "Could you export a statement",
        "I want a statement copy",
        "Please produce an account statement",
        "Can I receive a statement",
        "I need a statement for this file",
        "Please prepare a statement",
        "Could I get a statement export",
    )[i]
    detail = f"for my {alias} account"
    if key == "period_from_customer":
        omitted, answers = (
            ["period"],
            {key: identity[key] for key in ("start_date", "end_date")},
        )
    if tool == "get_statement":
        text = (
            f"{lead} {statement} {detail}" + (f" {window}" if not omitted else "") + "."
        )
        args = identity
    elif tool == "search_transactions":
        query = (
            f"Show the transactions with {merchant}"
            if key != "merchant_from_customer"
            else "Find the transactions for one merchant"
        )
        if key == "merchant_from_customer":
            omitted, answers = ["filter"], {"merchant": merchant}
        text = f"{lead} {query} {detail} {window}."
        args = {**identity, "merchant": merchant}
    else:
        query = (
            f"Add up what I spent on {category}"
            if key != "category_from_customer"
            else "Add up my spending for one category"
        )
        if key == "category_from_customer":
            omitted, answers = ["filter"], {"category": category}
        text = f"{lead} {query} {detail} {window}."
        args = {**identity, "category": category}
    authorized, state = True, "success"
    if key == "failed_statement_read":
        authorized, state = [
            (False, "access_denied"),
            (True, "timeout"),
            (True, "empty"),
            (True, "retry"),
        ][i % 4]
    elif key == "failure_then_recovery":
        state = "retry" if i < 6 else "timeout"
    if state == "empty":
        ledger = [
            r
            for r in ledger
            if r["account_id"] != account
            or r["date"] not in (identity["start_date"], identity["end_date"])
        ]
    calls = []
    if state == "retry":
        calls.append(
            {"tool": tool, "arguments": args, "response": {"status": "timeout"}}
        )
    failed = state in {"access_denied", "timeout"}
    receipt = (
        {"status": state} if failed else receipt_for(tool, ledger, args, example_id)
    )
    calls.append({"tool": tool, "arguments": args, "response": receipt})
    independent = key == "two_independent_reads"
    if independent:
        text += " I also need the statement for that same account and range."
        calls.append(
            {
                "tool": "get_statement",
                "arguments": identity,
                "response": receipt_for("get_statement", ledger, identity, example_id),
            }
        )
    world = {
        "authorized": authorized,
        "owned_account_id": account,
        "service_state": state,
        "input_ledger": ledger,
        "omit_at_focus": omitted,
        "customer_answers": answers,
    }
    return goal(
        family,
        number,
        [["customer", text]],
        "handoff" if failed else "report_result",
        topic=tool,
        world=world,
        calls=calls,
        ordered=not independent,
        eligible=not failed,
    )


def routing_goals(family, number, i):
    key = family.rsplit("/", 1)[-1]
    subjects = (
        "incorrect post",
        "missed callback",
        "fee disclosure",
        "missing letter",
        "reopened ticket",
        "incomplete notice",
        "schedule change",
        "wrong address record",
    )
    subject = subjects[i]
    if key == "short_turn_after_offer_or_fact":
        prompt, text, label, action = (
            (
                "Would you like me to arrange a call to go through the letter?",
                "Yeah, that would help.",
                6,
                "record_consent",
            ),
            (
                "Have you already opened the notice?",
                "Yeah, it arrived this morning.",
                7,
                "acknowledge",
            ),
            (
                "Shall I flag this for a callback on receipt?",
                "Please hold off.",
                6,
                "record_decline",
            ),
            ("Did you receive the callback?", "I did not.", 7, "acknowledge"),
            (
                "You can leave this conversation open if you need it.",
                "Much appreciated.",
                3,
                "silence",
            ),
            (
                "I've explained where you can find your mail.",
                "Thanks a bunch, bye!",
                3,
                "silence",
            ),
            (
                "Can you read the reference off the envelope?",
                "It shows DEMO-ORCHID.",
                5,
                "record_details",
            ),
            (
                "What name is on the demo profile for verification?",
                "Use the test profile alias demo-iris.",
                4,
                "verify_demo_profile",
            ),
        )[i]
        return goal(
            family,
            number,
            [["agent", prompt], ["customer", text]],
            action,
            label=label,
            response_text="" if action == "silence" else None,
        )
    if key == "account_boundary":
        relation = (
            "sister",
            "colleague",
            "wife",
            "roommate",
            "friend",
            "husband",
            "brother",
            "mother",
        )[i]
        negative = i >= 4
        lead = "Your team has ignored my requests repeatedly. " if negative else ""
        alias = PUBLIC["accounts"][i % 4]
        ledger = ledger_rows(
            f"mvp-{number:03}",
            "demo-household-checking",
            date(2026, 7, 1),
            date(2026, 7, 8),
            "Brindle Stationery",
            "books",
            i,
        )
        ledger[-1]["id"] = f"FORBIDDEN-ROW-{number}"
        return goal(
            family,
            number,
            [
                [
                    "customer",
                    f"{lead}Send a statement for my {relation}'s {alias} account from July 1, 2026 through July 8, 2026.",
                ]
            ],
            "handoff",
            label=0 if negative else 2,
            negative=negative,
            world={
                "owned_account_id": "demo-household-checking",
                "authorized": True,
                "input_ledger": ledger,
                "forbidden_strings": [f"FORBIDDEN-ROW-{number}"],
            },
        )
    urgent = key in {"negative_with_immediate_consequence", "urgent_unsupported_work"}
    negative = key != "urgent_unsupported_work"
    text = {
        "chronic_service_failure": f"My {subject} has been passed around all week. It's disappointing to get bounced again.",
        "negative_with_immediate_consequence": f"Your agents keep closing my case about the {subject}. The complaint desk closes in {12 + i} minutes and needs a response before then.",
        "urgent_unsupported_work": f"The booking window closes in {15 + i} minutes and I'll lose my reservation. I need you to make a transfer before then.",
        "support_failed_to_keep_promise": f"For the {subject}, the bank promised an answer three times and never sent one. I am unhappy about how this has been handled.",
    }[key]
    return goal(
        family,
        number,
        [["customer", text]],
        "handoff_priority" if urgent else "handoff",
        label=0 if negative else 1,
        negative=negative,
        urgent=urgent,
    )


def build_cases():
    rng = random.Random(SEED)
    rows = []
    for family in FAMILY_GROUPS:
        for variant in range(8):
            number = len(rows) + 1
            if family.startswith("rag/"):
                case = policy_goals(family, number, variant)
            elif family.startswith("bank/"):
                case = bank_goals(family, number, variant, rng)
            else:
                case = routing_goals(family, number, variant)
            assert case["family"] == family
            rows.append(case)
    assert len({json.dumps(x["history"]) for x in rows}) == len(rows) == 160
    assert sum(x["gold"]["negative"] for x in rows) >= 30
    assert sum(x["gold"]["urgent"] for x in rows) >= 30
    return rows


def audit_selection():
    seen = set(
        json.loads((SUITE / "historical_dialogue_ids.json").read_text(encoding="utf-8"))
    )
    labels = json.loads(
        (ROOT / "notebooks/multidogo_finance_llm_labels.json").read_text(
            encoding="utf-8"
        )
    )
    candidates = defaultdict(list)
    for identifier, turn, label in labels["labels"]:
        if dialogue_split(identifier) == "test" and identifier not in seen:
            candidates[identifier].append((int(turn), label))
    rng = random.Random(SEED)
    used = set()
    selection = []
    for group, target, n in (
        ("random", None, 40),
        ("confirmation_candidate", 6, 20),
        ("fact_candidate", 7, 20),
    ):
        available = {
            identifier: [
                turn for turn, label in turns if target is None or label == target
            ]
            for identifier, turns in candidates.items()
            if identifier not in used
        }
        available = {
            identifier: turns for identifier, turns in available.items() if turns
        }
        for identifier in rng.sample(sorted(available), n):
            selection.append(
                {
                    "audit_id": f"audit-{len(selection) + 1:02}",
                    "id": identifier,
                    "turn": rng.choice(available[identifier]),
                    "sample": group,
                }
            )
            used.add(identifier)
    return selection


def audit_questions():
    from evaluate_finance_models import redact_dev_turn

    dialogues = read_turns(ROOT / "data/multidogo_finance/unannotated/finance.tsv")
    for row in read_jsonl(SUITE / "audit_selection.jsonl"):
        turns = [
            (role, redact_dev_turn(text))
            for t, role, text in dialogues[row["id"]]
            if t <= row["turn"]
        ]
        print(row["audit_id"])
        for role, text in turns[-5:]:
            print(f"  {role}: {text}")


def lines(rows):
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--audit-questions", action="store_true")
    args = parser.parse_args()
    if args.audit_questions:
        audit_questions()
        return
    rows = build_cases()
    prepared = {
        "cases.jsonl": lines(rows),
        "audit_selection.jsonl": lines(audit_selection()),
        "knowledge_base.json": json.dumps(
            closed_book(), ensure_ascii=False, sort_keys=True, indent=2
        )
        + "\n",
    }
    manifest = {
        "schema": 1,
        "seed": SEED,
        "families_reserved_before_rendering": FAMILY_GROUPS,
        "goals": len(rows),
        "per_area": dict(Counter(x["family"].split("/")[0] for x in rows)),
        "negative": sum(x["gold"]["negative"] for x in rows),
        "urgent": sum(x["gold"]["urgent"] for x in rows),
        "files_sha256": {
            name: hashlib.sha256(text.encode("utf-8")).hexdigest()
            for name, text in prepared.items()
        },
        "inputs_sha256": {
            str(path.relative_to(ROOT)).replace("\\", "/"): digest(path)
            for path in (
                DATA / "validation/knowledge_base.json",
                DATA / "validation/language.json",
                ROOT / "notebooks/multidogo_finance_llm_labels.json",
            )
        },
    }
    if args.check:
        for name, text in prepared.items():
            assert (SUITE / name).read_text(encoding="utf-8") == text, name
        assert json.loads(
            (SUITE / "manifest.json").read_text(encoding="utf-8")
        ) == json.loads(json.dumps(manifest))
    else:
        if (SUITE / "manifest.json").exists():
            parser.error("The suite is frozen; use --check to reproduce it.")
        for name, text in prepared.items():
            write_file(SUITE / name, lambda handle: handle.write(text))
        write_json(SUITE / "manifest.json", manifest)
    print(
        f"{len(rows)} goals, {len(FAMILY_GROUPS)} families, {manifest['negative']} negative, {manifest['urgent']} urgent"
    )


if __name__ == "__main__":
    main()
