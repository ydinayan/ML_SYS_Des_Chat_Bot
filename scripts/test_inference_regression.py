"""Exercise the actual trained classifier over HTTP, independently of planner mocks."""

import os
import unittest
from contextlib import ExitStack
from unittest.mock import patch

from fastapi.testclient import TestClient
from finance_api import app
from finance_inference import ACCOUNT, DemoConversation, local_predict
from finance_io import OUTPUT
from load_test_finance import CASES, PERIOD
from train_finance_baseline import train

SPEND = f"How much did I spend {PERIOD[:-1]}?"
PAYMENTS = f"Please find my payments {PERIOD}"
CARD = "Where can I see my virtual card?"
FOLLOWUPS = [
    (SPEND, "filter", "Books.", "category", 4, "sum_expenses"),
    (PAYMENTS, "filter", "Tansy Books.", "merchant", 3, "search_transactions"),
    (CARD, "product", "The everyday debit card.", "product", 0, "search_kb"),
]
DENIALS = [
    (CASES[9][0], "access_denied"),
    ("What is the cashback rate on my cashback debit card?", "unsupported_fact"),
    (f"How much did I spend on books and rail travel {PERIOD}", "multiple_filters"),
    (f"I do not want a statement {PERIOD}", "cancelled"),
    (
        "Get me a statement for household checking from 2026-10-15 to 2026-10-01.",
        "invalid_date",
    ),
    (
        "Where can I see the virtual card for my everyday debit card on February 30, 2026?",
        "invalid_date",
    ),
]


class TrainedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        path = os.environ.get("FINANCE_BASELINE_PATH")
        if not path:
            path = OUTPUT / ".runs/regression.joblib"
            if not path.is_file():
                train(path)
        stack.enter_context(
            patch.dict(
                os.environ, FINANCE_BACKEND="baseline", FINANCE_BASELINE_PATH=str(path)
            )
        )
        cls.client = stack.enter_context(TestClient(app))

    def ask(self, message, **extra):
        response = self.client.post("/predict", json={"message": message, **extra})
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_ten_original_cases(self):
        for message, expected in CASES:
            with self.subTest(message=message):
                body = self.ask(message)
                self.assertEqual({key: body[key] for key in expected}, expected)

    def test_older_slots_are_never_reused(self):
        previous = [{"role": "customer", "text": CASES[2][0]}]
        body = self.ask(
            "Get me a statement.", history=previous, previous_session=previous
        )
        self.assertEqual(body["missing"], ["account", "period"])
        self.assertEqual(body["tools"], [])

    def test_short_answers(self):
        for message, slot, answer, field, index, tool in FOLLOWUPS:
            with self.subTest(tool=tool):
                first = self.ask(message)
                self.assertEqual(
                    (first["action"], first["missing"], first["tools"]),
                    ("clarify", [slot], []),
                )
                result = self.ask(message, clarification=answer)
                expected = CASES[index][1]
                self.assertEqual(result["action"], expected["action"])
                self.assertEqual(result["text"], expected["text"])
                self.assertEqual(result["citations"], expected.get("citations", []))
                self.assertIsNone(result["reason"])
                self.assertEqual(result["tools"], [{"name": tool, "status": "success"}])
                self.assertIn(field, first["text"].lower())

    def test_fail_closed(self):
        for message, reason in DENIALS:
            with self.subTest(message=message):
                result = self.ask(message)
                self.assertEqual(
                    (result["action"], result["reason"]), ("handoff", reason)
                )
                self.assertEqual((result["tools"], result["citations"]), ([], []))

    def test_no_read_on_failed_followup(self):
        for message, answer in [
            ("Get me a statement.", "I'm not sure."),
            (SPEND, "Cancel. Books."),
            (SPEND, "Books and rail travel."),
            (SPEND, "Get me a statement."),
            (SPEND, "The category is books for travel savings."),
        ]:
            with self.subTest(answer=answer):
                self.assertEqual(self.ask(message)["action"], "clarify")
                result = self.ask(message, clarification=answer)
                self.assertEqual(
                    (result["reason"], result["tools"]), ("clarification_failed", [])
                )

    def test_cutover(self):
        for when, index in [
            ("March 31, 2026", 1),
            ("2026-03-31", 1),
            ("2026-04-01", 0),
            ("", 0),
        ]:
            with self.subTest(date=when):
                result = self.ask(
                    CASES[0][0].replace("?", f" on {when}?" if when else "?")
                )
                self.assertEqual(result["citations"], CASES[index][1]["citations"])
                self.assertEqual(result["text"], CASES[index][1]["text"])

    def test_explicit_followup_and_iso_bank_dates(self):
        body = self.ask(
            "Get me a statement.",
            clarification="Household checking from 2026-10-01 to 2026-10-15.",
        )
        self.assertEqual(body["action"], "report_result")
        self.assertEqual(
            body["tools"], [{"name": "get_statement", "status": "success"}]
        )
        body = self.ask(PAYMENTS, clarification="The merchant is Tansy Books.")
        self.assertEqual(body["text"], CASES[3][1]["text"])

    def test_urgent_failed_clarification(self):
        reply = self.ask(
            "Urgent! Where can I see my virtual card?", clarification="I'm not sure."
        )
        self.assertEqual(
            (reply["action"], reply["reason"], reply["tools"]),
            ("handoff_priority", "clarification_failed", []),
        )


class SessionTests(unittest.TestCase):
    def test_read_and_retry_keep_inputs_and_account(self):
        chat = DemoConversation(SPEND, [("customer", "travel savings")], [], "Books.")
        chat.session.failure = "retry"
        with patch(
            "finance_runtime.predict_labels", return_value=([5], [[False], [False]])
        ) as classifier:
            local_predict(None, chat)
        classifier.assert_called_once_with(None, [chat.classification_history])
        self.assertEqual(len(chat.session.calls), 2)
        for call in chat.session.calls:
            self.assertEqual(
                call["arguments"],
                {
                    "account_id": ACCOUNT,
                    "start_date": "2026-10-01",
                    "end_date": "2026-10-15",
                    "category": "books",
                },
            )
        self.assertFalse(chat.session.critical)
        self.assertEqual(chat.final["text"], CASES[4][1]["text"])

    def test_access_denied_before_the_tool(self):
        chat = DemoConversation(CASES[9][0], [], [], None)
        denied = chat.call_tool("get_statement", chat.goal.arguments)
        self.assertEqual(denied["response"], {"status": "access_denied"})
        self.assertFalse(chat.session.critical)
        self.assertEqual(chat.session.calls, [])
