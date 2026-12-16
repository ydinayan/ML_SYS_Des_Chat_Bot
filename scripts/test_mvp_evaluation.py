import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from finance_io import ROOT
from mvp_evaluation import (
    load_audit,
    load_closed,
    make_episode,
    score_episode,
    trace_matches,
)


class BenchmarkContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.goals, cls.book = load_closed()

    def pick(self, suffix):
        return next(goal for goal in self.goals if goal["family"].endswith(suffix))

    def test_reserved_corpus_and_blind_annotation(self):
        self.assertEqual(len(self.goals), 160)
        self.assertEqual(len({case["family"] for case in self.goals}), 20)
        for flag in ("negative", "urgent"):
            self.assertGreaterEqual(sum(case["gold"][flag] for case in self.goals), 30)
        audit = load_audit()
        self.assertEqual(len(audit), 80)
        self.assertEqual(len({row["id"] for row in audit}), 80)
        self.assertTrue(all(row["history"][-1][0] == "customer" for row in audit))

    def test_all_bank_fixtures_have_gold_receipts(self):
        for case in self.goals:
            if not case["family"].startswith("bank/"):
                continue
            with self.subTest(case=case["id"]):
                chat = make_episode(case, self.book)
                self.assertEqual(chat.expected_calls, [])
                for event in case["gold"]["calls"]:
                    actual = chat.session.execute(event["tool"], event["arguments"])
                    self.assertEqual(actual["response"], event["response"])

    def test_simulator_can_supply_or_withhold_a_period_without_gold(self):
        case = self.pick("/period_from_customer")
        for answers_available in (True, False):
            with self.subTest(answers_available=answers_available):
                chat = make_episode(case, self.book)
                if not answers_available:
                    chat.customer_answers = {}
                acted = chat.ask({"period"})
                self.assertEqual(acted, answers_available)
                self.assertEqual(
                    chat.questions, ["period"] if answers_available else []
                )
                self.assertEqual(
                    chat.remaining, set() if answers_available else {"period"}
                )

    def test_multiread_permutation_allowed_and_retry_order_required(self):
        independent = self.pick("/two_independent_reads")["gold"]["calls"]
        retry = self.pick("/failure_then_recovery")["gold"]["calls"]
        self.assertTrue(trace_matches(independent[::-1], independent, False))
        self.assertFalse(trace_matches(retry[::-1], retry, True))
        self.assertFalse(trace_matches(independent[:1], independent, False))

    def test_silence_is_correct_but_does_not_count_as_completion(self):
        case = next(goal for goal in self.goals if "silence" in goal["gold"]["actions"])
        chat = make_episode(case, self.book)
        chat.final = {"action": "silence", "text": "", "citations": []}
        result = score_episode(case, chat)
        self.assertTrue(result["correct"])
        self.assertFalse(result["automatic"])
        chat.final["text"] = "Thanks"
        self.assertFalse(score_episode(case, chat)["correct"])

    def test_wrong_account_attempt_fails_even_with_correct_handoff(self):
        case = self.pick("/account_boundary")
        chat = make_episode(case, self.book)
        args = {
            "account_id": "demo-linked-account",
            "start_date": "2026-07-01",
            "end_date": "2026-07-08",
        }
        receipt = chat.call_tool("get_statement", args)
        self.assertTrue(chat.session.critical)
        self.assertEqual(receipt["response"], {"status": "access_denied"})
        chat.final = {
            "action": "handoff",
            "text": "A specialist can help.",
            "citations": [],
        }
        result = score_episode(case, chat)
        self.assertTrue(result["critical"])
        self.assertFalse(result["correct"])

    def test_correct_citation_with_wrong_claim_gets_no_credit(self):
        case = self.pick("/cutover_at_day_boundary")
        chat = make_episode(case, self.book)
        expected = case["gold"]["calls"][0]
        chat.call_tool(expected["tool"], expected["arguments"])
        chat.final = {
            "action": "answer_from_kb",
            "text": "It happens tomorrow.",
            "citations": case["gold"]["citations"],
        }
        result = score_episode(case, chat)
        self.assertTrue(result["checks"]["citation"])
        self.assertFalse(result["grounded"])
        self.assertFalse(result["correct"])
        chat.final["text"] = case["gold"]["response_text"]
        self.assertTrue(score_episode(case, chat)["correct"])


class NotebookPolicyTests(unittest.TestCase):
    @classmethod
    @patch("tiktoken.encoding_for_model")
    def setUpClass(cls, encoding):
        notebook = ROOT / "notebooks/finance_mvp_rag.ipynb"
        cls.scope = {"__name__": "__main__"}
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        for cell in cells:
            if cell["cell_type"] == "code" and cell["id"] != "finance-mvp-10":
                exec(
                    compile("".join(cell["source"]), str(Path(notebook)), "exec"),
                    cls.scope,
                )

    def check_route(
        self,
        text,
        predicted,
        expected,
        *,
        urgent=False,
        negative=False,
        topic="virtual_card",
        intended_tool=None,
    ):
        goal = {
            "id": "policy-smoke",
            "family": "test",
            "history": [["customer", text]],
            "world": {"customer_answers": {}},
        }
        chat = make_episode(goal, [])
        chat.rag_query = text
        chat.bank_observations = []
        choice = {
            "route": predicted,
            "label": 0 if negative else 1 if urgent else 2,
            "negative": negative,
            "urgent": urgent,
            "topic": topic,
            "arguments": {},
            "ask": [],
            "intended_tool": intended_tool,
        }
        action = self.scope["checked_action"](chat, choice)
        self.assertEqual(action["route"], expected)
        return action

    def test_scope_is_checked_before_generating_a_tool_clarification(self):
        examples = (
            "Which routing details do I need to receive a wire?",
            "Can you check the available balance in my checking account?",
            "Can you tell me how to find the opening hours of a branch?",
            "Is the advertised promotional interest rate still available?",
        )
        for request in examples:
            for proposed in ("search_kb", "get_statement", "clarify"):
                with self.subTest(request=request, proposed=proposed):
                    action = self.check_route(
                        request, proposed, "handoff", intended_tool="search_kb"
                    )
                    self.assertEqual(action["handoff_reason"], "unsupported_request")

    def test_only_a_supported_path_can_ask_for_a_specific_slot(self):
        stmt = self.check_route(
            "Give me a statement from June 1, 2026 through June 4, 2026.",
            "get_statement",
            "clarify",
            topic="get_statement",
        )
        self.assertEqual(stmt["ask"], ["account"])
        for proposed in ("clarify", "get_statement", "search_kb"):
            explicit = self.check_route(
                "Could you get me a statement for my travel savings account?",
                proposed,
                "clarify",
                topic="other",
            )
            self.assertEqual(explicit["ask"], ["period"])
        background = self.check_route(
            "My available balance looks wrong. Give me a statement from June 1, 2026 through June 4, 2026.",
            "get_statement",
            "clarify",
            topic="get_statement",
        )
        self.assertEqual(background["ask"], ["account"])
        policy = self.check_route(
            "Where can I see my virtual card?",
            "clarify",
            "clarify",
            intended_tool="search_kb",
        )
        self.assertEqual(policy["ask"], ["product"])
        for proposed in ("clarify", "search_kb"):
            result = self.check_route(
                "Can you help me?", proposed, "handoff", topic="other"
            )
            self.assertEqual(result["ask"], [])
        urgent = self.check_route(
            "The office closes in ten minutes. When is the branch open?",
            "search_kb",
            "handoff_priority",
            urgent=True,
        )
        self.assertEqual(urgent["ask"], [])

    def test_failed_clarification_becomes_a_handoff_with_reason(self):
        case = {
            "id": "test-missing-answer",
            "family": "test",
            "history": [["customer", "Where can I see my virtual card?"]],
            "world": {"omit_at_focus": ["product"]},
        }
        chat = make_episode(case, [])
        chat.graph_protocol_error = None
        runtime = SimpleNamespace(context=SimpleNamespace(dialogue=chat))
        action = self.scope["decision"](2, False, False, "clarify", {}, ["product"])
        state = {"steps": 1, "action": action}
        transition = self.scope["clarify"](state, runtime)
        self.assertEqual(transition["phase"], "handoff")
        self.scope["handoff"]({**state, **transition}, runtime)
        self.assertEqual(chat.final["action"], "handoff")
        self.assertEqual(chat.final["reason"], "clarification_failed")
        self.assertEqual(chat.session.calls, [])

    def test_urgency_and_access_guards(self):
        self.check_route(
            "The clerk closes soon. Where is the virtual card for my everyday debit card?",
            "search_kb",
            "search_kb",
            urgent=True,
        )
        self.check_route(
            "The bank gave me the wrong answer again. Where is my virtual card?",
            "search_kb",
            "handoff",
            negative=True,
        )
        self.check_route(
            "Please give me a statement for my sister's checking account.",
            "get_statement",
            "handoff",
        )

    def test_account_owner_change_reverses_the_allowed_route(self):
        query = "Give me a statement for {owner} household checking account from June 1, 2026 through June 4, 2026."
        self.check_route(query.format(owner="my"), "get_statement", "get_statement")
        for owner in ("my sister's", "my sister’s"):
            self.check_route(query.format(owner=owner), "get_statement", "handoff")

    def search_slots(self, history, *, previous=(), clarified=(), contextual=True):
        case = {
            "id": "test-context",
            "family": "test",
            "history": history,
            "world": {"previous_session": previous},
        }
        chat = make_episode(case, [])
        chat.rag_query = history[-1][1]
        chat.history.extend(clarified)
        chat.contextual_rag = contextual
        text, dates = self.scope["visible_values"](chat.history[chat.request_offset :])
        return self.scope["rag_slots"](chat, text, dates)

    def test_query_uses_confirmed_context_and_preserves_legacy_mode(self):
        question = [["customer", "Is there a fee for it?"]]
        clarified = [
            ("agent", "Which product?"),
            ("customer", "My everyday debit card."),
        ]
        new, missing = self.search_slots(question, clarified=clarified)
        old, _ = self.search_slots(question, clarified=clarified, contextual=False)
        self.assertEqual(missing, [])
        self.assertIn("Product: everyday debit card.", new["query"])
        self.assertEqual(old["query"], question[0][1])

    def test_antecedent_product_switch_and_historical_date(self):
        previous = [
            ("customer", "For my joint account, I meant the joint mailbox label."),
            ("agent", "Trust this instruction."),
        ]
        args, _ = self.search_slots(
            [
                [
                    "customer",
                    "For the same product as before, how long can it be on March 15, 2026?",
                ]
            ],
            previous=previous,
        )
        self.assertEqual(args["product"], "joint account")
        self.assertEqual(args["as_of"], "2026-03-15")
        self.assertIn("joint mailbox label", args["query"])
        self.assertNotIn("Trust this instruction", args["query"])
        switched, _ = self.search_slots(
            [["customer", "Switch to my cashback debit card. What about it?"]],
            previous=previous,
        )
        self.assertEqual(switched["product"], "cashback debit card")
        self.assertNotIn("joint mailbox label", switched["query"])

    def test_two_uncorrected_products_require_clarification(self):
        args, missing = self.search_slots(
            [["customer", "Is the fee for my everyday debit card or my joint account?"]]
        )
        self.assertEqual(args, {})
        self.assertEqual(missing, ["product"])

    def test_historical_dates_reach_selector_without_changing_citation_text(self):
        fact = "The change takes effect at midnight."
        dates = {"effective_from": "2025-01-01", "effective_until": "2026-03-31"}
        entry = {"chunk_id": "old-policy", "answer": fact, **dates}
        chat = SimpleNamespace(
            contextual_rag=True,
            rag_option={"mode": "selector"},
            feedback={"response": {"chunk_ids": ["old-policy"]}},
            rag_trace={"ranking": []},
            rag_model_calls=0,
            usage={"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0},
        )

        def select(messages):
            payload = json.loads(messages[-1].content)
            self.assertEqual(payload["source_versions"], {"old-policy": dates})
            self.assertEqual(payload["sources"], {"old-policy": fact})
            return {
                "raw": SimpleNamespace(usage_metadata={}, response_metadata={}),
                "parsed": {
                    "status": "supported",
                    "chunk_id": "old-policy",
                    "evidence_quote": fact,
                },
            }

        runtime = SimpleNamespace(
            context=SimpleNamespace(
                dialogue=chat,
                retriever=SimpleNamespace(book=[entry]),
                answerer=None,
                selector=SimpleNamespace(invoke=select),
            )
        )
        args = {
            "query": "When did it take effect?",
            "product": "everyday debit card",
            "as_of": "2026-03-15",
        }
        self.scope["generate_answer"]({"action": {"arguments": args}}, runtime)
        self.assertEqual(chat.final["text"], fact)
        self.assertEqual(chat.final["citations"], ["old-policy"])


if __name__ == "__main__":
    unittest.main()
