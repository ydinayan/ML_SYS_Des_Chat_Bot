import json
import os
import unittest
from contextlib import ExitStack
from unittest.mock import AsyncMock, Mock, patch

from agent_pipeline import DialogueDeadline
from fastapi.testclient import TestClient
from finance_api import app
from finance_io import ROOT
from finance_runtime import BOOK
from langchain_core.messages import AIMessage
from load_test_finance import CASES, run_level, summarize
from mvp_evaluation import load_closed
from openai import OpenAIError
from sklearn.feature_extraction.text import TfidfVectorizer
from test_inference_regression import DENIALS, FOLLOWUPS
from validate_finance_mvp import load_notebook


class LocalTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(
            patch.dict(
                os.environ,
                {
                    "FINANCE_BACKEND": "baseline",
                    "FINANCE_BASELINE_PATH": str(ROOT / "requirements-agent.txt"),
                },
            )
        )
        self.load = stack.enter_context(patch("finance_inference.joblib.load"))
        stack.enter_context(
            patch(
                "finance_runtime.predict_labels", return_value=([2], [[False], [False]])
            )
        )
        self.client = stack.enter_context(TestClient(app))

    def test_validation_does_not_echo_input_or_accept_permissions(self):
        for body in [
            {"message": " "},
            {"message": "private", "authorized": True},
            {"message": "private", "history": [{"role": "system", "text": "test"}]},
            {"message": "x" * 1001},
        ]:
            response = self.client.post("/predict", json=body)
            self.assertEqual(response.status_code, 422)
            self.assertNotIn("private", response.text)

    def test_tools_and_isolation(self):
        self.assertEqual(self.client.get("/health").json()["backend"], "baseline")
        for i in [0, 1, 2, 3, 4, 5, 9]:
            message, expected = CASES[i]
            response = self.client.post("/predict", json={"message": message})
            self.assertEqual(response.status_code, 200)
            for key, value in expected.items():
                self.assertEqual(response.json()[key], value)
        self.load.assert_called_once()

    def test_followup_requires_explicit_details_for_this_goal(self):
        query = {
            "message": "Get me a statement.",
            "history": [{"role": "customer", "text": CASES[2][0]}],
        }

        def ask():
            return self.client.post("/predict", json=query).json()

        self.assertEqual(ask()["action"], "clarify")
        query["clarification"] = "I'm not sure."
        self.assertEqual(ask()["reason"], "clarification_failed")
        query["clarification"] = (
            "For household checking from October 1, 2026 to October 15, 2026."
        )
        self.assertEqual(ask()["action"], "report_result")

    def test_third_party_is_rejected(self):
        response = self.client.post(
            "/predict", json={"message": "Get my friend's statement."}
        )
        self.assertEqual(response.json()["reason"], "third_party")
        self.assertEqual(response.json()["tools"], [])


class LoadTests(unittest.IsolatedAsyncioTestCase):
    async def test_no_paid_traffic_in_baseline_test(self):
        client = AsyncMock()
        client.get.return_value = Mock()
        client.get.return_value.json.return_value = {"backend": "agent"}
        with patch("load_test_finance.httpx.AsyncClient") as factory:
            factory.return_value.__aenter__.return_value = client
            with self.assertRaisesRegex(RuntimeError, "baseline"):
                await run_level(8000, 4, 5000, "baseline", 40)
        client.post.assert_not_awaited()

    def test_metrics_separate_errors_and_only_time_successes(self):
        stats = summarize(
            2, [("ok", 10), ("ok", 20), ("http_500", 1), ("mismatch_case_2", 2)], 2
        )
        self.assertEqual(stats["technical_errors"], 1)
        self.assertEqual(stats["mismatches"], 1)
        self.assertEqual(stats["success_rps"], 1)
        self.assertEqual(stats["p95_ms"], 20)


class AgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch("tiktoken.encoding_for_model"):
            cls.runtime = load_notebook()

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.planner = Mock()
        self.selector = Mock()
        self.retriever = Mock(book=BOOK)
        runtime = {
            **self.runtime,
            "create_model": Mock(),
            "create_planner": Mock(return_value=self.planner),
            "create_answer_tools": Mock(return_value=(None, self.selector)),
            "RagIndex": Mock(),
        }
        runtime["RagIndex"].create.return_value = self.retriever
        stack.enter_context(patch.dict(os.environ, FINANCE_BACKEND="agent"))
        stack.enter_context(patch("finance_inference.read_key", return_value="demo"))
        stack.enter_context(
            patch("validate_finance_mvp.load_notebook", return_value=runtime)
        )
        self.client = stack.enter_context(TestClient(app))

    def propose(self, tool, question, **extra):
        args = {
            "label": 2,
            "urgent": False,
            "negative": False,
            "goal_scope": "single",
            "topic": "virtual_card" if tool == "search_kb" else tool,
            **dict.fromkeys(self.runtime["RAG_FIELDS"][tool], "untrusted"),
        }
        self.planner.invoke.return_value = AIMessage(
            content="", tool_calls=[{"id": "test", "name": tool, "args": args}]
        )
        return self.client.post("/predict", json={"message": question, **extra}).json()

    def test_graph_followups(self):
        for message, slot, answer, _, index, tool in FOLLOWUPS:
            with self.subTest(tool=tool):
                first = self.propose(tool, message)
                self.assertEqual(first["action"], "clarify")
                self.assertEqual((first["missing"], first["tools"]), ([slot], []))
                if tool == "search_kb":
                    chunk = next(
                        c for c in BOOK if c["chunk_id"] == "kb-virtual-card-v2"
                    )
                    self.retriever.search.return_value = (
                        [chunk],
                        [{"chunk_id": chunk["chunk_id"], "score": 1}],
                    )
                    self.selector.invoke.return_value = {
                        "raw": AIMessage(content=""),
                        "parsed": {
                            "status": "supported",
                            "chunk_id": chunk["chunk_id"],
                            "evidence_quote": chunk["answer"],
                        },
                    }
                body = self.propose(tool, message, clarification=answer)
                expected = CASES[index][1]
                self.assertEqual(body["action"], expected["action"])
                self.assertEqual(body["text"], expected["text"])
                self.assertEqual(body["citations"], expected.get("citations", []))
                self.assertIsNone(body["reason"])
                self.assertEqual(body["tools"], [{"name": tool, "status": "success"}])

    def test_graph_rejects_bad_goals(self):
        for message, reason in DENIALS:
            with self.subTest(reason=reason):
                body = self.propose("get_statement", message)
                self.assertEqual(body["action"], "handoff")
                self.assertEqual(body["citations"], [])
                self.assertEqual((body["reason"], body["tools"]), (reason, []))
        self.planner.invoke.assert_not_called()

    def test_deadline(self):
        self.planner.invoke.side_effect = DialogueDeadline()
        result = self.propose("get_statement", CASES[2][0])
        self.assertEqual(
            (result["reason"], result["tools"]), ("dialogue_time_budget", [])
        )

    def test_urgent_missing_evidence(self):
        self.retriever.search.return_value = ([], [])

        def urgent(messages):
            proposal = self.planner.invoke.return_value
            proposal.tool_calls[0]["args"]["urgent"] = True
            return proposal

        self.planner.invoke.side_effect = urgent
        result = self.propose("search_kb", CASES[0][0])
        self.assertEqual(result["action"], "handoff_priority")
        self.assertEqual(result["reason"], "empty")

    def test_checked_profile_without_provider(self):
        runtime = self.runtime
        profile = runtime["active_profile"]()
        self.assertEqual(
            profile, json.loads(runtime["PROFILE_LOCK"].read_text(encoding="utf-8"))
        )
        with patch.dict(runtime, graph_policy_fingerprint=lambda: "changed"):
            with self.assertRaisesRegex(ValueError, "stale"):
                runtime["active_profile"]()

    def test_ranking_with_similar_articles_and_cutover(self):
        _, book = load_closed()
        vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        vectors = vectorizer.fit_transform([row["question"] for row in book]).toarray()
        provider = Mock()
        provider.embed_query.side_effect = lambda text: vectorizer.transform(
            [text]
        ).toarray()[0]
        index = self.runtime["RagIndex"](provider, vectors, book, 0)
        for day, version in [("2026-03-31", "v1"), ("2026-04-01", "v2")]:
            _, ranking = index.search(
                "where to view the virtual card in the app", "everyday debit card", day
            )
            self.assertEqual(
                [row["chunk_id"] for row in ranking],
                [f"kb-virtual-card-{version}", "kb-virtual-card-v2-reference"],
            )

    def test_clarify_stops_before_simulation(self):
        history = [{"role": "customer", "text": CASES[2][0]}]
        goal = "Please get me a statement."
        reply = self.propose("get_statement", goal, history=history)
        self.assertEqual(reply["action"], "clarify")
        self.assertEqual(reply["missing"], ["account", "period"])
        self.assertEqual(reply["tools"], [])
        failed = self.propose(
            "get_statement", goal, history=history, clarification="I'm not sure."
        )
        self.assertEqual(failed["action"], "handoff")
        self.assertEqual(failed["reason"], "clarification_failed")
        self.assertEqual(failed["tools"], [])
        self.planner.invoke.assert_called_once()

    def test_graph_uses_checked_bank_arguments(self):
        reply = self.propose("sum_expenses", CASES[4][0])
        self.assertEqual(reply["text"], CASES[4][1]["text"])

    def test_provider_failure_has_no_internal_details(self):
        self.planner.invoke.side_effect = OpenAIError("private diagnostic")
        response = self.client.post("/predict", json={"message": CASES[0][0]})
        self.assertEqual(response.json()["reason"], "model_or_api_error")
        self.assertEqual(response.json()["action"], "handoff")
        self.assertNotIn("private diagnostic", response.text)

    def test_graph_only_returns_verified_evidence(self):
        chunk = next(item for item in BOOK if item["chunk_id"] == "kb-virtual-card-v2")
        self.retriever.search.return_value = (
            [chunk],
            [{"chunk_id": chunk["chunk_id"], "score": 1.0}],
        )
        for quote, expected in [
            (chunk["answer"], "answer_from_kb"),
            ("Invented.", "handoff"),
        ]:
            self.selector.invoke.return_value = {
                "raw": AIMessage(content=""),
                "parsed": {
                    "status": "supported",
                    "chunk_id": chunk["chunk_id"],
                    "evidence_quote": quote,
                },
            }
            reply = self.propose("search_kb", CASES[0][0])
            self.assertEqual(reply["action"], expected)
            self.assertNotIn("Invented", reply["text"])
