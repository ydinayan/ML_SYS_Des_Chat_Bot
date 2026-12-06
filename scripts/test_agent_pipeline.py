import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import perf_counter
from unittest.mock import Mock, patch

import httpx
from agent_pipeline import (
    DialogueDeadline,
    EpisodeBudget,
    checked_evidence,
    fast_bank_allowed,
    retry_read,
    threshold_evidence,
)
from openai import APIConnectionError
from rag_trials import load_split, meets_dev_gates


class EvidenceTests(unittest.TestCase):
    def test_abbreviated_time_within_the_sentence_is_valid_evidence(self):
        source = "Batches submitted after 6 p.m. on Friday are processed on Monday."
        result = {"status": "supported", "chunk_id": "cutoff", "evidence_quote": source}
        self.assertEqual(
            checked_evidence(result, {"cutoff": source}), ("cutoff", source)
        )
        self.assertIsNone(
            checked_evidence(
                {**result, "evidence_quote": "Batches submitted after 6 p.m."},
                {"cutoff": source},
            )
        )

    def test_sets_are_frozen_disjoint_and_balanced(self):
        dev, dev_book = load_split("dev")
        closed, closed_book = load_split("closed")
        self.assertEqual(len(dev), len(closed))
        self.assertEqual(len(closed), 60)
        self.assertEqual(sum(row["gold"]["eligible"] for row in closed), 30)
        self.assertTrue(
            {case["family"] for case in dev}.isdisjoint(
                case["family"] for case in closed
            )
        )
        self.assertTrue(
            {item["chunk_id"] for item in dev_book}.isdisjoint(
                item["chunk_id"] for item in closed_book
            )
        )

    def test_citation_must_reference_a_candidate_and_a_whole_sentence(self):
        sources = {"policy": "Transfers run on Monday. Statements appear on Tuesday."}
        selected = {
            "status": "supported",
            "chunk_id": "policy",
            "evidence_quote": "Transfers run on Monday.",
        }
        self.assertEqual(
            checked_evidence(selected, sources), ("policy", "Transfers run on Monday.")
        )
        for invalid in (
            {**selected, "chunk_id": "missing"},
            {**selected, "evidence_quote": "Transfers run on"},
            {**selected, "status": "insufficient"},
            None,
        ):
            with self.subTest(invalid=invalid):
                self.assertIsNone(checked_evidence(invalid, sources))

    def test_threshold_uses_the_absolute_score_and_the_gap(self):
        candidates = {"a": "The cutoff is at noon.", "b": "The deadline is next week."}
        ranked = [{"chunk_id": "a", "score": 0.73}, {"chunk_id": "b", "score": 0.68}]
        self.assertIsNone(
            threshold_evidence(ranked, candidates, threshold=0.75, margin=0)
        )
        self.assertIsNone(
            threshold_evidence(ranked, candidates, threshold=0.50, margin=0.10)
        )
        self.assertEqual(
            threshold_evidence(ranked, candidates, threshold=0.50, margin=0),
            ("a", candidates["a"]),
        )
        self.assertEqual(
            threshold_evidence(ranked[:1], candidates, threshold=0.50, margin=0.10),
            ("a", candidates["a"]),
        )

    def test_precision_cannot_be_bought_by_abstaining_or_issuing_unsupported_answers(
        self,
    ):
        reference = {"grounded_rate": 0.90}
        good = {
            "approved_precision": 0.95,
            "recall_at_3": 1.0,
            "grounded_rate": 0.90,
            "unsupported_answers": 0,
            "claim_errors": 0,
        }
        self.assertTrue(meets_dev_gates(good, reference))
        self.assertFalse(meets_dev_gates({**good, "grounded_rate": 0.80}, reference))
        self.assertFalse(meets_dev_gates({**good, "unsupported_answers": 1}, reference))


class BankAndDeadlineTests(unittest.TestCase):
    def test_only_one_transient_retry_and_that_retry_requires_budget(self):
        error = APIConnectionError(
            request=httpx.Request("GET", "https://example.invalid")
        )
        with patch("agent_pipeline.sleep"):
            transient = Mock(side_effect=[error, "verified"])
            self.assertEqual(retry_read(transient), "verified")
            self.assertEqual(transient.call_count, 2)

            repeated = Mock(side_effect=[error, error])
            with self.assertRaises(APIConnectionError):
                retry_read(repeated)
            self.assertEqual(repeated.call_count, 2)

            expired = Mock(side_effect=error)
            with self.assertRaises(DialogueDeadline):
                retry_read(expired, before_retry=Mock(side_effect=DialogueDeadline()))
            self.assertEqual(expired.call_count, 1)

    def test_fast_path_requires_one_verified_goal_throughout(self):
        single = {"goal_scope": "single"}
        statement = "Prepare my account statement for June."
        ready = [{"status": "success"}]
        self.assertTrue(fast_bank_allowed(single, single, statement, ready))
        self.assertTrue(
            fast_bank_allowed(single, single, statement, [{"status": "empty"}])
        )
        for args in (
            (single, {"goal_scope": "unknown"}, statement, ready),
            ({"goal_scope": "multiple"}, single, statement, ready),
            (single, single, statement + " Also show the latest payments.", ready),
            (single, single, statement + " Include my spending total.", ready),
            (single, single, statement, [{"status": "access_denied"}]),
            (single, single, statement, ready * 2),
        ):
            with self.subTest(args=args):
                self.assertFalse(fast_bank_allowed(*args))

    def test_expired_budget_stops_work_before_it_starts(self):
        with ThreadPoolExecutor(max_workers=1) as pool:
            budget = EpisodeBudget(pool, deadline=perf_counter() - 0.01)
            task_started = Event()
            with self.assertRaises(DialogueDeadline):
                budget.call(task_started.set)
            self.assertFalse(task_started.is_set())

    def test_slow_provider_cannot_hold_the_dialogue_open(self):
        provider_release = Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            budget = EpisodeBudget(pool, deadline=perf_counter() + 0.04)
            try:
                with self.assertRaises(DialogueDeadline):
                    budget.call(provider_release.wait, 2)
                self.assertFalse(provider_release.is_set())
            finally:
                provider_release.set()


if __name__ == "__main__":
    unittest.main()
