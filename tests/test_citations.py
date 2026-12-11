"""Unit tests for Slice 5 structured generation, deterministic citation verification, and bounded retry."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

from enterprise_search.config import Settings
from enterprise_search.generation import (
    extract_inline_chunk_nums,
    generate_answer,
    verify_generation,
)
from enterprise_search.schemas import RetrievedChunk, StructuredGeneration


def _make_settings(citation_max_retries: int = 1) -> Settings:
    return Settings(
        gemini_api_key="test-key",
        citation_max_retries=citation_max_retries,
    )


def _make_chunks(count: int = 3) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            doc_id=f"doc_{i}",
            chunk_index=0,
            source_type="confluence",
            title=f"Doc {i}",
            text=f"Detailed evidence for chunk {i} covering deployment policy.",
            score=0.9 - i * 0.1,
            section=f"Section {i}",
        )
        for i in range(1, count + 1)
    ]


class _FakeModels:
    def __init__(self, payloads: list[dict | str]) -> None:
        self._payloads = list(payloads)
        self.calls: list[dict] = []

    def generate_content(self, **kwargs) -> SimpleNamespace:
        self.calls.append(kwargs)
        item = self._payloads.pop(0)
        text = item if isinstance(item, str) else json.dumps(item)
        return SimpleNamespace(text=text)


class _FakeGenaiClient:
    def __init__(self, payloads: list[dict | str]) -> None:
        self.models = _FakeModels(payloads)


class TestCitationVerification(unittest.TestCase):
    """Deterministic verification and extraction unit tests."""

    def test_ignores_non_numeric_brackets_like_jira_keys(self) -> None:
        nums = extract_inline_chunk_nums("Ticket [ENG-412] was fixed in rollout [2] and [1, 2].")
        self.assertEqual(nums, [2, 1])

        chunks = _make_chunks(2)
        client = _FakeGenaiClient(
            [
                {
                    "answer": "Ticket [ENG-412] was fixed in rollout [2].",
                    "cited_chunk_nums": [2],
                    "abstained": False,
                    "abstention_reason": None,
                }
            ]
        )
        res = generate_answer("What happened to ENG-412?", chunks, client, _make_settings())
        self.assertTrue(res.verification.is_valid)
        self.assertEqual([c.chunk_num for c in res.citations], [2])
        self.assertEqual(res.citations[0].doc_id, "doc_2")

    def test_first_pass_valid_grounded_answer(self) -> None:
        chunks = _make_chunks(3)
        client = _FakeGenaiClient(
            [
                {
                    "answer": "Policy requires approval [1] and rollout checks [3].",
                    "cited_chunk_nums": [1, 3],
                    "abstained": False,
                    "abstention_reason": None,
                }
            ]
        )
        res = generate_answer("What does policy require?", chunks, client, _make_settings())
        self.assertFalse(res.abstained)
        self.assertIsNone(res.abstention_reason)
        self.assertTrue(res.verification.is_valid)
        self.assertEqual(res.verification.attempts, 1)
        self.assertFalse(res.verification.retried)
        self.assertFalse(res.verification.fallback_abstained)
        self.assertEqual([c.chunk_num for c in res.citations], [1, 3])
        self.assertEqual([c.doc_id for c in res.citations], ["doc_1", "doc_3"])
        self.assertEqual(res.citations[0].section, "Section 1")
        self.assertEqual(len(client.models.calls), 1)

    def test_first_pass_valid_abstention(self) -> None:
        chunks = _make_chunks(2)
        client = _FakeGenaiClient(
            [
                {
                    "answer": "The provided documents do not mention the blockchain address.",
                    "cited_chunk_nums": [],
                    "abstained": True,
                    "abstention_reason": "Context has no mention of any blockchain address.",
                }
            ]
        )
        res = generate_answer("What is the smart contract address?", chunks, client, _make_settings())
        self.assertTrue(res.abstained)
        self.assertEqual(res.abstention_reason, "Context has no mention of any blockchain address.")
        self.assertEqual(res.citations, [])
        self.assertTrue(res.verification.is_valid)
        self.assertEqual(res.verification.attempts, 1)
        self.assertFalse(res.verification.retried)

    def test_out_of_range_citation_triggers_retry_and_recovers(self) -> None:
        chunks = _make_chunks(2)
        client = _FakeGenaiClient(
            [
                {
                    "answer": "Deployment happens daily [9].",
                    "cited_chunk_nums": [9],
                    "abstained": False,
                    "abstention_reason": None,
                },
                {
                    "answer": "Deployment happens daily [1].",
                    "cited_chunk_nums": [1],
                    "abstained": False,
                    "abstention_reason": None,
                },
            ]
        )
        res = generate_answer("When do deployments happen?", chunks, client, _make_settings())
        self.assertTrue(res.verification.is_valid)
        self.assertTrue(res.verification.retried)
        self.assertEqual(res.verification.attempts, 2)
        self.assertFalse(res.abstained)
        self.assertEqual([c.chunk_num for c in res.citations], [1])
        self.assertEqual(len(client.models.calls), 2)
        self.assertIn("Violations to fix:", client.models.calls[1]["contents"])
        self.assertIn("out of valid range [1..2]", client.models.calls[1]["contents"])

    def test_mismatch_between_inline_and_declared_citations_retried(self) -> None:
        chunks = _make_chunks(3)
        client = _FakeGenaiClient(
            [
                {
                    "answer": "Confirmed in doc [1].",
                    "cited_chunk_nums": [1, 2],
                    "abstained": False,
                    "abstention_reason": None,
                },
                {
                    "answer": "Confirmed in doc [1] and [2].",
                    "cited_chunk_nums": [1, 2],
                    "abstained": False,
                    "abstention_reason": None,
                },
            ]
        )
        res = generate_answer("Is it confirmed?", chunks, client, _make_settings())
        self.assertTrue(res.verification.is_valid)
        self.assertTrue(res.verification.retried)
        self.assertEqual([c.chunk_num for c in res.citations], [1, 2])
        self.assertIn("Mismatch between inline citations", client.models.calls[1]["contents"])

    def test_uncited_non_abstained_answer_retried(self) -> None:
        chunks = _make_chunks(2)
        client = _FakeGenaiClient(
            [
                {
                    "answer": "Yes, it is supported.",
                    "cited_chunk_nums": [],
                    "abstained": False,
                    "abstention_reason": None,
                },
                {
                    "answer": "Yes, it is supported [2].",
                    "cited_chunk_nums": [2],
                    "abstained": False,
                    "abstention_reason": None,
                },
            ]
        )
        res = generate_answer("Is it supported?", chunks, client, _make_settings())
        self.assertTrue(res.verification.is_valid)
        self.assertTrue(res.verification.retried)
        self.assertEqual([c.chunk_num for c in res.citations], [2])

    def test_abstained_answer_with_inline_citation_retried(self) -> None:
        chunks = _make_chunks(2)
        client = _FakeGenaiClient(
            [
                {
                    "answer": "Not found in [1].",
                    "cited_chunk_nums": [],
                    "abstained": True,
                    "abstention_reason": "Not mentioned.",
                },
                {
                    "answer": "The provided documents do not mention this topic.",
                    "cited_chunk_nums": [],
                    "abstained": True,
                    "abstention_reason": "Topic is absent from the retrieved chunks.",
                },
            ]
        )
        res = generate_answer("Where is X?", chunks, client, _make_settings())
        self.assertTrue(res.verification.is_valid)
        self.assertTrue(res.verification.retried)
        self.assertTrue(res.abstained)
        self.assertEqual(res.citations, [])
        self.assertIn("Abstained response must not include citations", client.models.calls[1]["contents"])

    def test_both_attempts_fail_or_invalid_json_falls_back_safely(self) -> None:
        chunks = _make_chunks(2)
        client = _FakeGenaiClient(
            [
                "{not valid json",
                {
                    "answer": "Hallucinated ref [5].",
                    "cited_chunk_nums": [5],
                    "abstained": False,
                    "abstention_reason": None,
                },
            ]
        )
        res = generate_answer("What is the SLA?", chunks, client, _make_settings(citation_max_retries=1))
        self.assertFalse(res.verification.is_valid)
        self.assertTrue(res.verification.retried)
        self.assertEqual(res.verification.attempts, 2)
        self.assertTrue(res.verification.fallback_abstained)
        self.assertEqual(res.verification.invalid_chunk_nums, [5])
        self.assertTrue(res.abstained)
        self.assertEqual(res.citations, [])
        self.assertIn("Verification failed after 2 attempt(s)", res.abstention_reason or "")

    def test_empty_chunks_skips_llm_call(self) -> None:
        client = _FakeGenaiClient([])
        res = generate_answer("Anything?", [], client, _make_settings())
        self.assertTrue(res.abstained)
        self.assertTrue(res.verification.is_valid)
        self.assertEqual(res.verification.attempts, 0)
        self.assertFalse(res.verification.retried)
        self.assertEqual(res.citations, [])
        self.assertEqual(client.models.calls, [])

    def test_verify_generation_catches_missing_abstention_reason(self) -> None:
        out = StructuredGeneration(
            answer="Cannot answer.",
            cited_chunk_nums=[],
            abstained=True,
            abstention_reason="   ",
        )
        ok, violations, invalid = verify_generation(out, num_chunks=2)
        self.assertFalse(ok)
        self.assertEqual(invalid, [])
        self.assertIn("Abstained response must include a non-empty abstention_reason.", violations)
