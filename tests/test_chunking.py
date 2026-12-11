"""Unit and full-corpus tests for source-aware chunking."""

from __future__ import annotations

import unittest
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from enterprise_search.chunking import chunk_document, count_tokens, get_encoding
from enterprise_search.schemas import Document

CORPUS_PATH = Path("data/processed/corpus_subset.parquet")


class TestSourceAwareChunking(unittest.TestCase):
    """Verify each of the 4 source-aware chunking families and fixed baseline."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.encoding = get_encoding()

    def test_gmail_python_list_and_escaped_newlines(self) -> None:
        raw = repr([
            "From: Alice <alice@redwood.ai>\\nTo: bob@acme.com\\nDate: Tue, 4 May 2027 09:12:00 -0700\\nSubject: SLA Review\\n\\nHi Bob, please confirm P1 RTO is 4 hours.",
            "From: Bob <bob@acme.com>\\nTo: alice@redwood.ai\\nDate: Tue, 4 May 2027 10:00:00 -0700\\nSubject: Re: SLA Review\\n\\nConfirmed! P1 RTO is 4 hours and P2 is 24 hours.",
        ])
        doc = Document(
            doc_id="gmail_1",
            source_type="gmail",
            title="SLA Review",
            content=raw,
        )
        chunks = chunk_document(doc, strategy="source_aware", chunk_size=500, chunk_overlap=50, encoding=self.encoding)
        self.assertEqual(len(chunks), 1)
        c = chunks[0]
        self.assertEqual(c.chunking_strategy, "source_aware")
        self.assertIn("[GMAIL | SLA Review | Section: Emails 1-2/2]", c.text)
        self.assertEqual(c.author, "Alice <alice@redwood.ai>")
        self.assertEqual(c.timestamp, "Tue, 4 May 2027 09:12:00 -0700")
        self.assertEqual(c.metadata["message_indices"], [1, 2])
        self.assertEqual(len(c.metadata["participants"]), 2)
        self.assertNotIn("\\n", c.text)

    def test_slack_lowercase_handles_code_block_and_overlap(self) -> None:
        turns = [
            "ida: Quick triage request - Helio POC rotated keys and sees 401/429s.",
            "kevin: Can you paste the curl and headers?\n```bash\ncurl -i https://api.redwood.ai/v1/responses\n# keep: inside code block\n```",
            "ida: " + ("The customer confirmed staging canaries started failing at 13:05 UTC after key rotation. " * 12),
            "jess-docs: " + ("I updated the audit-log examples and opened PR 4199 for legal and security review. " * 12),
            "deploy-bot: auto-ack received and linked to incident channel.",
        ]
        doc = Document(
            doc_id="slack_1",
            source_type="slack",
            title="sales",
            content="\n\n".join(turns),
        )
        chunks = chunk_document(doc, strategy="source_aware", chunk_size=260, chunk_overlap=50, encoding=self.encoding)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(chunks[0].text.startswith("[SLACK | #sales]\n"))
        self.assertEqual(chunks[0].metadata["channel"], "sales")
        self.assertIn("ida", chunks[0].metadata["participants"])
        # Code block comment with colon should not become a participant
        all_participants = {p for c in chunks for p in c.metadata["participants"]}
        self.assertNotIn("# keep", all_participants)
        # Overlap check: boundary turn appears in consecutive chunks
        self.assertTrue(
            any(
                set(chunks[i].metadata["participants"]) & set(chunks[i + 1].metadata["participants"])
                for i in range(len(chunks) - 1)
            )
        )

    def test_jira_and_fireflies_structured_sections(self) -> None:
        jira_doc = Document(
            doc_id="jira_1",
            source_type="jira",
            title="Audit log export missing rollback event",
            content=(
                "description:\nNorthbridge reports rollback events missing from SIEM feed.\n\n"
                "resolution:\nAdded emit_audit_event call in RollbackHandler."
            ),
        )
        jira_chunks = chunk_document(jira_doc, strategy="source_aware", chunk_size=500, chunk_overlap=50, encoding=self.encoding)
        self.assertEqual(len(jira_chunks), 2)
        self.assertEqual(jira_chunks[0].section, "description")
        self.assertEqual(jira_chunks[1].section, "resolution")
        self.assertIn("[JIRA | Audit log export missing rollback event | Section: resolution]", jira_chunks[1].text)

        ff_plain = Document(
            doc_id="ff_1",
            source_type="fireflies",
            title="MedData security review",
            content=(
                "Meeting header\nDate: 2025-02-11\nOrganizer: Markus Klein\n\n"
                "Auto-summary (Fireflies)\n- Backups use envelope encryption.\n\n"
                "Action items\n- Share audit log retention spec."
            ),
        )
        ff_chunks = chunk_document(ff_plain, strategy="source_aware", chunk_size=500, chunk_overlap=50, encoding=self.encoding)
        self.assertEqual(len(ff_chunks), 3)
        self.assertEqual(ff_chunks[0].author, "Markus Klein")
        self.assertEqual(ff_chunks[0].timestamp, "2025-02-11")
        self.assertEqual([c.section for c in ff_chunks], ["Meeting header", "Auto-summary (Fireflies)", "Action items"])

    def test_confluence_wiki_and_google_drive_headings(self) -> None:
        conf_doc = Document(
            doc_id="conf_1",
            source_type="confluence",
            title="Model Rollout Comms",
            content="h1. Purpose\\nDefine rollout steps.\\n\\nh2. Definitions\\nSupport bridge means triage channel.",
        )
        conf_chunks = chunk_document(conf_doc, strategy="source_aware", chunk_size=500, chunk_overlap=50, encoding=self.encoding)
        self.assertEqual([c.section for c in conf_chunks], ["Purpose", "Definitions"])
        self.assertIn("[CONFLUENCE | Model Rollout Comms | Section: Definitions]", conf_chunks[1].text)

        gd_doc = Document(
            doc_id="gd_1",
            source_type="google_drive",
            title="Kernel lattice weekly",
            content=(
                "Date: 2026-03-12\nMeeting owners: Priya Natarajan\n\n"
                "Purpose\n- Capture scheduler progress.\n\n"
                "Summary\n- Lattice scheduler merged to feature branch."
            ),
        )
        gd_chunks = chunk_document(gd_doc, strategy="source_aware", chunk_size=500, chunk_overlap=50, encoding=self.encoding)
        self.assertGreaterEqual(len(gd_chunks), 2)
        sections = [c.section for c in gd_chunks]
        self.assertIn("Purpose", sections)
        self.assertIn("Summary", sections)
        self.assertEqual(gd_chunks[0].timestamp, "2026-03-12")
        self.assertEqual(gd_chunks[0].author, "Priya Natarajan")

    def test_fixed_strategy_preserved(self) -> None:
        doc = Document(doc_id="d1", source_type="jira", title="Title", content="word " * 600)
        chunks = chunk_document(doc, strategy="fixed", chunk_size=500, chunk_overlap=50, encoding=self.encoding)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0].chunking_strategy, "fixed")
        self.assertIsNone(chunks[0].section)

    def test_full_corpus_source_aware_invariants(self) -> None:
        self.assertTrue(CORPUS_PATH.exists(), f"Missing corpus file: {CORPUS_PATH}")
        rows = pq.read_table(CORPUS_PATH, columns=["doc_id", "source_type", "title", "content"]).to_pylist()
        self.assertEqual(len(rows), 1950)

        by_source: dict[str, list] = defaultdict(list)
        docs_by_source: dict[str, set[str]] = defaultdict(set)
        gmail_docs_with_meta: set[str] = set()
        slack_docs_with_meta: set[str] = set()

        for row in rows:
            doc = Document(
                doc_id=str(row["doc_id"]),
                source_type=str(row.get("source_type") or "unknown"),
                title=str(row.get("title") or "").strip(),
                content=str(row.get("content") or "").strip(),
            )
            chunks = chunk_document(doc, strategy="source_aware", chunk_size=500, chunk_overlap=50, encoding=self.encoding)
            self.assertGreaterEqual(len(chunks), 1, f"Doc {doc.doc_id} produced 0 chunks")
            docs_by_source[doc.source_type].add(doc.doc_id)

            for idx, chunk in enumerate(chunks):
                self.assertEqual(chunk.chunk_index, idx)
                self.assertTrue(chunk.text.strip(), f"Empty chunk text for {doc.doc_id}")
                toks = count_tokens(chunk.text, self.encoding)
                self.assertLessEqual(
                    toks,
                    600,
                    f"Chunk {doc.doc_id}#{idx} ({doc.source_type}) exceeded token limit: {toks}",
                )
                by_source[doc.source_type].append(chunk)
                if doc.source_type == "gmail" and chunk.author and chunk.timestamp:
                    gmail_docs_with_meta.add(doc.doc_id)
                if (
                    doc.source_type == "slack"
                    and chunk.metadata.get("channel") is not None
                    and len(chunk.metadata.get("participants", [])) > 0
                ):
                    slack_docs_with_meta.add(doc.doc_id)

        gmail_rate = len(gmail_docs_with_meta) / len(docs_by_source["gmail"])
        self.assertGreaterEqual(gmail_rate, 0.85, f"Gmail metadata rate too low: {gmail_rate:.2%}")

        slack_rate = len(slack_docs_with_meta) / len(docs_by_source["slack"])
        self.assertEqual(slack_rate, 1.0, f"Slack metadata rate < 100%: {slack_rate:.2%}")

        for src in ("jira", "linear", "github", "hubspot", "fireflies"):
            sec_rate = sum(1 for c in by_source[src] if c.section) / len(by_source[src])
            self.assertGreaterEqual(sec_rate, 0.90, f"{src} section rate too low: {sec_rate:.2%}")


if __name__ == "__main__":
    unittest.main()
