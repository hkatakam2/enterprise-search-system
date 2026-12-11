"""Grounded answer generation with structured outputs, deterministic citation verification, and bounded retry."""

from __future__ import annotations

import re
import time

from google import genai
from google.genai import types
from pydantic import ValidationError

from enterprise_search.clients import retry_on_transient_error
from enterprise_search.config import Settings
from enterprise_search.schemas import (
    Citation,
    CitationVerification,
    GenerationResult,
    RetrievedChunk,
    StructuredGeneration,
)
from enterprise_search.tracing import get_tracer

SYSTEM_INSTRUCTION = (
    "You are an enterprise search assistant for Redwood Inference. "
    "Answer the user's question using ONLY the numbered context chunks provided below, "
    "and return a JSON object matching the StructuredGeneration schema.\n\n"
    "Rules:\n"
    "1. Cite supporting chunks inline in `answer` using bracketed 1-based numbers like [1] or [2] "
    "(write [1], [2] separately — never use ranges like [1-3]).\n"
    "2. Set `cited_chunk_nums` to the exact list of 1-based chunk numbers cited inline in `answer`.\n"
    "3. Only set `abstained=true` when the provided context genuinely lacks the information needed to answer. "
    "When `abstained=true`, set `cited_chunk_nums=[]`, omit any `[N]` citation markers from `answer`, "
    "and provide a concise `abstention_reason`.\n"
    "4. If the context supports a partial answer (for example on multi-part questions), answer what is "
    "supported with inline citations, briefly state what is missing, and keep `abstained=false`."
)

_BRACKET_GROUP_RE = re.compile(r"\[([0-9,\s]+)\]")


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks as numbered blocks for the LLM prompt."""
    sections: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        section_part = f", section: {chunk.section}" if chunk.section else ""
        sections.append(
            f"[{idx}] (doc_id: {chunk.doc_id}, source: {chunk.source_type}, title: {chunk.title}{section_part})\n"
            f"{chunk.text}"
        )
    return "\n\n---\n\n".join(sections)


def extract_inline_chunk_nums(answer: str) -> list[int]:
    """Extract deduplicated 1-based integer chunk numbers from inline [N] markers in order of appearance."""
    seen: set[int] = set()
    nums: list[int] = []
    for match in _BRACKET_GROUP_RE.finditer(answer):
        for raw_num in match.group(1).split(","):
            raw_num = raw_num.strip()
            if not raw_num.isdigit():
                continue
            num = int(raw_num)
            if num not in seen:
                seen.add(num)
                nums.append(num)
    return nums


def hydrate_citations(chunk_nums: list[int], chunks: list[RetrievedChunk]) -> list[Citation]:
    """Resolve valid 1-based chunk numbers into deduplicated Citation objects preserving order."""
    seen: set[int] = set()
    citations: list[Citation] = []
    for num in chunk_nums:
        if 1 <= num <= len(chunks) and num not in seen:
            seen.add(num)
            chunk = chunks[num - 1]
            snippet = " ".join(chunk.text.split())[:200]
            citations.append(
                Citation(
                    chunk_num=num,
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    source_type=chunk.source_type,
                    chunk_index=chunk.chunk_index,
                    snippet=snippet,
                    section=chunk.section,
                )
            )
    return citations


def extract_citations(answer: str, chunks: list[RetrievedChunk]) -> list[Citation]:
    """Parse inline [N] markers from the answer and resolve them to Citation objects."""
    return hydrate_citations(extract_inline_chunk_nums(answer), chunks)


def verify_generation(
    output: StructuredGeneration,
    num_chunks: int,
) -> tuple[bool, list[str], list[int]]:
    """Deterministically verify structured generation output against retrieved chunk bounds and citation rules."""
    violations: list[str] = []
    invalid_nums: set[int] = set()

    inline_nums = extract_inline_chunk_nums(output.answer)
    for num in inline_nums:
        if num < 1 or num > num_chunks:
            invalid_nums.add(num)
            violations.append(f"Inline citation [{num}] is out of valid range [1..{num_chunks}].")

    for num in output.cited_chunk_nums:
        if num < 1 or num > num_chunks:
            invalid_nums.add(num)
            violations.append(f"cited_chunk_nums entry {num} is out of valid range [1..{num_chunks}].")

    if not output.answer.strip():
        violations.append("Answer must not be empty.")

    if output.abstained:
        if inline_nums or output.cited_chunk_nums:
            violations.append("Abstained response must not include citations.")
        if not (output.abstention_reason and output.abstention_reason.strip()):
            violations.append("Abstained response must include a non-empty abstention_reason.")
    else:
        if not inline_nums:
            violations.append("Non-abstained answer must include at least one inline [N] citation.")
        if not output.cited_chunk_nums:
            violations.append("Non-abstained answer must list at least one chunk in cited_chunk_nums.")
        if inline_nums and output.cited_chunk_nums and set(inline_nums) != set(output.cited_chunk_nums):
            violations.append(
                f"Mismatch between inline citations {inline_nums} and cited_chunk_nums {output.cited_chunk_nums}."
            )

    return len(violations) == 0, violations, sorted(invalid_nums)


def _build_retry_prompt(base_prompt: str, previous_raw: str, violations: list[str]) -> str:
    """Append exact verification failures so the LLM can self-correct on retry."""
    violation_lines = "\n".join(f"- {v}" for v in violations)
    return (
        f"{base_prompt}\n\n"
        f"Your previous JSON response failed citation verification:\n"
        f"Previous response:\n{previous_raw}\n\n"
        f"Violations to fix:\n{violation_lines}\n\n"
        f"Return a corrected StructuredGeneration JSON response that fixes every violation."
    )


def generate_answer(
    query: str,
    chunks: list[RetrievedChunk],
    genai_client: genai.Client,
    settings: Settings,
) -> GenerationResult:
    """Generate a grounded structured answer, verify citations deterministically, and retry once if invalid."""
    tracer = get_tracer()

    with tracer.start_as_current_span("rag.generate") as span:
        span.set_attribute("generation.model", settings.gemini_model)
        span.set_attribute("generation.num_context_chunks", len(chunks))

        t0 = time.perf_counter()
        if not chunks:
            answer = "The provided documents do not contain information to answer this question."
            reason = "No relevant context chunks were retrieved."
            generate_ms = (time.perf_counter() - t0) * 1000.0
            verification = CitationVerification(is_valid=True, attempts=0, retried=False)
            span.set_attribute("generation.generate_ms", round(generate_ms, 2))
            span.set_attribute("generation.verify_ms", 0.0)
            span.set_attribute("generation.num_citations", 0)
            span.set_attribute("generation.abstained", True)
            span.set_attribute("generation.verification_valid", True)
            span.set_attribute("generation.attempts", 0)
            span.set_attribute("generation.retried", False)
            span.set_attribute("generation.fallback_abstained", False)
            return GenerationResult(
                answer=answer,
                citations=[],
                abstained=True,
                abstention_reason=reason,
                verification=verification,
                generate_ms=generate_ms,
                verify_ms=0.0,
            )

        context_block = format_context(chunks)
        base_prompt = f"Context:\n{context_block}\n\nQuestion: {query}\n\nReturn StructuredGeneration JSON:"

        max_attempts = 1 + max(0, settings.citation_max_retries)
        total_verify_ms = 0.0
        last_raw = ""
        last_violations: list[str] = []
        last_invalid_nums: list[int] = []
        attempts_made = 0

        for attempt in range(1, max_attempts + 1):
            attempts_made = attempt
            prompt = (
                base_prompt
                if attempt == 1
                else _build_retry_prompt(base_prompt, last_raw, last_violations)
            )

            response = retry_on_transient_error(
                lambda p=prompt: genai_client.models.generate_content(
                    model=settings.gemini_model,
                    contents=p,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        temperature=0.0,
                        response_mime_type="application/json",
                        response_schema=StructuredGeneration,
                    ),
                )
            )
            last_raw = (response.text or "").strip()

            with tracer.start_as_current_span("rag.verify_citations") as v_span:
                v_span.set_attribute("verification.attempt", attempt)
                tv0 = time.perf_counter()

                if not last_raw:
                    is_valid = False
                    last_violations = ["Empty response from model."]
                    last_invalid_nums = []
                    parsed: StructuredGeneration | None = None
                else:
                    try:
                        parsed = StructuredGeneration.model_validate_json(last_raw)
                    except ValidationError as exc:
                        is_valid = False
                        last_violations = [f"Schema validation error: {exc.errors()[0]['msg']}"]
                        last_invalid_nums = []
                        parsed = None
                    else:
                        is_valid, last_violations, last_invalid_nums = verify_generation(
                            parsed, len(chunks)
                        )

                attempt_verify_ms = (time.perf_counter() - tv0) * 1000.0
                total_verify_ms += attempt_verify_ms
                v_span.set_attribute("verification.is_valid", is_valid)
                v_span.set_attribute("verification.verify_ms", round(attempt_verify_ms, 2))
                v_span.set_attribute("verification.violation_count", len(last_violations))

            if is_valid and parsed is not None:
                citations = (
                    []
                    if parsed.abstained
                    else hydrate_citations(extract_inline_chunk_nums(parsed.answer), chunks)
                )
                generate_ms = (time.perf_counter() - t0) * 1000.0
                verification = CitationVerification(
                    is_valid=True,
                    attempts=attempt,
                    retried=attempt > 1,
                )
                span.set_attribute("generation.generate_ms", round(generate_ms, 2))
                span.set_attribute("generation.verify_ms", round(total_verify_ms, 2))
                span.set_attribute("generation.num_citations", len(citations))
                span.set_attribute("generation.abstained", parsed.abstained)
                span.set_attribute("generation.verification_valid", True)
                span.set_attribute("generation.attempts", attempt)
                span.set_attribute("generation.retried", attempt > 1)
                span.set_attribute("generation.fallback_abstained", False)
                return GenerationResult(
                    answer=parsed.answer.strip(),
                    citations=citations,
                    abstained=parsed.abstained,
                    abstention_reason=parsed.abstention_reason if parsed.abstained else None,
                    verification=verification,
                    generate_ms=generate_ms,
                    verify_ms=total_verify_ms,
                )

        generate_ms = (time.perf_counter() - t0) * 1000.0
        fallback_reason = f"Verification failed after {attempts_made} attempt(s): {'; '.join(last_violations)}"
        verification = CitationVerification(
            is_valid=False,
            attempts=attempts_made,
            retried=attempts_made > 1,
            violations=last_violations,
            invalid_chunk_nums=last_invalid_nums,
            fallback_abstained=True,
        )
        span.set_attribute("generation.generate_ms", round(generate_ms, 2))
        span.set_attribute("generation.verify_ms", round(total_verify_ms, 2))
        span.set_attribute("generation.num_citations", 0)
        span.set_attribute("generation.abstained", True)
        span.set_attribute("generation.verification_valid", False)
        span.set_attribute("generation.attempts", attempts_made)
        span.set_attribute("generation.retried", attempts_made > 1)
        span.set_attribute("generation.fallback_abstained", True)
        return GenerationResult(
            answer="I could not verify grounded citations for this answer from the provided documents.",
            citations=[],
            abstained=True,
            abstention_reason=fallback_reason,
            verification=verification,
            generate_ms=generate_ms,
            verify_ms=total_verify_ms,
        )
