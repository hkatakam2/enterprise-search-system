"""Source-aware and fixed-size chunking strategies for EnterpriseRAG-Bench."""

from __future__ import annotations

import ast
import re
from typing import Literal

import tiktoken

from enterprise_search.schemas import Chunk, Document

ChunkingStrategy = Literal["fixed", "source_aware"]

_DEFAULT_ENCODING_NAME = "cl100k_base"
_STRUCTURED_SOURCES = frozenset({"jira", "linear", "github", "hubspot", "fireflies"})
_HEADING_SOURCES = frozenset({"confluence", "google_drive"})

_SLACK_TURN_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._ ()-]{0,45}):\s+(.+)$")
_STRUCTURED_KEY_RE = re.compile(r"^([a-z][a-z0-9_]{1,30}):\s*$")
_FIREFLIES_PLAIN_HEADER_RE = re.compile(
    r"^(Meeting header|Auto-summary(?:\s*\(Fireflies\))?|Summary|Transcript|Action items|Next steps|Key decisions|Topics|Notes|Questions)\s*:?\s*$",
    re.IGNORECASE,
)
_MD_HEADING_RE = re.compile(r"^#{1,4}\s+(.+?)\s*#*$")
_WIKI_HEADING_RE = re.compile(r"^h[1-6]\.\s+(.+)$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_EMAIL_HEADER_RE = {
    "from": re.compile(r"^From:\s*(.+)$", re.MULTILINE | re.IGNORECASE),
    "to": re.compile(r"^To:\s*(.+)$", re.MULTILINE | re.IGNORECASE),
    "date": re.compile(r"^Date:\s*(.+)$", re.MULTILINE | re.IGNORECASE),
    "subject": re.compile(r"^Subject:\s*(.+)$", re.MULTILINE | re.IGNORECASE),
}
_DATE_META_RE = re.compile(r"^Date:\s*(.+)$", re.MULTILINE | re.IGNORECASE)
_AUTHOR_META_RE = re.compile(
    r"^(?:Meeting owners?|Organizer|Author|Owner|Reporter):\s*(.+)$",
    re.MULTILINE | re.IGNORECASE,
)


def get_encoding(encoding: tiktoken.Encoding | None = None) -> tiktoken.Encoding:
    """Return the provided tiktoken encoding or load cl100k_base."""
    return encoding if encoding is not None else tiktoken.get_encoding(_DEFAULT_ENCODING_NAME)


def normalize_text(text: str) -> str:
    """Normalize line endings and unescape literal backslash-n sequences when needed."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    if "\n" not in cleaned and "\\n" in cleaned:
        cleaned = cleaned.replace("\\n", "\n").replace("\\t", "\t")
    return cleaned.strip()


def count_tokens(text: str, encoding: tiktoken.Encoding) -> int:
    """Count BPE tokens for a string."""
    if not text:
        return 0
    return len(encoding.encode(text, disallowed_special=()))


def format_chunk_header(
    source_type: str,
    title: str,
    section: str | None = None,
) -> str:
    """Build a compact self-contained context header prepended to source-aware chunks."""
    src_upper = (source_type or "UNKNOWN").upper()
    clean_title = " ".join((title or "").split())
    if source_type == "slack":
        channel = clean_title.lstrip("#") or "unknown"
        return f"[{src_upper} | #{channel}]\n"

    parts = [src_upper]
    if clean_title:
        parts.append(clean_title)
    if section:
        parts.append(f"Section: {' '.join(section.split())}")
    return f"[{' | '.join(parts)}]\n"


def _token_window_split(
    text: str,
    encoding: tiktoken.Encoding,
    max_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    """Split text strictly by token windows (fallback when a unit exceeds max_tokens)."""
    tokens = encoding.encode(text, disallowed_special=())
    if not tokens:
        return []
    safe_overlap = min(overlap_tokens, max(0, max_tokens - 1))
    step = max(1, max_tokens - safe_overlap)
    chunks: list[str] = []
    for start in range(0, len(tokens), step):
        window = tokens[start : start + max_tokens]
        decoded = encoding.decode(window).strip()
        if decoded:
            chunks.append(decoded)
        if start + max_tokens >= len(tokens):
            break
    return chunks


def _split_atomic_units(text: str, separators: tuple[str, ...]) -> list[str]:
    """Split text into non-empty units using the first separator that splits it."""
    for sep in separators:
        if sep == "SENTENCE":
            parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text) if p.strip()]
        else:
            parts = [p.strip() for p in text.split(sep) if p.strip()]
        if len(parts) > 1:
            return parts
    return [text.strip()] if text.strip() else []


def recursive_split_text(
    text: str,
    encoding: tiktoken.Encoding,
    max_tokens: int,
    overlap_tokens: int = 50,
) -> list[str]:
    """Recursively split text on paragraphs, lines, sentences, then tokens."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if count_tokens(cleaned, encoding) <= max_tokens:
        return [cleaned]

    # Flatten oversized units recursively so packing works across clean boundaries
    def _decompose(segment: str, seps: tuple[str, ...]) -> list[str]:
        if count_tokens(segment, encoding) <= max_tokens:
            return [segment]
        if not seps:
            return _token_window_split(segment, encoding, max_tokens, overlap_tokens)
        sep = seps[0]
        parts = _split_atomic_units(segment, (sep,))
        if len(parts) <= 1:
            return _decompose(segment, seps[1:])
        out: list[str] = []
        for part in parts:
            if count_tokens(part, encoding) <= max_tokens:
                out.append(part)
            else:
                out.extend(_decompose(part, seps[1:]))
        return out

    units = _decompose(cleaned, ("\n\n", "\n", "SENTENCE"))
    if not units:
        return []

    unit_tokens = [count_tokens(u, encoding) for u in units]
    chunks: list[str] = []
    idx = 0
    n = len(units)

    while idx < n:
        end = idx
        current_tokens = 0
        while end < n:
            added = unit_tokens[end] + (1 if end > idx else 0)
            if end > idx and current_tokens + added > max_tokens:
                break
            current_tokens += added
            end += 1

        if end == idx:
            end = idx + 1

        chunk_body = "\n".join(units[idx:end]).strip()
        if chunk_body:
            chunks.append(chunk_body)

        if end >= n:
            break

        # Carry trailing units up to overlap_tokens while guaranteeing forward progress
        if overlap_tokens > 0:
            carry_tokens = 0
            new_idx = end
            while new_idx - 1 > idx:
                candidate = unit_tokens[new_idx - 1]
                if carry_tokens + candidate > overlap_tokens:
                    break
                carry_tokens += candidate + 1
                new_idx -= 1
            idx = new_idx if new_idx < end else end
        else:
            idx = end

    return chunks


def _body_budget(header: str, encoding: tiktoken.Encoding, chunk_size: int) -> int:
    """Compute remaining token budget for body content after prepending header."""
    return max(128, chunk_size - count_tokens(header, encoding))


def chunk_fixed(
    doc: Document,
    encoding: tiktoken.Encoding,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Naive Slice 1 fixed-size token-window chunking."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    title = (doc.title or "").strip()
    content = (doc.content or "").strip()
    full_text = f"{title}\n\n{content}".strip() if title else content
    pieces = _token_window_split(full_text, encoding, chunk_size, chunk_overlap)
    return [
        Chunk(
            doc_id=doc.doc_id,
            chunk_index=idx,
            source_type=doc.source_type,
            title=title,
            text=piece,
            chunking_strategy="fixed",
        )
        for idx, piece in enumerate(pieces)
    ]


def _extract_doc_level_meta(text: str) -> tuple[str | None, str | None]:
    """Extract optional document-level author and timestamp from leading lines."""
    head = "\n".join(text.splitlines()[:25])
    ts_match = _DATE_META_RE.search(head)
    author_match = _AUTHOR_META_RE.search(head)
    timestamp = ts_match.group(1).strip() if ts_match else None
    author = author_match.group(1).strip() if author_match else None
    return author, timestamp


def _parse_email_headers(email_text: str) -> dict[str, str]:
    """Extract From/To/Date/Subject headers from a single email message."""
    head = "\n".join(email_text.splitlines()[:15])
    headers: dict[str, str] = {}
    for key, pattern in _EMAIL_HEADER_RE.items():
        match = pattern.search(head)
        if match:
            headers[key] = match.group(1).strip()
    return headers


def _parse_gmail_messages(raw_content: str) -> list[str]:
    """Parse Gmail thread content from serialized Python list or raw From: blocks."""
    stripped = (raw_content or "").strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        try:
            parsed = ast.literal_eval(stripped)
            if isinstance(parsed, list):
                msgs = [normalize_text(str(item)) for item in parsed if str(item).strip()]
                if msgs:
                    return msgs
        except (SyntaxError, ValueError):
            pass

    normalized = normalize_text(stripped)
    parts = [p.strip() for p in re.split(r"(?=^From:\s)", normalized, flags=re.MULTILINE) if p.strip()]
    return parts if parts else ([normalized] if normalized else [])


def chunk_gmail(
    doc: Document,
    encoding: tiktoken.Encoding,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Chunk Gmail threads along email message boundaries with header metadata."""
    messages = _parse_gmail_messages(doc.content)
    if not messages:
        return []

    total_msgs = len(messages)
    parsed_msgs = [
        {"index": i + 1, "text": msg, "headers": _parse_email_headers(msg)}
        for i, msg in enumerate(messages)
    ]

    def _section_label(indices: list[int]) -> str:
        if len(indices) == 1:
            return f"Email {indices[0]}/{total_msgs}"
        return f"Emails {indices[0]}-{indices[-1]}/{total_msgs}"

    def _unique_participants(group: list[dict]) -> list[str]:
        seen: list[str] = []
        for item in group:
            sender = item["headers"].get("from")
            if sender and sender not in seen:
                seen.append(sender)
        return seen

    chunks: list[Chunk] = []
    idx = 0
    while idx < total_msgs:
        msg = parsed_msgs[idx]
        single_section = _section_label([msg["index"]])
        single_header = format_chunk_header(doc.source_type, doc.title, single_section)
        single_budget = _body_budget(single_header, encoding, chunk_size)

        # Handle an oversized single email by splitting it with a compact mini-header
        if count_tokens(msg["text"], encoding) > single_budget:
            hdrs = msg["headers"]
            mini_lines = [
                f"{label}: {hdrs[key]}"
                for key, label in (("from", "From"), ("date", "Date"), ("subject", "Subject"))
                if key in hdrs
            ]
            mini_header = ("\n".join(mini_lines) + "\n\n") if mini_lines else ""
            sub_budget = max(96, single_budget - count_tokens(mini_header, encoding))
            sub_parts = recursive_split_text(msg["text"], encoding, sub_budget, chunk_overlap)
            for part_idx, part in enumerate(sub_parts):
                body = f"{mini_header}{part}" if (part_idx > 0 and mini_header) else part
                sender = hdrs.get("from")
                chunks.append(
                    Chunk(
                        doc_id=doc.doc_id,
                        chunk_index=len(chunks),
                        source_type=doc.source_type,
                        title=doc.title,
                        text=f"{single_header}{body}",
                        section=single_section,
                        author=sender,
                        timestamp=hdrs.get("date"),
                        chunking_strategy="source_aware",
                        metadata={
                            "participants": [sender] if sender else [],
                            "message_indices": [msg["index"]],
                        },
                    )
                )
            idx += 1
            continue

        # Pack consecutive whole emails up to the chunk token budget
        group = [msg]
        end = idx + 1
        while end < total_msgs:
            candidate_group = group + [parsed_msgs[end]]
            cand_indices = [m["index"] for m in candidate_group]
            cand_section = _section_label(cand_indices)
            cand_header = format_chunk_header(doc.source_type, doc.title, cand_section)
            cand_body = "\n\n---\n\n".join(m["text"] for m in candidate_group)
            if count_tokens(f"{cand_header}{cand_body}", encoding) > chunk_size:
                break
            group = candidate_group
            end += 1

        indices = [m["index"] for m in group]
        section = _section_label(indices)
        header = format_chunk_header(doc.source_type, doc.title, section)
        body = "\n\n---\n\n".join(m["text"] for m in group)
        participants = _unique_participants(group)
        first_headers = group[0]["headers"]

        chunks.append(
            Chunk(
                doc_id=doc.doc_id,
                chunk_index=len(chunks),
                source_type=doc.source_type,
                title=doc.title,
                text=f"{header}{body}",
                section=section,
                author=participants[0] if participants else None,
                timestamp=first_headers.get("date"),
                chunking_strategy="source_aware",
                metadata={
                    "participants": participants,
                    "message_indices": indices,
                },
            )
        )
        idx = end

    return chunks


def _parse_slack_turns(text: str) -> list[tuple[str, str]]:
    """Group Slack lines into (speaker, full_turn_text) tuples while respecting code blocks."""
    turns: list[tuple[str, str]] = []
    current_speaker: str | None = None
    current_lines: list[str] = []
    in_code_block = False

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block

        match = None if in_code_block else _SLACK_TURN_RE.match(line)
        if match:
            candidate_speaker = match.group(1).strip()
            # Guard against timestamps or URL schemes being misread as speakers
            if not candidate_speaker.isdigit() and candidate_speaker.lower() not in {"http", "https"}:
                if current_lines:
                    turns.append((current_speaker or "unknown", "\n".join(current_lines).strip()))
                current_speaker = candidate_speaker
                current_lines = [line]
                continue

        if current_lines:
            current_lines.append(line)
        elif stripped:
            current_lines = [line]

    if current_lines:
        turns.append((current_speaker or "unknown", "\n".join(current_lines).strip()))
    return [t for t in turns if t[1]]


def chunk_slack(
    doc: Document,
    encoding: tiktoken.Encoding,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Chunk Slack threads by speaker turns with turn-level overlap."""
    normalized = normalize_text(doc.content)
    if not normalized:
        return []

    turns = _parse_slack_turns(normalized)
    if not turns:
        return []

    header = format_chunk_header(doc.source_type, doc.title)
    budget = _body_budget(header, encoding, chunk_size)
    channel = (doc.title or "").strip().lstrip("#")

    turn_tokens = [count_tokens(text, encoding) for _, text in turns]
    chunks: list[Chunk] = []
    idx = 0
    n = len(turns)

    while idx < n:
        if turn_tokens[idx] > budget:
            speaker, turn_text = turns[idx]
            prefix = f"{speaker}: " if speaker != "unknown" else ""
            sub_budget = max(96, budget - count_tokens(prefix, encoding))
            sub_parts = recursive_split_text(turn_text, encoding, sub_budget, chunk_overlap)
            for p_idx, part in enumerate(sub_parts):
                body = f"{prefix}{part}" if (p_idx > 0 and prefix and not part.startswith(prefix)) else part
                chunks.append(
                    Chunk(
                        doc_id=doc.doc_id,
                        chunk_index=len(chunks),
                        source_type=doc.source_type,
                        title=doc.title,
                        text=f"{header}{body}",
                        section=f"Turn {idx + 1}",
                        author=speaker if speaker != "unknown" else None,
                        chunking_strategy="source_aware",
                        metadata={
                            "channel": channel,
                            "participants": [speaker] if speaker != "unknown" else [],
                        },
                    )
                )
            idx += 1
            continue

        end = idx
        used_tokens = 0
        while end < n:
            sep_cost = 2 if end > idx else 0
            if end > idx and used_tokens + sep_cost + turn_tokens[end] > budget:
                break
            used_tokens += sep_cost + turn_tokens[end]
            end += 1

        if end == idx:
            end = idx + 1

        window = turns[idx:end]
        body = "\n\n".join(text for _, text in window)
        participants: list[str] = []
        for spk, _ in window:
            if spk != "unknown" and spk not in participants:
                participants.append(spk)

        section = f"Turn {idx + 1}" if end == idx + 1 else f"Turns {idx + 1}-{end}"
        chunks.append(
            Chunk(
                doc_id=doc.doc_id,
                chunk_index=len(chunks),
                source_type=doc.source_type,
                title=doc.title,
                text=f"{header}{body}",
                section=section,
                author=participants[0] if participants else None,
                chunking_strategy="source_aware",
                metadata={
                    "channel": channel,
                    "participants": participants,
                },
            )
        )

        if end >= n:
            break

        # Carry 1-2 trailing turns within overlap budget (or 1 turn if <= budget//2)
        new_idx = end
        carried = 0
        carried_count = 0
        while new_idx - 1 > idx and carried_count < 2:
            cand_tok = turn_tokens[new_idx - 1]
            if carried_count == 0 and cand_tok <= budget // 2:
                carried += cand_tok
                carried_count += 1
                new_idx -= 1
            elif carried + cand_tok + 2 <= chunk_overlap:
                carried += cand_tok + 2
                carried_count += 1
                new_idx -= 1
            else:
                break
        idx = new_idx if new_idx < end else end

    return chunks


def _emit_section_chunks(
    doc: Document,
    sections: list[tuple[str | None, str]],
    encoding: tiktoken.Encoding,
    chunk_size: int,
    chunk_overlap: int,
    author: str | None,
    timestamp: str | None,
    meta_key: str,
) -> list[Chunk]:
    """Emit header-prefixed chunks for parsed (section_name, body) blocks."""
    chunks: list[Chunk] = []
    for section_name, body in sections:
        clean_body = body.strip()
        if not clean_body:
            continue
        header = format_chunk_header(doc.source_type, doc.title, section_name)
        budget = _body_budget(header, encoding, chunk_size)
        parts = (
            [clean_body]
            if count_tokens(clean_body, encoding) <= budget
            else recursive_split_text(clean_body, encoding, budget, chunk_overlap)
        )
        meta = {meta_key: section_name} if section_name else {}
        for part in parts:
            chunks.append(
                Chunk(
                    doc_id=doc.doc_id,
                    chunk_index=len(chunks),
                    source_type=doc.source_type,
                    title=doc.title,
                    text=f"{header}{part}",
                    section=section_name,
                    author=author,
                    timestamp=timestamp,
                    chunking_strategy="source_aware",
                    metadata=dict(meta),
                )
            )
    return chunks


def _parse_structured_blocks(text: str, source_type: str) -> list[tuple[str | None, str]]:
    """Parse lowercase key: sections (or Fireflies plain headers) into (section, body)."""
    lines = text.splitlines()

    def _split_with_pattern(pattern: re.Pattern[str]) -> list[tuple[str | None, str]]:
        blocks: list[tuple[str | None, str]] = []
        current_key: str | None = None
        buf: list[str] = []
        matched_any = False

        for line in lines:
            m = pattern.match(line.strip())
            if m:
                matched_any = True
                body = "\n".join(buf).strip()
                if body:
                    blocks.append((current_key, body))
                current_key = m.group(1).strip()
                buf = []
            else:
                buf.append(line)

        tail = "\n".join(buf).strip()
        if tail:
            blocks.append((current_key, tail))
        return blocks if matched_any else []

    primary = _split_with_pattern(_STRUCTURED_KEY_RE)
    if primary:
        return primary

    if source_type == "fireflies":
        secondary = _split_with_pattern(_FIREFLIES_PLAIN_HEADER_RE)
        if secondary:
            return secondary

    return []


def chunk_structured_sections(
    doc: Document,
    encoding: tiktoken.Encoding,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Chunk jira, linear, github, hubspot, and fireflies by structured section keys."""
    normalized = normalize_text(doc.content)
    if not normalized:
        return []

    sections = _parse_structured_blocks(normalized, doc.source_type)
    if not sections:
        return chunk_document_headings(doc, encoding, chunk_size, chunk_overlap)

    author, timestamp = _extract_doc_level_meta(normalized)
    return _emit_section_chunks(
        doc=doc,
        sections=sections,
        encoding=encoding,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        author=author,
        timestamp=timestamp,
        meta_key="section_key",
    )


def _is_plain_heading(lines: list[str], idx: int) -> bool:
    """Detect standalone plain-text section headings in Google Drive / Confluence docs."""
    line = lines[idx].strip()
    if not (3 <= len(line) <= 80):
        return False
    if line.endswith(".") or line.startswith(("-", "*", "•", "```", "|")):
        return False
    if re.match(r"^\d+[.)]\s+", line):
        return False
    # Skip single-line key-value metadata such as "Date: 2026-03-12"
    if ":" in line and not line.endswith(":"):
        return False

    prev_blank = idx == 0 or not lines[idx - 1].strip()
    if not prev_blank:
        return False

    if idx + 1 >= len(lines):
        return False
    next_line = lines[idx + 1].strip()
    if line.endswith(":"):
        return True
    # Heading followed immediately by a bullet list or paragraph text
    if next_line and len(line.split()) <= 10:
        return True
    return False


def _parse_heading_blocks(text: str) -> list[tuple[str | None, str]]:
    """Split Confluence / Google Drive documents by Markdown, wiki, or plain-text headings."""
    lines = text.splitlines()
    has_md = any(_MD_HEADING_RE.match(ln.strip()) for ln in lines)
    has_wiki = any(_WIKI_HEADING_RE.match(ln.strip()) for ln in lines)

    blocks: list[tuple[str | None, str]] = []
    current_heading: str | None = None
    buf: list[str] = []

    for idx, line in enumerate(lines):
        stripped = line.strip()
        heading_match = None
        if has_md:
            m = _MD_HEADING_RE.match(stripped)
            if m:
                heading_match = m.group(1).strip()
        elif has_wiki:
            m = _WIKI_HEADING_RE.match(stripped)
            if m:
                heading_match = m.group(1).strip()
        elif _is_plain_heading(lines, idx):
            heading_match = stripped.rstrip(":").strip()

        if heading_match:
            body = "\n".join(buf).strip()
            if body:
                blocks.append((current_heading, body))
            current_heading = heading_match
            buf = []
        else:
            buf.append(line)

    tail = "\n".join(buf).strip()
    if tail:
        blocks.append((current_heading, tail))

    return blocks if blocks else [(None, text)]


def chunk_document_headings(
    doc: Document,
    encoding: tiktoken.Encoding,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Chunk Confluence and Google Drive documents along heading boundaries."""
    normalized = normalize_text(doc.content)
    if not normalized:
        return []

    sections = _parse_heading_blocks(normalized)
    author, timestamp = _extract_doc_level_meta(normalized)
    return _emit_section_chunks(
        doc=doc,
        sections=sections,
        encoding=encoding,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        author=author,
        timestamp=timestamp,
        meta_key="heading",
    )


def chunk_document(
    doc: Document,
    strategy: ChunkingStrategy = "source_aware",
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    encoding: tiktoken.Encoding | None = None,
) -> list[Chunk]:
    """Dispatch a Document to either fixed-size or source-aware chunking."""
    enc = get_encoding(encoding)
    if strategy == "fixed":
        return chunk_fixed(doc, enc, chunk_size, chunk_overlap)
    if strategy != "source_aware":
        raise ValueError(f"Unsupported chunking strategy: {strategy}")

    src = (doc.source_type or "").lower()
    if src == "gmail":
        chunks = chunk_gmail(doc, enc, chunk_size, chunk_overlap)
    elif src == "slack":
        chunks = chunk_slack(doc, enc, chunk_size, chunk_overlap)
    elif src in _STRUCTURED_SOURCES:
        chunks = chunk_structured_sections(doc, enc, chunk_size, chunk_overlap)
    elif src in _HEADING_SOURCES:
        chunks = chunk_document_headings(doc, enc, chunk_size, chunk_overlap)
    else:
        chunks = chunk_document_headings(doc, enc, chunk_size, chunk_overlap)

    if not chunks:
        return chunk_fixed(doc, enc, chunk_size, chunk_overlap)

    for idx, chunk in enumerate(chunks):
        chunk.chunk_index = idx
    return chunks
