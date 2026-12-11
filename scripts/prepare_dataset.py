"""Download EnterpriseRAG-Bench and build deterministic dev/test splits + corpus subset."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tqdm import tqdm

QUESTIONS_URL = "https://raw.githubusercontent.com/onyx-dot-app/EnterpriseRAG-Bench/main/questions.jsonl"
HF_REPO_ID = "onyx-dot-app/EnterpriseRAG-Bench"
HF_DOCUMENTS_PATH = "data/documents/test.parquet"

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
DEV_SIZE = 50
TEST_SIZE = 50
DISTRACTORS_PER_SOURCE = 200
SEED = 42


def download_questions(dest: Path) -> Path:
    """Download questions.jsonl from GitHub if not already cached."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Using cached questions: {dest}")
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading questions from {QUESTIONS_URL}...")
    with httpx.stream("GET", QUESTIONS_URL, follow_redirects=True, timeout=60.0) as resp:
        resp.raise_for_status()
        with dest.open("wb") as f:
            for chunk in resp.iter_bytes():
                f.write(chunk)
    return dest


def load_jsonl(path: Path) -> list[dict]:
    """Load records from a JSONL file."""
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(records: list[dict], path: Path) -> None:
    """Write records to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def allocate_proportional_counts(group_sizes: dict[str, int], total_target: int) -> dict[str, int]:
    """Allocate exact integer counts per group proportional to group_sizes."""
    total_available = sum(group_sizes.values())
    if total_target > total_available:
        raise ValueError(f"Requested {total_target} items, but only {total_available} available.")

    raw = {k: (v / total_available) * total_target for k, v in group_sizes.items()}
    counts = {k: min(int(val), group_sizes[k]) for k, val in raw.items()}
    remainder = total_target - sum(counts.values())

    # Distribute remaining slots by largest fractional remainder (respecting capacity)
    order = sorted(
        group_sizes.keys(),
        key=lambda k: (raw[k] - int(raw[k]), group_sizes[k], k),
        reverse=True,
    )
    for k in order:
        if remainder == 0:
            break
        if counts[k] < group_sizes[k]:
            counts[k] += 1
            remainder -= 1
    return counts


def stratified_splits(
    questions: list[dict],
    dev_size: int = DEV_SIZE,
    test_size: int = TEST_SIZE,
    seed: int = SEED,
) -> tuple[list[dict], list[dict]]:
    """Create deterministic, disjoint stratified dev and test splits by question_type."""
    rng = random.Random(seed)
    by_type: dict[str, list[dict]] = defaultdict(list)
    for q in questions:
        by_type[q["question_type"]].append(q)

    for qtype in sorted(by_type.keys()):
        rng.shuffle(by_type[qtype])

    group_sizes = {k: len(v) for k, v in by_type.items()}
    dev_counts = allocate_proportional_counts(group_sizes, dev_size)

    dev_split: list[dict] = []
    remaining_by_type: dict[str, list[dict]] = {}
    for qtype, items in sorted(by_type.items()):
        n_dev = dev_counts[qtype]
        dev_split.extend(items[:n_dev])
        remaining_by_type[qtype] = items[n_dev:]

    rem_sizes = {k: len(v) for k, v in remaining_by_type.items()}
    test_counts = allocate_proportional_counts(rem_sizes, test_size)

    test_split: list[dict] = []
    for qtype, items in sorted(remaining_by_type.items()):
        test_split.extend(items[: test_counts[qtype]])

    dev_split.sort(key=lambda x: x["question_id"])
    test_split.sort(key=lambda x: x["question_id"])
    return dev_split, test_split


def build_corpus_subset(
    parquet_path: Path,
    gold_doc_ids: set[str],
    output_path: Path,
    distractors_per_source: int = DISTRACTORS_PER_SOURCE,
    seed: int = SEED,
) -> dict:
    """Stream-filter the full parquet corpus to gold docs + deterministic distractor sample."""
    pf = pq.ParquetFile(parquet_path)
    total_rows = pf.metadata.num_rows
    print(f"Streaming {total_rows:,} documents from {parquet_path}...")

    rng = random.Random(seed)
    gold_rows: dict[str, dict] = {}
    reservoirs: dict[str, list[dict]] = defaultdict(list)
    seen_per_source: Counter[str] = Counter()

    pbar = tqdm(total=total_rows, desc="Scanning corpus", unit="docs")
    for batch in pf.iter_batches(batch_size=10_000, columns=["doc_id", "source_type", "title", "content"]):
        records = batch.to_pylist()
        for row in records:
            doc_id = row["doc_id"]
            source_type = row["source_type"] or "unknown"
            if doc_id in gold_doc_ids:
                gold_rows[doc_id] = row
            else:
                seen_per_source[source_type] += 1
                n = seen_per_source[source_type]
                res = reservoirs[source_type]
                if len(res) < distractors_per_source:
                    res.append(row)
                else:
                    j = rng.randrange(n)
                    if j < distractors_per_source:
                        res[j] = row
        pbar.update(len(records))
    pbar.close()

    selected_rows = list(gold_rows.values())
    for source_type in sorted(reservoirs.keys()):
        selected_rows.extend(reservoirs[source_type])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(selected_rows, schema=pf.schema_arrow)
    pq.write_table(table, output_path)

    source_counts = Counter(r["source_type"] for r in selected_rows)
    return {
        "total_scanned": total_rows,
        "gold_requested": len(gold_doc_ids),
        "gold_found": len(gold_rows),
        "distractors_kept": sum(len(v) for v in reservoirs.values()),
        "total_subset_docs": len(selected_rows),
        "source_counts": dict(sorted(source_counts.items())),
    }


def main() -> None:
    questions_path = download_questions(RAW_DIR / "questions.jsonl")
    questions = load_jsonl(questions_path)
    print(f"Loaded {len(questions)} benchmark questions.")

    dev_split, test_split = stratified_splits(questions, DEV_SIZE, TEST_SIZE, SEED)
    dev_path = PROCESSED_DIR / "dev_questions.jsonl"
    test_path = PROCESSED_DIR / "test_questions.jsonl"
    save_jsonl(dev_split, dev_path)
    save_jsonl(test_split, test_path)

    print(f"Saved {len(dev_split)} dev questions -> {dev_path}")
    print("  Dev question_type counts:", dict(sorted(Counter(q["question_type"] for q in dev_split).items())))
    print(f"Saved {len(test_split)} test questions -> {test_path}")
    print("  Test question_type counts:", dict(sorted(Counter(q["question_type"] for q in test_split).items())))

    dev_gold = {doc_id for q in dev_split for doc_id in q.get("expected_doc_ids", [])}
    test_gold = {doc_id for q in test_split for doc_id in q.get("expected_doc_ids", [])}
    all_gold = dev_gold | test_gold
    print(f"Total unique expected_doc_ids: dev={len(dev_gold)}, test={len(test_gold)}, combined={len(all_gold)}")

    print(f"Downloading/locating {HF_DOCUMENTS_PATH} from Hugging Face ({HF_REPO_ID})...")
    raw_parquet = Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=HF_DOCUMENTS_PATH,
            repo_type="dataset",
            local_dir=str(RAW_DIR / "hf_cache"),
        )
    )

    subset_path = PROCESSED_DIR / "corpus_subset.parquet"
    stats = build_corpus_subset(raw_parquet, all_gold, subset_path)

    print("\n--- Corpus Subset Summary ---")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    if stats["gold_found"] != stats["gold_requested"]:
        missing = len(all_gold) - stats["gold_found"]
        raise RuntimeError(f"Missing {missing} gold documents in corpus!")
    print(f"\nVerified 100% of gold documents ({stats['gold_found']}/{stats['gold_requested']}) present in {subset_path}.")


if __name__ == "__main__":
    main()
