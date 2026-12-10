#!/usr/bin/env python3
"""Download and prepare the BEIR SciFact held-out test dataset for CPU evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path

BEIR_SCIFACT_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
)


def download_archive(url: str, dest_zip: Path, force: bool = False) -> None:
    """Download the official BEIR SciFact zip archive unless already cached."""
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    if dest_zip.is_file() and not force:
        print(f"[CACHE] Using existing archive: {dest_zip}")
        return
    print(f"[DOWNLOAD] Fetching BEIR SciFact from {url} ...")
    urllib.request.urlretrieve(url, dest_zip)
    size_mb = dest_zip.stat().st_size / (1024.0 * 1024.0)
    print(f"[OK] Saved {dest_zip} ({size_mb:.2f} MB)")


def prepare_scifact(
    raw_zip: Path,
    output_dir: Path,
    max_docs: int = 5000,
) -> dict[str, object]:
    """Extract and normalize SciFact corpus and held-out test queries."""
    extract_dir = output_dir / "raw"
    with zipfile.ZipFile(raw_zip, "r") as zf:
        zf.extractall(extract_dir)

    scifact_root = extract_dir / "scifact"
    corpus_src = scifact_root / "corpus.jsonl"
    queries_src = scifact_root / "queries.jsonl"
    qrels_src = scifact_root / "qrels" / "test.tsv"

    if not corpus_src.is_file() or not queries_src.is_file() or not qrels_src.is_file():
        raise FileNotFoundError(
            f"Missing expected SciFact files inside {scifact_root}"
        )

    # 1. Load held-out test qrels
    qrels_by_qid: dict[str, dict[str, int]] = {}
    referenced_doc_ids: set[str] = set()
    with qrels_src.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            qid = str(row["query-id"]).strip()
            did = str(row["corpus-id"]).strip()
            score = int(float(row["score"]))
            if score > 0:
                qrels_by_qid.setdefault(qid, {})[did] = score
                referenced_doc_ids.add(did)

    # 2. Load queries matching test qrels
    raw_queries: dict[str, str] = {}
    with queries_src.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            qid = str(item["_id"]).strip()
            if qid in qrels_by_qid:
                raw_queries[qid] = str(item["text"]).strip()

    # 3. Load raw corpus and apply deterministic max_docs cap
    all_docs: list[dict[str, object]] = []
    with corpus_src.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            doc_id = str(item["_id"]).strip()
            all_docs.append(
                {
                    "doc_id": doc_id,
                    "title": str(item.get("title", "")).strip(),
                    "text": str(item.get("text", "")).strip(),
                    "domain": "scifact",
                    "metadata": {"source": "beir/scifact"},
                }
            )

    raw_total = len(all_docs)
    if max_docs <= 0 or max_docs >= raw_total:
        selected_docs = all_docs
        sampling_rule = "full_corpus"
    else:
        gold_docs = [d for d in all_docs if str(d["doc_id"]) in referenced_doc_ids]
        non_gold_docs = [
            d for d in all_docs if str(d["doc_id"]) not in referenced_doc_ids
        ]
        remaining_budget = max(0, max_docs - len(gold_docs))
        selected_ids = {str(d["doc_id"]) for d in gold_docs} | {
            str(d["doc_id"]) for d in non_gold_docs[:remaining_budget]
        }
        selected_docs = [d for d in all_docs if str(d["doc_id"]) in selected_ids]
        sampling_rule = (
            "all test-qrel referenced docs plus first remaining corpus docs in file order"
        )

    corpus_out = output_dir / "corpus.jsonl"
    with corpus_out.open("w", encoding="utf-8") as f:
        for doc in selected_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    queries_out = output_dir / "queries_test.jsonl"
    ordered_qids = sorted(raw_queries.keys(), key=lambda x: (len(x), x))
    with queries_out.open("w", encoding="utf-8") as f:
        for qid in ordered_qids:
            qrels = qrels_by_qid[qid]
            record = {
                "query_id": qid,
                "query_text": raw_queries[qid],
                "relevant_doc_ids": list(qrels.keys()),
                "qrels": qrels,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    manifest: dict[str, object] = {
        "dataset": "beir/scifact",
        "source_url": BEIR_SCIFACT_URL,
        "prepared_at_utc": datetime.now(UTC).isoformat(),
        "raw_corpus_docs": raw_total,
        "retained_corpus_docs": len(selected_docs),
        "test_queries": len(ordered_qids),
        "referenced_gold_docs": len(referenced_doc_ids),
        "sampling_rule": sampling_rule,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[OK] Prepared {len(selected_docs)}/{raw_total} docs and "
        f"{len(ordered_qids)} held-out test queries in {output_dir}"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and prepare BEIR SciFact corpus and test split."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/beir_scifact"),
        help="Target directory for downloaded and normalized SciFact files.",
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=5000,
        help="Maximum corpus documents to keep (0 for all 5,183).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download scifact.zip even if cached locally.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_zip = args.output_dir / "raw" / "scifact.zip"
    download_archive(BEIR_SCIFACT_URL, raw_zip, force=args.force)
    prepare_scifact(raw_zip=raw_zip, output_dir=args.output_dir, max_docs=args.max_docs)


if __name__ == "__main__":
    main()
