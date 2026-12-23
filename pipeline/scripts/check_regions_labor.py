"""Check source retrieval on the small regional labour corpus."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


DATA = Path(__file__).resolve().parents[1] / "data" / "regional_labor"


def tokenize(text):
    return re.findall(r"\w+", text.casefold().replace("ё", "е"))


def read_checked(data, name, manifest):
    raw = (data / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["output_sha256"][name]:
        raise ValueError(f"{name}: контрольная сумма не совпадает с манифестом")
    return [json.loads(line) for line in raw.splitlines()]


def check(data, k):
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    documents = read_checked(data, "documents.jsonl", manifest)
    questions = read_checked(data, "test.jsonl", manifest)
    if not 1 <= k <= len(documents):
        raise ValueError("k должно быть от 1 до числа документов")

    ids = [row["id"] for row in documents]
    if len(set(ids)) != len(ids):
        raise ValueError("Идентификаторы документов должны быть уникальными")
    index = BM25Okapi([tokenize(row["text"]) for row in documents])
    results = []
    for row in questions:
        expected = set(row["sources"])
        if bool(expected) != row["answerable"] or not expected <= set(ids):
            raise ValueError(f"{row['id']}: некорректная разметка источников")
        if not expected:
            continue
        scores = index.get_scores(tokenize(row["question"]))
        ranked = sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))
        retrieved = [ids[i] for i in ranked[:k]]
        results.append({
            "question_id": row["id"],
            "expected_sources": sorted(expected),
            "retrieved_sources": retrieved,
            "recall": len(expected.intersection(retrieved)) / len(expected),
            "all_sources_found": expected <= set(retrieved),
        })

    return {
        "method": "BM25 over documents",
        "k": k,
        "evaluated_questions": len(results),
        "excluded_no_answer": len(questions) - len(results),
        "mean_recall": sum(row["recall"] for row in results) / len(results),
        "questions_with_all_sources": sum(row["all_sources_found"] for row in results),
        "documents_sha256": manifest["output_sha256"]["documents.jsonl"],
        "test_sha256": manifest["output_sha256"]["test.jsonl"],
        "questions": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(check(args.data, args.k), ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8", newline="\n")
    print(rendered)


if __name__ == "__main__":
    main()

