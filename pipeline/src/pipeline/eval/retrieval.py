"""Оценка поиска по размеченным документам и полному покрытию фактов."""

from __future__ import annotations

import math
import time
from collections import defaultdict
from pathlib import Path

from pipeline.config import Config
from pipeline.data.regional import digest, read_json, read_jsonl, write_json
from pipeline.retrieval.search import METHODS, SearchIndex

CUTOFFS = (1, 3, 5, 10, 20)


def measure(row, hits, k):
    selected = hits[:k]
    relevant = set(row["sources"])
    found = set()
    gains = []
    for hit in selected:
        good = hit["doc_id"] in relevant and hit["doc_id"] not in found
        gains.append(int(good))
        found.add(hit["doc_id"])
    fact_ids = set(row["fact_ids"])
    actual_facts = {fact for hit in selected for fact in hit["fact_ids"]}
    definition = row.get("definition")
    definition_found = not definition or any(definition in hit["text"] for hit in selected)
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(relevant))))
    dcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains))
    first = next((rank for rank, gain in enumerate(gains, 1) if gain), None)
    recall = len(relevant & found) / len(relevant)
    return {
        "recall": recall, "ndcg": dcg / ideal, "mrr": 1 / first if first else 0.0,
        "all_sources": float(relevant <= found),
        "fact_recall": len(fact_ids & actual_facts) / len(fact_ids) if fact_ids else 1.0,
        "all_evidence": float(fact_ids <= actual_facts and definition_found and relevant <= found),
    }


def _aggregate(records):
    metrics = {}
    for k in CUTOFFS:
        values = [record["metrics"][str(k)] for record in records]
        if not values:
            continue
        metrics[str(k)] = {name: sum(row[name] for row in values) / len(values)
                           for name in values[0]}
    return metrics


def evaluate(index: Path, model_dir: Path, config_path: Path, qa: Path,
             split: str, method: str, output: Path, device="auto"):
    dataset_manifest = read_json(qa / "manifest.json")
    dataset = qa / f"{split}.jsonl"
    if digest(dataset) != dataset_manifest["output_sha256"][dataset.name]:
        raise ValueError("Изменена контрольная выборка")
    rows = read_jsonl(dataset)
    if any(row["split"] != split for row in rows):
        raise ValueError("В контрольной выборке смешаны части")
    scope = "validation" if split == "validation" else "all"
    search = SearchIndex(index, model_dir, config_path, scope, device)
    if dataset_manifest["corpus_manifest_sha256"] != search.manifest["corpus_manifest_sha256"]:
        raise ValueError("Индекс и эталоны построены на разных версиях корпуса")
    methods = METHODS if method == "all" else (method,)
    vectors = None if methods == ("bm25",) else search.embed_queries([row["question"] for row in rows])
    details = defaultdict(list)
    absent = defaultdict(list)
    elapsed = defaultdict(float)
    cfg = Config.load(config_path)
    for i, row in enumerate(rows):
        vector = None if vectors is None else vectors[i]
        started = time.perf_counter()
        ranked = search.ranks(row["question"], vector)
        rank_seconds = time.perf_counter() - started
        for name in methods:
            started = time.perf_counter()
            hits = search.search(row["question"], name, max(CUTOFFS), ranked)
            elapsed[name] += time.perf_counter() - started + rank_seconds
            trace = [{"chunk_id": hit["id"], "doc_id": hit["doc_id"],
                      "score": hit["score"], "fact_ids": hit["fact_ids"]} for hit in hits]
            if not row["answerable"]:
                absent[name].append({
                    "id": row["id"], "question": row["question"], "top": trace,
                    "coverage_at_3": any(hit["doc_id"] in row["context_sources"] for hit in hits[:3]),
                })
                continue
            details[name].append({
                "id": row["id"], "kind": row["kind"], "question": row["question"],
                "sources": row["sources"], "fact_ids": row["fact_ids"], "top": trace,
                "metrics": {str(k): measure(row, hits, k) for k in CUTOFFS},
            })
    metrics = {}
    for name in methods:
        records = details[name]
        grouped = {kind: [row for row in records if row["kind"] == kind]
                   for kind in sorted({row["kind"] for row in records})}
        metrics[name] = {
            "answerable_questions": len(records), "at_k": _aggregate(records),
            "by_kind": {kind: {"count": len(data), "at_k": _aggregate(data)}
                        for kind, data in grouped.items()},
            "absent_questions": len(absent[name]),
            "absent_coverage_at_3": (sum(row["coverage_at_3"] for row in absent[name])
                                     / len(absent[name]) if absent[name] else None),
            "mean_shared_ranking_plus_fusion_ms": 1000 * elapsed[name] / len(rows),
        }
    report = {
        "split": split, "scope": scope, "indexed_chunks": len(search.chunks),
        "review_status": dataset_manifest["review_status"],
        "questions_sha256": digest(dataset), "index_manifest_sha256": digest(index / "manifest.json"),
        "retrieval_code_sha256": digest(Path(__file__).resolve().parents[1] / "retrieval/search.py"),
        "evaluation_code_sha256": digest(Path(__file__)),
        "rrf_depth": cfg.retrieval.top_k, "rrf_kappa": cfg.retrieval.rrf_kappa,
        "metrics": metrics, "answerable_details": dict(details), "absent_details": dict(absent),
    }
    if output.exists():
        raise FileExistsError(f"Укажите свободный путь для отчёта: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    return report

