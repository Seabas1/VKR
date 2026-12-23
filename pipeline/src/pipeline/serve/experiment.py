"""Запросы к локальной модели и воспроизводимый эксперимент до адаптации."""

from __future__ import annotations

import csv
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pipeline.data.regional import digest, read_json, read_jsonl, read_yaml, write_json
from pipeline.eval.answers import score
from pipeline.serve.ollama_local import LocalOllama
from pipeline.serve.prompts import (
    REFUSAL,
    fit_context,
    oracle_blocks,
    resolve_answer,
    retrieved_blocks,
)

MODES = ("base", "rag", "oracle")


def _tokenizer(path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(path), local_files_only=True)


def select_context_hits(question, hits, regions):
    """Отобрать фрагменты под явно заданные регион, период и источник запроса."""
    from pipeline.retrieval.search import metadata_slots

    slots = metadata_slots(question, hits, regions)
    if not slots:
        return hits
    selected = set().union(*slots)
    return [hit for index, hit in enumerate(hits) if index in selected]


def coverage_guard(question, chunks, regions):
    """Детерминированный отказ при проверенном отсутствии явного месяца статистики hh."""
    from pipeline.retrieval.search import query_constraints

    selected, periods, _ = query_constraints(question, regions)
    if (len(selected) != 1 or len(periods) != 1 or len(periods[0]) != 7
            or not re.search(r"\bhh\b", question.casefold())):
        return None
    region, period = selected[0], periods[0]
    regional = [row for row in chunks if row["region"] == region]
    coverage = next((row for row in regional if row["kind"] == "coverage"), None)
    if coverage is None:
        return None
    present = any(row["kind"] == "observations"
                  and any(indicator.startswith("hh_") for indicator in row["indicators"])
                  and period in row["periods"] for row in regional)
    if present:
        return None
    return {"region": region, "period": period, "coverage_document": coverage["doc_id"],
            "reason": "В сохранённой статистике hh нет наблюдений за указанный месяц"}


def _generate(backend, row, mode, blocks, tokenizer, plan):
    messages, aliases, used, dropped, length = fit_context(
        tokenizer, row["question"], blocks, plan, mode
    )
    result = backend.generate(messages)
    resolved, citations, unknown = resolve_answer(result["raw_answer"], aliases)
    return {
        **result, "id": row["id"], "mode": mode, "question": row["question"],
        "answer": resolved, "citations": citations, "unknown_citations": unknown,
        "context_sources": list(aliases.values()), "source_aliases": aliases,
        "context": messages[1]["content"], "dropped_sources": dropped,
        "prompt_tokens_estimated": length,
        "context_chunks": len(used),
    }


def ask(question, mode, *, index, embedder, search_config, model_dir, tokenizer_dir,
        generation_config, store, log_path):
    plan = read_yaml(generation_config)
    tokenizer = _tokenizer(tokenizer_dir)
    hits = []
    gate = None
    if mode == "rag":
        # Эмбеддер используется до запуска генератора; после поиска освобождаем модель.
        import gc

        from pipeline.retrieval.search import SearchIndex

        search = SearchIndex(index, embedder, search_config, "all", "auto")
        hits = search.query(question, plan["retrieval_method"], plan["top_k"])
        selected_hits = select_context_hits(question, hits, search.regions)
        gate = coverage_guard(question, search.chunks, search.regions)
        del search
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    elif mode != "base":
        raise ValueError("Для отдельного вопроса доступны Base и RAG")
    row = {"id": "interactive", "question": question}
    selected_hits = selected_hits if mode == "rag" else []
    if gate:
        return {**row, "mode": mode, "answer": REFUSAL, "raw_answer": None,
                "citations": [], "coverage_guard": gate,
                "retrieved_sources": [hit["doc_id"] for hit in hits],
                "done_reason": "coverage_guard"}
    with LocalOllama(model_dir, store, plan, log_path) as backend:
        result = _generate(backend, row, mode, retrieved_blocks(selected_hits), tokenizer, plan)
    result["retrieved_sources"] = [hit["doc_id"] for hit in hits]
    result["coverage_guard"] = None
    return result


def _load_inputs(corpus, qa, index, search_report, split, plan):
    qa_manifest = read_json(qa / "manifest.json")
    corpus_manifest_sha = digest(corpus / "manifest.json")
    if qa_manifest["corpus_manifest_sha256"] != corpus_manifest_sha:
        raise ValueError("Датасет и корпус принадлежат разным версиям")
    corpus_manifest = read_json(corpus / "manifest.json")
    if digest(corpus / "facts.jsonl") != corpus_manifest["output_sha256"]["facts.jsonl"]:
        raise ValueError("Изменены факты корпуса")
    dataset_path = qa / f"{split}.jsonl"
    if digest(dataset_path) != qa_manifest["output_sha256"][dataset_path.name]:
        raise ValueError("Изменён датасет оценки")
    rows = read_jsonl(dataset_path)
    index_manifest = read_json(index / "manifest.json")
    if index_manifest["corpus_manifest_sha256"] != corpus_manifest_sha:
        raise ValueError("Индекс и датасет относятся к разным корпусам")
    if digest(index / "chunks.jsonl") != index_manifest["output_sha256"]["chunks.jsonl"]:
        raise ValueError("Изменён индекс фрагментов")
    report = read_json(search_report)
    if (report["split"] != split or report["questions_sha256"] != digest(dataset_path)
            or report["index_manifest_sha256"] != digest(index / "manifest.json")):
        raise ValueError("Отчёт поиска не соответствует датасету или индексу")
    if report["scope"] != ("validation" if split == "validation" else "all"):
        raise ValueError("Нарушена область доступности документов")
    method = plan["retrieval_method"]
    traces = {row["id"]: row["top"] for row in
              report["answerable_details"][method] + report["absent_details"][method]}
    if {row["id"] for row in rows} != set(traces):
        raise ValueError("Отчёт поиска не покрывает все вопросы")
    chunks = {row["id"]: row for row in read_jsonl(index / "chunks.jsonl")}
    regions = {row["region"]: row["region_name"] for row in chunks.values() if row["region_name"]}
    contexts = {}
    for row in rows:
        top = traces[row["id"]][:plan["top_k"]]
        hits = [chunks[hit["chunk_id"]] for hit in top]
        if len(hits) != plan["top_k"] or any(
            hit["doc_id"] != trace["doc_id"] for hit, trace in zip(hits, top)
        ):
            raise ValueError("Нарушено соответствие сохранённых результатов поиска")
        if split == "validation" and any(hit["split"] == "test" for hit in hits):
            raise ValueError("Валидация получила документ тестового региона")
        selected = select_context_hits(row["question"], hits, regions)
        eligible = [chunk for chunk in chunks.values()
                    if split == "test" or chunk["split"] != "test"]
        contexts[row["id"]] = {"blocks": retrieved_blocks(selected),
                               "retrieved_sources": [hit["doc_id"] for hit in hits],
                               "coverage_guard": coverage_guard(row["question"], eligible, regions)}
    facts = {row["id"]: row for row in read_jsonl(corpus / "facts.jsonl")}
    return rows, facts, contexts


def _summary(records):
    answerable = [r for r in records if r["metrics"]["answerable"]]
    absent = [r for r in records if not r["metrics"]["answerable"]]

    def mean(rows, key):
        data = [r["metrics"][key] for r in rows if r["metrics"][key] is not None]
        return sum(data) / len(data) if data else None

    generated = sum(r["output_tokens"] for r in records)
    generation_seconds = sum(r["generation_seconds"] for r in records)
    by_kind = {}
    for kind in sorted({r["kind"] for r in records}):
        rows = [r for r in records if r["kind"] == kind]
        by_kind[kind] = {"count": len(rows), "auto_pass": mean(rows, "auto_pass"),
                         "numeric_match": mean(rows, "numeric_match")}
    return {
        "questions": len(records), "answerable_questions": len(answerable),
        "absent_questions": len(absent), "numeric_match": mean(answerable, "numeric_match"),
        "unit_match": mean(answerable, "unit_match"),
        "direction_match": mean(answerable, "direction_match"),
        "definition_match": mean(answerable, "definition_match"),
        "citation_recall": mean(answerable, "citation_recall"),
        "citation_precision": mean(answerable, "citation_precision"),
        "supported_auto_pass": mean(answerable, "auto_pass"),
        "correct_refusal_proxy": mean(absent, "auto_pass"),
        "unnecessary_refusal": mean(answerable, "refusal"),
        "mean_seconds": sum(r["total_seconds"] for r in records) / len(records),
        "generated_tokens": generated,
        "aggregate_generation_tokens_per_second": generated / generation_seconds
                                                 if generation_seconds else None,
        "truncated_completions": sum(r["done_reason"] == "length" for r in records),
        "context_drops": sum(bool(r["dropped_sources"]) for r in records),
        "by_kind": by_kind,
    }


def _write_review(path, records):
    fields = ("mode", "id", "kind", "question", "expected_answer", "answer",
              "expected_sources", "citations", "auto_pass", "numeric_match",
              "context", "coverage_guard", "guarded_answer", "human_correct",
              "human_grounded", "human_citation", "comment")
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, delimiter=";")
        writer.writeheader()
        for row in records:
            values = {key: row.get(key, "") for key in fields}
            values["auto_pass"] = row["metrics"]["auto_pass"]
            values["numeric_match"] = row["metrics"]["numeric_match"]
            writer.writerow(values)


def evaluate(*, corpus, qa, index, search_report, split, modes, generation_config,
             model_dir, tokenizer_dir, store, output, limit=None):
    if split not in ("validation", "test") or not modes or set(modes) - set(MODES):
        raise ValueError("Некорректная конфигурация оценки")
    if len(set(modes)) != len(modes):
        raise ValueError("Повторный режим")
    plan = read_yaml(generation_config)
    rows, facts, contexts = _load_inputs(corpus, qa, index, search_report, split, plan)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit должен быть положительным")
        rows = rows[:limit]
    tokenizer = _tokenizer(tokenizer_dir)
    spec = {
        "split": split, "modes": list(modes), "limit": limit,
        "generation_config_sha256": digest(generation_config),
        "qa_sha256": digest(qa / f"{split}.jsonl"),
        "index_manifest_sha256": digest(index / "manifest.json"),
        "search_report_sha256": digest(search_report),
        "model_manifest_sha256": digest(model_dir / "manifest.json"),
        "tokenizer_sha256": {name: digest(tokenizer_dir / name) for name in
                             ("tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt")
                             if (tokenizer_dir / name).is_file()},
        "prompt_code_sha256": digest(Path(__file__).with_name("prompts.py")),
        "scoring_code_sha256": digest(Path(__file__).resolve().parents[1] / "eval/answers.py"),
        "generation_runner_sha256": digest(Path(__file__)),
    }
    output.mkdir(parents=True, exist_ok=True)
    spec_path = output / "run.json"
    if spec_path.is_file():
        if read_json(spec_path) != spec:
            raise ValueError("Папка содержит результаты другой конфигурации")
    else:
        write_json(spec_path, spec)

    answers_path = output / "answers.jsonl"
    completed = {}
    if answers_path.is_file():
        for answer in read_jsonl(answers_path):
            key = (answer["id"], answer["mode"])
            if key in completed:
                raise ValueError(f"Дублированный результат: {key}")
            completed[key] = answer
    intended = {(row["id"], mode) for row in rows for mode in modes}
    if set(completed) - intended:
        raise ValueError("В папке обнаружены посторонние результаты")
    tasks = [(row, mode) for row in rows for mode in modes
             if (row["id"], mode) not in completed]

    def run_one(backend, row, mode):
        if mode == "base":
            blocks = []
        elif mode == "oracle":
            blocks = oracle_blocks(row["oracle_context"])
        else:
            blocks = contexts[row["id"]]["blocks"]
        answer = _generate(backend, row, mode, blocks, tokenizer, plan)
        answer["retrieved_sources"] = contexts[row["id"]]["retrieved_sources"] if mode == "rag" else []
        answer["kind"] = row["kind"]
        answer["expected_answer"] = row["answer"]
        answer["expected_sources"] = row["sources"]
        answer["metrics"] = score(row, answer, mode, facts)
        if mode == "rag":
            gate = contexts[row["id"]]["coverage_guard"]
            answer["coverage_guard"] = gate
            guarded = dict(answer, raw_answer=REFUSAL, answer=REFUSAL,
                           citations=[], unknown_citations=[]) if gate else answer
            answer["guarded_answer"] = guarded["answer"]
            answer["guarded_metrics"] = score(row, guarded, mode, facts)
        return answer

    print(f"{split}: {len(intended)} ответов, выполнено {len(completed)}, осталось {len(tasks)}",
          flush=True)
    if tasks:
        with LocalOllama(model_dir, store, plan, output / "ollama.log") as backend:
            write_json(output / "backend.json", {
                "model": backend.manifest, "runtime": backend.version,
                "residency": backend.residency, "plan": plan,
            })
            with (
                answers_path.open("a", encoding="utf-8", newline="\n") as file,
                ThreadPoolExecutor(max_workers=plan["parallel_requests"]) as executor,
            ):
                jobs = [executor.submit(run_one, backend, row, mode) for row, mode in tasks]
                for job in as_completed(jobs):
                    answer = job.result()
                    completed[(answer["id"], answer["mode"])] = answer
                    file.write(json.dumps(answer, ensure_ascii=False) + "\n")
                    file.flush()
                    if len(completed) % 10 == 0 or len(completed) == len(intended):
                        print(f"{split}: {len(completed)}/{len(intended)}", flush=True)

    ordered = [completed[(row["id"], mode)] for row in rows for mode in modes]
    metrics = {mode: _summary([row for row in ordered if row["mode"] == mode])
               for mode in modes}
    report = {"configuration": spec, "qa_review_status": "automatic",
              "metrics": metrics, "answers_sha256": digest(answers_path)}
    if "rag" in modes:
        rag = [row for row in ordered if row["mode"] == "rag"]
        guarded = _summary([dict(row, metrics=row["guarded_metrics"]) for row in rag])
        report["rag_with_coverage_guard"] = {
            "guarded_questions": sum(bool(row["coverage_guard"]) for row in rag),
            **{name: guarded[name] for name in
               ("numeric_match", "supported_auto_pass", "correct_refusal_proxy", "unnecessary_refusal")},
        }
    write_json(output / "report.json", report)
    _write_review(output / "human_review.csv", ordered)
    return report

