"""Токенные окна с перекрытием и трассировкой к исходным фактам."""

from __future__ import annotations

import tempfile
from pathlib import Path

from pipeline.config import Config
from pipeline.data.regional import (
    _fact_line,
    digest,
    read_json,
    read_jsonl,
    stable_id,
    write_json,
    write_jsonl,
)


def windows(n_tokens: int, length: int, overlap: int):
    if n_tokens < 0 or length <= 0 or not 0 <= overlap < length:
        raise ValueError("Некорректные параметры разбиения")
    start = 0
    while start < n_tokens:
        end = min(start + length, n_tokens)
        yield start, end
        if end == n_tokens:
            return
        start += length - overlap


def tokenizer_signature(model_dir: Path):
    names = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
             "sentencepiece.bpe.model")
    return {name: digest(model_dir / name) for name in names if (model_dir / name).is_file()}


def build_chunks(corpus: Path, model_dir: Path, config_path: Path, output: Path):
    from transformers import AutoTokenizer

    cfg = Config.load(config_path)
    if not cfg.chunking.include_tail:
        raise ValueError("Для этого корпуса требуется включённый хвост")
    corpus_manifest = read_json(corpus / "manifest.json")
    for name, expected in corpus_manifest["output_sha256"].items():
        if digest(corpus / name) != expected:
            raise ValueError(f"Изменён входной корпус: {name}")
    signature = tokenizer_signature(model_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("Для точных символьных границ нужен fast tokenizer")

    facts = {row["id"]: row for row in read_jsonl(corpus / "facts.jsonl")}
    names = {row["region"]: row["region_name"] for row in facts.values()}
    docs = read_jsonl(corpus / "documents.jsonl")
    chunks = []
    covered = set()
    for doc in docs:
        text = doc["text"]
        offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                            truncation=False, verbose=False)["offset_mapping"]
        if not offsets:
            raise ValueError(f"Пустой документ {doc['id']}")
        fact_spans = {}
        for fact_id in doc["fact_ids"]:
            line = _fact_line(facts[fact_id])
            start = text.find(line)
            if start < 0:
                raise ValueError(f"Строка наблюдения не найдена: {fact_id}")
            fact_spans[fact_id] = (start, start + len(line))
        header = text.splitlines()[0]
        for start, end in windows(len(offsets), cfg.chunking.chunk_size, cfg.chunking.overlap):
            char_start = offsets[start][0] if start else 0
            char_end = offsets[end - 1][1] if end < len(offsets) else len(text)
            part = text[char_start:char_end]
            embedding_text = f"{header}\n{part}" if start and char_start >= len(header) else part
            tokens = tokenizer(cfg.embedding.passage_prefix + embedding_text,
                               add_special_tokens=True, truncation=False, verbose=False)["input_ids"]
            if len(tokens) > cfg.chunking.max_model_tokens:
                raise ValueError(f"Фрагмент {doc['id']} превысил лимит токенов: {len(tokens)}")
            fact_ids = [fid for fid, (a, b) in fact_spans.items()
                        if char_start <= a and b <= char_end]
            covered.update(fact_ids)
            chunk = {
                "id": stable_id("chunk", [doc["id"], start, end]),
                "doc_id": doc["id"], "region": doc["region"],
                "region_name": names.get(doc["region"]), "split": doc["split"], "kind": doc["kind"],
                "text": part, "index_text": embedding_text,
                "token_start": start, "token_end": end,
                "char_start": char_start, "char_end": char_end, "doc_tokens": len(offsets),
                "embedding_tokens": len(tokens), "fact_ids": fact_ids,
                "periods": sorted({facts[fid]["period"] for fid in fact_ids if facts[fid]["period"]}),
                "indicators": sorted({facts[fid]["indicator"] for fid in fact_ids}),
                "source_paths": doc["source_paths"], "passports": doc["passports"],
            }
            chunks.append(chunk)
    missing = sorted(set(facts) - covered)
    if missing:
        raise ValueError(f"Разбиение потеряло полное покрытие {len(missing)} фактов")
    if len({row["id"] for row in chunks}) != len(chunks):
        raise ValueError("Повторяющийся идентификатор фрагмента")
    if output.exists():
        raise FileExistsError(f"Укажите свободный каталог: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="chunk-", dir=output.parent) as temp:
        target = Path(temp) / "chunks"
        target.mkdir()
        write_jsonl(target / "chunks.jsonl", chunks)
        manifest = {
            "corpus_manifest_sha256": digest(corpus / "manifest.json"),
            "config_sha256": digest(config_path), "tokenizer_sha256": signature,
            "chunk_size": cfg.chunking.chunk_size, "overlap": cfg.chunking.overlap,
            "embedding_token_limit": cfg.chunking.max_model_tokens,
            "documents": len(docs), "chunks": len(chunks),
            "fact_coverage": len(covered) / len(facts),
            "covered_facts": len(covered), "uncovered_facts": missing,
            "max_embedding_tokens": max(row["embedding_tokens"] for row in chunks),
            "chunks_sha256": digest(target / "chunks.jsonl"),
        }
        write_json(target / "manifest.json", manifest)
        target.rename(output)
    return manifest

