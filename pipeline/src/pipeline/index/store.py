"""Плотный FAISS-индекс и сохраняемая основа BM25."""

from __future__ import annotations

import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from pipeline.chunking.token_windows import tokenizer_signature
from pipeline.config import Config
from pipeline.data.regional import digest, read_json, read_jsonl, write_json, write_jsonl
from pipeline.index.embeddings import E5Encoder, model_signature


def tokenize_lexical(text):
    return re.findall(r"\w+", text.casefold().replace("ё", "е"))


def build_index(chunks_dir: Path, model_dir: Path, config_path: Path, output: Path, device="auto"):
    import faiss

    cfg = Config.load(config_path)
    chunk_manifest = read_json(chunks_dir / "manifest.json")
    chunks_file = chunks_dir / "chunks.jsonl"
    if digest(config_path) != chunk_manifest["config_sha256"]:
        raise ValueError("Конфигурация отличается от использованной при чанкинге")
    if digest(chunks_file) != chunk_manifest["chunks_sha256"]:
        raise ValueError("Изменены входные фрагменты")
    if tokenizer_signature(model_dir) != chunk_manifest["tokenizer_sha256"]:
        raise ValueError("Токенизатор модели отличается от использованного при чанкинге")
    chunks = read_jsonl(chunks_file)
    if output.exists():
        raise FileExistsError(f"Укажите свободный каталог: {output}")
    encoder = E5Encoder(model_dir, cfg, device)
    started = time.perf_counter()
    vectors = encoder.encode([row["index_text"] for row in chunks],
                             cfg.embedding.passage_prefix, progress=True)
    seconds = time.perf_counter() - started
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4):
        raise ValueError("Эмбеддинги не нормированы")
    index = faiss.IndexFlatIP(cfg.embedding.dim)
    index.add(vectors)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="index-", dir=output.parent) as temp:
        target = Path(temp) / "index"
        target.mkdir()
        faiss.serialize_index(index).tofile(target / "dense.faiss")
        shutil.copyfile(chunks_file, target / "chunks.jsonl")
        write_jsonl(target / "lexical.jsonl", [
            {"id": row["id"], "tokens": tokenize_lexical(row["index_text"])} for row in chunks
        ])
        manifest = {
            "chunks_manifest_sha256": digest(chunks_dir / "manifest.json"),
            "corpus_manifest_sha256": chunk_manifest["corpus_manifest_sha256"],
            "config_sha256": digest(config_path), "embedding_model": cfg.embedding.model_name,
            "model_sha256": model_signature(model_dir), "tokenizer_sha256": tokenizer_signature(model_dir),
            "revision": (model_dir / "revision.txt").read_text(encoding="utf-8").strip()
                        if (model_dir / "revision.txt").is_file() else None,
            "dimension": index.d, "vectors": index.ntotal, "dense_index": "IndexFlatIP",
            "lexical_index": "rank_bm25.BM25Okapi",
            "device": encoder.device, "inference_dtype": encoder.dtype,
            "embedding_seconds": seconds,
            "output_sha256": {name: digest(target / name) for name in
                              ("dense.faiss", "chunks.jsonl", "lexical.jsonl")},
        }
        write_json(target / "manifest.json", manifest)
        target.rename(output)
    return manifest

