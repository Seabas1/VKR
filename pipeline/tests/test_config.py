"""Тесты конфигурации и её валидации (этап 0.1)."""

from pathlib import Path

import pytest

from pipeline.config import (
    PROJECT_ROOT,
    ChunkingConfig,
    Config,
    PathsConfig,
    load_default,
)


def test_default_config_loads():
    cfg = load_default()
    assert isinstance(cfg.chunking, ChunkingConfig)
    assert cfg.chunking.overlap < cfg.chunking.chunk_size
    assert cfg.retrieval.top_k_rerank <= cfg.retrieval.top_k


def test_step_property():
    cfg = load_default()
    assert cfg.chunking.step == cfg.chunking.chunk_size - cfg.chunking.overlap


def test_summary_returns_pairs():
    cfg = load_default()
    summary = cfg.summary()
    assert summary and all(isinstance(k, str) and isinstance(v, str) for k, v in summary)


def test_roundtrip_to_dict():
    cfg = load_default()
    again = Config.from_dict(cfg.to_dict())
    assert again.chunking.chunk_size == cfg.chunking.chunk_size
    assert again.training.rank == cfg.training.rank
    assert again.evaluation.seeds == cfg.evaluation.seeds


# --------------------------------------------------------------- ловушки
def test_rejects_chunk_over_model_limit():
    """Главная ловушка п. 3.2: фрагмент + префикс не влезают в лимит модели."""
    cfg = load_default()
    cfg.chunking.chunk_size = cfg.chunking.max_model_tokens
    with pytest.raises(ValueError, match="усечён"):
        cfg.validate()


def test_rejects_unnormalized_embeddings():
    cfg = load_default()
    cfg.embedding.normalize = False
    with pytest.raises(ValueError, match="косинусное сходство"):
        cfg.validate()


def test_rejects_rerank_deeper_than_topk():
    cfg = load_default()
    cfg.retrieval.top_k_rerank = cfg.retrieval.top_k + 1
    with pytest.raises(ValueError, match="top_k_rerank"):
        cfg.validate()


def test_rejects_overlap_not_less_than_chunk():
    cfg = load_default()
    cfg.chunking.overlap = cfg.chunking.chunk_size
    with pytest.raises(ValueError, match="overlap"):
        cfg.validate()


def test_rejects_unknown_quant_type():
    cfg = load_default()
    cfg.training.quant_type = "int4"
    with pytest.raises(ValueError, match="quant_type"):
        cfg.validate()


def test_rejects_empty_seeds():
    cfg = load_default()
    cfg.evaluation.seeds = []
    with pytest.raises(ValueError, match="seeds"):
        cfg.validate()


def test_rejects_typo_in_key():
    """Опечатка в YAML должна падать, а не молча давать дефолт."""
    with pytest.raises(ValueError, match="неизвестные ключи"):
        Config.from_dict({"chunking": {"chunk_sise": 100}})


# ------------------------------------------------------------------ пути
def test_paths_resolve_to_absolute():
    paths = PathsConfig().resolve()
    assert all(Path(p).is_absolute() for p in paths.values())
    assert Path(paths["index_dir"]).parent == Path(paths["artifacts"])


def test_missing_config_file():
    with pytest.raises(FileNotFoundError):
        Config.load(PROJECT_ROOT / "configs" / "нет-такого-файла.yaml")