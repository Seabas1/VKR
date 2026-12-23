"""Загрузка и валидация конфигурации конвейера.

Соответствует п. 3.1 ВКР: все гиперпараметры вынесены в YAML, ни один не
задаётся в коде — это требование воспроизводимости (п. 2.1, НФТ-3).

Валидация здесь не формальность: каждая проверка закрывает конкретный режим
отказа, описанный в главе 3 ВКР, при котором конвейер ломается МОЛЧА.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml

# Корень проекта: .../pipeline/
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


@dataclass
class ChunkingConfig:
    """Разбиение корпуса на фрагменты (п. 2.4 ВКР)."""

    chunk_size: int = 480
    overlap: int = 64
    tokenizer_name: str = "intfloat/multilingual-e5-large"
    max_model_tokens: int = 512
    prefix_tokens: int = 8
    include_tail: bool = True

    @property
    def step(self) -> int:
        return self.chunk_size - self.overlap


@dataclass
class EmbeddingConfig:
    model_name: str = "intfloat/multilingual-e5-large"
    dim: int = 1024
    query_prefix: str = "query: "
    passage_prefix: str = "passage: "
    normalize: bool = True
    batch_size: int = 16


@dataclass
class RetrievalConfig:
    top_k: int = 20
    top_k_rerank: int = 3
    rrf_kappa: int = 60
    use_dense: bool = True
    use_bm25: bool = True
    reranker_enabled: bool = True
    reranker_name: str = "BAAI/bge-reranker-v2-m3"
    min_relevance: float = 0.35


@dataclass
class GenerationConfig:
    base_model: str = ""
    max_new_tokens: int = 512
    temperature: float = 0.0
    top_p: float = 1.0
    system_prompt: str = ""


@dataclass
class TrainingConfig:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    learning_rate: float = 2.0e-4
    num_epochs: int = 3
    max_seq_len: int = 1024
    batch_size: int = 1
    grad_accum: int = 16
    seed: int = 42
    quant_type: str = "nf4"
    block_size: int = 64
    double_quant: bool = True
    target_modules: list = field(default_factory=list)


@dataclass
class EvaluationConfig:
    judge_model: str = ""
    metrics: list = field(default_factory=list)
    bootstrap_iters: int = 1000
    seeds: list = field(default_factory=lambda: [42, 43, 44])
    wilcoxon_alpha: float = 0.05


@dataclass
class PathsConfig:
    data_raw: str = "data/raw"
    data_processed: str = "data/processed"
    artifacts: str = "artifacts"
    index_dir: str = "artifacts/index"
    adapter_dir: str = "artifacts/adapter"
    runs_dir: str = "artifacts/runs"

    def resolve(self, base: Path | None = None) -> dict:
        """Абсолютные пути от корня проекта."""
        base = Path(base) if base else PROJECT_ROOT
        return {
            "data_raw": base / self.data_raw,
            "data_processed": base / self.data_processed,
            "artifacts": base / self.artifacts,
            "index_dir": base / self.index_dir,
            "adapter_dir": base / self.adapter_dir,
            "runs_dir": base / self.runs_dir,
        }


@dataclass
class Config:
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)

    # ------------------------------------------------------------- загрузка
    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Config:
        return _build(cls, data or {})

    @classmethod
    def load(cls, path: str | Path | None = None) -> Config:
        path = Path(path) if path else DEFAULT_CONFIG_PATH
        if not path.exists():
            raise FileNotFoundError(f"конфигурация не найдена: {path}")
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        cfg = cls.from_dict(data)
        cfg.validate()
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return _unbuild(self)

    # ------------------------------------------------------------ проверки
    def validate(self) -> None:
        """Проверки, каждая из которых закрывает конкретный режим отказа."""
        c, e, r, t, ev = (
            self.chunking, self.embedding, self.retrieval, self.training, self.evaluation
        )
        errors: list[str] = []

        # --- разбиение ---
        if c.chunk_size <= 0:
            errors.append("chunking.chunk_size должен быть > 0")
        if not 0 <= c.overlap < c.chunk_size:
            errors.append(
                f"требуется 0 <= chunking.overlap < chunk_size, "
                f"получено {c.overlap} / {c.chunk_size}"
            )
        # ГЛАВНАЯ ловушка: фрагмент + префикс должны влезать в лимит модели,
        # иначе текст усекается без диагностики (п. 3.2 ВКР)
        if c.chunk_size + c.prefix_tokens > c.max_model_tokens:
            errors.append(
                f"chunking: chunk_size ({c.chunk_size}) + prefix_tokens ({c.prefix_tokens}) "
                f"> max_model_tokens ({c.max_model_tokens}) — фрагмент будет усечён"
            )

        # --- векторизация ---
        if not e.normalize:
            errors.append(
                "embedding.normalize=false: косинусное сходство перестанет быть "
                "корректной мерой (п. 2.3, 3.2 ВКР)"
            )
        if e.dim <= 0:
            errors.append("embedding.dim должен быть > 0")

        # --- поиск ---
        if r.top_k <= 0:
            errors.append("retrieval.top_k должен быть > 0")
        if r.top_k_rerank <= 0 or r.top_k_rerank > r.top_k:
            errors.append(
                f"retrieval.top_k_rerank ({r.top_k_rerank}) должен быть в (0, top_k({r.top_k})]"
            )
        if r.rrf_kappa <= 0:
            errors.append("retrieval.rrf_kappa должен быть > 0")
        if not 0.0 <= r.min_relevance <= 1.0:
            errors.append("retrieval.min_relevance должен лежать в [0, 1]")
        if not (r.use_dense or r.use_bm25):
            errors.append("должен быть включён хотя бы один вид поиска (dense или bm25)")

        # --- обучение ---
        if t.rank <= 0:
            errors.append("training.rank должен быть > 0")
        if t.alpha <= 0:
            errors.append("training.alpha должен быть > 0")
        if t.quant_type not in {"nf4", "fp4"}:
            errors.append(
                f"training.quant_type={t.quant_type!r}: ожидается 'nf4' или 'fp4' "
                f"(п. 1.4.1 — это НЕ равномерная схема)"
            )
        if t.max_seq_len <= 0:
            errors.append("training.max_seq_len должен быть > 0")

        # --- оценка ---
        if not ev.seeds:
            errors.append("evaluation.seeds пуст: без нескольких seed нет оценки разброса")

        if errors:
            raise ValueError(
                "Некорректная конфигурация:\n  - " + "\n  - ".join(errors)
            )

    # ------------------------------------------------------------- утилиты
    def summary(self) -> list[tuple[str, str]]:
        """Пары «параметр — значение» для вывода в CLI."""
        c, e, r, t = self.chunking, self.embedding, self.retrieval, self.training
        return [
            ("фрагмент", f"L={c.chunk_size}, O={c.overlap}, шаг={c.step}"),
            ("лимит модели", f"{c.max_model_tokens} токенов (запас {c.max_model_tokens - c.chunk_size - c.prefix_tokens})"),
            ("эмбеддер", f"{e.model_name}, dim={e.dim}"),
            ("поиск", f"top_k={r.top_k} -> top_k'={r.top_k_rerank}, RRF kappa={r.rrf_kappa}"),
            ("маршрутизация", f"порог={r.min_relevance}"),
            ("LoRA", f"r={t.rank}, alpha={t.alpha}, {t.quant_type}"),
            ("базовая модель", self.generation.base_model or "не задана"),
            ("судья", self.evaluation.judge_model or "не задан"),
            ("seed'ы", ", ".join(map(str, self.evaluation.seeds))),
        ]


# ------------------------------------------------------------------ helpers
def _build(cls: type, data: dict[str, Any]):
    """Рекурсивно собрать dataclass из словаря, отвергая неизвестные ключи.

    Это защита от опечаток в YAML: `chunk_sise` должен падать, а не молча
    игнорироваться с дефолтным значением.
    """
    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}

    unknown = set(data) - known
    if unknown:
        raise ValueError(
            f"неизвестные ключи конфигурации в {cls.__name__}: {sorted(unknown)}"
        )

    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        hint = hints.get(name)
        if hint is not None and is_dataclass(hint) and isinstance(value, dict):
            kwargs[name] = _build(hint, value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def _unbuild(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _unbuild(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, dict):
        return {k: _unbuild(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_unbuild(v) for v in obj]
    return obj


def load_default() -> Config:
    """Загрузить `configs/default.yaml`."""
    return Config.load(DEFAULT_CONFIG_PATH)