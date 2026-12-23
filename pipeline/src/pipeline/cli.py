"""Интерфейс командной строки конвейера.

Каждая подкоманда соответствует этапу разработки (см. docs/ROADMAP.md).
Реализованы проверка конфигурации, подготовка регионального корпуса и генерация датасета.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pipeline.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, Config
from pipeline.logging_setup import setup_logging

DEFAULT_DOMAIN = PROJECT_ROOT.parent / "domains" / "regional_economy"
DEFAULT_PLAN = PROJECT_ROOT / "configs" / "regional_labor.yaml"
DEFAULT_PREPARED = PROJECT_ROOT / "data" / "processed" / "regional_labor"
DEFAULT_SEARCH_CONFIG = PROJECT_ROOT / "configs" / "regional_search.yaml"
DEFAULT_EMBEDDER = PROJECT_ROOT / "artifacts" / "models" / "multilingual-e5-small"
DEFAULT_GENERATION_CONFIG = PROJECT_ROOT / "configs" / "regional_generation.yaml"
DEFAULT_GENERATION_MODEL = PROJECT_ROOT / "artifacts" / "models" / "qwen3-1.7b-q4"
DEFAULT_TOKENIZER = Path("D:/Model/Qwen3-1.7B")
DEFAULT_OLLAMA_STORE = PROJECT_ROOT / "artifacts" / "local_ollama"
DEFAULT_TRAINING_CONFIG = PROJECT_ROOT / "configs" / "regional_training.yaml"
DEFAULT_TRAINING_MODEL = PROJECT_ROOT / "artifacts" / "models" / "qwen3-1.7b-hf"

# подкоманда -> (этап, описание)
STAGES: dict[str, tuple[int, str]] = {
    "prepare": (1, "подготовка корпуса: загрузка, нормализация, дедупликация, разбиение"),
    "chunk": (2, "разбиение корпуса на фрагменты и оценка покрытия"),
    "index": (3, "векторизация и построение плотного и лексического индексов"),
    "retrieve": (4, "гибридный поиск, переранжирование, отбор контекста"),
    "ask": (5, "генерация ответа с опорой на контекст и цитатами"),
    "dataset": (6, "подготовка инструктивного набора и де-контаминация"),
    "train": (7, "обучение адаптера QLoRA и замер забывания"),
    "evaluate": (8, "метрики генерации, локальный судья, калибровка"),
    "experiments": (9, "прогон конфигураций, ablation, ресурсный профиль"),
    "serve": (10, "сервис запросов и работа в изолированном контуре"),
}


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        default=None,
        help="путь к YAML-конфигурации (по умолчанию configs/default.yaml)",
    )
    common.add_argument(
        "--log-level",
        default=None,
        help="уровень логирования: DEBUG, INFO, WARNING, ERROR",
    )

    parser = argparse.ArgumentParser(
        prog="pipeline",
        description="Конвейер адаптации и оптимизации локальной LLM в предметном домене",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("config-check", parents=[common], help="проверить конфигурацию")
    p.set_defaults(func=cmd_config_check)

    p = sub.add_parser("sft-check", parents=[common], help="проверить и экспортировать входы обучения")
    p.set_defaults(func=cmd_sft_check)
    p.add_argument("--qa", type=Path, default=DEFAULT_PREPARED / "qa")
    p.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER)
    p.add_argument("--output", type=Path, default=DEFAULT_PREPARED / "sft")

    p = sub.add_parser("train-check", parents=[common],
                       help="проверить загрузку QLoRA и прямой проход до обучения")
    p.set_defaults(func=cmd_train_check)
    p.add_argument("--model-dir", type=Path, default=DEFAULT_TRAINING_MODEL)
    p.add_argument("--sft", type=Path, default=DEFAULT_PREPARED / "sft")
    p.add_argument("--qa", type=Path, default=DEFAULT_PREPARED / "qa")
    p.add_argument("--output", type=Path, default=DEFAULT_PREPARED / "train_preflight.json")

    for name, (stage, desc) in STAGES.items():
        p = sub.add_parser(name, parents=[common], help=f"[этап {stage}] {desc}")
        if name == "prepare":
            p.add_argument("--domain", type=Path, default=DEFAULT_DOMAIN)
            p.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
            p.add_argument("--output", type=Path, default=DEFAULT_PREPARED / "corpus")
            p.set_defaults(func=cmd_prepare)
        elif name == "dataset":
            p.add_argument("--corpus", type=Path, default=DEFAULT_PREPARED / "corpus")
            p.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
            p.add_argument("--output", type=Path, default=DEFAULT_PREPARED / "qa")
            p.set_defaults(func=cmd_dataset)
        elif name == "chunk":
            p.set_defaults(func=cmd_chunk)
            p.add_argument("--corpus", type=Path, default=DEFAULT_PREPARED / "corpus")
            p.add_argument("--model-dir", type=Path, default=DEFAULT_EMBEDDER)
            p.add_argument("--output", type=Path, default=DEFAULT_PREPARED / "chunks")
        elif name == "index":
            p.set_defaults(func=cmd_index)
            p.add_argument("--chunks", type=Path, default=DEFAULT_PREPARED / "chunks")
            p.add_argument("--model-dir", type=Path, default=DEFAULT_EMBEDDER)
            p.add_argument("--output", type=Path, default=DEFAULT_PREPARED / "index")
            p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        elif name == "retrieve":
            p.set_defaults(func=cmd_retrieve)
            p.add_argument("--index", type=Path, default=DEFAULT_PREPARED / "index")
            p.add_argument("--model-dir", type=Path, default=DEFAULT_EMBEDDER)
            p.add_argument("--qa", type=Path, default=DEFAULT_PREPARED / "qa")
            p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
            p.add_argument("--method", choices=["bm25", "dense", "hybrid", "metadata_hybrid", "all"],
                           default="metadata_hybrid")
            p.add_argument("--k", type=int, default=3)
            p.add_argument("--scope", choices=["validation", "all"], default="all")
            p.add_argument("--output", type=Path)
            mode = p.add_mutually_exclusive_group(required=True)
            mode.add_argument("--query")
            mode.add_argument("--evaluate", choices=["validation", "test"])
        elif name == "ask":
            p.set_defaults(func=cmd_ask)
            p.add_argument("--question", required=True)
            p.add_argument("--mode", choices=["base", "rag"], default="rag")
            p.add_argument("--index", type=Path, default=DEFAULT_PREPARED / "index")
            p.add_argument("--embedder", type=Path, default=DEFAULT_EMBEDDER)
            p.add_argument("--search-config", type=Path, default=DEFAULT_SEARCH_CONFIG)
            p.add_argument("--model-dir", type=Path, default=DEFAULT_GENERATION_MODEL)
            p.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER)
            p.add_argument("--store", type=Path, default=DEFAULT_OLLAMA_STORE)
        elif name == "evaluate":
            p.set_defaults(func=cmd_evaluate)
            p.add_argument("--split", choices=["validation", "test"], required=True)
            p.add_argument("--modes", nargs="+", choices=["base", "rag", "oracle"],
                           default=["base", "rag", "oracle"])
            p.add_argument("--corpus", type=Path, default=DEFAULT_PREPARED / "corpus")
            p.add_argument("--qa", type=Path, default=DEFAULT_PREPARED / "qa")
            p.add_argument("--index", type=Path, default=DEFAULT_PREPARED / "index")
            p.add_argument("--search-report", type=Path)
            p.add_argument("--model-dir", type=Path, default=DEFAULT_GENERATION_MODEL)
            p.add_argument("--tokenizer-dir", type=Path, default=DEFAULT_TOKENIZER)
            p.add_argument("--store", type=Path, default=DEFAULT_OLLAMA_STORE)
            p.add_argument("--output", type=Path)
            p.add_argument("--limit", type=int)
        else:
            p.set_defaults(func=cmd_not_implemented, stage=stage, stage_desc=desc)

    return parser


def cmd_config_check(args: argparse.Namespace) -> int:
    """Загрузить конфигурацию, прогнать валидацию и напечатать сводку."""
    path = Path(args.config)
    print(f"Конфигурация: {path}")
    try:
        cfg = Config.load(path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nОШИБКА: {exc}", file=sys.stderr)
        return 1

    print()
    for name, value in cfg.summary():
        print(f"  {name:<16} {value}")
    print()
    print("Проверки пройдены: конфигурация корректна.")
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    from pipeline.data.regional import prepare

    try:
        report = prepare(args.domain, args.plan, args.output)
    except (OSError, ValueError, KeyError, ArithmeticError) as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1
    print(f"Корпус: {args.output}")
    print(f"Фактов: {report['facts']}, документов: {report['documents']}")
    return 0


def cmd_dataset(args: argparse.Namespace) -> int:
    from pipeline.dataset.regional import generate

    try:
        report = generate(args.corpus, args.plan, args.output)
    except (OSError, ValueError, KeyError, ArithmeticError) as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1
    print(f"Вопросы и эталоны: {args.output}")
    for split, count in report["counts"].items():
        print(f"  {split}: {count}")
    return 0


def cmd_chunk(args: argparse.Namespace) -> int:
    from pipeline.chunking.token_windows import build_chunks

    try:
        report = build_chunks(args.corpus, args.model_dir, Path(args.config), args.output)
    except (OSError, ValueError, KeyError) as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1
    print(f"Фрагментов: {report['chunks']}, покрытие фактов: {report['fact_coverage']:.2%}")
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    from pipeline.index.store import build_index

    try:
        report = build_index(args.chunks, args.model_dir, Path(args.config), args.output, args.device)
    except (OSError, ValueError, KeyError) as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1
    print(f"Индексов: BM25 и FAISS, векторов: {report['vectors']}, dim={report['dimension']}")
    return 0


def cmd_retrieve(args: argparse.Namespace) -> int:
    import json

    from pipeline.eval.retrieval import evaluate
    from pipeline.retrieval.search import SearchIndex

    try:
        if args.evaluate:
            output = args.output or DEFAULT_PREPARED / f"search_{args.evaluate}.json"
            report = evaluate(args.index, args.model_dir, Path(args.config), args.qa,
                              args.evaluate, args.method, output, args.device)
            for method, metrics in report["metrics"].items():
                at3 = metrics["at_k"]["3"]
                print(f"{method}: Recall@3={at3['recall']:.3f}, "
                      f"nDCG@3={at3['ndcg']:.3f}, "
                      f"AllEvidence@3={at3['all_evidence']:.3f}")
            print(f"Отчёт: {output}")
        else:
            search = SearchIndex(args.index, args.model_dir, Path(args.config), args.scope, args.device)
            results = search.query(args.query, args.method, args.k)
            print(json.dumps(results, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError) as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_sft_check(args: argparse.Namespace) -> int:
    import json

    from pipeline.dataset.sft import prepare_sft

    try:
        report = prepare_sft(args.qa, args.tokenizer_dir, Path(args.config), args.output)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError) as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    import json

    from pipeline.serve.experiment import ask

    try:
        result = ask(args.question, args.mode, index=args.index,
                     embedder=args.embedder, search_config=args.search_config,
                     model_dir=args.model_dir, tokenizer_dir=args.tokenizer_dir,
                     generation_config=Path(args.config), store=args.store,
                     log_path=PROJECT_ROOT / "artifacts" / "ask_ollama.log")
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    import json

    from pipeline.serve.experiment import evaluate

    try:
        output = args.output or DEFAULT_PREPARED / f"baseline_{args.split}"
        search_report = args.search_report or DEFAULT_PREPARED / f"search_{args.split}.json"
        report = evaluate(corpus=args.corpus, qa=args.qa, index=args.index,
                          search_report=search_report, split=args.split, modes=args.modes,
                          generation_config=Path(args.config), model_dir=args.model_dir,
                          tokenizer_dir=args.tokenizer_dir, store=args.store,
                          output=output, limit=args.limit)
        print(json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_train_check(args: argparse.Namespace) -> int:
    import json

    from pipeline.train.preflight import check_training

    try:
        report = check_training(args.model_dir, args.sft, args.qa,
                                Path(args.config), args.output)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f"ОШИБКА: {exc}", file=sys.stderr)
        return 1
    return 0


def cmd_not_implemented(args: argparse.Namespace) -> int:
    """Заглушка для этапов, которые ещё не реализованы."""
    stage = getattr(args, "stage", "?")
    desc = getattr(args, "stage_desc", "")
    print(
        f"Подкоманда '{args.command}' не реализована.\n"
        f"Это этап {stage}: {desc}.\n"
        f"См. docs/ROADMAP.md — подэтапы и критерии готовности.",
        file=sys.stderr,
    )
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.config is None:
        if args.command in {"chunk", "index", "retrieve"}:
            args.config = str(DEFAULT_SEARCH_CONFIG)
        elif args.command in {"ask", "evaluate", "sft-check"}:
            args.config = str(DEFAULT_GENERATION_CONFIG)
        elif args.command == "train-check":
            args.config = str(DEFAULT_TRAINING_CONFIG)
        else:
            args.config = str(DEFAULT_CONFIG_PATH)
    setup_logging(getattr(args, "log_level", None))
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())