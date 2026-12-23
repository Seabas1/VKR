"""Проверка и экспорт входов SFT до запуска обучения."""

from __future__ import annotations

import tempfile
from pathlib import Path

from pipeline.data.regional import digest, read_json, read_jsonl, read_yaml, write_json, write_jsonl
from pipeline.serve.prompts import alias_answer, messages_for, oracle_blocks, prompt_ids


def prepare_sft(qa: Path, tokenizer_dir: Path, config_path: Path, output: Path):
    from transformers import AutoTokenizer

    plan = read_yaml(config_path)
    source = read_json(qa / "manifest.json")
    for filename, sha in source["output_sha256"].items():
        if digest(qa / filename) != sha:
            raise ValueError(f"Изменён датасет: {filename}")
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    if tokenizer.eos_token_id is None:
        raise ValueError("У токенизатора отсутствует EOS")
    datasets = {}
    seen = set()
    for split in ("train", "validation"):
        rows = read_jsonl(qa / f"{split}.jsonl")
        records = []
        context_field = "context" if split == "train" else "oracle_context"
        for row in rows:
            if row["split"] != split or row["id"] in seen:
                raise ValueError("Пересечение примеров разных выборок")
            seen.add(row["id"])
            blocks = oracle_blocks(row[context_field])
            messages, aliases = messages_for(row["question"], blocks, plan)
            if set(row["sources"]) - set(aliases.values()):
                raise ValueError(f"Нет эталонного источника: {row['id']}")
            completion = alias_answer(row["answer"], aliases)
            prefix = prompt_ids(tokenizer, messages)
            completion_ids = tokenizer.encode(completion, add_special_tokens=False)
            completion_ids.append(tokenizer.eos_token_id)
            input_ids = prefix + completion_ids
            if len(input_ids) > plan["training_max_tokens"]:
                raise ValueError(f"{row['id']}: {len(input_ids)} токенов, превышен лимит SFT")
            labels = [-100] * len(prefix) + completion_ids
            records.append({
                "id": row["id"], "split": split, "kind": row["kind"],
                "messages": messages + [{"role": "assistant", "content": completion}],
                "source_aliases": aliases, "input_ids": input_ids,
                "attention_mask": [1] * len(input_ids), "labels": labels,
                "prompt_tokens": len(prefix), "completion_tokens": len(completion_ids),
            })
        datasets[split] = records

    test_ids = {row["id"] for row in read_jsonl(qa / "test.jsonl")}
    if seen & test_ids:
        raise ValueError("Тестовый пример попал в данные SFT")
    if output.exists():
        raise FileExistsError(f"Укажите свободный каталог: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sft-", dir=output.parent) as temp:
        target = Path(temp) / "sft"
        target.mkdir()
        for split, rows in datasets.items():
            write_jsonl(target / f"{split}.jsonl", rows)
        manifest = {
            "qa_manifest_sha256": digest(qa / "manifest.json"),
            "config_sha256": digest(config_path),
            "tokenizer_files": {name: digest(tokenizer_dir / name) for name in
                                ("tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt")
                                if (tokenizer_dir / name).is_file()},
            "training_max_tokens": plan["training_max_tokens"],
            "counts": {split: len(rows) for split, rows in datasets.items()},
            "lengths": {split: {"max": max(len(r["input_ids"]) for r in rows),
                                "min": min(len(r["input_ids"]) for r in rows),
                                "mean": sum(len(r["input_ids"]) for r in rows) / len(rows),
                                "max_completion": max(r["completion_tokens"] for r in rows)}
                        for split, rows in datasets.items()},
            "supervised_tokens": {split: sum(r["completion_tokens"] for r in rows)
                                  for split, rows in datasets.items()},
            "test_examples_exported": 0,
            "output_sha256": {f"{split}.jsonl": digest(target / f"{split}.jsonl")
                              for split in datasets},
        }
        write_json(target / "manifest.json", manifest)
        target.rename(output)
    return manifest

