"""Загрузка закреплённой версии открытой модели E5 для локального поиска."""

import argparse
import hashlib
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
WEIGHTS_SHA256 = "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1]
                        / "artifacts" / "models" / "multilingual-e5-small")
    args = parser.parse_args()
    required = ("config.json", "model.safetensors", "tokenizer.json",
                "tokenizer_config.json", "sentencepiece.bpe.model")
    if all((args.output / name).is_file() for name in required):
        with (args.output / "model.safetensors").open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() == WEIGHTS_SHA256:
                (args.output / "revision.txt").write_text(REVISION + "\n", encoding="utf-8")
                print(f"Модель уже проверена: {args.output}")
                return
    snapshot_download(MODEL, revision=REVISION, local_dir=args.output, allow_patterns=[
        "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "sentencepiece.bpe.model", "modules.json",
        "sentence_bert_config.json", "config_sentence_transformers.json",
        "1_Pooling/config.json", "README.md",
    ])
    with (args.output / "model.safetensors").open("rb") as file:
        own_hash = hashlib.file_digest(file, "sha256").hexdigest()
    if own_hash != WEIGHTS_SHA256:
        raise ValueError("Контрольная сумма весов не совпала с закреплённой версией")
    (args.output / "revision.txt").write_text(REVISION + "\n", encoding="utf-8")
    print(f"Модель: {args.output}. SHA-256: {own_hash}")


if __name__ == "__main__":
    main()

