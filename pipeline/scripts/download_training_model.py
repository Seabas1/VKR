"""Получение точной HF-версии базы Qwen3-1.7B для последующего QLoRA."""

import argparse
import hashlib
import json
from pathlib import Path

from download_generation_model import fetch
from huggingface_hub import snapshot_download

REPO = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
WEIGHTS = {
    "model-00001-of-00002.safetensors":
        (3441185608, "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5"),
    "model-00002-of-00002.safetensors":
        (622329984, "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=Path(__file__).resolve().parents[1]
                        / "artifacts" / "models" / "qwen3-1.7b-hf")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    args.target.mkdir(parents=True, exist_ok=True)
    snapshot_download(REPO, revision=REVISION, local_dir=args.target, allow_patterns=[
        "config.json", "generation_config.json", "model.safetensors.index.json",
        "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt",
        "chat_template.jinja", "LICENSE",
    ])
    for name in WEIGHTS:
        fetch(REPO, name, REVISION, args.target, args.workers)
    result = {}
    for name, (size, expected) in WEIGHTS.items():
        path = args.target / name
        with path.open("rb") as file:
            calculated = hashlib.file_digest(file, "sha256").hexdigest()
        if path.stat().st_size != size or calculated != expected:
            raise ValueError(f"Недостоверный файл весов: {name}")
        result[name] = {"size": size, "sha256": calculated}
    index = json.loads((args.target / "model.safetensors.index.json").read_text(encoding="utf-8"))
    if set(index["weight_map"].values()) != set(WEIGHTS):
        raise ValueError("Шарды не соответствуют индексу модели")
    manifest = {"repository": REPO, "revision": REVISION, "weights": result}
    (args.target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Canonical Qwen3-1.7B checkpoint is complete and verified.", flush=True)


if __name__ == "__main__":
    main()

