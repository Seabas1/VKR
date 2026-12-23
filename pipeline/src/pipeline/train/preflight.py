"""Проверка канонического чекпойнта, токенизатора и загрузки QLoRA до обучения."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

from pipeline.config import Config
from pipeline.data.regional import digest, read_json, read_jsonl, write_json
from pipeline.serve.prompts import prompt_ids


def verify_checkpoint(model_dir: Path):
    manifest_path = model_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Загрузка официального чекпойнта не завершена: {model_dir}")
    manifest = read_json(manifest_path)
    weights = manifest.get("weights", {})
    index = read_json(model_dir / "model.safetensors.index.json")
    if not weights or set(index["weight_map"].values()) != set(weights):
        raise ValueError("Шарды официального чекпойнта не готовы")
    for name, metadata in weights.items():
        path = model_dir / name
        if not path.is_file() or path.stat().st_size != metadata["size"]:
            raise ValueError(f"Отсутствует полный файл весов: {name}")
        with path.open("rb") as file:
            calculated = hashlib.file_digest(file, "sha256").hexdigest()
        if calculated != metadata["sha256"]:
            raise ValueError(f"Неверная контрольная сумма: {name}")
    return manifest


def verify_sft(sft_dir: Path, tokenizer, max_seq_len: int):
    manifest = read_json(sft_dir / "manifest.json")
    data = {}
    seen = set()
    for split in ("train", "validation"):
        path = sft_dir / f"{split}.jsonl"
        if digest(path) != manifest["output_sha256"][path.name]:
            raise ValueError(f"Изменён SFT-набор: {split}")
        rows = read_jsonl(path)
        if len(rows) != manifest["counts"][split]:
            raise ValueError(f"Изменилось количество примеров: {split}")
        for row in rows:
            if row["split"] != split or row["id"] in seen:
                raise ValueError(f"Повторный пример или неверная часть: {row['id']}")
            seen.add(row["id"])
            prefix = prompt_ids(tokenizer, row["messages"][:-1])
            completion = tokenizer.encode(row["messages"][-1]["content"], add_special_tokens=False)
            completion.append(tokenizer.eos_token_id)
            expected = prefix + completion
            if row["input_ids"] != expected:
                raise ValueError(f"Токенизация канонического чекпойнта отличается: {row['id']}")
            if row["labels"] != [-100] * len(prefix) + completion:
                raise ValueError(f"Неверная маска функции потерь: {row['id']}")
            if row["attention_mask"] != [1] * len(expected) or len(expected) > max_seq_len:
                raise ValueError(f"Вход не укладывается в лимит: {row['id']}")
        data[split] = rows
    return manifest, data


def check_training(model_dir: Path, sft_dir: Path, qa_dir: Path,
                   config_path: Path, output: Path, device: str = "cuda"):
    checkpoint = verify_checkpoint(model_dir)

    import bitsandbytes as bnb
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    cfg = Config.load(config_path)
    training = cfg.training
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    sft_manifest, data = verify_sft(sft_dir, tokenizer, training.max_seq_len)
    test_path = qa_dir / "test.jsonl"
    qa_manifest = read_json(qa_dir / "manifest.json")
    if digest(test_path) != qa_manifest["output_sha256"][test_path.name]:
        raise ValueError("Изменён итоговый тест")
    test_ids = {row["id"] for row in read_jsonl(test_path)}
    if test_ids & {row["id"] for rows in data.values() for row in rows}:
        raise ValueError("В SFT попал тестовый пример")
    if sft_manifest["qa_manifest_sha256"] != digest(qa_dir / "manifest.json"):
        raise ValueError("SFT и исходный датасет принадлежат разным версиям")
    if device != "cuda" or not torch.cuda.is_available():
        raise ValueError("Для этой проверки QLoRA нужна CUDA")
    if output.exists():
        raise FileExistsError(f"Укажите свободный путь: {output}")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    free_before, total = torch.cuda.mem_get_info()
    print("Загрузка NF4 Qwen3-1.7B для проверки QLoRA...", flush=True)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type=training.quant_type,
        bnb_4bit_use_double_quant=training.double_quant,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), local_files_only=True, quantization_config=quantization,
        device_map={"": 0}, dtype=torch.float16,
    )
    quantized_layers = sum(isinstance(module, bnb.nn.Linear4bit) for module in model.modules())
    if not quantized_layers:
        raise ValueError("Модель не содержит слоёв Linear4bit")
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    adapter_config = LoraConfig(
        task_type="CAUSAL_LM", r=training.rank, lora_alpha=training.alpha,
        lora_dropout=training.dropout, target_modules=training.target_modules, bias="none",
    )
    model = get_peft_model(model, adapter_config)
    trainable, total_params = model.get_nb_trainable_parameters()
    if trainable <= 0 or trainable >= total_params:
        raise ValueError("Некорректное число обучаемых параметров")
    assert all(not parameter.requires_grad or "lora_" in name
               for name, parameter in model.named_parameters()), "Незамороженный базовый параметр"
    print(f"NF4 слоёв: {quantized_layers}; обучаемых параметров LoRA: {trainable:,}", flush=True)

    # Проверяем наиболее длинный реальный пример. Без вычисления градиентов, оптимизатора и обновления весов.
    longest = max(data["train"], key=lambda row: len(row["input_ids"]))
    inputs = {key: torch.tensor([longest[key]], dtype=torch.long, device=device)
              for key in ("input_ids", "attention_mask", "labels")}
    model.eval()
    print(f"Проверка прямого прохода: {len(longest['input_ids'])} токенов", flush=True)
    with torch.no_grad():
        result = model(**inputs, use_cache=False)
        loss = float(result.loss.detach().cpu())
    del result
    if not math.isfinite(loss):
        raise ValueError("Loss прямого прохода не является конечным")
    torch.cuda.synchronize()
    report = {
        "base_checkpoint": checkpoint, "sft_manifest_sha256": digest(sft_dir / "manifest.json"),
        "config_sha256": digest(config_path), "gpu": torch.cuda.get_device_name(0),
        "gpu_total_bytes": total, "gpu_free_before_bytes": free_before,
        "max_allocated_bytes": torch.cuda.max_memory_allocated(),
        "max_reserved_bytes": torch.cuda.max_memory_reserved(),
        "quantized_linear_layers": quantized_layers, "quant_type": training.quant_type,
        "lora_rank": training.rank, "lora_alpha": training.alpha,
        "target_modules": training.target_modules,
        "trainable_parameters": trainable, "total_parameters": total_params,
        "trainable_fraction": trainable / total_params,
        "train_examples": len(data["train"]), "validation_examples": len(data["validation"]),
        "test_examples": 0, "forward_example": longest["id"],
        "forward_tokens": len(longest["input_ids"]), "forward_loss": loss,
        "optimizer_steps": 0, "backward_passes": 0, "adapter_saved": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    return report

