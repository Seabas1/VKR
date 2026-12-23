"""Локальная векторизация E5 с нормировкой и проверкой длины входа."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from tqdm import tqdm

from pipeline.config import Config
from pipeline.data.regional import digest


def model_signature(model_dir: Path):
    names = ("config.json", "model.safetensors", "revision.txt")
    return {name: digest(model_dir / name) for name in names if (model_dir / name).is_file()}


class E5Encoder:
    def __init__(self, path: Path, cfg: Config, device: str = "auto"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.cfg = cfg
        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else device
        if self.device == "auto":
            self.device = "cpu"
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA недоступна")
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(path), local_files_only=True)
        self.model.to(self.device).eval()
        if self.device == "cuda":
            self.model.half()
        self.dtype = str(next(self.model.parameters()).dtype)

    def encode(self, texts, prefix, *, progress=False):
        torch = self.torch
        count = len(texts)
        result = np.empty((count, self.cfg.embedding.dim), dtype=np.float32)
        order = sorted(range(count), key=lambda index: (len(texts[index]), index))
        size = self.cfg.embedding.batch_size
        batches = range(0, count, size)
        if progress:
            batches = tqdm(batches, desc="E5", unit="batch")
        with torch.inference_mode():
            for offset in batches:
                indices = order[offset:offset + size]
                batch = self.tokenizer(
                    [prefix + texts[i] for i in indices], padding=True,
                    truncation=False, return_tensors="pt",
                )
                if batch["input_ids"].shape[1] > self.cfg.chunking.max_model_tokens:
                    raise ValueError("Вход эмбеддера превышает лимит токенов")
                batch = {key: value.to(self.device) for key, value in batch.items()}
                hidden = self.model(**batch).last_hidden_state.float()
                mask = batch["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
                vectors = torch.nn.functional.normalize(pooled, p=2, dim=1)
                if vectors.shape[1] != self.cfg.embedding.dim:
                    raise ValueError("Размерность эмбеддингов отличается от конфигурации")
                result[indices] = vectors.cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("Неконечные эмбеддинги")
        return result

