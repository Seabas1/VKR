"""Изолированный локальный экземпляр Ollama с проверенной GGUF."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import time
from pathlib import Path

import requests


class LocalOllama:
    def __init__(self, model_dir: Path, store: Path, plan: dict, log_path: Path):
        self.plan = plan
        self.model_dir = model_dir.resolve()
        self.store = store.resolve()
        self.log_path = log_path.resolve()
        self.process = None
        self.log = None
        self.manifest = json.loads((self.model_dir / "manifest.json").read_text(encoding="utf-8"))
        self.gguf = self.model_dir / self.manifest["filename"]
        with self.gguf.open("rb") as file:
            actual = hashlib.file_digest(file, "sha256").hexdigest()
        if actual != self.manifest["sha256"]:
            raise ValueError("Контрольная сумма GGUF не совпадает с манифестом")
        self.name = f"regional-qwen3-1.7b:{actual[:12]}"
        self.base_url = None

    def _request(self, method, endpoint, payload=None, timeout=120):
        response = requests.request(method, self.base_url + endpoint, json=payload, timeout=timeout)
        response.raise_for_status()
        return response.json()

    def __enter__(self):
        # Свободный локальный порт и собственное хранилище не затрагивают модели пользователя.
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        host = f"127.0.0.1:{port}"
        self.base_url = f"http://{host}"
        self.store.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = self.log_path.open("ab")
        env = dict(os.environ, OLLAMA_HOST=host, OLLAMA_MODELS=str(self.store),
                   OLLAMA_NUM_PARALLEL=str(self.plan["parallel_requests"]),
                   OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_FLASH_ATTENTION="1")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            self.process = subprocess.Popen(["ollama", "serve"], env=env,
                                            stdout=self.log, stderr=self.log, creationflags=flags)
            for _ in range(120):
                if self.process.poll() is not None:
                    raise RuntimeError(f"Ollama завершился при запуске. Журнал: {self.log_path}")
                try:
                    self.version = self._request("GET", "/api/version", timeout=1)
                    break
                except requests.RequestException:
                    time.sleep(0.5)
            else:
                raise RuntimeError("Локальная служба Ollama не отвечает")

            existing = self._request("GET", "/api/tags")["models"]
            if not any(model["name"] == self.name for model in existing):
                modelfile = self.store / "Modelfile.regional"
                modelfile.write_text(f"FROM {self.gguf.as_posix()}\n", encoding="utf-8")
                subprocess.run(["ollama", "create", self.name, "-f", str(modelfile)],
                               env=env, stdout=self.log, stderr=self.log, check=True,
                               creationflags=flags)
            # Один короткий запрос прогревает модель до начала измерения.
            self.generate([{"role": "user", "content": "Ответь одним словом: готов."}], max_tokens=8)
            self.residency = self._request("GET", "/api/ps")
            return self
        except BaseException:
            self.close()
            raise

    def generate(self, messages, max_tokens=None):
        data = self._request("POST", "/api/chat", {
            "model": self.name, "messages": messages, "stream": False, "think": False,
            "keep_alive": "10m",
            "options": {
                "num_ctx": self.plan["context_tokens"],
                "num_predict": max_tokens or self.plan["max_new_tokens"],
                "temperature": self.plan["temperature"], "seed": self.plan["seed"],
            },
        }, timeout=300)
        message = data.get("message", {})
        return {
            "raw_answer": message.get("content", "").strip(),
            "thinking": message.get("thinking", ""),
            "done_reason": data.get("done_reason"),
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "output_tokens": data.get("eval_count", 0),
            "total_seconds": data.get("total_duration", 0) / 1e9,
            "generation_seconds": data.get("eval_duration", 0) / 1e9,
        }

    def close(self):
        if self.process and self.process.poll() is None:
            try:
                self._request("POST", "/api/generate", {"model": self.name, "keep_alive": 0},
                              timeout=10)
            except requests.RequestException:
                pass
            self.process.terminate()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.log:
            self.log.close()
            self.log = None

    def __exit__(self, *_):
        self.close()

