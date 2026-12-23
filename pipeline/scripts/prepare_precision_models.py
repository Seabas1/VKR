"""Import the same official checkpoint twice in an isolated Ollama store."""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import time
from pathlib import Path

import requests

from pipeline.data.regional import digest, write_json
from pipeline.train.preflight import verify_checkpoint


def prepare(source, target, store):
    checkpoint = verify_checkpoint(source)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        host = f"127.0.0.1:{sock.getsockname()[1]}"
    target.mkdir(parents=True, exist_ok=True)
    store.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OLLAMA_HOST=host, OLLAMA_MODELS=str(store.resolve()))
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    modelfile = target / "Modelfile"
    modelfile.write_text(f"FROM {source.resolve().as_posix()}\n", encoding="utf-8")
    with (target / "conversion.log").open("ab") as log:
        server = subprocess.Popen(["ollama", "serve"], env=env, stdout=log, stderr=log,
                                  creationflags=flags)
        try:
            for _ in range(120):
                try:
                    version = requests.get(f"http://{host}/api/version", timeout=1).json()
                    break
                except requests.RequestException:
                    if server.poll() is not None:
                        raise RuntimeError("Ollama conversion service stopped") from None
                    time.sleep(0.5)
            else:
                raise RuntimeError("Ollama conversion service did not start")
            for name, quant in (("reference", None), ("q4", "Q4_K_M")):
                model_name = f"qwen3-precision-{name}:latest"
                output = target / name
                manifest_path = output / "manifest.json"
                if manifest_path.exists():
                    existing = json.loads(manifest_path.read_text(encoding="utf-8"))
                    if existing["source_manifest_sha256"] != digest(source / "manifest.json"):
                        raise ValueError(f"Different source checkpoint: {output}")
                    with (output / existing["filename"]).open("rb") as file:
                        if hashlib.file_digest(file, "sha256").hexdigest() != existing["sha256"]:
                            raise ValueError(f"Damaged GGUF: {output}")
                    continue
                command = ["ollama", "create", model_name, "-f", str(modelfile.resolve())]
                if quant:
                    command.extend(["--quantize", quant])
                print(f"Importing {name} from canonical checkpoint", flush=True)
                subprocess.run(command, env=env, stdout=log, stderr=log, check=True,
                               creationflags=flags)
                response = requests.post(f"http://{host}/api/show", json={"model": model_name}, timeout=30)
                response.raise_for_status()
                details = response.json()["details"]
                actual = details["quantization_level"]
                if actual.upper() not in ({"Q4_K_M"} if quant else {"F16", "BF16", "F32"}):
                    raise ValueError(f"Unexpected precision {actual} for {name}")
                model_manifest = store / "manifests/registry.ollama.ai/library" / model_name.split(":")[0] / "latest"
                layers = json.loads(model_manifest.read_text(encoding="utf-8"))["layers"]
                layer = next(layer for layer in layers if layer["mediaType"] == "application/vnd.ollama.image.model")
                sha = layer["digest"].removeprefix("sha256:")
                blob = store / "blobs" / f"sha256-{sha}"
                with blob.open("rb") as file:
                    if file.read(4) != b"GGUF":
                        raise ValueError("Exported model is not GGUF")
                    file.seek(0)
                    if hashlib.file_digest(file, "sha256").hexdigest() != sha:
                        raise ValueError("Exported GGUF checksum differs")
                output.mkdir(exist_ok=True)
                filename = f"Qwen3-1.7B-{actual}.gguf"
                if not (output / filename).exists():
                    os.link(blob, output / filename)
                write_json(manifest_path, {"repository": checkpoint["repository"],
                                           "revision": checkpoint["revision"],
                                           "source_manifest_sha256": digest(source / "manifest.json"),
                                           "filename": filename, "sha256": sha, "size": blob.stat().st_size,
                                           "quantization": actual, "conversion_runtime": version})
                print(f"Verified {actual}: {blob.stat().st_size:,} bytes", flush=True)
        finally:
            server.terminate()
            server.wait(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1] / "artifacts/models"
    parser.add_argument("--source", type=Path, default=root / "qwen3-1.7b-hf")
    parser.add_argument("--target", type=Path, default=root / "qwen3-precision")
    parser.add_argument("--store", type=Path, default=root / "qwen3-precision-store")
    args = parser.parse_args()
    prepare(args.source, args.target, args.store)
