"""Download verified GGUF via resumable parallel ranges."""

import argparse
import concurrent.futures
import hashlib
import json
import shutil
import time
from pathlib import Path

import requests
from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url

REPO = "bartowski/Qwen_Qwen3-1.7B-GGUF"


def fetch(repo, filename, revision, target, workers):
    url = hf_hub_url(repo, filename, revision=revision)
    metadata = get_hf_file_metadata(url)
    size = int(metadata.size)
    etag = metadata.etag.strip('"')
    target.mkdir(parents=True, exist_ok=True)
    output = target / filename
    if output.is_file():
        with output.open("rb") as file:
            if output.stat().st_size != size or hashlib.file_digest(file, "sha256").hexdigest() != etag:
                raise ValueError(f"Incorrect existing model: {output}")
    else:
        directory = target / f".ranges-{etag}"
        directory.mkdir(exist_ok=True)
        block = 16 * 1024 * 1024
        ranges = [(a, min(a + block - 1, size - 1)) for a in range(0, size, block)]
        print(f"Downloading {filename}, {size / 1e9:.2f} GB, {len(ranges)} ranges", flush=True)

        def fetch_range(bounds):
            a, b = bounds
            part = directory / f"{a:012d}.part"
            length = b - a + 1
            if part.exists() and part.stat().st_size > length:
                part.unlink()
            if part.exists() and part.stat().st_size == length:
                return part
            for attempt in range(10):
                try:
                    saved = part.stat().st_size if part.exists() else 0
                    if saved == length:
                        return part
                    first = a + saved
                    with requests.get(url, headers={"Range": f"bytes={first}-{b}"},
                                      stream=True, timeout=(45, 100)) as response:
                        expected = f"bytes {first}-{b}/{size}"
                        if response.status_code != 206 or response.headers.get("content-range") != expected:
                            raise ValueError(f"Incorrect range response: {response.status_code}")
                        with part.open("ab") as file:
                            for data in response.iter_content(256 * 1024):
                                file.write(data)
                    if part.stat().st_size != length:
                        raise ValueError("Incomplete range")
                    return part
                except (requests.RequestException, OSError, ValueError):
                    if attempt == 9:
                        raise
                    time.sleep(min(2 ** attempt, 15))

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            jobs = {executor.submit(fetch_range, interval): interval for interval in ranges}
            for number, job in enumerate(concurrent.futures.as_completed(jobs), 1):
                job.result()
                if number == len(ranges) or number % 5 == 0:
                    print(f"Ranges ready: {number}/{len(ranges)}", flush=True)
        pending = directory / "complete.bin"
        with pending.open("wb") as file:
            for a, _ in ranges:
                with (directory / f"{a:012d}.part").open("rb") as part:
                    shutil.copyfileobj(part, file)
        with pending.open("rb") as file:
            actual = hashlib.file_digest(file, "sha256").hexdigest()
        if pending.stat().st_size != size or actual != etag:
            raise ValueError("GGUF size or SHA-256 does not match Hugging Face")
        pending.rename(output)
        for a, _ in ranges:
            (directory / f"{a:012d}.part").unlink()
        directory.rmdir()

    manifest = {"repository": repo, "revision": revision, "filename": filename,
                "size": size, "sha256": etag}
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Verified model: {output}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, default=Path(__file__).resolve().parents[1]
                        / "artifacts" / "models" / "qwen3-1.7b-q4")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    info = HfApi().model_info(REPO)
    filename = next(item.rfilename for item in info.siblings
                    if item.rfilename.lower().endswith("q4_k_m.gguf"))
    fetch(REPO, filename, info.sha, args.target, args.workers)


if __name__ == "__main__":
    main()

