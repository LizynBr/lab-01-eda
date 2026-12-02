import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from urllib.request import urlopen

import requests

BLOCK_SIZE = 16 * 1024 * 1024


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch_block(source, size, folder, start):
    end = min(start + BLOCK_SIZE, size) - 1
    expected_size = end - start + 1
    path = folder / f"{start:012d}"
    if path.exists() and path.stat().st_size == expected_size:
        return path
    for attempt in range(4):
        try:
            response = requests.get(source, params={"download": "true", "offset": start},
                                    headers={"Range": f"bytes={start}-{end}"}, timeout=(20, 45))
            if (response.status_code != 206 or len(response.content) != expected_size
                    or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"):
                raise OSError(f"Неполный диапазон {start}–{end}, HTTP {response.status_code}")
            path.write_bytes(response.content)
            return path
        except (requests.RequestException, OSError):
            if attempt == 3:
                raise
            time.sleep(attempt + 1)


def fetch_weights(source, target, config):
    size = config["weights_bytes"]
    parts = Path("runs/ranges") / target.parent.name
    parts.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".part")
    fetch = partial(fetch_block, source, size, parts)
    with ThreadPoolExecutor(max_workers=8) as pool, temporary.open("wb") as file:
        for part in pool.map(fetch, range(0, size, BLOCK_SIZE)):
            with part.open("rb") as stream:
                shutil.copyfileobj(stream, file)
    if sha256(temporary) != config["weights_sha256"]:
        raise OSError("Контрольная сумма весов не совпадает. Проверьте части в runs/ranges.")
    temporary.replace(target)


if __name__ == "__main__":
    configs = json.loads(Path("configs/models.json").read_text(encoding="utf-8"))
    for name in ("scibert", "rubert"):
        config = configs[name]
        base = f"https://huggingface.co/{config['model']}/resolve/{config['revision']}"
        folder = Path("runs/models") / name
        folder.mkdir(parents=True, exist_ok=True)
        files = ["config.json", "vocab.txt", "pytorch_model.bin"]
        if name == "rubert":
            files.extend(["tokenizer_config.json", "special_tokens_map.json"])
        for filename in files:
            target = folder / filename
            digest = config["weights_sha256"] if filename == "pytorch_model.bin" else None
            if target.is_file() and (digest is None or sha256(target) == digest):
                continue
            source = f"{base}/{filename}"
            print(f"{name}/{filename}", flush=True)
            if digest:
                fetch_weights(source, target, config)
                continue
            temporary = target.with_suffix(".part")
            with urlopen(source, timeout=90) as response:
                with temporary.open("wb") as file:
                    shutil.copyfileobj(response, file, length=1024 * 1024)
                expected = response.headers.get("Content-Length")
                if expected and temporary.stat().st_size != int(expected):
                    raise OSError(f"Неполная загрузка {filename}")
            temporary.replace(target)
