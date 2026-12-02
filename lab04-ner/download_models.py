import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import urlopen


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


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
            temporary = target.with_suffix(".part")
            print(f"{name}/{filename}", flush=True)
            with urlopen(f"{base}/{filename}", timeout=90) as response:
                with temporary.open("wb") as file:
                    shutil.copyfileobj(response, file, length=1024 * 1024)
                expected = response.headers.get("Content-Length")
                if expected and temporary.stat().st_size != int(expected):
                    raise OSError(f"Неполная загрузка {filename}")
            if digest and sha256(temporary) != digest:
                raise OSError(f"Контрольная сумма {filename} не совпадает")
            temporary.replace(target)
