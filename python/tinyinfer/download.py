# DRAFT - research code, results unreviewed.
"""Download pinned model files and verify their SHA-256.  Usage: python -m tinyinfer.download"""
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

MANIFEST = json.loads(Path(__file__).with_name("models.json").read_text(encoding="utf-8"))["models"]
# Outside the repository, so weights are neither committed nor synced by OneDrive.
MODELS_DIR = Path(
    os.environ.get("TINYINFER_MODELS")
    or Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "tinyinfer" / "models"
)


def model_dir(name):
    return MODELS_DIR / name


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name):
    spec = MANIFEST[name]
    out = model_dir(name)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{spec['repo']} @ {spec['revision']}\n  licence: {spec['licence']} ({spec['licence_url']})")
    for filename, meta in spec["files"].items():
        path = out / filename
        if path.exists() and sha256(path) == meta["sha256"]:
            print(f"  ok        {filename}")
            continue
        url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{filename}"
        part = path.with_name(path.name + ".part")
        # A dropped connection ends read() early without an error, so resume until the size is right.
        for _ in range(20):
            done = part.stat().st_size if part.exists() else 0
            if done >= meta["size"]:
                break
            request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
            try:
                with urllib.request.urlopen(request, timeout=60) as r:
                    with open(part, "ab" if r.status == 206 else "wb") as f:
                        while chunk := r.read(1 << 20):
                            f.write(chunk)
            except OSError as e:
                print(f"  retrying  {filename}: {e}")
        if (size := part.stat().st_size if part.exists() else 0) != meta["size"]:
            part.unlink(missing_ok=True)
            raise SystemExit(f"wrong size for {filename}: expected {meta['size']}, got {size}")
        if (got := sha256(part)) != meta["sha256"]:
            part.unlink()
            raise SystemExit(f"checksum mismatch for {filename}: expected {meta['sha256']}, got {got}")
        os.replace(part, path)
        print(f"  fetched   {filename} ({meta['size']} bytes)")


if __name__ == "__main__":
    for model in sys.argv[1:] or MANIFEST:
        fetch(model)
