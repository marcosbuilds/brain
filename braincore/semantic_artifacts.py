"""Pinned local artifact metadata for the experimental semantic retriever."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .paths import BRAIN_ROOT


MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_REPOSITORY = "Qdrant/paraphrase-multilingual-MiniLM-L12-v2-onnx-Q"
MODEL_REVISION = "faf4aa4225822f3bc6376869cb1164e8e3feedd0"
MODEL_DIMENSION = 384
MODEL_LICENSE = "Apache-2.0"
MODEL_FILES = {
    "model_optimized.onnx": {
        "bytes": 235052644,
        "sha256": "634d0f66c29dc934c8fa72b8a4fe91dd4d420a22f1d82a241058d4316e659a99",
    },
    "tokenizer.json": {
        "bytes": 17083009,
        "sha256": "fa685fc160bbdbab64058d4fc91b60e62d207e8dc60b9af5c002c5ab946ded00",
    },
    "tokenizer_config.json": {
        "bytes": 1416,
        "sha256": "0666eebf692422757e1dddf3c9fb1ded73ba3dc726c5828671fc89e45bf3609f",
    },
    "config.json": {
        "bytes": 673,
        "sha256": "c8ec081fdad2df991bf5abbf18418fec7a5cdaa421f60ffb060a30040b8c376f",
    },
    "special_tokens_map.json": {
        "bytes": 964,
        "sha256": "8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835",
    },
}


def workspace_root() -> Path:
    return BRAIN_ROOT


def cache_root(root: Path | None = None) -> Path:
    return (root or workspace_root()) / "local" / "runtime" / "fastembed-cache"


def snapshot_dir(root: Path | None = None) -> Path:
    cache = cache_root(root)
    return (
        cache
        / f"models--{MODEL_REPOSITORY.replace('/', '--')}"
        / "snapshots"
        / MODEL_REVISION
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_artifacts(root: Path | None = None) -> dict[str, object]:
    """Check the complete pinned tokenizer and ONNX bundle without network access."""
    directory = snapshot_dir(root)
    verified: dict[str, dict[str, object]] = {}
    for filename, expected in MODEL_FILES.items():
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(filename)
        actual_size = path.stat().st_size
        if actual_size != expected["bytes"]:
            raise ValueError(f"size mismatch: {filename}")
        actual_hash = sha256_file(path)
        if actual_hash != expected["sha256"]:
            raise ValueError(f"sha256 mismatch: {filename}")
        verified[filename] = {"bytes": actual_size, "sha256": actual_hash}
    return {
        "model": MODEL_NAME,
        "repository": MODEL_REPOSITORY,
        "revision": MODEL_REVISION,
        "dimension": MODEL_DIMENSION,
        "license": MODEL_LICENSE,
        "files": verified,
    }
