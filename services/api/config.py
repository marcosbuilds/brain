from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from braincore.paths import WORKSPACE_ROOT


@dataclass(frozen=True)
class Settings:
    api_key: str
    environment_id: str
    runtime_bin: Path
    worker_count: int
    queue_capacity: int
    queue_wait_timeout_seconds: float
    request_timeout_seconds: float

    @classmethod
    def from_env(cls) -> "Settings":
        key = os.environ.get("BRAIN_API_KEY", "").strip()
        if len(key) < 32:
            raise RuntimeError("BRAIN_API_KEY must be configured with a high-entropy API key")

        brain_root = Path(__file__).resolve().parents[2]
        runtime_bin_value = os.environ.get("BRAIN_RUNTIME_BIN", "").strip()
        if runtime_bin_value:
            runtime_bin = Path(runtime_bin_value).expanduser()
        else:
            if (WORKSPACE_ROOT / "products").is_dir():
                runtime_bin = WORKSPACE_ROOT / "local" / "build-artifacts" / "brain" / "rust-target" / "release" / "brain"
            else:
                runtime_bin = brain_root / "runtime" / "rust" / "target" / "release" / "brain"

        worker_count = _bounded_int("BRAIN_API_WORKERS", 2, 1, 32)
        queue_capacity = _bounded_int("BRAIN_API_QUEUE_CAPACITY", 128, 1, 100_000)
        queue_wait_timeout = _bounded_float("BRAIN_API_QUEUE_WAIT_TIMEOUT_SECONDS", 60.0, 1.0, 3600.0)
        request_timeout = _bounded_float("BRAIN_API_REQUEST_TIMEOUT_SECONDS", 300.0, 1.0, 3600.0)
        environment_id = os.environ.get("BRAIN_ENVIRONMENT", "brain")
        if not _valid_id(environment_id):
            raise RuntimeError("BRAIN_ENVIRONMENT contains unsupported characters")

        return cls(
            api_key=key,
            environment_id=environment_id,
            runtime_bin=runtime_bin,
            worker_count=worker_count,
            queue_capacity=queue_capacity,
            queue_wait_timeout_seconds=queue_wait_timeout,
            request_timeout_seconds=request_timeout,
        )


def _bounded_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.environ.get(name)
    try:
        value = default if raw is None else int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise RuntimeError(f"{name} must be between {minimum} and {maximum}")
    return value


def _bounded_float(name: str, default: float, minimum: float, maximum: float) -> float:
    raw = os.environ.get(name)
    try:
        value = default if raw is None else float(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a number") from exc
    if not minimum <= value <= maximum:
        raise RuntimeError(f"{name} must be between {minimum} and {maximum}")
    return value


def _valid_id(value: str) -> bool:
    return bool(value) and len(value) <= 128 and all(
        char.isascii() and (char.isalnum() or char in "._:-") for char in value
    )
