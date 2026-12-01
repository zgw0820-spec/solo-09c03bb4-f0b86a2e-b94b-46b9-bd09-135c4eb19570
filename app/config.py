"""Runtime configuration, overridable through environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    width: int = 64
    height: int = 64
    ttl_seconds: float = 10.0
    capacity: int = 2
    max_upload_bytes: int = 1_048_576
    sweep_interval: float = 0.25
    claim_idle_timeout: float | None = 120.0
    shm_prefix: str | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        raw_idle = os.environ.get("CLAIM_IDLE_TIMEOUT_SECONDS", "120")
        idle = None if raw_idle.strip().lower() in {"", "none", "off"} else float(raw_idle)
        return cls(
            width=_env_int("MASK_WIDTH", 64),
            height=_env_int("MASK_HEIGHT", 64),
            ttl_seconds=_env_float("MASK_TTL_SECONDS", 10.0),
            capacity=_env_int("MASK_SLOT_CAPACITY", 2),
            max_upload_bytes=_env_int("MAX_UPLOAD_BYTES", 1_048_576),
            sweep_interval=_env_float("SLOT_SWEEP_INTERVAL", 0.25),
            claim_idle_timeout=idle,
            shm_prefix=os.environ.get("MASK_SHM_PREFIX") or None,
        )
