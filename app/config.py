"""Runtime configuration, overridable through environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass

_TRUE = {"1", "true", "yes", "on", "y", "t"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw not in (None, "") else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw not in (None, "") else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    return raw.strip().lower() in _TRUE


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
    # When False (the product default) a process shutdown only detaches the
    # shared-memory segments; the slot records + bytes stay in /dev/shm so a
    # restarted API can reconcile them.  Test/e2e processes set this True to
    # unlink their uniquely-prefixed segments on exit.
    unlink_on_close: bool = False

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
            unlink_on_close=_env_bool("MASK_UNLINK_ON_CLOSE", False),
        )
