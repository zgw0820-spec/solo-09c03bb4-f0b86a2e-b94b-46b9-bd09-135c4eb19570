"""Two-slot shared-memory handoff between the API and local review processes.

State machine per slot::

    free --reserve--> reserved --commit--> published --claim--> held
      ^                   |                   |                    |
      |                 abort          expiry (unclaimed)      release
      +-------------------+-------------------+--------------------+
        (held slots are also reclaimed if their reader goes idle)

Persistence and restart recovery
---------------------------------
Each slot is one POSIX shared-memory file (``/dev/shm/<prefix>-<i>``) laid out
as::

    [ mask payload : width*height bytes ][ slot record header : 4096 B ]

The mask stays at offset 0 with its original size, so readers that mapped only
the payload (the reviewer's ``ReadOnlySegment``) keep working unchanged.  The
tail header is a checksummed JSON record carrying the slot state, the original
``result_id``, the original ``claim_token``, the sha256 digest of the payload,
wall-clock deadlines and stats.  The header is rewritten on every transition
(reserve / commit / claim / release-clear); the header write is the commit
point for a published result.

When the API process restarts *inside the same Linux IPC namespace* (the
``/dev/shm`` files survive), ``SlotManager`` reconciles every slot at startup:

* valid record + digest matches + published and still before its wall-clock
  deadline  -> restore ``published`` with the **same result_id**;
* valid record + digest matches + ``held`` -> restore ``held`` with the
  **same claim_token**, so the review process can finish reading and release
  with the original token even past the publish deadline;
* ``free`` / freshly created segment -> empty slot, immediately usable;
* published but past deadline -> clear, reason ``expired_unclaimed``;
* digest mismatch -> clear, reason ``content_corrupt``;
* leftover ``reserved`` record (process died during inference/write) ->
  clear, reason ``write_interrupted``;
* magic/checksum/JSON failure or unknown state -> clear,
  reason ``header_corrupt``.

Every recovery outcome is available from :meth:`recovery_report` and exposed
by the HTTP API and the web page.  A successful release writes a durable
``free`` record before zeroing the payload, so a released result can never
reappear after a restart.

Segments are opened with raw ``/dev/shm`` + ``mmap`` (no
``multiprocessing`` resource tracker), so a ``SIGKILL`` of the API cannot
trigger an auto-unlink.  ``close()`` only detaches unless ``unlink=True``
(or the manager was built with ``unlink_on_close=True``, which the tests use
to clean up their unique prefixes).
"""

from __future__ import annotations

import hashlib
import json
import mmap
import os
import struct
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from multiprocessing import shared_memory
from typing import Callable, Optional

import numpy as np

STATUS_FREE = "free"
STATUS_RESERVED = "reserved"
STATUS_PUBLISHED = "published"
STATUS_HELD = "held"

# -- on-segment record layout -------------------------------------------------
HEADER_MAGIC = b"GSBSLOT1"  # 8 bytes
HEADER_VERSION = 1
HEADER_PREFIX = 64  # packed fixed prefix lives in the first 64 header bytes
HEADER_SIZE = 4096  # total header region at the tail of every segment
# magic(8) version(H) flags(H) json_len(I) sha256(json)(32) + 16 pad = 64.
_PREFIX_STRUCT = struct.Struct("<8sHHI32s16x")
assert _PREFIX_STRUCT.size == HEADER_PREFIX

RECOVERY_NEW_FREE = "new_free"
RECOVERY_FREE = "recovered_free"
RECOVERY_PUBLISHED = "recovered_published"
RECOVERY_HELD = "recovered_held"
RECOVERY_DISCARDED = "discarded"

REASON_EXPIRED = "expired_unclaimed"
REASON_CORRUPT = "content_corrupt"
REASON_INTERRUPTED = "write_interrupted"
REASON_HEADER = "header_corrupt"


class SlotsExhausted(RuntimeError):
    """No slot can accept a new result right now."""


class ClaimRejected(RuntimeError):
    """The result cannot be claimed (unknown, expired, or already claimed)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


# -- low-level segment + record helpers ---------------------------------------
class PosixShm:
    """A writable mapping of a ``/dev/shm`` segment with explicit lifetime.

    Unlike :class:`multiprocessing.shared_memory.SharedMemory` this never
    registers the name with the resource tracker, so killing the owning
    process cannot unlink the segment.  The object exposes ``buf`` (the
    :class:`mmap.mmap`) and ``name`` for drop-in use.
    """

    def __init__(self, name: str, total_size: int) -> None:
        self.name = name
        self.total_size = total_size
        self.created = False
        self._path = os.path.join("/dev/shm", name.lstrip("/"))
        self._fd: Optional[int] = None
        self._map: Optional[mmap.mmap] = None
        self._view: Optional[memoryview] = None
        self._fallback: Optional[shared_memory.SharedMemory] = None
        self.buf: object

        if os.path.isdir("/dev/shm"):
            try:
                self._fd = os.open(
                    self._path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600
                )
                os.ftruncate(self._fd, total_size)
                self.created = True
            except FileExistsError:
                self._fd = os.open(self._path, os.O_RDWR)
                if os.fstat(self._fd).st_size != total_size:
                    # An incompatible leftover (e.g. the old layout whose
                    # segment was exactly the mask size) cannot hold a v1
                    # record: remove and recreate it.
                    os.close(self._fd)
                    self._fd = None
                    os.unlink(self._path)
                    self._fd = os.open(
                        self._path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600
                    )
                    os.ftruncate(self._fd, total_size)
                    self.created = True
            self._map = mmap.mmap(self._fd, total_size, access=mmap.ACCESS_WRITE)
            # A memoryview (unlike slicing the mmap itself) supports slice
            # assignment and mirrors the old SharedMemory.buf interface.
            self._view = memoryview(self._map)
            self.buf = self._view
        else:  # pragma: no cover - non-POSIX fallback
            self._fallback = shared_memory.SharedMemory(
                name=name, create=True, size=total_size
            )
            self.buf = self._fallback.buf
            self.created = True

    def close(self) -> None:
        if self._view is not None:
            try:
                self._view.release()
            except ValueError:
                pass
            self._view = None
            self.buf = None
        if self._map is not None:
            self._map.close()
            self._map = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        if self._fallback is not None:
            self._fallback.close()
            self._fallback = None

    def unlink(self) -> None:
        if self._path and os.path.exists(self._path):
            os.unlink(self._path)
        if self._fallback is not None:  # pragma: no cover
            try:
                self._fallback.unlink()
            except FileNotFoundError:
                pass


def encode_record(record: dict) -> bytes:
    """Serialize a slot record into the fixed header region."""
    body = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if len(body) > HEADER_SIZE - HEADER_PREFIX:
        raise ValueError("slot record is too large for the header region")
    checksum = hashlib.sha256(body).digest()
    prefix = _PREFIX_STRUCT.pack(
        HEADER_MAGIC, HEADER_VERSION, 0, len(body), checksum
    )
    return prefix + body


def write_record(seg: PosixShm, header_offset: int, record: dict) -> None:
    blob = encode_record(record)
    region = seg.buf[header_offset : header_offset + HEADER_SIZE]  # type: ignore[index]
    region[: len(blob)] = blob
    # Zero the tail so a shorter new record cannot leave stale JSON bytes.
    region[len(blob) :] = b"\x00" * (HEADER_SIZE - len(blob))


def read_record(seg: PosixShm, header_offset: int) -> tuple[Optional[dict], Optional[str]]:
    """Return ``(record, None)`` or ``(None, REASON_HEADER)`` for a bad header."""
    try:
        raw = bytes(seg.buf[header_offset : header_offset + HEADER_SIZE])  # type: ignore[index]
    except (ValueError, OSError):
        return None, REASON_HEADER
    if len(raw) < HEADER_PREFIX or raw[: len(HEADER_MAGIC)] != HEADER_MAGIC:
        return None, REASON_HEADER
    try:
        magic, version, _flags, json_len, checksum = _PREFIX_STRUCT.unpack(
            raw[:HEADER_PREFIX]
        )
    except struct.error:
        return None, REASON_HEADER
    if (
        magic != HEADER_MAGIC
        or version != HEADER_VERSION
        or json_len <= 0
        or json_len > HEADER_SIZE - HEADER_PREFIX
    ):
        return None, REASON_HEADER
    body = raw[HEADER_PREFIX : HEADER_PREFIX + json_len]
    if hashlib.sha256(body).digest() != checksum:
        return None, REASON_HEADER
    try:
        record = json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None, REASON_HEADER
    if not isinstance(record, dict):
        return None, REASON_HEADER
    return record, None


# -- domain dataclasses -------------------------------------------------------
@dataclass
class Slot:
    index: int
    shm: PosixShm
    size: int  # payload (mask) byte size == width * height
    status: str = STATUS_FREE
    result_id: Optional[str] = None
    expires_at: float = 0.0  # monotonic publish deadline (in-memory clock)
    claim_token: Optional[str] = None
    reservation_id: Optional[str] = None
    claimed_at: float = 0.0  # monotonic, reconstructed across restart
    last_read_at: float = 0.0
    owner: Optional[str] = None
    generation: int = 0
    stats: dict = field(default_factory=dict)
    digest: str = ""
    # Durable wall-clock timeline (seconds since the Unix epoch).
    ttl_seconds: float = 0.0
    publish_expires_wall: float = 0.0
    claimed_wall: float = 0.0
    last_read_wall: float = 0.0
    seq: int = 0  # bumped on every persisted header write


@dataclass(frozen=True)
class Reservation:
    slot_index: int
    reservation_id: str


@dataclass(frozen=True)
class Published:
    result_id: str
    slot_index: int
    ttl_seconds: float
    expires_at: float
    digest: str


@dataclass(frozen=True)
class Claim:
    result_id: str
    claim_token: str
    shm_name: str
    size: int
    width: int
    height: int
    claimed_at: float
    publish_expires_at: float
    stats: dict
    digest: str


class SlotManager:
    def __init__(
        self,
        width: int,
        height: int,
        capacity: int = 2,
        prefix: Optional[str] = None,
        clock: Callable[[], float] = time.monotonic,
        claim_idle_timeout: Optional[float] = 120.0,
        wall_clock: Callable[[], float] = time.time,
        unlink_on_close: bool = True,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        if capacity < 1:
            raise ValueError("capacity must be at least 1")

        self.width = width
        self.height = height
        self.byte_size = width * height
        self.capacity = capacity
        self.prefix = prefix or f"gsb-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self._clock = clock
        self._wall = wall_clock
        self.claim_idle_timeout = claim_idle_timeout
        self._unlink_on_close = unlink_on_close
        self._lock = threading.Lock()
        self._slots: list[Slot] = []
        self._by_result: dict[str, Slot] = {}
        self._recovery: list[dict] = []
        self._closed = False
        self._generation = 0
        self._events: deque[dict] = deque(maxlen=200)

        created: list[Slot] = []
        try:
            for index in range(capacity):
                name = f"{self.prefix}-{index}"
                seg = PosixShm(name, self.byte_size + HEADER_SIZE)
                slot = Slot(index=index, shm=seg, size=self.byte_size)
                created.append(slot)
                self._slots.append(slot)
                if seg.created:
                    self._write_record(slot)
                    self._recovery.append(
                        {
                            "slot": index,
                            "segment": name,
                            "outcome": RECOVERY_NEW_FREE,
                            "reason": None,
                            "result_id": None,
                            "digest": None,
                        }
                    )
                    self._event("recovery_new_slot", slot=index, segment=name)
                else:
                    self._recover_slot(slot)
        except Exception:
            for slot in created:
                try:
                    slot.shm.close()
                except Exception:
                    pass
                # Only remove segments this constructor just created; an
                # existing segment being recovered must not be destroyed by a
                # failed startup.
                if getattr(slot.shm, "created", False):
                    try:
                        slot.shm.unlink()
                    except Exception:
                        pass
            raise

    # -- helpers -------------------------------------------------------
    def _now(self) -> float:
        return self._clock()

    def _event(self, kind: str, **fields) -> None:
        self._events.append({"kind": kind, "at": round(self._now(), 6), **fields})

    def events(self) -> list[dict]:
        with self._lock:
            return list(self._events)

    def recovery_report(self) -> list[dict]:
        """Per-slot startup reconciliation results (for the web UI / API)."""
        with self._lock:
            return [dict(item) for item in self._recovery]

    def _find_free(self) -> Optional[Slot]:
        for slot in self._slots:
            if slot.status == STATUS_FREE:
                return slot
        return None

    def _zero_payload(self, slot: Slot) -> None:
        slot.shm.buf[: slot.size] = bytes(slot.size)  # type: ignore[index]

    def _record_for(self, slot: Slot) -> dict:
        return {
            "v": HEADER_VERSION,
            "slot": slot.index,
            "state": slot.status,
            "seq": slot.seq,
            "result_id": slot.result_id,
            "reservation_id": slot.reservation_id,
            "claim_token": slot.claim_token,
            "owner": slot.owner,
            "digest": slot.digest or None,
            "stats": dict(slot.stats or {}),
            "width": self.width,
            "height": self.height,
            "size": slot.size,
            "ttl_seconds": slot.ttl_seconds or None,
            "publish_expires_wall": slot.publish_expires_wall or None,
            "claimed_wall": slot.claimed_wall or None,
            "last_read_wall": slot.last_read_wall or None,
            "updated_wall": self._wall(),
        }

    def _write_record(self, slot: Slot) -> None:
        """Persist the slot's current state to its tail header."""
        write_record(slot.shm, self.byte_size, self._record_for(slot))

    def _clear(self, slot: Slot) -> None:
        """Reset the slot in memory, zero the payload and persist a free record.

        The free header is written *before* the payload zeroing is finished
        (the zeroing is a single bounded copy); once this returns the durable
        record says ``free`` with no result identity, so a released result
        can never be resurrected by a later restart.
        """
        slot.status = STATUS_FREE
        slot.result_id = None
        slot.expires_at = 0.0
        slot.claim_token = None
        slot.reservation_id = None
        slot.claimed_at = 0.0
        slot.last_read_at = 0.0
        slot.owner = None
        slot.stats = {}
        slot.digest = ""
        slot.ttl_seconds = 0.0
        slot.publish_expires_wall = 0.0
        slot.claimed_wall = 0.0
        slot.last_read_wall = 0.0
        slot.seq += 1
        self._write_record(slot)
        # Overwrite the payload so a freed slot never leaks the old mask.
        self._zero_payload(slot)

    # -- startup reconciliation ----------------------------------------
    def _discard_recovered(
        self,
        slot: Slot,
        reason: str,
        *,
        result_id: Optional[str] = None,
        detail: Optional[str] = None,
        **extra,
    ) -> None:
        self._event(
            "recovery_discarded",
            slot=slot.index,
            result_id=result_id,
            reason=reason,
        )
        self._clear(slot)
        self._recovery.append(
            {
                "slot": slot.index,
                "segment": slot.shm.name,
                "outcome": RECOVERY_DISCARDED,
                "reason": reason,
                "result_id": result_id,
                "digest": extra.get("digest"),
                "detail": detail,
                **{k: v for k, v in extra.items() if k != "digest"},
            }
        )

    def _recover_slot(self, slot: Slot) -> None:
        record, error = read_record(slot.shm, self.byte_size)
        if error is not None or record is None:
            self._discard_recovered(
                slot, REASON_HEADER, detail="record magic/checksum/JSON invalid"
            )
            return

        state = record.get("state")
        rid = record.get("result_id") if isinstance(record.get("result_id"), str) else None
        digest = record.get("digest") if isinstance(record.get("digest"), str) else None
        seq = int(record.get("seq") or 0)

        if state == STATUS_FREE:
            slot.seq = seq
            self._zero_payload(slot)  # defensive: finish any partial clear
            self._recovery.append(
                {
                    "slot": slot.index,
                    "segment": slot.shm.name,
                    "outcome": RECOVERY_FREE,
                    "reason": None,
                    "result_id": None,
                    "digest": None,
                }
            )
            self._event("recovery_free", slot=slot.index)
            return

        if state == STATUS_RESERVED:
            # The process died after reserve() (during inference or the
            # payload write) and before the committed published record.
            self._discard_recovered(
                slot,
                REASON_INTERRUPTED,
                result_id=rid,
                detail="slot was reserved but never committed",
            )
            return

        if state not in (STATUS_PUBLISHED, STATUS_HELD):
            self._discard_recovered(
                slot, REASON_HEADER, result_id=rid, detail=f"unknown state {state!r}"
            )
            return

        if rid is None or digest is None:
            self._discard_recovered(
                slot, REASON_HEADER, detail=f"{state} record lacks id/digest"
            )
            return

        if (
            record.get("size") != self.byte_size
            or record.get("width") != self.width
            or record.get("height") != self.height
        ):
            self._discard_recovered(
                slot, REASON_HEADER, result_id=rid, detail="geometry mismatch"
            )
            return

        payload = bytes(slot.shm.buf[: self.byte_size])  # type: ignore[index]
        actual_digest = hashlib.sha256(payload).hexdigest()
        if digest != actual_digest:
            self._discard_recovered(
                slot,
                REASON_CORRUPT,
                result_id=rid,
                detail="payload sha256 does not match the record digest",
                expected_digest=digest,
                actual_digest=actual_digest,
            )
            return

        wall_now = self._wall()
        publish_deadline_wall = float(record.get("publish_expires_wall") or 0.0)
        ttl = float(record.get("ttl_seconds") or 0.0)
        stats = dict(record.get("stats") or {})

        if state == STATUS_PUBLISHED:
            remaining = publish_deadline_wall - wall_now
            if remaining <= 0:
                self._discard_recovered(
                    slot,
                    REASON_EXPIRED,
                    result_id=rid,
                    detail="publish deadline passed while the API was down",
                )
                return
            slot.status = STATUS_PUBLISHED
            slot.result_id = rid
            slot.digest = digest or ""
            slot.stats = stats
            slot.ttl_seconds = ttl
            slot.publish_expires_wall = publish_deadline_wall
            # Rebuild the monotonic deadline from the wall-clock remaining.
            slot.expires_at = self._now() + remaining
            slot.seq = seq
            slot.generation = seq
            self._by_result[rid] = slot
            self._recovery.append(
                {
                    "slot": slot.index,
                    "segment": slot.shm.name,
                    "outcome": RECOVERY_PUBLISHED,
                    "reason": None,
                    "result_id": rid,
                    "digest": digest,
                    "expires_in": round(remaining, 3),
                }
            )
            self._event(
                "recovery_published",
                slot=slot.index,
                result_id=rid,
                expires_in=round(remaining, 3),
            )
            return

        # state == held: restore the original claim token verbatim.
        token = record.get("claim_token")
        if not isinstance(token, str) or not token:
            self._discard_recovered(
                slot, REASON_HEADER, result_id=rid, detail="held record lacks token"
            )
            return
        claimed_wall = float(record.get("claimed_wall") or wall_now)
        last_read_wall = float(record.get("last_read_wall") or claimed_wall)
        slot.status = STATUS_HELD
        slot.result_id = rid
        slot.claim_token = token
        slot.digest = digest or ""
        slot.stats = stats
        slot.ttl_seconds = ttl
        slot.publish_expires_wall = publish_deadline_wall
        slot.claimed_wall = claimed_wall
        slot.last_read_wall = last_read_wall
        slot.claimed_at = self._now() - max(0.0, wall_now - claimed_wall)
        slot.last_read_at = self._now() - max(0.0, wall_now - last_read_wall)
        slot.owner = record.get("owner")
        slot.seq = seq
        slot.generation = seq
        self._by_result[rid] = slot
        self._recovery.append(
            {
                "slot": slot.index,
                "segment": slot.shm.name,
                "outcome": RECOVERY_HELD,
                "reason": None,
                "result_id": rid,
                "digest": digest,
                "claim_token_present": True,
            }
        )
        self._event(
            "recovery_held",
            slot=slot.index,
            result_id=rid,
            owner=slot.owner,
        )

    def _expire_published_locked(self) -> list[dict]:
        now = self._now()
        expired: list[dict] = []
        for slot in self._slots:
            if slot.status == STATUS_PUBLISHED and slot.expires_at <= now:
                expired.append(
                    {
                        "slot": slot.index,
                        "result_id": slot.result_id,
                        "reason": REASON_EXPIRED,
                    }
                )
                self._event(
                    "expired",
                    slot=slot.index,
                    result_id=slot.result_id,
                )
                self._by_result.pop(slot.result_id, None)
                self._clear(slot)
            elif (
                slot.status == STATUS_HELD
                and self.claim_idle_timeout is not None
                and now - max(slot.last_read_at, slot.claimed_at)
                > self.claim_idle_timeout
            ):
                expired.append(
                    {
                        "slot": slot.index,
                        "result_id": slot.result_id,
                        "reason": "idle_claim_reclaimed",
                    }
                )
                self._event(
                    "idle_claim_reclaimed",
                    slot=slot.index,
                    result_id=slot.result_id,
                )
                self._by_result.pop(slot.result_id, None)
                self._clear(slot)
        return expired

    # -- produce / publish --------------------------------------------
    def reserve(self) -> Reservation:
        """Book a free slot before inference starts."""
        with self._lock:
            self._expire_published_locked()
            slot = self._find_free()
            if slot is None:
                raise SlotsExhausted(
                    "shared-memory slots are full; retry later (model was not run)"
                )
            reservation_id = uuid.uuid4().hex
            slot.status = STATUS_RESERVED
            slot.reservation_id = reservation_id
            slot.result_id = None
            slot.expires_at = 0.0
            slot.claim_token = None
            slot.claimed_at = 0.0
            slot.last_read_at = 0.0
            slot.owner = None
            slot.stats = {}
            slot.digest = ""
            slot.ttl_seconds = 0.0
            slot.publish_expires_wall = 0.0
            slot.claimed_wall = 0.0
            slot.last_read_wall = 0.0
            # Durable "write in progress" marker: a crash now is detected at
            # the next startup as write_interrupted and the slot is cleared.
            slot.seq += 1
            self._write_record(slot)
            return Reservation(slot_index=slot.index, reservation_id=reservation_id)

    def abort(self, reservation: Reservation) -> bool:
        """Return a reserved slot after a failure (no-op once committed)."""
        with self._lock:
            slot = self._slots[reservation.slot_index]
            if (
                slot.status == STATUS_RESERVED
                and slot.reservation_id == reservation.reservation_id
            ):
                self._clear(slot)
                self._event("aborted", slot=slot.index)
                return True
            return False

    def commit(
        self,
        reservation: Reservation,
        mask: np.ndarray,
        ttl_seconds: float,
        stats: dict,
    ) -> Published:
        """Copy the mask into the reserved slot and make it claimable."""
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        payload = np.ascontiguousarray(mask, dtype=np.uint8).reshape(-1)
        if payload.size != self.byte_size:
            raise ValueError(
                f"mask has {payload.size} bytes, slot expects {self.byte_size}"
            )
        raw = payload.tobytes()
        with self._lock:
            slot = self._slots[reservation.slot_index]
            if (
                slot.status != STATUS_RESERVED
                or slot.reservation_id != reservation.reservation_id
            ):
                raise RuntimeError("reservation is no longer valid")
            # Payload first ...
            slot.shm.buf[: self.byte_size] = raw  # type: ignore[index]

            self._generation += 1
            result_id = uuid.uuid4().hex
            wall_now = self._wall()
            slot.status = STATUS_PUBLISHED
            slot.result_id = result_id
            slot.reservation_id = None
            slot.ttl_seconds = float(ttl_seconds)
            slot.expires_at = self._now() + float(ttl_seconds)
            slot.publish_expires_wall = wall_now + float(ttl_seconds)
            slot.claim_token = None
            slot.claimed_at = 0.0
            slot.last_read_at = 0.0
            slot.claimed_wall = 0.0
            slot.last_read_wall = 0.0
            slot.generation = self._generation
            slot.stats = dict(stats or {})
            slot.digest = hashlib.sha256(raw).hexdigest()
            # ... the checksummed published record is the commit marker.
            slot.seq += 1
            self._write_record(slot)
            self._by_result[result_id] = slot
            self._event("published", slot=slot.index, result_id=result_id)
            return Published(
                result_id=result_id,
                slot_index=slot.index,
                ttl_seconds=float(ttl_seconds),
                expires_at=slot.expires_at,
                digest=slot.digest,
            )

    def publish(self, mask: np.ndarray, ttl_seconds: float, stats: dict) -> Published:
        """Convenience wrapper: reserve + commit in one step."""
        reservation = self.reserve()
        try:
            return self.commit(reservation, mask, ttl_seconds, stats)
        except Exception:
            self.abort(reservation)
            raise

    # -- consume -------------------------------------------------------
    def claim(self, result_id: str, owner: Optional[str] = None) -> Claim:
        with self._lock:
            self._expire_published_locked()
            slot = self._by_result.get(result_id)
            if slot is None:
                raise ClaimRejected(
                    "not_claimable",
                    "result is unknown, expired before claim, or already claimed",
                )
            if slot.status != STATUS_PUBLISHED:
                raise ClaimRejected("already_claimed", "result has already been claimed")
            if slot.expires_at <= self._now():
                self._by_result.pop(result_id, None)
                self._clear(slot)
                raise ClaimRejected("expired", "result expired before claim")
            token = uuid.uuid4().hex
            wall_now = self._wall()
            slot.status = STATUS_HELD
            slot.claim_token = token
            slot.claimed_at = self._now()
            slot.last_read_at = slot.claimed_at
            slot.claimed_wall = wall_now
            slot.last_read_wall = wall_now
            slot.owner = owner
            slot.seq += 1
            self._write_record(slot)
            self._event("claimed", slot=slot.index, result_id=result_id, owner=owner)
            return self._claim_view(slot, token)

    def validate_claim(self, result_id: str, claim_token: str) -> Claim:
        """Check an existing claim without consuming anything."""
        with self._lock:
            slot = self._by_result.get(result_id)
            if (
                slot is None
                or slot.status != STATUS_HELD
                or slot.claim_token != claim_token
            ):
                raise ClaimRejected(
                    "claim_not_held", "claim is no longer held (released or stale)"
                )
            return self._claim_view(slot, claim_token)

    def read_chunk(
        self, result_id: str, claim_token: str, offset: int, length: int
    ) -> bytes:
        """Copy a chunk out of a held slot.  Held claims survive the deadline."""
        with self._lock:
            slot = self._by_result.get(result_id)
            if (
                slot is None
                or slot.status != STATUS_HELD
                or slot.claim_token != claim_token
            ):
                raise ClaimRejected(
                    "claim_not_held", "claim is no longer held (released or stale)"
                )
            if offset < 0 or length <= 0 or offset >= slot.size:
                return b""
            slot.last_read_at = self._now()
            end = min(offset + length, slot.size)
            return bytes(slot.shm.buf[offset:end])  # type: ignore[index]

    def release(self, result_id: str, claim_token: str) -> dict:
        """Release a claim.  Stale/duplicate releases are harmless no-ops."""
        with self._lock:
            slot = self._by_result.get(result_id)
            if slot is None:
                self._event("release_ignored", result_id=result_id, reason="unknown")
                return {"released": False, "reason": "stale_or_unknown_result"}
            if slot.status != STATUS_HELD or slot.claim_token != claim_token:
                self._event("release_ignored", result_id=result_id, reason="stale")
                return {"released": False, "reason": "stale_claim_token"}
            self._by_result.pop(result_id, None)
            self._event("released", slot=slot.index, result_id=result_id)
            self._clear(slot)
            return {"released": True, "slot": slot.index}

    def drain(
        self, result_id: str, claim_token: str, chunk_size: int = 4096
    ) -> bytes:
        """Copy the whole mask out of a held slot (review-process convenience)."""
        claim = self.validate_claim(result_id, claim_token)
        parts = []
        offset = 0
        while offset < claim.size:
            chunk = self.read_chunk(
                result_id, claim_token, offset, min(chunk_size, claim.size - offset)
            )
            if not chunk:
                break
            parts.append(chunk)
            offset += len(chunk)
        return b"".join(parts)

    def sweep(self) -> list[dict]:
        with self._lock:
            return self._expire_published_locked()

    # -- introspection -------------------------------------------------
    def lookup(self, result_id: str) -> Optional[dict]:
        with self._lock:
            self._expire_published_locked()
            slot = self._by_result.get(result_id)
            if slot is None:
                return None
            now = self._now()
            return {
                "result_id": result_id,
                "slot": slot.index,
                "state": slot.status,
                "width": self.width,
                "height": self.height,
                "digest": slot.digest or None,
                "stats": dict(slot.stats),
                "expires_in": round(max(0.0, slot.expires_at - now), 3)
                if slot.status == STATUS_PUBLISHED
                else None,
                "held_for": round(now - slot.claimed_at, 3)
                if slot.status == STATUS_HELD
                else None,
            }

    def list_published(self) -> list[dict]:
        with self._lock:
            self._expire_published_locked()
            now = self._now()
            items = []
            for slot in self._slots:
                if slot.status != STATUS_PUBLISHED:
                    continue
                items.append(
                    {
                        "result_id": slot.result_id,
                        "slot": slot.index,
                        "width": self.width,
                        "height": self.height,
                        "size": slot.size,
                        "digest": slot.digest,
                        "expires_in": round(max(0.0, slot.expires_at - now), 3),
                        "stats": dict(slot.stats),
                    }
                )
            return items

    def snapshot(self) -> dict:
        with self._lock:
            self._expire_published_locked()
            now = self._now()
            slots = []
            for slot in self._slots:
                slots.append(
                    {
                        "slot": slot.index,
                        "status": slot.status,
                        "result_id": slot.result_id,
                        "digest": slot.digest or None,
                        "expires_in": round(max(0.0, slot.expires_at - now), 3)
                        if slot.status == STATUS_PUBLISHED
                        else None,
                    }
                )
            return {
                "capacity": self.capacity,
                "prefix": self.prefix,
                "free": sum(1 for s in self._slots if s.status == STATUS_FREE),
                "slots": slots,
            }

    def close(self, unlink: Optional[bool] = None) -> None:
        """Detach all segments.

        ``unlink=True`` removes the ``/dev/shm`` names (test cleanup).  When
        ``unlink`` is omitted the manager's ``unlink_on_close`` constructor
        value is used; the API runs with that default False so a process
        restart can recover the records.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            do_unlink = self._unlink_on_close if unlink is None else unlink
            for slot in self._slots:
                try:
                    slot.shm.close()
                finally:
                    if do_unlink:
                        try:
                            slot.shm.unlink()
                        except FileNotFoundError:
                            pass
            self._slots.clear()
            self._by_result.clear()

    def _claim_view(self, slot: Slot, token: str) -> Claim:
        return Claim(
            result_id=slot.result_id or "",
            claim_token=token,
            shm_name=slot.shm.name,
            size=slot.size,
            width=self.width,
            height=self.height,
            claimed_at=slot.claimed_at,
            publish_expires_at=slot.expires_at,
            stats=dict(slot.stats),
            digest=slot.digest,
        )
