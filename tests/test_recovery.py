"""Restart-recovery tests for durable per-slot records.

These tests simulate an API process restart by closing a ``SlotManager``
without unlinking its ``/dev/shm`` segments and constructing a fresh
``SlotManager`` with the same prefix.  The on-segment header records and the
mask bytes are the only state that crosses the "restart" boundary, exactly as
in the real subprocess restart self-test (``scripts/restart_recovery_demo.py``).
"""

from __future__ import annotations

import hashlib
import io
import os
import time
import uuid

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.slots import (
    HEADER_SIZE,
    HEADER_PREFIX,
    ClaimRejected,
    SlotManager,
)


def mask(fill: int, h: int = 4, w: int = 8) -> np.ndarray:
    return np.full((h, w), fill, dtype=np.uint8)


def prefix() -> str:
    return f"rec-{uuid.uuid4().hex[:12]}"


def make_manager(pfx: str, **kw) -> SlotManager:
    kw.setdefault("width", 8)
    kw.setdefault("height", 4)
    kw.setdefault("capacity", 2)
    kw.setdefault("prefix", pfx)
    return SlotManager(**kw)


def shm_path(pfx: str, index: int) -> str:
    return f"/dev/shm/{pfx}-{index}"


def corrupt_payload_byte(pfx: str, index: int, offset: int = 10) -> None:
    """Flip one payload byte directly in the segment file."""
    path = shm_path(pfx, index)
    fd = os.open(path, os.O_RDWR)
    try:
        current = os.pread(fd, 1, offset)[0]
        os.pwrite(fd, bytes([current ^ 0xFF]), offset)
    finally:
        os.close(fd)


def corrupt_header_magic(pfx: str, index: int, payload_size: int = 32) -> None:
    path = shm_path(pfx, index)
    fd = os.open(path, os.O_RDWR)
    try:
        os.pwrite(fd, b"BADMAGIC", payload_size)
    finally:
        os.close(fd)


def make_legacy_segment(pfx: str, index: int, size: int = 32) -> None:
    """Create an old-layout segment whose size is exactly the mask bytes."""
    path = shm_path(pfx, index)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.ftruncate(fd, size)
        os.pwrite(fd, b"\x07" * size, 0)
    finally:
        os.close(fd)


def png_8x4() -> bytes:
    pixels = np.arange(32, dtype=np.uint8).reshape(4, 8)
    buffer = io.BytesIO()
    Image.fromarray(pixels, mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


# -- manager-level recovery ---------------------------------------------------
def test_published_result_recovers_with_original_id_and_digest():
    pfx = prefix()
    m1 = make_manager(pfx, unlink_on_close=False)
    pub = m1.publish(mask(7), ttl_seconds=60, stats={"defect_pixels": 3})
    rid, digest, slot_idx = pub.result_id, pub.digest, pub.slot_index
    m1.close()  # detach only; records + bytes stay in /dev/shm

    m2 = make_manager(pfx)  # default unlink_on_close=True -> cleanup at teardown
    try:
        report = {r["slot"]: r for r in m2.recovery_report()}
        assert report[slot_idx]["outcome"] == "recovered_published"
        assert report[slot_idx]["result_id"] == rid
        assert report[slot_idx]["digest"] == digest

        info = m2.lookup(rid)
        assert info is not None and info["state"] == "published"
        # The QC inspector claims the ORIGINAL result id after restart.
        claim = m2.claim(rid)
        assert claim.result_id == rid
        assert claim.digest == digest
        assert m2.read_chunk(rid, claim.claim_token, 0, 32) == b"\x07" * 32
        assert m2.release(rid, claim.claim_token)["released"] is True
    finally:
        m2.close()


def test_held_claim_and_original_token_survive_restart_past_deadline():
    pfx = prefix()
    m1 = make_manager(pfx, unlink_on_close=False)
    pub = m1.publish(mask(3), ttl_seconds=0.2, stats={})
    claim1 = m1.claim(pub.result_id)
    token = claim1.claim_token
    assert m1.read_chunk(pub.result_id, token, 0, 16) == b"\x03" * 16
    m1.close()

    time.sleep(0.4)  # well past the short publish deadline

    m2 = make_manager(pfx)
    try:
        report = {r["slot"]: r for r in m2.recovery_report()}
        assert report[pub.slot_index]["outcome"] == "recovered_held"
        assert report[pub.slot_index]["result_id"] == pub.result_id

        # The original token is still valid on the restarted manager.
        view = m2.validate_claim(pub.result_id, token)
        assert view.claim_token == token
        # Finish the slow read exactly like the local review process does.
        data = b""
        offset = 0
        while offset < 32:
            chunk = m2.read_chunk(pub.result_id, token, offset, 7)
            assert chunk
            data += chunk
            offset += len(chunk)
        assert data == b"\x03" * 32

        # A wrong token is rejected; the original token releases the slot.
        with pytest.raises(ClaimRejected) as err:
            m2.validate_claim(pub.result_id, "deadbeef")
        assert err.value.code == "claim_not_held"
        assert m2.release(pub.result_id, token)["released"] is True
        assert m2.snapshot()["free"] == 2
    finally:
        m2.close()


def test_expired_unclaimed_result_is_discarded_at_startup():
    pfx = prefix()
    m1 = make_manager(pfx, unlink_on_close=False)
    pub = m1.publish(mask(1), ttl_seconds=0.2, stats={})
    rid = pub.result_id
    m1.close()

    time.sleep(0.4)
    m2 = make_manager(pfx)
    try:
        report = {r["slot"]: r for r in m2.recovery_report()}
        entry = report[pub.slot_index]
        assert entry["outcome"] == "discarded"
        assert entry["reason"] == "expired_unclaimed"
        assert entry["result_id"] == rid
        assert m2.snapshot()["free"] == 2
        assert m2.lookup(rid) is None
        with pytest.raises(ClaimRejected) as err:
            m2.claim(rid)
        assert err.value.code == "not_claimable"
    finally:
        m2.close()


def test_corrupt_payload_is_detected_and_slot_cleared():
    pfx = prefix()
    m1 = make_manager(pfx, unlink_on_close=False)
    pub = m1.publish(mask(5), ttl_seconds=60, stats={})
    rid, slot_idx = pub.result_id, pub.slot_index
    m1.close()

    corrupt_payload_byte(pfx, slot_idx, offset=12)

    m2 = make_manager(pfx)
    try:
        entry = {r["slot"]: r for r in m2.recovery_report()}[slot_idx]
        assert entry["outcome"] == "discarded"
        assert entry["reason"] == "content_corrupt"
        assert entry["result_id"] == rid
        assert m2.snapshot()["slots"][slot_idx]["status"] == "free"
        assert m2.lookup(rid) is None
        with pytest.raises(ClaimRejected):
            m2.claim(rid)
        # The cleared slot is immediately reusable.
        fresh = m2.publish(mask(0), ttl_seconds=60, stats={})
        assert fresh.slot_index == slot_idx
    finally:
        m2.close()


def test_interrupted_reserved_write_is_cleared():
    pfx = prefix()
    m1 = make_manager(pfx, unlink_on_close=False)
    reservation = m1.reserve()  # durable "reserved" marker, then process dies
    assert m1.snapshot()["slots"][reservation.slot_index]["status"] == "reserved"
    m1.close()  # no abort/commit — simulates SIGKILL during inference/write

    m2 = make_manager(pfx)
    try:
        entry = m2.recovery_report()[reservation.slot_index]
        assert entry["outcome"] == "discarded"
        assert entry["reason"] == "write_interrupted"
        assert m2.snapshot()["free"] == 2
        # The slot accepts new work right away.
        pub = m2.publish(mask(2), ttl_seconds=60, stats={})
        assert pub.slot_index == reservation.slot_index
    finally:
        m2.close()


def test_torn_or_bad_header_is_cleared():
    pfx = prefix()
    m1 = make_manager(pfx, unlink_on_close=False)
    pub = m1.publish(mask(9), ttl_seconds=60, stats={})
    slot_idx = pub.slot_index
    m1.close()

    corrupt_header_magic(pfx, slot_idx, payload_size=32)

    m2 = make_manager(pfx)
    try:
        entry = {r["slot"]: r for r in m2.recovery_report()}[slot_idx]
        assert entry["outcome"] == "discarded"
        assert entry["reason"] == "header_corrupt"
        assert m2.snapshot()["free"] == 2
    finally:
        m2.close()


def test_released_result_does_not_reappear_after_restart():
    pfx = prefix()
    m1 = make_manager(pfx, unlink_on_close=False)
    pub = m1.publish(mask(42), ttl_seconds=60, stats={})
    claim = m1.claim(pub.result_id)
    assert m1.release(pub.result_id, claim.claim_token)["released"] is True
    m1.close()

    m2 = make_manager(pfx)
    try:
        entry = {r["slot"]: r for r in m2.recovery_report()}[pub.slot_index]
        assert entry["outcome"] == "recovered_free"
        assert entry["result_id"] is None
        assert m2.lookup(pub.result_id) is None
        with pytest.raises(ClaimRejected) as err:
            m2.claim(pub.result_id)
        assert err.value.code == "not_claimable"
        # The segment payload was zeroed by the durable release.
        path = shm_path(pfx, pub.slot_index)
        fd = os.open(path, os.O_RDONLY)
        try:
            assert os.pread(fd, 32, 0) == b"\x00" * 32
        finally:
            os.close(fd)
    finally:
        m2.close()


def test_recovery_keeps_held_reader_but_empty_slot_takes_new_order():
    pfx = prefix()
    m1 = make_manager(pfx, unlink_on_close=False)
    held = m1.publish(mask(1), ttl_seconds=60, stats={})
    held_claim = m1.claim(held.result_id, owner="reviewer")
    published = m1.publish(mask(2), ttl_seconds=60, stats={})
    m1.close()

    # Damage the second slot's bytes while the first claim is still open.
    corrupt_payload_byte(pfx, published.slot_index, offset=5)

    m2 = make_manager(pfx)
    try:
        report = {r["slot"]: r for r in m2.recovery_report()}
        assert report[held.slot_index]["outcome"] == "recovered_held"
        assert report[held.slot_index]["result_id"] == held.result_id
        assert report[published.slot_index]["outcome"] == "discarded"
        assert report[published.slot_index]["reason"] == "content_corrupt"

        # One slot is still held by the old reader; the recovered-free slot
        # must accept a new order immediately — no waiting for the old read.
        assert m2.snapshot()["free"] == 1
        new_job = m2.publish(mask(9), ttl_seconds=60, stats={})
        assert new_job.slot_index == published.slot_index
        assert m2.snapshot()["free"] == 0

        # The old held mask is still intact and releasable with its token.
        assert m2.read_chunk(
            held.result_id, held_claim.claim_token, 0, 32
        ) == b"\x01" * 32
        assert (
            m2.release(held.result_id, held_claim.claim_token)["released"] is True
        )
        assert m2.snapshot()["free"] == 1  # new_job still published
        new_claim = m2.claim(new_job.result_id)
        assert m2.release(new_job.result_id, new_claim.claim_token)["released"] is True
        assert m2.snapshot()["free"] == 2
    finally:
        m2.close()


def test_legacy_undersized_segment_is_replaced():
    pfx = prefix()
    make_legacy_segment(pfx, 0, size=32)
    make_legacy_segment(pfx, 1, size=32)

    m = make_manager(pfx)
    try:
        outcomes = {r["slot"]: r["outcome"] for r in m.recovery_report()}
        assert outcomes == {0: "new_free", 1: "new_free"}
        pub = m.publish(mask(7), ttl_seconds=60, stats={})
        claim = m.claim(pub.result_id)
        assert m.read_chunk(pub.result_id, claim.claim_token, 0, 32) == b"\x07" * 32
        m.release(pub.result_id, claim.claim_token)
    finally:
        m.close()


def test_header_region_layout_constants_are_sane():
    # The header sits at the tail; the 64x64 deployment's payload stays at
    # offset 0 with its original 4096-byte size (payload-only readers like the
    # reviewer's ReadOnlySegment keep working).
    assert HEADER_PREFIX == 64
    assert HEADER_SIZE >= HEADER_PREFIX + 256
    assert 64 * 64 + HEADER_SIZE == 8192


# -- API-level restart (two apps sharing one prefix) --------------------------
def test_api_state_exposes_recovery_and_original_tokens_work_over_http():
    pfx = f"recapi-{uuid.uuid4().hex[:10]}"
    common = dict(
        width=8,
        height=4,
        ttl_seconds=60.0,
        capacity=2,
        shm_prefix=pfx,
        claim_idle_timeout=None,
    )
    app1 = create_app(settings=Settings(unlink_on_close=False, **common))
    with TestClient(app1) as c1:
        image = png_8x4()
        held_job = c1.post(
            "/api/inspect", files={"file": ("a.png", image, "image/png")}
        ).json()
        held_claim = c1.post(
            f"/api/results/{held_job['result_id']}/claim"
        ).json()
        pub_job = c1.post(
            "/api/inspect", files={"file": ("b.png", image, "image/png")}
        ).json()

    # Process "restart": a brand-new app/manager attaches to the same segments.
    app2 = create_app(settings=Settings(unlink_on_close=True, **common))
    with TestClient(app2) as c2:
        recovery = c2.get("/api/recovery").json()["recovery"]
        by_slot = {r["slot"]: r for r in recovery}
        assert by_slot[held_job["slot"]]["outcome"] == "recovered_held"
        assert by_slot[held_job["slot"]]["result_id"] == held_job["result_id"]
        assert by_slot[pub_job["slot"]]["outcome"] == "recovered_published"
        assert by_slot[pub_job["slot"]]["result_id"] == pub_job["result_id"]

        state = c2.get("/api/state").json()
        assert state["recovery"] == recovery

        # The webpage/QC API can still list and claim the original result id.
        listed = {r["result_id"] for r in c2.get("/api/results").json()["results"]}
        assert pub_job["result_id"] in listed
        claim_res = c2.post(f"/api/results/{pub_job['result_id']}/claim")
        assert claim_res.status_code == 200, claim_res.text
        pub_token = claim_res.json()["claim_token"]
        assert claim_res.json()["digest"] == pub_job["digest"]

        mask_res = c2.get(
            f"/api/results/{pub_job['result_id']}/mask",
            params={"token": pub_token},
        )
        assert mask_res.status_code == 200
        assert hashlib.sha256(mask_res.content).hexdigest() == pub_job["digest"]

        # The review process releases the recovered held mask with its ORIGINAL
        # token (the one issued before the restart).
        rel = c2.post(
            f"/api/results/{held_job['result_id']}/release",
            json={"claim_token": held_claim["claim_token"]},
        )
        assert rel.status_code == 200
        assert rel.json() == {"released": True, "slot": held_job["slot"]}
        assert c2.get("/api/state").json()["free"] == 2

        # A stale token from a different claim still cannot release anything.
        stale = c2.post(
            f"/api/results/{held_job['result_id']}/release",
            json={"claim_token": held_claim["claim_token"]},
        )
        assert stale.json()["released"] is False
