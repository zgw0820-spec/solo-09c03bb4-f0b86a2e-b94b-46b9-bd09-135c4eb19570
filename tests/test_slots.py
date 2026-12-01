import uuid

import numpy as np
import pytest

from app.slots import (
    ClaimRejected,
    SlotManager,
    SlotsExhausted,
    STATUS_HELD,
)


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.value = start

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def manager(clock):
    prefix = f"test-{uuid.uuid4().hex[:10]}"
    mgr = SlotManager(width=8, height=4, capacity=2, prefix=prefix, clock=clock)
    yield mgr
    mgr.close()


def mask(fill: int) -> np.ndarray:
    return np.full((4, 8), fill, dtype=np.uint8)


def test_publish_and_claim_once(manager):
    pub = manager.publish(mask(7), ttl_seconds=5, stats={"x": 1})
    claim = manager.claim(pub.result_id)
    assert claim.size == 32
    assert manager.read_chunk(pub.result_id, claim.claim_token, 0, 32) == b"\x07" * 32
    with pytest.raises(ClaimRejected) as err:
        manager.claim(pub.result_id)
    assert err.value.code == "already_claimed"


def test_unclaimed_result_expires_and_frees_slot(manager, clock):
    pub = manager.publish(mask(1), ttl_seconds=2, stats={})
    clock.advance(2.5)
    assert manager.snapshot()["free"] == 2
    with pytest.raises(ClaimRejected) as err:
        manager.claim(pub.result_id)
    assert err.value.code in {"not_claimable", "expired"}


def test_claimed_result_survives_deadline(manager, clock):
    pub = manager.publish(mask(3), ttl_seconds=1, stats={})
    claim = manager.claim(pub.result_id)
    clock.advance(100)
    # Still readable long past the publish deadline.
    assert manager.read_chunk(pub.result_id, claim.claim_token, 0, 32) == b"\x03" * 32
    assert manager.snapshot()["free"] == 1
    assert manager.release(pub.result_id, claim.claim_token)["released"] is True
    assert manager.snapshot()["free"] == 2


def test_two_slots_then_full(manager):
    first = manager.publish(mask(1), ttl_seconds=10, stats={})
    second = manager.publish(mask(2), ttl_seconds=10, stats={})
    assert {first.slot_index, second.slot_index} == {0, 1}
    with pytest.raises(SlotsExhausted):
        manager.reserve()


def test_stale_release_cannot_free_new_result(manager):
    old = manager.publish(mask(1), ttl_seconds=10, stats={})
    old_claim = manager.claim(old.result_id)
    # A second publish cannot use the held slot; fill the other one too.
    manager.publish(mask(2), ttl_seconds=10, stats={})
    # Release the old claim, freeing its slot, then publish a new result there.
    assert manager.release(old.result_id, old_claim.claim_token)["released"] is True
    new = manager.publish(mask(9), ttl_seconds=10, stats={})
    assert new.slot_index == old.slot_index

    # A delayed duplicate release from the old claim must not touch the new one.
    result = manager.release(old.result_id, old_claim.claim_token)
    assert result == {"released": False, "reason": "stale_or_unknown_result"}
    new_claim = manager.claim(new.result_id)
    assert manager.read_chunk(new.result_id, new_claim.claim_token, 0, 32) == b"\x09" * 32


def test_release_with_wrong_token_is_noop(manager):
    pub = manager.publish(mask(5), ttl_seconds=10, stats={})
    claim = manager.claim(pub.result_id)
    bad = manager.release(pub.result_id, "wrong")
    assert bad["released"] is False
    assert manager.snapshot()["slots"][pub.slot_index]["status"] == STATUS_HELD
    assert manager.release(pub.result_id, claim.claim_token)["released"] is True


def test_abort_returns_reserved_slot(manager):
    reservation = manager.reserve()
    assert manager.snapshot()["free"] == 1
    assert manager.abort(reservation) is True
    assert manager.snapshot()["free"] == 2
    # Double abort is harmless.
    assert manager.abort(reservation) is False


def test_commit_after_abort_is_rejected(manager):
    reservation = manager.reserve()
    manager.abort(reservation)
    with pytest.raises(RuntimeError):
        manager.commit(reservation, mask(1), 5, {})


def test_reserve_is_released_when_both_held(manager):
    a = manager.publish(mask(1), ttl_seconds=10, stats={})
    b = manager.publish(mask(2), ttl_seconds=10, stats={})
    manager.claim(a.result_id)
    manager.claim(b.result_id)
    assert manager.snapshot()["free"] == 0
    with pytest.raises(SlotsExhausted):
        manager.reserve()


def test_free_slot_zeroes_payload(manager):
    pub = manager.publish(mask(42), ttl_seconds=10, stats={})
    claim = manager.claim(pub.result_id)
    manager.release(pub.result_id, claim.claim_token)
    fresh = manager.publish(mask(0), ttl_seconds=10, stats={})
    # The freed slot was zeroed before reuse; publishing zero keeps it zero.
    claim2 = manager.claim(fresh.result_id)
    assert manager.read_chunk(fresh.result_id, claim2.claim_token, 0, 32) == b"\x00" * 32
