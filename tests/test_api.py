import io
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import model
from app.config import Settings
from app.main import create_app


def png(pixels: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(pixels, mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


def image(size: int = 16, seed: int = 0, defect: bool = True) -> bytes:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(80, 110, size=(size, size), dtype=np.uint8)
    if defect:
        pixels[3:6, 3:6] = 250
    return png(pixels)


def settings(**overrides) -> Settings:
    base = dict(
        width=16,
        height=16,
        ttl_seconds=5.0,
        capacity=2,
        # Test apps use random prefixes; unlink their segments on shutdown.
        unlink_on_close=True,
    )
    base.update(overrides)
    return Settings(**base)


class ManualClock:
    def __init__(self) -> None:
        self.value = 5000.0

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


@pytest.fixture
def app():
    application = create_app(settings=settings())
    with TestClient(application) as client:
        yield application, client


def inspect(client, size=16, seed=0, defect=True):
    return client.post(
        "/api/inspect",
        files={"file": ("in.png", image(size, seed, defect), "image/png")},
    )


def test_inspect_publishes_and_claims(app):
    application, client = app
    res = inspect(client)
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["size"] == 256
    assert body["ttl_seconds"] == 5.0
    assert body["stats"]["defect_pixels"] > 0

    claim = client.post(f"/api/results/{body['result_id']}/claim")
    assert claim.status_code == 200, claim.text
    payload = claim.json()
    assert payload["size"] == 256
    assert payload["digest"] == body["digest"]
    assert payload["shm_name"].endswith(("-0", "-1"))

    second = client.post(f"/api/results/{body['result_id']}/claim")
    assert second.status_code == 409
    assert second.json()["error"]["code"] == "already_claimed"


def test_inspect_rejects_wrong_dimensions(app):
    _, client = app
    res = inspect(client, size=32)
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "invalid_image"


def test_stream_reads_exact_mask_and_releases(app):
    _, client = app
    body = inspect(client).json()
    claim = client.post(f"/api/results/{body['result_id']}/claim").json()

    with client.stream(
        "GET",
        f"/api/results/{body['result_id']}/stream",
        params={"token": claim["claim_token"], "chunk_size": 64},
    ) as response:
        assert response.status_code == 200
        data = b"".join(response.iter_bytes())

    import hashlib

    assert hashlib.sha256(data).hexdigest() == body["digest"]
    state = client.get("/api/state").json()
    assert state["free"] == 2


def test_claim_survives_deadline_during_slow_read():
    application = create_app(settings=settings(ttl_seconds=0.4))
    with TestClient(application) as client:
        body = inspect(client).json()
        claim = client.post(f"/api/results/{body['result_id']}/claim").json()
        time.sleep(0.7)  # well past the publish deadline
        assert client.get(f"/api/results/{body['result_id']}").json()["state"] == "held"

        chunks = []
        with client.stream(
            "GET",
            f"/api/results/{body['result_id']}/stream",
            params={
                "token": claim["claim_token"],
                "chunk_size": 32,
                "delay_ms": 120,
            },
        ) as response:
            assert response.status_code == 200
            for piece in response.iter_bytes():
                chunks.append(piece)
        # Streamed with delay: total read time exceeds the original deadline.
        import hashlib

        data = b"".join(chunks)
        assert len(data) == 256
        assert hashlib.sha256(data).hexdigest() == body["digest"]
        assert client.get("/api/state").json()["free"] == 2


def test_slots_full_returns_429_without_running_model():
    runs = {"count": 0}

    def counting_model(pixels):
        runs["count"] += 1
        return model.infer(pixels)

    application = create_app(settings=settings(), model=counting_model)
    with TestClient(application) as client:
        assert inspect(client, seed=0).status_code == 200
        assert inspect(client, seed=1).status_code == 200
        assert runs["count"] == 2

        res = inspect(client, seed=2)
        assert res.status_code == 429
        assert res.json()["error"]["code"] == "slots_full"
        assert runs["count"] == 2  # model never ran
        assert client.get("/api/state").json()["free"] == 0


def test_model_failure_returns_slot():
    def broken_model(pixels):
        raise RuntimeError("boom")

    application = create_app(settings=settings(), model=broken_model)
    with TestClient(application) as client:
        res = inspect(client)
        assert res.status_code == 500
        assert res.json()["error"]["code"] == "model_failed"
        state = client.get("/api/state").json()
        assert state["free"] == 2
        assert state["slots"][0]["status"] == "free"
        assert state["slots"][1]["status"] == "free"


def test_expired_unclaimed_result_frees_slot_and_rejects_claim():
    application = create_app(settings=settings(ttl_seconds=0.3))
    with TestClient(application) as client:
        body = inspect(client).json()
        time.sleep(0.5)
        res = client.post(f"/api/results/{body['result_id']}/claim")
        assert res.status_code == 410
        assert res.json()["error"]["code"] in {"expired", "not_claimable"}
        assert client.get("/api/state").json()["free"] == 2


def test_late_release_does_not_free_new_result(app):
    _, client = app
    old = inspect(client, seed=1).json()
    old_claim = client.post(f"/api/results/{old['result_id']}/claim").json()
    inspect(client, seed=2)  # occupies the second slot
    # Release the first claim, then publish a new result into that slot.
    assert client.post(
        f"/api/results/{old['result_id']}/release",
        json={"claim_token": old_claim["claim_token"]},
    ).json()["released"] is True
    new = inspect(client, seed=3).json()
    assert new["slot"] == old["slot"]

    # Duplicate/late release from the old claim must be a no-op.
    late = client.post(
        f"/api/results/{old['result_id']}/release",
        json={"claim_token": old_claim["claim_token"]},
    )
    assert late.json()["released"] is False

    # The new result is untouched and still claimable.
    assert client.get(f"/api/results/{new['result_id']}").json()["state"] == "published"
    assert client.post(f"/api/results/{new['result_id']}/claim").status_code == 200


def test_dropped_stream_releases_slot(app):
    _, client = app
    body = inspect(client).json()
    claim = client.post(f"/api/results/{body['result_id']}/claim").json()
    stream = client.stream(
        "GET",
        f"/api/results/{body['result_id']}/stream",
        params={"token": claim["claim_token"], "chunk_size": 32, "delay_ms": 5},
    )
    response = stream.__enter__()
    next(response.iter_bytes())  # read one chunk, then disconnect
    stream.__exit__(None, None, None)
    time.sleep(0.2)
    assert client.get("/api/state").json()["free"] == 2
    again = client.post(f"/api/results/{body['result_id']}/claim")
    assert again.status_code in {409, 410}
    assert again.json()["error"]["code"] in {"already_claimed", "not_claimable"}


def test_one_shot_mask_returns_bytes(app):
    _, client = app
    body = inspect(client).json()
    claim = client.post(f"/api/results/{body['result_id']}/claim").json()
    res = client.get(
        f"/api/results/{body['result_id']}/mask", params={"token": claim["claim_token"]}
    )
    assert res.status_code == 200
    assert res.headers["content-type"] == "application/octet-stream"
    assert res.headers["x-mask-digest"] == body["digest"]
    import hashlib

    assert hashlib.sha256(res.content).hexdigest() == body["digest"]
    # A one-shot read still releases the claim.
    assert client.get("/api/state").json()["free"] == 2


def test_unknown_result_uses_error_envelope(app):
    _, client = app
    res = client.get("/api/results/does-not-exist")
    assert res.status_code == 404
    assert res.json()["error"]["code"] == "unknown_result"


def test_wrong_token_stream_is_rejected(app):
    _, client = app
    body = inspect(client).json()
    client.post(f"/api/results/{body['result_id']}/claim")
    res = client.get(
        f"/api/results/{body['result_id']}/stream", params={"token": "nope"}
    )
    assert res.status_code == 409
    assert res.json()["error"]["code"] == "claim_not_held"


def test_idle_claim_is_reclaimed():
    clock = ManualClock()
    application = create_app(
        settings=settings(claim_idle_timeout=5.0), clock=clock
    )
    with TestClient(application) as client:
        body = inspect(client).json()
        claim = client.post(f"/api/results/{body['result_id']}/claim").json()
        clock.advance(4.0)
        manager = application.state.slots
        # A live reader refreshes the idle timer.
        manager.read_chunk(body["result_id"], claim["claim_token"], 0, 16)
        clock.advance(4.0)
        assert client.get("/api/state").json()["free"] == 1  # still held
        clock.advance(2.0)  # > 5 s since the last read
        state = client.get("/api/state").json()
        assert state["free"] == 2
        assert any(e["kind"] == "idle_claim_reclaimed" for e in state["events"])
        # The released stream endpoint can no longer read the old claim.
        stale = client.get(
            f"/api/results/{body['result_id']}/stream",
            params={"token": claim["claim_token"]},
        )
        assert stale.status_code == 409
