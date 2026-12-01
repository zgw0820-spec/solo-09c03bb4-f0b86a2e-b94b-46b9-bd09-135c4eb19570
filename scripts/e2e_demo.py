"""End-to-end demo/verification script.

Starts a real uvicorn server in-process, then exercises the API over HTTP:

  * upload -> claim -> slow stream read that crosses the publish deadline;
  * two published results occupy both slots, the third upload is rejected with
    429 and the model is not run;
  * a failing model returns its slot to the pool.

Run:  python -m scripts.e2e_demo
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import threading
import time

import httpx
import numpy as np
import uvicorn
from PIL import Image

from app.config import Settings
from app.main import create_app

HOST = "127.0.0.1"
PORT = 8123
BASE = f"http://{HOST}:{PORT}"


def wait_health(client: httpx.Client, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if client.get(f"{BASE}/health").status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.05)
    raise RuntimeError("server did not become healthy")


def png(seed: int, size: int = 64, defect: bool = True) -> bytes:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(70, 100, size=(size, size), dtype=np.uint8)
    if defect:
        pixels[20:24, 20:24] = 240
        pixels[44:47, 30:33] = 5
    buffer = io.BytesIO()
    Image.fromarray(pixels, mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


def upload(client: httpx.Client, seed: int) -> httpx.Response:
    return client.post(
        f"{BASE}/api/inspect",
        files={"file": ("in.png", png(seed), "image/png")},
        timeout=30,
    )


def run_server(app) -> tuple[uvicorn.Server, threading.Thread]:
    config = uvicorn.Config(app, host=HOST, port=PORT, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    return server, thread


def scenario_main() -> dict:
    settings = Settings(
        width=64, height=64, ttl_seconds=1.5, capacity=2, unlink_on_close=True
    )
    app = create_app(settings=settings)
    server, thread = run_server(app)
    results: dict = {}
    try:
        with httpx.Client() as client:
            wait_health(client)

            # --- 1. slow read across the deadline ---------------------
            pub = upload(client, seed=1).json()
            claim = client.post(f"{BASE}/api/results/{pub['result_id']}/claim").json()
            read_started = time.time()
            time.sleep(settings.ttl_seconds + 0.4)  # now past the deadline
            past_deadline = time.time() - read_started > settings.ttl_seconds

            collected = bytearray()
            chunks = 0
            with client.stream(
                "GET",
                f"{BASE}/api/results/{pub['result_id']}/stream",
                params={
                    "token": claim["claim_token"],
                    "chunk_size": 512,
                    "delay_ms": 180,
                },
                timeout=60,
            ) as response:
                assert response.status_code == 200, response.read()
                for piece in response.iter_bytes():
                    collected.extend(piece)
                    chunks += 1

            digest_ok = hashlib.sha256(bytes(collected)).hexdigest() == pub["digest"]
            state = client.get(f"{BASE}/api/state").json()
            results["slow_read"] = {
                "bytes": len(collected),
                "expected": pub["size"],
                "digest_ok": digest_ok,
                "started_past_deadline": past_deadline,
                "read_seconds": round(time.time() - read_started, 2),
                "chunks": chunks,
                "slots_free_after_release": state["free"],
            }

            # --- 2. full slots reject without running the model --------
            a = upload(client, seed=2).json()
            b = upload(client, seed=3).json()
            runs_before = client.get(f"{BASE}/api/state").json()["model_runs"]
            rejected = upload(client, seed=4)
            state = client.get(f"{BASE}/api/state").json()
            results["full_slots"] = {
                "a_slot": a["slot"],
                "b_slot": b["slot"],
                "reject_status": rejected.status_code,
                "reject_code": rejected.json()["error"]["code"],
                "model_runs_before": runs_before,
                "model_runs_after": state["model_runs"],
                "free": state["free"],
            }

            # --- 3. expiry frees a slot -------------------------------
            time.sleep(settings.ttl_seconds + 0.4)
            state = client.get(f"{BASE}/api/state").json()
            results["expiry"] = {"free_after_expiry": state["free"]}
            late = client.post(f"{BASE}/api/results/{a['result_id']}/claim")
            results["expiry"]["late_claim_status"] = late.status_code
            results["expiry"]["late_claim_code"] = late.json()["error"]["code"]
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    return results


def scenario_model_failure() -> dict:
    def broken(_pixels):
        raise RuntimeError("simulated model failure")

    settings = Settings(
        width=64, height=64, ttl_seconds=5, capacity=2, unlink_on_close=True
    )
    app = create_app(settings=settings, model=broken)
    server, thread = run_server(app)
    try:
        with httpx.Client() as client:
            wait_health(client)
            response = upload(client, seed=5)
            state = client.get(f"{BASE}/api/state").json()
            return {
                "status": response.status_code,
                "code": response.json()["error"]["code"],
                "free_after_failure": state["free"],
                "slot_states": [s["status"] for s in state["slots"]],
            }
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def main() -> int:
    out = {
        "slow_read_and_slots": scenario_main(),
        "model_failure": scenario_model_failure(),
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))

    checks = [
        out["slow_read_and_slots"]["slow_read"]["digest_ok"],
        out["slow_read_and_slots"]["slow_read"]["started_past_deadline"],
        out["slow_read_and_slots"]["slow_read"]["bytes"]
        == out["slow_read_and_slots"]["slow_read"]["expected"],
        out["slow_read_and_slots"]["full_slots"]["reject_status"] == 429,
        out["slow_read_and_slots"]["full_slots"]["reject_code"] == "slots_full",
        out["slow_read_and_slots"]["full_slots"]["model_runs_after"]
        == out["slow_read_and_slots"]["full_slots"]["model_runs_before"],
        out["slow_read_and_slots"]["expiry"]["free_after_expiry"] == 2,
        out["slow_read_and_slots"]["expiry"]["late_claim_status"] in (409, 410),
        out["model_failure"]["status"] == 500,
        out["model_failure"]["free_after_failure"] == 2,
    ]
    ok = all(checks)
    print("\nE2E:", "PASS" if ok else f"FAIL ({checks})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
