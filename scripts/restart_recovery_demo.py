"""Restart-recovery self-test with real processes and real IPC segments.

This is the black-box counterpart of tests/test_recovery.py.  It launches the
same supervisor loop used by the Docker image (docker/entrypoint.sh), which
runs uvicorn as a child and restarts it in place -- the container's IPC
namespace and /dev/shm/<prefix>-* segments therefore survive every restart.

Scenarios exercised:

  A. The real ``app.reviewer`` process claims a result, then performs its
     slow direct-``/dev/shm`` read (chunk + delay).  Mid-read the uvicorn
     process is SIGKILLed (abnormal exit) and the supervisor brings a fresh
     API up with the same prefix.  The reviewer keeps reading the segment
     bytes, verifies the digest across the restart, and releases with the
     ORIGINAL claim token (release retries bridge the restart window).  The
     restarted API reports the slot as ``recovered_held``.

  B. After that, two published results occupy the two slots; one slot's mask
     byte is corrupted directly in /dev/shm.  A graceful SIGTERM restart
     (the same mechanism as scripts/restart_api.sh) makes the new API
     reconcile at startup: the intact result is listed under its ORIGINAL
     result id and claimable over HTTP; the corrupted slot is discarded with
     reason ``content_corrupt`` and cleared.

Run (from /workspace, with the project venv):

    .venv/bin/python -m scripts.restart_recovery_demo

Exit code 0 only when every check passes.  Logs are written to /tmp/gsbrec-*.log.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
HOST = "127.0.0.1"
PORT = 8137
BASE = f"http://{HOST}:{PORT}"
PREFIX = "gsbrec"
PIDFILE = "/tmp/gsbrec-uvicorn.pid"
API_LOG = Path("/tmp/gsbrec-api-supervisor.log")
REVIEWER_LOG = Path("/tmp/gsbrec-reviewer.log")

# When this self-test runs from the project venv, make the entrypoint's bare
# `python` resolve to that same interpreter (the Docker image has `python` on
# PATH naturally; this only matters for the host-side process restart test).
_VENV_BIN = str(Path(sys.executable).parent)

ENV = {
    **os.environ,
    "PATH": f"{_VENV_BIN}:{os.environ.get('PATH', '')}",
    "PORT": str(PORT),
    "MASK_WIDTH": "64",
    "MASK_HEIGHT": "64",
    "MASK_TTL_SECONDS": "60",
    "MASK_SLOT_CAPACITY": "2",
    "MASK_SHM_PREFIX": PREFIX,
    "SLOT_SWEEP_INTERVAL": "0.25",
    "CLAIM_IDLE_TIMEOUT_SECONDS": "none",
    "MASK_UNLINK_ON_CLOSE": "0",
    "GSB_UVICORN_PIDFILE": PIDFILE,
    "PYTHONUNBUFFERED": "1",
}


def shm_names() -> list[str]:
    return sorted(
        n for n in os.listdir("/dev/shm") if n.startswith(f"{PREFIX}-")
    )


def cleanup_shm() -> None:
    for name in shm_names():
        try:
            os.unlink(f"/dev/shm/{name}")
        except FileNotFoundError:
            pass
    try:
        os.unlink(PIDFILE)
    except FileNotFoundError:
        pass


def png(seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(70, 100, size=(64, 64), dtype=np.uint8)
    pixels[20:24, 20:24] = 240
    pixels[44:47, 30:33] = 5
    buffer = io.BytesIO()
    Image.fromarray(pixels, mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


def wait_health(timeout: float = 40.0) -> None:
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        try:
            if httpx.get(f"{BASE}/health", timeout=2).status_code == 200:
                return
        except httpx.HTTPError as exc:
            last = exc
        time.sleep(0.2)
    raise RuntimeError(f"API did not become healthy at {BASE} (last={last}); "
                       f"see {API_LOG}")


def start_supervisor() -> subprocess.Popen:
    log_f = open(API_LOG, "wb")  # noqa: SIM115 - kept for the process lifetime
    proc = subprocess.Popen(
        ["sh", str(ROOT / "docker" / "entrypoint.sh")],
        cwd=ROOT,
        env=ENV,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        wait_health()
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait(timeout=10)
        raise
    return proc


def current_uvicorn_pid() -> int:
    for _ in range(50):
        try:
            return int(Path(PIDFILE).read_text().strip())
        except (FileNotFoundError, ValueError):
            time.sleep(0.1)
    raise RuntimeError("uvicorn pidfile never appeared")


def restart_uvicorn(signal_name: str) -> None:
    """Signal the uvicorn child; the supervisor loop restarts it in place."""
    pid = current_uvicorn_pid()
    sig = getattr(signal, signal_name)
    print(f"[restart-demo] sending {signal_name} to uvicorn pid={pid}", flush=True)
    os.kill(pid, sig)
    # Wait for the old pid to be gone and the supervisor to bring a new one.
    deadline = time.time() + 20
    while time.time() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    wait_health()
    new_pid = current_uvicorn_pid()
    print(f"[restart-demo] API healthy again; new uvicorn pid={new_pid}", flush=True)


def wait_event(client: httpx.Client, kind: str, result_id: str,
               timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        state = client.get(f"{BASE}/api/state", timeout=5).json()
        for event in state.get("events", []):
            if event.get("kind") == kind and event.get("result_id") == result_id:
                return event
        time.sleep(0.1)
    raise RuntimeError(f"timed out waiting for event {kind} for {result_id}")


def corrupt_slot_byte(slot_index: int, offset: int = 123) -> int:
    path = f"/dev/shm/{PREFIX}-{slot_index}"
    fd = os.open(path, os.O_RDWR)
    try:
        current = os.pread(fd, 1, offset)[0]
        flipped = current ^ 0xFF
        os.pwrite(fd, bytes([flipped]), offset)
        return current ^ flipped
    finally:
        os.close(fd)


def tail(path: Path, max_bytes: int = 4000) -> str:
    try:
        data = path.read_bytes()
        return data[-max_bytes:].decode("utf-8", errors="replace")
    except FileNotFoundError:
        return "<missing log>"


def scenario_slow_read_across_kill() -> dict:
    print("\n=== Scenario A: real reviewer slow-read across SIGKILL restart ===",
          flush=True)
    cleanup_shm()
    supervisor = start_supervisor()
    reviewer: subprocess.Popen | None = None
    out: dict = {}
    try:
        with httpx.Client(base_url=BASE, timeout=15) as client:
            upload = client.post(
                "/api/inspect",
                files={"file": ("in.png", png(1), "image/png")},
            )
            upload.raise_for_status()
            job = upload.json()
            rid = job["result_id"]
            out["result_id"] = rid
            out["slot"] = job["slot"]
            out["digest"] = job["digest"]
            print(f"[A] uploaded {rid[:8]} slot={job['slot']} digest={job['digest'][:12]}",
                  flush=True)

        rev_log_f = open(REVIEWER_LOG, "wb")  # noqa: SIM115
        reviewer = subprocess.Popen(
            [
                sys.executable, "-m", "app.reviewer",
                "--base-url", BASE,
                "--chunk", "256",
                "--delay-ms", "180",
                "--max-results", "1",
                "--interval", "0.2",
                "--release-retries", "60",
                "--release-retry-interval", "0.5",
            ],
            cwd=ROOT,
            env=ENV,
            stdout=rev_log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        with httpx.Client(base_url=BASE, timeout=15) as client:
            wait_event(client, "claimed", rid)
        print("[A] reviewer claimed; letting it read several chunks ...", flush=True)
        time.sleep(0.9)  # mid-read (16 chunks * ~180 ms total)

        restart_uvicorn("SIGKILL")  # abnormal API exit; supervisor preserves IPC

        try:
            rc = reviewer.wait(timeout=90)
        except subprocess.TimeoutExpired:
            reviewer.kill()
            raise RuntimeError("reviewer did not finish within 90s")
        rev_log_f.close()
        rev_output = tail(REVIEWER_LOG)
        out["reviewer_rc"] = rc
        out["reviewer_log"] = rev_output
        out["reviewer_digest_ok"] = "OK bytes=4096" in rev_output
        out["reviewer_release_true"] = "release released=True" in rev_output
        print("[A] reviewer output tail:\n" + "\n".join(rev_output.splitlines()[-6:]),
              flush=True)

        with httpx.Client(base_url=BASE, timeout=15) as client:
            state = client.get("/api/state").json()
            recovery = state.get("recovery", [])
            out["recovery_after_restart"] = recovery
            entry = next(
                (r for r in recovery if r.get("slot") == job["slot"]), None
            )
            out["recovered_held"] = bool(
                entry
                and entry.get("outcome") == "recovered_held"
                and entry.get("result_id") == rid
            )
            out["free_after_release"] = state["free"]
            out["slots"] = state["slots"]
        print(f"[A] recovered_held={out['recovered_held']} "
              f"free_after_release={out['free_after_release']}", flush=True)
    finally:
        if reviewer is not None and reviewer.poll() is None:
            reviewer.kill()
        # Tear down the supervisor + its current uvicorn process group.
        try:
            os.killpg(os.getpgid(supervisor.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        supervisor.wait(timeout=10)
    return out


def scenario_claim_after_restart_and_corruption() -> dict:
    print("\n=== Scenario B: claim original id after restart + corruption ===",
          flush=True)
    cleanup_shm()
    supervisor = start_supervisor()
    out: dict = {}
    try:
        with httpx.Client(base_url=BASE, timeout=15) as client:
            a = client.post(
                "/api/inspect", files={"file": ("a.png", png(2), "image/png")}
            ).json()
            b = client.post(
                "/api/inspect", files={"file": ("b.png", png(3), "image/png")}
            ).json()
        out["intact"] = {"result_id": a["result_id"], "slot": a["slot"],
                         "digest": a["digest"]}
        out["corrupt"] = {"result_id": b["result_id"], "slot": b["slot"],
                          "digest": b["digest"]}
        print(f"[B] intact {a['result_id'][:8]} slot={a['slot']}; "
              f"corrupt-target {b['result_id'][:8]} slot={b['slot']}", flush=True)

        flipped = corrupt_slot_byte(b["slot"])
        out["corrupt_byte_flipped"] = flipped
        print(f"[B] flipped payload byte at slot {b['slot']} offset 123 "
              f"(xor={flipped})", flush=True)

        # Graceful restart through the same pidfile mechanism as restart_api.sh.
        restart_uvicorn("SIGTERM")

        with httpx.Client(base_url=BASE, timeout=15) as client:
            results = client.get("/api/results").json()["results"]
            listed_ids = {r["result_id"] for r in results}
            out["intact_listed_after_restart"] = a["result_id"] in listed_ids
            out["corrupt_listed_after_restart"] = b["result_id"] in listed_ids

            claim = client.post(f"/api/results/{a['result_id']}/claim")
            out["claim_status"] = claim.status_code
            claim_json = claim.json() if claim.is_success else {}
            out["claim_digest_matches"] = claim_json.get("digest") == a["digest"]
            token = claim_json.get("claim_token", "")

            mask = client.get(
                f"/api/results/{a['result_id']}/mask",
                params={"token": token},
                timeout=30,
            )
            out["mask_status"] = mask.status_code
            out["mask_digest_ok"] = (
                mask.status_code == 200
                and hashlib.sha256(mask.content).hexdigest() == a["digest"]
            )

            late_corrupt_claim = client.post(
                f"/api/results/{b['result_id']}/claim"
            )
            out["corrupt_claim_status"] = late_corrupt_claim.status_code
            out["corrupt_claim_code"] = (
                late_corrupt_claim.json().get("error", {}).get("code")
            )
            missing = client.get(f"/api/results/{b['result_id']}")
            out["corrupt_lookup_status"] = missing.status_code

            state = client.get("/api/state").json()
            out["recovery"] = state.get("recovery", [])
            out["free"] = state["free"]
            by_slot = {r["slot"]: r for r in out["recovery"]}
            out["intact_recovery_outcome"] = by_slot.get(a["slot"], {}).get("outcome")
            out["corrupt_recovery_outcome"] = by_slot.get(b["slot"], {}).get("outcome")
            out["corrupt_reason"] = by_slot.get(b["slot"], {}).get("reason")
        print(f"[B] intact listed={out['intact_listed_after_restart']} "
              f"claim={out['claim_status']} digest_ok={out['claim_digest_matches']} "
              f"mask_ok={out['mask_digest_ok']}", flush=True)
        print(f"[B] recovery intact={out['intact_recovery_outcome']} "
              f"corrupt={out['corrupt_recovery_outcome']}/"
              f"{out['corrupt_reason']} corrupt_claim="
              f"{out['corrupt_claim_status']}:{out['corrupt_claim_code']} "
              f"free={out['free']}", flush=True)
    finally:
        try:
            os.killpg(os.getpgid(supervisor.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        supervisor.wait(timeout=10)
        cleanup_shm()
    return out


def main() -> int:
    report: dict = {}
    try:
        report["scenario_a_slow_read_kill"] = scenario_slow_read_across_kill()
        report["scenario_b_claim_and_corruption"] = scenario_claim_after_restart_and_corruption()
    except Exception as exc:
        report["fatal"] = repr(exc)
        print(f"\n[restart-demo] FATAL: {exc}", flush=True)
        print("----- supervisor log tail -----")
        print(tail(API_LOG))
        cleanup_shm()
        print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
        return 1

    a = report["scenario_a_slow_read_kill"]
    b = report["scenario_b_claim_and_corruption"]
    checks = {
        "A reviewer exit 0": a["reviewer_rc"] == 0,
        "A slow-read digest verified across SIGKILL": a["reviewer_digest_ok"],
        "A release with original token succeeded": a["reviewer_release_true"],
        "A API reported recovered_held with same result id": a["recovered_held"],
        "A slot free after reviewer release": a["free_after_release"] == 2,
        "B intact result listed by original id after restart": b["intact_listed_after_restart"],
        "B claim by original id returned 200": b["claim_status"] == 200,
        "B claim digest matches": b["claim_digest_matches"],
        "B whole-mask read digest matches": b["mask_digest_ok"],
        "B intact slot recovery outcome recovered_published":
            b["intact_recovery_outcome"] == "recovered_published",
        "B corrupt slot discarded": b["corrupt_recovery_outcome"] == "discarded",
        "B discard reason content_corrupt": b["corrupt_reason"] == "content_corrupt",
        "B corrupt result cannot be claimed": b["corrupt_claim_status"] in (404, 410),
        "B corrupt result lookup 404": b["corrupt_lookup_status"] == 404,
        "B both slots free after recovery+reads": b["free"] == 2,
    }
    report["checks"] = checks
    report["all_passed"] = all(checks.values())
    print("\n" + json.dumps(report, indent=2, ensure_ascii=False, default=str))
    print("\nRESTART RECOVERY E2E:", "PASS" if report["all_passed"] else "FAIL")
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if not report["all_passed"]:
        print("\n----- supervisor log tail -----")
        print(tail(API_LOG))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
