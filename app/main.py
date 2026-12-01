"""FastAPI inspection service: fixed-size grayscale uploads -> defect masks.

The HTTP layer is deliberately thin around :class:`app.slots.SlotManager`:
reserve a slot *before* running the model so a full pair never triggers
inference, then commit or abort.  Readers claim a published result once and
stream it back from shared memory; a dropped stream releases the claim in a
``finally`` block.
"""

from __future__ import annotations

import asyncio
import hashlib
import threading
import time
from contextlib import asynccontextmanager
from typing import Callable, Optional

from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import model as default_model
from .config import Settings
from .imaging import ImageRejected, load_grayscale_png
from .slots import ClaimRejected, SlotManager, SlotsExhausted

MAX_DELAY_MS = 5000
MIN_CHUNK = 256
MAX_CHUNK = 1_048_576


def create_app(
    settings: Optional[Settings] = None,
    model: Callable = default_model.infer,
    clock: Callable[[], float] = time.monotonic,
    wall_clock: Callable[[], float] = time.time,
) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        slots = SlotManager(
            width=settings.width,
            height=settings.height,
            capacity=settings.capacity,
            prefix=settings.shm_prefix,
            clock=clock,
            claim_idle_timeout=settings.claim_idle_timeout,
            wall_clock=wall_clock,
            unlink_on_close=settings.unlink_on_close,
        )
        app.state.slots = slots
        app.state.settings = settings
        app.state.model = model
        app.state.model_runs = 0
        app.state.inspect_requests = 0
        app.state.sweeper_stop = asyncio.Event()
        app.state.active_streams = 0
        app.state.stats_lock = threading.Lock()

        async def sweeper() -> None:
            # Lazy expiry also runs on every state transition; this task keeps
            # /api/state honest for idle clients and logs nothing when idle.
            while not app.state.sweeper_stop.is_set():
                try:
                    await asyncio.sleep(settings.sweep_interval)
                    slots.sweep()
                except asyncio.CancelledError:
                    break
                except Exception:  # pragma: no cover - sweeper must not die
                    continue

        task = asyncio.create_task(sweeper())
        try:
            yield
        finally:
            app.state.sweeper_stop.set()
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
            # Streaming generators may still be suspended when shutdown starts;
            # give their ``finally`` a moment to release claims before the
            # segments are unmapped.
            if app.state.active_streams:
                deadline = time.monotonic() + 5.0
                while (
                    app.state.active_streams
                    and time.monotonic() < deadline
                ):
                    await asyncio.sleep(0.02)
            slots.close()

    app = FastAPI(title="Grayscale Defect Inspection", lifespan=lifespan)

    # -- helpers -------------------------------------------------------
    def slots() -> SlotManager:
        return app.state.slots

    def error(status: int, code: str, message: str, **extra) -> JSONResponse:
        return JSONResponse(
            status_code=status,
            content={"error": {"code": code, "message": message, **extra}},
        )

    # -- pages / diagnostics ------------------------------------------
    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "width": settings.width,
            "height": settings.height,
            "ttl_seconds": settings.ttl_seconds,
            "capacity": settings.capacity,
        }

    @app.get("/api/state")
    def state():
        snap = slots().snapshot()
        return {
            **snap,
            "width": settings.width,
            "height": settings.height,
            "ttl_seconds": settings.ttl_seconds,
            "claim_idle_timeout": settings.claim_idle_timeout,
            "model_runs": app.state.model_runs,
            "inspect_requests": app.state.inspect_requests,
            "active_streams": app.state.active_streams,
            "recovery": slots().recovery_report(),
            "events": slots().events()[-30:],
        }

    @app.get("/api/recovery")
    def recovery():
        """Per-slot startup reconciliation results and discard reasons."""
        return {"recovery": slots().recovery_report()}

    @app.get("/api/results")
    def list_results():
        return {"results": slots().list_published()}

    @app.get("/api/results/{result_id}")
    def get_result(result_id: str):
        info = slots().lookup(result_id)
        if info is None:
            return error(404, "unknown_result", "unknown result")
        return info

    # -- produce -------------------------------------------------------
    @app.post("/api/inspect")
    def inspect(file: UploadFile = File(...)):
        with app.state.stats_lock:
            app.state.inspect_requests += 1
        payload = file.file.read(settings.max_upload_bytes + 1)
        if len(payload) > settings.max_upload_bytes:
            return error(
                413,
                "payload_too_large",
                f"upload exceeds {settings.max_upload_bytes} bytes",
            )
        try:
            pixels = load_grayscale_png(
                payload, settings.height, settings.width
            )
        except ImageRejected as exc:
            return error(400, "invalid_image", str(exc))

        # Reserve before inference: if both slots are busy we must not run the
        # model at all.  The reservation also covers the inference window.
        try:
            reservation = slots().reserve()
        except SlotsExhausted:
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": "1"},
                content={
                    "error": {
                        "code": "slots_full",
                        "message": "both shared-memory slots are busy; "
                        "retry shortly (model was not run)",
                        "retry_after_seconds": 1,
                    }
                },
            )

        try:
            mask, stats = app.state.model(pixels)
            with app.state.stats_lock:
                app.state.model_runs += 1
            published = slots().commit(
                reservation, mask, settings.ttl_seconds, stats
            )
        except Exception as exc:
            slots().abort(reservation)
            return error(500, "model_failed", f"inference failed: {exc}")

        return {
            "result_id": published.result_id,
            "slot": published.slot_index,
            "width": settings.width,
            "height": settings.height,
            "size": settings.width * settings.height,
            "ttl_seconds": published.ttl_seconds,
            "digest": published.digest,
            "stats": stats,
            "claim_url": f"/api/results/{published.result_id}/claim",
            "read_url": f"/api/results/{published.result_id}/stream",
        }

    # -- consume -------------------------------------------------------
    @app.post("/api/results/{result_id}/claim")
    def claim(result_id: str, owner: Optional[str] = None):
        try:
            claimed = slots().claim(result_id, owner=owner)
        except ClaimRejected as exc:
            status = 409 if exc.code in {"already_claimed", "claim_not_held"} else 410
            return error(status, exc.code, str(exc))
        return {
            "result_id": claimed.result_id,
            "claim_token": claimed.claim_token,
            "shm_name": claimed.shm_name,
            "size": claimed.size,
            "width": claimed.width,
            "height": claimed.height,
            "digest": claimed.digest,
            "stats": claimed.stats,
            "claimed_at_monotonic": claimed.claimed_at,
            "publish_expires_at_monotonic": claimed.publish_expires_at,
            "note": "the claim survives the publish deadline until released",
        }

    @app.post("/api/results/{result_id}/release")
    def release(result_id: str, body: dict):
        token = body.get("claim_token")
        if not token:
            return error(400, "missing_claim_token", "claim_token is required")
        return slots().release(result_id, token)

    @app.get("/api/results/{result_id}/stream")
    async def stream(
        result_id: str,
        request: Request,
        token: str = Query(..., min_length=1),
        chunk_size: int = Query(4096),
        delay_ms: int = Query(0),
    ):
        try:
            claim_view = slots().validate_claim(result_id, token)
        except ClaimRejected as exc:
            return error(409, exc.code, str(exc))

        chunk = max(MIN_CHUNK, min(chunk_size, MAX_CHUNK))
        delay = max(0, min(delay_ms, MAX_DELAY_MS)) / 1000.0

        async def body():
            offset = 0
            app.state.active_streams += 1
            try:
                while offset < claim_view.size:
                    if await request.is_disconnected():
                        break
                    try:
                        part = slots().read_chunk(
                            result_id,
                            token,
                            offset,
                            min(chunk, claim_view.size - offset),
                        )
                    except ClaimRejected:
                        # The idle reaper reclaimed a dead reader's slot; stop
                        # cleanly.  The release below is then a harmless no-op.
                        break
                    if not part:
                        break
                    offset += len(part)
                    yield part
                    if delay:
                        await asyncio.sleep(delay)
            finally:
                # Completion, client disconnect and server cancellation all
                # land here; the token makes a delayed duplicate harmless.
                app.state.active_streams -= 1
                slots().release(result_id, token)

        headers = {
            "X-Mask-Digest": claim_view.digest,
            "X-Mask-Size": str(claim_view.size),
            "X-Mask-Width": str(claim_view.width),
            "X-Mask-Height": str(claim_view.height),
            "Cache-Control": "no-store",
            "Content-Length": str(claim_view.size),
        }
        return StreamingResponse(
            body(), media_type="application/octet-stream", headers=headers
        )

    @app.get("/api/results/{result_id}/mask")
    def mask_bytes(result_id: str, token: str = Query(..., min_length=1)):
        """One-shot whole-mask read for simple clients (still one claim)."""
        try:
            claim_view = slots().validate_claim(result_id, token)
        except ClaimRejected as exc:
            return error(409, exc.code, str(exc))
        try:
            data = slots().drain(result_id, token, chunk_size=65536)
        except ClaimRejected as exc:
            return error(409, exc.code, str(exc))
        finally:
            slots().release(result_id, token)
        if hashlib.sha256(data).hexdigest() != claim_view.digest:
            return error(500, "digest_mismatch", "shared-memory payload was corrupted")
        return Response(
            content=data,
            media_type="application/octet-stream",
            headers={"X-Mask-Digest": claim_view.digest, "Cache-Control": "no-store"},
        )

    @app.get("/")
    def index():
        from fastapi.responses import FileResponse

        return FileResponse(_static_dir() / "index.html")

    app.mount("/static", StaticFiles(directory=str(_static_dir())), name="static")
    return app


def _static_dir():
    from pathlib import Path

    return Path(__file__).resolve().parent / "static"


app = create_app()
