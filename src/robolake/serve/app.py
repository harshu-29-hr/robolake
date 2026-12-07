"""robolake web app: check a public Hugging Face robot dataset, or one uploaded MCAP recording, in the browser.

Run it with `robolake serve` (needs `pip install "robolake[web]"`). It is built to run safely on a small free-tier
server: one check at a time, a capped sample, capped downloads and uploads, and a time limit per scan.

    GET  /               the page
    GET  /api/scan       check a dataset; streams progress as server-sent events, then the report
    POST /api/validate   check one uploaded .mcap file; returns the report
    GET  /api/limits     the limits below, for the page to show
    GET  /healthz        for the hosting platform
"""

import asyncio
import json
import logging
import tempfile
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from importlib.resources import files
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from robolake.autoconfig import suggest_config
from robolake.pipeline import run_pipeline
from robolake.remote import Hub, HubSource, RemoteAccessError, format_size
from robolake.scan import EpisodeOutcome, scan_dataset
from robolake.serve.render import dataset_html, recording_html
from robolake.viz import episode_charts

MCAP_MAGIC = b"\x89MCAP0\r\n"
BUSY = "Another check is running right now. Please try again in a minute."
log = logging.getLogger("robolake.serve")


@dataclass(frozen=True)
class Limits:
    default_episodes: int = 10
    max_episodes: int = 15
    download_mb: float = 500  # the whole MCAP sample; LeRobot datasets only read their tabular columns
    file_mb: float = 100  # episodes larger than this are left out (a container's disk is often its memory)
    upload_mb: float = 30  # Cloud Run caps HTTP/1 request bodies at 32 MiB
    scan_seconds: float = 240  # stop starting new episodes after this


def create_app(limits: Limits | None = None, hub_factory: Callable[[], Hub] = HubSource) -> FastAPI:
    limits = limits or Limits()
    app = FastAPI(title="robolake", docs_url=None, redoc_url=None, openapi_url=None)
    busy = threading.Lock()  # one check at a time: a free-tier server has one small CPU
    page = files("robolake.serve").joinpath("static/index.html").read_text(encoding="utf-8")

    @app.middleware("http")
    async def refuse_large_uploads(request: Request, call_next):
        """Refuse an oversized upload from its headers, before the body is read."""
        if request.url.path == "/api/validate":
            length = int(request.headers.get("content-length") or 0)
            if length > limits.upload_mb * 1e6 + 100_000:  # small allowance for the multipart envelope
                return JSONResponse({"detail": f"That file is too large: the limit is {limits.upload_mb:g} MB."}, 413)
        return await call_next(request)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return page

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True}

    @app.get("/api/limits")
    def get_limits() -> dict:
        return asdict(limits)

    @app.get("/api/scan")
    async def scan(dataset: str = Query(..., min_length=3, max_length=300),
                   episodes: int = Query(limits.default_episodes, ge=1)) -> StreamingResponse:
        if not busy.acquire(blocking=False):
            raise HTTPException(429, BUSY)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def emit(event: str, data: object) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, (event, data))

        def done(o: EpisodeOutcome) -> None:
            emit("done", {"name": o.name, "status": str(o.status), "error": o.error, "issues": len(o.problems),
                          "seconds": round(o.duration_s, 1)})

        def work() -> None:
            try:
                emit("status", {"message": f"Opening {dataset.strip()} on Hugging Face…"})
                report = scan_dataset(
                    dataset, n=min(episodes, limits.max_episodes), max_bytes=int(limits.download_mb * 1e6),
                    max_file_bytes=int(limits.file_mb * 1e6), hub=hub_factory(), time_limit_s=limits.scan_seconds,
                    on_start=lambda i, total, name, ep: emit(
                        "start", {"i": i, "total": total, "name": name, "size": format_size(ep.size)}),
                    on_done=done,
                )
                emit("report", {"html": dataset_html(report), "json": report.to_dict()})
            except (RemoteAccessError, ValueError) as e:  # closed, gated or unknown dataset; nothing to check
                emit("problem", {"message": str(e)})
            except Exception:  # log it, and tell the page instead of dropping the connection
                log.exception("scan of %r failed", dataset)
                emit("problem", {"message": "Something went wrong while reading this dataset. "
                                            "Check the name, or try again later."})
            finally:
                busy.release()
                emit("end", None)

        loop.run_in_executor(None, work)

        async def events():
            while True:
                event, data = await queue.get()
                if event == "end":
                    return
                yield f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/validate")
    async def validate(file: UploadFile) -> dict:
        if not (file.filename or "").lower().endswith(".mcap"):
            raise HTTPException(400, "Please upload an .mcap recording.")
        if await file.read(len(MCAP_MAGIC)) != MCAP_MAGIC:
            raise HTTPException(400, "That file is not an MCAP recording.")
        await file.seek(0)
        if not busy.acquire(blocking=False):
            raise HTTPException(429, BUSY)
        try:
            with tempfile.TemporaryDirectory(prefix="robolake-upload-") as tmp:
                path = Path(tmp) / "recording.mcap"  # never use the visitor's file name as a path
                written = 0
                with path.open("wb") as out:
                    while chunk := await file.read(1 << 20):
                        written += len(chunk)
                        if written > limits.upload_mb * 1e6:
                            raise HTTPException(413, f"That file is too large: the limit is {limits.upload_mb:g} MB.")
                        out.write(chunk)
                name = Path(file.filename or "recording").stem[:80]
                html = await asyncio.to_thread(_check_recording, path, name)
        finally:
            busy.release()
        return {"html": html}

    return app


def _check_recording(path: Path, name: str) -> str:
    """Auto-detect the streams of one recording, check it, and draw its charts."""
    try:
        suggestion = suggest_config(path)
        result = run_pipeline(path, suggestion.config, build=False, episode_id=name)
    except ValueError as e:  # e.g. no robot joint data in the recording
        raise HTTPException(422, str(e)) from e
    except Exception as e:
        log.exception("validating an upload failed")
        raise HTTPException(422, "robolake could not read this recording.") from e
    charts = episode_charts(result.ingest, suggestion.config, name, report=result.report)
    return recording_html(result.report, charts, suggestion.config, suggestion.skipped)