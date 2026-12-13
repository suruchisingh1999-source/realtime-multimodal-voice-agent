"""FastAPI app: serves the browser client and the /ws streaming endpoint."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import CONFIG, ROOT
from .session import Session
from . import asr, llm, tts

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("main")

@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Local model loads happen here, never inside a session (they would block its event loop).
    await asr.preload(CONFIG)
    await llm.preload(CONFIG)
    await tts.preload(CONFIG)
    yield


app = FastAPI(title="Real-time multimodal voice agent", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "client"), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(ROOT / "client" / "index.html")


@app.get("/health")
async def health() -> dict:
    return {"ok": True, "backends": {k: CONFIG.pick(k) for k in ("asr", "vlm", "tts")}}


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    try:
        session = Session(ws, CONFIG)
    except RuntimeError as e:  # e.g. BACKEND=real without keys
        await ws.send_json({"type": "error", "message": str(e)})
        await ws.close()
        return
    log.info("session %s opened (%s)", session.id, session.metrics.backend)
    await session.run()


def run() -> None:
    uvicorn.run("server.main:app", host="0.0.0.0", port=CONFIG.port, log_level="info", ws_max_size=8 * 1024 * 1024)


if __name__ == "__main__":
    run()
