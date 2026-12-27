"""FastAPI entrypoint for the face-recognition service.

Lifespan ordering:
  embedder.prepare()  →  db.initialize() + migrate()  →  qdrant ensure
  →  gallery cleanup retries
"""

import asyncio
import logging
from contextlib import asynccontextmanager

import config
import gallery
from api import admin as admin_api
from api import cameras as cameras_api
from api import face_images as face_images_api
from api import identify as identify_api
from api import people as people_api
from api import track_faces as track_faces_api
from db import db
from embedder import embedder
from face_qdrant import vector_store
from fastapi import FastAPI

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("face-recognition")

# Quiet third-party libraries that log every HTTP call at INFO. The qdrant
# client routes through httpx for every query; uvicorn's access logger fires
# on every Docker /health poll (every 30s). Both drown out the lines we
# actually care about.
for noisy in ("httpx", "httpcore", "openai"):
    logging.getLogger(noisy).setLevel(logging.WARNING)


class _SuppressHealthAccessLog(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        # uvicorn access format: '127.0.0.1:xxxxx - "GET /health HTTP/1.1" 200 OK'
        return "/health" not in msg


logging.getLogger("uvicorn.access").addFilter(_SuppressHealthAccessLog())


async def retry_cleanup():
    """Finish file and vector removals that an earlier attempt left queued."""
    while True:
        try:
            async with gallery.lock:
                await gallery.cleanup()
        except Exception:
            logger.warning("Gallery cleanup deferred")
        await asyncio.sleep(30)


@asynccontextmanager
async def lifespan(_: FastAPI):
    async with services():
        yield


@asynccontextmanager
async def services():
    if not config.ENABLED:
        logger.warning("FACE_REC_ENABLED=false — skipping startup")
        yield
        return

    logger.info("Loading InsightFace %s ...", config.MODEL_PACK)
    embedder.prepare()

    await db.initialize()
    await db.migrate()

    vector_store.ensure_collection()
    cleanup = asyncio.create_task(retry_cleanup())

    try:
        logger.info("Service ready on port %d", config.PORT)
        yield
    finally:
        logger.info("Shutting down face-recognition service")
        cleanup.cancel()
        await asyncio.gather(cleanup, return_exceptions=True)
        await db.close()


app = FastAPI(title="HavenCore Face Recognition", lifespan=lifespan)
app.include_router(people_api.router)
app.include_router(face_images_api.router)
app.include_router(identify_api.router)
app.include_router(track_faces_api.router)
app.include_router(cameras_api.router)
app.include_router(admin_api.router)


@app.get("/health")
async def health():
    info = embedder.info
    db_ok = await db.health() if config.ENABLED else False
    qdrant_ok = vector_store.health() if config.ENABLED else False
    return {
        "ready": embedder.ready and db_ok and qdrant_ok,
        "enabled": config.ENABLED,
        "model": {
            "pack": config.MODEL_PACK,
            "ctx_id": config.CTX_ID,
            "det_size": config.DET_SIZE,
            "providers": info.providers if info else [],
            "load_seconds": info.load_seconds if info else None,
        },
        "gpu_device_label": config.GPU_DEVICE_LABEL,
        "db": "ok" if db_ok else ("disabled" if not config.ENABLED else "error"),
        "qdrant": {
            "status": "ok" if qdrant_ok else ("disabled" if not config.ENABLED else "error"),
            "collection": vector_store.collection_name,
            "dim": vector_store.dim,
        },
    }
