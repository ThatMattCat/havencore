"""Private control plane. Capture is owned separately from API workers."""

from collections.abc import Callable
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Query

from .settings import Id
from .visit_feed import VisitFeed


def create_app(*, authorized_feed: Callable | None = None) -> FastAPI:
    """Mount reads only with a request-scoped service authentication dependency."""
    app = FastAPI(
        title="HavenCore Camera",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    if authorized_feed is None:
        return app

    dependency = Depends(authorized_feed)

    @app.middleware("http")
    async def private(request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/v1/changes")
    def changes(
        after: UUID | None = None,
        limit: int = Query(50, ge=1, le=100),
        feed: VisitFeed = dependency,
    ):
        try:
            return feed.changes(after, limit)
        except ValueError:
            raise HTTPException(400, "invalid cursor") from None

    @app.get("/v1/visits")
    def visits(
        camera: Id,
        after: UUID | None = None,
        limit: int = Query(50, ge=1, le=100),
        feed: VisitFeed = dependency,
    ):
        try:
            return feed.visits(camera, after, limit)
        except ValueError:
            raise HTTPException(400, "invalid cursor") from None

    @app.get("/v1/visits/{visit_id}")
    def detail(visit_id: UUID, feed: VisitFeed = dependency):
        visit = feed.detail(visit_id)
        if not visit:
            raise HTTPException(404, "unknown visit")
        return visit

    return app
