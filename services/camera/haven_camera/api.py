"""Private control plane. Capture is owned separately from API workers."""

from collections.abc import Callable
from typing import Annotated, Literal
from uuid import UUID

from fastapi import Depends, FastAPI, HTTPException, Query, Response
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from . import playback, visit_media
from .media_volume import MissingMedia
from .object_paths import MAX_POINTS, PAGE_SIZE
from .scenario import HAClass, ObjectClass, SoundClass
from .settings import Id, Model, Unit, Version
from .visit_feed import VisitFeed


class ActivityQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    camera: Id
    sound: bool
    after: UUID | None = None
    limit: int = Field(50, ge=1, le=100)
    since: AwareDatetime | None = None
    until: AwareDatetime | None = None
    label: ObjectClass | HAClass | SoundClass | Literal["coverage"] | None = None
    zone: Id | None = None
    direction: Literal["negative_to_positive", "positive_to_negative"] | None = None
    person_id: UUID | None = None
    outcome: Literal["identified", "no_face", "uncertain", "unmatched"] | None = None


class PathPoint(Model):
    ms: int = Field(ge=0)
    x: Unit
    y: Unit
    start: bool


class MemberPath(Model):
    member_id: UUID
    anchor_id: UUID
    simplified: bool
    points: list[PathPoint] = Field(min_length=1, max_length=MAX_POINTS)


class PathPage(Model):
    schema_version: Version
    camera: Id
    visit_id: UUID
    revision: int
    items: list[MemberPath] = Field(max_length=PAGE_SIZE)
    next: UUID | None


def create_app(
    *, authorized_feed: Callable | None = None, media_root=None, editable=None
) -> FastAPI:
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

    @app.get("/v1/cameras")
    def cameras(feed: VisitFeed = dependency):
        return {**feed.cameras(), "edit_cameras": editable() if editable else []}

    @app.get("/v1/activity")
    def activity(
        query: Annotated[ActivityQuery, Query()], feed: VisitFeed = dependency
    ):
        try:
            return feed.activity(**query.model_dump())
        except ValueError:
            raise HTTPException(400, "invalid activity filters") from None

    @app.get("/v1/recap")
    def recap(
        camera: Id,
        since: AwareDatetime,
        until: AwareDatetime,
        sound: bool,
        clips: bool,
        feed: VisitFeed = dependency,
    ):
        try:
            return feed.recap(camera, since, until, sound=sound, clips=clips)
        except ValueError:
            raise HTTPException(400, "invalid recap interval") from None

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

    @app.get("/v1/visits/{visit_id}/paths")
    def paths(
        camera: Id,
        visit_id: UUID,
        revision: int = Query(ge=1, le=2**63 - 1),
        after: UUID | None = None,
        feed: VisitFeed = dependency,
    ) -> PathPage:
        page = feed.paths(camera, visit_id, revision, after)
        if page is None:
            raise HTTPException(404, "paths unavailable")
        return page

    def recorded(feed, camera, visit_id, revision, recording_id, **options):
        try:
            return playback.read(
                feed, media_root, camera, visit_id, revision, recording_id, **options
            )
        except (MissingMedia, OSError):
            raise HTTPException(404, "recording unavailable") from None
        except playback.Busy:
            raise HTTPException(503, "playback busy") from None

    @app.get("/v1/visits/{visit_id}/recordings/{recording_id}")
    def recording(
        camera: Id,
        visit_id: UUID,
        recording_id: UUID,
        revision: int = Query(ge=1, le=2**63 - 1),
        annotations: bool = False,
        feed: VisitFeed = dependency,
    ):
        return recorded(
            feed, camera, visit_id, revision, recording_id, annotations=annotations
        )

    @app.get("/v1/visits/{visit_id}/recordings/{recording_id}/parts/{part}")
    def part(
        camera: Id,
        visit_id: UUID,
        recording_id: UUID,
        part: int,
        revision: int = Query(ge=1, le=2**63 - 1),
        feed: VisitFeed = dependency,
    ):
        data = recorded(feed, camera, visit_id, revision, recording_id, part=part)
        return Response(data, media_type="video/mp4")

    @app.get("/v1/visits/{visit_id}/evidence/{evidence_id}")
    def evidence(
        camera: Id,
        visit_id: UUID,
        evidence_id: UUID,
        revision: int = Query(ge=1, le=2**63 - 1),
        feed: VisitFeed = dependency,
    ):
        try:
            kind, data = visit_media.read(
                feed, media_root, camera, visit_id, revision, evidence_id
            )
        except (MissingMedia, OSError):
            raise HTTPException(404, "evidence unavailable") from None
        return Response(data, media_type="video/mp4" if kind == "clip" else "image/png")

    return app
