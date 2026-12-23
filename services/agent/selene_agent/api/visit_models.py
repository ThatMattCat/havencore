"""Allowlisted visit wire types. Private feed types must never be returned directly."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictBool

from selene_agent.utils.camera_ids import VISIT_CAMERA

Camera = Annotated[str, Field(pattern=VISIT_CAMERA)]
Direction = Literal["negative_to_positive", "positive_to_negative"]
Outcome = Literal["identified", "no_face", "uncertain", "unmatched"]
ReportStage = Literal["preliminary", "improved", "complete", "mixed", "first_pass_only"]
Revision = Annotated[int, Field(strict=True, ge=1, le=2**63 - 1)]
Label = Literal[
    "person",
    "vehicle",
    "animal",
    "package",
    "doorbell",
    "motion",
    "contact",
    "coverage",
    "knock",
    "bark",
    "impact",
    "alarm",
    "horn",
    "glass_break",
    "loud_change",
]
SOUNDS = {"knock", "bark", "impact", "alarm", "horn", "glass_break", "loud_change"}


class Record(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, hide_input_in_errors=True)


class Target(Record):
    model_config = ConfigDict(extra="forbid")
    camera: Camera


class Filters(Target):
    after: UUID | None = None
    limit: int = Field(50, ge=1, le=100)


class Timeline(Filters):
    since: AwareDatetime | None = None
    until: AwareDatetime | None = None
    label: Label | None = None
    zone: Camera | None = None
    direction: Direction | None = None
    person_id: UUID | None = None
    outcome: Outcome | None = None

    def filtered(self):
        return any(
            getattr(self, field) is not None
            for field in Timeline.model_fields.keys() - Filters.model_fields.keys()
        )


class Edit(Target):
    schema_version: Literal[1]
    expected: Revision


class Split(Edit):
    action: Literal["split"]
    member_id: UUID


class Merge(Edit):
    action: Literal["merge"]
    target: UUID
    target_revision: Revision


class Destination(Record):
    schema_version: Literal[1]
    visit_id: UUID


class Move(Record):
    member_id: UUID
    from_id: UUID
    to_id: UUID
    moved_at: AwareDatetime


class Access(Record):
    schema_version: Literal[1] = 1
    visit_cameras: list[Camera]
    clip_cameras: list[Camera]
    sound_cameras: list[Camera]
    people: bool
    review: StrictBool | None = None
    edit_cameras: list[Camera] | None = None


class Summary(Record):
    camera: Camera
    visit_id: UUID
    started_at: AwareDatetime
    last_at: AwareDatetime
    labels: list[Label]
    report_stage: ReportStage | None = None
    # A private revision can count hidden changes. Only the dashboard edits visits.
    revision: int | None = None
    state: Literal["active", "settling", "closed"] | None = None
    end_reason: Literal["quiet", "limit", "reset", "restart", "late", "split", "merged"] | None = None


class Page(Record):
    schema_version: Literal[1]
    items: list[Summary]
    next: UUID | None


class Fact(Record):
    kind: Literal["entry", "exit", "dwell", "stop", "crossing"]
    at_ms: int
    zone: Camera | None = None
    duration_ms: int | None = None
    threshold_s: float | None = None
    line: Camera | None = None
    direction: Direction | None = None
    uncertainty_ms: int | None = None


class Face(Record):
    outcome: Outcome
    person_id: UUID | None = None
    reason: str | None = Field(None, pattern="^[a-z_]{1,64}$")
    similarity: float | None = None
    quality: float | None = None


class ObservationFields(Record):
    id: UUID
    member_id: UUID
    observed_at: AwareDatetime
    kind: Literal["object", "ha", "gap", "sound"]
    label: Label
    validity: Literal["current", "late", "gap"]
    ha_state: Literal["on", "off", "ring"] | None = None
    score: float | None = Field(None, ge=0, le=1)
    spatial: list[Fact] = Field(default_factory=list)


class Observation(ObservationFields):
    face: Face | None = None


class Endpoint(Record):
    camera: Camera
    visit_id: UUID
    observation_id: UUID
    line: Camera
    direction: Direction


class Link(Record):
    route_id: Camera
    departure: Endpoint
    arrival: Endpoint
    travel_ms: int
    uncertainty_ms: int


class Review(Record):
    revision: int = Field(strict=True, ge=0)
    proof: str = Field(pattern="^[0-9a-f]{64}$")


class Offer(Review):
    evidence_id: UUID


class SavedReview(Record):
    model_config = ConfigDict(extra="forbid")
    id: UUID
    request_id: UUID
    action: Literal["label", "correct", "dismiss"]
    person_id: UUID | None
    revision: Revision


class Evidence(Record):
    review: Review | None = None
    evidence_id: UUID
    kind: Literal["face", "thumbnail", "clip"]
    member_id: UUID
    observation_id: UUID | None = None
    expires_at: AwareDatetime
    start_at: AwareDatetime | None = None
    end_at: AwareDatetime | None = None


class Recording(Record):
    recording_id: UUID
    review_at: AwareDatetime
    duration_ms: int = Field(gt=0, le=2**31 - 1)
    expires_at: AwareDatetime


class Detail(Summary):
    recording: Recording | None = None
    schema_version: Literal[1]
    observations: list[Observation]
    evidence: list[Evidence]
    links: list[Link]
    moves: list[Move] | None = None
    path_version: str | None = None


class PathQuery(Target):
    version: str = Field(pattern="^[0-9a-f]{64}$")
    after: UUID | None = None


class Position(Record):
    ms: int = Field(ge=0, le=2**31 - 1)
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    start: StrictBool


class MemberPath(Record):
    member_id: UUID
    anchor_id: UUID
    simplified: StrictBool
    points: list[Position] = Field(min_length=1, max_length=128)


class Paths(Record):
    schema_version: Literal[1]
    camera: Camera
    visit_id: UUID
    items: list[MemberPath] = Field(max_length=16)
    next: UUID | None


class PathPage(Paths):
    path_version: str


class SourcePaths(Paths):
    revision: Revision


# Only parse inputs used by the projection. Unrecognized fields stay private.
class Catalog(Record):
    schema_version: Literal[1]
    cameras: list[Camera]
    edit_cameras: list[Camera] = Field(default_factory=list)


class Activity(Page):
    sound: StrictBool
    filtered: StrictBool = False


class SourceObservation(ObservationFields):
    camera: Camera
    source: str | None = None
    segment: int | None = None
    decision_id: UUID | None = None
    decision: Face | None = None


class Support(Record):
    kind: Literal["arrival_input", "independent_matches"]
    observation_id: UUID | None = None


class Suggestion(Link):
    enabled: StrictBool
    corroboration: Support


class Crop(Record):
    evidence_id: UUID
    kind: Literal["known", "unidentified", "thumbnail"]
    expires_at: AwareDatetime
    decision_id: UUID


class Clip(Record):
    evidence_id: UUID
    kind: Literal["clip"]
    expires_at: AwareDatetime
    member_id: UUID
    start_at: AwareDatetime
    end_at: AwareDatetime


class ObjectBounds(Record):
    first: AwareDatetime
    last: AwareDatetime


class Visit(Record):
    recording: Recording | None = None
    schema_version: Literal[1]
    camera: Camera
    visit_id: UUID
    revision: int = Field(gt=0)
    state: Literal["active", "settling", "closed"]
    end_reason: str | None
    report_stage: ReportStage | None = None
    object_bounds: ObjectBounds | None = None
    observations: list[SourceObservation]
    face_evidence: list[Crop]
    clips: list[Clip]
    links: list[Suggestion]
    moves: list[Move] = Field(default_factory=list)
