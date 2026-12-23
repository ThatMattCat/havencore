"""Evidence-backed owner decisions on closed visits. No copies in the gallery."""

from hashlib import sha256
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .media_volume import MissingMedia, locked_volume
from .settings import Id
from .settings_store import RevisionConflict
from .visit_feed import transaction
from .visit_media import VISIBLE_MEDIA
from .visits import emit_revision


class Command(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    camera: Id
    phone: UUID | None = None
    request_id: UUID
    action: Literal["label", "correct", "dismiss"]
    expected_revision: int = Field(strict=True, ge=0, lt=2**63 - 1)
    evidence_id: str = Field(pattern="^[a-f0-9]{64}$")
    person_id: UUID | None = None

    @model_validator(mode="after")
    def target(self):
        if (self.person_id is None) != (self.action == "dismiss"):
            raise ValueError("choose an existing person or dismiss")
        return self


# Include continuations in the competition for an unmatched case. A better
# picture never transfers an identity between observations or cameras.
_CANDIDATES = (
    """
WITH subjects AS (
    SELECT m.track_id FROM camera_current_members m JOIN camera_visits v ON v.id=m.visit_id
    WHERE v.id=%(visit)s AND v.camera=%(camera)s
), decisions AS (
    SELECT m.track_id,v.id AS visit_id,v.revision,v.state,f.id,f.review_revision,
           f.result->>'outcome' AS outcome,f.result->>'person_id' AS person,
           f.result->>'reason' AS reason,f.result->'passes_review_floor'='true' AS useful,
           (f.result->>'quality')::float AS quality
    FROM camera_visits v JOIN camera_current_members m ON m.visit_id=v.id
    JOIN camera_observations o ON o.member_id=m.id
    JOIN camera_reviewed_faces f ON f.observation_id=o.id
    WHERE v.camera=%(camera)s AND m.track_id IN (SELECT track_id FROM subjects)
), eligible AS (
    SELECT * FROM decisions d WHERE state='closed' AND (
        outcome='identified' OR (outcome='unmatched' AND useful AND quality>0
        AND NOT EXISTS (SELECT FROM decisions other WHERE other.track_id=d.track_id
            AND (other.outcome='identified' OR other.reason IN
                 ('dismissed','identity_removed','conflicting_views'))))
    )
)
SELECT d.*,media.* FROM eligible d JOIN LATERAL (
"""
    + VISIBLE_MEDIA
    + """
    AND v.id=d.visit_id AND v.revision=d.revision
    AND e.kind IN ('known','unidentified') AND f.id=d.id
    ORDER BY e.start_at,e.id
) media ON true
ORDER BY d.quality DESC,media.start_at,media.evidence_id
"""
)


def _offers(cur, files, camera, visit, clock):
    seen = set()
    for row in cur.execute(
        _CANDIDATES, {"camera": camera, "visit": visit, "now": clock()}
    ):
        key = row["track_id"] if row["outcome"] == "unmatched" else row["decision_id"]
        if key in seen:
            continue
        try:
            files.read(row["evidence_id"], row["size_bytes"], row["digest"])
        except MissingMedia:
            continue
        if row["expires_at"] <= clock():
            continue
        seen.add(key)
        if row["visit_id"] == visit:
            yield row


def _proof(row):
    return sha256(
        row["visit_id"].bytes
        + row["decision_id"].bytes
        + row["revision"].to_bytes(8, "big")
        + row["evidence_id"].bytes
        + row["digest"]
    ).hexdigest()


def offers(feed, root, camera, visit, revision):
    (volume,) = feed.db.execute(
        "SELECT media_volume FROM camera_settings_state"
    ).fetchone()
    with (
        locked_volume(root / volume.hex, shared=True) as files,
        transaction(feed.db) as cur,
    ):
        return [
            {
                "evidence_id": row["evidence_id"],
                "revision": row["review_revision"],
                "proof": _proof(row),
            }
            for row in _offers(cur, files, camera, visit, feed.clock)
            if row["revision"] == revision
        ]


def apply(feed, root, visit, evidence, command: Command):
    digest = sha256(
        visit.bytes + evidence.bytes + command.model_dump_json().encode()
    ).digest()
    (volume,) = feed.db.execute(
        "SELECT media_volume FROM camera_settings_state"
    ).fetchone()
    with (
        locked_volume(root / volume.hex, shared=True) as files,
        transaction(feed.db) as cur,
    ):
        # Follow volume → publication lock order. Serialize with grouping,
        # profile erasure, matcher commits and other reviews on either client.
        cur.execute("SELECT active FROM camera_settings_state FOR UPDATE")
        current = cur.execute(
            "SELECT * FROM camera_visits WHERE id=%s AND camera=%s AND state='closed'",
            (visit, command.camera),
        ).fetchone()
        if not current:
            raise RevisionConflict
        prior = cur.execute(
            """SELECT r.request_hash,r.revision,f.review_revision,m.visit_id
               FROM camera_visit_reviews r JOIN camera_reviewed_faces f ON f.id=r.decision_id
               JOIN camera_observations o ON o.id=f.observation_id
               JOIN camera_current_members m ON m.id=o.member_id WHERE r.request_id=%s""",
            (command.request_id,),
        ).fetchone()
        if prior:
            if (
                prior["request_hash"] != digest
                or prior["visit_id"] != visit
                or prior["revision"] != prior["review_revision"]
            ):
                raise RevisionConflict
        else:
            row = next(
                (
                    item
                    for item in _offers(cur, files, command.camera, visit, feed.clock)
                    if item["evidence_id"] == evidence
                ),
                None,
            )
            if (
                not row
                or row["review_revision"] != command.expected_revision
                or command.evidence_id != _proof(row)
                or command.action
                not in ("dismiss", "correct" if row["person"] else "label")
                or command.person_id
                and (
                    row["person"] == str(command.person_id)
                    or cur.execute(
                        "SELECT 1 FROM camera_erased_profiles WHERE fingerprint=sha256(%s)",
                        (command.person_id.bytes,),
                    ).fetchone()
                )
            ):
                raise RevisionConflict
            cur.execute(
                """INSERT INTO camera_visit_reviews
                   (decision_id,revision,request_id,request_hash,action,person_id)
                   VALUES (%s,%s,%s,%s,%s,%s)""",
                (
                    row["id"],
                    command.expected_revision + 1,
                    command.request_id,
                    digest,
                    command.action,
                    command.person_id,
                ),
            )
            emit_revision(cur, current, "amended", history=True)
    return {
        "id": evidence,
        "request_id": command.request_id,
        "action": command.action,
        "person_id": command.person_id,
        "revision": command.expected_revision + 1,
    }


def erase_profile(cur, person):
    """Under exclusive volume and publication locks. Fence delayed replies too."""
    cur.execute(
        "INSERT INTO camera_erased_profiles VALUES (sha256(%s)) ON CONFLICT DO NOTHING",
        (person.bytes,),
    )
    # Retire all evidence for a currently associated track, including earlier
    # unmatched views, member clips and continuations. Do not follow a route
    # to an independently observed stranger or revive a superseded name.
    cur.execute(
        """CREATE TEMP TABLE forgotten ON COMMIT DROP AS
           SELECT m.id FROM camera_visit_members m JOIN camera_visits v ON v.id=m.visit_id
           WHERE (v.camera,m.track_id) IN (
               SELECT v.camera,m.track_id FROM camera_reviewed_faces f
               JOIN camera_observations o ON o.id=f.observation_id
               JOIN camera_visit_members m ON m.id=o.member_id JOIN camera_visits v ON v.id=m.visit_id
               JOIN camera_visit_faces source ON source.id=f.id
               WHERE f.result->>'person_id'=%s OR (f.result->>'reason'='dismissed'
                   AND (source.result->>'person_id'=%s OR EXISTS (
                       SELECT FROM camera_visit_reviews r WHERE r.decision_id=f.id AND r.person_id=%s
                   ))))""",
        (str(person), str(person), person),
    )
    affected = cur.execute(
        """SELECT * FROM camera_visits WHERE id IN (
               SELECT m.visit_id FROM camera_visit_members m
               JOIN camera_observations o ON o.member_id=m.id
               JOIN camera_visit_faces f ON f.observation_id=o.id
               LEFT JOIN camera_visit_reviews r ON r.decision_id=f.id
               WHERE m.id IN (SELECT id FROM forgotten) OR f.result->>'person_id'=%s OR r.person_id=%s
               UNION SELECT visit_id FROM camera_visit_members WHERE id IN (SELECT id FROM forgotten))""",
        (str(person), person),
    ).fetchall()
    cur.execute("""
        CREATE TEMP TABLE forgotten_faces ON COMMIT DROP AS
            SELECT f.id FROM camera_visit_faces f JOIN camera_observations o ON f.observation_id=o.id
            WHERE o.member_id IN (SELECT id FROM forgotten);
        INSERT INTO camera_evidence_erased(scope,id)
            SELECT 'owner',id FROM forgotten UNION SELECT 'owner',id FROM forgotten_faces
            UNION SELECT 'owner',track_id FROM camera_visit_members
                WHERE id IN (SELECT id FROM forgotten) AND track_id IS NOT NULL
            ON CONFLICT DO NOTHING;
        DELETE FROM camera_visit_reviews WHERE decision_id IN (SELECT id FROM forgotten_faces)
    """)
    cur.execute(
        "UPDATE camera_visit_reviews SET person_id=NULL WHERE person_id=%s", (person,)
    )
    cur.execute(
        """UPDATE camera_visit_faces SET result=jsonb_build_object(
               'outcome','uncertain','reason','identity_removed')
           WHERE id IN (SELECT id FROM forgotten_faces) OR result->>'person_id'=%s""",
        (str(person),),
    )
    for visit in affected:
        emit_revision(cur, visit, "amended", history=True)
