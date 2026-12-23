"""Private visit projections and a transactional, at-least-once revision feed."""

from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Literal, Protocol
from uuid import UUID, uuid4

from psycopg import Connection
from psycopg.pq import TransactionStatus
from psycopg.rows import dict_row
from pydantic import AwareDatetime, Field

from . import visit_media
from .object_paths import PAGE_SIZE
from .routes import visit_links
from .settings import Id, Model, Version
from .settings_store import SettingsStore
from .sound_context import sound_context

TOPIC = "haven/camera/visit"
Change = Literal[
    "opened", "updated", "settling", "closed", "amended", "split", "merged"
]


class Notice(Model, frozen=True):
    schema_version: Version
    event_id: UUID
    visit_id: UUID
    revision: int = Field(gt=0)
    change: Change
    camera: Id
    observed_at: AwareDatetime


class Publisher(Protocol):
    """Return true only after broker acknowledgment, under a bounded timeout."""

    def __call__(
        self, topic: str, payload: bytes, *, qos: int, retain: bool
    ) -> bool: ...


def mqtt_publisher(client) -> Publisher:
    """Adapt a connected Paho client with its network loop running separately."""

    def publish(topic: str, payload: bytes, *, qos: int, retain: bool) -> bool:
        receipt = client.publish(topic, payload, qos=qos, retain=retain)
        if receipt.rc != 0:
            return False
        receipt.wait_for_publish(timeout=2)
        return receipt.is_published()

    return publish


def utcnow():
    return datetime.now(timezone.utc)


@contextmanager
def transaction(db: Connection):
    if not db.autocommit or db.info.transaction_status != TransactionStatus.IDLE:
        raise RuntimeError("dedicated idle autocommit connection required")
    with db.transaction(), db.cursor(row_factory=dict_row) as cur:
        yield cur


_NOTICE = """SELECT o.event_id, o.visit_id, o.revision, o.change, v.camera, o.observed_at
             FROM camera_visit_outbox o JOIN camera_visits v ON v.id=o.visit_id"""


def _report_stage(row, *, fluent, clear):
    """Describe committed objects only. A closed visit can still be amended."""
    enabled = row.pop("two_pass")
    closed = row["state"] == "closed"
    if clear:
        row["report_stage"] = (
            ("mixed" if fluent else "complete") if closed else "improved"
        )
    elif enabled and fluent:
        row["report_stage"] = "first_pass_only" if closed else "preliminary"


# Look up the recorded revision, even after switchback. A dry run alone
# does not distinguish the paired selector from the two-pass worker.
_TWO_PASS = """EXISTS (
    SELECT FROM camera_settings_revisions r WHERE r.revision=v.config_revision
    AND (r.document->'cameras' @> jsonb_build_array(
        jsonb_build_object('id',v.camera,'clear_replay',true))
      OR r.document->'cameras' @> jsonb_build_array(
        jsonb_build_object('id',v.camera,'local_recording',true)))
) AS two_pass"""


# A dashboard edit only replaces the selected writer. Keep a peer's
# pending notices valid while the same run remains active. A CLI publication
# clears setup_base and an edited camera always loses its old run.
_CURRENT = """o.position>(SELECT discarded_through FROM camera_visit_cursor)
    AND (v.origin IS NULL OR EXISTS (
        SELECT 1 FROM camera_visit_streams w WHERE w.camera=v.camera AND w.run_id=v.run_id
    ))
    AND EXISTS (SELECT 1 FROM camera_settings_state s WHERE
    v.config_revision=s.active OR (v.config_revision>=s.setup_base AND EXISTS (
        SELECT 1 FROM camera_visit_streams w WHERE w.camera=v.camera AND w.run_id=v.run_id
    )))"""


class VisitFeed:
    """One connection per worker or request. No listener or automatic dispatch."""

    def __init__(self, db: Connection, *, clock: Callable[[], datetime] = utcnow):
        self.db = db
        self.clock = clock

    def _page(self, after: UUID | None, limit: int, camera: str | None):
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("invalid page size")
        with transaction(self.db) as cur:
            # Validate the checkpoint and read the page on the same side of
            # any concurrent retention transaction.
            cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            position = 0
            floor = 0
            if camera is None:
                floor = cur.execute(
                    "SELECT discarded_through FROM camera_visit_cursor WHERE singleton"
                ).fetchone()["discarded_through"]
            if after is not None:
                row = cur.execute(
                    """SELECT o.position, o.revision, v.camera FROM camera_visit_outbox o
                       JOIN camera_visits v ON v.id=o.visit_id WHERE o.event_id=%s""",
                    (after,),
                ).fetchone()
                if (
                    not row
                    or row["position"] <= floor
                    or (
                        camera is not None
                        and (row["camera"] != camera or row["revision"] != 1)
                    )
                ):
                    raise ValueError("unknown cursor")
                position = row["position"]
            if camera is None:
                rows = cur.execute(
                    _NOTICE + " WHERE o.position > %s ORDER BY o.position LIMIT %s",
                    (max(position, floor), limit + 1),
                ).fetchall()
                for row in rows:
                    row["schema_version"] = 1
            else:
                # First-event position is stable across amendments and clock skew.
                rows = cur.execute(
                    """SELECT o.event_id, v.id AS visit_id, v.revision, v.camera, v.state,
                              v.started_at, v.last_at, v.end_reason
                       FROM camera_visit_outbox o JOIN camera_visits v ON v.id=o.visit_id
                       WHERE v.camera=%s AND o.revision=1 AND (%s=0 OR o.position < %s)
                       AND v.end_reason IS DISTINCT FROM 'merged'
                       ORDER BY o.position DESC LIMIT %s""",
                    (camera, position, position, limit + 1),
                ).fetchall()
        cursor = rows[limit - 1]["event_id"] if len(rows) > limit else None
        if camera is not None:
            for row in rows:
                del row["event_id"]
        return {"schema_version": 1, "items": rows[:limit], "next": cursor}

    def changes(self, after: UUID | None = None, limit: int = 50):
        """Retained changes, including history-only and superseded revisions."""
        return self._page(after, limit, None)

    def visits(self, camera: str, after: UUID | None = None, limit: int = 50):
        return self._page(after, limit, camera)

    def paths(
        self, camera: str, visit_id: UUID, revision: int, after: UUID | None = None
    ):
        """Read a single revision. An empty page is valid for pre-path history."""
        with transaction(self.db) as cur:
            cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            if not cur.execute(
                "SELECT 1 FROM camera_visits WHERE id=%s AND camera=%s AND revision=%s",
                (visit_id, camera, revision),
            ).fetchone():
                return None
            rows = cur.execute(
                """SELECT m.id AS member_id,p.anchor_id,p.simplified,p.points
                   FROM camera_current_members m JOIN camera_member_paths p ON p.member_id=m.id
                   JOIN camera_observations o ON o.id=p.anchor_id AND o.member_id=m.id
                   WHERE m.visit_id=%s AND o.camera=%s AND o.kind='object'
                     AND (%s::uuid IS NULL OR m.id>=%s)
                     AND NOT EXISTS (SELECT FROM camera_evidence_erased d
                         WHERE d.scope='owner' AND d.id IN (m.id,m.visit_id,m.track_id))
                   ORDER BY m.id LIMIT %s""",
                (
                    visit_id,
                    camera,
                    after,
                    after,
                    PAGE_SIZE + 1 + int(after is not None),
                ),
            ).fetchall()
        if after and (not rows or rows.pop(0)["member_id"] != after):
            return None
        return {
            "schema_version": 1,
            "camera": camera,
            "visit_id": visit_id,
            "revision": revision,
            "items": rows[:PAGE_SIZE],
            "next": rows[PAGE_SIZE - 1]["member_id"] if len(rows) > PAGE_SIZE else None,
        }

    def cameras(self):
        """History can outlive an active camera. Never include settings or bindings."""
        with transaction(self.db) as cur:
            rows = cur.execute(
                """SELECT DISTINCT camera FROM camera_visits
                   UNION SELECT c->>'id' AS camera FROM camera_settings_state s
                   JOIN camera_settings_revisions r ON r.revision=s.active,
                   jsonb_array_elements(r.document->'cameras') c ORDER BY camera"""
            )
            return {"schema_version": 1, "cameras": [r["camera"] for r in rows]}

    def recap(self, camera, since, until, *, sound: bool, clips: bool):
        """A bounded observation window. Never join identity or face data."""
        if not timedelta(0) < until - since <= timedelta(days=1):
            raise ValueError("invalid recap window")
        with transaction(self.db) as cur:
            # Limit after visibility checks. The extra row signals a partial
            # recap. A candidate clip still needs a fresh evidence read.
            rows = cur.execute(
                """SELECT v.camera, v.id AS visit_id, v.run_id, v.config_revision,
                          o.epoch, o.id, o.member_id, o.observed_at, o.kind, o.label,
                          o.score, o.animal_type,
                          (%(clips)s AND o.kind='object' AND o.label='animal' AND EXISTS (
                              SELECT FROM camera_evidence e
                              WHERE e.camera=v.camera AND e.kind='clip'
                                AND NOT EXISTS (SELECT FROM camera_recordings r WHERE r.id=e.id)
                                AND e.revision=v.config_revision AND e.epoch=o.epoch
                                AND e.track_id=m.track_id AND e.owners=ARRAY[m.id]
                                AND e.start_at<=o.observed_at AND o.observed_at<e.end_at
                                AND e.state='ready' AND NOT e.blocked AND e.expires_at>%(now)s
                                AND NOT EXISTS (SELECT FROM camera_evidence_erased d
                                    WHERE (d.scope='owner' AND d.id=m.id)
                                       OR (d.scope='evidence' AND d.id=e.id))
                          )) AS preview
                   FROM camera_observations o JOIN camera_current_members m ON m.id=o.member_id
                   JOIN camera_visits v ON v.id=m.visit_id AND v.camera=o.camera
                   WHERE o.camera=%(camera)s AND o.observed_at>=%(since)s AND o.observed_at<%(until)s
                     AND (o.kind<>'sound' OR %(sound)s) AND o.ha_state IS DISTINCT FROM 'off'
                     AND (o.validity='current' OR (o.kind='gap' AND EXISTS (
                        SELECT FROM camera_current_members peer
                        JOIN camera_observations a ON a.member_id=peer.id
                        WHERE peer.visit_id=v.id AND a.camera=v.camera AND a.kind<>'gap'
                          AND (a.kind<>'sound' OR %(sound)s))))
                   ORDER BY o.observed_at DESC,o.id LIMIT 4097""",
                {
                    "camera": camera,
                    "since": since,
                    "until": until,
                    "sound": sound,
                    "clips": clips,
                    "now": self.clock(),
                },
            ).fetchall()
        partial = len(rows) > 4096
        if partial:
            # Older windows exclude the last returned instant. Leave a whole
            # simultaneous batch for the next request when it straddles the cap.
            cutoff = rows[-1]["observed_at"]
            rows = [r for r in rows if r["observed_at"] > cutoff]
            if not rows:
                raise ValueError("too many simultaneous observations")
        return {
            "schema_version": 1,
            "camera": camera,
            "sound": sound,
            "clips": clips,
            "since": since,
            "until": until,
            "partial": partial,
            "items": rows,
        }

    def activity(
        self,
        camera: str,
        sound: bool,
        after: UUID | None = None,
        limit: int = 50,
        *,
        since=None,
        until=None,
        label=None,
        zone=None,
        direction=None,
        person_id=None,
        outcome=None,
    ):
        """Filter before paging. A hidden sound cannot add a row or extend its times."""
        if type(sound) is not bool or type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("invalid activity filters")
        if since and until and since >= until:
            raise ValueError("invalid activity interval")
        with transaction(self.db) as cur:
            cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            position = 0
            if after:
                row = cur.execute(
                    """SELECT n.position FROM camera_visit_outbox n
                       JOIN camera_visits v ON v.id=n.visit_id
                       WHERE n.event_id=%s AND n.revision=1 AND v.camera=%s""",
                    (after, camera),
                ).fetchone()
                if not row:
                    raise ValueError("unknown cursor")
                position = row["position"]
            # Match whole visits. Keep the other visible labels and the full
            # interval, even if just one observation met the search criteria.
            # Clear padding never moves a visit in time. Recompute visible
            # bounds from source activity until an owner regroups the visit.
            rows = cur.execute(
                f"""SELECT n.event_id, v.id AS visit_id, v.camera, v.revision,
                          {_TWO_PASS}, visible.refined, visible.fluent,
                          v.state, v.end_reason, visible.labels,
                          coalesce(source.started_at, visible.started_at) AS started_at,
                          coalesce(source.last_at, visible.last_at) AS last_at
                   FROM camera_visit_outbox n JOIN camera_visits v ON v.id=n.visit_id
                   CROSS JOIN LATERAL (
                       SELECT min(o.observed_at) AS started_at, max(o.observed_at) AS last_at,
                              bool_or(o.kind='object' AND o.source='clear') AS refined,
                              bool_or(o.kind='object' AND o.source='tracker') AS fluent,
                              array_agg(DISTINCT o.label ORDER BY o.label) AS labels
                       FROM camera_current_members m JOIN camera_observations o ON o.member_id=m.id
                       LEFT JOIN camera_reviewed_faces f ON f.observation_id=o.id
                       WHERE m.visit_id=v.id AND (o.kind<>'sound' OR %(sound)s)
                       HAVING bool_and(o.camera=v.camera) AND bool_or(o.kind<>'gap')
                         AND (%(label)s::text IS NULL OR bool_or(o.label=%(label)s))
                         AND (%(zone)s::text IS NULL OR bool_or(o.spatial @>
                              jsonb_build_array(jsonb_build_object('zone',%(zone)s::text))))
                         AND (%(direction)s::text IS NULL OR bool_or(o.spatial @>
                              jsonb_build_array(jsonb_build_object('direction',%(direction)s::text))))
                         AND bool_or((%(person)s::text IS NULL OR f.result->>'person_id'=%(person)s)
                             AND (%(outcome)s::text IS NULL OR f.result->>'outcome'=%(outcome)s))
                   ) visible
                   CROSS JOIN LATERAL (
                       SELECT min(o.observed_at) AS started_at, max(o.observed_at) AS last_at
                       FROM camera_visit_members m JOIN camera_observations o ON o.member_id=m.id
                       WHERE visible.refined AND m.visit_id=v.id
                         AND NOT (o.kind='object' AND o.source='clear')
                         AND (o.kind<>'sound' OR %(sound)s)
                         AND NOT EXISTS (SELECT FROM camera_visit_moves
                                         WHERE from_id=v.id OR to_id=v.id)
                   ) source
                   WHERE n.revision=1 AND v.camera=%(camera)s
                     AND (%(since)s::timestamptz IS NULL OR
                          coalesce(source.started_at,visible.started_at)>=%(since)s)
                     AND (%(until)s::timestamptz IS NULL OR
                          coalesce(source.started_at,visible.started_at)<%(until)s)
                     AND (%(position)s=0 OR n.position<%(position)s)
                   ORDER BY n.position DESC LIMIT %(count)s""",
                {
                    "sound": sound,
                    "camera": camera,
                    "position": position,
                    "count": limit + 1,
                    "since": since,
                    "until": until,
                    "label": label,
                    "zone": zone,
                    "direction": direction,
                    "person": str(person_id) if person_id else None,
                    "outcome": outcome,
                },
            ).fetchall()
        cursor = rows[limit - 1]["event_id"] if len(rows) > limit else None
        for row in rows:
            del row["event_id"]
            _report_stage(row, fluent=row.pop("fluent"), clear=row.pop("refined"))
        return {
            "schema_version": 1,
            "sound": sound,
            "filtered": any((since, until, label, zone, direction, person_id, outcome)),
            "items": rows[:limit],
            "next": cursor,
        }

    def detail(self, visit_id: UUID, *, notice: Notice | None = None):
        with transaction(self.db) as cur:
            # One coherent revision across the projection, even on a read-only
            # connection. A shared row lock would require write privileges.
            cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            visit = cur.execute(
                f"""SELECT id AS visit_id, revision, camera, epoch, config_revision, state, run_id, origin,
                          started_at, last_at, end_reason, previous_id, {_TWO_PASS}
                   FROM camera_visits v WHERE id=%s""",
                (visit_id,),
            ).fetchone()
            if not visit:
                return None
            origin = visit.pop("origin")
            if origin:
                for field in ("mode", "producer", "delivery_authorized"):
                    visit[field] = origin[field]
            else:
                del visit["run_id"]
            current = cur.execute(
                _NOTICE
                + """ WHERE o.visit_id=%s AND o.revision=v.revision
                      AND o.status IN ('pending','sent') AND o.expires_at>%s
                      AND """
                + _CURRENT,
                (visit_id, self.clock()),
            ).fetchone()
            if current:
                current["schema_version"] = 1
            if notice is not None and (not current or Notice(**current) != notice):
                return None
            visit["notice"] = current
            visit["schema_version"] = 1
            visit["members"] = cur.execute(
                """SELECT id AS member_id, track_id, state, end_reason
                   FROM camera_current_members WHERE visit_id=%s ORDER BY id""",
                (visit_id,),
            ).fetchall()
            visit["observations"] = cur.execute(
                """SELECT o.id, o.schema_version, o.member_id, o.camera, o.epoch,
                          o.source, o.source_event_id, o.observed_at, o.received_at,
                          o.kind, o.label, o.ha_state, o.score, o.producer, o.validity, o.box,
                          o.overlap, o.sequence, o.segment, o.timing, o.sound_group_id, o.spatial,
                          f.id AS decision_id, f.model_revision, f.gallery_revision,
                          f.main_timing, f.crop, f.result AS decision
                   FROM camera_observations o JOIN camera_current_members m ON m.id=o.member_id
                   LEFT JOIN camera_reviewed_faces f ON f.observation_id=o.id
                   WHERE m.visit_id=%s ORDER BY o.observed_at,o.sequence,o.id""",
                (visit_id,),
            ).fetchall()
            visit["sound_context"] = []
            crossings = [
                o["id"]
                for o in visit["observations"]
                if any(f["kind"] == "crossing" for f in o["spatial"])
            ]
            visit["links"] = (
                visit_links(cur, visit["config_revision"], crossings)
                if crossings
                else []
            )
            if any(o["kind"] == "sound" for o in visit["observations"]):
                settings = SettingsStore(self.db).read(visit["config_revision"])
                camera = next(c for c in settings.cameras if c.id == visit["camera"])
                visit["sound_context"] = sound_context(visit["observations"], camera)
            visit["face_evidence"], visit["clips"] = visit_media.references(
                cur, visit, self.clock()
            )
            visit["moves"] = cur.execute(
                """SELECT member_id, from_id, to_id, moved_at FROM camera_visit_moves
                   WHERE from_id=%s OR to_id=%s ORDER BY position DESC LIMIT 100""",
                (visit_id, visit_id),
            ).fetchall()
            if visit["state"] == "closed" and (
                recording := visit_media.recording(
                    cur, visit["camera"], visit_id, visit["revision"], self.clock()
                )
            ):
                visit["recording"] = visit_media.reference(recording)
            sources = {
                o["source"] for o in visit["observations"] if o["kind"] == "object"
            }
            _report_stage(visit, fluent="tracker" in sources, clear="clear" in sources)
            if "clear" in sources and not visit["moves"]:
                # Match activity's original clock without disclosing a hidden
                # sound. The agent adds back only signals visible to its reader.
                bounds = cur.execute(
                    """SELECT min(o.observed_at) AS first, max(o.observed_at) AS last
                       FROM camera_visit_members m JOIN camera_observations o ON o.member_id=m.id
                       WHERE m.visit_id=%s AND o.kind='object' AND o.source<>'clear'""",
                    (visit_id,),
                ).fetchone()
                if bounds["first"] is not None:
                    visit["object_bounds"] = bounds
            return visit

    def resolve(self, payload: bytes):
        """Treat MQTT as an untrusted hint. Consumers also checkpoint event IDs."""
        if not isinstance(payload, bytes) or len(payload) > 1024:
            return None
        try:
            notice = Notice.model_validate_json(payload)
        except ValueError:
            return None
        return self.detail(notice.visit_id, notice=notice)

    def publish_one(self, publish: Publisher) -> bool:
        """Claim briefly. Never hold the database lock during broker I/O."""
        with transaction(self.db) as cur:
            now = self.clock()
            cur.execute(
                """UPDATE camera_visit_outbox SET status='expired'
                   WHERE status='pending' AND expires_at<=%s""",
                (now,),
            )
            row = cur.execute(
                _NOTICE
                + """ WHERE o.status='pending' AND o.revision=v.revision
                              AND """
                + _CURRENT
                + """ AND (o.retry_at IS NULL OR o.retry_at<=%s)
                              ORDER BY o.position LIMIT 1 FOR UPDATE OF o SKIP LOCKED""",
                (now,),
            ).fetchone()
            if not row:
                return False
            notice = Notice(schema_version=1, **row)
            claim = uuid4()
            cur.execute(
                """UPDATE camera_visit_outbox SET claim=%s, attempts=attempts+1, retry_at=%s
                   WHERE event_id=%s""",
                (claim, now + timedelta(seconds=5), notice.event_id),
            )
        payload = notice.model_dump_json().encode()
        # A lost ACK or process death leaves the same event ID for the next attempt.
        if publish(TOPIC, payload, qos=1, retain=False) is not True:
            raise OSError("visit notice not acknowledged")
        with transaction(self.db) as cur:
            cur.execute(
                """UPDATE camera_visit_outbox SET status='sent'
                   WHERE event_id=%s AND claim=%s AND status='pending'""",
                (notice.event_id, claim),
            )
        return True
