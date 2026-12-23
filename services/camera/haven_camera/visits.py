"""Single-camera activity. Only source observations advance a visit's clock."""

from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime, timedelta
from uuid import UUID, uuid4

from psycopg import Connection
from psycopg.types.json import Jsonb
from pydantic import Field, TypeAdapter, model_validator

from .domain import Signal
from .object_paths import ObjectPath
from .routes import visit_links
from .scenario import HA_CLASSES, SOUNDS
from .settings import Id, Inventory, Model, Unit, resolve
from .settings_store import RevisionConflict, SettingsStore
from .sound_context import SoundStamp
from .video import Timestamp
from .visit_feed import Change, transaction, utcnow

MAX_OBSERVATIONS = 512
HISTORY = ("amended", "split", "merged")


class VisitPolicy(Model, frozen=True):
    settle_s: int = Field(2, ge=1, le=60)
    quiet_s: int = Field(8, ge=2, le=300)
    maximum_s: int = Field(300, ge=3, le=3600)
    reorder_s: int = Field(2, ge=1, le=30)
    fallback_ms: int = Field(250, ge=0, le=1000)
    notice_s: int = Field(30, ge=1, le=300)

    @model_validator(mode="after")
    def ordered(self):
        if (
            not self.settle_s < self.quiet_s <= self.maximum_s
            or self.reorder_s >= self.quiet_s
        ):
            raise ValueError("invalid visit intervals")
        return self


DEFAULT_POLICY = VisitPolicy()


def valid_edge(label, state):
    if label == "contact":
        return state in ("on", "off")
    if label == "doorbell":
        return state == "ring"
    return label in HA_CLASSES and state == "on"


def identifier(value):
    return TypeAdapter(Id).validate_python(value, strict=True)


def revision_label(value: str):
    if (
        not isinstance(value, str)
        or not 1 <= len(value) <= 128
        or not value.isprintable()
    ):
        raise ValueError("invalid revision or event key")
    return value


def emit_revision(
    cur,
    visit,
    change: Change,
    *,
    history=False,
    notice_s=0,
    clock=utcnow,
    next_id=uuid4,
):
    """Persist the projection and exactly one outgoing row in the same commit."""
    visit["revision"] += 1
    cur.execute(
        """UPDATE camera_visits SET revision=%(revision)s, started_at=%(started_at)s,
                  last_at=%(last_at)s, state=%(state)s, end_reason=%(end_reason)s
           WHERE id=%(id)s""",
        visit,
    )
    cur.execute(
        """UPDATE camera_visit_outbox SET status='superseded'
           WHERE visit_id=%s AND status='pending'""",
        (visit["id"],),
    )
    expires = visit["last_at"] + timedelta(seconds=notice_s)
    status = "history" if history or change in HISTORY else "pending"
    if status == "pending" and expires <= clock():
        status = "expired"
    cur.execute(
        """WITH next AS (
               UPDATE camera_visit_cursor SET position=position+1 WHERE singleton
               RETURNING position
           )
           INSERT INTO camera_visit_outbox
           (position,event_id,visit_id,revision,change,observed_at,expires_at,status)
           VALUES ((SELECT position FROM next),%s,%s,%s,%s,%s,%s,%s)""",
        (
            next_id(),
            visit["id"],
            visit["revision"],
            change,
            visit["last_at"],
            expires,
            status,
        ),
    )
    return visit["id"]


class VisitStore:
    """One synchronous worker per camera, outside the capture loop."""

    def __init__(
        self,
        db: Connection,
        camera: str,
        revision: int,
        *,
        inventory: Inventory | None = None,
        pilot=None,
        policy: VisitPolicy = DEFAULT_POLICY,
        clock: Callable[[], datetime] = utcnow,
        next_id: Callable[[], UUID] = uuid4,
    ):
        self.db, self.camera, self.revision = db, identifier(camera), revision
        self.policy, self.clock, self.next_id = policy, clock, next_id
        settings = SettingsStore(db).read(revision)
        config = next(
            (c for c in settings.cameras if c.id == camera and c.enabled), None
        )
        if not config:
            raise ValueError("camera unavailable")
        self._rtsp = config.source.adapter == "rtsp"
        self.mode = settings.mode
        self.clear_replay = config.clear_replay
        self.history_only = config.history_only
        self.pilot = pilot
        self.origin = None
        if settings.mode == "production":
            if not pilot or settings.owner != "pilot" or inventory is None:
                raise RevisionConflict("exclusive pilot required")
            pilot.check(camera, revision, pilot.run_id)
            self.origin = {
                "mode": settings.mode,
                "producer": config.source.adapter,
                "delivery_authorized": settings.delivery == "agent",
            }
        elif pilot:
            raise RevisionConflict("unexpected pilot")
        self.face_config = None
        self.media_config = None
        self.audio_config = None
        self.spatial_config = None
        self.path_config = None
        self.object_paths: dict[UUID, ObjectPath] = {}
        media = config.media.save_clips or config.media.save_stills
        if inventory or pilot or config.spatial or config.recognition.enabled:
            # A draft alone omits the operator's masks. Bind the same host
            # policy that was checked at publication before evaluating geometry.
            if inventory is None:
                raise ValueError("analysis requires the published inventory")
            host = inventory.model_copy(deep=True)
            row = db.execute(
                "SELECT active, media_inventory FROM camera_settings_state WHERE singleton"
            ).fetchone()
            if row != (revision, host.media_revision):
                raise RevisionConflict("reload camera settings")
            self.media_revision = host.media_revision
            resolved = resolve(settings, host)[camera]
            if resolved.binding.video:
                self.path_config = resolved
                self.path_mask_revision = resolved.mask_revision
            if config.spatial:
                self.spatial_config = resolved
            if config.recognition.enabled:
                self.face_config = resolved
            if media:
                self.media_config = resolved
            if pilot and config.audio.enabled:
                self.audio_config = resolved
        self.rules = [r for r in settings.rules if r.camera == camera]
        self.routes = [
            r
            for r in settings.routes
            if camera in (r.departure.camera, r.arrival.camera)
            and config.source.adapter != "legacy"
        ]
        self.sounds = set(config.audio.classes) if config.audio.enabled else set()
        self.microphone = config.audio.microphone
        self.run_id = None

    @contextmanager
    def _write(self, *, startup=False, peer_visit=None, db=None):
        # Camera-local serialization. A settings publication fences all writers.
        with transaction(self.db if db is None else db) as cur:
            state = cur.execute(
                "SELECT active FROM camera_settings_state WHERE singleton FOR SHARE"
            ).fetchone()
            if state["active"] != self.revision:
                raise RevisionConflict("reload visit settings")
            if self.pilot:
                self.pilot.check(
                    self.camera,
                    self.revision,
                    self.pilot.run_id if startup else self.run_id,
                )
            if peer_visit is not None:
                # Lock both camera writers in one order, including for edits
                # going the other way. Readers do not take these locks.
                writers = cur.execute(
                    """SELECT camera,run_id FROM camera_visit_streams WHERE camera=%s
                       OR camera=(SELECT camera FROM camera_visits WHERE id=%s)
                       ORDER BY camera FOR UPDATE""",
                    (self.camera, peer_visit),
                ).fetchall()
                if len(writers) != 2 or not any(
                    w["camera"] == self.camera and w["run_id"] == self.run_id
                    for w in writers
                ):
                    raise RevisionConflict("inactive visit writer or missing peer")
            elif not startup:
                stream = cur.execute(
                    "SELECT run_id FROM camera_visit_streams WHERE camera=%s FOR UPDATE",
                    (self.camera,),
                ).fetchone()
                if not stream or stream["run_id"] != self.run_id:
                    raise RevisionConflict("inactive visit writer")
            yield cur
            if self.pilot:
                self.pilot.check(self.camera, self.revision, self.run_id)

    def recover(self, *, session_id: UUID | None = None):
        """Call once on supervisor startup, before accepting any fresh observations."""
        with self._write(startup=True) as cur:
            self.recover_locked(cur, session_id)

    def recover_locked(self, cur, session_id):
        """Start a writer under the settings row lock, also during a live swap."""
        if self.pilot:
            if self.run_id:
                raise RevisionConflict("pilot already recovered")
            self.pilot.check(self.camera, self.revision, self.pilot.run_id)
        run_id = self.pilot.run_id if self.pilot else self.next_id()
        cur.execute(
            """INSERT INTO camera_visit_streams (camera,run_id) VALUES (%s,%s)
               ON CONFLICT (camera) DO UPDATE SET run_id=excluded.run_id, epoch=0""",
            (self.camera, run_id),
        )
        if visit := self._live(cur):
            self._close(cur, visit, "restart")
        self.run_id = run_id
        # Only writers started together share a monotonic time base.
        self.session_id = session_id or run_id

    @staticmethod
    def retire(db, camera, revision):
        """Close interrupted history even when a paused/legacy owner has no writer."""
        with transaction(db) as cur:
            if (
                cur.execute(
                    "SELECT active FROM camera_settings_state FOR SHARE"
                ).fetchone()["active"]
                != revision
            ):
                raise RevisionConflict("inactive revision")
            cur.execute("DELETE FROM camera_visit_streams WHERE camera=%s", (camera,))
            visit = cur.execute(
                "SELECT * FROM camera_visits WHERE camera=%s AND state<>'closed' FOR UPDATE",
                (camera,),
            ).fetchone()
            if visit:
                VisitStore._end_members(cur, visit, "restart")
                emit_revision(cur, visit, "closed", history=True)

    def _live(self, cur):
        return cur.execute(
            "SELECT * FROM camera_visits WHERE camera=%s AND state<>'closed'",
            (self.camera,),
        ).fetchone()

    def _emit(self, cur, visit, change: Change, *, history=False, paths=None):
        # A tick, signal or reset can close a visit between tracker heartbeats.
        # Only flush a tail belonging to the current writer, never on recovery.
        if change not in HISTORY and visit["end_reason"] != "restart":
            for path in (self.object_paths if paths is None else paths).values():
                if path.dirty:
                    path.save(cur, visit["id"], self.path_mask_revision)
        return emit_revision(
            cur,
            visit,
            change,
            history=history or self.history_only,
            notice_s=self.policy.notice_s,
            clock=self.clock,
            next_id=self.next_id,
        )

    @staticmethod
    def _end_members(cur, visit, reason):
        cur.execute(
            """UPDATE camera_visit_members SET state='ended',end_reason=%s
               WHERE visit_id=%s AND track_id IS NOT NULL AND state<>'ended'""",
            (reason, visit["id"]),
        )
        visit.update(state="closed", end_reason=reason)

    def _close(self, cur, visit, reason):
        self._end_members(cur, visit, reason)
        self._emit(cur, visit, "closed", history=reason in ("restart", "reset"))

    def _advance(self, cur, now):
        visit = self._live(cur)
        if not visit:
            return None
        quiet = (now - visit["last_at"]).total_seconds()
        age = (now - visit["started_at"]).total_seconds()
        if quiet >= self.policy.quiet_s or age >= self.policy.maximum_s:
            self._close(
                cur, visit, "quiet" if quiet >= self.policy.quiet_s else "limit"
            )
            return None
        if quiet >= self.policy.settle_s and visit["state"] == "active":
            visit["state"] = "settling"
            self._emit(cur, visit, "settling")
        return visit

    def tick(self, *, preview_epoch: int | None = None):
        with self._write() as cur:
            # A silent reader may never deliver another frame. Fence the old
            # visit as soon as the watchdog advances the preview epoch.
            if self._rtsp and preview_epoch is not None:
                self._epoch(cur, preview_epoch)
            live = self._advance(cur, self.clock())
            return live["id"] if live else None

    def finish_replay(self):
        """A finite input ended. Close as history without assuming a departure."""
        if self.mode != "replay":
            raise ValueError("expected a replay writer")
        with self._write() as cur:
            if visit := self._live(cur):
                self._close(cur, visit, "reset")

    def _epoch(self, cur, epoch, *, observed_at=None):
        row = cur.execute(
            """SELECT epoch,erased_through FROM camera_visit_streams
               LEFT JOIN camera_visit_erased USING(camera) WHERE camera=%s""",
            (self.camera,),
        ).fetchone()
        if (
            observed_at
            and row["erased_through"]
            and observed_at <= row["erased_through"]
        ):
            return False
        old = row["epoch"]
        if epoch > old:
            if visit := self._live(cur):
                if self._rtsp:
                    # This can also be the first HA edge or frame after a
                    # reconnect. Only the epoch transition writes the marker.
                    self._gap(cur, visit)
                self._close(cur, visit, "reset")
            cur.execute(
                "UPDATE camera_visit_streams SET epoch=%s WHERE camera=%s",
                (epoch, self.camera),
            )
        return epoch >= old

    def _gap(self, cur, visit, frame: Timestamp | None = None):
        """Only a failed scan has a frame. A reader reset has a detection time."""
        if self._size(cur, visit["id"]) >= MAX_OBSERVATIONS:
            return False
        source = "tracker" if frame else "reader"
        observed = frame.observed_at if frame else self.clock()
        cur.execute(
            """INSERT INTO camera_observations
               (id,member_id,camera,epoch,source,observed_at,received_at,
                kind,label,producer,validity,sequence,timing)
               VALUES (%s,%s,%s,%s,%s,%s,%s,'gap','coverage',%s,'gap',%s,%s)""",
            (
                self.next_id(),
                self._member(cur, visit),
                self.camera,
                visit["epoch"],
                source,
                observed,
                frame.received_at if frame else observed,
                Jsonb({"revision": f"{source}/v1"}),
                frame.sequence if frame else None,
                Jsonb(frame.timing()) if frame else None,
            ),
        )
        return True

    def _new(self, cur, epoch, at, *, previous=None, reason=None):
        return cur.execute(
            """INSERT INTO camera_visits
               (id,camera,run_id,epoch,config_revision,state,started_at,last_at,previous_id,end_reason,origin)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING *""",
            (
                self.next_id(),
                self.camera,
                self.run_id,
                epoch,
                self.revision,
                "closed" if reason else "active",
                at,
                at,
                previous,
                reason,
                Jsonb(self.origin) if self.origin else None,
            ),
        ).fetchone()

    @staticmethod
    def _size(cur, visit_id):
        return cur.execute(
            """SELECT count(*) AS n FROM camera_observations o JOIN camera_current_members m
               ON m.id=o.member_id WHERE m.visit_id=%s""",
            (visit_id,),
        ).fetchone()["n"]

    def _admit(self, cur, epoch, at, count):
        """Group recent activity locally. Late facts never reopen or extend a deadline."""
        now = self.clock()
        live = self._advance(cur, now)
        late = now - at > timedelta(seconds=self.policy.reorder_s)
        if late or not self._epoch(cur, epoch):
            visit = cur.execute(
                """SELECT * FROM camera_visits WHERE camera=%s AND run_id=%s AND epoch=%s
                   AND started_at<=%s AND last_at>=%s AND end_reason IS DISTINCT FROM 'merged'
                   ORDER BY started_at DESC LIMIT 2""",
                (self.camera, self.run_id, epoch, at, at),
            ).fetchall()
            if (
                len(visit) == 1
                and self._size(cur, visit[0]["id"]) + count <= MAX_OBSERVATIONS
            ):
                return visit[0], "amended"
            return self._new(cur, epoch, at, reason="late"), "amended"

        if live and live["epoch"] != epoch:
            live = None
        return self._activity(cur, live, epoch, at, count)

    def _activity(self, cur, visit, epoch, at, count):
        if visit and (
            self._size(cur, visit["id"]) + count > MAX_OBSERVATIONS
            or visit["last_at"] - at > timedelta(seconds=self.policy.maximum_s)
        ):
            self._close(cur, visit, "limit")
            visit = None
        if not visit:
            # A periodic tick may have closed the prior segment before this call.
            previous = cur.execute(
                """SELECT id,end_reason,last_at FROM camera_visits
                   WHERE camera=%s AND run_id=%s AND epoch=%s AND end_reason<>'late'
                   ORDER BY last_at DESC LIMIT 1""",
                (self.camera, self.run_id, epoch),
            ).fetchone()
            parent = None
            if (
                previous
                and previous["end_reason"] == "limit"
                and (at - previous["last_at"] < timedelta(seconds=self.policy.quiet_s))
            ):
                parent = previous["id"]
            return self._new(cur, epoch, at, previous=parent), "opened"

        visit["started_at"] = min(at, visit["started_at"])
        if at > visit["last_at"]:
            visit.update(last_at=at, state="active")
        return visit, "updated"

    def _member(self, cur, visit):
        key = self.next_id()
        cur.execute(
            "INSERT INTO camera_visit_members (id,visit_id) VALUES (%s,%s)",
            (key, visit["id"]),
        )
        return key

    def signal(
        self,
        epoch: int,
        signal: Signal,
        observed_at: datetime,
        *,
        source: str,
        producer: str,
        received_at: datetime | None = None,
        sound_stamp: SoundStamp | None = None,
    ) -> UUID | None:
        """One HA binding or opted-in sound classifier. No free-form payloads."""
        if type(epoch) is not int or not 1 <= epoch < 2**63:
            raise ValueError("invalid epoch")
        identifier(source)
        revision_label(producer)
        if sound_stamp is not None and (
            type(sound_stamp) is not SoundStamp or signal.kind != "sound"
        ):
            raise ValueError("invalid sound timing")
        if self.pilot and (
            not self.audio_config
            or not sound_stamp
            or sound_stamp.shared_playback
            or signal.source_event_id is not None
            or producer
            != ("level/v1" if signal.label == "loud_change" else "yamnet/v1")
        ):
            raise ValueError("expected private pilot sound")
        if signal.kind == "sound":
            if (
                signal.label not in SOUNDS
                or signal.label not in self.sounds
                or signal.score is None
                or (self.microphone is not None and source != self.microphone)
            ):
                raise ValueError("sound unavailable")
        elif signal.kind != "ha" or signal.label not in HA_CLASSES:
            raise ValueError("unsupported signal")
        if signal.ha_state is not None and (
            signal.kind != "ha" or not valid_edge(signal.label, signal.ha_state)
        ):
            raise ValueError("invalid HA transition")
        if signal.score is not None:
            TypeAdapter(Unit).validate_python(signal.score, strict=True)
        key = signal.source_event_id
        if key is not None:
            revision_label(key)
        received_at = received_at or self.clock()
        if (
            received_at.tzinfo is None
            or received_at > self.clock()
            or observed_at.tzinfo is None
            or observed_at > received_at
        ):
            raise ValueError("invalid arrival")
        source = f"{signal.kind}/{source}"
        with self._write() as cur:
            # A stable upstream key survives restarts. Without one, compare
            # source times within a small window, never collapse two classes.
            window = timedelta(milliseconds=self.policy.fallback_ms)
            match = cur.execute(
                """SELECT m.visit_id FROM camera_observations o
                   JOIN camera_visit_members m ON m.id=o.member_id
                   WHERE o.camera=%s AND o.source=%s AND
                     (o.source_event_id=%s OR
                      (%s::text IS NULL AND o.source_event_id IS NULL AND o.epoch=%s
                       AND o.label=%s AND o.observed_at BETWEEN %s AND %s))
                   LIMIT 1""",
                (
                    self.camera,
                    source,
                    key,
                    key,
                    epoch,
                    signal.label,
                    observed_at - window,
                    observed_at + window,
                ),
            ).fetchone()
            if match:
                return match["visit_id"]
            # A delayed edge must not recreate a purged observation after
            # its opaque deduplication key has left the catalog.
            if (
                cur.execute(
                    """SELECT 1 FROM camera_visit_erased WHERE camera=%s
                   AND erased_through >= %s""",
                    (self.camera, observed_at),
                ).fetchone()
                is not None
            ):
                return None
            visit, change = self._admit(cur, epoch, observed_at, 1)
            member = self._member(cur, visit)
            cur.execute(
                """INSERT INTO camera_observations
                   (id,member_id,camera,epoch,source,source_event_id,observed_at,received_at,
                    kind,label,ha_state,score,producer,validity,timing,sound_group_id)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                (
                    self.next_id(),
                    member,
                    self.camera,
                    epoch,
                    source,
                    key,
                    observed_at,
                    received_at,
                    signal.kind,
                    signal.label,
                    signal.ha_state,
                    signal.score,
                    Jsonb({"revision": producer}),
                    "late" if change == "amended" else "current",
                    Jsonb(sound_stamp.timing()) if sound_stamp else None,
                    sound_stamp.group_id if sound_stamp else None,
                ),
            )
            return self._emit(cur, visit, change)

    def set_link(
        self,
        departure_id: UUID,
        arrival_id: UUID,
        *,
        source: UUID,
        expected: int,
        target: UUID,
        target_revision: int,
        enabled: bool,
    ) -> None:
        """Dismiss or restore a current suggestion without moving any member."""
        if type(enabled) is not bool:
            raise ValueError("expected a boolean")
        with self._write(peer_visit=target) as cur:
            visits = {
                v["id"]: v
                for v in cur.execute(
                    "SELECT * FROM camera_visits WHERE id IN (%s,%s) AND state='closed'",
                    (source, target),
                )
            }
            if (
                len(visits) != 2
                or visits[source]["camera"] != self.camera
                or visits[source]["revision"] != expected
                or visits[target]["revision"] != target_revision
            ):
                raise RevisionConflict("expected two current closed visits")
            links = visit_links(cur, visits[source]["config_revision"], [departure_id])
            if not links or not (
                links[0]["departure"]["observation_id"] == departure_id
                and links[0]["departure"]["visit_id"] == source
                and links[0]["arrival"]["observation_id"] == arrival_id
                and links[0]["arrival"]["visit_id"] == target
            ):
                raise RevisionConflict("link unavailable")
            if links[0]["enabled"] == enabled:
                return
            cur.execute(
                """INSERT INTO camera_link_edits (departure_id,arrival_id,enabled,edited_at)
                   VALUES (%s,%s,%s,%s)""",
                (departure_id, arrival_id, enabled, self.clock()),
            )
            for visit in visits.values():
                self._emit(cur, visit, "amended")

    def move(
        self,
        member_id: UUID | None,
        *,
        source: UUID,
        expected: int,
        target: UUID | None = None,
        target_revision: int | None = None,
        db: Connection | None = None,
    ) -> UUID:
        """Move one member, or merge the entire source into an existing visit.

        An HTTP editor supplies a dedicated connection. Share the supervisor's
        writer fence and policy, never its capture transaction.
        """
        with self._write(db=db) as cur:

            def closed(key, revision):
                row = cur.execute(
                    "SELECT * FROM camera_visits WHERE id=%s AND camera=%s",
                    (key, self.camera),
                ).fetchone()
                if not row or row["state"] != "closed" or row["revision"] != revision:
                    raise RevisionConflict("expected a current closed visit")
                return row

            old = closed(source, expected)
            members = cur.execute(
                """SELECT id,track_id FROM camera_current_members WHERE visit_id=%s
                   AND (%s::uuid IS NULL OR id=%s) ORDER BY id""",
                (source, member_id, member_id),
            ).fetchall()
            if not members or target == source or (not target and not member_id):
                raise ValueError("invalid visit member")
            if target is None:
                new = self._new(cur, old["epoch"], old["started_at"], reason="split")
                cur.execute(
                    "UPDATE camera_visits SET run_id=%s,config_revision=%s,origin=%s WHERE id=%s",
                    (
                        old["run_id"],
                        old["config_revision"],
                        Jsonb(old["origin"]) if old["origin"] else None,
                        new["id"],
                    ),
                )
            else:
                new = closed(target, target_revision)
                if any(
                    old[k] != new[k] for k in ("run_id", "epoch", "config_revision")
                ) or (
                    new["end_reason"] == "merged"
                    or cur.execute(
                        "SELECT 1 FROM camera_visit_members WHERE visit_id=%s AND track_id=ANY(%s::uuid[])",
                        (target, [m["track_id"] for m in members]),
                    ).fetchone()
                ):
                    raise ValueError("incompatible visits")
            cur.execute(
                """WITH moved AS (
                       UPDATE camera_visit_members SET visit_id=%s
                       WHERE id=ANY(%s::uuid[]) RETURNING id
                   )
                   INSERT INTO camera_visit_moves (member_id,from_id,to_id,moved_at)
                   SELECT id,%s,%s,%s FROM moved""",
                (
                    new["id"],
                    [m["id"] for m in members],
                    source,
                    new["id"],
                    self.clock(),
                ),
            )
            # A private original cannot follow a moved subject or be cut
            # safely at a manual grouping boundary. Withdraw both bindings.
            cur.execute(
                """UPDATE camera_evidence e SET blocked=true FROM camera_recordings r
                   WHERE e.id=r.id AND r.visit_id IN (%s,%s)""",
                (source, new["id"]),
            )
            for visit in (old, new):
                times = cur.execute(
                    """SELECT min(observed_at) AS first,max(observed_at) AS last,
                              count(*) AS size, count(*) FILTER (WHERE kind<>'gap') AS facts
                       FROM camera_observations o JOIN camera_current_members m ON m.id=o.member_id
                       WHERE m.visit_id=%s""",
                    (visit["id"],),
                ).fetchone()
                if not times["size"] and target:
                    visit["end_reason"] = "merged"
                elif (
                    not times["facts"]
                    or times["size"] > MAX_OBSERVATIONS
                    or times["last"] - times["first"]
                    > timedelta(seconds=self.policy.maximum_s)
                ):
                    raise ValueError("invalid group size or interval")
                else:
                    visit.update(started_at=times["first"], last_at=times["last"])
                self._emit(cur, visit, "merged" if target else "split")
            return new["id"]
