"""Reduce ordered tracker updates to visit transitions and selected sightings."""

from dataclasses import asdict, replace
from datetime import timedelta
from uuid import UUID

from psycopg.types.json import Jsonb

from .detection import StaleFrame
from .face_views import Calibration, Head, Reply, intersects
from .faces import Decision, aligned
from .object_paths import ObjectPath
from .routes import record_passages
from .settings import Spatial
from .spatial import SpatialRules, TrackPath
from .tracking import HISTORY, IdentityKey, Sighting, Track, Update, check_order
from .video import Timestamp
from .visits import MAX_OBSERVATIONS, VisitStore, revision_label


class TrackRecorder:
    """Bind one recorder to a recovered writer and a single tracker session."""

    def __init__(self, store: VisitStore, calibration: Calibration | None = None):
        if not store.run_id or (calibration and calibration.camera != store.camera):
            raise ValueError("expected a recovered writer and matching camera")
        self.store = store
        self.calibration = calibration
        self._run = store.run_id
        self._coverage = None
        self._last: Timestamp | None = None
        self._visit: UUID | None = None
        # Only committed object sightings from the most recent update.
        self.recorded: dict[UUID, UUID] = {}
        self._saved: dict[UUID, tuple[Sighting, int | None]] = {}
        self._eligible: dict[IdentityKey, tuple[Sighting, ...]] = {}
        self.spatial = (
            SpatialRules(store.spatial_config, store.rules)
            if store.spatial_config
            else None
        )
        self._paths: dict[UUID, TrackPath] = {}
        self._max_gap = (self.spatial.options if self.spatial else Spatial()).max_gap_ms

    def _sighting(
        self, cur, member, track_id, sighting, segment, facts=(), *, anchor=None
    ):
        stamp, box = sighting.source, sighting.detection
        event = f"{track_id}/{stamp.sequence}"
        return cur.execute(
            """INSERT INTO camera_observations
               (id,member_id,camera,epoch,source,source_event_id,observed_at,received_at,
                kind,label,score,producer,validity,box,overlap,sequence,segment,timing,spatial,animal_type)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,'object',%s,%s,%s,'current',%s,%s,%s,%s,%s,%s,%s)
               RETURNING id""",
            (
                anchor or self.store.next_id(),
                member,
                self.store.camera,
                stamp.epoch,
                "clear" if stamp.stream[1] == "main" else "tracker",
                event,
                stamp.observed_at,
                stamp.received_at,
                box.label,
                box.score,
                Jsonb(asdict(sighting.producer)),
                list(box.box),
                sighting.overlap,
                stamp.sequence,
                segment,
                Jsonb(stamp.timing()),
                Jsonb(facts),
                box.animal_type,
            ),
        ).fetchone()["id"]

    @staticmethod
    def _transition(cur, visit_id, track):
        return cur.execute(
            """UPDATE camera_visit_members SET state=%s, end_reason=%s
               WHERE visit_id=%s AND track_id=%s AND state<>%s AND state<>'ended'""",
            (track.state, track.end_reason, visit_id, track.track_id, track.state),
        ).rowcount

    def end(self, track: Track):
        """Forward explicit tracker exits and the final stop drain."""
        if track.state != "ended" or self._run != self.store.run_id:
            raise StaleFrame
        with self.store._write() as cur:
            visit = self.store._live(cur)
            if visit and self._transition(cur, visit["id"], track):
                self.store._emit(cur, visit, "updated")
        self._saved.pop(track.track_id, None)
        self._paths.pop(track.track_id, None)
        self.store.object_paths.pop(track.track_id, None)
        self._eligible = {
            k: v for k, v in self._eligible.items() if k[0] != track.track_id
        }

    def visit_for(self, stamp: Timestamp) -> UUID | None:
        """Only the most recently committed Fluent update can request replay."""
        if self._last != stamp or self._run != self.store.run_id:
            raise StaleFrame
        return self._visit

    def observe(self, update: Update) -> UUID | None:
        """Submit every update in order, including quiet, missing and reset frames."""
        self.recorded = {}
        store, stamp = self.store, update.source
        if stamp.stream != (store.camera, "sub") or self._run != store.run_id:
            raise StaleFrame
        if stamp.epoch < 1:
            raise StaleFrame
        if stamp == self._last:
            return self._visit
        check_order(stamp, self._last)
        matched = []
        for a in update.associations:
            if a.reason != "match" or not a.track:
                continue
            track = a.track
            if (
                track.state != "active"
                or track.last.source != stamp
                or track.last.detection != a.detection
                or (
                    a.identity_key
                    and (
                        track.segment is None
                        or a.identity_key != (track.track_id, track.segment)
                        or a.detection.label != "person"
                    )
                )
            ):
                raise StaleFrame
            matched.append(a)
        paths, events = {}, {}
        if self.spatial:
            matched, paths, events = self.spatial.advance(update, matched, self._paths)
        elif store.path_config:
            matched = [
                a
                for a in matched
                if not any(
                    m.contains(*a.track.last.foot, boundary=True)
                    for m in store.path_config.masks
                )
            ]
        with store._write() as cur:
            if not store._epoch(cur, stamp.epoch, observed_at=stamp.observed_at):
                raise StaleFrame
            now = store.clock()
            if stamp.observed_at > now or now - stamp.observed_at > timedelta(
                seconds=store.policy.reorder_s
            ):
                raise StaleFrame
            visit = store._advance(cur, now)
            saved = self._saved.copy() if visit and self._visit == visit["id"] else {}
            # A heartbeat renews presence without archiving the full box stream.
            keep = []
            for a in matched:
                row = saved.get(a.track.track_id)
                segment = a.identity_key[1] if a.identity_key else None
                if (
                    not row
                    or a.track.track_id in events
                    or row[1] != segment
                    or row[0].producer != a.track.last.producer
                    or stamp.observed_ms - row[0].source.observed_ms >= 1000
                ):
                    keep.append(a)
            change = "updated"
            if keep:
                visit, change = store._activity(
                    cur, visit, stamp.epoch, stamp.observed_at, len(keep)
                )
                if change == "opened":
                    saved = {}
                    keep = matched
            recorded = {}
            trails = {}
            if visit:
                if visit["id"] == self._visit:
                    trails = store.object_paths.copy()
                recorded, changed = self._record(
                    cur, visit, update, saved, keep, events, trails
                )
                if store.path_config:
                    self._measure(update, matched, trails, paths, events)
                if recorded or changed:
                    store._emit(cur, visit, change, paths=trails)
                    trails = {k: replace(p, dirty=False) for k, p in trails.items()}
                for track in update.ended:
                    trails.pop(track.track_id, None)

        # Publish new in-memory state only after SQL commits. Never pool two
        # segments or carry a pending decision into a continuation visit.
        current = visit["id"] if visit else None
        self.recorded = recorded
        store.object_paths = trails
        self._paths = paths
        if current != self._visit:
            self._eligible.clear()
        if update.coverage != "quiet":
            self._eligible = {
                a.identity_key: (
                    *self._eligible.get(a.identity_key, ())[1 - HISTORY :],
                    a.track.last,
                )
                for a in matched
                if a.identity_key and current
            }
        else:
            live = {(t.track_id, t.segment) for t in update.tracks}
            self._eligible = {k: v for k, v in self._eligible.items() if k in live}
        self._last, self._coverage, self._visit, self._saved = (
            stamp,
            update.coverage,
            current,
            saved,
        )
        return current

    def _measure(self, update, matched, trails, paths, events):
        masks = self.store.path_config.masks

        # Even an unassociated bystander can obscure the measured crossing.
        # Use the face selector's padded regions too when calibrated.
        def region(a):
            if self.calibration and a.detection.label == "person":
                return self.calibration.region(a.detection)[0]
            return a.detection.box

        regions = [(a, region(a)) for a in update.associations]
        for a in matched:
            track = a.track
            key = track.track_id
            own = region(a)
            if track.segment is None or any(
                b is not a
                and a.detection.label == b.detection.label
                and (
                    intersects(own, other)
                    or intersects(a.detection.box, b.detection.box)
                )
                for b, other in regions
            ):
                continue
            # Protect both ends of an actual crossing step, even when the
            # spatial evaluator is still waiting for direction confirmation.
            path = paths.get(key)
            pending = path and any(
                line.at is not None and line.at >= track.trail[-2].source.observed_ms
                for line in path.lines.values()
            )
            trails[key] = trails[key].measure(
                track, masks, self._max_gap, pin=key in events or bool(pending)
            )

    def _record(self, cur, visit, update, saved, keep, events, trails):
        changed = False
        recorded = {}
        for track in (*update.ended, *update.tracks):
            interrupted = track.state != "active" or track.segment is None
            if track.end_reason or (interrupted and track.track_id in saved):
                changed |= bool(self._transition(cur, visit["id"], track))
                saved.pop(track.track_id, None)
        for a in keep:
            track = a.track
            member = cur.execute(
                """INSERT INTO camera_visit_members AS m (id,visit_id,track_id,state)
                   VALUES (%s,%s,%s,'active')
                   ON CONFLICT (visit_id,track_id) DO UPDATE SET state='active'
                   WHERE m.state<>'ended' RETURNING id""",
                (self.store.next_id(), visit["id"], track.track_id),
            ).fetchone()
            if not member:
                raise StaleFrame
            segment = a.identity_key[1] if a.identity_key else None
            facts = events.get(track.track_id, ())
            sighting_id = self._sighting(
                cur,
                member["id"],
                track.track_id,
                track.last,
                segment,
                facts,
            )
            if self.store.path_config and track.track_id not in trails:
                trails[track.track_id] = ObjectPath(
                    member["id"], sighting_id, update.source.observed_ms
                )
            if facts and self.store.routes:
                record_passages(cur, self.store, sighting_id, a.detection.label, facts)
            saved[track.track_id] = (track.last, segment)
            recorded[member["id"]] = track.track_id
        if update.coverage == "gap" and (
            self._coverage != "gap" or self._visit != visit["id"]
        ):
            changed |= self.store._gap(cur, visit, update.source)
        return recorded, changed

    def face(
        self, decision: Decision, *, model_revision: str, gallery_revision: str
    ) -> UUID | None:
        """Return the committed decision ID only for a new, exact sighting."""
        store = self.store
        if store.mode != "replay" and not (
            store.pilot
            and store.face_config
            and not store.clear_replay
            and decision.revisions
            and self.calibration
            == store.face_config.camera.recognition.calibration(store.camera)
        ):
            raise StaleFrame
        if decision.revisions and (
            model_revision != decision.revisions.model
            or gallery_revision != decision.revisions.gallery
        ):
            raise ValueError("mismatched matcher revisions")
        revision_label(model_revision)
        revision_label(gallery_revision)
        view = next(
            (
                s
                for s in self._eligible.get(decision.key, ())
                if s.source == decision.sub
            ),
            None,
        )
        if (
            not view
            or not self.calibration
            or store.run_id != self._run
            or not aligned(decision.sub, decision.main)
        ):
            raise StaleFrame
        # Recheck the selector's crop-local and absolute coordinates together.
        region, owner = self.calibration.region(view.detection)
        x, y, u, v = region
        reply = Reply.model_validate(decision.result.model_dump())
        reply.validate_selected(Head(u - x, v - y, owner, b""))
        crop = None
        if reply.box:
            a, b, c, d = reply.box
            crop = (x + a, y + b, x + c, y + d)
        if decision.crop != crop:
            raise ValueError("mismatched face region")
        track_id, segment = decision.key
        with store._write() as cur:
            visit = store._live(cur)
            if (
                not visit
                or visit["id"] != self._visit
                or store.clock() - decision.sub.observed_at
                > timedelta(seconds=store.policy.reorder_s)
            ):
                raise StaleFrame
            if (
                reply.person_id
                and cur.execute(
                    "SELECT 1 FROM camera_erased_profiles WHERE fingerprint=sha256(%s)",
                    (reply.person_id.bytes,),
                ).fetchone()
            ):
                raise StaleFrame
            member = cur.execute(
                """SELECT id FROM camera_visit_members WHERE visit_id=%s AND track_id=%s
                   AND state='active' AND NOT EXISTS (
                       SELECT FROM camera_evidence_erased e
                       WHERE e.scope='owner' AND e.id=camera_visit_members.id)""",
                (self._visit, track_id),
            ).fetchone()
            if not member:
                raise StaleFrame
            row = cur.execute(
                """SELECT o.id,f.id AS decision_id FROM camera_observations o
                   LEFT JOIN camera_visit_faces f ON f.observation_id=o.id
                   WHERE o.member_id=%s AND o.sequence=%s AND o.segment=%s AND o.timing=%s""",
                (
                    member["id"],
                    decision.sub.sequence,
                    segment,
                    Jsonb(decision.sub.timing()),
                ),
            ).fetchone()
            if row and row["decision_id"]:
                return None
            if not row and store._size(cur, self._visit) >= MAX_OBSERVATIONS:
                return None
            key = (
                row["id"]
                if row
                else self._sighting(cur, member["id"], track_id, view, segment)
            )
            decision_id = self._save_face(
                cur, key, model_revision, gallery_revision, decision.main, crop, reply
            )
            visit["last_at"] = max(visit["last_at"], decision.sub.observed_at)
            store._emit(cur, visit, "updated")
            return decision_id

    def _save_face(
        self, cur, observation, model_revision, gallery_revision, stamp, crop, reply
    ):
        """Persist a validated decision on its exact observation within the writer transaction."""
        decision_id = self.store.next_id()
        cur.execute(
            """INSERT INTO camera_visit_faces
               (id,observation_id,model_revision,gallery_revision,main_timing,crop,result)
               VALUES (%s,%s,%s,%s,%s,%s,%s)""",
            (
                decision_id,
                observation,
                model_revision,
                gallery_revision,
                Jsonb(stamp.timing()),
                list(crop) if crop else None,
                Jsonb(reply.model_dump(mode="json", exclude_none=True)),
            ),
        )
        return decision_id
