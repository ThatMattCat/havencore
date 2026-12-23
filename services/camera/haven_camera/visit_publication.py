"""Prepare one independent, bounded Clear report before taking the writer lock."""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import replace
from uuid import uuid4

from .clear_detail import tentative_type
from .clear_replay import _Invalid
from .object_paths import ObjectPath
from .routes import record_passages
from .visit_tracks import TrackRecorder
from .visits import MAX_OBSERVATIONS


class ClearReport:
    """No Fluent track state. Measure while weak and overlapping neighbors are visible."""

    def __init__(self, store, plane, *, timed=False):
        self.recorder = TrackRecorder(store, plane)
        self.paths = {}
        self.measured = defaultdict(list)
        self.types = {}
        self.starts = {} if timed else None
        self.events = {}
        self.selected = []
        self.original = None

    def measure(self, update, matched):
        recorder = self.recorder
        events = {}
        if recorder.spatial:
            matched, recorder._paths, events = recorder.spatial.advance(
                update, matched, recorder._paths
            )
        for a in matched:
            key = a.track.track_id
            if key not in self.paths:
                self.paths[key] = ObjectPath(
                    uuid4(), uuid4(), update.source.observed_ms
                )
            if a.detection.label == "animal" or (
                self.starts is not None and a.detection.label == "vehicle"
            ):
                segment = key, a.track.segment
                # Once the start ages out of the tracker trail, a previously
                # verified prefix still needs a consistent vote at every match.
                value = tentative_type(a.track)
                previous = self.types.get(segment)
                if self.starts is not None and previous:
                    detail = (
                        a.detection.animal_type
                        if a.detection.label == "animal"
                        else a.detection.vehicle_type
                    )
                    if detail == previous:
                        value = previous
                self.types[segment] = value
            if key in events:
                self.events[key, update.source.sequence] = events[key]
        recorder._measure(update, matched, self.paths, recorder._paths, events)
        for a in matched:
            key = a.track.track_id
            path = self.paths[key]
            if (
                path.points
                and path.origin_ms + path.points[-1].ms == update.source.observed_ms
            ):
                self.measured[key].append(update.source.observed_ms)
                if self.starts is not None:
                    # Capture stroke breaks before simplification drops points.
                    self.starts[key, update.source.sequence] = path.points[-1].start

    def _covers(self, key, old, skew):
        # Compare every retained Fluent measurement with the *unsimplified*
        # safe Clear measurements. Extra samples elsewhere cannot fill a hole.
        times = self.measured[key]
        for point in old["points"]:
            at = old["ms"] + point["ms"]
            index = bisect_left(times, at - skew)
            if index == len(times) or times[index] > at + skew:
                return False
        return True

    def prepare(self, staged, original, covered, skew):
        """The temporary coverage comparison can veto a loss, never assign identity."""
        rows = defaultdict(list)
        for row in staged.observations:
            rows[row.track_id].append(row)
        if any(not self.paths[key].points for key in rows):
            return False
        if any(
            o["state"] != "ended"
            or o["source"] != "tracker"
            or o["decision"]
            or o["spatial"]
            for o in original
        ):
            return False
        # Extra confirmed subjects, a useful face, a supported animal detail
        # or more measured movement can justify the swap. Never trade away a
        # path, a reliable subtype or owner evidence to obtain another gain.
        original_paths = sum(bool(o["anchor"]) for o in original)
        better = len(rows) > original_paths or any(
            face.result.person_id or face.result.passes_review_floor
            for face in staged.faces
        )
        if self.starts is not None:
            better |= sum(map(len, self.measured.values())) > len(original)
        details = defaultdict(set)
        for (key, _segment), value in self.types.items():
            details[key].add(value)
        for old in original:
            key = covered[old["id"]]
            if old["animal_type"] and details[key] != {old["animal_type"]}:
                return False
            if old["anchor"]:
                n = len(old["points"])
                points = self.paths[key].points
                if len(points) < n or not self._covers(key, old, skew):
                    return False
                better |= len(points) > n
            if (
                len(details[key]) == 1
                and None not in details[key]
                and not old["animal_type"]
            ):
                better = True
        if not better:
            return False

        # Keep every decision, transition, spatial event and final sample
        # alongside the usual one-second heartbeats. Paths used all safe samples.
        faces = {
            (f.observation.track_id, f.observation.sighting.source.sequence): f
            for f in staged.faces
        }
        for key, group in rows.items():
            saved = None
            for row in group:
                stamp = row.sighting.source
                face = faces.pop((key, stamp.sequence), None)
                if face and face.observation is not row:
                    return False
                facts = self.events.get((key, stamp.sequence), ())
                if (
                    not saved
                    or face
                    or facts
                    or row is group[-1]
                    or row.segment != saved.segment
                    or row.sighting.producer != saved.sighting.producer
                    or row.sighting.detection.animal_type
                    != saved.sighting.detection.animal_type
                    or stamp.observed_ms - saved.sighting.source.observed_ms >= 1000
                ):
                    self.selected.append((row, face, facts))
                    saved = row
        if faces or len(self.selected) > MAX_OBSERVATIONS:
            return False
        self.original = original
        self.measured.clear()
        self.events.clear()
        return True

    def write(self, cur, visit, staged):
        """The caller holds the writer and visit locks through emit and commit."""
        recorder = self.recorder
        store = recorder.store
        if (
            store._size(cur, visit["id"]) - len(self.original) + len(self.selected)
            > MAX_OBSERVATIONS
        ):
            raise _Invalid("capacity")
        if cur.execute(
            "SELECT 1 FROM camera_evidence WHERE owners && %s::uuid[] LIMIT 1",
            (list(staged.members),),
        ).fetchone():
            raise _Invalid("edited")

        # One opaque interval for deletion only. Never persist the temporary
        # coverage comparison as a cross-stream person or track association.
        interval = uuid4()
        count = cur.execute(
            """UPDATE camera_visit_members SET superseded_revision=%s,replay_id=%s
               WHERE visit_id=%s AND id=ANY(%s) AND superseded_revision IS NULL""",
            (visit["revision"] + 1, interval, visit["id"], list(staged.members)),
        ).rowcount
        if count != len(staged.members):
            raise _Invalid("original")
        for key, path in self.paths.items():
            cur.execute(
                """INSERT INTO camera_visit_members (id,visit_id,track_id,state,end_reason,replay_id)
                   VALUES (%s,%s,%s,'ended','stop',%s)""",
                (path.member, visit["id"], key, interval),
            )
        for row, face, facts in self.selected:
            sighting = row.sighting
            stamp = sighting.source
            path = self.paths[row.track_id]
            if sighting.detection.animal_type and not self.types.get(
                (row.track_id, row.segment)
            ):
                # Never promote an unsupported segment from a single box.
                sighting = replace(
                    sighting, detection=replace(sighting.detection, animal_type=None)
                )
            observation = recorder._sighting(
                cur,
                path.member,
                row.track_id,
                sighting,
                row.segment if sighting.detection.label == "person" else None,
                facts,
                anchor=path.anchor if stamp.observed_ms == path.origin_ms else None,
            )
            if facts and store.routes:
                record_passages(
                    cur, store, observation, sighting.detection.label, facts
                )
            if face:
                recorder._save_face(
                    cur,
                    observation,
                    face.revisions.model,
                    face.revisions.gallery,
                    stamp,
                    face.crop,
                    face.result,
                )
        for path in self.paths.values():
            path.save(cur, visit["id"], staged.mask_revision)
            if cur.rowcount != 1:
                raise _Invalid("erased")
        store._emit(cur, visit, "amended", history=True)
