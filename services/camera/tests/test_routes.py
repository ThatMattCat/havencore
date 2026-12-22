"""Directed, independently supported journeys in a disposable camera schema."""

import asyncio
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from importlib.util import find_spec
from pathlib import Path
from threading import Barrier
from uuid import uuid4

import psycopg
from test_settings import DRAFT, HOST
from test_settings_store import PostgresCase
from test_visits import DRIVE, ENTRY, EXTRAS, START

from haven_camera.domain import Detection, Signal
from haven_camera.evidence import EvidenceStore
from haven_camera.replay import FakeClock
from haven_camera.settings import (
    Capture,
    Inventory,
    Settings,
    VisitHistory,
    redacted_template,
    resolve,
)
from haven_camera.settings_io import SettingsError, load
from haven_camera.settings_store import RevisionConflict
from haven_camera.video import Timestamp
from haven_camera.visit_feed import VisitFeed
from haven_camera.visits import VisitStore

if EXTRAS:
    from test_faces import KNOWN, PERSON

    from haven_camera.detection import Scan
    from haven_camera.face_views import Calibration, Reply
    from haven_camera.faces import Decision
    from haven_camera.tracking import Tracker
    from haven_camera.tracking_replay import PRODUCER, box
    from haven_camera.visit_tracks import TrackRecorder

DRAFT_ROUTES = DRAFT.with_name("routes.yaml")
FORWARD = (0.44, 0.45, 0.47, 0.53, 0.55)


class RouteSettingsTests(unittest.TestCase):
    def test_opt_in_unique_orientation_and_supported_inputs(self):
        host = load(Inventory, HOST)
        self.assertFalse(load(Settings, DRAFT).routes)
        draft = load(Settings, DRAFT_ROUTES)
        resolve(draft, host)
        self.assertNotIn("routes", redacted_template(draft))
        route = draft.routes[0]
        for obj, key, value in [
            (draft, "routes", [route, route]),
            (draft, "routes", [route, route.model_copy(update={"id": "alias"})]),
            (route, "min_ms", 3000),
            (route, "arrival_input", "general"),
            (route, "arrival_input", "missing"),
            (route, "arrival", route.departure),
            (route.departure, "camera", "missing"),
            (route.arrival, "line", "path"),
        ]:
            with self.subTest(field=key):
                old = getattr(obj, key)
                setattr(obj, key, value)
                with self.assertRaises(SettingsError):
                    resolve(draft, host)
                setattr(obj, key, old)
        for obj, key, value in [
            (route, "min_ms", 0),
            (route, "max_ms", 120001),
            (route.departure, "direction", "out"),
        ]:
            with self.assertRaises(ValueError):
                type(obj).model_validate({**obj.model_dump(), key: value})


@unittest.skipUnless(EXTRAS, "requires detection extra")
class RouteTests(PostgresCase):
    def setUp(self):
        super().setUp()
        self.clock = FakeClock(START)
        self.draft = load(Settings, DRAFT_ROUTES)
        self.route = self.draft.routes[0]
        self.feed = VisitFeed(self.db, clock=self.clock.now)
        self.writers, self.trackers, self.records = {}, {}, {}

    def start(self, *, shared=True):
        revision = self.publish(self.store.status().active).active
        self.store.initialize()
        session_id = uuid4() if shared else None
        for config in self.draft.cameras:
            camera = config.id
            writer = VisitStore(
                self.db,
                camera,
                revision,
                inventory=self.inventory,
                clock=self.clock.now,
            )
            writer.recover(session_id=session_id)
            self.writers[camera] = writer
            self.trackers[camera] = Tracker(camera)
            self.records[camera] = TrackRecorder(
                writer, Calibration(camera=camera, sub=(960, 320), main=(1920, 640))
            )

    def cross(
        self,
        camera,
        start,
        *,
        step=100,
        path=FORWARD,
        label="person",
        error=1,
        double=False,
        person=None,
        gallery="v1",
    ):
        tracker, recorder = self.trackers[camera], self.records[camera]
        for i, x in enumerate(path):
            ms = start + i * step
            self.clock.advance_to(max(ms, self.clock.monotonic_ms()))
            at = START + timedelta(milliseconds=ms)
            stamp = Timestamp(
                (camera, "sub"), 1, ms + 1, ms, at, at, error if i == 2 else 1, tracker
            )
            rows = (box(x, label),)
            if double:
                rows = tuple(
                    Detection(label, 0.9, (x - 0.1, y - 0.25, x + 0.1, y))
                    for y in (0.35, 0.8)
                )
            update = tracker.update(Scan(stamp, PRODUCER, "motion", 1, rows))
            visit = recorder.observe(update)
        self.assertEqual(recorder.observe(update), visit)
        self.assertTrue(
            any(
                f["kind"] == "crossing"
                for o in self.feed.detail(visit)["observations"]
                for f in o["spatial"]
            )
        )
        if person:
            (subject,) = update.associations
            (x, y, _, _), _ = recorder.calibration.region(subject.detection)
            result = Reply(**{**KNOWN, "person_id": person})
            a, b, c, d = result.box
            face = Decision(
                subject.identity_key,
                result,
                stamp,
                replace(stamp, stream=(camera, "main")),
                (a + x, b + y, c + x, d + y),
            )
            self.assertTrue(
                recorder.face(face, model_revision="demo", gallery_revision=gallery)
            )
        return visit

    def signal(
        self, *, key="edge", at=1750, source="gate", state="on", label="contact"
    ):
        self.clock.advance_to(max(at, self.clock.monotonic_ms()))
        return self.writers[ENTRY].signal(
            1,
            Signal("ha", label, source_event_id=key, ha_state=state),
            START + timedelta(milliseconds=at),
            source=source,
            producer="ha/v1",
        )

    def links(self, visit):
        return self.feed.detail(visit)["links"]

    def journey(self, **kwargs):
        # Only synthetic replay may combine face decisions with injected HA edges.
        self.draft.mode = "replay"
        self.start()
        a = self.cross(DRIVE, 0, person=PERSON)
        b = self.cross(ENTRY, 1500, **kwargs)
        self.assertEqual(self.signal(), b)
        return a, b

    def test_both_orientations_confirm_late_one_known_no_transfer(self):
        # Confirmation times differ by 1900ms, intersections by 1750ms.
        self.route.min_ms, self.route.max_ms = 1550, 1950
        a, b = self.journey(step=200)
        first, last = self.feed.detail(a), self.feed.detail(b)
        (link,) = first["links"]
        self.assertEqual(last["links"], [link])
        self.assertTrue(link["enabled"])
        self.assertEqual((link["travel_ms"], link["uncertainty_ms"]), (1750, 152))
        self.assertEqual(link["departure"]["direction"], "positive_to_negative")
        self.assertEqual(link["arrival"]["direction"], "negative_to_positive")
        self.assertEqual(link["corroboration"]["kind"], "arrival_input")
        for role, data in (("departure", first), ("arrival", last)):
            self.assertEqual(data["visit_id"], link[role]["visit_id"])
            (obs,) = [o for o in data["observations"] if o["spatial"]]
            self.assertEqual(obs["id"], link[role]["observation_id"])
            self.assertNotIn("links", data["notice"])
            self.assertTrue(
                all(o["camera"] == data["camera"] for o in data["observations"])
            )
        self.assertIn(str(PERSON), str(first["observations"]))
        self.assertNotIn(str(PERSON), str(last))
        self.assertNotIn(str(first["members"][0]["track_id"]), str(last))
        self.assertFalse(any(o["decision"] for o in last["observations"]))

    def test_corroboration_out_of_order_duplicates_wrong_edges_and_stale(self):
        self.start()
        a = self.cross(DRIVE, 0)
        b = self.cross(ENTRY, 1500)
        self.signal(source="general", label="motion", key="motion")
        self.signal(label="person", key="mismatched")
        self.signal(state="off", key="closed")
        self.assertFalse(self.links(a))
        self.assertEqual(self.signal(), b)
        rev = self.feed.detail(b)["revision"]
        self.assertEqual(self.signal(), b)
        self.assertEqual(self.feed.detail(b)["revision"], rev)
        self.assertEqual(len(self.links(a)), 1)
        self.signal(key="second", at=1950)
        self.assertFalse(self.links(a))
        self.assertFalse(self.links(b))

    def test_same_visit_outside_support_window_or_late(self):
        self.start()
        a = self.cross(DRIVE, 0)
        b = self.cross(ENTRY, 1500)
        self.assertEqual(self.signal(key="outside", at=3750), b)
        self.clock.advance_to(4100)
        self.assertEqual(self.signal(), b)
        self.assertFalse(self.links(a))
        self.assertFalse(self.links(b))

    def test_simultaneous_arrivals_never_choose_by_identity(self):
        a, b = self.journey(double=True)
        self.assertEqual(
            len([o for o in self.feed.detail(b)["observations"] if o["spatial"]]), 2
        )
        self.assertFalse(self.links(a))
        self.assertFalse(self.links(b))

    def test_simultaneous_departures(self):
        self.start()
        a = self.cross(DRIVE, 0, double=True)
        b = self.cross(ENTRY, 1500)
        self.signal()
        self.assertFalse(self.links(a))
        self.assertFalse(self.links(b))

    def test_competing_crossing_with_partial_time_overlap_withdraws_link(self):
        a, b = self.journey()
        self.assertTrue(self.links(a))
        # A second arrival is nominally 3050ms from departure, within error.
        self.assertEqual(self.cross(ENTRY, 3050, path=FORWARD), b)
        self.assertFalse(self.links(a))
        self.assertFalse(self.links(b))

    def test_competing_route_at_a_fork(self):
        camera = self.draft.cameras[1].model_copy(deep=True)
        camera.id, camera.source.ref = "yard", "yard_video"
        self.draft.cameras.append(camera)
        self.inventory.sources.append(
            self.inventory.sources[0].model_copy(
                update={"camera": "yard", "ref": "yard_video"}
            )
        )
        branch = self.route.model_copy(deep=True)
        branch.id, branch.arrival.camera = "branch", "yard"
        self.draft.routes.append(branch)
        a, b = self.journey()
        self.assertTrue(self.links(a))
        # Even without another gate signal the second compatible view
        # makes the choice of destination ambiguous.
        c = self.cross("yard", 1500)
        for visit in (a, b, c):
            self.assertFalse(self.links(visit))

    def test_history_expiry_cannot_disambiguate_crossings(self):
        self.inventory.visit_history = VisitHistory(
            days=1, visits_per_camera=5, changes=5
        )
        a, b = self.journey(double=True)
        self.signal(key="later", at=5000, source="general", label="motion")
        self.writers[DRIVE].signal(
            1,
            Signal("ha", "motion"),
            self.clock.now(),
            source="other",
            producer="fixture",
        )
        self.clock.advance_to(14000)
        for writer in self.writers.values():
            writer.tick()
        target = self.feed.detail(b)
        member = next(o["member_id"] for o in target["observations"] if o["spatial"])
        separated = self.writers[ENTRY].move(
            member, source=b, expected=target["revision"]
        )
        self.assertFalse(self.links(a))
        # Expire just one plausible arrival, leaving its peer and HA support.
        self.clock.advance_to(86403000)
        with tempfile.TemporaryDirectory() as root:
            files = EvidenceStore(
                self.db, Path(root), self.inventory, 1, clock=self.clock.now
            )
            files.sweep()
        self.assertIsNone(self.feed.detail(separated))
        self.assertFalse(self.links(a))
        self.assertFalse(self.links(b))

    def test_retention_keeps_latest_dismissal_then_cleans_both_ends(self):
        self.inventory.visit_history = VisitHistory(
            days=1, visits_per_camera=5, changes=5
        )
        a, b = self.journey()
        self.clock.advance_to(12000)
        for writer in self.writers.values():
            writer.tick()
        (link,) = self.links(a)
        for enabled in (False, True, False):
            self.writers[DRIVE].set_link(
                link["departure"]["observation_id"],
                link["arrival"]["observation_id"],
                source=a,
                expected=self.feed.detail(a)["revision"],
                target=b,
                target_revision=self.feed.detail(b)["revision"],
                enabled=enabled,
            )
        with tempfile.TemporaryDirectory() as root:
            files = EvidenceStore(
                self.db, Path(root), self.inventory, 1, clock=self.clock.now
            )
            files.sweep()
            self.assertEqual(
                self.db.execute("SELECT enabled FROM camera_link_edits").fetchall(),
                [(False,)],
            )
            self.assertFalse(self.links(b)[0]["enabled"])
            self.clock.advance_to(86401000)
            files.sweep()
            self.assertIsNone(self.feed.detail(a))
            self.assertFalse(self.links(b))
            for table in ("link_edits", "visit_faces"):
                self.assertFalse(
                    self.db.execute(f"SELECT FROM camera_{table}").fetchall()
                )
            self.assertEqual(
                self.db.execute(
                    "SELECT count(*) FROM camera_route_passages"
                ).fetchone(),
                (1,),
            )

    def test_reordered_camera_writes_use_source_times(self):
        self.start()
        b = self.cross(ENTRY, 1500)
        self.signal()
        a = self.cross(DRIVE, 0)
        self.assertEqual(self.links(a), self.links(b))
        self.assertEqual(self.links(b)[0]["travel_ms"], 1500)

    def test_conflicting_people_override_contact(self):
        a, b = self.journey(person=uuid4())
        self.assertFalse(self.links(a))
        self.assertFalse(self.links(b))

    def test_independent_face_decisions(self):
        self.draft.mode = "replay"
        self.route.arrival_input = None
        self.start()
        a = self.cross(DRIVE, 0, person=PERSON)
        b = self.cross(ENTRY, 1500, person=PERSON)
        (link,) = self.links(a)
        self.assertEqual(link["corroboration"], {"kind": "independent_matches"})
        self.assertNotIn(str(PERSON), str(link))
        self.assertEqual(self.links(a), self.links(b))

    def test_profile_erasure_withdraws_both_ends_of_a_journey(self):
        self.draft.mode = "replay"
        self.route.arrival_input = None
        self.start()
        a = self.cross(DRIVE, 0, person=PERSON)
        b = self.cross(ENTRY, 1500, person=PERSON)
        self.assertTrue(self.links(a))
        with tempfile.TemporaryDirectory() as root:
            files = EvidenceStore(
                self.db, Path(root), self.inventory, 1, clock=self.clock.now
            )
            files.erase_profile(PERSON)
        for visit in (a, b):
            data = self.feed.detail(visit)
            self.assertFalse(data["links"])
            self.assertIsNone(data["notice"])
            self.assertNotIn(str(PERSON), str(data))
            self.assertIn("identity_removed", str(data))

    def test_one_face_cannot_corroborate(self):
        self.route.arrival_input = None
        a, b = self.journey()
        self.assertFalse(self.links(a))
        self.assertFalse(self.links(b))

    def test_same_person_different_gallery_revisions(self):
        self.route.arrival_input = None
        a, b = self.journey(person=PERSON, gallery="v2")
        self.assertFalse(self.links(a))
        self.assertFalse(self.links(b))

    def test_unconfigured_adjacency(self):
        self.draft.routes = []
        a, b = self.journey()
        self.assertFalse(self.links(a))
        self.assertFalse(self.links(b))

    def test_direction_class_and_time_are_required(self):
        self.start()
        for n, (delta, kwargs) in enumerate(
            [
                (1500, {"path": tuple(1 - x for x in FORWARD)}),
                (1500, {"label": "vehicle"}),
                (1000, {}),  # insufficient allowance for timing error
                (5000, {}),  # missed window
                (1500, {"error": None}),  # unknown time on the bracketing sample
                (1500, {"error": 500}),  # travel estimate straddles the minimum
            ]
        ):
            start = n * 20000
            with self.subTest(delta=delta, kwargs=kwargs):
                a = self.cross(DRIVE, start)
                b = self.cross(ENTRY, start + delta, **kwargs)
                self.signal(at=start + delta + 250, key=f"edge{n}")
                self.assertFalse(self.links(a))
                self.assertFalse(self.links(b))

    def test_return_over_threshold_vetoes_route(self):
        self.start()
        a = self.cross(DRIVE, 0, path=FORWARD + (0.53, 0.47, 0.45))
        b = self.cross(ENTRY, 1500)
        self.signal()
        self.assertFalse(self.links(a))
        self.assertFalse(self.links(b))

    def test_unknown_legacy_delay_even_if_given_precise_fixture_time(self):
        self.draft.cameras[0].source.adapter = "legacy"
        self.draft.cameras[0].capture = Capture(pre_roll_s=0)
        self.inventory.sources[1].adapter = "legacy"
        self.start()
        a = self.cross(DRIVE, 0)
        b = self.cross(ENTRY, 1500)
        self.assertEqual(self.signal(), b)
        self.assertFalse(self.links(a))
        self.assertFalse(self.links(b))

    def test_unrelated_sessions_and_restore_fence(self):
        self.start(shared=False)
        self.cross(DRIVE, 0)
        b = self.cross(ENTRY, 1500)
        self.signal()
        self.assertFalse(self.links(b))
        self.store.mark_good(1)
        self.draft.routes = []
        self.publish(1)
        with self.assertRaisesRegex(SettingsError, "explicit review"):
            self.store.restore(2, self.inventory, {})

    def test_edit_is_atomic_reversible_and_scoped_to_current_closed_pair(self):
        a, b = self.journey()
        writer = self.writers[DRIVE]
        (link,) = self.links(a)
        ids = link["departure"]["observation_id"], link["arrival"]["observation_id"]

        def revisions():
            return {
                "source": a,
                "expected": self.feed.detail(a)["revision"],
                "target": b,
                "target_revision": self.feed.detail(b)["revision"],
            }

        with self.assertRaises(RevisionConflict):
            writer.set_link(*ids, **revisions(), enabled=False)
        self.clock.advance_to(12000)
        for w in self.writers.values():
            w.tick()
        before = self.feed.detail(a), self.feed.detail(b)
        expected = revisions()
        with self.assertRaises(RevisionConflict):
            writer.set_link(ids[0], uuid4(), **expected, enabled=False)
        self.db.execute(f"""ALTER TABLE camera_visit_outbox ADD CONSTRAINT fail
                          CHECK (visit_id<>'{b}' OR revision<={expected["target_revision"]})""")
        with self.assertRaises(psycopg.errors.CheckViolation):
            writer.set_link(*ids, **expected, enabled=False)
        self.assertEqual(self.links(a), [link])
        self.assertEqual(revisions(), expected)
        self.db.execute("ALTER TABLE camera_visit_outbox DROP CONSTRAINT fail")
        writer.set_link(*ids, **expected, enabled=False)
        with self.assertRaises(RevisionConflict):
            writer.set_link(*ids, **expected, enabled=True)
        writer.recover()
        self.store.initialize()
        self.assertEqual(self.links(a), self.links(b))
        self.assertFalse(self.links(a)[0]["enabled"])
        writer.set_link(*ids, **revisions(), enabled=True)
        self.assertEqual(self.links(b), [link])
        for visit, old in zip((a, b), before, strict=True):
            detail = self.feed.detail(visit)
            self.assertEqual(detail["revision"], old["revision"] + 2)
            self.assertIsNone(detail["notice"])
            for key in ("observations", "members", "moves", "last_at"):
                self.assertEqual(detail[key], old[key])
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM camera_link_edits").fetchone(), (2,)
        )

    def test_split_and_regroup_preserve_dismissal(self):
        a, b = self.journey()
        self.clock.advance_to(12000)
        for w in self.writers.values():
            w.tick()
        (link,) = self.links(a)
        source, target = self.feed.detail(a), self.feed.detail(b)
        self.writers[DRIVE].set_link(
            link["departure"]["observation_id"],
            link["arrival"]["observation_id"],
            source=a,
            expected=source["revision"],
            target=b,
            target_revision=target["revision"],
            enabled=False,
        )
        writer = self.writers[ENTRY]
        member = next(
            o["member_id"] for o in target["observations"] if o["kind"] == "ha"
        )
        other = writer.move(member, source=b, expected=target["revision"] + 1)
        self.assertFalse(self.links(a))
        self.assertFalse(self.links(b))
        writer.move(
            member,
            source=other,
            expected=1,
            target=b,
            target_revision=target["revision"] + 2,
        )
        self.assertFalse(self.links(b)[0]["enabled"])

    def test_concurrent_edits_commit_one_pair_of_history_revisions(self):
        a, b = self.journey()
        self.clock.advance_to(12000)
        for w in self.writers.values():
            w.tick()
        (link,) = self.links(a)
        first, last = self.feed.detail(a), self.feed.detail(b)
        barrier = Barrier(2)

        def dismiss():
            with psycopg.connect(self.dsn, autocommit=True) as db:
                writer = VisitStore(
                    db, DRIVE, 1, inventory=self.inventory, clock=self.clock.now
                )
                writer.run_id = self.writers[DRIVE].run_id
                barrier.wait(timeout=5)
                try:
                    writer.set_link(
                        link["departure"]["observation_id"],
                        link["arrival"]["observation_id"],
                        source=a,
                        expected=first["revision"],
                        target=b,
                        target_revision=last["revision"],
                        enabled=False,
                    )
                except RevisionConflict:
                    return False
                return True

        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(dismiss) for _ in range(2)]
            self.assertEqual(sum(job.result(timeout=10) for job in jobs), 1)
        self.assertFalse(self.links(a)[0]["enabled"])
        changes = self.feed.changes()["items"][-2:]
        self.assertEqual({v["visit_id"] for v in changes}, {a, b})
        self.assertTrue(all(v["change"] == "amended" for v in changes))

    @unittest.skipUnless(
        find_spec("fastapi") and find_spec("httpx"), "requires api,test"
    )
    def test_private_detail_is_read_only(self):
        import httpx

        from haven_camera.api import create_app

        a, b = self.journey()
        self.db.execute("SET default_transaction_read_only=on")

        async def fetch():
            app = create_app(authorized_feed=lambda: self.feed)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                return await client.get(f"/v1/visits/{b}")

        try:
            result = asyncio.run(fetch())
        finally:
            self.db.execute("SET default_transaction_read_only=off")
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.headers["cache-control"], "no-store")
        self.assertEqual(result.json()["links"][0]["departure"]["visit_id"], str(a))
        self.assertNotIn(str(PERSON), result.text)
