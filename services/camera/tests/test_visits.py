"""Synthetic visits on disposable PostgreSQL. Optional isolated broker via Unix socket."""

import asyncio
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from importlib.util import find_spec
from pathlib import Path
from queue import Queue
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import psycopg
from test_settings_store import PostgresCase

from haven_camera.domain import Signal
from haven_camera.replay import FakeClock
from haven_camera.settings_store import RevisionConflict
from haven_camera.visit_feed import TOPIC, VisitFeed, mqtt_publisher
from haven_camera.visits import VisitPolicy, VisitStore

START = datetime(2030, 1, 1, tzinfo=timezone.utc)
ENTRY = "demo_entry"
DRIVE = "demo_drive"
OPAQUE = "2030-01-01T00:00:00.000000+00:00"
EXTRAS = all(find_spec(name) for name in ("lap", "numpy", "PIL"))
if EXTRAS:
    from test_faces import KNOWN, MISS, RIGHT, SEAM, Capture, Matcher, deadline

    from haven_camera.detection import Scan, StaleFrame
    from haven_camera.face_views import Calibration, Reply
    from haven_camera.faces import FaceSelector
    from haven_camera.panorama import scene
    from haven_camera.tracking import Tracker
    from haven_camera.tracking_replay import PRODUCER, box
    from haven_camera.visit_tracks import TrackRecorder


class VisitCase(PostgresCase):
    def setUp(self):
        super().setUp()
        self.clock = FakeClock(START)
        self.now = self.clock.now
        self.draft.cameras[0].audio.enabled = True
        self.publish(0)
        self.writer = self.start()
        self.feed = VisitFeed(self.db, clock=self.now)

    def start(self, camera=ENTRY, **kwargs):
        writer = VisitStore(self.db, camera, 1, clock=self.now, **kwargs)
        writer.recover()
        return writer

    def at(self, ms):
        self.clock.advance_to(ms)
        return self.now()

    def signal(
        self, key, label="motion", *, observed=None, writer=None, epoch=1, source="edge"
    ):
        return (writer or self.writer).signal(
            epoch,
            Signal("ha", label, source_event_id=key),
            observed or self.now(),
            source=source,
            producer="fixture/v1",
        )


class LifecycleTests(VisitCase):
    def test_opaque_keys_reorder_and_class_scoped_fallback(self):
        self.at(1200)
        visit = self.signal(OPAQUE)
        self.assertEqual(visit, self.signal(OPAQUE, observed=START))
        self.signal("second", "person", observed=START)
        self.signal(OPAQUE, "animal", source="second_edge")
        self.signal(None)
        self.at(1400)
        self.signal(None)
        self.signal(None, "vehicle")
        self.at(1500)
        self.signal(None)
        result = self.feed.detail(visit)
        self.assertEqual(result["started_at"], START)
        self.assertEqual(result["last_at"], self.now())
        self.assertEqual(result["revision"], 6)
        self.assertEqual(
            sorted(o["label"] for o in result["observations"]),
            ["animal", "motion", "motion", "motion", "person", "vehicle"],
        )
        self.assertEqual(
            sum(o["source_event_id"] == OPAQUE for o in result["observations"]), 2
        )
        other = self.signal(OPAQUE, writer=self.start(DRIVE))
        self.assertNotEqual(visit, other)
        self.assertEqual(len(self.feed.visits(ENTRY)["items"]), 1)

    def test_sound_only_and_camera_opt_out(self):
        sound = Signal("sound", "knock", 0.9)
        visit = self.writer.signal(1, sound, START, source="mic", producer="fixture")
        data = self.feed.detail(visit)
        self.assertEqual(len(data["members"]), 1)
        self.assertIsNone(data["members"][0]["track_id"])
        (row,) = data["observations"]
        self.assertEqual(
            (row["kind"], row["label"], row["score"]), ("sound", "knock", 0.9)
        )
        self.assertIsNone(row["decision"])
        for writer, signal in [
            (self.start(DRIVE), sound),
            (self.writer, Signal("sound", "bark", 0.8)),
            (self.writer, Signal("sound", "knock", float("nan"))),
            (self.writer, Signal("sound", "untrusted", 0.4)),
        ]:
            with self.assertRaises(ValueError):
                writer.signal(1, signal, START, source="mic", producer="fixture")
        self.assertFalse(self.feed.visits(DRIVE)["items"])

    def test_settle_resume_expire_and_late_amendment(self):
        visit = self.signal("a")
        self.at(2000)
        self.writer.tick()
        self.writer.tick()
        self.assertEqual(self.feed.detail(visit)["state"], "settling")
        self.at(3000)
        self.assertEqual(self.signal("b"), visit)
        self.assertEqual(self.feed.detail(visit)["state"], "active")
        self.at(11000)
        self.writer.tick()
        self.assertEqual(
            self.signal("late", observed=START + timedelta(seconds=1)), visit
        )
        data = self.feed.detail(visit)
        self.assertEqual(data["state"], "closed")
        self.assertEqual(data["last_at"], START + timedelta(seconds=3))
        self.assertEqual(data["observations"][1]["validity"], "late")
        self.assertEqual(
            [n["change"] for n in self.feed.changes()["items"]],
            ["opened", "settling", "updated", "closed", "amended"],
        )
        detached = self.signal("elsewhere", observed=START + timedelta(seconds=4))
        self.assertEqual(self.feed.detail(detached)["end_reason"], "late")
        self.assertFalse(self.feed.publish_one(Mock()))
        self.assertNotIn(self.signal("fresh"), (visit, detached))

    def test_busy_recap_preserves_same_time_observations_at_page_boundary(self):
        # Model several visits with a tie right at the oldest page boundary.
        for i in range(9):
            self.at(i * 10000)
            visit = self.signal(str(i), "animal")
            self.db.execute(
                """INSERT INTO camera_observations
                   (id,member_id,camera,epoch,source,source_event_id,observed_at,
                    received_at,kind,label,producer,validity)
                   SELECT gen_random_uuid(),member_id,camera,epoch,'fixture',id::text || n,
                          observed_at,received_at,kind,label,producer,validity
                   FROM camera_observations o CROSS JOIN generate_series(1,499) n
                   WHERE member_id IN (SELECT id FROM camera_visit_members WHERE visit_id=%s)""",
                (visit,),
            )
        first = self.feed.recap(ENTRY, START, self.at(90000), sound=False, clips=False)
        self.assertTrue(first["partial"])
        self.assertEqual(len(first["items"]), 4000)
        older = self.feed.recap(
            ENTRY, START, first["items"][-1]["observed_at"], sound=False, clips=False
        )
        self.assertFalse(older["partial"])
        self.assertEqual(len(older["items"]), 500)
        self.assertEqual(len({r["id"] for r in first["items"] + older["items"]}), 4500)

    def test_activity_pages_exclude_hidden_signals_before_limiting(self):
        def sound():
            return self.writer.signal(
                1,
                Signal("sound", "knock", 0.9),
                self.now(),
                source="mic",
                producer="fixture",
            )

        first = self.signal("motion")
        self.at(10000)
        hidden = sound()
        self.at(20000)
        last = sound()
        self.at(21000)
        self.signal("arrival", "person")
        page = self.feed.activity(ENTRY, False, limit=1)
        (item,) = page["items"]
        self.assertEqual(item["visit_id"], last)
        self.assertEqual(item["started_at"], self.now())
        self.assertEqual(item["labels"], ["person"])
        rest = self.feed.activity(ENTRY, False, page["next"], 1)
        self.assertEqual(rest["items"][0]["visit_id"], first)
        self.assertIsNone(rest["next"])
        self.assertEqual(
            [r["visit_id"] for r in self.feed.activity(ENTRY, True)["items"]],
            [last, hidden, first],
        )
        with self.assertRaises(ValueError):
            self.feed.activity(DRIVE, False, page["next"])
        self.assertIn(ENTRY, self.feed.cameras()["cameras"])
        self.assertEqual(self.feed.activity(ENTRY, False, label="knock")["items"], [])
        page = self.feed.activity(ENTRY, True, label="motion", limit=1)
        self.assertEqual(page["items"][0]["visit_id"], first)
        self.assertIsNone(page["next"])
        page = self.feed.activity(
            ENTRY,
            True,
            since=START + timedelta(seconds=20),
            until=self.now(),
            label="knock",
        )
        self.assertEqual(page["items"][0]["labels"], ["knock", "person"])
        self.assertEqual(self.feed.activity(ENTRY, True, until=START)["items"], [])
        with self.assertRaises(ValueError):
            self.feed.activity(ENTRY, True, since=START, until=START)

    @unittest.skipUnless(
        find_spec("fastapi") and find_spec("httpx") and EXTRAS, "requires shadow extras"
    )
    def test_dashboard_edits_require_distinct_authority_and_current_closed_pair(self):
        import httpx

        from haven_camera.service import application

        shadow = SimpleNamespace(
            pilot=None,
            dsn=self.dsn,
            root=None,
            stopping=Event(),
            cameras={ENTRY: SimpleNamespace(store=self.writer)},
        )
        read, mirror, ha, edit = (c * 48 for c in "rmhe")
        for token in (read, mirror, ha, ""):
            with self.assertRaises(ValueError):
                application(shadow, read, mirror, ha, edit_token=token)
        visit = self.signal("a")
        self.signal("b", "person")
        self.signal("c", "contact")
        key = str(self.feed.detail(visit)["observations"][0]["member_id"])
        common = {"camera": ENTRY, "schema_version": 1}
        split = dict(common, action="split", expected=3, member_id=key)
        path = f"/v1/visits/{visit}/move"

        async def verify():
            def client(token):
                app = application(shadow, read, mirror, ha, edit_token=token)
                return httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                )

            async with client(None) as off, client(edit) as api:
                self.assertEqual((await off.post(path, json=split)).status_code, 404)
                for token in (read, mirror, ha, "wrong"):
                    api.headers["Authorization"] = "Bearer " + token
                    self.assertEqual(
                        (await api.post(path, json=split)).status_code, 401
                    )
                api.headers["Authorization"] = "Bearer " + read
                self.assertEqual(
                    (await api.get("/v1/cameras")).json()["edit_cameras"], [ENTRY]
                )
                page = await api.get(
                    "/v1/activity",
                    params={
                        "camera": ENTRY,
                        "sound": True,
                        "label": "person",
                        "since": START.isoformat(),
                    },
                )
                self.assertTrue(page.json()["filtered"])
                api.headers["Authorization"] = "Bearer " + edit
                self.assertEqual((await api.get("/v1/cameras")).status_code, 401)

                async def post(data, status):
                    response = await api.post(path, json=data)
                    self.assertEqual(response.status_code, status, response.text)
                    self.assertEqual(response.headers["cache-control"], "no-store")
                    return response.json()

                await post(split, 409)  # active
                self.at(10000)
                self.writer.tick()
                await post(split, 409)  # stale
                split["expected"] = 4
                await post(split | {"target": str(visit)}, 422)
                result = await post(split, 200)
                await post(split, 409)  # lost reply
                merge = dict(
                    common,
                    action="merge",
                    expected=5,
                    target=result["visit_id"],
                    target_revision=1,
                )
                await post(merge | {"target_revision": 2}, 409)
                await post(merge | {"target": str(visit)}, 422)
                self.assertEqual(len(self.feed.detail(visit)["members"]), 2)
                await post(merge, 200)
                await post(merge, 409)
                (row,) = self.feed.activity(ENTRY, True)["items"]
                data = self.feed.detail(row["visit_id"])
                self.assertEqual(str(row["visit_id"]), result["visit_id"])
                self.assertEqual(len(data["observations"]), 3)
                self.assertEqual(len(data["moves"]), 3)
                self.assertEqual(data["revision"], 2)
                self.assertFalse(self.feed.publish_one(Mock()))

        asyncio.run(verify())

    def test_observation_limit_links_a_fresh_segment(self):
        from haven_camera.visits import MAX_OBSERVATIONS

        first = self.signal("original")
        for i in range(1, MAX_OBSERVATIONS):
            self.assertEqual(self.signal(str(i)), first)
        self.at(100)
        second = self.signal("continued")
        self.assertNotEqual(first, second)
        self.assertEqual(self.feed.detail(second)["previous_id"], first)
        closed = self.feed.detail(first)
        self.assertEqual(closed["end_reason"], "limit")
        self.assertEqual(len(closed["observations"]), MAX_OBSERVATIONS)
        self.at(10000)
        self.writer.tick()
        with self.assertRaisesRegex(ValueError, "invalid group size"):
            self.writer.move(
                None,
                source=second,
                expected=2,
                target=first,
                target_revision=closed["revision"],
            )
        self.assertEqual(self.feed.detail(first), closed)
        self.assertEqual(len(self.feed.detail(second)["members"]), 1)

    def test_long_visit_continues_but_reset_does_not(self):
        self.writer = self.start(policy=VisitPolicy(quiet_s=4, maximum_s=5))
        first = self.signal("a")
        self.at(3000)
        self.signal("b")
        self.at(5000)
        self.writer.tick()
        second = self.signal("c")
        self.assertEqual(self.feed.detail(first)["end_reason"], "limit")
        self.assertEqual(self.feed.detail(second)["previous_id"], first)
        third = self.signal("d", epoch=2)
        self.assertIsNone(self.feed.detail(third)["previous_id"])
        self.assertEqual(self.feed.detail(second)["end_reason"], "reset")
        self.signal("old", epoch=1)
        self.assertEqual(self.feed.detail(third)["revision"], 1)

    def test_competing_duplicate_triggers_and_restart_fence(self):
        barrier = Barrier(4)

        def send(_):
            with psycopg.connect(self.dsn, autocommit=True) as db:
                worker = VisitStore(db, ENTRY, 1, clock=self.now)
                worker.run_id = self.writer.run_id
                barrier.wait(timeout=5)
                return self.signal(OPAQUE, writer=worker)

        with ThreadPoolExecutor(4) as pool:
            visits = set(pool.map(send, range(4)))
        self.assertEqual(len(visits), 1)
        visit = visits.pop()
        self.assertEqual(self.feed.detail(visit)["revision"], 1)
        self.store.initialize()
        fresh = self.start()
        self.assertEqual(self.signal(OPAQUE, writer=fresh), visit)
        self.assertEqual(self.feed.detail(visit)["end_reason"], "restart")
        with self.assertRaises(RevisionConflict):
            self.signal("stale")
        self.assertFalse(self.feed.publish_one(Mock()))
        self.publish(1)
        with self.assertRaises(RevisionConflict):
            self.signal("a", writer=fresh)

    def test_members_can_be_split_and_rejoined_without_rewriting_facts(self):
        visit = self.signal("first")
        self.at(500)
        self.signal("second")
        self.at(10000)
        self.writer.tick()
        data = self.feed.detail(visit)
        key = data["observations"][1]["member_id"]
        other = self.writer.move(key, source=visit, expected=3)
        self.assertEqual(
            self.feed.detail(other)["observations"], data["observations"][1:]
        )
        self.assertEqual(self.signal("second"), other)
        with self.assertRaises(RevisionConflict):
            self.writer.move(
                key, source=other, expected=1, target=visit, target_revision=3
            )
        self.assertEqual(self.feed.detail(other)["revision"], 1)
        self.writer.move(key, source=other, expected=1, target=visit, target_revision=4)
        after = self.feed.detail(visit)
        self.assertEqual(after["members"], data["members"])
        self.assertEqual(after["observations"], data["observations"])
        self.assertEqual(len(after["moves"]), 2)
        self.assertEqual(self.feed.detail(other)["end_reason"], "merged")
        self.assertFalse(self.feed.publish_one(Mock()))


class FeedTests(VisitCase):
    def test_outbox_failure_rolls_back_everything(self):
        self.db.execute(
            "ALTER TABLE camera_visit_outbox ADD CONSTRAINT simulated_error CHECK (revision>1)"
        )
        with self.assertRaises(psycopg.errors.CheckViolation):
            self.signal("a")
        for table in ("visits", "visit_members", "observations", "visit_outbox"):
            self.assertEqual(
                self.db.execute(f"SELECT count(*) FROM camera_{table}").fetchone(), (0,)
            )
        self.db.execute(
            "ALTER TABLE camera_visit_outbox DROP CONSTRAINT simulated_error"
        )
        self.assertEqual(self.feed.detail(self.signal("a"))["revision"], 1)

    def test_retry_same_id_validate_authority_and_skip_expired(self):
        visit = self.signal(OPAQUE)
        broker = Mock(return_value=False)
        with self.assertRaises(OSError):
            self.feed.publish_one(broker)
        topic, payload = broker.call_args.args
        self.assertEqual(topic, TOPIC)
        self.assertEqual(broker.call_args.kwargs, {"qos": 1, "retain": False})
        msg = json.loads(payload)
        self.assertEqual(
            set(msg),
            {
                "schema_version",
                "event_id",
                "visit_id",
                "revision",
                "change",
                "camera",
                "observed_at",
            },
        )
        self.assertNotIn(OPAQUE, payload.decode())
        retry = VisitFeed(self.db, clock=self.now)
        self.assertFalse(retry.publish_one(broker))
        self.at(5000)
        broker.return_value = True
        self.assertTrue(retry.publish_one(broker))
        self.assertEqual(broker.call_args.args[1], payload)
        self.assertFalse(retry.publish_one(broker))
        self.assertEqual(retry.resolve(payload)["visit_id"], visit)
        for patch in (
            {"revision": 2},
            {"camera": DRIVE},
            {"extra": "x"},
            {"schema_version": 2},
            {"event_id": str(uuid4())},
            {"visit_id": str(uuid4())},
        ):
            self.assertIsNone(retry.resolve(json.dumps({**msg, **patch}).encode()))
        for bad in (b"", b"x" * 1025, b"null", b"{}"):
            self.assertIsNone(retry.resolve(bad))
        self.signal("new")
        self.assertIsNone(retry.resolve(payload))
        self.at(35000)
        self.assertFalse(retry.publish_one(broker))

    @unittest.skipUnless(
        os.getenv("HAVEN_CAMERA_TEST_MQTT_SOCKET"),
        "requires disposable Unix socket broker and mqtt extra",
    )
    def test_isolated_broker_round_trip(self):
        import paho.mqtt.client as mqtt

        received = Queue()
        ready = Event()
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport="unix")
        client.on_connect = lambda *_: client.subscribe(TOPIC, qos=1)
        client.on_subscribe = lambda *_: ready.set()
        client.on_message = lambda _client, _data, message: received.put(message)
        client.connect(os.environ["HAVEN_CAMERA_TEST_MQTT_SOCKET"])
        client.loop_start()
        try:
            self.assertTrue(ready.wait(3))
            visit = self.signal(OPAQUE)
            self.signal(OPAQUE)
            publish = mqtt_publisher(client)
            self.assertTrue(self.feed.publish_one(publish))
            self.assertFalse(self.feed.publish_one(publish))
            event = received.get(timeout=3)
            self.assertEqual((event.topic, event.qos, event.retain), (TOPIC, 1, False))
            self.assertEqual(self.feed.resolve(event.payload)["visit_id"], visit)
        finally:
            client.disconnect()
            client.loop_stop()

    def test_mqtt_receipt_and_settings_fence(self):
        first = self.signal("a")
        client = Mock()
        info = client.publish.return_value
        info.rc = 0
        info.is_published.return_value = True
        self.assertTrue(self.feed.publish_one(mqtt_publisher(client)))
        info.wait_for_publish.assert_called_once_with(timeout=2)
        payload = client.publish.call_args.args[1]
        self.assertEqual(self.feed.resolve(payload)["visit_id"], first)
        self.signal("b", writer=self.start(DRIVE))
        self.publish(1)
        self.assertIsNone(self.feed.resolve(payload))
        self.assertIsNone(self.feed.detail(first)["notice"])
        self.assertFalse(self.feed.publish_one(mqtt_publisher(client)))
        self.assertEqual(client.publish.call_count, 1)

    def test_no_lock_across_publish_or_duplicate_claim(self):
        self.signal("a")

        def publish(*args, **kwargs):
            with psycopg.connect(self.dsn, autocommit=True) as db:
                self.assertFalse(VisitFeed(db, clock=self.now).publish_one(Mock()))
            self.signal("b")
            return True

        self.assertTrue(self.feed.publish_one(publish))
        broker = Mock(return_value=True)
        self.assertTrue(self.feed.publish_one(broker))
        self.assertEqual(json.loads(broker.call_args.args[1])["revision"], 2)
        self.assertFalse(self.feed.publish_one(broker))

    def test_paging_catchup_includes_superseded_and_list_is_stable(self):
        first = self.signal("1")
        self.signal("2")
        second = self.signal("3", epoch=2)
        page = self.feed.changes(limit=2)
        self.assertEqual([i["revision"] for i in page["items"]], [1, 2])
        tail = self.feed.changes(after=page["next"])
        self.assertEqual([i["visit_id"] for i in tail["items"]], [first, second])
        self.assertIsNone(tail["next"])
        latest = self.feed.visits(ENTRY, limit=1)
        self.assertEqual(latest["items"][0]["visit_id"], second)
        self.signal("4", epoch=3)
        self.assertEqual(
            self.feed.visits(ENTRY, after=latest["next"])["items"][0]["visit_id"], first
        )
        with self.assertRaises(ValueError):
            self.feed.visits(DRIVE, after=latest["next"])

    @unittest.skipUnless(
        find_spec("fastapi") and find_spec("httpx"), "requires api,test"
    )
    def test_private_reads_only_with_injected_authority(self):
        import httpx
        from fastapi import Header, HTTPException

        from haven_camera.api import create_app

        def checked(authorization: str = Header("")):
            if authorization != "fixture":
                raise HTTPException(401)
            return self.feed

        visit = self.signal("a")

        async def verify():
            transport = httpx.ASGITransport(app=create_app(authorized_feed=checked))
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                path = f"/v1/visits/{visit}"
                for url in ("/v1/changes", "/v1/visits?camera=demo_entry", path):
                    self.assertEqual((await client.get(url)).status_code, 401)
                    result = await client.get(url, headers={"Authorization": "fixture"})
                    self.assertEqual(result.status_code, 200)
                    self.assertEqual(result.headers["cache-control"], "no-store")
                    self.assertIn(str(visit), result.text)
                client.headers["Authorization"] = "fixture"
                self.assertEqual(
                    (await client.get(f"/v1/visits/{uuid4()}")).status_code, 404
                )
                self.assertEqual(
                    (await client.get("/v1/changes?limit=101")).status_code, 422
                )
                self.assertEqual(
                    (await client.get(f"/v1/changes?after={uuid4()}")).status_code, 400
                )
                self.assertEqual((await client.post(path)).status_code, 405)

        asyncio.run(verify())


@unittest.skipUnless(EXTRAS, "requires detection extra")
class TrackVisitTests(VisitCase):
    def setUp(self):
        super().setUp()
        self.plane = Calibration(camera=ENTRY, sub=(960, 320), main=(1920, 640))
        self.record = TrackRecorder(self.writer, self.plane)
        self.tracker = Tracker(ENTRY)
        self.capture = Capture()
        self.capture.override["stream"] = (ENTRY, "main")
        self.matcher = Matcher()
        self.selector = FaceSelector(self.plane, self.capture, self.matcher)
        self.sub, _ = scene(0, object())
        self.sequence = 0

    def scan(self, ms, *boxes, epoch=1, gap=False):
        at = self.at(ms)
        self.sequence += 1
        sub = replace(
            self.sub,
            stream=(ENTRY, "sub"),
            epoch=epoch,
            sequence=self.sequence,
            observed_at=at,
            received_at=at,
            observed_ms=ms,
            uncertainty_ms=2,
        )
        if gap:
            self.update = self.tracker.gap(sub)
        else:
            self.update = self.tracker.update(
                Scan(sub.timestamp(), PRODUCER, "motion", 1, boxes)
            )
        self.selector.observe(self.update, sub)
        return self.record.observe(self.update)

    def decisions(self, *answers):
        async def select():
            self.matcher.match.side_effect = answers
            return await self.selector.resolve(deadline=deadline())

        return asyncio.run(select())

    def save(self, decision):
        return self.record.face(
            decision, model_revision="demo-model", gallery_revision="gallery-v2"
        )

    def review_scene(self, *answers):
        from haven_camera.evidence import EvidenceStore
        from haven_camera.settings import Media

        self.draft.cameras[0].media = Media(save_stills=True, save_clips=True)
        self.inventory.sources[0].allow_stills = True
        self.inventory.sources[0].allow_clips = True
        self.inventory.reserve_bytes = 8192
        self.publish(1)
        self.writer = VisitStore(self.db, ENTRY, 2, clock=self.now)
        self.writer.recover()
        self.record = TrackRecorder(self.writer, self.plane)
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.files = EvidenceStore(
            self.db,
            self.root,
            self.inventory,
            2,
            clock=self.now,
            visit_run=self.writer.run_id,
        )
        self.scan(0, SEAM)
        self.photos = []
        for i, answer in enumerate(answers, 1):
            if i > 1 and answer == KNOWN:
                self.scan(200 * i, gap=True)
                self.scan(200 * i + 50, SEAM)
            self.visit = self.scan(200 * i + 100, SEAM)
            (decision,) = self.decisions(answer)
            owner = self.save(decision)
            if decision.crop:
                frame = asyncio.run(self.capture.aligned(decision.sub, tolerance_ms=80))
                args = {"current": self.capture.current, "track_id": decision.key[0]}
                self.photos.append(
                    self.files.save_still(
                        frame,
                        (owner,),
                        crop=decision.crop,
                        thumbnail=True,
                        known=answer == KNOWN,
                        **args,
                    )
                )
                if len(self.photos) == 1:
                    first = replace(
                        frame, epoch=1, observed_at=self.now(), duration_ms=100
                    )
                    second = replace(
                        first,
                        observed_ms=first.observed_ms + 100,
                        observed_at=self.now() + timedelta(milliseconds=100),
                    )
                    member = self.feed.detail(self.visit)["members"][0]["member_id"]
                    self.files.save_clip((first, second), (member,), **args)
        self.assertFalse(self.offers())
        self.writer.finish_replay()

    def offers(self):
        from haven_camera import visit_review

        return visit_review.offers(
            self.feed,
            self.root,
            ENTRY,
            self.visit,
            self.feed.detail(self.visit)["revision"],
        )

    def review(self, offer, action, person=None, request=None, **kwargs):
        from haven_camera import visit_review

        body = visit_review.Command(
            camera=ENTRY,
            action=action,
            person_id=person,
            request_id=request or uuid4(),
            expected_revision=offer["revision"],
            evidence_id=offer["proof"],
            **kwargs,
        )
        return visit_review.apply(
            self.feed, self.root, self.visit, offer["evidence_id"], body
        )

    @unittest.skipUnless(find_spec("av"), "requires video extra")
    def test_review_best_available_once_and_dismissal_survives_restart(self):
        self.review_scene(
            {"outcome": "no_face", "reason": "too_small"},
            {**MISS, "passes_review_floor": False, "quality": 0.5},
            MISS,
            {**MISS, "quality": 0.91},
        )
        (best,) = self.offers()
        self.assertEqual(best["evidence_id"], self.photos[-1].id)
        blob = next(self.root.rglob(best["evidence_id"].hex + ".blob"))
        blob.write_bytes(b"broken")
        with self.assertRaises(RevisionConflict):
            self.review(best, "label", uuid4())
        (second,) = self.offers()
        self.assertEqual(second["evidence_id"], self.photos[1].id)
        self.review(second, "dismiss")
        self.store.initialize()
        self.assertFalse(self.offers())
        self.assertIn("dismissed", str(self.feed.detail(self.visit)))
        self.assertFalse(self.feed.detail(self.visit)["notice"])
        with self.assertRaises(RevisionConflict):
            self.review(second, "label", uuid4())

    @unittest.skipUnless(find_spec("av"), "requires video extra")
    def test_review_poor_missing_expired_and_erased(self):
        self.review_scene({**MISS, "quality": 0.5, "passes_review_floor": False}, MISS)
        (item,) = self.offers()
        forgotten = uuid4()
        self.files.erase_profile(forgotten)
        with self.assertRaises(RevisionConflict):
            self.review(item, "label", forgotten)
        self.files.erase(item["evidence_id"])
        self.assertFalse(self.offers())
        with self.assertRaises(RevisionConflict):
            self.review(item, "dismiss")
        self.at(1000 * 86400 * 90)
        self.assertFalse(self.offers())

    @unittest.skipUnless(find_spec("av"), "requires video extra")
    def test_later_identification_correction_and_erasure_over_backup(self):
        from haven_camera import visit_history

        self.review_scene(MISS, KNOWN)
        (item,) = self.offers()
        self.assertEqual(item["evidence_id"], self.photos[-1].id)
        person = uuid4()
        with self.assertRaises(RevisionConflict):
            self.review(item, "label", person)
        self.review(item, "correct", person)
        self.assertNotIn(str(KNOWN["person_id"]), str(self.feed.detail(self.visit)))
        self.assertFalse(
            self.feed.activity(ENTRY, True, person_id=KNOWN["person_id"])["items"]
        )
        self.assertTrue(self.feed.activity(ENTRY, True, person_id=person)["items"])
        self.files.erase_profile(KNOWN["person_id"])
        self.assertTrue(self.feed.activity(ENTRY, True, person_id=person)["items"])
        tables = (
            "visit_cursor",
            "visits",
            "visit_faces",
            "visit_reviews",
            "visit_outbox",
            "evidence",
            "evidence_erased",
            "erased_profiles",
        )
        for table in tables:
            self.db.execute(f"CREATE TEMP TABLE backup_{table} AS TABLE camera_{table}")
        blobs = {file: file.read_bytes() for file in self.root.rglob("*.blob")}
        self.assertEqual(len(blobs), 5)
        self.files.erase_profile(person)
        self.files.erase_profile(person)
        self.assertFalse(self.offers())
        self.assertFalse(list(self.root.rglob("*.blob")))
        self.assertNotIn(str(person), str(self.feed.detail(self.visit)))
        point = self.root / "history.gz"
        visit_history.checkpoint(self.db, point)
        for table in reversed(tables):
            if table != "visits":
                self.db.execute(f"DELETE FROM camera_{table}")
        for table in tables:
            if table == "visits":
                self.db.execute(
                    "UPDATE camera_visits SET revision=(SELECT revision FROM backup_visits)"
                )
            else:
                self.db.execute(f"INSERT INTO camera_{table} TABLE backup_{table}")
        for file, data in blobs.items():
            file.write_bytes(data)
            file.chmod(0o600)
        self.files.restore_history(point)
        self.assertIsNone(self.feed.detail(self.visit))
        self.assertFalse(list(self.root.rglob("*.blob")))
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM camera_visit_reviews").fetchone(),
            (0,),
        )
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM camera_erased_profiles").fetchone(),
            (2,),
        )

    @unittest.skipUnless(
        find_spec("av") and find_spec("fastapi"), "requires video and api extras"
    )
    def test_private_owner_review_authorities_and_stale_request(self):
        from fastapi.testclient import TestClient

        from haven_camera.service import reads, review_application

        self.review_scene(MISS)
        read, review, erase = ("a" * 48, "b" * 48, "c" * 48)
        path = f"/v1/visits/{self.visit}/reviews"
        self.assertEqual(TestClient(reads(self.dsn, read)).get(path).status_code, 404)
        with self.assertRaises(ValueError):
            review_application(
                self.dsn,
                read,
                review_token=read,
                erase_token=erase,
                media_root=self.root,
                inventory=self.inventory,
            )
        client = TestClient(
            review_application(
                self.dsn,
                read,
                review_token=review,
                erase_token=erase,
                media_root=self.root,
                inventory=self.inventory,
            )
        )
        headers = {"Authorization": "Bearer " + review}
        params = {"camera": ENTRY, "revision": self.feed.detail(self.visit)["revision"]}
        self.assertEqual(
            client.get(
                path, params=params, headers={"Authorization": "Bearer " + read}
            ).status_code,
            401,
        )
        (item,) = client.get(path, params=params, headers=headers).json()
        url = path + "/" + item["evidence_id"]
        body = {
            "camera": ENTRY,
            "action": "label",
            "person_id": str(uuid4()),
            "expected_revision": 0,
            "evidence_id": item["proof"],
            "request_id": str(uuid4()),
        }
        self.assertEqual(
            client.post(
                url, headers=headers, json=body | {"action": "add_reference"}
            ).status_code,
            422,
        )
        receipt = client.post(url, headers=headers, json=body)
        self.assertEqual(receipt.status_code, 200)
        self.assertEqual(
            client.post(url, headers=headers, json=body).json(), receipt.json()
        )
        for change in (
            {"phone": str(uuid4())},
            {"request_id": str(uuid4())},
            {"camera": DRIVE},
        ):
            self.assertEqual(
                client.post(url, headers=headers, json=body | change).status_code, 409
            )
        self.assertEqual(self.offers()[0]["revision"], 1)
        target = {"person_id": body["person_id"]}
        self.assertEqual(
            client.post("/v1/erase-profile", headers=headers, json=target).status_code,
            401,
        )
        erased = client.post(
            "/v1/erase-profile",
            headers={"Authorization": "Bearer " + erase},
            json=target,
        )
        self.assertEqual(erased.json(), {"erased": body["person_id"]})
        self.assertFalse(self.offers())
        self.assertEqual(client.post(url, headers=headers, json=body).status_code, 409)

    @unittest.skipUnless(find_spec("av"), "requires video extra")
    def test_competing_reviews_and_expired_correction(self):
        from haven_camera import visit_review

        self.review_scene(MISS)
        (item,) = self.offers()
        ready = Barrier(2)

        def choose(person):
            command = visit_review.Command(
                camera=ENTRY,
                request_id=uuid4(),
                action="label",
                person_id=person,
                expected_revision=0,
                evidence_id=item["proof"],
            )
            with psycopg.connect(self.dsn, autocommit=True) as db:
                ready.wait(timeout=5)
                try:
                    visit_review.apply(
                        VisitFeed(db, clock=self.now),
                        self.root,
                        self.visit,
                        item["evidence_id"],
                        command,
                    )
                    return True
                except RevisionConflict:
                    return False

        with ThreadPoolExecutor(max_workers=2) as workers:
            self.assertEqual(sum(workers.map(choose, [uuid4(), uuid4()])), 1)
        (latest,) = self.offers()
        self.assertEqual(latest["revision"], 1)
        self.at(1000 * 86400 * 90)
        self.assertFalse(self.offers())
        with self.assertRaises(RevisionConflict):
            self.review(latest, "correct", uuid4())

    @unittest.skipUnless(find_spec("av"), "requires video extra")
    def test_conflicting_views_do_not_prompt_for_an_earlier_miss(self):
        self.review_scene(MISS, {"outcome": "uncertain", "reason": "conflicting_views"})
        self.assertFalse(self.offers())

    def test_forgotten_person_cannot_return_in_a_late_match(self):
        from haven_camera.evidence import EvidenceStore

        self.scan(0, SEAM)
        visit = self.scan(200, SEAM)
        (known,) = self.decisions(KNOWN)
        with tempfile.TemporaryDirectory() as root:
            files = EvidenceStore(
                self.db, Path(root), self.inventory, 1, clock=self.now
            )
            files.erase_profile(known.result.person_id)
            with self.assertRaises(StaleFrame):
                self.save(known)
        self.assertNotIn(str(known.result.person_id), str(self.feed.detail(visit)))

    def test_profile_erasure_cuts_paths_across_continuations_and_pending_writes(self):
        from haven_camera.evidence import EvidenceStore

        self.writer = self.start(
            inventory=self.inventory,
            policy=VisitPolicy(settle_s=1, quiet_s=2, maximum_s=3, reorder_s=1),
        )
        self.record = TrackRecorder(self.writer, self.plane)
        self.scan(0, SEAM, RIGHT)
        first = self.scan(200, SEAM, RIGHT)
        known, _ = self.decisions(KNOWN, MISS)
        self.save(known)

        def paths(visit):
            revision = self.feed.detail(visit)["revision"]
            return self.feed.paths(ENTRY, visit, revision)["items"]

        for ms in range(400, 3600, 200):
            second = self.scan(ms, SEAM, RIGHT)
        self.assertNotEqual(first, second)
        for visit in (first, second):
            self.assertEqual(len(paths(visit)), 2)
        with tempfile.TemporaryDirectory() as root:
            files = EvidenceStore(
                self.db, Path(root), self.inventory, 1, clock=self.now
            )
            files.erase_profile(known.result.person_id)
        for ms in range(3600, 6800, 200):
            third = self.scan(ms, SEAM, RIGHT)
        self.assertNotEqual(third, second)
        self.writer.finish_replay()
        for visit in (first, second, third):
            (other,) = paths(visit)
            self.assertTrue(all(p["x"] > 0.8 for p in other["points"]))
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM camera_member_paths").fetchone(), (3,)
        )

    def test_two_people_selected_timestamps_and_reversible_grouping(self):
        self.assertIsNone(self.scan(0, SEAM, RIGHT))
        visit = self.scan(200, SEAM, RIGHT)
        self.assertEqual(self.record.observe(self.update), visit)
        # Each new person gets one early view. Only later batches can
        # supply different selected timestamps from the same set of scans.
        poor = {"outcome": "no_face", "reason": "small_crop"}
        early = self.decisions(poor, poor)
        self.assertEqual([d.sub.sequence for d in early], [2, 2])
        self.scan(400, SEAM, RIGHT)
        self.scan(600, SEAM, RIGHT)
        known, miss = self.decisions({**KNOWN, "index": 1}, MISS)
        self.assertEqual([d.key for d in early], [known.key, miss.key])
        self.assertTrue(self.save(known))
        self.assertFalse(self.save(known))
        self.assertTrue(self.save(miss))
        data = self.feed.detail(visit)
        self.assertTrue(
            self.feed.activity(
                ENTRY, True, person_id=known.result.person_id, outcome="identified"
            )["items"]
        )
        self.assertFalse(
            self.feed.activity(
                ENTRY, True, person_id=known.result.person_id, outcome="unmatched"
            )["items"]
        )
        self.assertEqual(data["revision"], 3)
        members = {r["member_id"]: r["track_id"] for r in data["members"]}
        self.assertEqual(set(members.values()), {known.key[0], miss.key[0]})
        rows = [r for r in data["observations"] if r["decision"]]
        self.assertEqual(len(rows), 2)
        for r, d in zip(rows, (known, miss), strict=True):
            self.assertEqual((members[r["member_id"]], r["segment"]), d.key)
            self.assertEqual(r["sequence"], d.sub.sequence)
            self.assertEqual(r["observed_at"], d.sub.observed_at)
            self.assertEqual(r["main_timing"]["observed_ms"], d.main.observed_ms)
            self.assertEqual(r["main_timing"]["epoch"], 3)
            self.assertEqual(r["decision"]["outcome"], d.result.outcome)
            self.assertEqual(r["crop"], list(d.crop))
            self.assertEqual(r["gallery_revision"], "gallery-v2")
        self.assertEqual(rows[0]["sequence"], 3)
        self.assertEqual(rows[1]["sequence"], 4)
        self.at(9000)
        self.writer.tick()
        other = self.writer.move(rows[1]["member_id"], source=visit, expected=4)
        self.assertNotIn(str(known.result.person_id), str(self.feed.detail(other)))
        self.assertNotIn("unmatched", str(self.feed.detail(visit)))
        self.writer.move(
            rows[1]["member_id"],
            source=other,
            expected=1,
            target=visit,
            target_revision=5,
        )
        self.assertEqual(data["observations"], self.feed.detail(visit)["observations"])

    @unittest.skipUnless(find_spec("av"), "requires video extra")
    def test_recording_requires_exact_committed_owner_frame_and_writer(self):
        from haven_camera.evidence import EvidenceStore, Unavailable
        from haven_camera.settings import Media, Retention

        self.draft.cameras[0].media = Media(
            save_stills=True, save_clips=True, unidentified=Retention(seconds=1)
        )
        self.inventory.sources[0].allow_stills = True
        self.inventory.sources[0].allow_clips = True
        self.inventory.reserve_bytes = 8192
        self.publish(1)
        self.writer = VisitStore(self.db, ENTRY, 2, clock=self.now)
        self.writer.recover()
        self.record = TrackRecorder(self.writer, self.plane)
        self.scan(0, SEAM, RIGHT)
        visit = self.scan(200, SEAM, RIGHT)
        miss, known = self.decisions(MISS, KNOWN)
        owner = self.save(miss)
        other = self.save(known)
        obs = next(
            o
            for o in self.feed.detail(visit)["observations"]
            if o["decision_id"] == owner
        )
        member = obs["member_id"]
        frame = asyncio.run(self.capture.aligned(miss.sub, tolerance_ms=80))
        with tempfile.TemporaryDirectory() as root:
            files = EvidenceStore(
                self.db,
                Path(root),
                self.inventory,
                2,
                clock=self.now,
                visit_run=self.writer.run_id,
            )
            args = {"current": self.capture.current, "track_id": miss.key[0]}
            for change in (
                {"owners": (other,)},
                {"owners": (member,)},
                {"owners": (owner, other)},
                {"picture": replace(frame, sequence=frame.sequence + 1)},
                {"crop": (0, 0, 32, 32)},
                {"known": True},
                {"track_id": known.key[0]},
            ):
                with self.assertRaises(Unavailable):
                    files.save_still(
                        **(
                            dict(picture=frame, owners=(owner,), crop=miss.crop, **args)
                            | change
                        )
                    )
            first = replace(frame, epoch=1, observed_at=self.now(), duration_ms=100)
            second = replace(
                first,
                observed_ms=first.observed_ms + 100,
                observed_at=self.now() + timedelta(milliseconds=100),
            )
            for invalid in ((owner,), (member, other)):
                with self.assertRaises(Unavailable):
                    files.save_clip((first, second), invalid, **args)
            self.assertFalse(list(Path(root).rglob("*.blob")))
            files.save_still(frame, (owner,), crop=miss.crop, thumbnail=True, **args)
            files.save_clip((first, second), (member,), **args)
            self.assertEqual(len(self.feed.detail(visit)["face_evidence"]), 2)
            self.at(1275)
            self.assertEqual(files.sweep().removed, 2)
            self.assertFalse(self.feed.detail(visit)["face_evidence"])
            self.assertEqual(len(self.feed.detail(visit)["clips"]), 1)
            self.writer.recover()
            with self.assertRaises(Unavailable):
                files.save_clip((first, second), (member,), **args)

    def test_absent_bad_and_stale_faces_never_become_unknown(self):
        self.scan(0, SEAM)
        visit = self.scan(200, SEAM)
        self.assertIsNone(self.feed.detail(visit)["observations"][0]["decision"])
        (poor,) = self.decisions({"outcome": "no_face", "reason": "too_small"})
        for fake in (
            replace(poor, key=(poor.key[0], 99)),
            replace(poor, sub=replace(poor.sub, observed_ms=20)),
            replace(poor, main=replace(poor.main, observed_ms=400)),
        ):
            with self.assertRaises(StaleFrame):
                self.save(fake)
        with self.assertRaises(ValueError):
            self.save(replace(poor, result=Reply(outcome="unmatched")))
        self.save(poor)
        self.scan(400, SEAM)
        (known,) = self.decisions(KNOWN)
        with self.assertRaises(ValueError):
            self.save(replace(known, crop=None))
        self.scan(600, gap=True)
        self.scan(800, SEAM)
        self.scan(1000, SEAM)
        resumed = self.update.associations[0].identity_key
        self.assertEqual(known.key[0], resumed[0])
        self.assertNotEqual(known.key[1], resumed[1])
        with self.assertRaises(StaleFrame):
            self.save(known)
        data = self.feed.detail(visit)
        self.assertNotIn("unmatched", str(data))
        self.assertNotIn(str(known.result.person_id), str(data))
        self.assertEqual(data["observations"][0]["decision"]["reason"], "too_small")
        self.assertIn("gap", [o["kind"] for o in data["observations"]])
        self.assertIsNone(data["observations"][-1]["decision"])

    @unittest.skipUnless(find_spec("av"), "requires video extra")
    def test_history_sweep_fences_media_and_retries_interrupted_unlink(self):
        from unittest.mock import patch

        from haven_camera.evidence import EvidenceStore, Unavailable
        from haven_camera.settings import Media, VisitHistory

        self.draft.cameras[0].media = Media(save_stills=True)
        self.inventory.sources[0].allow_stills = True
        self.inventory.reserve_bytes = 8192
        self.inventory.visit_history = VisitHistory(
            days=1, visits_per_camera=1, changes=1
        )
        self.publish(1)
        self.writer = VisitStore(self.db, ENTRY, 2, clock=self.now)
        self.writer.recover()
        self.record = TrackRecorder(self.writer, self.plane)
        self.scan(0, SEAM)
        visit = self.scan(200, SEAM)
        (decision,) = self.decisions(MISS)
        self.save(decision)
        (row,) = self.feed.detail(visit)["observations"]
        owner, peer = row["decision_id"], uuid4()
        main = asyncio.run(self.capture.aligned(decision.sub, tolerance_ms=80))
        with tempfile.TemporaryDirectory() as root:
            files = EvidenceStore(
                self.db, Path(root), self.inventory, 2, clock=self.now
            )

            def save(*owners):
                return files.save_still(
                    main,
                    owners,
                    current=self.capture.current,
                    thumbnail=True,
                    track_id=decision.key[0],
                    crop=decision.crop,
                )

            only, shared = save(owner), save(owner, peer)
            self.at(10000)
            self.signal("newer")
            self.at(320000)
            self.writer.tick()
            with (
                patch("haven_camera.evidence.Volume.remove", side_effect=OSError),
                self.assertRaises(OSError),
            ):
                files.sweep()
            self.assertIsNone(self.feed.detail(visit))
            with self.assertRaises(Unavailable):
                save(owner)
            self.assertEqual(files.reconcile().removed, 2)
            for key in (only.id, only.thumbnail):
                self.assertFalse((files._root / (key.hex + ".blob")).exists())
            for key in (shared.id, shared.thumbnail):
                self.assertTrue(files.read(key, camera=ENTRY, owner=peer))
                with self.assertRaises(Unavailable):
                    files.read(key, camera=ENTRY, owner=owner)
            self.assertEqual(
                self.db.execute(
                    "SELECT count(*) FROM camera_evidence_erased WHERE scope='evidence' AND id=ANY(%s)",
                    ([only.id, only.thumbnail],),
                ).fetchone(),
                (2,),
            )

    @unittest.skipUnless(find_spec("av"), "requires video extra")
    def test_media_links_require_exact_selected_crop_track_and_time(self):
        from haven_camera.evidence import EvidenceStore
        from haven_camera.settings import Media

        self.draft.cameras[0].media = Media(save_stills=True)
        self.inventory.sources[0].allow_stills = True
        self.inventory.reserve_bytes = 8192
        self.publish(1)
        self.writer = VisitStore(self.db, ENTRY, 2, clock=self.now)
        self.writer.recover()
        self.record = TrackRecorder(self.writer, self.plane)
        self.scan(0, SEAM)
        visit = self.scan(200, SEAM)
        (decision,) = self.decisions(MISS)
        self.save(decision)
        (row,) = self.feed.detail(visit)["observations"]
        owner = row["decision_id"]
        main = asyncio.run(self.capture.aligned(decision.sub, tolerance_ms=80))
        with tempfile.TemporaryDirectory() as root:
            files = EvidenceStore(
                self.db, Path(root), self.inventory, 2, clock=self.now
            )

            def save(frame, track=decision.key[0], crop=decision.crop):
                return files.save_still(
                    frame,
                    (owner,),
                    current=self.capture.current,
                    track_id=track,
                    crop=crop,
                )

            good = save(main)
            save(main, track=uuid4())
            save(main, crop=(10, 10, 90, 90))
            save(
                replace(main, observed_at=main.observed_at + timedelta(milliseconds=1))
            )
            save(replace(main, epoch=main.epoch + 1))
            (link,) = self.feed.detail(visit)["face_evidence"]
            self.assertEqual(
                (link["evidence_id"], link["decision_id"]), (good.id, owner)
            )
            self.assertEqual(
                set(link), {"evidence_id", "decision_id", "kind", "expires_at"}
            )
            files.erase_owner(owner)
            self.assertEqual(self.feed.detail(visit)["face_evidence"], [])

    @unittest.skipUnless(
        all(find_spec(name) for name in ("av", "fastapi", "httpx")),
        "requires video,api,test",
    )
    def test_private_bytes_recheck_membership_revision_and_media(self):
        import httpx
        from test_evidence import decode

        from haven_camera.evidence import EvidenceStore
        from haven_camera.service import reads
        from haven_camera.settings import Media

        self.draft.cameras[0].media = Media(save_stills=True, save_clips=True)
        self.inventory.sources[0].allow_stills = self.inventory.sources[
            0
        ].allow_clips = True
        self.inventory.reserve_bytes = 8192
        self.publish(1)
        self.writer = VisitStore(self.db, ENTRY, 2, clock=self.now)
        self.writer.recover()
        self.record = TrackRecorder(self.writer, self.plane)
        self.scan(0, SEAM)
        visit = self.scan(200, SEAM)
        (decision,) = self.decisions(MISS)
        self.save(decision)
        detail = self.feed.detail(visit)
        (obs,) = detail["observations"]
        member = obs["member_id"]
        main = asyncio.run(self.capture.aligned(decision.sub, tolerance_ms=80))
        first = replace(main, observed_at=self.now(), epoch=1, duration_ms=100)
        second = replace(
            first,
            observed_ms=first.observed_ms + 100,
            observed_at=self.now() + timedelta(milliseconds=100),
        )
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        files = EvidenceStore(self.db, root, self.inventory, 2, clock=self.now)
        kwargs = {"current": self.capture.current, "track_id": decision.key[0]}
        face = files.save_still(
            main, (obs["decision_id"],), crop=decision.crop, thumbnail=True, **kwargs
        )
        clip = files.save_clip([first, second], (member,), **kwargs)
        mixed = files.save_clip([first, second], (member, uuid4()), **kwargs)
        (ref,) = self.feed.detail(visit)["clips"]
        self.assertEqual((ref["evidence_id"], ref["member_id"]), (clip.id, member))

        async def verify():
            transport = httpx.ASGITransport(
                app=reads(self.dsn, "a" * 48, media_root=root)
            )
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                url = f"/v1/visits/{visit}/evidence/"
                params = {"camera": ENTRY, "revision": detail["revision"]}
                for path in (
                    "/v1/cameras",
                    "/v1/activity?camera=demo_entry&sound=false",
                    "/v1/recap",
                    url + str(clip.id),
                ):
                    self.assertEqual(
                        (await client.get(path, params=None)).status_code, 401
                    )
                client.headers["Authorization"] = "Bearer " + "a" * 48
                for key in (face.id, face.thumbnail, clip.id):
                    response = await client.get(url + str(key), params=params)
                    self.assertEqual(response.headers["cache-control"], "no-store")
                    self.assertEqual(response.status_code, 200)
                    if key == clip.id:
                        self.assertEqual(len(decode(response.content)), 2)
                    else:
                        self.assertTrue(response.content.startswith(b"\x89PNG"))
                for key, change in (
                    (mixed.id, {}),
                    (clip.id, {"camera": DRIVE}),
                    (face.id, {"revision": 99}),
                ):
                    result = await client.get(url + str(key), params=params | change)
                    self.assertEqual(result.status_code, 404)
                files.erase(face.id)
                self.assertEqual(
                    (
                        await client.get(url + str(face.thumbnail), params=params)
                    ).status_code,
                    404,
                )
                self.draft.cameras[0].media.save_clips = False
                self.publish(2)
                self.assertEqual(
                    (await client.get(url + str(clip.id), params=params)).status_code,
                    404,
                )

        asyncio.run(verify())

    def test_delayed_decision_cannot_extend_an_expired_visit(self):
        self.scan(0, SEAM)
        visit = self.scan(200, SEAM)
        (known,) = self.decisions(KNOWN)
        self.at(10000)
        with self.assertRaises(StaleFrame):
            self.save(known)
        self.writer.tick()
        data = self.feed.detail(visit)
        self.assertEqual(data["last_at"], known.sub.observed_at)
        self.assertEqual(data["state"], "closed")
        self.assertIsNone(data["observations"][0]["decision"])

    def test_ongoing_scan_loss_marks_a_new_sensor_visit_once(self):
        self.assertIsNone(self.scan(0, gap=True))
        visit = self.signal("bell", "doorbell")
        self.scan(200, gap=True)
        self.scan(400, gap=True)
        detail = self.feed.detail(visit)
        self.assertEqual(detail["last_at"], START)
        signal, gap = detail["observations"]
        self.assertEqual(signal["kind"], "ha")
        self.assertEqual((gap["kind"], gap["sequence"]), ("gap", 2))

    def test_disappearance_timeout_exit_and_reset(self):
        self.scan(0, SEAM, RIGHT)
        visit = self.scan(200, SEAM, RIGHT)
        row = self.tracker.exit(self.update.tracks[0].track_id)
        self.record.end(row)
        self.scan(400)
        self.scan(2300)
        self.assertEqual(
            {m["end_reason"] for m in self.feed.detail(visit)["members"]},
            {"exit", "timeout"},
        )
        self.assertIsNone(self.scan(2400, SEAM, epoch=2))
        self.assertEqual(self.feed.detail(visit)["end_reason"], "reset")
        self.assertNotEqual(self.scan(2600, SEAM, epoch=2), visit)

    def test_restart_ends_tracks_no_stale_publication(self):
        self.scan(0, SEAM)
        visit = self.scan(200, SEAM)
        (known,) = self.decisions(KNOWN)
        self.writer.recover()
        with self.assertRaises(StaleFrame):
            self.save(known)
        with self.assertRaises(StaleFrame):
            self.scan(400, SEAM)
        self.assertFalse(self.feed.publish_one(Mock()))
        self.assertEqual(self.feed.detail(visit)["members"][0]["end_reason"], "restart")

    @unittest.skipUnless(find_spec("av"), "requires video")
    def test_recap_preview_needs_an_available_single_owner_clip(self):
        from haven_camera.evidence import EvidenceStore
        from haven_camera.settings import Media
        from haven_camera.video import Picture

        self.draft.cameras[0].media = Media(save_clips=True)
        self.inventory.sources[0].allow_clips = True
        self.inventory.reserve_bytes = 8192
        self.publish(1)
        self.writer = VisitStore(self.db, ENTRY, 2, clock=self.now)
        self.writer.recover()
        self.record = TrackRecorder(self.writer, self.plane)
        self.scan(0, box(0.5, "animal"))
        visit = self.scan(200, box(0.5, "animal"))
        (member,) = self.feed.detail(visit)["members"]

        first = Picture(
            (ENTRY, "main"),
            1,
            1,
            200,
            self.now(),
            self.now(),
            2,
            self.capture.session,
            1920,
            640,
            bytes(1920 * 640 * 3),
            100,
        )
        second = replace(first, sequence=2, observed_ms=300, observed_at=self.at(300))

        def available(clips=True):
            (item,) = self.feed.recap(
                ENTRY, START, self.now(), sound=False, clips=clips
            )["items"]
            return item["preview"]

        with tempfile.TemporaryDirectory() as root:
            files = EvidenceStore(
                self.db, Path(root), self.inventory, 2, clock=self.now
            )

            def save(*owners):
                return files.save_clip(
                    [first, second],
                    owners,
                    current=self.capture.current,
                    track_id=member["track_id"],
                )

            save(member["member_id"], uuid4())
            self.assertFalse(available())
            clip = save(member["member_id"])
            self.assertTrue(available())
            self.assertFalse(available(False))
            files.erase(clip.id)
            self.assertFalse(available())

    def test_animal_recap_never_aligns_or_matches_a_face(self):
        cat = replace(box(0.3, "animal"), animal_type="cat")
        for ms in range(0, 3000, 200):
            visit = self.scan(ms, cat)
        self.assertFalse(self.decisions())
        self.assertFalse(self.capture.calls)
        self.matcher.match.assert_not_called()
        self.assertEqual(self.feed.detail(visit)["face_evidence"], [])
        self.signal("ha", "animal")
        self.writer.signal(
            1,
            Signal("sound", "knock", 0.9),
            self.now(),
            source="mic",
            producer="fixture",
        )
        self.writer.signal(
            1,
            Signal("ha", "contact", ha_state="off"),
            self.now(),
            source="end",
            producer="fixture",
        )
        self.signal("other", "animal", writer=self.start(DRIVE))
        end = self.at(3000)
        items = self.feed.recap(ENTRY, START, end, sound=False, clips=False)["items"]
        self.assertEqual([r["animal_type"] for r in items], [None, "cat", "cat", "cat"])
        self.assertEqual({r["visit_id"] for r in items}, {visit})
        self.assertFalse(any(r["preview"] or "decision" in r for r in items))
        rows = self.feed.recap(
            ENTRY, items[0]["observed_at"], end, sound=True, clips=True
        )
        self.assertEqual({r["label"] for r in rows["items"]}, {"animal", "knock"})
        earlier = self.feed.recap(
            ENTRY, START, items[0]["observed_at"], sound=True, clips=True
        )
        self.assertEqual(len(earlier["items"]), 3)
        with self.assertRaises(ValueError):
            self.feed.recap(
                ENTRY, START, end + timedelta(days=1), sound=True, clips=False
            )

    def test_nonperson_compact_heartbeat_and_no_face_work(self):
        for ms in range(0, 3200, 200):
            visit = self.scan(ms, box(0.3, "vehicle"), box(0.7, "animal"))
        data = self.feed.detail(visit)
        self.assertEqual(len(data["members"]), 2)
        self.assertEqual(data["revision"], 3)
        self.assertEqual(len(data["observations"]), 6)
        self.assertFalse(self.decisions())
        self.assertFalse(self.matcher.match.called)
