"""Synthetic onsets, tracks and revisions. No microphone or camera access."""

import asyncio
import unittest
from datetime import timedelta
from unittest.mock import patch
from uuid import uuid4

from test_settings_store import PostgresCase
from test_visits import ENTRY, EXTRAS, START

from haven_camera.domain import Signal
from haven_camera.microphone import Microphone, Window
from haven_camera.replay import FakeClock
from haven_camera.settings import Audio, Region, redacted_template, resolve
from haven_camera.settings_io import SettingsError
from haven_camera.sound_context import SoundGroups, SoundStamp
from haven_camera.visit_feed import VisitFeed
from haven_camera.visits import VisitStore

if EXTRAS:
    from haven_camera.detection import Scan
    from haven_camera.tracking import Tracker
    from haven_camera.tracking_replay import PRODUCER, box
    from haven_camera.video import Timestamp
    from haven_camera.visit_tracks import TrackRecorder


class GroupTests(unittest.TestCase):
    def setUp(self):
        self.groups = SoundGroups()

    def onset(self, mic, end, label="knock", area="porch"):
        audio = Audio(enabled=True, microphone=mic, area=area, classes=[label])
        return self.groups.assign(audio, label, end)

    def test_intersection_not_chained_and_reordered_by_a_hop(self):
        group = self.onset("middle", 2480)
        self.assertEqual(self.onset("first", 2000), group)
        self.assertEqual(self.onset("last", 2960), group)
        self.assertNotEqual(self.onset("touching", 2975), group)
        self.groups.expire(3975)
        self.assertEqual(len(self.groups.recent), 1)
        self.groups.expire(5000)
        self.assertFalse(self.groups.recent)

    def test_one_per_input_area_and_class_no_ambiguous_bridge(self):
        first = self.onset("left", 2000)
        second = self.onset("left", 3440)
        self.assertNotIn(self.onset("right", 2480), (first, second))
        other = [
            self.onset("far", 2000, area="garden"),
            self.onset("unknown", 2000, area=None),
            self.onset("another", 2000, area=None),
            self.onset("side", 2000, label="impact"),
            self.onset("left", 2000),
        ]
        self.assertEqual(len({first, second, *other}), 7)

    def test_no_extra_payload_in_stamp(self):
        with self.assertRaises(ValueError):
            SoundStamp(end_ms=1234, group_id=uuid4(), shared_playback=True, samples=[0])

    def test_zone_excludes_edges_and_concave_cutout(self):
        zone = Region(polygon=[[0, 0], [1, 0], [1, 1], [0.5, 0.5], [0, 1]])
        self.assertTrue(zone.contains(0.5, 0.25))
        for point in ((0.5, 0.75), (0.5, 0.5), (0.5, 0), (1, 0.5), (0.75, 0.75)):
            self.assertFalse(zone.contains(*point))


@unittest.skipUnless(EXTRAS, "requires detection extra")
class ContextTests(PostgresCase):
    def setUp(self):
        super().setUp()
        camera = self.draft.cameras[0]
        camera.audio.enabled = True
        camera.audio.microphone = "entry_mic"
        camera.audio.area = "porch"
        camera.audio.zone = "path"
        self.publish(0)
        self.clock = FakeClock(START)
        self.feed = VisitFeed(self.db, clock=self.clock.now)
        self.writer = VisitStore(self.db, ENTRY, 1, clock=self.clock.now)
        self.writer.recover()
        self.mic = Microphone(camera.audio)
        self.tracker = Tracker(ENTRY)
        self.recorder = TrackRecorder(self.writer)
        self.vehicle = box(0.5, "vehicle")

    def scan(self, ms, *boxes, epoch=1, error=1, gap=False):
        observed = START + timedelta(milliseconds=ms)
        self.clock.advance_to(max(ms, self.clock.monotonic_ms()))
        stamp = Timestamp(
            (ENTRY, "sub"),
            epoch,
            ms,
            ms,
            observed,
            self.clock.now(),
            error,
            self,
        )
        if gap:
            update = self.tracker.gap(stamp)
        else:
            update = self.tracker.update(Scan(stamp, PRODUCER, "motion", 1, boxes))
        return self.recorder.observe(update)

    def onset(self, label="impact", *, end=975, start=0, epoch=1):
        self.clock.advance_to(end + 300)
        with (
            patch("haven_camera.microphone.millis", return_value=end + 300),
            patch("haven_camera.microphone.utcnow", self.clock.now),
        ):
            self.mic._accept(
                Window(end_ms=end, flag="clear", scores={label: 0.89}), epoch, start
            )
            asyncio.run(self.mic.drain(self.writer))
        return self.feed.visits(ENTRY)["items"][0]["visit_id"]

    def status(self, visit):
        (context,) = self.feed.detail(visit)["sound_context"]
        self.assertIsNone(context["sighting_id"])
        self.assertIsNone(context["offset_ms"])
        return context["status"]

    def test_impact_near_vehicle_preserves_facts_through_split_and_merge(self):
        # Only the vehicle is in the configured path. No association by class.
        outside = box(0.85)
        self.scan(200, outside, self.vehicle)
        visit = self.scan(400, outside, self.vehicle)
        self.assertEqual(visit, self.onset())
        detail = self.feed.detail(visit)
        sound = next(o for o in detail["observations"] if o["kind"] == "sound")
        vehicle = next(o for o in detail["observations"] if o["label"] == "vehicle")
        self.assertEqual(sound["observed_at"], START + timedelta(milliseconds=487.5))
        self.assertEqual(sound["received_at"], START + timedelta(milliseconds=1275))
        self.assertEqual(
            sound["timing"],
            {
                "observed_ms": 487.5,
                "placement_ms": 487.5,
                "upstream_delay_ms": None,
                "shared_playback": True,
            },
        )
        self.assertEqual(
            detail["sound_context"],
            [
                {
                    "sound_id": sound["id"],
                    "status": "nearby",
                    "sighting_id": vehicle["id"],
                    "offset_ms": -87.5,
                }
            ],
        )
        self.assertIsNone(sound["box"])
        self.assertIsNone(sound["decision"])
        self.assertNotEqual(sound["member_id"], vehicle["member_id"])
        self.clock.advance_to(10000)
        self.writer.tick()
        split = self.writer.move(
            sound["member_id"],
            source=visit,
            expected=self.feed.detail(visit)["revision"],
        )
        self.assertEqual(self.status(split), "sound_only")
        self.assertFalse(self.feed.detail(visit)["sound_context"])
        self.writer.move(
            sound["member_id"],
            source=split,
            expected=1,
            target=visit,
            target_revision=self.feed.detail(visit)["revision"],
        )
        self.store.initialize()
        self.writer.recover()
        merged = self.feed.detail(visit)
        self.assertEqual(merged["sound_context"], detail["sound_context"])
        self.assertEqual(merged["observations"], detail["observations"])
        self.assertIsNone(merged["notice"])

    def test_off_screen_knock_and_ha_edge_do_not_create_a_visible_visitor(self):
        visit = self.onset("knock")
        self.writer.signal(
            1, Signal("ha", "person"), START, source="motion", producer="ha/v1"
        )
        self.scan(1300, self.vehicle)
        self.scan(1500, self.vehicle)
        self.assertEqual(self.status(visit), "sound_only")
        detail = self.feed.detail(visit)
        self.assertEqual(
            sorted(o["label"] for o in detail["observations"]),
            ["knock", "person", "vehicle"],
        )
        self.assertEqual(sum(bool(m["track_id"]) for m in detail["members"]), 1)
        self.assertFalse(detail["face_evidence"])

    def test_two_possible_subjects_withhold_the_link(self):
        other = box(0.66)
        self.scan(200, self.vehicle, other)
        self.scan(400, self.vehicle, other)
        self.assertEqual(self.status(self.onset()), "ambiguous")

    def test_delayed_video_revises_context_using_original_zone_and_sample_time(self):
        visit = self.onset()
        self.assertEqual(self.status(visit), "sound_only")
        self.scan(250, self.vehicle, box(0.85))
        self.assertEqual(self.scan(500, self.vehicle, box(0.85)), visit)
        detail = self.feed.detail(visit)
        (link,) = detail["sound_context"]
        self.assertEqual((link["status"], link["offset_ms"]), ("nearby", 12.5))
        self.draft.cameras[0].audio.zone = None
        self.publish(1)
        self.assertEqual(self.feed.detail(visit)["sound_context"], [link])

    def test_nearby_gap_withholds_the_link(self):
        self.scan(200, self.vehicle)
        self.scan(400, self.vehicle)
        self.scan(600, gap=True)
        self.assertEqual(self.status(self.onset()), "gap")

    def test_frame_uncertainty_extends_beyond_the_window(self):
        self.scan(700, self.vehicle)
        self.scan(970, self.vehicle, error=6)
        self.assertEqual(self.status(self.onset()), "uncertain")

    def test_unknown_video_delay_withholds_the_link(self):
        self.scan(200, self.vehicle)
        self.scan(400, self.vehicle, error=None)
        self.assertEqual(self.status(self.onset()), "uncertain")

    def test_reset_inside_a_window_and_old_epoch_cannot_link(self):
        self.scan(50, self.vehicle)
        old = self.scan(100, self.vehicle)
        self.scan(200, self.vehicle, epoch=2)
        self.scan(400, self.vehicle, epoch=2)
        new = self.onset(start=160, epoch=2)
        self.assertNotEqual(new, old)
        self.assertFalse(self.feed.detail(old)["sound_context"])
        self.assertEqual(self.status(new), "uncertain")

    def test_old_unstamped_sound_and_invalid_payload(self):
        self.scan(200, self.vehicle)
        self.scan(400, self.vehicle)
        visit = self.writer.signal(
            1,
            Signal("sound", "knock", 0.9),
            self.clock.now(),
            source="entry_mic",
            producer="fixture",
        )
        self.assertEqual(self.status(visit), "uncertain")
        with self.assertRaises(ValueError):
            self.writer.signal(
                1,
                Signal("ha", "motion"),
                self.clock.now(),
                source="edge",
                producer="fixture",
                sound_stamp=SoundStamp(
                    end_ms=975, group_id=uuid4(), shared_playback=True
                ),
            )

    def test_zone_must_exist_and_no_restore_or_export_of_shared_area(self):
        self.store.mark_good(1)
        audio = self.draft.cameras[0].audio
        self.assertNotIn("area", redacted_template(self.draft)["cameras"][0]["audio"])
        audio.zone = "other"
        with self.assertRaisesRegex(SettingsError, "audio.zone"):
            resolve(self.draft, self.inventory)
        audio.zone = "path"
        audio.area = None
        self.publish(1)
        with self.assertRaisesRegex(SettingsError, "explicit review"):
            self.store.restore(2, self.inventory, {})
