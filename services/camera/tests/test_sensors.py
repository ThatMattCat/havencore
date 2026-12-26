"""Camera sensors from Home Assistant: discovery, state changes and event rules."""

import asyncio
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from haven_camera import live
from haven_camera.sensors import apply, candidates, slug, websocket_url


def entity(entity_id, device, key=None, unique="x", platform="reolink", disabled=None):
    return {
        "entity_id": entity_id,
        "device_id": device,
        "translation_key": key,
        "unique_id": unique,
        "platform": platform,
        "disabled_by": disabled,
    }


DEVICES = [
    {"id": "d1", "name": "Front Duo 3", "model": "Reolink Duo 3 PoE", "configuration_url": "https://10.0.0.20:443"},
    {"id": "d2", "name": "Porch", "name_by_user": "Side door", "model": "Other", "configuration_url": None},
    {"id": "d3", "name": "Thermostat", "configuration_url": "http://10.0.0.9"},
]
ENTITIES = [
    entity("camera.front_clear", "d1", "main"),
    entity("camera.front_fluent", "d1", "sub"),
    entity("camera.front_snapshots", "d1", "snapshots_main", disabled="integration"),
    entity("binary_sensor.front_motion", "d1", None, "abc_0_motion"),
    entity("binary_sensor.front_person", "d1", "person", "abc_0_person"),
    entity("binary_sensor.front_vehicle", "d1", "vehicle", "abc_0_vehicle"),
    entity("binary_sensor.front_animal", "d1", "animal", "abc_0_pet"),
    entity("binary_sensor.front_linger", "d1", "linger_person", "abc_0_linger_person_1"),
    entity("binary_sensor.front_crossline", "d1", "crossline_person", "abc_0_crossline_person_1"),
    entity("binary_sensor.front_visitor", "d1", "visitor", "abc_0_visitor"),
    entity("camera.porch", "d2", None, platform="generic"),
    entity("sensor.thermostat", "d3", None, platform="other"),
]


class Discovery(unittest.TestCase):
    def test_reolink_camera_brings_its_sensors(self):
        front, porch = candidates(DEVICES, ENTITIES)
        self.assertEqual(front["name"], "Front Duo 3")
        self.assertEqual(front["address"], "10.0.0.20")
        self.assertEqual(
            front["sensors"],
            {
                "motion": "binary_sensor.front_motion",
                "person": "binary_sensor.front_person",
                "vehicle": "binary_sensor.front_vehicle",
                "animal": "binary_sensor.front_animal",
            },
        )
        self.assertEqual(front["extra"], ["binary_sensor.front_crossline", "binary_sensor.front_linger"])
        self.assertTrue(front["usable"])
        self.assertEqual(porch["name"], "Side door")
        self.assertFalse(porch["usable"])
        self.assertTrue(porch["reason"])

    def test_pet_is_the_animal_sensor_and_disabled_is_ignored(self):
        rows = [
            entity("camera.a_clear", "d1", "main"),
            entity("camera.a_fluent", "d1", "sub"),
            entity("binary_sensor.a_pet", "d1", "pet", "u_0_pet"),
            entity("binary_sensor.a_person", "d1", "person", "u_0_person", disabled="user"),
        ]
        (camera,) = candidates(DEVICES[:1], rows)
        self.assertEqual(camera["sensors"], {"animal": "binary_sensor.a_pet"})

    def test_names_and_addresses(self):
        self.assertEqual(slug("Backyard Left Cam"), "backyard_left_cam")
        self.assertEqual(slug("  Façade #2 "), "fa_ade_2")
        self.assertEqual(websocket_url("https://ha.example:8123/api"), "wss://ha.example:8123/api/websocket")
        self.assertEqual(websocket_url("http://10.0.0.5:8123"), "ws://10.0.0.5:8123/api/websocket")
        self.assertEqual(websocket_url(""), "")

    def test_state_messages(self):
        states = {}
        self.assertEqual(apply(states, {"a": {"s.one": {"s": "off"}, "s.two": {"s": "on"}}}),
                         [("s.one", "off"), ("s.two", "on")])
        self.assertEqual(apply(states, {"c": {"s.one": {"+": {"s": "on", "lc": 1}}}}), [("s.one", "on")])
        # An attribute-only change is not a state change.
        self.assertEqual(apply(states, {"c": {"s.one": {"+": {"a": {"x": 1}}}}}), [])
        self.assertEqual(apply(states, {"r": ["s.two"]}), [("s.two", None)])
        self.assertEqual(states, {"s.one": "on"})


class FakeFeed:
    def __init__(self):
        self.states = {}

    def on(self, name):
        return self.states.get(name) == "on"

    def down_for(self):
        return 0.0

    def want(self, _):
        pass


class Rules(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # `live` reads its folders and times from the environment once, when
        # it is first imported, and another test module may have imported it
        # before this one. So the values are set on the module, per test.
        self.media = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.media, True)
        for name, value in (("MEDIA", self.media), ("EVENTS", self.media / "events"), ("QUIET_MS", 15000)):
            patch = mock.patch.object(live, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.state = live.State()
        self.state.feed = FakeFeed()
        self.cam = live.Cam(
            self.state,
            {
                "id": "front",
                "address": "10.0.0.20",
                "sensors": {"person": "s.person", "vehicle": "s.vehicle", "motion": "s.motion"},
                "extra": ["s.linger"],
            },
        )
        self.set = self.state.feed.states.__setitem__

    async def settle(self):
        if self.cam.finishing:
            await asyncio.gather(*self.cam.finishing)

    async def test_motion_and_rules_do_not_open_an_event(self):
        self.set("s.motion", "on")
        self.set("s.linger", "on")
        self.cam.tick(1000)
        self.assertIsNone(self.cam.event)
        self.assertFalse(self.cam.detecting())

    async def test_person_opens_motion_extends_and_quiet_closes(self):
        self.set("s.person", "on")
        self.cam.tick(100_000)
        event = self.cam.event
        self.assertEqual(event.source, "sensors")
        self.assertEqual(event.trigger_ms - event.t0, 30000)
        self.cam.tick(104_000)
        self.set("s.person", "off")
        self.cam.tick(105_000)
        self.set("s.motion", "on")
        self.cam.tick(118_000)  # 13 s of quiet, then motion
        self.set("s.motion", "off")
        self.cam.tick(119_000)
        self.cam.tick(133_000)  # 14 s after the motion ended
        self.assertIs(self.cam.event, event)
        self.cam.tick(134_500)
        self.assertIsNone(self.cam.event)
        await self.settle()
        data = json.loads((self.media / "events" / event.id / "event.json").read_text())
        self.assertEqual(data["closed"], "quiet")
        self.assertEqual(data["labels"], {"person": 1})
        self.assertEqual(data["trigger"]["source"], "sensors")
        self.assertEqual(
            [(s["kind"], s["on"], s["off"]) for s in data["trigger"]["sensors"]],
            [("person", 30000, 35000), ("motion", 48000, 49000)],
        )

    async def test_a_sensor_that_stays_on_ends_at_the_maximum(self):
        self.set("s.vehicle", "on")
        self.cam.tick(0)
        first = self.cam.event
        self.cam.tick(live.MAX_EVENT_MS + 1)
        self.cam.tick(live.MAX_EVENT_MS + 2)
        # The sensor is still on, so the next event starts at once.
        self.assertIsNot(self.cam.event, first)
        self.assertIsNotNone(self.cam.event)
        await self.settle()

    async def test_no_sensor_or_no_home_assistant_means_the_fluent_detector(self):
        self.cam.row = {**self.cam.row, "sensors": {"motion": "s.motion"}}
        self.assertTrue(self.cam.detecting())
        self.cam.row = {**self.cam.row, "sensors": {"person": "s.person"}}
        self.assertFalse(self.cam.detecting())
        self.state.feed.down_for = lambda: live.HA_FALLBACK_S + 1
        self.assertTrue(self.cam.detecting())
        self.state.feed = None
        self.assertTrue(self.cam.detecting())


if __name__ == "__main__":
    unittest.main()
