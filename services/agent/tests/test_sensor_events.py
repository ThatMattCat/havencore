"""Tests for the autonomy sensor-event normalizer."""
from __future__ import annotations

import pytest

from selene_agent.autonomy import sensor_events


# --- Topic parsing -------------------------------------------------------

def test_parse_topic_vehicle_kind():
    assert sensor_events.parse_topic("haven/vehicle/identified") == ("vehicle", "identified")


def test_parse_topic_rejects_deeper_paths():
    assert sensor_events.parse_topic("haven/vehicle/trigger/camera.x") is None


def test_parse_topic_rejects_non_haven_prefix():
    assert sensor_events.parse_topic("home/door/state") is None


def test_parse_topic_rejects_unknown_domain():
    assert sensor_events.parse_topic("haven/foobar/something") is None


# --- Topic schema fallthrough --------------------------------------------

@pytest.mark.asyncio
async def test_normalize_returns_none_for_non_haven_topic():
    out = await sensor_events.normalize("home/door/state", {"state": "open"})
    assert out is None


@pytest.mark.asyncio
async def test_normalize_passthrough_for_undefined_domain_kind():
    """Every allowed domain produces a SensorEvent with its zone and the
    payload kept as sent."""
    sensor_events.get_zone_cache().set_for_test({
        "camera.driveway": ("driveway", "Driveway"),
    })
    payload = {
        "event_id": "v-1",
        "camera": "camera.driveway",
        "plate": "ABC123",
    }
    out = await sensor_events.normalize("haven/vehicle/unknown", payload)
    assert out is not None
    se = out["sensor_event"]
    assert se["domain"] == "vehicle"
    assert se["kind"] == "unknown"
    assert se["zone"] == "driveway" and se["zone_label"] == "Driveway"
    assert se["camera_entity"] == "camera.driveway" and se["event_id"] == "v-1"
    assert se["subject"] is None and se["snapshot_url"] is None
    assert se["raw"] == payload


@pytest.mark.asyncio
async def test_normalize_handles_non_dict_payload():
    """Some publishers may emit a JSON string or scalar; the normalizer must
    not crash and should wrap the value into raw.value."""
    sensor_events.get_zone_cache().set_for_test({})
    out = await sensor_events.normalize("haven/motion/detected", "ping")
    assert out is not None
    assert out["sensor_event"]["raw"] == {"value": "ping"}


# --- Zone cache fuzzy match ----------------------------------------------

@pytest.mark.asyncio
async def test_zone_lookup_falls_back_to_camera_prefix():
    """Some publishers may send a bare slug ('front_door') instead of the
    full HA entity ('camera.front_door'); the cache should still match."""
    sensor_events.get_zone_cache().set_for_test({
        "camera.front_door": ("front_door", "Front Door"),
    })
    zone, label = await sensor_events.get_zone_cache().lookup("front_door")
    assert zone == "front_door"
    assert label == "Front Door"
