"""Upgrade a populated HC-25 schema alongside a new display. Synthetic HA only."""
import asyncio
from uuid import uuid4

from selene_agent.utils.device_registry import device_registry as registry
from tests import test_display_management as management
from tests import test_room_audio as audio
from tests.test_device_registry import pool  # noqa: F401
from tests.test_display_alerts import BELL, instant
from tests.test_display_streams import (GATE, VIDEO, cameras, choose, document,
                                        open_player, paths)  # noqa: F401
from tests.test_displays import DISPLAY, FIRST, LAMP, add, display
from tests.test_pairing import client  # noqa: F401
from tests.test_editor import CAT, OPEN, unlocked
from tests.test_publication import SAVE
from tests.test_rooms import ha, pair  # noqa: F401


async def test_upgrade_and_fresh_pairing_during_room_activity(pool, client, cameras):
    uid, tablet = await display(client)
    phone = audio.Endpoint(client, *await pair(client))
    motion = "binary_sensor.hall"
    add(cameras, BELL[1], "on")
    add(cameras, motion, "off", device_class="motion")
    assert await registry.assign_display(uid, "d", [motion, LAMP, BELL[1]], [LAMP], [BELL])
    assert await registry.set_manager(uid, phone.id)
    assert await registry.set_audio(uid, True, [], None)
    assert await registry.set_audio(phone.id, False, [uid], None)
    before = (await client.get(DISPLAY, headers=tablet)).json()
    assignment = before["assignment"]
    receiver = audio.Endpoint(client, uid, tablet)
    receiver.assignment = assignment
    assert (await receiver.beat()).json() == {"action": "idle"}
    targets = await audio.inventory(phone)
    report = dict(assignment=assignment, grant_id=before["management"], reported=management.VISUAL)
    assert (await client.post(management.REPORT, headers=tablet, json=report)).status_code == 200
    row = (await management.inventory(client, phone.auth))[str(uid)]
    change = await client.post(f"{management.LIST}/{uid}", headers=phone.auth, json=management.edit(row))
    assert change.status_code == 202

    # Remove only the post-HC-25 columns in the fixture's private schema.
    schema = await pool.fetchval("SELECT current_schema()")
    assert schema.startswith("test_pairing_")
    await pool.execute(f"""ALTER TABLE {schema}.paired_devices
        DROP COLUMN dashboard, DROP COLUMN dashboard_revision, DROP COLUMN dashboard_streams,
        DROP COLUMN setup_hash, DROP COLUMN editor_hash, DROP COLUMN editor_until,
        DROP COLUMN editor_cameras""")
    await registry.ensure_schema()
    assert (await client.get(DISPLAY, headers=tablet)).json() == before

    # Same label, separate assignment and grants. The new tablet can only see the lamp.
    second, fresh = await display(client)
    setup = document(LAMP)
    setup["area_id"] = "k"
    saved = await client.post(SAVE, headers=await unlocked(client, fresh), json=setup)
    assert saved.status_code == 200
    other = (await client.get(DISPLAY, headers=fresh)).json()
    assert other["assignment"] != assignment and not other["management"] and not other["alerts"]
    assert [r["entity_id"] for r in other["entities"]] == [LAMP]
    assert not other["entities"][0]["controllable"]

    proof = await unlocked(client, tablet)
    assert (await client.post(CAT, headers=proof, json={"cameras_only": True})).status_code == 200
    assert (await choose(client, proof)).status_code == 200
    assert (await client.delete(OPEN, headers=proof)).status_code == 204
    assert (await choose(client, proof)).status_code == 403
    assert (await client.post(SAVE, headers=proof, json=document(GATE, assignment=assignment))).status_code == 403
    proof = await unlocked(client, tablet)
    assert (await client.post(SAVE, headers=proof, json=document(GATE, assignment=assignment))).status_code == 409
    assert (await choose(client, proof)).status_code == 200
    migration = document(GATE, motion, LAMP, BELL[1], assignment=assignment)
    migration["dashboard"]["tiles"][2].update(actions=["power"], label="Desk")
    assert (await client.post(SAVE, headers=proof, json=migration)).status_code == 200
    assert (await client.delete(OPEN, headers=proof)).status_code == 204
    assert (await client.post(CAT, headers=proof, json={})).status_code == 403
    opened = dict(assignment=assignment, revision=1, entity_id=GATE, local_opt_in=True)
    stream = await open_player(client, tablet, opened)
    segment = stream + (await paths(client, tablet, stream))[-1]
    assert (await client.get(segment, headers=tablet)).content == VIDEO
    assert (await client.get(segment, headers=fresh)).status_code == 403

    # Two presentation edits race while the first layout, audio route and phone edit are active.
    variants = [migration | dict(revision=1, dashboard=migration["dashboard"] | dict(header=header))
                for header in ("thin", "scenic")]
    results = await asyncio.gather(*(client.post(SAVE, headers=tablet, json=v) for v in variants))
    assert sorted(r.status_code for r in results) == [200, 409]
    winner = next(r.json() for r in results if r.status_code == 200)
    command = dict(assignment=assignment, revision=1, entity_id=LAMP, expected_updated=FIRST,
                   expected_area="d", power=True)
    assert (await client.post(DISPLAY, headers=tablet, json=command)).status_code == 409
    assert (await client.get(segment, headers=tablet)).status_code == 409
    cameras.fail = True
    assert (await client.get(DISPLAY, headers=tablet)).status_code == 502
    cameras.fail = False
    await registry.ensure_schema()
    cameras.states[BELL[1]]["attributes"]["last_triggered"] = instant()
    room = (await client.get(DISPLAY, headers=tablet)).json()
    assert room["dashboard"] == winner["dashboard"] and room["revision"] == 2
    assert room["assignment"] == assignment and room["management"] == report["grant_id"]
    camera, wake, light, bell = room["entities"]
    assert camera["camera_mode"] == "stream" and camera["stream_since_revision"] == 1
    assert wake["kind"] == "motion" and "stream_since_revision" not in wake
    assert light["actions"] == ["power"] and bell["alert_source"]
    alert_url = f"{DISPLAY}/{assignment}/alerts"
    event, = (await client.get(alert_url, headers=tablet)).json()["events"]
    assert event["kind"] == "doorbell" and not event["camera"]
    assert (await client.post(management.REPORT, headers=tablet, json=report)).json()["pending"] == management.EDIT
    play = str(uuid4())
    assert (await audio.send(phone, targets, play)).status_code == 200
    assert (await receiver.beat()).json()["action"] == "fetch"
    assert (await receiver.fetch(play)).content == audio.WAVE
    assert (await receiver.beat(play_id=play, state="ready")).json()["action"] == "play"
    await receiver.beat(play_id=play, state="stopped")
    resumed = await open_player(client, tablet, opened | dict(revision=2))
    assert (await client.get(resumed + "master.m3u8", headers=tablet)).status_code == 200
    assert await registry.revoke(uid)
    for path in (DISPLAY, alert_url, resumed + "master.m3u8"):
        assert (await client.get(path, headers=tablet)).status_code == 401
    assert (await receiver.beat()).status_code == 401
    assert (await client.get(DISPLAY, headers=fresh)).json() == other
    assert not cameras.calls
