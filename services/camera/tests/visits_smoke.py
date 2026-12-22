"""Check the agent projections against the disposable camera supervisor."""

import asyncio
import sys
from dataclasses import replace
from datetime import datetime, timezone
from uuid import uuid4

import httpx
from fastapi import FastAPI
from selene_agent.api import camera_setup, camera_visits, pairing
from selene_agent.utils.device_registry import Device


async def check_streams(client):
    """Use both agent paths against the same isolated worker."""
    dashboard = "/camera-setup"
    setup = "/companion/pairing/camera-setup"
    health = "/companion/pairing/visits/health"
    query = {"camera": "demo_stream"}
    base = dict(query, expected=1, schema_version=1)
    client.headers = {
        "X-HavenCore-Dashboard": "camera-setup",
        "Origin": "https://agent",
    }
    catalog = await client.get(dashboard)
    for private in ("low_feed", "high_feed", "stream_pair", "never_echo", "rtsp://"):
        assert private not in catalog.text
    (row,) = catalog.json()["cameras"]
    assert row["adapter"] == "rtsp" and row["main"] and row["health"] is None
    draft = row["draft"]
    test = dict(base, action="test", draft=draft, role="main")
    assert (await client.post(dashboard, json=test)).json()["width"] == 128
    client.headers = {"Authorization": "Bearer fixture"}
    assert (await client.get(setup, params=query)).json()["camera"]["draft"] == draft
    probe = await client.post(setup, json=test | {"role": "sub"})
    assert probe.json() == dict(
        query, schema_version=1, role="sub", width=96, height=64
    )
    trial = dict(base, action="preview", name="trial", draft=draft)
    approval = (await client.post(setup, json=trial)).json()
    assert (await client.get(health, params=query)).json()["status"] == "paused"
    trial.update(action="publish", review=approval["review"])
    assert (await client.post(setup, json=trial)).json()["revision"] == 2
    for _ in range(50):
        status = (await client.get(health, params=query)).json()
        if status["status"] == "running" and status["stream"]["scans"] > 0:
            break
        await asyncio.sleep(0.2)
    else:
        raise AssertionError("no RTSP scan")
    pause = dict(base, expected=2, action="pause")
    assert (await client.post(setup, json=pause)).json()["revision"] == 3
    assert (await client.get(health, params=query)).json()["status"] == "paused"
    print(
        "Generated RTSP on isolated bridge, both setup paths, CPU scans and pause passed."
    )


async def main():
    camera_visits._ROOT = "http://127.0.0.1:6070/v1"
    app = FastAPI()
    app.include_router(camera_setup.router)
    app.include_router(camera_visits.dashboard)
    app.include_router(pairing.router)
    phone = Device(
        uuid4(),
        "Sample",
        datetime.now(timezone.utc),
        None,
        False,
        visit_cameras=["demo_entry"],
        config_cameras=["demo_entry"],
    )

    async def authenticate(secret):
        return phone if secret == "fixture" else None

    pairing.device_registry.authenticate = authenticate
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://agent"
    ) as client:
        if sys.argv[1:] == ["rtsp"]:
            phone = replace(
                phone, config_cameras=["demo_stream"], visit_cameras=["demo_stream"]
            )
            return await check_streams(client)
        if sys.argv[1:] == ["recovered"]:
            # Camera backups have no authority over current agent grants.
            client.headers = {"Authorization": "Bearer fixture"}
            query = {"camera": "demo_entry"}
            visits = "/companion/pairing/visits"
            setup = "/companion/pairing/camera-setup"
            phone = replace(phone, config_cameras=[])
            assert (await client.get(setup, params=query)).status_code == 403
            health = (await client.get(visits + "/health", params=query)).json()
            assert health["status"] == "paused" and "stream" not in health
            (row,) = (await client.get(visits, params=query)).json()["items"]
            path = visits + "/" + row["visit_id"]
            result = await client.get(path, params=query)
            assert (
                result.status_code == 200
                and "no-store" in result.headers["cache-control"]
            )
            assert "person" in result.json()["labels"] and "alarm" not in result.text
            assert "moves" not in result.json() and "revision" not in result.json()
            phone = replace(phone, visit_cameras=[])
            assert (await client.get(path, params=query)).status_code == 403
            print("Recovered history respected separate setup, visit and sound grants.")
            return

        for path, headers in (
            ("/camera-visits", {"X-HavenCore-Dashboard": "camera-visits"}),
            ("/companion/pairing/visits", {"Authorization": "Bearer fixture"}),
        ):
            client.headers = headers
            access = (await client.get(path + "/access")).json()
            assert access["visit_cameras"] == ["demo_entry"]
            query = {"camera": "demo_entry"}
            health = (await client.get(path + "/health", params=query)).json()
            assert health["backend"] == "cpu" and health["stream"]["scans"] > 0
            if "Authorization" in headers:
                assert not {"recognition", "audio", "storage", "broker"}.intersection(
                    health
                )
            else:
                assert health["recognition"]["rejections"] == {"lighting": 1}
                assert health["storage"] == "ok"
            recap = (await client.get(path + "/recap", params=query)).json()
            assert recap["visits"] == 1 and recap["by_label"]["animal"] == 1
            assert recap["encounters"] and not recap["partial"]
            if "Authorization" in headers:
                assert "alarm" not in recap["by_label"]
            page = (await client.get(path, params=query)).json()
            (item,) = page["items"]
            result = await client.get(path + "/" + item["visit_id"], params=query)
            detail = result.json()
            assert "person" in item["labels"] and item["labels"] == detail["labels"]
            assert all(
                k not in result.text
                for k in (
                    "source_event_id",
                    "sound_context",
                    "sound_group_id",
                    "main_timing",
                )
            )
            if "Authorization" in headers:
                assert "alarm" not in result.text and "revision" not in detail
                assert "edit_cameras" not in access and "moves" not in detail
            else:
                assert detail["revision"] > 0
                assert access["edit_cameras"] == ["demo_entry"]
                params = query | {"zone": "path", "label": "person"}
                assert (await client.get(path, params=params)).json()["items"]
                params["zone"] = "elsewhere"
                assert not (await client.get(path, params=params)).json()["items"]
        # Only the synthetic dashboard can change the grouping, after closure.
        path = "/camera-visits/" + item["visit_id"]
        dashboard = {
            "X-HavenCore-Dashboard": "camera-visits",
            "Origin": "https://agent",
        }
        client.headers = dashboard
        for _ in range(30):
            detail = (await client.get(path, params=query)).json()
            if detail["state"] == "closed":
                break
            await asyncio.sleep(0.5)
        assert detail["state"] == "closed"
        # Exercise the scoped question against real spatial facts and the
        # observation feed. Keep the synthetic phone separate from the editor.
        client.headers = {"Authorization": "Bearer fixture"}
        answer = await client.post(
            "/companion/pairing/visits/ask",
            json=dict(
                query,
                schema_version=1,
                question="Show people in the path zone in the last 10 minutes",
            ),
        )
        assert (
            answer.status_code == 200 and "no-store" in answer.headers["cache-control"]
        )
        (source,) = answer.json()["sources"]
        assert source["visit_id"] == item["visit_id"]
        assert source["zone_event"] in ("dwell", "stop")
        assert "alarm" not in answer.text and "revision" not in answer.text
        print("Private history cited the matching path event without sound access.")
        client.headers = dashboard
        signal = next(o for o in detail["observations"] if o["label"] == "doorbell")
        edit = dict(
            query,
            schema_version=1,
            expected=detail["revision"],
            action="split",
            member_id=signal["member_id"],
        )
        result = await client.post(path + "/move", json=edit)
        assert result.status_code == 200
        assert (await client.post(path + "/move", json=edit)).status_code == 409
        merge = dict(
            query,
            schema_version=1,
            expected=1,
            action="merge",
            target=detail["visit_id"],
            target_revision=detail["revision"] + 1,
        )
        move = "/camera-visits/" + result.json()["visit_id"] + "/move"
        assert (await client.post(move, json=merge)).status_code == 200
        restored = (await client.get(path, params=query)).json()
        assert (
            restored["observations"] == detail["observations"]
            and len(restored["moves"]) == 2
        )

        client.headers = {
            "X-HavenCore-Dashboard": "camera-setup",
            "Origin": "https://agent",
        }
        setup = "/camera-setup"
        catalog = (await client.get(setup)).json()
        (camera,) = catalog["cameras"]
        assert camera["id"] == "demo_entry"
        draft = camera["draft"]
        draft.update(min_score=0.75, listen=False)
        assert draft["geometry"]["zones"][0]["id"] == "path"
        draft["geometry"]["lines"] = [
            {"id": "gate", "points": [[0.3, 0.1], [0.3, 0.9]]}
        ]
        draft["geometry"]["masks"] = [
            {"id": "window", "polygon": [[0.8, 0], [1, 0], [1, 1], [0.8, 1]]}
        ]
        request = dict(
            query,
            action="preview",
            expected=catalog["revision"],
            schema_version=1,
            name="trial",
            draft=draft,
        )
        preview = (await client.post(setup, json=request)).json()
        assert preview["after"]["min_score"] == 0.75
        assert preview["mask_changed"] and not preview["keep_readers"]
        assert preview["replay"]["after"]["masked"] == 9
        assert preview["replay"]["after"]["facts"][0]["line"] == "gate"
        request.update(action="publish", review=preview["review"])
        assert (await client.post(setup, json=request)).json()["revision"] == 2
        assert (await client.post(setup, json=request)).status_code == 409
        current = (await client.get(setup)).json()["cameras"][0]
        assert (
            current["draft"]["geometry"] == draft["geometry"] and current["masks"] == 2
        )
        pause = dict(query, action="pause", expected=2, schema_version=1)
        assert (await client.post(setup, json=pause)).json()["revision"] == 3
        assert (await client.get(setup)).json()["cameras"][0]["health"] is None

        client.headers = {"Authorization": "Bearer fixture"}
        paused = (
            await client.get("/companion/pairing/visits/health", params=query)
        ).json()
        assert paused["status"] == "paused" and "stream" not in paused
        setup = "/companion/pairing/camera-setup"
        catalog = (await client.get(setup, params=query)).json()
        assert catalog["history"] == [2, 1] and catalog["revision"] == 3
        assert catalog["camera"]["draft"] == draft
        assert "health" not in catalog["camera"]
        request.update(action="preview", expected=3, name="phone")
        del request["review"]
        request["replay"] = {"axis": "x", "offset": 0.5, "reverse": True}
        request["draft"]["capture"]["detect_fps"] = 3
        preview = (await client.post(setup, json=request)).json()
        assert preview["after"]["detect_fps"] == 3
        assert preview["replay"]["after"]["masked"] == 9
        assert "usage" not in preview and "fps" not in preview
        request.update(action="publish", review=preview["review"])
        assert (await client.post(setup, json=request)).json()["revision"] == 4
        assert (await client.post(setup, json=request)).status_code == 409
        restore = dict(
            query,
            action="preview",
            expected=4,
            schema_version=1,
            name="previous",
            restore=2,
        )
        preview = (await client.post(setup, json=restore)).json()
        restore.update(action="publish", review=preview["review"])
        assert (await client.post(setup, json=restore)).json()["revision"] == 5
        assert (await client.post(setup, json=pause | {"expected": 5})).json()[
            "revision"
        ] == 6
        final = (await client.get(setup, params=query)).json()["camera"]
        assert not final["effective"]["enabled"]
        assert final["draft"]["geometry"] == draft["geometry"]
    print("Dashboard setup, paired visits, phone setup, restore and pause verified.")


asyncio.run(main())
