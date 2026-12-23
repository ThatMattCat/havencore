"""Real display credentials and grants, isolated PostgreSQL, synthetic HA and model."""

# ruff: noqa: F811  # Shared pytest fixtures.
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI
from selene_agent.api import pairing
from selene_agent.utils.device_registry import device_registry

from tests.test_device_registry import pool  # noqa: F401
from tests.test_display_controls import FAN, publish
from tests.test_display_requests import tablet
from tests.test_display_streams import GATE, cameras  # noqa: F401
from tests.test_display_streams import publish as publish_camera
from tests.test_displays import DISPLAY, FIRST, HEAT, LAMP, display, setup
from tests.test_publication import SAVE, tile
from tests.test_rooms import ha, pair  # noqa: F401

CHAT = DISPLAY + "/conversation"


def answer(text=None, name=None, **args):
    func = SimpleNamespace(name=name, arguments=json.dumps(args))
    calls = [SimpleNamespace(id="request", function=func)] if name else None
    message = SimpleNamespace(content=text, tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@pytest.fixture
async def kiosk(pool):
    app = FastAPI()
    app.include_router(pairing.router, prefix="/api")
    model = AsyncMock()
    app.state.vllm_provider = SimpleNamespace(chat_completion=model)
    tools = Mock()
    tools.execute_tool = AsyncMock()
    app.state.mcp_manager = tools
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://agent") as client:
        yield client, model, tools


def question(board, *keys):
    return {
        "assignment": board["assignment"],
        "revision": board.get("revision", 0),
        "selection": list(keys),
        "question": "Could we make it a little cozier?",
    }


async def test_chat_uses_only_recent_pairs_and_the_current_selection(kiosk, ha):
    client, model, tools = kiosk
    _, auth, board = await setup(client, ha)
    assert (await client.get(DISPLAY, headers=auth)).json()["voice_chat"] is True
    body = question(board, HEAT, "switch.desk")
    history = [{"question": "What is a pulsar?", "answer": "A spinning neutron star."}]
    model.return_value = answer("<think>hidden</think>It gives off pulses of light.")
    result = await client.post(CHAT, headers=auth, json=body | {"history": history})
    assert result.headers["cache-control"] == "no-store"
    assert result.json()["answer"] == "It gives off pulses of light."
    prompt, user, assistant, current = model.call_args.kwargs["messages"]
    assert HEAT in prompt["content"] and LAMP not in prompt["content"] and "switch.desk" not in prompt["content"]
    assert auth["Authorization"].split()[1] not in prompt["content"]
    assert user == {"role": "user", "content": history[0]["question"]}
    assert assistant == {"role": "assistant", "content": history[0]["answer"]}
    assert current == {"role": "user", "content": body["question"]}
    assert [t["function"]["name"] for t in model.call_args.kwargs["tools"]] == ["review_change"]
    assert (await client.post(CHAT, headers=auth, json=body)).status_code == 200
    assert len(model.call_args.kwargs["messages"]) == 2
    assert not ha.calls and not tools.mock_calls


async def test_authorization_and_shape_before_model(kiosk, ha):
    client, model, _ = kiosk
    _, auth, board = await setup(client, ha)
    _, phone = await pair(client)
    _, unassigned = await display(client)
    body = question(board, LAMP)
    for headers, status in [({}, 401), (phone, 403), (unassigned, 403), (auth | {"X-Display-Editor": "x"}, 403)]:
        assert (await client.post(CHAT, headers=headers, json=body)).status_code == status
    assert (await client.post("http://agent" + CHAT, headers=auth, json=body)).status_code == 403
    for change in [
        {"question": " "},
        {"question": "x" * 1001},
        {"session_id": "other"},
        {"history": [{"role": "system", "content": "x"}]},
        {"online": "true"},
        {"history": [{"question": "a", "answer": "b"}] * 7},
        {"selection": [LAMP] * 65},
    ]:
        assert (await client.post(CHAT, headers=auth, json=body | change)).status_code == 422
    assert (await client.post(CHAT, headers=auth, json=body | {"revision": 1})).status_code == 409
    model.assert_not_called()


async def test_only_review_permitted_targets_across_two_displays(kiosk, ha):
    client, model, tools = kiosk
    ha.states[LAMP]["last_updated"] = FIRST
    a, proof, board = await tablet(client, tile(LAMP, actions=["power"]) | {"label": "Reading nook"})
    b, _, other = await tablet(client, tile(LAMP))
    model.return_value = answer("Done", "review_change", action="on", entity_ids=[LAMP])
    body = question(board, LAMP)
    result = (await client.post(CHAT, headers=a, json=body)).json()
    assert "Reading nook" in model.call_args.kwargs["messages"][0]["content"]
    assert "answer" not in result
    assert result["commands"] == [
        {
            "entity_id": LAMP,
            "power": True,
            "expected_area": "d",
            "assignment": board["assignment"],
            "revision": 1,
            "expected_updated": FIRST,
        }
    ]
    assert (await client.post(CHAT, headers=b, json=body)).status_code == 409
    assert "commands" not in (await client.post(CHAT, headers=b, json=question(other, LAMP))).json()
    for action, keys in [
        ("off", [LAMP, "light.other"]),
        ("on", [LAMP, LAMP]),
        ("on", ["camera.door"]),
        ("brightness", [LAMP]),
    ]:
        model.return_value = answer(
            name="review_change", action=action, entity_ids=keys, percent=30 if action == "brightness" else None
        )
        reply = await client.post(CHAT, headers=a, json=body)
        assert reply.status_code == 200 and "commands" not in reply.json()
    assert not tools.mock_calls and not ha.calls
    assert (await client.post(SAVE, headers=proof, json=board)).status_code == 200
    assert (await client.post(CHAT, headers=a, json=body)).status_code == 409


async def test_thermostat_and_revocation_during_inference(kiosk, ha):
    client, model, _ = kiosk
    uid, auth, board = await setup(client, ha)
    body = question(board, HEAT)
    model.return_value = answer(name="review_change", entity_ids=[HEAT], action="warmer")
    reply = (await client.post(CHAT, headers=auth, json=body)).json()
    assert reply["commands"] == [
        {
            "assignment": board["assignment"],
            "revision": 0,
            "entity_id": HEAT,
            "expected_updated": FIRST,
            "target": 21.5,
        }
    ]

    async def revoke(**kwargs):
        await device_registry.revoke(uid)
        return answer("Late answer")

    model.side_effect = revoke
    result = await client.post(CHAT, headers=auth, json=body)
    assert result.status_code == 401 and "Late answer" not in result.text
    assert not ha.calls


async def test_lookup_opt_in_and_no_tool_chaining(kiosk, ha):
    client, model, tools = kiosk
    _, auth, board = await setup(client, ha)
    body = question(board)
    lookup = answer(name="brave_search", query="public information", count=9999)
    model.return_value = lookup
    assert "commands" not in (await client.post(CHAT, headers=auth, json=body)).json()
    assert not tools.mock_calls
    search = Mock(server_name="general_tools")
    search.to_openai_format.return_value = {"type": "function", "function": {"name": "brave_search"}}
    tools.get_tool_by_name.side_effect = {"brave_search": search}.get
    tools.execute_tool.return_value = "Search result"
    body.update(online=True)
    for name in ["fetch_webpage", "take_photo", "send_signal_message", "search_memories", "control_device"]:
        model.return_value = answer(name=name)
        assert "commands" not in (await client.post(CHAT, headers=auth, json=body)).json()
    tools.execute_tool.assert_not_called()
    model.side_effect = [lookup, answer("Here is the summary."), lookup, answer(name="control_device")]
    reply = await client.post(CHAT, headers=auth, json=body)
    assert reply.json()["answer"] == "Here is the summary."
    tools.execute_tool.assert_awaited_once_with("brave_search", {"query": "public information"})
    assert model.call_args.kwargs["tools"] is None
    assert (await client.post(CHAT, headers=auth, json=body)).status_code == 503
    assert tools.execute_tool.await_count == 2 and not ha.calls


async def test_no_reasoning_markup_or_exception_in_speech(kiosk, ha):
    client, model, _ = kiosk
    _, auth, board = await setup(client, ha)
    model.side_effect = [
        answer("<think>hidden"),
        answer("<tool_call>private</tool_call>"),
        RuntimeError("private"),
        answer("One sentence. " * 80),
    ]
    for _ in range(3):
        result = await client.post(CHAT, headers=auth, json=question(board))
        assert result.status_code == 503 and "private" not in result.text and "hidden" not in result.text
    reply = (await client.post(CHAT, headers=auth, json=question(board))).json()["answer"]
    assert len(reply) <= 480 and reply.endswith("sentence.")


@pytest.mark.parametrize(("target", "action", "amount"), [(LAMP, "brightness", 35), (FAN, "speed", 66)])
async def test_independent_level_grant_and_fresh_report(kiosk, ha, target, action, amount):
    client, model, _ = kiosk
    _, auth, board = await publish(client, ha, target, action)
    body = question(board, target)
    model.return_value = answer(name="review_change", action=action, percent=amount, entity_ids=[target])
    result = (await client.post(CHAT, headers=auth, json=body)).json()
    assert result["commands"] == [board | {action: amount, "expected_area": "d" if target == LAMP else "k"}]
    model.return_value = answer(name="review_change", action="off", entity_ids=[target])
    assert "commands" not in (await client.post(CHAT, headers=auth, json=body)).json()
    ha.states[target]["state"] = "off"
    model.return_value = answer(name="review_change", action=action, percent=amount, entity_ids=[target])
    assert "commands" not in (await client.post(CHAT, headers=auth, json=body)).json()
    assert not ha.calls


async def test_camera_only_display_still_has_general_conversation(kiosk, cameras):
    client, model, _ = kiosk
    _, auth, _, board = await publish_camera(client, GATE)
    model.return_value = answer("We can play a game.")
    response = await client.post(CHAT, headers=auth, json=question(board, GATE))
    assert response.json()["answer"] == "We can play a game."
    assert GATE not in model.call_args.kwargs["messages"][0]["content"]
    assert model.call_args.kwargs["tools"] is None
    assert not cameras.started and not cameras.fetched
