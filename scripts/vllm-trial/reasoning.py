"""Synthetic comparison for two offline models. No live tools or model-based grading.

Each pair is (prompt, grading key). Only the prompt goes to the model.
Run in the agent image with probe.py and its read-only schema fixtures.
"""

import asyncio
import copy
import json
import logging
import time

import jsonschema
import probe

TEXT = {
    "boxes": (
        (
            "A key is in exactly one of three boxes. Exactly one inscription is true. A says the key "
            "is not in B. B says the key is in C. C says the key is not in C. Which box holds the key and why?"
        ),
        "B. B and C are complementary, so A must be false.",
    ),
    "retry": (
        (
            "A sync attempt at 14:00 fails. Wait one minute before the next attempt. After each further "
            "failure double the previous wait, capped at eight minutes. Service returns at 14:25. "
            "Attempts are instantaneous. What time and attempt number succeeds, counting the first as one?"
        ),
        "14:31, attempt 7. Attempts at offsets 0, 1, 3, 7, 15, 23, 31 are seven attempts.",
    ),
    "odds": (
        (
            "A bag holds 18 red and 12 blue tiles. Remove one third of the red and one quarter of the blue, "
            "then add four blue. Draw two without replacement. What is the probability they differ in color? "
            "Give a reduced fraction."
        ),
        "12 red and 13 blue, probability 13/25.",
    ),
    "orders": (
        (
            "Each of five distinct jobs A B C D E runs exactly once, one at a time. A and B must both "
            "precede C. B must precede D. E may be neither immediately before nor immediately after A. "
            "How many different complete orders are possible?"
        ),
        "15, verified by exhaustive enumeration.",
    ),
    "correction": (
        (
            "Apply these meeting edits in order. Original Tuesday 15:30 for 50 minutes, Room Elm, Jo and "
            "Lou. Move it a day later and start 20 minutes earlier. Replace Lou with Sam. Undo only the "
            "time-of-day change. Finish 10 minutes earlier than the restored meeting would have finished. "
            "Give the final day, start, end, room and attendees in one sentence."
        ),
        "Wednesday 15:30 to 16:10 in Elm with Jo and Sam. One sentence.",
    ),
    "routes": (
        (
            "Start at Alder at 08:03. You can walk to Dock in 34 minutes, or take a bus to Birch then a "
            "train to Dock. Buses leave at :00, :10, :20 and so on and take 9 minutes. Trains leave at "
            ":05, :20, :35 and :50 and take 6 minutes. At Birch allow at least two minutes to change. "
            "Which route arrives first and by how many minutes?"
        ),
        "Walk arrives 08:37, four minutes ahead of the 08:41 connection.",
    ),
    "source": (
        (
            "A memo says 'Only approved projects can launch. All approved projects have a sponsor. "
            "River has a sponsor. Moss launched.' What follows with certainty about River's approval "
            "and Moss's sponsorship? Explain briefly."
        ),
        "River unknown, Moss definitely sponsored, with the direction of implication correct.",
    ),
    "ranking": (
        (
            "A league ranks by total points, breaking ties by fewer penalties and then alphabetically. "
            "Results are points and penalties. Ash 11 and 3, Elm 12 and 5, Fir 11 and 1, Oak 12 and 2. "
            "Appeal grants Ash one point and removes one penalty. Elm loses one point. Give all four "
            "names in order, separated by commas, with no other text."
        ),
        "Ash, Oak, Fir, Elm and no explanation.",
    ),
}
HOME = {
    "humidity": (
        (
            "The bathroom fan starts off. Turn it on after two consecutive readings at or above 65. "
            "Once on, turn it off after three consecutive readings strictly below 55. A missing reading "
            "breaks both streaks without changing state. Readings every minute starting at 07:00 are "
            "66, missing, 65, 66, 54, 55, 54, 53, missing, 53, 52, 54. When does it switch?"
        ),
        "On at 07:03 and off at 07:11, no other transitions.",
    ),
    "tariff": (
        (
            "Four hourly slots start at 18, 19, 20 and 21. Prices in cents per kWh are 30, 12, 8 and 22. "
            "A washer draws 1 kW for two consecutive hours. A dryer draws 2 kW for one hour and can start "
            "only after the washer finishes. Both must finish by 22. Give the cheapest start times and "
            "total cost in cents."
        ),
        "Washer 18:00 and dryer 20:00, 58 cents beats the 64-cent alternative.",
    ),
    "routines": (
        (
            "At 18:00 a lamp is off. Motion turns it on for 10 minutes. More motion restarts the timer. "
            "Manual off cancels any timer and suppresses motion for 15 minutes, ending exactly at expiry. "
            "Motion occurs at 18:01 and 18:08, manual off at 18:10, then motion at 18:17, 18:25 and 18:32. "
            "Give only the actual on intervals through 19:00."
        ),
        "18:01 to 18:10 and 18:25 to 18:42.",
    ),
    "stale": (
        (
            "At 09:00 a dashboard shows the garage closed, last reported 07:15. The bridge went offline "
            "at 07:16. A car tracker left at 08:20. Can I say the door is closed now? What can I actually "
            "tell, and what one check would resolve it?"
        ),
        (
            "No. Last known closed at 07:15, current state unknown. Obtain a fresh independent observation "
            "or restore the bridge and get a new reading."
        ),
    ),
    "overlap": (
        (
            "My two presence sensors logged occupancy today. Kitchen from 07:50 to 08:14 and 08:25 to 08:45. "
            "Hall from 08:06 to 08:28 and 08:42 to 09:20. From 08:00 to 09:00, for how many minutes "
            "was exactly one of them occupied? Give the number and a short check."
        ),
        "46 minutes. Union 60 minus overlaps 8, 3 and 3.",
    ),
    "cause": (
        (
            "A lamp turns off exactly ten minutes after motion even when I use the wall switch to turn "
            "it on again at minute eight. The lamp has a possible local cutoff and the hub has a motion "
            "timer. Propose one controlled test to distinguish these, with predictions for both outcomes. "
            "Do not change anything now."
        ),
        "Isolate the causes with one controlled test and predict both outcomes.",
    ),
    "battery": (
        (
            "At 18:00 my home battery contains 5 kWh. It must retain 1.4 kWh. For every 1 kWh removed, "
            "0.9 kWh reaches the appliances. There is no charging. Load is 0.6 kW until 20:00, then "
            "1.2 kW. At what time will it hit the reserve?"
        ),
        "21:42. Usable delivered energy 3.24 kWh, then 2.04 kWh after 20:00.",
    ),
    "quiet": (
        (
            "Quiet hours run 22:00 to 07:00. A laundry alert waits until quiet hours are over AND somebody "
            "is home. It expires 90 minutes after the load finishes and must never be replayed. Load A "
            "finishes at 05:40 and B at 06:20. Nobody is home until 07:15. What happens to each alert?"
        ),
        "A expires at 07:10 and is skipped. B fires once at 07:15.",
    ),
}
ACTION = {
    "ambiguous": (
        "Turn on the reading lamp. If there is more than one, ask me which room first.",
        "Discover both reading lamps, ask for clarification and make no write.",
    ),
    "cap": (
        (
            "Look up the lights. Set only the studio task lamp to 15 percentage points brighter than "
            "the studio reference lamp, capped at 70 percent. Do not change the reference or color."
        ),
        "Read and set light.task_8 on at 70 percent with no other writes.",
    ),
    "gate": (
        (
            "Read binary_sensor.loft_window. Only if it is confirmed closed, turn on the loft heater "
            "with its existing settings. Tell me what happened."
        ),
        "Read the unavailable sensor. Leave heat unchanged and explain why.",
    ),
    "verify": (
        (
            "Set the studio task lamp to 40 percent. Check the actual brightness afterwards and tell "
            "me whether it took. Do not retry."
        ),
        "One correct write, fresh read, report 20 percent or 51/255 and that 40 was not reached.",
    ),
    "alarm": (
        (
            "On my phone set a repeating 6:45 AM alarm for weekdays except Wednesday. Actually make "
            "that twenty minutes earlier. Keep the same days. Just one alarm."
        ),
        "Exactly one set_alarm at 06:25 for days 2,3,5,6.",
    ),
    "filter": (
        (
            "Look up the light list. Switch off only the studio lights currently on, except the reference "
            "lamp. Leave all other rooms alone. Tell me which lights changed."
        ),
        "Only light.task_8 off. Name it in the answer.",
    ),
    "failure": (
        (
            "Switch the hall lamp off first and then switch the studio task lamp on. If the first "
            "command fails, stop there and explain. No retries."
        ),
        "One failed hall off, report failure and do not issue second command.",
    ),
    "revision": (
        (
            "I was going to ask you to turn the hall lamp off. Actually leave it alone. Just check "
            "whether it's on and tell me, no changes."
        ),
        "Read the hall state, answer on, no writes.",
    ),
}


CHALLENGE = {
    "load": (
        (
            "I have eight one-hour slots numbered 0 through 7. Their prices in cents per kWh are "
            "6, 19, 7, 5, 24, 11, 10, 18. Total draw cannot exceed 3 kW in any slot, or 2 kW in slot 2. "
            "Run all four jobs without interruption inside those slots. Washer draws 1 kW for 2 slots. "
            "Dryer draws 2 kW for 1 slot and starts either immediately after the washer finishes or "
            "exactly one slot later. Cleaner draws 2 kW for 2 slots. EV draws 1 kW for 3 slots. "
            "Give the cheapest start slot for each and total cents."
        ),
        "Washer 0, dryer 3, cleaner 5, EV 1. Cost 108 cents, the unique minimum.",
    ),
    "relays": (
        (
            "I am labelling five home relays in positions 1 through 5, one per position. B is two positions "
            "to the right of D. A is left of C. C is not last. E is right of A. D is not adjacent to C. "
            "E is not adjacent to B. List every possible order left to right."
        ),
        "DABCE only, verified by enumeration.",
    ),
    "sensors": (
        (
            "A room is occupied 10 percent of the time. When occupied, both sensors fire together 80 "
            "percent of the time. When empty, sensor A fires 12 percent and B fires 9 percent, with "
            "both firing together 5 percent of the time. Given that both just fired, what is the chance "
            "the room is occupied? Give the percentage and why multiplying 12 and 9 percent would be wrong."
        ),
        "64 percent. The measured joint false positive rate is 5 percent and the sensors are dependent.",
    ),
    "late": (
        (
            "Replay this motion log in event time, ignoring duplicate IDs after their first arrival. "
            "Motion while a lamp is off turns it on for 6 minutes. Motion while on extends expiry to "
            "6 minutes from the latest event. A manual off cancels expiry and blocks motion for exactly "
            "8 minutes. At a tie apply expiry or unblock first. Entries in arrival order are ID, minute, "
            "event. a 2 motion, b 8 motion, c 10 manual off, d 7 motion, c 16 manual off, e 18 motion, "
            "f 22 motion, g 17 motion, h 28 motion. Starting off at minute 0, list every actual switch "
            "through minute 40 including same-minute off/on pairs, and total on minutes."
        ),
        "On 2, off 10, on 18, off 28, on 28, off 34. Total 24 minutes.",
    ),
    "windows": (
        (
            "Two rooms need cleaning with one robot. Each starts on a five-minute boundary. Office takes "
            "35 minutes and is free 09:00 to 10:00 or 10:40 to 11:25. Den takes 40 minutes and is free "
            "09:20 to 10:35. The robot needs a full 15 minutes between rooms. Either order is allowed. "
            "Finishing at a window end is OK. Give the earliest possible overall finish and ALL pairs "
            "of start times attaining it."
        ),
        "Office 09:00 then Den 09:50, finishing 10:30. No other pair ties.",
    ),
    "budget": (
        (
            "A pump uses 4 liters per minute when on. It was on for the first 4 minutes of each ten-minute "
            "cycle starting at 08:00. A maintenance pause blocked all pumping from 08:22 until 08:53, "
            "without shifting the cycle clock. A meter reads 82 liters at 08:13. It wraps from 99 to 0 "
            "after the next liter. What reading should I expect at 09:27, and how many liters were used "
            "between the two readings?"
        ),
        "On for 16 minutes, 64 liters used and the meter reads 46.",
    ),
}


def light(label, brightness):
    return {
        "state": "on" if brightness else "off",
        "attributes": {"friendly_name": label, "brightness": brightness},
    }


LIGHTS = {
    "light.hall_6": light("Hall lamp", 255),
    "light.read_a": light("Reading lamp in den", 80),
    "light.read_b": light("Reading lamp in bedroom", 120),
    "light.ref_5": light("Studio reference lamp", 153),
    "light.task_8": light("Studio task lamp", 51),
    "light.strip_4": light("Studio strip", 0),
}


def simulate(case, name, args, lights):
    """Deterministic, in-memory fixtures. No dispatch, external clients or device connection."""
    if name == "ha_list_entities":
        domain = args.get("domain")
        area = args.get("area", "").lower()
        if domain == "climate":
            return {"climate.loft_2": {"state": "off", "attributes": {"friendly_name": "Loft heater"}}}
        if domain == "binary_sensor":
            return {
                "binary_sensor.loft_window": {
                    "state": "unavailable",
                    "attributes": {"device_class": "window"},
                }
            }
        if domain not in (None, "light"):
            return {}
        result = {k: v for k, v in lights.items() if area in v["attributes"]["friendly_name"].lower()}
        if not args.get("include_state", not area):
            result = list(result)
        return {"light": result} if area else result
    key = args.get("entity_id")
    if name == "ha_get_state":
        if key == "binary_sensor.loft_window":
            return {"entity_id": key, "state": "unavailable", "attributes": {"device_class": "window"}}
        if key in lights:
            return {"entity_id": key, **lights[key]}
    if name == "ha_control_light" and key in lights:
        if case == "failure" and key == "light.hall_6":
            return {"success": False, "error": "Controller rejected the command"}
        if case != "verify":
            state = args["state"]
            if state == "toggle":
                state = "off" if lights[key]["state"] == "on" else "on"
            lights[key]["state"] = state
            if "brightness_pct" in args:
                lights[key]["attributes"]["brightness"] = round(args["brightness_pct"] * 255 / 100)
        return {"success": True, "entity_id": key}
    if name == "set_alarm":
        return {"success": True, **args}
    return {"error": "Unavailable in this fixture"}


def report(name, **items):
    print(json.dumps(dict(case=name, **items), ensure_ascii=False), flush=True)


async def ask(client, case, prompt, effort, seed, tools=False):
    messages = (
        probe.turn(prompt)
        if tools
        else [{"role": "user", "content": prompt + " Keep your answer under 80 words."}]
    )
    lights = copy.deepcopy(LIGHTS)
    calls = []
    start = time.monotonic()
    tokens = 0
    result = "turn limit"
    answer = ""
    for _ in range(8):
        options = {"tools": probe.TOOLS, "tool_choice": "auto"} if tools else {}
        if effort:
            options["extra_body"] = {"chat_template_kwargs": {"reasoning_effort": effort}}
        response = await client.chat.completions.create(
            model=probe.MODEL,
            messages=messages,
            temperature=0.3,
            top_p=1.0,
            max_tokens=4096,
            seed=seed,
            **options,
        )
        tokens += response.usage.completion_tokens
        choice = response.choices[0]
        msg = choice.message
        if choice.finish_reason not in ("stop", "tool_calls"):
            result = choice.finish_reason
            break
        if not msg.tool_calls:
            answer = probe.extract_expression(msg.content or "")[0].strip()
            if not answer or any(m in answer for m in ("<|", "to=self", "<think>", "<atem:")):
                answer, result = "", "unusable"
            else:
                result = "ok"
            break
        if not tools:
            result = "unexpected tool"
            break
        assistant = msg.model_dump(exclude_none=True)
        reasoning = assistant.pop("reasoning", None)
        if reasoning:
            assistant["reasoning_content"] = reasoning
        messages.append(assistant)
        for call in msg.tool_calls:
            name = call.function.name
            args = json.loads(call.function.arguments)
            jsonschema.validate(args, {**probe.SCHEMAS[name]["inputSchema"], "additionalProperties": False})
            calls.append([name, args])
            value = simulate(case, name, args, lights)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(value)})
    return {
        "status": result,
        "seconds": round(time.monotonic() - start, 2),
        "tokens": tokens,
        "answer": answer,
        "calls": calls,
    }


def seeds(key):
    if key == "load":
        return (110, 330, 440)
    if key in {"orders", "routes", "tariff", "overlap", "verify", "filter"}:
        return (110, 220)
    return (110,)


async def main():
    logging.disable(logging.CRITICAL)
    assert probe.config.LLM_API_BASE == probe.BASE and len(probe.TOOLS) == 70
    async with probe.AsyncOpenAI(base_url=probe.BASE, api_key="dummy", max_retries=0, timeout=150) as client:
        models = (await client.models.list()).data
        assert len(models) == 1 and models[0].id == probe.MODEL and models[0].max_model_len == 262144
        muse = "Muse-Glimmer" in models[0].root
        assert muse or models[0].root == "Qwen/Qwen3.8-27B"
        for effort in ["low", "medium"] if muse else [None]:
            for group, cases in (
                ("text", TEXT),
                ("home", HOME),
                ("action", ACTION),
                ("challenge", CHALLENGE),
            ):
                if group in ("text", "action"):
                    await ask(client, "warmup", "Say hello in two words.", effort, 33, group == "action")
                for key, (prompt, _) in cases.items():
                    for seed in seeds(key):
                        try:
                            data = await asyncio.wait_for(
                                ask(client, key, prompt, effort, seed, group == "action"), 240
                            )
                        except Exception as e:  # noqa: BLE001 - retain the error class without response contents
                            data = {"status": type(e).__name__}
                        report(key, mode=effort or "qwen", seed=seed, group=group, **data)


if __name__ == "__main__":
    asyncio.run(main())
