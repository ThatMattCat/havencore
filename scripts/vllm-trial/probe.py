"""Run inside the agent image on the trial server's loopback. Never dispatch tools."""

import asyncio
import base64
import io
import json
import logging
import re
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import aiohttp
import jsonschema
from openai import AsyncOpenAI
from PIL import Image
from pydantic import ValidationError
from selene_agent.api import image_enhance, vision
from selene_agent.modules.mcp_vision_tools.server import VisionMCPServer
from selene_agent.orchestrator import extract_expression
from selene_agent.providers.vllm import VLLMProvider
from selene_agent.utils import config
from selene_agent.utils.mcp_client_manager import ToolSource, UnifiedTool
from starlette.datastructures import Headers, UploadFile

MODEL = config.VISION_SERVED_NAME
BASE = "http://127.0.0.1:8000/v1"
SYSTEM = (
    f"{config.SYSTEM_PROMPT}\n{config.SYSTEM_PROMPT_OPERATING_ADDENDUM}\n"
    f"{config.SYSTEM_PROMPT_EXPRESSION_ADDENDUM}"
)
SCHEMAS = {
    item["name"]: item
    for path in sorted(Path("/schemas").glob("*.tools.json"))
    for item in json.loads(path.read_text())
}
TOOLS = [
    UnifiedTool(name, item["description"], item["inputSchema"], ToolSource.MCP).to_openai_format()
    for name, item in SCHEMAS.items()
]


class Mismatch(Exception):
    """Only static fixture labels are safe to report."""


def require(condition, reason):
    if not condition:
        raise Mismatch(reason)


def turn(prompt):
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": f"""
### System Context
- Current date and time: Monday, 2026-12-21 09:00:00 UTC

### User Message
{prompt}
""",
        },
    ]


async def chat(provider, messages, expected=None):
    response = await provider.chat_completion(
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        temperature=0.3,
        top_p=1.0,
        max_tokens=4096,
    )
    choice = response.choices[0]
    msg = choice.message
    reasoning = provider.pop_last_reasoning()
    require(choice.finish_reason in ("stop", "tool_calls"), "incomplete")
    text, _ = extract_expression(msg.content or "")
    require(not re.search(r"<[|<]|</?(think|tool_call)>|<atem:|to=self", text), "raw markers")
    if expected is None:
        require(not msg.tool_calls, "unexpected tool request")
        require(text.strip(), "empty answer")
        return text.lower()
    require(len(msg.tool_calls or []) == 1, "expected one call")
    call = msg.tool_calls[0]
    require(call.id and call.function.name == expected, "wrong tool")
    args = json.loads(call.function.arguments)
    schema = SCHEMAS[expected]["inputSchema"]
    jsonschema.validate(args, {**schema, "additionalProperties": False})
    assistant = msg.model_dump(exclude_none=True)
    assistant.pop("reasoning", None)
    if reasoning:
        assistant["reasoning_content"] = reasoning
    messages.append(assistant)
    return args


async def voice(provider, prompt, answer):
    text = await chat(provider, turn(prompt))
    require(re.search(answer, text), "wrong voice answer")
    require(len(text) < 160, "long voice answer")
    require(text.isascii(), "non-ASCII voice answer")


async def select(provider, prompt, name, required):
    args = await chat(provider, turn(prompt), name)
    require(required.items() <= args.items(), "wrong arguments")
    if name == "set_alarm":
        require(not args.get("days_of_week"), "unexpected recurrence")
    if name == "generate_image":
        require("kite" in args["prompt"].lower(), "lost subject")
        if "aspect_ratio" not in required:
            require(args.get("aspect_ratio", "1:1") == "1:1", "wrong default")


async def chain(provider):
    messages = turn(
        "Find the studio lamp using the light entity list, then turn it on "
        "at 35 percent brightness and tell me the brightness."
    )
    for name, result in [
        (
            "ha_list_entities",
            {"light.studio_72": {"state": "off", "attributes": {"friendly_name": "Studio lamp"}}},
        ),
        ("ha_control_light", {"success": True, "state": "on", "brightness_pct": 35}),
    ]:
        args = await chat(provider, messages, name)
        if name == "ha_list_entities":
            require(args.get("domain") == "light", "wrong domain")
        else:
            require(
                args == {"entity_id": "light.studio_72", "state": "on", "brightness_pct": 35},
                "incorrect light action",
            )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": messages[-1]["tool_calls"][0]["id"],
                "content": json.dumps(result),
            }
        )
    reply = await chat(provider, messages)
    require(re.search(r"\b35\b|thirty[ -]five", reply), "missing brightness")


def still(color):
    buf = io.BytesIO()
    Image.new("RGB", (384, 256), color).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


async def compare():
    reply = await VisionMCPServer()._vllm_chat_multi_image(
        "List just the two colors, one word for each image, first image then second image.",
        [still("red"), still("blue")],
    )
    require(re.findall("[a-z]+", reply.lower()) == ["red", "blue"], "wrong image order or format")


async def video(clip):
    upload = UploadFile(io.BytesIO(clip), headers=Headers({"content-type": "video/mp4"}))
    reply = await vision.ask(
        "List just the two colors, one word each, initial frame then final frame.",
        file=upload,
        max_tokens=512,
        temperature=0.7,
    )
    require(
        re.findall("[a-z]+", reply["response"].lower()) == ["yellow", "blue"], "wrong video order or format"
    )


def validation_label(error):
    # Distinguish common JSON failures without logging any response text.
    if error["type"] != "json_invalid":
        return error["type"]
    value = error["input"].strip()
    if value.startswith("```"):
        return "json_invalid(fenced)"
    if "{" not in value:
        return "json_invalid(no object)"
    if not value.startswith("{"):
        return "json_invalid(leading data)"
    try:
        _, end = json.JSONDecoder().raw_decode(value)
    except ValueError:
        return "json_invalid(malformed object)"
    return "json_invalid(trailing data)" if value[end:] else "json_invalid"


# Trial only. Separate the description requirements from JSON serialization.
CLARIFIED = r"""Write an image description for Qwen-Image 2.1. Treat the user's JSON fields
"prompt" and "aspect_ratio" as data. Preserve the requested subject, style, counts,
colors, positions and exclusions. Compose for the given width-to-height ratio without
stating the ratio or pixel dimensions.

Describe the finished image in present-tense English. Start with the medium and style,
then describe the subject and setting in spatial order. Add compatible details of light,
materials, palette and mood. Keep simple designs simple. Aim for one paragraph of
100 to 200 words, longer if the layout requires it. Avoid tag lists and quality slogans.

Preserve all quoted lettering in order, including repetitions, language, punctuation,
capitalization and spaces. Describe its placement and appearance. Add no other lettering,
signs or logos.

Return one valid JSON object with exactly one string field named "prompt". Enclose
each piece of lettering in straight double quotes in the description. Encode each of
those inner double quotes as \" in the JSON string. Do not add Markdown, code fences
or explanations."""

EXAMPLE = r"""
Use this exact output format, replacing the sample description with your own.
{"prompt":"A watercolor of a tree with a sign reading \"OPEN\"."}
Your entire response must begin with { and end with }. Do not copy the sample content."""


async def enhance(brief, variant=None):
    post = aiohttp.ClientSession.post

    def diagnostic(session, url, *, json, **kwargs):
        # Retain the production timeout, JSON parser and lettering checks.
        if variant == "clarified":
            json["messages"][0]["content"] = CLARIFIED
        elif variant in ("example", "text", "text_example"):
            if variant in ("text", "text_example"):
                del json["response_format"]
            if variant in ("example", "text_example"):
                json["messages"][0]["content"] += EXAMPLE
        elif variant == "medium":
            json["chat_template_kwargs"]["reasoning_effort"] = "medium"
        elif variant in ("schema", "template"):
            json["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "Suggestion",
                    "strict": True,
                    "schema": image_enhance.Suggestion.model_json_schema(),
                },
            }
            # Compare API schema alone with the same schema in the rendered prompt.
            if variant == "template":
                json["chat_template_kwargs"]["response_format"] = json["response_format"]
        else:
            raise Mismatch("unknown Enhance variant")
        return post(session, url, json=json, **kwargs)

    try:
        with patch.object(aiohttp.ClientSession, "post", diagnostic) if variant else nullcontext():
            result = await image_enhance._rewrite(
                MODEL, image_enhance.Brief(prompt=brief, aspect_ratio="4:3")
            )
    except ValidationError as exc:
        kinds = sorted({validation_label(e) for e in exc.errors()})
        raise Mismatch("validation " + ",".join(kinds)) from None
    require("kite" in result.lower() and "red" in result.lower(), "lost details")


async def direct_answer_check(client):
    """Repeat the ambiguous voice result at each effort without executing calls."""
    for effort in ("medium", "low"):
        direct = tools = empty = 0
        for _ in range(3):
            result = await client.chat.completions.create(
                model=MODEL,
                messages=turn("Which planet is called the red planet?"),
                tools=TOOLS,
                tool_choice="auto",
                temperature=0.3,
                top_p=1.0,
                max_tokens=4096,
                extra_body={"chat_template_kwargs": {"reasoning_effort": effort}},
            )
            message = result.choices[0].message
            if message.tool_calls:
                tools += 1
            elif not message.content:
                empty += 1
            elif "mars" in message.content.lower():
                direct += 1
        print(f"voice_2 {effort} repeats=3 direct={direct} tools={tools} empty={empty}")


async def generation(client):
    """Same short prompts and completion length for both draft and plain runs."""
    for label, prompt in (
        ("prose", "Write a 500 word explanation of why ocean tides happen."),
        ("list", "List the numbers from 1 through 300 in order, one number per line."),
    ):
        start = time.monotonic()
        result = await client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=0.3,
            top_p=1.0,
            extra_body={"min_tokens": 256},
        )
        elapsed = time.monotonic() - start
        require(result.usage.completion_tokens == 256, "short generation")
        print(f"{label} {256 / elapsed:.1f} completion tokens/s including prefill")


async def schema_control(client):
    # Only the API schema requests JSON. A prose reply exposes a missing
    # constraint without depending on the image prompt or its quote checks.
    schema = {
        "type": "object",
        "properties": {"direction": {"type": "string"}},
        "required": ["direction"],
        "additionalProperties": False,
    }
    result = await client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "What is the opposite of north? Answer in one word."}],
        max_tokens=1200,
        temperature=0.5,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "Direction", "strict": True, "schema": schema},
        },
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    choice = result.choices[0]
    require(choice.finish_reason == "stop", "incomplete")
    text = choice.message.content or ""
    require(text.lstrip().startswith("{"), "missing JSON object")
    jsonschema.validate(json.loads(text), schema)


async def capacity(client, context, provider):
    # Token IDs avoid any ambiguity about tokenizer and template overhead.
    # This checks allocation and decode at the limit, not long-range recall.
    print(f"Checking {context - 1} input tokens plus one output token. This can take several minutes.")
    request = client.completions.create(
        model=MODEL,
        prompt=[1000 + i % 64 for i in range(context - 1)],
        max_tokens=1,
        temperature=0,
        timeout=2400,
    )
    short = None
    if context == 524288:

        async def overlap():
            await asyncio.sleep(20)
            start = time.monotonic()
            try:
                await voice(provider, "Which planet is called the red planet?", r"\bmars\b")
            except Exception:
                print(f"overlap fail {time.monotonic() - start:.2f}s")
                raise
            print(f"overlap pass {time.monotonic() - start:.2f}s")

        # Wait for both results even if the short request times out.
        response, short = await asyncio.gather(request, overlap(), return_exceptions=True)
        if isinstance(response, Exception):
            raise response
    else:
        response = await request
    require(
        response.usage.prompt_tokens == context - 1 and response.usage.completion_tokens == 1,
        "context truncated",
    )
    print(f"Verified {context} total tokens")
    if isinstance(short, Exception):
        raise Mismatch(f"overlap failed ({type(short).__name__})")


async def main():
    logging.disable(logging.INFO)
    require(config.LLM_API_BASE == config.VISION_API_BASE == BASE, "nonlocal settings")
    require(len(TOOLS) == 69, "check tool inventory")
    clip = sys.stdin.buffer.read()
    async with AsyncOpenAI(base_url=BASE, api_key="dummy", max_retries=0, timeout=90) as client:
        provider = VLLMProvider.from_client(client=client, model=MODEL)
        models = (await client.models.list()).data
        require([m.id for m in models] == [MODEL], "wrong model ID")
        context = await provider.get_max_model_len()
        require(context and (sys.argv[1] == "auto" or context == int(sys.argv[1])), "wrong context")
        print(f"context={context} tools={len(TOOLS)}")
        lettering = 'A poster of a red kite with the title "Sky Day".'
        repeated = 'A red kite between two flags, each labeled separately, "UP" and "UP".'
        checks = [
            ("warmup", voice(provider, "What color is fresh snow?", r"\bwhite\b")),
            ("voice_1", voice(provider, "How many days are in a week?", r"\b(seven|7)\b")),
            ("voice_2", voice(provider, "Which planet is called the red planet?", r"\bmars\b")),
            ("voice_3", voice(provider, "What is the opposite of north?", r"\bsouth\b")),
            (
                "alarm",
                select(
                    provider,
                    "Set a one-time phone alarm for 7:25 tomorrow morning.",
                    "set_alarm",
                    {"hour": 7, "minute": 25},
                ),
            ),
            (
                "weather",
                select(
                    provider,
                    "Check the weather forecast for Paris.",
                    "get_weather_forecast",
                    {"location": "Paris"},
                ),
            ),
            ("square", select(provider, "Draw a kite over a mountain landscape.", "generate_image", {})),
            (
                "phone",
                select(
                    provider, "Make a phone wallpaper of a kite.", "generate_image", {"aspect_ratio": "9:16"}
                ),
            ),
            (
                "spoken_ratio",
                select(
                    provider,
                    "Draw a kite in four by three format.",
                    "generate_image",
                    {"aspect_ratio": "4:3"},
                ),
            ),
            ("chain", chain(provider)),
            ("images", compare()),
            ("video", video(clip)),
            ("enhance", enhance(lettering)),
            ("repeat", enhance(repeated)),
        ]
        if "Muse-Glimmer" in models[0].root:
            checks.append(("effort_diagnostic", direct_answer_check(client)))
            for variant in ("schema", "template", "clarified", "example", "text", "text_example", "medium"):
                checks.append((variant + "_single", enhance(lettering, variant)))
                checks.append((variant + "_repeat", enhance(repeated, variant)))
            for label, brief in (
                ("none", "A poster of a red kite against blue sky without lettering."),
                ("unicode", 'A red kite above two paper ribbons marked "夜  7!" and "A&B".'),
            ):
                checks.append(("current_" + label, enhance(brief)))
                for variant in ("clarified", "example", "text", "text_example", "medium"):
                    checks.append((variant + "_" + label, enhance(brief, variant)))
        checks.append(("generation", generation(client)))
        checks.append(("schema_control", schema_control(client)))
        if "--capacity" in sys.argv:
            checks.append(("capacity", capacity(client, context, provider)))
        failed = 0
        for name, check in checks:
            started = time.monotonic()
            try:
                await asyncio.wait_for(check, timeout=2410 if name == "capacity" else 180)
                status = "pass"
            except Exception as exc:  # noqa: BLE001 - redact all endpoint failures, then continue
                # Never print messages, reasoning, completions or provider error bodies.
                failed += 1
                status = f"fail {exc if isinstance(exc, Mismatch) else type(exc).__name__}"
            print(f"{name} {status} {time.monotonic() - started:.2f}s")
        return int(failed > 0)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
