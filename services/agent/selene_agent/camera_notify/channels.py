"""How a camera notification leaves the agent: a phone hint, a sentence or a chime.

**Phone.** Nothing about a camera passes through ntfy. The hint is
`{"type": "camera_hint", "id": "<notification uuid>"}`: a random id made for
this one notification, which names no camera, time, level or person. The
phone then fetches the notification over its paired HTTPS route, where its
grant is checked again.

**Speaker.** The path behind `speaker_announce` and the dashboard's speak
box (`SpeakerNotifier`): a Music Assistant player with that name first,
else a paired display that holds the "Assistant announcements" grant. That
path never queues. An offline, busy or quiet target refuses and the
refusal is what is recorded.
"""
import io
import math
import re
import struct
import wave

import httpx

from selene_agent.camera_notify.decide import ESCALATION, Decision, Event
from selene_agent.utils import logger as custom_logger
from selene_agent.utils import reminders

logger = custom_logger.get_logger('loki')

HINT = "camera_hint"
TEST_SPOKEN = "This is a test of camera announcements from HavenCore. No camera event happened."
_LEVEL_WORDS = {"concern": "A concern", "notable": "Worth a look"}
_KIND_WORDS = {"person": ("a person", "people"), "vehicle": ("a vehicle", "vehicles"), "animal": ("an animal", "animals")}
_COUNT_WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
# What a voice can say: letters, digits, spaces and plain punctuation.
_UNSPEAKABLE = re.compile(r"[^A-Za-z0-9 .,'?!:;-]")


def hint_payload(notification) -> dict:
    """Everything a hint carries: its type and one opaque id."""
    return {"type": HINT, "id": str(notification)}


async def hint(endpoint: str | None, notification) -> str | None:
    """Nudge one phone. Returns None when the ntfy server took it, else a short
    code. The endpoint is never logged, and no redirect is followed."""
    if not endpoint:
        return "no_endpoint"
    if not reminders.allowed(endpoint):
        return "endpoint_not_allowed"
    try:
        async with httpx.AsyncClient(timeout=5, follow_redirects=False) as client:
            reply = await client.post(endpoint, json=hint_payload(notification))
    except httpx.HTTPError:
        return "unreachable"
    return None if reply.status_code < 300 else f"http_{reply.status_code}"


def plain(text: str, limit: int = 300) -> str:
    """Text a voice can say: no emojis, quotes, brackets or markup."""
    text = re.sub(r"<[^<>]{0,40}>", " ", text)  # markup is dropped, not read out
    text = text.replace("“", "").replace("”", "").replace("’", "'").replace("&", " and ")
    text = " ".join(_UNSPEAKABLE.sub(" ", text).split())
    text = re.sub(r"\s+([.,?!:;])", r"\1", text)
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-") + "."
    return text


def _moving(kinds: dict) -> str:
    parts = []
    for kind in ("person", "animal", "vehicle"):
        count = kinds.get(kind) or 0
        one, many = _KIND_WORDS[kind]
        if count == 1:
            parts.append(one)
        elif count > 1:
            parts.append(f"{_COUNT_WORDS[count] if count < len(_COUNT_WORDS) else 'several'} {many}")
    if not parts:
        return ""
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def spoken(event: Event, decision: Decision, camera_name: str, *, say_names: bool) -> str:
    """The sentence a speaker says for one notification.

    Without `say_names` it is built from the level, the camera and what
    moved. The verdict's own sentence may name a person, and a guest may be
    in the room, so it is spoken only when the owner turned names on.
    """
    where = plain(camera_name, 60) or "a camera"
    level = _LEVEL_WORDS.get(decision.level or "", "Something")
    if decision.reason == ESCALATION:
        opening = f"Update for the {where} camera. Now {level.lower()}"
    else:
        opening = f"{level} at the {where} camera"
    what = _moving(event.kinds)
    text = f"{opening}: {what}." if what else f"{opening}."
    if say_names and event.sentence:
        said = plain(event.sentence, 240)
        if said:
            text = f"{text} {said if said[-1] in '.?!' else said + '.'}"
    if decision.more:
        count = _COUNT_WORDS[decision.more] if decision.more < len(_COUNT_WORDS) else str(decision.more)
        text = f"{text} {count.capitalize()} more event{'' if decision.more == 1 else 's'} since the last announcement."
    return text


def chime(rate: int = 22050) -> bytes:
    """A short two-note sound as a WAV file, made here: there is no sound file
    in the repository. About 0.7 s, mono, 16 bit."""
    notes = ((880.0, 0.28), (1174.66, 0.42))
    samples = []
    for pitch, seconds in notes:
        count = int(rate * seconds)
        for i in range(count):
            fade = min(1.0, i / (rate * 0.01)) * math.exp(-4.0 * i / count)
            samples.append(int(32767 * 0.5 * fade * math.sin(2 * math.pi * pitch * i / rate)))
    out = io.BytesIO()
    with wave.open(out, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return out.getvalue()


async def announce(mcp_manager, target: str, *, mode: str, text: str, volume: int | None,
                   notifier=None) -> dict:
    """Speak `text`, or play the chime, on one target, once. Never queued.

    Returns `{"target", "played", "via", "error"}`. `error` is the reason the
    announcement path gave: an unknown name, an offline, busy or quiet
    display, an unavailable player, or a failed text-to-speech request.
    """
    if mcp_manager is None and notifier is None:
        return {"target": target, "played": False, "via": None, "error": "the announcement path is not ready"}
    if notifier is None:
        from selene_agent.autonomy.notifiers import SpeakerNotifier

        notifier = SpeakerNotifier(mcp_manager, device=target, volume=volume / 100 if volume else None)
    try:
        if mode == "chime":
            played = await notifier.play(chime(), "audio/wav")
        else:
            played = await notifier.send(title="", body=text)
    except Exception as error:  # noqa: BLE001 - a speaker never stops the follower
        logger.warning(f"[camera-notify] announcement failed: {type(error).__name__}")
        return {"target": target, "played": False, "via": None, "error": "the announcement failed"}
    reason = None if played else str(notifier.error or "nothing played it")[:160]
    return {"target": target, "played": bool(played), "via": notifier.delivered_via if played else None,
            "error": reason}
