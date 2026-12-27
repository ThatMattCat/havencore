"""Text rewritten for a voice. Every input here is invented."""
import pytest
from fastapi import HTTPException

from selene_agent.api import tts
from selene_agent.utils import config
from selene_agent.utils.speech_text import for_speech

CASES = [
    # Markdown
    ("It is **bold** and *slanted* and __also__ `code`.", "It is bold and slanted and also code."),
    ("# Summary\nAll fine", "Summary. All fine."),
    ("Here you go:\n- Lights: on\n- Fan: off", "Here you go: Lights: on. Fan: off."),
    ("1. First item\n2. Second", "1. First item. 2. Second."),
    ("| Room | Temp |\n|---|---|\n| Den | 70 |", "Room, Temp. Den, 70."),
    ("Read [the guide](https://example.com/a/b).", "Read the guide."),
    ("See https://www.example.com/page or http://10.0.0.9:6002/x.", "See example.com or a link."),
    ("I set kitchen_lights and light.den_lamp.", "I set kitchen lights and light den lamp."),
    # Things never spoken
    ("Done. <<EXPRESSION:happy>>", "Done."),
    ("<think>plan</think>Done 😀 ok", "Done ok."),
    ("[chuckle] Easy.", "Easy."),
    # Symbols and numbers
    ("It is 72°F, or 22 °C, down from -5°.", "It is 72 degrees Fahrenheit, or 22 degrees Celsius, down from minus 5 degrees."),
    ("About 10-15 minutes, between 50-150 lux, 1990-2000.", "About 10 to 15 minutes, between 50 and 150 lux, 1990 to 2000."),
    ("Call 555-1234 or (206) 555-0199.", "Call 5 5 5, 1 2 3 4 or 2 0 6, 5 5 5, 0 1 9 9."),
    ("Run 1225-130153 is a 2-for-1, 5-star, well-known deal.", "Run 1225-130153 is a 2-for-1, 5-star, well-known deal."),
    ("At 3:30 PM, 07:05, 4:00 p.m., 12:00 and 19:45:10.", "At 3 30 PM, 7 oh 5, 4 PM, 12 o'clock and 19 45."),
    ("On 2026-12-27 and 1/5/27.", "On December 27, 2026 and January 5, 2027."),
    ("5kWh, 2.4 GHz, 10km, 6ft, 12V, 1 kg, 1 kW.", "5 kilowatt hours, 2.4 gigahertz, 10 kilometers, 6 feet, 12 volts, 1 kilogram, 1 kilowatt."),
    ("Take 500mg in 250 ml.", "Take 500 milligrams in 250 milliliters."),
    ("A 5 A fuse 3 m away at 1,013.2 hPa.", "A 5 A fuse 3 m away at 1,013.2 hPa."),
    ("1/2 cup, 3x faster, 24/7, ~10 mins, #3.", "one half cup, 3 times faster, 24/7, about 10 minutes, number 3."),
    ("44 tok/s, smoke/CO, and/or, x = 5.", "44 tok per second, smoke or CO, and or, x equals 5."),
    ("Wait \u2014 it\u2019s \u201cfine\u201d\u2026", "Wait, it's \"fine\"..."),
    # Left for the engine, which already reads these well
    ("That is $4.50, 15% more, the 2nd of 1,234 at 68.5.", "That is $4.50, 15% more, the 2nd of 1,234 at 68.5."),
    ("Around 3 p.m. at blated.com (roughly).", "Around 3 p.m. at blated.com (roughly)."),
]


@pytest.mark.parametrize("written,spoken", CASES)
def test_for_speech(written, spoken):
    assert for_speech(written) == spoken
    # Cleaning what is already clean changes nothing.
    assert for_speech(spoken) == spoken


def test_reaction_tags_survive_only_for_chatterbox():
    text = "[sigh] Fine. [note] <<EXPRESSION:sad>>"
    assert for_speech(text, reaction_tags=True) == "[sigh] Fine. note."
    assert for_speech(text) == "Fine. note."


def test_nothing_speakable():
    assert for_speech("") == ""
    assert for_speech("**  ** 😀") == ""


def test_route_cleans_unless_told_not_to(monkeypatch):
    monkeypatch.setattr(config, "TTS_PROVIDER", "kokoro")
    written = "**Hi** [laugh] it is 70°F"
    assert tts._spoken(tts.SpeakRequest(text=written)) == "Hi it is 70 degrees Fahrenheit."
    assert tts._spoken(tts.SpeakRequest(text=written, clean=False)) == written
    monkeypatch.setattr(config, "TTS_PROVIDER", "chatterbox")
    assert tts._spoken(tts.SpeakRequest(text=written)).startswith("Hi [laugh] it is")
    with pytest.raises(HTTPException) as err:
        tts._spoken(tts.SpeakRequest(text="😀"))
    assert err.value.status_code == 400
