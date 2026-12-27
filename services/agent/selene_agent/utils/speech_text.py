"""Rewrite a written reply so a speech engine can read it aloud.

The chat model writes for a screen: markdown, symbols, glued units, links.
The speech engines read plain numbers, money, percentages, ordinals and years
well, and drop or mangle most of the rest (checked against Kokoro's
pronunciation step on 2026-12-27). ``for_speech`` therefore leaves ordinary
numbers alone and rewrites only what an engine cannot say.

It is applied where text leaves the agent for the engine: the ``/api/tts``
proxy routes and ``TTSClient``. It never touches the text shown in chat.
"""
from __future__ import annotations

import re
import unicodedata

# Reaction tags Chatterbox speaks (see SYSTEM_PROMPT_PARALINGUISTIC_ADDENDUM).
REACTION_TAGS = (
    "laugh", "chuckle", "sigh", "gasp", "groan", "cough", "sniff",
    "clear throat", "shush",
)
_REACTION = re.compile(r"\[(?:%s)\]" % "|".join(REACTION_TAGS))

_MONTHS = (
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
)
_FRACTIONS = {
    "1/2": "one half", "1/3": "one third", "2/3": "two thirds",
    "1/4": "one quarter", "3/4": "three quarters",
}
# Unit -> (one, many). Single letters are only read as units when they touch
# the number ("12V"), because "5 A" or "3 m" is too often something else.
_UNITS = {
    "kWh": ("kilowatt hour", "kilowatt hours"), "Wh": ("watt hour", "watt hours"),
    "kW": ("kilowatt", "kilowatts"), "mAh": ("milliamp hour", "milliamp hours"),
    "km": ("kilometer", "kilometers"), "cm": ("centimeter", "centimeters"),
    "mm": ("millimeter", "millimeters"), "mi": ("mile", "miles"),
    "mph": ("mile per hour", "miles per hour"),
    "km/h": ("kilometer per hour", "kilometers per hour"),
    "ft": ("foot", "feet"), "lb": ("pound", "pounds"), "lbs": ("pound", "pounds"),
    "oz": ("ounce", "ounces"), "kg": ("kilogram", "kilograms"),
    "mg": ("milligram", "milligrams"), "ml": ("milliliter", "milliliters"),
    "mL": ("milliliter", "milliliters"),
    "GB": ("gigabyte", "gigabytes"), "MB": ("megabyte", "megabytes"),
    "TB": ("terabyte", "terabytes"), "KB": ("kilobyte", "kilobytes"),
    "ms": ("millisecond", "milliseconds"), "GHz": ("gigahertz", "gigahertz"),
    "MHz": ("megahertz", "megahertz"), "kHz": ("kilohertz", "kilohertz"),
    "Hz": ("hertz", "hertz"), "Mbps": ("megabit per second", "megabits per second"),
    "Gbps": ("gigabit per second", "gigabits per second"),
    "dB": ("decibel", "decibels"), "ppm": ("part per million", "parts per million"),
    "hrs": ("hour", "hours"), "hr": ("hour", "hours"),
    "mins": ("minute", "minutes"), "min": ("minute", "minutes"),
    "secs": ("second", "seconds"), "sec": ("second", "seconds"),
}
_GLUED_ONLY = {
    "W": ("watt", "watts"), "V": ("volt", "volts"), "A": ("amp", "amps"),
    "m": ("meter", "meters"), "g": ("gram", "grams"), "s": ("second", "seconds"),
    "h": ("hour", "hours"), "L": ("liter", "liters"),
}
_NUM = r"\d+(?:,\d{3})*(?:\.\d+)?"
_UNIT_RE = re.compile(
    r"(?<![\w.])(%s) ?(%s)(?![\w/])"
    % (_NUM, "|".join(sorted(map(re.escape, _UNITS), key=len, reverse=True)))
)
_GLUED_RE = re.compile(
    r"(?<![\w.])(%s)(%s)(?![\w/])" % (_NUM, "|".join(_GLUED_ONLY))
)


def _unit(table):
    def swap(m: re.Match) -> str:
        one, many = table[m.group(2)]
        return f"{m.group(1)} {one if m.group(1) == '1' else many}"
    return swap


def _iso_date(m: re.Match) -> str:
    year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return m.group(0)
    return f"{_MONTHS[month - 1]} {day}, {year}"


def _us_date(m: re.Match) -> str:
    month, day, year = int(m.group(1)), int(m.group(2)), m.group(3)
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return m.group(0)
    if len(year) == 2:
        year = "20" + year
    return f"{_MONTHS[month - 1]} {day}, {year}"


def _clock(m: re.Match) -> str:
    hour, minute, suffix = m.group(1), m.group(2), m.group(3) or ""
    if int(hour) > 23 or int(minute) > 59:
        return m.group(0)
    suffix = suffix.replace(".", "").upper()
    hour = str(int(hour)) if suffix or int(hour) else hour
    if minute == "00":
        said = hour if suffix else f"{hour} o'clock"
    elif minute[0] == "0":
        said = f"{hour} oh {minute[1]}"
    else:
        said = f"{hour} {minute}"
    return f"{said} {suffix}".strip()


def _range(m: re.Match) -> str:
    low, high = m.group(1), m.group(2)
    # 555-1234 is a phone number and 1225-130153 an id, not a range.
    if int(high) <= int(low) or len(high) - len(low) > 1 or len(high) > 4:
        return m.group(0)
    if len(low) == 3 and len(high) == 4:
        return m.group(0)
    return f"{low} to {high}"


def _digits(m: re.Match) -> str:
    groups = re.findall(r"\d+", m.group(0))
    return ", ".join(" ".join(g) for g in groups)


def _link(m: re.Match) -> str:
    host = re.sub(r"^www\.", "", m.group(1))
    if re.fullmatch(r"[\d.:\[\]a-fA-F]+", host) or "." not in host:
        return "a link"
    return host.split(":")[0]


def _identifier(m: re.Match) -> str:
    return re.sub(r"[._]+", " ", m.group(0))


def _end_line(line: str) -> str:
    line = line.strip()
    if line and line[-1] not in ".!?:;,\u2026":
        line += "."
    return line


def for_speech(text: str, *, reaction_tags: bool = False) -> str:
    """Return ``text`` as a voice should say it.

    ``reaction_tags`` keeps Chatterbox's ``[laugh]`` style tags; other
    engines would read them out, so they are removed by default.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)

    # Things that are never spoken.
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.S)
    text = re.sub(r"<<[A-Z_]+:[^<>]*>>", " ", text)
    held: list[str] = []
    if reaction_tags:
        def hold(m: re.Match) -> str:
            held.append(m.group(0))
            return f"\x00{len(held) - 1}\x00"
        text = _REACTION.sub(hold, text)
    else:
        text = _REACTION.sub(" ", text)

    # Markdown.
    text = re.sub(r"```[\w-]*\n?", " ", text)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\((?:[^)]*)\)", r"\1", text)
    text = re.sub(r"https?://([^\s/)>\]]+)[^\s)>\]]*", _link, text)
    text = re.sub(r"(?m)^[ \t]{0,3}#{1,6}[ \t]+", "", text)
    text = re.sub(r"(?m)^[ \t]{0,3}>[ \t]?", "", text)
    text = re.sub(r"(?m)^[ \t]*[-*+\u2022][ \t]+", "", text)
    text = re.sub(r"(?m)^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$", "", text)
    text = re.sub(r"(?m)^[ \t]*\|?[ \t:|-]*-{3,}[ \t:|-]*\|?[ \t]*$", "", text)
    text = re.sub(
        r"(?m)^[ \t]*\|(.*)\|[ \t]*$",
        lambda m: ", ".join(c.strip() for c in m.group(1).split("|")), text,
    )
    text = re.sub(r"(\*\*|__|~~)(?=\S)(.+?)(?<=\S)\1", r"\2", text)
    text = re.sub(r"(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])", r"\1", text)
    text = re.sub(r"(?<!\w)_(?=\S)([^_\n]+?)(?<=\S)_(?!\w)", r"\1", text)
    text = text.replace("`", "")
    text = re.sub(r"\b[A-Za-z][A-Za-z0-9]*(?:[._][A-Za-z0-9]+)*_[A-Za-z0-9._]+\b", _identifier, text)

    # Each line becomes a sentence, so a list is not read as one run-on.
    text = " ".join(filter(None, (_end_line(line) for line in text.split("\n"))))

    # Punctuation the engines do not know.
    for old, new in (
        ("\u201c", '"'), ("\u201d", '"'), ("\u2018", "'"), ("\u2019", "'"),
        ("\u2026", "..."), ("\u00a0", " "), ("\u2192", " to "), ("->", " to "),
        ("\u00d7", " times "), ("\u2248", " about "), ("\u2265", " at least "),
        ("\u2264", " at most "), ("\u00b1", " plus or minus "),
    ):
        text = text.replace(old, new)
    text = re.sub(r"\s*[\u2014\u2013]\s*(?=\D)", ", ", text)
    text = re.sub(r"(?<=\d)\s?[\u2014\u2013]\s?(?=\d)", "-", text)

    # Numbers with something attached.
    text = re.sub(r"\b(\d{4})-(\d{2})-(\d{2})\b", _iso_date, text)
    text = re.sub(r"\b(\d{1,2})/(\d{1,2})/(\d{4}|\d{2})\b", _us_date, text)
    text = re.sub(
        r"(?<![\d:])(\d{1,2}):(\d{2})(?::\d{2})?(?:\s?([AaPp]\.?[Mm]\b\.?))?(?![\d:])",
        _clock, text,
    )
    text = re.sub(r"(?<![\w-])(?:\(?\d{3}\)?[-. ])?\d{3}-\d{4}(?![\w-])", _digits, text)
    text = re.sub(r"(?<![\w.-])-(?=\d)", "minus ", text)
    text = re.sub(r"\s?\u00b0\s?F\b", " degrees Fahrenheit", text)
    text = re.sub(r"\s?\u00b0\s?C\b", " degrees Celsius", text)
    text = re.sub(r"\s?\u00b0", " degrees", text)
    text = re.sub(r"\b1 degrees\b", "1 degree", text)
    text = re.sub(r"(?<![\w.,-])(\d+)-(\d+)(?![\w-]|[.,]\d)", _range, text)
    text = re.sub(r"(?i)\b(between \d+) to (?=\d)", r"\1 and ", text)
    text = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)x\b", r"\1 times", text)
    text = re.sub(r"(?<!\S)~\s?(?=\d)", "about ", text)
    text = re.sub(r"(?<![\w&])#(?=\d)", "number ", text)
    text = re.sub(
        r"(?<![\w/.])(?:%s)(?![\w/.])" % "|".join(_FRACTIONS),
        lambda m: _FRACTIONS[m.group(0)], text,
    )
    text = _UNIT_RE.sub(_unit(_UNITS), text)
    text = _GLUED_RE.sub(_unit(_GLUED_ONLY), text)
    text = re.sub(r"(?<=\w)\s?=\s?(?=\w)", " equals ", text)
    text = re.sub(r"(?i)\band/or\b", "and or", text)
    text = re.sub(
        r"(?<=\w)/(?=(?:s|sec|second|min|minute|h|hr|hour|day|week|month|year)\b)",
        " per ", text,
    )
    text = re.sub(r"\bper (?:s|sec)\b", "per second", text)
    text = re.sub(r"\bper min\b", "per minute", text)
    text = re.sub(r"\bper (?:h|hr)\b", "per hour", text)
    text = re.sub(r"(?<=[A-Za-z])/(?=[A-Za-z])", " or ", text)

    # Whatever is left that no voice can say: emojis, stray markup.
    text = "".join(
        ch if ch == "\x00" or unicodedata.category(ch)[0] in "LNZ" or ch in ".,!?;:'\"()-%$&+/@"
        else " "
        for ch in text
    )
    for i, tag in enumerate(held):
        text = text.replace(f"\x00{i}\x00", tag)
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"([.!?;:,])(?:\s*[.;:,])+", r"\1", text.replace("...", "\x01"))
    text = text.replace("\x01", "...").strip()
    return text if any(ch.isalnum() for ch in text) else ""
