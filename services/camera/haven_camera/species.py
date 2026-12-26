"""One species per animal subject.

The detector names an animal frame by frame, and a cat has come out as a
"bear" for a whole track. Here every animal subject gets one species decided
over all its tracks and frames, weighted by the detector's confidence, and a
word on how sure that is. The tracks keep their own raw labels.

Cat, dog and bird are settled by the detector alone when its votes agree.
Anything else is put to the chat model once, with one close crop: split
votes, and every species that is unlikely at a house. An unlikely species
needs both the detector's majority and the model to name it, so a bear is
possible here but never on one voice alone.

Nothing here reads video. `decide` and `settle` only read a stored report.
"""

import json

# Settled by the detector alone.
HOUSE = ("cat", "dog", "bird")
# Wild or kept animals a yard can have. The detector has no class for them,
# so only the model can name them.
YARD = (
    "squirrel", "raccoon", "opossum", "rabbit", "deer", "fox", "coyote", "skunk", "rat",
    "chicken", "duck",
)
# Detector classes that are unlikely at a house. Each needs the detector's
# majority and the model's answer together.
UNLIKELY = ("bear", "horse", "sheep", "cow", "elephant", "zebra", "giraffe")
# What the model may answer. "none": no animal in the picture. "other": an
# animal that is not in the list. "unclear": it cannot tell.
ANSWERS = (*HOUSE, *YARD, *UNLIKELY, "other", "none", "unclear")
# An unlikely species' detector votes count this much against a house one.
UNLIKELY_WEIGHT = 0.5
# The detector settles a house species with at least this share of the
# weighted votes over at least this many detections. On the real cats and
# dogs of 2026-12-24 the shares were 0.89 to 1.0.
SETTLED_SHARE = 0.75
SETTLED_SAMPLES = 5
# From this share and this many detections the detector alone is "high".
SURE_SHARE = 0.9
SURE_SAMPLES = 15
# With the model away, a house species with this share is kept as a guess.
GUESS_SHARE = 0.5

SYSTEM = (
    "You name the animal in one close picture cut from a home security camera's video. "
    "Look only at the animal nearest the middle of the picture. "
    "Answer with one JSON object and nothing else, like this:\n"
    '{"animal": "cat"}\n'
    '"animal" is exactly one of: ' + ", ".join(ANSWERS) + ".\n"
    'Use "none" when the picture shows no animal, such as a person, an object or a shadow. '
    'Use "other" for an animal that is not in the list. '
    'Use "unclear" when the picture is too small, dark or blurred to tell. Do not guess.'
)
QUESTION = "What animal is this?"
SCHEMA = {
    "type": "object",
    "properties": {"animal": {"type": "string", "enum": list(ANSWERS)}},
    "required": ["animal"],
    "additionalProperties": False,
}


def votes(tracks) -> tuple:
    """(score per type, detections with a type) over the given tracks.

    A track analysed before its votes were kept has only its winning type:
    all of its detections then count for that.
    """
    found, samples = {}, 0
    for track in tracks:
        kept = track.get("types")
        if kept:
            for kind, (count, score) in kept.items():
                found[kind] = found.get(kind, 0.0) + score
                samples += count
        elif track.get("type"):
            points = track.get("points") or ()
            found[track["type"]] = found.get(track["type"], 0.0) + sum(p.get("score", 0.5) for p in points)
            samples += len(points)
    return {k: round(v, 2) for k, v in found.items()}, samples


def decide(tracks) -> dict:
    """The species of one animal subject from the detector's votes alone.

    `ask` is true when the votes cannot settle it and the model should look.
    """
    raw, samples = votes(tracks)
    weighted = {k: v * (UNLIKELY_WEIGHT if k in UNLIKELY else 1.0) for k, v in raw.items()}
    total = sum(weighted.values())
    found = {"name": None, "sure": "low", "source": "detector", "votes": raw, "samples": samples}
    if total <= 0:
        return {**found, "ask": True}
    top = max(sorted(weighted), key=weighted.get)
    share = weighted[top] / total
    found.update(detector=top, share=round(share, 2))
    if top in HOUSE and share >= SETTLED_SHARE and samples >= SETTLED_SAMPLES:
        sure = "high" if share >= SURE_SHARE and samples >= SURE_SAMPLES else "medium"
        return {**found, "name": top, "sure": sure, "ask": False}
    # Split votes, too few of them or an unlikely species: a guess at most.
    if top in HOUSE and share >= GUESS_SHARE:
        found["name"] = top
    return {**found, "ask": True}


def settle(species: dict, answer: str) -> dict:
    """The species after the model looked at one crop and gave `answer`."""
    found = {k: v for k, v in species.items() if k != "ask"}
    top, share = species.get("detector"), species.get("share", 0)
    if answer not in ANSWERS or answer in ("unclear", "other"):
        return found  # the detector's guess stands, still "low"
    if answer == "none":
        # The model sees no animal. Nothing is named: it may be an object.
        return {**found, "name": None, "sure": "low", "source": "model"}
    if answer in UNLIKELY:
        if answer == top and share >= GUESS_SHARE:
            return {**found, "name": answer, "sure": "medium", "source": "detector+model"}
        # One voice is not enough for an unlikely species.
        return {**found, "name": None, "sure": "low", "source": "model"}
    agreed = answer in (species.get("votes") or {})
    if answer == top:
        sure = "high"
    elif not agreed and top in HOUSE and share >= GUESS_SHARE:
        # The detector leans to a house animal and the model names another
        # one from a single picture: two plausible voices that disagree.
        sure = "low"
    else:
        sure = "medium"
    return {**found, "name": answer, "sure": sure, "source": "detector+model" if agreed else "model"}


def parse(text) -> str:
    """The model's one word. Raises ValueError when it is not in the list."""
    if not isinstance(text, str):
        raise ValueError("no answer")
    start, end = text.find("{"), text.rfind("}")
    try:
        answer = json.loads(text[start : end + 1])["animal"] if 0 <= start < end else text
    except (ValueError, KeyError, TypeError):
        raise ValueError("the answer was not the JSON object asked for") from None
    answer = str(answer).strip().strip('."').lower()
    if answer not in ANSWERS:
        raise ValueError("the answer was not one of the listed animals")
    return answer


def fingerprint(species: dict) -> str:
    """What a model answer rests on: the detector's votes."""
    return json.dumps([species.get("votes"), species.get("samples")], sort_keys=True)


def apply(analysis: dict) -> list:
    """Give every animal subject its species from the detector's votes.

    A model answer stored for the same votes is kept. Returns the ids of the
    subjects the model should look at.
    """
    tracks = {t.get("id"): t for t in analysis.get("tracks") or ()}
    pending = []
    for subject in analysis.get("subjects") or ():
        if subject.get("label") != "animal":
            continue
        if (subject.get("corrected") or {}).get("species"):
            continue  # the owner said what it is: see ``corrections``
        found = decide([tracks[i] for i in subject.get("tracks") or () if i in tracks])
        old = subject.get("species") or {}
        asked = old.get("model")
        if found.pop("ask"):
            same = bool(asked) and fingerprint(old) == fingerprint(found)
            if same and "answer" in asked:
                found = {**settle(found, asked["answer"]), "model": asked}
            elif not subject.get("static") and not subject.get("ignored"):
                pending.append(subject["id"])
                if same:
                    found["model"] = asked  # why the last question failed
        subject["species"] = found
    return pending


def words(species) -> str:
    """The species as the verdict model and the owner read it."""
    if not species:
        return ""
    name = species.get("name")
    guess = species.get("detector")
    if species.get("source") == "owner":
        if name:
            return f"{name}, named by the owner"
        wrong = species.get("not")
        if wrong:
            return f"species not settled, the owner said it is not {'an' if wrong[0] in 'aeiou' else 'a'} {wrong}"
        return "species not settled"
    if name:
        return f"{name}, {species.get('sure', 'low')} confidence"
    if (species.get("model") or {}).get("answer") == "none":
        return "species not settled, the picture may show no animal"
    if guess:
        return f"species not settled, the detector said {guess}"
    return "species not settled"
