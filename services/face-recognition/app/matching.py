"""Independent ArcFace comparisons. No combined query vectors."""

from dataclasses import dataclass
import math
from uuid import UUID

import numpy as np

import config
from face_qdrant import vector_store


@dataclass(frozen=True)
class Match:
    person: UUID | None = None
    score: float | None = None
    # None with no person means a clean miss (including an empty gallery).
    reason: str | None = None
    images: tuple[UUID, ...] = ()


def valid_embedding(face) -> bool:
    vector = getattr(face, "normed_embedding", None)
    return (isinstance(vector, np.ndarray) and vector.ndim == 1
            and np.isclose(np.linalg.norm(vector), 1.0))


def consistent(a, b) -> bool:
    """Two normalized views must themselves clear the identity threshold."""
    return (valid_embedding(a) and valid_embedding(b)
            and a.normed_embedding.shape == b.normed_embedding.shape
            and float(np.dot(a.normed_embedding, b.normed_embedding)) > config.MATCH_THRESHOLD)


def _rank(face) -> Match:
    # The automatic cap does not limit manual enrollments. Expand an exact
    # search until another person appears or the gallery is exhausted.
    limit = 8
    while True:
        hits = vector_store.query(face.normed_embedding, limit)
        scores = {}
        images = {}
        for hit in hits:
            try:
                score = float(hit.score)
                if not math.isfinite(score) or not -1 <= score <= 1:
                    return Match(reason="invalid_score")
            except (AttributeError, TypeError, ValueError):
                return Match(reason="invalid_score")
            try:
                person = UUID(str(hit.payload.get("person_id")))
            except (AttributeError, ValueError):
                return Match(reason="invalid_person_id_in_payload")
            if person not in scores or score > scores[person]:
                scores[person] = score
                raw = hit.payload.get("face_image_id")
                try:
                    images[person] = (UUID(str(raw)),) if raw is not None else ()
                except ValueError:
                    return Match(reason="invalid_reference")
        if len(scores) >= 2 or len(hits) < limit:
            break
        if limit >= 1024:
            return Match(reason="incomplete_gallery_search")
        limit *= 2

    if not scores:
        return Match()
    ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    winner, score = ranked[0]
    if not score > config.MATCH_THRESHOLD:
        return Match(score=score)
    if len(ranked) > 1 and score - ranked[1][1] < config.MATCH_MARGIN:
        return Match(score=score, reason="ambiguous_identity")
    return Match(winner, score, images=images[winner])


def match_views(faces) -> Match:
    """Require agreement across distinct views. A miss cannot vote for a name."""
    matches = []
    for face in faces:
        result = _rank(face)
        if result.reason:
            return result
        if matches and matches[0].person != result.person:
            return Match(reason="conflicting_views")
        matches.append(result)
    if not matches or matches[0].person is None:
        return Match(score=max((m.score for m in matches if m.score is not None), default=None))
    # The weakest agreeing view also has to pass any improvement threshold.
    images = tuple(dict.fromkeys(image for match in matches for image in match.images))
    return Match(matches[0].person, min(m.score for m in matches), images=images)
