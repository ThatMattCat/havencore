"""Diversity policy for verified, named subjects. Suggestions never enter search."""

import asyncio
from collections import Counter

from fastapi import HTTPException

import config
import gallery
import matching
import snapshots
from db import db
from evidence import Conditions, Subject


TARGETS = ("front", "left", "right", "day", "ir", "outdoor", "hat")
SUGGESTION_LIMIT = 5
# A redundancy veto only. Never relax the identity or quality thresholds.
DUPLICATE_SIMILARITY = .97


def tags(view):
    conditions = view["conditions"]
    return {tag for tag in (
        conditions.angle, conditions.lighting,
        "outdoor" if conditions.outdoor else None, "hat" if conditions.hat else None,
    ) if tag}


def bucket(view):
    conditions = view["conditions"]
    return view["camera"], conditions.angle, conditions.lighting


def _views(rows):
    return [dict(row, conditions=Conditions.model_validate_json(row["conditions"])
                 if row["conditions"] else Conditions()) for row in rows]


async def references(conn, person):
    return _views(await conn.fetch("""
        SELECT id, detection_id, is_primary, source, quality_score, created_at,
               conditions, subject->>'camera' AS camera, subject->>'sha256' AS digest, subject, path
        FROM face_images WHERE person_id=$1 ORDER BY is_primary DESC, created_at DESC, id
    """, person))


async def candidates(conn, person):
    rows = await conn.fetch("""
        SELECT s.*, d.review_state, d.camera, d.captured_at, d.snapshot_path, d.subject, d.subject->>'sha256' AS digest
          FROM face_suggestions s JOIN face_detections d ON d.id=s.detection_id
         WHERE s.person_id=$1 AND s.expires_at>now() AND s.revision=d.revision
           AND d.person_id=s.person_id AND d.subject IS NOT NULL
           AND NOT d.embedding_contributed AND d.review_state<>'rejected'
    """, person)
    return [view for view in _views(rows) if enabled(view)]


def limits_for(view):
    profile = config.QUALITY_PROFILES.get(view["camera"])
    lighting = view["conditions"].lighting
    if not profile or not lighting:
        return None
    return getattr(profile, lighting)


def enabled(view):
    limits = limits_for(view)
    return limits and (limits.automatic_learning or limits.suggest_references)


def rank(photos, suggestions):
    """Prefer missing conditions, then new cameras, then better evidence.
    Recompute gaps after each choice. Keep one suggestion per view.
    """
    covered = set().union(*(tags(p) for p in photos))
    cameras = {p["camera"] for p in photos}
    seen = {bucket(p) for p in photos}
    digests = {p["digest"] for p in photos}
    for _ in range(SUGGESTION_LIMIT):
        best = max((s for s in suggestions if bucket(s) not in seen and s["digest"] not in digests),
                   default=None,
                   key=lambda s: (len(tags(s) - covered), s["camera"] not in cameras,
                                  s["quality_score"], s["similarity"], s["captured_at"],
                                  s["detection_id"]))
        if not best:
            break
        yield best
        covered.update(tags(best))
        cameras.add(best["camera"])
        seen.add(bucket(best))
        digests.add(best["digest"])


async def quarantine(conn, row, photos, conditions, quality, confidence, reason):
    person = row["person_id"]
    await conn.execute("""
        INSERT INTO face_suggestions
            (detection_id, person_id, revision, conditions, quality_score, similarity, reason)
        VALUES ($1,$2,$3,$4,$5,$6,$7) ON CONFLICT (detection_id) DO NOTHING
    """, row["id"], person, row["revision"], conditions.model_dump_json(), quality, confidence, reason)
    keep = [s["detection_id"] for s in rank(photos, await candidates(conn, person))]
    await conn.execute("""
        DELETE FROM face_suggestions WHERE person_id=$1 AND NOT (detection_id=ANY($2::uuid[]))
    """, person, keep)


def _available(photo):
    try:
        data = snapshots.resolve(photo["path"]).read_bytes()
        Subject.verify(photo, data)
        return data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9")
    except (OSError, ValueError):
        return False


async def summary(person):
    async with gallery.lock:
        if not await db.pool.fetchval("SELECT 1 FROM people WHERE id=$1", person):
            raise HTTPException(404, "person not found")
        photos = await references(db.pool, person)
        pending = await candidates(db.pool, person)

    # Avoid holding up live matches while reading the files. A subsequent
    # review needs a fresh subject preview and a current revision.
    def report():
        counts = Counter()
        cameras = Counter()
        images, usable = [], []
        for p in photos:
            available = _available(p)
            if available:
                usable.append(p)
                counts.update(tags(p))
                if p["camera"]:
                    cameras[p["camera"]] += 1
            automatic = p["source"] == "detection_auto"
            images.append(dict(id=p["id"], source=p["source"], detection_id=p["detection_id"],
                               automatic=automatic, is_primary=p["is_primary"], available=available,
                               camera=p["camera"], conditions=p["conditions"]))
        suggestions = []
        for s in rank(usable, [s for s in pending if snapshots.available(s)]):
            suggestions.append({key: s[key] for key in (
                "detection_id", "revision", "review_state", "camera", "captured_at", "conditions", "reason",
                "quality_score", "similarity", "expires_at",
            )})
        return dict(person_id=person, images=images, suggestions=suggestions,
                    coverage={tag: counts[tag] for tag in TARGETS}, cameras=dict(cameras),
                    missing=[tag for tag in TARGETS if not counts[tag]])

    return await asyncio.to_thread(report)


async def make_room(conn, photos, candidate):
    """Never trade away the only example of a condition or camera.
    Protect references needed to trace a subsequent correction.
    """
    cap = config.MAX_EMBEDDINGS_PER_PERSON
    if len(photos) < cap:
        return True
    if len(photos) > cap:
        return False
    counts = Counter(tag for p in photos for tag in tags(p))
    cameras = Counter(p["camera"] for p in photos)
    if tags(candidate).issubset(counts) and candidate["camera"] in cameras:
        return False
    for p in sorted(photos, key=lambda p: (p["quality_score"] or 0, p["created_at"], p["id"])):
        if p["source"] != "detection_auto" or p["is_primary"]:
            continue
        if any(counts[tag] == 1 for tag in tags(p) - tags(candidate)):
            continue
        if p["camera"] and cameras[p["camera"]] == 1 and p["camera"] != candidate["camera"]:
            continue
        if await db.evict_automatic(conn, p["id"]):
            return True
    return False


async def consider(conn, row, face, evidence, quality, confidence, limits, directory):
    """Called inside the gallery transaction after checking revision and file."""
    person = row["person_id"]
    conditions = evidence.conditions
    candidate = dict(camera=row["camera"], conditions=conditions)
    if (limits != limits_for(candidate) or not conditions.angle or not matching.valid_embedding(face)
            or await gallery.duplicate(conn, person, evidence)):
        return False
    photos = await references(conn, person)
    if any(bucket(p) == bucket(candidate) for p in photos):
        return False

    # A different view may have supplied the weakest score in the burst.
    # Check the selected face itself against the latest committed gallery.
    current = await asyncio.to_thread(matching.match_views, [face])
    if current.person != person or current.score >= DUPLICATE_SIMILARITY:
        return False
    basis = row["matched_images"] or []
    approved = {p["id"] for p in photos if p["id"] in basis and p["subject"]
                and p["source"] in ("upload", "agent_enroll", "guided", "detection_confirmed")
                and await asyncio.to_thread(_available, p)}
    reason = None
    confidence = min(confidence, current.score)
    selected = await db.resolve_match(current, conn=conn)
    if selected is None:
        return False
    if not selected or not set(selected) <= set(basis) <= approved:
        reason = "unverified_basis"
    elif not confidence >= config.IMPROVEMENT_THRESHOLD:
        reason = "weak_match"
    elif not limits.automatic_learning:
        reason = "review_only"
    elif not await make_room(conn, photos, candidate):
        reason = "gallery_full"
    if reason:
        await quarantine(conn, row, photos, conditions, quality, confidence, reason)
        return False

    if await asyncio.to_thread(snapshots.read, row) != evidence.photo:
        # make_room may already have selected a replacement. Roll back.
        raise ValueError("Source snapshot changed")
    await gallery.persist(
        conn=conn, directory=directory, person_id=person, evidence=evidence,
        embedding=face.normed_embedding, quality_score=quality, source="detection_auto",
        detection_id=row["id"], is_primary=False, basis_images=basis,
    )
    await conn.execute("UPDATE face_detections SET embedding_contributed=true WHERE id=$1", row["id"])
    return True
