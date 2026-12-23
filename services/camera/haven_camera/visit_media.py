"""Resolve only evidence with a single provable owner in this visit."""

from psycopg.rows import dict_row

from .media_volume import MissingMedia, locked_volume

# Owner IDs alone are insufficient. Bind a face to the chosen main frame
# and crop, or a silent clip to a member with a sighting inside the interval.
# Exclude shared files and derivatives with a different or unavailable parent.
VISIBLE_MEDIA = """
SELECT DISTINCT ON (e.start_at,e.id) e.id AS evidence_id, e.kind, e.expires_at, m.id AS member_id,
       f.id AS decision_id, e.start_at, e.end_at, e.size_bytes, e.digest
FROM camera_visits v
JOIN camera_current_members m ON m.visit_id=v.id
JOIN camera_observations o ON o.member_id=m.id AND o.camera=v.camera
LEFT JOIN camera_reviewed_faces f ON f.observation_id=o.id
JOIN camera_evidence e ON e.camera=v.camera AND e.revision=v.config_revision
  AND e.track_id=m.track_id AND e.owners && ARRAY[m.id,f.id] AND (
      (e.kind='clip' AND e.owners=ARRAY[m.id] AND e.epoch=o.epoch
       AND o.observed_at>=e.start_at AND o.observed_at<e.end_at)
   OR (e.kind<>'clip' AND f.result->>'outcome' IN ('identified','unmatched')
       AND e.owners=ARRAY[f.id] AND e.crop=f.crop
       AND e.epoch=(f.main_timing->>'epoch')::bigint
       AND e.start_at=(f.main_timing->>'observed_at')::timestamptz))
WHERE v.camera=%(camera)s
  AND NOT EXISTS (SELECT FROM camera_recordings r WHERE r.id=e.id)
  AND o.kind='object' AND e.state='ready' AND NOT e.blocked AND e.expires_at>%(now)s
  AND (o.source<>'clear' OR EXISTS (
       SELECT FROM camera_member_paths path WHERE path.member_id=m.id
         AND path.mask_revision=e.mask_revision))
  AND (e.parent_id IS NULL OR EXISTS (
       SELECT FROM camera_evidence p WHERE p.id=e.parent_id AND p.owners=e.owners
         AND p.camera=e.camera AND p.revision=e.revision AND p.mask_revision=e.mask_revision
         AND p.track_id=e.track_id
         AND p.epoch=e.epoch AND p.start_at=e.start_at AND p.crop=e.crop
         AND p.state='ready' AND NOT p.blocked AND p.expires_at>%(now)s))
  AND NOT EXISTS (SELECT FROM camera_evidence_erased d
       WHERE (d.scope='owner' AND d.id=ANY(e.owners))
          OR (d.scope='evidence' AND d.id IN (e.id,e.parent_id)))
"""


_MEDIA = VISIBLE_MEDIA + " AND v.id=%(visit)s AND v.revision=%(revision)s"


def references(cur, visit, now):
    rows = cur.execute(
        _MEDIA + " ORDER BY e.start_at,e.id LIMIT 512",
        {
            "visit": visit["visit_id"],
            "camera": visit["camera"],
            "revision": visit["revision"],
            "now": now,
        },
    )
    faces, clips = [], []
    for row in rows:
        item = {k: row[k] for k in ("evidence_id", "kind", "expires_at")}
        if row["kind"] == "clip":
            clips.append(
                dict(
                    item,
                    member_id=row["member_id"],
                    start_at=row["start_at"],
                    end_at=row["end_at"],
                )
            )
        else:
            faces.append(dict(item, decision_id=row["decision_id"]))
    return faces, clips


def read(feed, root, camera, visit, revision, evidence):
    """Read-only connection. Check membership and retention again after file I/O."""
    if root is None:
        raise MissingMedia
    (volume,) = feed.db.execute(
        "SELECT media_volume FROM camera_settings_state"
    ).fetchone()

    def current():
        with feed.db.cursor(row_factory=dict_row) as cur:
            row = cur.execute(
                _MEDIA + " AND e.id=%(id)s LIMIT 1",
                {
                    "camera": camera,
                    "visit": visit,
                    "revision": revision,
                    "id": evidence,
                    "now": feed.clock(),
                },
            ).fetchone()
        if not row:
            raise MissingMedia
        return row["kind"], row["size_bytes"], row["digest"]

    with locked_volume(root / volume.hex, shared=True) as files:
        kind, size, digest = current()
        data = files.read(evidence, size, digest)
        if current() != (kind, size, digest):
            raise MissingMedia
        return kind, data


def recording(cur, camera, visit, revision, now):
    """A finalized original belongs to the closed visit, never to a track."""
    return cur.execute(
        """SELECT r.id AS recording_id, r.review_at, r.start_ms, r.end_ms-r.start_ms AS duration_ms,
                  e.expires_at,e.size_bytes,e.digest,s.media_volume,e.mask_revision
           FROM camera_visits v JOIN camera_recordings r ON r.visit_id=v.id
           JOIN camera_evidence e ON e.id=r.id CROSS JOIN camera_settings_state s
           WHERE s.singleton AND v.id=%s AND v.camera=%s AND v.revision=%s AND v.state='closed'
             AND r.end_ms IS NOT NULL AND r.visit_revision<=v.revision
             AND e.camera=v.camera AND e.revision=v.config_revision AND e.kind='clip'
             AND e.owners=ARRAY[v.id] AND e.track_id IS NULL
             AND e.state='ready' AND NOT e.blocked AND e.expires_at>%s
             AND NOT EXISTS (SELECT FROM camera_visit_moves WHERE from_id=v.id OR to_id=v.id)
             AND EXISTS (SELECT FROM camera_current_members m JOIN camera_observations o
                         ON o.member_id=m.id WHERE m.visit_id=v.id AND o.camera=v.camera
                         AND o.kind='object' AND o.source IN ('tracker','clear'))
             AND NOT EXISTS (SELECT FROM camera_visit_members m
                 JOIN camera_evidence_erased d ON d.scope='owner' AND d.id IN (m.id,m.track_id)
                 WHERE m.visit_id=v.id)
             AND NOT EXISTS (SELECT FROM camera_evidence_erased d
                 WHERE (d.scope='owner' AND d.id=v.id)
                    OR (d.scope='evidence' AND d.id=e.id))""",
        (visit, camera, revision, now),
    ).fetchone()


def reference(row):
    return {k: row[k] for k in ("recording_id", "review_at", "duration_ms", "expires_at")}
