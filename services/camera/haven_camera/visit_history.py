"""Visit retention under the media volume lock and exclusive settings row lock."""

import gzip
import os
import tempfile
from datetime import timedelta

from .routes import MAX_ERROR_MS
from .settings import VisitHistory
from .settings_io import SettingsError
from .visit_feed import transaction, utcnow

# Never cut through the maximum notice, continuity or cross-camera window.
GRACE = timedelta(minutes=5)
BATCH = 128

# A split can leave the hidden first pass in a different visit. There is no
# safe person-to-person mapping. Withdraw all archived paths of the same
# class in that interval, without touching a surviving Clear subject.
WITHDRAW_PATHS = """
    , affected AS (
        SELECT DISTINCT m.replay_id,o.label FROM withdrawn w
        JOIN camera_visit_members m ON m.id=w.id
        JOIN camera_observations o ON o.member_id=m.id
        WHERE m.replay_id IS NOT NULL AND m.superseded_revision IS NULL
    )
    DELETE FROM camera_member_paths p WHERE p.member_id IN (
        SELECT id FROM withdrawn UNION ALL
        SELECT m.id FROM affected a JOIN camera_visit_members m USING(replay_id)
        JOIN camera_member_paths path ON path.member_id=m.id
        JOIN camera_observations o ON o.id=path.anchor_id AND o.label=a.label
        WHERE m.superseded_revision IS NOT NULL
    )
"""

_DUE = """
    SELECT id FROM (
        SELECT id,last_at,row_number() OVER (
            PARTITION BY camera ORDER BY last_at DESC,id
        ) AS rank
        FROM camera_visits WHERE state='closed'
    ) closed
    WHERE last_at <= %(safe)s AND (last_at <= %(cutoff)s OR rank > %(keep)s)
"""


def _limits(policy, now):
    return {
        "safe": now - GRACE,
        "cutoff": now - timedelta(days=policy.days),
        "keep": policy.visits_per_camera,
    }


def preview(db, policy: VisitHistory, now=None):
    """Count all affected visits, even if maintenance will take several batches."""
    return db.execute(
        "SELECT count(*) FROM (" + _DUE + ") due", _limits(policy, now or utcnow())
    ).fetchone()[0]


def sweep(cur, policy: VisitHistory, now):
    due = cur.execute(
        _DUE + " ORDER BY last_at,id LIMIT %(batch)s",
        {**_limits(policy, now), "batch": BATCH},
    ).fetchall()
    if due:
        cur.execute(
            """CREATE TEMP TABLE doomed ON COMMIT DROP AS
               SELECT id FROM camera_visits WHERE id=ANY(%s)""",
            ([row["id"] for row in due],),
        )
        _remove(cur)
    _compact_edits(cur)
    # Preserve a contiguous tail including every unexpired actionable revision.
    # An old first event can still page through visits, but cannot resume changes.
    cur.execute(
        """UPDATE camera_visit_cursor SET discarded_through=greatest(
               discarded_through, least(position-%s, (
                   SELECT min(o.position)-1 FROM camera_visit_outbox o
                   JOIN camera_visits v ON v.id=o.visit_id AND v.revision=o.revision
                   WHERE o.status IN ('pending','sent') AND o.expires_at>%s
               ))) WHERE singleton""",
        (policy.changes, now),
    )
    _compact_changes(cur)


def _remove(cur):
    """Drop whole visits. Follow current membership, including after regrouping."""
    cur.execute(
        """INSERT INTO camera_visit_erased(camera,erased_through)
           SELECT camera,max(last_at) FROM camera_visits JOIN doomed USING(id) GROUP BY camera
           ON CONFLICT(camera) DO UPDATE SET erased_through=greatest(
               camera_visit_erased.erased_through,excluded.erased_through)"""
    )
    cur.execute(
        """CREATE TEMP TABLE lost_members ON COMMIT DROP AS
           SELECT id FROM camera_visit_members WHERE visit_id IN (SELECT id FROM doomed)"""
    )
    cur.execute("WITH withdrawn AS (SELECT id FROM lost_members)" + WITHDRAW_PATHS)
    cur.execute(
        """CREATE TEMP TABLE lost_observations ON COMMIT DROP AS
           SELECT id FROM camera_observations WHERE member_id IN (SELECT id FROM lost_members)"""
    )
    # Keep erasures for real attachments, including shared files. Avoid a
    # permanent ledger entry for every track on non-recording cameras.
    cur.execute(
        """WITH released AS (
               SELECT id FROM doomed UNION ALL SELECT id FROM lost_members
               UNION ALL SELECT id FROM camera_visit_faces
                   WHERE observation_id IN (SELECT id FROM lost_observations)
           )
           INSERT INTO camera_evidence_erased(scope,id)
           SELECT 'owner',r.id FROM released r
           WHERE EXISTS (SELECT FROM camera_evidence e WHERE e.owners @> ARRAY[r.id])
           ON CONFLICT DO NOTHING"""
    )
    # Removing one candidate must never turn an ambiguous crossing into
    # a unique journey. Keep the surviving passage as a veto for others.
    cur.execute(
        """UPDATE camera_route_passages p SET incomplete=true
           FROM camera_route_passages a JOIN lost_observations d ON d.id=a.observation_id
           WHERE p.session_id=a.session_id AND p.config_revision=a.config_revision
             AND p.route_id=a.route_id AND p.departure<>a.departure AND p.label=a.label
             AND p.at_ms BETWEEN a.peer_min_ms-%s AND a.peer_max_ms+%s""",
        (2 * MAX_ERROR_MS, 2 * MAX_ERROR_MS),
    )
    cur.execute("""
        DELETE FROM camera_link_edits WHERE departure_id IN (SELECT id FROM lost_observations)
            OR arrival_id IN (SELECT id FROM lost_observations);
        DELETE FROM camera_route_passages WHERE observation_id IN (SELECT id FROM lost_observations);
        DELETE FROM camera_visit_faces WHERE observation_id IN (SELECT id FROM lost_observations);
        DELETE FROM camera_observations WHERE id IN (SELECT id FROM lost_observations);
        DELETE FROM camera_visit_moves WHERE member_id IN (SELECT id FROM lost_members)
            OR from_id IN (SELECT id FROM doomed) OR to_id IN (SELECT id FROM doomed);
        DELETE FROM camera_visit_members WHERE id IN (SELECT id FROM lost_members);
        DELETE FROM camera_visit_outbox WHERE visit_id IN (SELECT id FROM doomed);
        UPDATE camera_visits SET previous_id=NULL WHERE previous_id IN (SELECT id FROM doomed);
        DELETE FROM camera_visits WHERE id IN (SELECT id FROM doomed)
    """)


def _compact_edits(cur):
    # Retain the effective override for every surviving pair, plus all moves
    # visible in either endpoint's 100-row detail projection.
    cur.execute("""
        DELETE FROM camera_link_edits e WHERE EXISTS (
            SELECT FROM camera_link_edits newer WHERE newer.departure_id=e.departure_id
              AND newer.arrival_id=e.arrival_id AND newer.position>e.position);
        WITH endpoints AS (
            SELECT position,from_id AS id FROM camera_visit_moves
            UNION ALL SELECT position,to_id FROM camera_visit_moves
        ), ranked AS (
            SELECT position,row_number() OVER (PARTITION BY id ORDER BY position DESC) AS rank
            FROM endpoints
        )
        DELETE FROM camera_visit_moves WHERE position IN (
            SELECT position FROM ranked GROUP BY position HAVING min(rank)>100
        )
    """)


def _compact_changes(cur):
    # First event orders list pages. Last event identifies the exact revision
    # across restores, even when two timelines share a revision number.
    cur.execute("""
        DELETE FROM camera_visit_outbox o USING camera_visits v,camera_visit_cursor c
        WHERE o.position<=c.discarded_through AND o.visit_id=v.id
          AND o.revision<>1 AND o.revision<>v.revision
    """)


# A separately protected, consistent recovery point. Keep just opaque
# identifiers, replay fences and the complete append-only media ledger.
_CHECKPOINT = """
    COPY (
        SELECT 'catalog-v1', media_volume::text, position::text
            FROM camera_settings_state CROSS JOIN camera_visit_cursor
        UNION ALL SELECT 'visit',v.id::text,o.event_id::text FROM camera_visits v
            JOIN camera_visit_outbox o ON o.visit_id=v.id AND o.revision=v.revision
        UNION ALL SELECT 'path',member_id::text,'' FROM camera_member_paths
        UNION ALL SELECT 'media',id::text,expires_at::text FROM camera_evidence
            WHERE state='ready' AND NOT blocked
        UNION ALL SELECT 'profile',encode(fingerprint,'hex'),'' FROM camera_erased_profiles
        UNION ALL SELECT 'incomplete',observation_id::text,route_id
            FROM camera_route_passages WHERE incomplete
        UNION ALL SELECT 'stream',camera,erased_through::text
            FROM camera_visit_erased
        UNION ALL SELECT scope,id::text,erased_at::text FROM camera_evidence_erased
    ) TO STDOUT (FORMAT BINARY)
"""


def checkpoint(db, path):
    """Create a new private file. A failed or partial write must fail restore."""
    with tempfile.NamedTemporaryFile(dir=path.parent) as raw:
        with (
            transaction(db) as cur,
            cur.copy(_CHECKPOINT) as rows,
            gzip.GzipFile(filename="", fileobj=raw, mode="wb") as out,
        ):
            for block in rows:
                out.write(block)
        raw.flush()
        os.fsync(raw.fileno())
        os.link(raw.name, path)


def restore(cur, path, policy: VisitHistory | None, now):
    """Offline only. Reconcile a quarantined catalog before any readers start."""
    lease = cur.execute("SELECT pg_try_advisory_xact_lock(714265,1) AS idle").fetchone()
    if not lease["idle"]:
        raise SettingsError("stop the shadow supervisor before restoring")
    cur.execute("""CREATE TEMP TABLE recovery (
        kind text NOT NULL, key text NOT NULL, value text NOT NULL
    ) ON COMMIT DROP""")
    with (
        gzip.open(path, "rb") as stream,
        cur.copy("COPY recovery FROM STDIN (FORMAT BINARY)") as rows,
    ):
        while block := stream.read(65536):
            rows.write(block)
    point = cur.execute(
        """SELECT r.key::uuid=media_volume AND r.value::bigint>=position AS valid,
                  r.value::bigint AS position
           FROM recovery r CROSS JOIN camera_settings_state CROSS JOIN camera_visit_cursor
           WHERE r.kind='catalog-v1'"""
    ).fetchall()
    if len(point) != 1 or not point[0]["valid"]:
        raise SettingsError("missing, foreign or older visit checkpoint")
    # The previous supervisor must never resume a restored run. A later
    # restart closes interrupted visits as history through the normal writer.
    cur.execute("""
        INSERT INTO camera_erased_profiles(fingerprint)
            SELECT decode(key,'hex') FROM recovery WHERE kind='profile' ON CONFLICT DO NOTHING;
        UPDATE camera_visit_streams SET run_id=gen_random_uuid(),epoch=0;
        INSERT INTO camera_visit_erased(camera,erased_through)
            SELECT key,value::timestamptz FROM recovery WHERE kind='stream'
            ON CONFLICT(camera) DO UPDATE SET erased_through=greatest(
                camera_visit_erased.erased_through,excluded.erased_through);
        INSERT INTO camera_evidence_erased(scope,id,erased_at)
            SELECT kind,key::uuid,value::timestamptz FROM recovery WHERE kind IN ('owner','evidence')
            ON CONFLICT DO NOTHING;
        UPDATE camera_route_passages p SET incomplete=true FROM recovery r
            WHERE r.kind='incomplete' AND p.observation_id::text=r.key AND p.route_id=r.value;
        CREATE TEMP TABLE doomed ON COMMIT DROP AS
            SELECT id FROM camera_visits v WHERE NOT EXISTS (
                SELECT FROM camera_visit_outbox o JOIN recovery r
                ON r.kind='visit' AND r.key=o.visit_id::text AND r.value=o.event_id::text
                WHERE o.visit_id=v.id AND o.revision=v.revision
            )
    """)
    # Time has advanced since the backup. Apply the restored host policy
    # before releasing a catalog to readers, even for an exact match.
    if policy:
        cur.execute(
            "INSERT INTO doomed (" + _DUE + " EXCEPT SELECT id FROM doomed)",
            _limits(policy, now),
        )
    _remove(cur)
    # Mask changes can withdraw geometry without revising the visit. Never
    # restore a withdrawn path, even from an otherwise matching older backup.
    cur.execute("""DELETE FROM camera_member_paths p WHERE NOT EXISTS (
        SELECT FROM recovery r WHERE r.kind='path' AND r.key=p.member_id::text)""")
    # A mask, pause or shorter deadline need not change the visit revision
    # or erase the file. Only preserve access attested by both catalogs.
    cur.execute("""
        CREATE TEMP TABLE permitted_media ON COMMIT DROP AS
            SELECT key::uuid AS id,value::timestamptz AS deadline
            FROM recovery WHERE kind='media';
        UPDATE camera_evidence e SET blocked=true
            WHERE NOT EXISTS (SELECT FROM permitted_media p WHERE p.id=e.id);
        UPDATE camera_evidence e SET expires_at=least(e.expires_at,p.deadline)
            FROM permitted_media p WHERE p.id=e.id
    """)
    _compact_edits(cur)
    cur.execute(
        "UPDATE camera_visit_cursor SET position=%s, discarded_through=%s",
        (point[0]["position"], point[0]["position"]),
    )
    cur.execute("""UPDATE camera_visit_outbox
                   SET status='history',claim=NULL,retry_at=NULL""")
    _compact_changes(cur)
