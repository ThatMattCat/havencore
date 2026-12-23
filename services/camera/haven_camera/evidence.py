"""Private event media. One dedicated autocommit connection per worker."""

import errno
import os
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from typing import get_args
from uuid import UUID, uuid4

from psycopg import Connection
from psycopg.pq import TransactionStatus
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from . import encoding, recording_files, visit_history
from .masking import Mask
from .media_volume import MissingMedia, StoragePressure, Volume, locked_volume
from .settings import Inventory, Media, MediaKind, resolve
from .settings_store import RevisionConflict, SettingsStore
from .video import Picture

Current = Callable[[Picture], bool]


class Unavailable(Exception):
    """Stale, disabled, erased and missing media are all unavailable."""


@dataclass(frozen=True)
class Saved:
    id: UUID
    thumbnail: UUID | None = None


@dataclass(frozen=True)
class Cleanup:
    removed: int
    orphans: int = 0
    damaged: int = 0


@dataclass(frozen=True)
class RetentionPreview:
    held_bytes: int
    proposed_cap_bytes: int
    shortened_files: int
    newly_due_bytes: int


@dataclass(frozen=True)
class _Asset:
    id: UUID
    kind: MediaKind
    expires: datetime
    data: bytes = field(repr=False)


def _now():
    return datetime.now(timezone.utc)


class EvidenceStore:
    """Synchronous storage for a bounded worker outside the capture loop."""

    def __init__(
        self,
        db: Connection,
        root: Path,
        inventory: Inventory,
        revision: int,
        *,
        clock: Callable[[], datetime] = _now,
        visit_run: UUID | None = None,
        pilot=None,
    ):
        if not db.autocommit:
            raise ValueError("evidence needs an autocommit connection")
        self.db = db
        self.clock = clock
        self.visit_run = visit_run
        self.pilot = pilot
        self._inventory = Inventory.model_validate(inventory.model_dump())
        self._revision = revision
        with self._active():
            settings = SettingsStore(db).read(revision)
            self.production = settings.mode == "production"
            self._cameras = resolve(settings, self._inventory)
            (volume,) = db.execute(
                "SELECT media_volume FROM camera_settings_state WHERE singleton"
            ).fetchone()
        self._root = root / volume.hex
        with locked_volume(root) as parent:
            if not self._root.exists():
                if db.execute("SELECT 1 FROM camera_evidence LIMIT 1").fetchone():
                    raise Unavailable("media volume missing")
                self._root.mkdir(mode=0o700)
                os.fsync(parent.fd)

    def recording_config(self, camera, revision):
        if self.visit_run is None or revision != self._revision:
            raise RevisionConflict("inactive recording writer")
        return self._cameras[camera]

    def reload(self, revision, configs):
        """The supervisor serializes shadow maintenance with its own publications."""
        self._revision = revision
        self._cameras = configs

    @contextmanager
    def _active(self, expected=None, *, exclusive=False):
        # Publication takes FOR UPDATE on this row. File I/O and encoding
        # happen outside the transaction. Check again before releasing bytes.
        if self.db.info.transaction_status != TransactionStatus.IDLE:
            raise RuntimeError("dedicated idle connection required")
        with self.db.transaction():
            row = self.db.execute(
                """SELECT active, media_inventory FROM camera_settings_state
                   WHERE singleton """
                + ("FOR UPDATE" if exclusive else "FOR SHARE")
            ).fetchone()
            if row != (self._revision, self._inventory.media_revision) or (
                expected is not None and expected != self._revision
            ):
                raise RevisionConflict("reload media policy")
            yield

    def _policy(self, picture: Picture, kind: MediaKind, current: Current):
        if not isinstance(picture, Picture) or picture.stream[1] != "main":
            raise ValueError("expected a recovered main picture")
        revision = self._revision
        if self.production:
            if not self.pilot:
                raise Unavailable
            self.pilot.check(picture.stream[0], revision, self.visit_run)
        policy = self._cameras.get(picture.stream[0])
        if (
            not policy
            or not policy.camera.enabled
            or policy.camera.local_recording
            or not policy.camera.media.permits(kind)
            or current(picture) is not True
        ):
            raise Unavailable
        with self._active(revision):
            return revision, policy

    def save_still(
        self,
        picture: Picture,
        owners: tuple[UUID, ...],
        *,
        current: Current,
        track_id: UUID | None = None,
        crop: encoding.Crop | None = None,
        known: bool = False,
        thumbnail: bool = False,
    ) -> Saved:
        kind = "known" if known else "unidentified"
        revision, policy = self._policy(picture, kind, current)
        data, small = encoding.still(picture, Mask(policy.masks), crop, thumbnail)
        return self._save(
            revision, picture, owners, current, track_id, crop, kind, data, small, 0
        )

    def save_clip(
        self,
        pictures: Iterable[Picture],
        owners: tuple[UUID, ...],
        *,
        current: Current,
        track_id: UUID | None = None,
    ) -> Saved:
        frames = iter(pictures)
        first = next(frames, None)
        revision, policy = self._policy(first, "clip", current)

        def checked():
            for frame in frames:
                if not isinstance(frame, Picture) or current(frame) is not True:
                    raise Unavailable
                yield frame

        data, duration = encoding.clip(first, checked(), Mask(policy.masks))
        return self._save(
            revision,
            first,
            owners,
            current,
            track_id,
            None,
            "clip",
            data,
            None,
            duration,
        )

    def _save(
        self,
        revision,
        picture,
        owners,
        current,
        track_id,
        crop,
        kind,
        data,
        small,
        duration,
    ):
        if (
            not 1 <= len(owners) <= 64
            or not all(isinstance(o, UUID) for o in owners)
            or len(set(owners)) != len(owners)
            or (track_id is not None and not isinstance(track_id, UUID))
        ):
            raise ValueError("expected opaque owners and track")
        camera = picture.stream[0]
        # A supervisor reload during encoding cannot relabel bytes with a new mask.
        if revision != self._revision:
            raise RevisionConflict("reload media policy")
        policy = self._cameras[camera]
        media = policy.camera.media
        start = picture.observed_at
        end = start + timedelta(milliseconds=duration)
        expires = start + timedelta(seconds=getattr(media, kind).seconds)
        assets = [_Asset(uuid4(), kind, expires, data)]
        if small:
            deadline = start + timedelta(seconds=media.thumbnail.seconds)
            assets.append(_Asset(uuid4(), "thumbnail", min(deadline, expires), small))
        ids = [asset.id for asset in assets]

        def check():
            if self.production:
                self.pilot.check(camera, revision, self.visit_run)
            if self.visit_run is not None:
                if len(owners) != 1:
                    raise Unavailable
                self._check_owner(picture, end, owners[0], track_id, crop, kind)
            if current(picture) is not True or any(
                a.expires <= self.clock() for a in assets
            ):
                raise Unavailable

        with locked_volume(self._root) as volume:
            # Reserve in the catalog first. Other writers cannot use the bytes
            # of partial files, blocked derivatives or pending unlinks.
            with self._active(revision):
                check()
                # The encoder may have started before a visit sweep. Check
                # the source time as well as already detached media owners.
                if self.db.execute(
                    """SELECT 1 FROM camera_evidence_erased WHERE scope='owner' AND id=ANY(%s)
                       UNION ALL SELECT 1 FROM camera_visit_erased
                           WHERE camera=%s AND erased_through>=%s""",
                    (list(owners), camera, start),
                ).fetchone():
                    raise Unavailable
                self._space(volume, [len(a.data) for a in assets])
                self._budget(camera, [(a.kind, len(a.data)) for a in assets])
                for asset in assets:
                    self.db.execute(
                        """INSERT INTO camera_evidence
                           (id, parent_id, camera, kind, revision, mask_revision, epoch,
                            start_at, end_at, track_id, crop, owners, size_bytes, digest,
                            expires_at, state)
                           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'writing')""",
                        (
                            asset.id,
                            ids[0] if asset.kind == "thumbnail" else None,
                            camera,
                            asset.kind,
                            revision,
                            policy.mask_revision,
                            picture.epoch,
                            start,
                            end,
                            track_id,
                            list(crop) if crop else None,
                            list(owners),
                            len(asset.data),
                            sha256(asset.data).digest(),
                            asset.expires,
                        ),
                    )
            try:
                for asset in assets:
                    volume.write(asset.id, asset.data)
                self._space(volume, [])
                with self._active(revision):
                    check()
                    self.db.execute(
                        "UPDATE camera_evidence SET state='ready' WHERE id=ANY(%s)",
                        (ids,),
                    )
            except Exception as exc:
                # A lost commit reply may already have published this batch.
                # Only remove rows that are provably still unpublished.
                self._discard_writes(volume, ids)
                if isinstance(exc, OSError) and exc.errno in (
                    errno.ENOSPC,
                    errno.EDQUOT,
                ):
                    raise StoragePressure("media volume full") from None
                raise
        return Saved(ids[0], ids[1] if small else None)

    def _check_owner(self, picture, end, owner, track, crop, kind):
        # Under the volume and active settings locks. Fence writer replacement
        # and check again at publication, even for previously unattached IDs.
        params = {
            "camera": picture.stream[0],
            "run": self.visit_run,
            "revision": self._revision,
            "track": track,
            "owner": owner,
            "epoch": picture.epoch,
            "start": picture.observed_at,
            "end": end,
            "timing": Jsonb(picture.timing()),
            "crop": list(crop) if crop else [],
            "outcome": "identified" if kind == "known" else "unmatched",
            "mask": self._cameras[picture.stream[0]].mask_revision,
        }
        if not self.db.execute(
            """SELECT 1 FROM camera_visit_streams
               WHERE camera=%(camera)s AND run_id=%(run)s FOR SHARE""",
            params,
        ).fetchone():
            raise Unavailable
        match = (
            """m.id=%(owner)s AND o.epoch=%(epoch)s
               AND o.observed_at>=%(start)s AND o.observed_at<%(end)s"""
            if kind == "clip"
            else """f.id=%(owner)s AND f.main_timing=%(timing)s AND f.crop=%(crop)s::integer[]
               AND f.result->>'outcome'=%(outcome)s"""
        )
        if (
            self.db.execute(
                """SELECT 1 FROM camera_visits v
               JOIN camera_current_members m ON m.visit_id=v.id
               JOIN camera_observations o ON o.member_id=m.id
               LEFT JOIN camera_visit_faces f ON f.observation_id=o.id
               WHERE v.camera=%(camera)s AND v.config_revision=%(revision)s
                 AND v.run_id=%(run)s AND m.track_id=%(track)s AND o.kind='object'
                 AND (o.source<>'clear' OR EXISTS (
                     SELECT FROM camera_member_paths p WHERE p.member_id=m.id
                       AND p.mask_revision=%(mask)s))
                 AND NOT EXISTS (SELECT FROM camera_evidence_erased d WHERE d.scope='owner'
                     AND d.id IN (m.visit_id,m.id,m.track_id))
                 AND """
                + match
                + " LIMIT 1",
                params,
            ).fetchone()
            is None
        ):
            raise Unavailable

    def _space(self, volume: Volume, sizes: list[int], *, segments=0, finishing=None):
        # A different recorder can still fill its entire reservation. Allow
        # for block rounding and directory entries even before files exist.
        sizes = sizes.copy()
        if segments:
            sizes.extend([1] * (segments + 2))
        for key, size, count in self.db.execute(
            """SELECT e.id,e.size_bytes,r.max_segments FROM camera_recordings r
               JOIN camera_evidence e USING(id) WHERE e.state<>'ready'"""
        ):
            if key != finishing:
                sizes.extend([size] + [1] * (count + 2))
        volume.check_space(sizes, self._inventory.reserve_bytes)

    def _budget(
        self,
        camera: str,
        assets: list[tuple[MediaKind, int]],
        *,
        flexible=False,
    ) -> int:
        """Fixed encoded assets must fit. A new recorder can take a smaller limit."""
        media = self._cameras[camera].camera.media
        total, local = self.db.execute(
            """SELECT coalesce(sum(size_bytes),0),
                      coalesce(sum(size_bytes) FILTER (WHERE camera=%s),0)
               FROM camera_evidence""",
            (camera,),
        ).fetchone()
        available = {
            "volume quota": self._inventory.media_bytes - int(total),
            "camera quota": media.max_bytes - int(local),
        }
        requested = sum(size for _, size in assets)
        for reason, remaining in available.items():
            if remaining < (1 if flexible else requested):
                raise StoragePressure(reason)
        granted = min(requested, *available.values())
        for kind, size in assets:
            (used,) = self.db.execute(
                """SELECT coalesce(sum(size_bytes),0) FROM camera_evidence
                   WHERE camera=%s AND kind=%s""",
                (camera, kind),
            ).fetchone()
            remaining = getattr(media, kind).max_bytes - int(used)
            if remaining < (1 if flexible else size):
                raise StoragePressure("media kind quota")
            if flexible:
                granted = min(granted, remaining)
        return granted

    def _discard_writes(self, volume, ids):
        rows = self.db.execute(
            "SELECT id FROM camera_evidence WHERE id=ANY(%s) AND state<>'ready'",
            (ids,),
        ).fetchall()
        for (key,) in rows:
            volume.remove(key)
        self.db.execute(
            "DELETE FROM camera_evidence WHERE id=ANY(%s) AND state<>'ready'", (ids,)
        )

    def read(self, key: UUID, *, camera: str, owner: UUID) -> bytes:
        """Internal bounded copy only. Owner links are not device authorization."""
        if not isinstance(key, UUID) or not isinstance(owner, UUID):
            raise Unavailable
        revision = self._revision
        with locked_volume(self._root, shared=True) as volume:
            with self._active(revision):
                row = self.db.execute(
                    """SELECT size_bytes, digest, expires_at FROM camera_evidence e
                       WHERE id=%s AND camera=%s AND %s=ANY(owners)
                       AND state='ready' AND NOT blocked
                       AND NOT EXISTS (SELECT FROM camera_recordings r WHERE r.id=e.id)
                       AND NOT EXISTS (SELECT 1 FROM camera_evidence_erased d
                           WHERE (d.scope='owner' AND d.id=%s)
                              OR (d.scope='evidence' AND d.id IN (e.id,e.parent_id)))""",
                    (key, camera, owner, owner),
                ).fetchone()
                if not row or row[2] <= self.clock():
                    raise Unavailable
            try:
                data = volume.read(key, row[0], row[1])
            except (MissingMedia, OSError):
                raise Unavailable from None
            with self._active(revision):
                if row[2] <= self.clock():
                    raise Unavailable
                return data

    def preview(self, camera: str, proposed: Media) -> RetentionPreview:
        """Estimate the payload ceiling and deadline changes without deleting."""
        if camera not in self._cameras:
            raise Unavailable
        cap = sum(
            getattr(proposed, kind).max_bytes
            for kind in get_args(MediaKind)
            if proposed.permits(kind)
        )
        held = shortened = due = 0
        with self._active():
            now = self.clock()
            for kind, parent, start, expires, size in self.db.execute(
                """SELECT e.kind, p.kind, e.start_at, e.expires_at, e.size_bytes
                   FROM camera_evidence e LEFT JOIN camera_evidence p ON e.parent_id=p.id
                   WHERE e.camera=%s AND e.state='ready'""",
                (camera,),
            ):
                held += size
                seconds = getattr(proposed, kind).seconds
                if parent:
                    seconds = min(seconds, getattr(proposed, parent).seconds)
                deadline = start + timedelta(seconds=seconds)
                if deadline < expires:
                    shortened += 1
                    if deadline <= now < expires:
                        due += size
        return RetentionPreview(
            held,
            min(cap, proposed.max_bytes, self._inventory.media_bytes),
            shortened,
            due,
        )

    def erase(self, key: UUID) -> Cleanup:
        return self._cleanup(("evidence", key))

    def erase_owner(self, owner: UUID) -> Cleanup:
        """Detach a visit everywhere. The last release also destroys the bytes."""
        return self._cleanup(("owner", owner))

    def erase_profile(self, person: UUID) -> Cleanup:
        return self._cleanup(profile=person)

    def sweep(self) -> Cleanup:
        """Periodic expiry and retry of unfinished work."""
        return self._cleanup()

    def reconcile(self) -> Cleanup:
        """Run before serving after restart or restoring the erasure ledger."""
        return self._cleanup(verify=True)

    def restore_history(self, checkpoint: Path) -> Cleanup:
        """Offline recovery of a private database and its matching volume."""
        return self._cleanup(verify=True, checkpoint=checkpoint)

    def _cleanup(
        self, erase=None, *, verify=False, checkpoint=None, profile=None
    ) -> Cleanup:
        damaged = []
        history = None if erase or profile else self._inventory.visit_history
        with locked_volume(self._root) as volume:
            # A live lease can be revoked immediately. Keep charging its
            # reservation until the writer releases the directory.
            busy = [
                key
                for (key,) in self.db.execute(
                    """SELECT id FROM camera_recordings JOIN camera_evidence USING(id)
                       WHERE state<>'ready'"""
                )
                if volume.writing(key)
            ]
            if verify:
                rows = self.db.execute(
                    """SELECT e.id, size_bytes, digest, r.id IS NOT NULL
                       FROM camera_evidence e LEFT JOIN camera_recordings r USING(id)
                       WHERE state='ready'"""
                )
                for key, size, digest, original in rows:
                    try:
                        if original:
                            recording_files.verify(volume, key, size, digest)
                        else:
                            volume.read(key, size, digest)
                    except MissingMedia:
                        damaged.append(key)
            # Drain visit writers and grouping edits after file readers.
            owner = erase and erase[0] == "owner"
            with self._active(
                exclusive=bool(history or checkpoint or profile or owner)
            ):
                with self.db.cursor(row_factory=dict_row) as cur:
                    if profile:
                        from .visit_review import erase_profile

                        erase_profile(cur, profile)
                    elif checkpoint:
                        visit_history.restore(cur, checkpoint, history, self.clock())
                    elif history:
                        visit_history.sweep(cur, history, self.clock())
                if erase:
                    self.db.execute(
                        """INSERT INTO camera_evidence_erased (scope, id)
                           VALUES (%s,%s) ON CONFLICT DO NOTHING""",
                        erase,
                    )
                if erase or verify or history or profile:
                    self._apply_erasures()
                self.db.execute(
                    """UPDATE camera_evidence SET state='deleting'
                       WHERE (state='writing' AND id<>ALL(%s)) OR expires_at <= %s OR id=ANY(%s)
                          OR (blocked AND id IN (SELECT id FROM camera_recordings))""",
                    (busy, self.clock(), damaged),
                )
                self.db.execute(
                    """UPDATE camera_evidence t SET state='deleting' FROM camera_evidence p
                       WHERE t.parent_id=p.id AND p.state='deleting'"""
                )
                self.db.execute(
                    """INSERT INTO camera_evidence_erased (scope, id)
                       SELECT 'evidence', id FROM camera_evidence WHERE state='deleting'
                       ON CONFLICT DO NOTHING"""
                )
                pending = [
                    key
                    for (key,) in self.db.execute(
                        "SELECT id FROM camera_evidence WHERE state='deleting' AND id<>ALL(%s)",
                        (busy,),
                    )
                ]
            # Commit the read fence and erasure ledger before touching the files.
            for key in pending:
                volume.remove(key)
            self.db.execute(
                "DELETE FROM camera_evidence WHERE state='deleting' AND id<>ALL(%s)",
                (busy,),
            )
            orphans = 0
            if verify:
                live = {
                    key for (key,) in self.db.execute("SELECT id FROM camera_evidence")
                }
                orphans = volume.clean_orphans(live)
            return Cleanup(len(pending), orphans, len(damaged))

    def _apply_erasures(self):
        # A visit owns its members, and a member owns its face decisions.
        # Persist the detachments so regrouping cannot undo an erasure.
        self.db.execute(
            """WITH detached AS (
                   SELECT m.id FROM camera_visit_members m WHERE EXISTS (
                       SELECT FROM camera_evidence_erased d WHERE d.scope='owner'
                         AND d.id IN (m.id,m.visit_id,m.track_id)))
               INSERT INTO camera_evidence_erased(scope,id)
               SELECT 'owner',id FROM detached UNION
               SELECT 'owner',f.id FROM detached m JOIN camera_observations o ON o.member_id=m.id
                   JOIN camera_visit_faces f ON f.observation_id=o.id
               ON CONFLICT DO NOTHING"""
        )
        self.db.execute(
            """WITH withdrawn AS (SELECT id FROM camera_evidence_erased WHERE scope='owner')"""
            + visit_history.WITHDRAW_PATHS
        )
        self.db.execute(
            """UPDATE camera_evidence e SET state='deleting'
               FROM camera_evidence_erased d WHERE d.scope='evidence' AND d.id=e.id"""
        )
        # Original frames cannot be selectively redacted. Retire the whole
        # recording for a withdrawn subject, including an archived first pass.
        self.db.execute(
            """UPDATE camera_evidence e SET state='deleting' FROM camera_recordings r
               WHERE e.id=r.id AND (r.visit_id IS NULL OR EXISTS (
                   SELECT FROM camera_visit_members m JOIN camera_evidence_erased d
                       ON d.scope='owner' AND d.id=m.id WHERE m.visit_id=r.visit_id))"""
        )
        self.db.execute(
            """WITH remaining AS (
                   SELECT id, ARRAY(SELECT o FROM unnest(owners) o WHERE NOT EXISTS (
                       SELECT 1 FROM camera_evidence_erased d WHERE d.scope='owner' AND d.id=o
                   )) AS keep FROM camera_evidence
               )
               UPDATE camera_evidence e SET owners=r.keep,
                   state=CASE WHEN cardinality(r.keep)=0 THEN 'deleting' ELSE state END
               FROM remaining r WHERE e.id=r.id AND e.owners<>r.keep"""
        )
