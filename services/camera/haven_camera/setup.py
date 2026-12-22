"""Supervisor-only camera setup. The host supplies every source and capability."""

import asyncio
import hashlib
import hmac
import json
import secrets
from dataclasses import asdict
from typing import Annotated, Literal

from pydantic import Field

from .ingest import probe
from .scenario import SoundClass
from .settings import (
    PROFILES,
    Camera,
    Capture,
    HAInput,
    Id,
    Model,
    Profile,
    Settings,
    Source,
    Unit,
    Version,
    check_inputs,
    resolve,
)
from .settings_io import SettingsError, validate_document
from .settings_store import RevisionConflict, SettingsStore, _check_restore
from .setup_geometry import Geometry, Walk
from .shadow import connect
from .video import RingLimits, Stream

Revision = Annotated[int, Field(ge=1, le=2**63 - 1)]
STREAMS = ("main", "sub")


class Tuning(Model):
    """Replace just the exposed controls. Omitted capture keys inherit."""

    profile: Id
    capture: Capture
    min_score: Unit | None
    ha_inputs: list[HAInput] = Field(max_length=32)
    reverse_streams: bool
    listen: bool
    sounds: list[SoundClass] = Field(max_length=7)
    max_bytes: int = Field(ge=1, le=1 << 40)
    retention: dict[Literal["known", "unidentified", "thumbnail", "clip"], int]
    save_profile: Id | None = None
    geometry: Geometry | None = None


class Request(Model):
    schema_version: Version
    expected: Revision
    camera: Id
    action: Literal["pause", "test", "preview", "publish"]
    role: Literal["main", "sub"] | None = None
    draft: Tuning | None = None
    restore: Revision | None = None
    name: Id | None = None
    review: str | None = Field(None, pattern="^[0-9a-f]{64}$")
    replay: Walk = Field(default_factory=Walk)


def profiles(settings):
    entries = {k: Profile(id=k, base=k) for k in PROFILES}
    entries.update({p.id: p for p in settings.profiles})
    return entries


def tuning(camera):
    return Tuning(
        profile=camera.profile,
        capture=camera.capture,
        min_score=camera.min_score if "min_score" in camera.model_fields_set else None,
        ha_inputs=camera.ha_inputs,
        reverse_streams=camera.reverse_streams,
        listen=camera.audio.enabled,
        sounds=camera.audio.classes,
        max_bytes=camera.media.max_bytes,
        retention={
            k: getattr(camera.media, k).seconds
            for k in ("known", "unidentified", "thumbnail", "clip")
        },
    ).model_dump(exclude_unset=True)


def snapshot(config):
    camera = config.camera
    result = {
        "enabled": camera.enabled,
        "profile": camera.profile,
        "inputs": [f"{i.label} · {i.id}" for i in camera.ha_inputs],
        "reverse_streams": camera.reverse_streams,
        "listen": camera.audio.enabled,
        "sounds": camera.audio.classes,
        "max_bytes": camera.media.max_bytes,
        **{k + "_seconds": v for k, v in tuning(camera)["retention"].items()},
    }
    if config.binding.video:
        result.update(config.capture.model_dump(), min_score=config.min_score)
        result["origins"] = dict(config.origins, min_score=config.score_origin)
        result["spatial"] = camera.spatial is not None
    return result


def examples(config):
    """Replay fixed detector scores and selected onsets without any media access."""
    if not config or not config.camera.enabled:
        return []
    results = [
        f"{label} at {score:.0%}"
        for label, score in (("person", 0.55), ("vehicle", 0.82), ("animal", 0.42))
        if label in config.objects and score >= config.min_score
    ]
    results += [
        f"HA · {i.label}" for i in config.camera.ha_inputs if i.label not in STREAMS
    ]
    if config.camera.audio.enabled:
        results += [f"Sound · {s}" for s in config.camera.audio.classes]
    return results


def history(dsn, revision=None):
    with connect(dsn, readonly=True) as db:
        if revision:
            return SettingsStore(db).read(revision)
        return db.execute(
            "SELECT revision,name FROM camera_settings_revisions ORDER BY revision DESC LIMIT 50"
        ).fetchall()


def _new_camera(shadow, binding):
    options = {}
    if binding.video:
        options["detector"] = {
            "preferred": shadow.pool.manifest.adapter_id if shadow.pool else "cpu"
        }
    return Camera(
        id=binding.camera,
        source=Source(adapter=binding.adapter, ref=binding.ref),
        profile="entry",
        enabled=False,
        capture=Capture(pre_roll_s=0),
        **options,
    )


def _edit(settings, camera, binding, edit):
    row = camera.model_dump(exclude_unset=True)
    if edit.geometry is not None:
        if not binding.video:
            raise SettingsError("geometry requires video")
        edit.geometry.apply(camera, row)
    row.update(
        enabled=True,
        profile=edit.profile,
        capture=edit.capture.model_dump(exclude_unset=True),
        ha_inputs=edit.ha_inputs,
        reverse_streams=edit.reverse_streams,
    )
    row.pop("min_score", None)
    if edit.min_score is not None:
        row["min_score"] = edit.min_score
    if edit.save_profile:
        parent = profiles(settings).get(edit.profile)
        if not parent:
            raise SettingsError("unknown profile")
        settings.profiles = [
            *settings.profiles,
            Profile(
                id=edit.save_profile,
                base=parent.base,
                capture=Capture(
                    **(
                        parent.capture.model_dump(exclude_unset=True)
                        | row.pop("capture")
                    )
                ),
                min_score=row.pop("min_score", parent.min_score),
            ),
        ]
        row["profile"] = edit.save_profile
    audio = row.setdefault("audio", {})
    audio.update(enabled=edit.listen, classes=edit.sounds)
    if edit.listen:
        audio["microphone"] = binding.microphone
    media = row.setdefault("media", {})
    media["max_bytes"] = edit.max_bytes
    for kind, seconds in edit.retention.items():
        media.setdefault(kind, {})["seconds"] = seconds
    return validate_document(Camera, row)


def _audio_ready(models, fixtures, audio):
    from .sound import MODEL_SHA256

    path = fixtures / f"{audio.microphone}.audio.mkv"
    if path.is_symlink() or not (path.is_file() or path.is_fifo()):
        return False
    with (models / "yamnet.onnx").open("rb") as graph:
        return hashlib.sha256(graph.read(16_093_604)).hexdigest() == MODEL_SHA256


class Setup:
    def __init__(self, shadow):
        self.shadow = shadow
        self.key = secrets.token_bytes(32)

    async def catalog(self):
        s = self.shadow
        settings = s.settings
        current = resolve(settings, s.inventory)
        health = s.health()
        rows = []
        for b in s.inventory.sources:
            if b.secret_ref:
                continue
            c = current.get(b.camera)
            camera = c.camera if c else _new_camera(s, b)
            draft = tuning(camera)
            if b.video:
                draft["geometry"] = Geometry.read(camera).model_dump(exclude_unset=True)
            worker = health["cameras"].get(b.camera)
            rows.append(
                {
                    "id": b.camera,
                    "adapter": b.adapter,
                    "video": b.video,
                    "main": b.main_stream and b.adapter == "fixture",
                    "max_fps": b.max_detect_fps,
                    "microphone": bool(b.microphone),
                    "sounds": b.sounds if b.microphone else [],
                    "inputs": s.inlet(b),
                    "health": worker,
                    "effective": snapshot(c) if c else None,
                    "draft": draft,
                    "host_masks": [m.polygon for m in b.masks],
                    "projected": bool(camera.spatial and camera.spatial.projection),
                    "masks": len(c.masks if c else b.masks),
                }
            )
        return {
            "schema_version": 1,
            "revision": s.revision,
            "cameras": rows,
            "history": [
                {"revision": n, "name": name}
                for n, name in await asyncio.to_thread(history, s.dsn)
            ],
            "storage": health["storage"],
            "backend": health["backend"],
            "limits": s.inventory.model_dump(exclude={"sources", "schema_version"}),
            "profiles": [
                {
                    "id": p.id,
                    "base": p.base,
                    "min_score": p.min_score,
                    "capture": PROFILES[p.base].model_dump()
                    | p.capture.model_dump(exclude_unset=True),
                }
                for p in profiles(settings).values()
            ],
        }

    async def candidate(self, req, binding):
        s = self.shadow
        draft = s.settings.model_copy(deep=True)
        original = next((c for c in draft.cameras if c.id == req.camera), None)
        if req.action == "pause":
            if not original or not original.enabled or req.restore or req.draft:
                raise SettingsError("expected an active camera")
            original.enabled = False
            return draft, None
        if not req.name or bool(req.restore) == bool(req.draft):
            raise SettingsError("choose a draft or restore and name the revision")
        blocked = None
        if req.restore:
            if not original or req.restore >= req.expected:
                raise SettingsError("choose an earlier revision")
            old = await asyncio.to_thread(history, s.dsn, req.restore)
            target = next((c for c in old.cameras if c.id == req.camera), None)
            if not target or target.source != original.source or old.mode != "shadow":
                raise SettingsError("no matching camera in that revision")
            # A profile with the same ID may have been redefined by a CLI import.
            if profiles(old).get(target.profile) != profiles(draft).get(target.profile):
                raise SettingsError("original profile unavailable")
            # Restore only setup fields. Never replace zones, exclusions or advanced policy.
            camera = _edit(draft, original, binding, Tuning(**tuning(target)))
            camera.enabled = target.enabled
        else:
            camera = _edit(
                draft, original or _new_camera(s, binding), binding, req.draft
            )
        check_inputs(camera.ha_inputs, s.inlet(binding))
        if camera.media.max_bytes > s.inventory.media_bytes and (
            not original or camera.media.max_bytes != original.media.max_bytes
        ):
            raise SettingsError("max_bytes exceeds the host allowance")
        if original:
            draft.cameras[draft.cameras.index(original)] = camera
        else:
            draft.cameras.append(camera)
        draft = validate_document(
            Settings, draft.model_dump(exclude_unset=True, by_alias=True)
        )
        if req.restore:
            try:
                _check_restore(s.settings, draft)
            except SettingsError:
                blocked = "This restore would reopen an input or change stream roles. Use a new reviewed draft."
        return draft, blocked

    async def _test(self, binding, role, reverse):
        if (
            binding.adapter != "fixture"
            or not role
            or ((reverse or role == "main") and not binding.main_stream)
        ):
            raise SettingsError("local stream unavailable")
        suffix = ("sub" if role == "main" else "main") if reverse else role
        stream = Stream(
            camera=binding.camera,
            role=role,
            source=self.shadow.fixtures / f"{binding.ref}.{suffix}.mkv",
            ring=RingLimits(seconds=1, bytes=1 << 20) if role == "main" else None,
            masks=(
                *binding.masks,
                *(
                    m
                    for c in self.shadow.settings.cameras
                    if c.id == binding.camera
                    for m in c.masks
                ),
            ),
        )
        return {"schema_version": 1, "role": role, **await probe(stream)}

    async def handle(self, req):
        s = self.shadow
        if req.expected != s.revision:
            raise RevisionConflict("stale revision")
        binding = next(
            (
                b
                for b in s.inventory.sources
                if b.camera == req.camera and not b.secret_ref
            ),
            None,
        )
        if not binding:
            raise SettingsError("unknown camera")
        if req.action == "test":
            return await self._test(
                binding, req.role, req.draft and req.draft.reverse_streams
            )
        draft, blocked = await self.candidate(req, binding)
        configs = resolve(draft, s.inventory)
        after = configs[req.camera]
        if req.action != "pause":
            before = resolve(s.settings, s.inventory).get(req.camera)
            payload = json.dumps(
                [
                    req.expected,
                    req.camera,
                    req.name,
                    req.restore,
                    req.replay.model_dump(),
                    draft.model_dump(by_alias=True, exclude_unset=True),
                ],
                sort_keys=True,
            )
            review = hmac.digest(self.key, payload.encode(), "sha256").hex()
            if req.action == "preview":
                replay = None
                if binding.video:
                    replay = {
                        "before": req.replay.replay(before, s.settings.rules),
                        "after": req.replay.replay(after, draft.rules),
                    }
                return {
                    "schema_version": 1,
                    "review": None if blocked else review,
                    "blocked": blocked,
                    "keep_readers": s.keep_readers(after),
                    "replay": replay,
                    "mask_changed": bool(
                        before and before.mask_revision != after.mask_revision
                    ),
                    "may_uncover": bool(
                        before
                        and any(
                            old.polygon not in [m.polygon for m in after.masks]
                            for old in before.masks
                        )
                    ),
                    "before": snapshot(before) if before else {},
                    "after": snapshot(after),
                    "previous_examples": examples(before),
                    "examples": examples(after),
                    "usage": asdict(
                        await asyncio.to_thread(
                            s.evidence.preview, req.camera, after.camera.media
                        )
                    )
                    if before
                    else None,
                    "fps": sum(
                        c.capture.detect_fps
                        for c in configs.values()
                        if c.binding.video
                    ),
                    "ring_mib": sum(
                        c.capture.ring_mib
                        for c in configs.values()
                        if c.capture.pre_roll_s
                    ),
                }
            if blocked or not req.review or not hmac.compare_digest(req.review, review):
                raise RevisionConflict("preview required")
            if after.camera.enabled and not s.keep_readers(after):
                for stream in s.streams(draft, req.camera):
                    await probe(stream)
                if after.camera.audio.enabled and not await asyncio.to_thread(
                    _audio_ready, s.models, s.fixtures, after.camera.audio
                ):
                    raise SettingsError("microphone or pinned model unavailable")
        await s.apply(
            draft,
            req.camera,
            "pause" if req.action == "pause" else req.name,
            req.restore,
        )
        return {"schema_version": 1, "revision": s.revision}
