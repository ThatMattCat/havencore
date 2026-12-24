# HavenCore

## Camera goals and status

24 December 2026. The front camera runs on the always-on `camera` worker.
Two real clips were recorded and analysed. A real motion-triggered visit,
a recognised face and browser playback are still unverified.

- **Detect on Fluent.** Live at 1536 × 432. A moving confirmed person,
  vehicle or animal opens an event. Untested on a real pass since deploy.
- **Save Clear.** 60 s of 7680 × 2160 Clear stays in memory. Each event
  saves up to 30 s before the trigger through 8 s of quiet. Two manual
  clips saved with no dropped packets. The only gap was pre-roll
  requested before the worker had started.
- **Analyse Clear afterwards.** Tracks, paths and head crops come from
  the saved clip on its own clock and replace the Fluent placeholder.
  About 0.8× clip length on CPU. The SSD model is weak. Still objects are hidden.
- **Faces.** Head crops go to the existing face service. No match yet on real footage.
- **Review.** Dashboard → Cameras → Events shows live view, events and
  playback with overlays. The API works. The page has not been checked in a browser.
  Phone playback is not wired to this worker.
- **Alerts.** None from this worker. Existing routines remain in charge.

Run and change it with the [live worker notes](../services/camera/README.md#live-worker).
The earlier shadow and pilot code is unused.

[Live checks](havencore-project.md#device-checks) · [Front camera walk](services/camera/verification.md#live-one-login-walk)

## Next steps

No step selected.

## Workflow

Use only the owner's live cameras or actual recordings from them for
camera work. If the needed event is missing, say what remains unverified.

Write each task as one self-contained `- [ ]` item. `next` handles the
first open item here. `fresh next` sends only that item to one new chat
when requested. Stop when the queue is empty.

Mark verified items `[x]`. Record the result or blocker and update affected docs.
Commit verified changes to local `main` in each checkout. If unavailable,
use the same `work/havencore` branch across chats in both repositories.
Push only on request.

## Owner-approved rollout

Read-only camera checks are part of development. Changing the recorder,
deploying services, installing apps or sending alerts needs an owner request.

### Coral load check

Performance with several real cameras active at once is unknown.
