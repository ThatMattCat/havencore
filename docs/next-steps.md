# HavenCore

## Camera goals and status

24 December 2026. The front camera runs on the always-on `camera` worker.
Real clips are recorded and analysed on GPU 4. One real night visit was
followed as a single person path with three face pictures. A recognised
face, a real animal and browser playback are still unverified.

- **Detect on Fluent.** Live at 1536 × 432 with the small CPU model. A moving
  confirmed person, vehicle or animal opens an event. A real person opened
  one at 03:21. Night events also open about every ten minutes with no
  real mover in the Clear analysis.
- **Save Clear.** 60 s of 7680 × 2160 Clear stays in memory. Each event
  saves up to 30 s before the trigger through 8 s of quiet.
- **Analyse Clear afterwards.** YOLOX-L on GPU 4 (about 0.7 GiB) replaces
  the SSD model. Three real night clips of 39 to 44 s took 62 to 103 s.
  The person was one track for 18 s, across a pillar. A parked car wider
  than a tile is one still track. A porch light still reads as a weak
  still "person" and stays hidden. A forced GPU failure finished on the
  CPU in about 15 times the clip length. No real animal has been seen.
- **Faces.** Every Clear frame of a person track is searched for a face.
  The face service scores size, sharpness and pose and matches the best
  three. On the real visit it searched 352 frames, kept three forward
  views and saved nothing while the person walked away. Those infrared
  faces were 70 to 86 px wide. They matched nobody (0.10 to 0.29 against
  a 0.50 threshold) and disagreed with each other, so no name was given.
  A daylight or closer pass is needed to check a real match.
- **Review.** Dashboard → Cameras → Events shows live view, events and
  playback with overlays. The API works. The page has not been checked in a
  browser. The extra face pictures and match notes need an agent rebuild.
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
