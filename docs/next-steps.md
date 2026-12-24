# HavenCore

## Camera goals and status

24 December 2026. The dashboard shows camera stills. The new visit
service is off. No real event has been verified from detection to playback.

- **See the cameras.** Home Assistant reports six available views and seven
  disabled. Images opened from all three views with stills enabled.
- **Track people, vehicles and animals.** The front camera detected a
  person on both walks. All 19 attempts to measure the timing between
  feeds timed out. Moving traffic and animals remain unverified.
- **Save the entire event at original quality.** Frigate is the current
  recorder. HavenCore's local event recorder is off.
- **Get one accurate report per visit.** Detect activity on the Fluent feed,
  then use the saved Clear video to refine paths and identify people.
  The existing face service is online. The combined report is unverified.
- **Review the same clip on the dashboard and phone.** Both players are
  in the code. The live visit API returned HTTP 503. Playback, seeking
  and optional boxes and names remain unverified on real events.
- **Send useful alerts without duplicates.** Existing routines remain in
  charge. The new visit service sends no alerts.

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
