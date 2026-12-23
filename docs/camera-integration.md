# From motion to one camera visit

Use the [short coding queue](next-steps.md#next-steps) for status and
`fresh next`. This is the integration plan for the
[camera architecture](camera-plan.md). The separate
[rollout decisions](next-steps.md#owner-approved-rollout) govern live work.

A person walks across the yard while a vehicle passes. The camera worker
should catch the walk, show where each object went and keep looking for
a clear face while the person is in view. Turning away should leave a
person sighting with no identity. A later useful match should explain
the visit without creating an extra unknown-person task. A dog arriving
after 90 seconds should still be visible in the same ongoing activity.

| Stage | What exists | Remaining proof |
|---|---|---|
| Capture | Independent preview motion, periodic scanning and compressed main video in RAM | [Decoder cropping](services/camera/verification.md#full-resolution-head-recovery) measured offline. Pilot integration, physical alignment and coverage remain open |
| Tracking | Per-camera tracks, [measured paths](services/camera/verification.md#measured-object-paths), line crossings, dwell and zone facts | Physical timing and coverage |
| Identity | [Guarded matcher](services/camera/verification.md#guarded-face-matching), quality and ambiguity gates, revisioned decisions | Physical alignment, model accuracy and latency with real workloads require separate trials |
| Visit | [Dashboard and granted phone playback](services/camera/verification.md#connected-visit-playback) and [connected rehearsal](services/camera/verification.md#connected-system-rehearsal) | Physical timing, accuracy, resource limits and separately approved rollout |

The [direct trial](services/camera/verification.md#direct-motion-trial)
had no visit writer or face matcher. Normal production still uses the
existing face service and recorder. Retain those until an approved pilot.
No model purchase or replacement is needed to run these checks.

## CAM-21a · Verify the motion-to-face handoff

Use the actual [pilot worker](../services/camera/haven_camera/shadow.py)
with generated RTSP feeds at different sizes. Trigger on local motion,
then use real CPU person detection, the tracker and the selector. Prove
the head pixels came from the matching main feed. A scripted private
socket reply first reports no usable face, then identifies a synthetic
person on the same uninterrupted track. Check visit membership, no
unknown review, no saved media and no alert authority. Reject enabled
pilot recognition when timing is missing or already outside the budget.
Surface only aggregate stage counters on private health. See
[verification](services/camera/verification.md#motion-to-face-handoff).

## CAM-21b · Measure alignment and crop cost

Build on [motion_trial.py](../services/camera/haven_camera/motion_trial.py).
Use paired generated panoramic video with known moving markers, different
frame rates, time offsets and drift. Include a competing vehicle, a
brief pass, a pause, masks, missing packets and a reconnect. Exercise the
actual selector and decode path with an in-memory measurement sink.
Run at the 1536 × 432 and 7680 × 2160 reference sizes. Report eligible
tracks, unique usable crops, coverage gaps, estimated relative offset,
uncertainty, processing latency percentiles and peak memory. Keep raw
pixels, scene content, names and endpoints out of reports.

The existing 80 ms budget includes both timestamp uncertainties and
frame separation. Packet jitter tolerance does not substitute for
calibration. A static or ambiguous scene cannot establish alignment.
Use a verified common field of view. Never infer it just from matching
aspect ratios. If decoding misses the deadline, measure shared keyframe
decoding or cropping in the decoder before widening any limit. Provide
a repeatable no-gallery check for a separately approved trial. Never
write inferred timing into operator settings automatically.

The [original comparison](services/camera/verification.md#paired-timing-and-crop-cost)
exposed timeouts even with shared keyframe decoding. Trying only the
newest preview produced crops for one of three tracks. See
[CAM-22a](#cam-22a--full-resolution-head-recovery) for the follow-up.

## CAM-21c · Connect the read-only face service

Keep the [panorama limits](services/camera/verification.md#paired-timing-and-crop-cost)
unchanged. Combine the [small generated pilot](services/camera/verification.md#motion-to-face-handoff)
with the [real socket listener](../services/face-recognition/app/track_socket.py)
and [matcher](../services/face-recognition/app/track_matcher.py).
Use deterministic synthetic detections, embeddings and isolated gallery
fixtures at the model and database boundaries. Verify known, distant,
turned, ambiguous, genuinely unmatched and clearer later views, including
crossing people. Test a slow or missing matcher, a lost owner lease,
gallery revision changes, erasure and switchback. Keep a person visit if
matching fails. Require exact camera, track segment, selected crop, run
and revisions. A poor view cannot train, alert or create an unknown review.
Document the smallest reversible, history-only rehearsal.

The [repeatable rehearsal](../services/camera/README.md#rehearse-the-guarded-matcher)
uses a disposable gallery and generated video. See [verification](services/camera/verification.md#guarded-face-matching)
for the loopback video and controlled crossing and timing cases.

## CAM-21d · Record object paths

[Tracking](../services/camera/haven_camera/tracking.py) currently keeps
up to 32 recent sightings per object. [Visit recording](../services/camera/haven_camera/visit_tracks.py)
saves selected boxes roughly once a second on a reliable track, plus
changes, spatial events and selected face observations. These can miss
turns. The temporary trial saved none.

The [generated scan series](../services/camera/tests/test_face_replay.py)
can drive exact timestamps and gaps. The [guarded crossing](../services/camera/tests/face_pilot_smoke.py)
checks which member owns each observation before and after overlap.

Retain a bounded series of measured, normalized bottom-center positions
and relative times per confirmed track. Preserve turns and crossings
when simplifying. Split at unreliable matches, gaps, masks, scene resets
and ambiguous crossings. Never draw predictions across hidden areas or
join identities to repair a broken track. Test two simultaneous subjects,
long activity across reporting boundaries, continuation visits, moves,
deletion, retention, recovery and older visits without points. Keep the
private read projection bounded. Avoid one SQL event per video frame.

Camera 0.35.0 keeps a [bounded series](../services/camera/README.md#measured-object-paths)
per visit member. The [synthetic checks](services/camera/verification.md#measured-object-paths)
cover compaction, crossing ownership, retention and recovery.

## CAM-21e · Show the connected visit

Use the [separate private paths read](api-reference.md#private-camera-visits).
Match the member and anchor observation to the same visit revision.
Draw only within each stroke. An older service can lack the route,
and settings changes can remove a path without changing the visit
revision. Keep an image-free fallback and recheck before playback.

Use existing Activity and Camera visits surfaces. Show the route per
object, gaps, direction, duration, zone crossings, face outcome and
quality explanation. Support an accessible text timeline and keyboard
and TalkBack controls. Allow scrubbing against authorized media, with
an image-free view when none exists. Enforce masks, grants, current
revision and revocation. Keep phone and kiosk identities separate.
Update server, wire and coverage docs together. Verify browser and
Android fixtures with older readers and missing evidence.

Both clients now use the [authorized paths read](api-reference.md#measured-path-playback).
History covers measured movement. People and recording grants stay
separate. Playback steps through samples at a steady pace, with offsets
for actual elapsed times. [Synthetic checks](services/camera/verification.md#connected-visit-playback)
leave physical clip alignment and accessibility trials open.

## CAM-21f · Rehearse the connected system

Use the [agent path contract](api-reference.md#measured-path-playback)
to check an exact visible member and a fresh read after erasure. Keep
the [guarded matcher](services/camera/verification.md#guarded-face-matching)
exclusive and the rehearsal isolated.

Replay the opening scenario through one isolated stack. Include a person
with no face, an animal late in the visit, a parked vehicle, a second
arrival, a duplicate HA hint, optional audio context and a brief scene
action. Check zone rules, retained media when enabled, bounded scene
requests, deduplication, dry-run recipients and erasure. Disable each
optional feature independently. Confirm a single owner across restart,
pause, rollback and legacy switchback. Measure missed passes, false
reviews, stale frames and resource use. Provide one short operator
procedure for the next approved camera. Keep continuous recording on
the [separate storage plan](camera-plan.md#continuous-recording-plan).

The [repeatable check](../services/camera/README.md#rehearse-a-connected-visit)
uses loopback streams for detection, sound and the shadow HA inlet.
It repeats the longer visit with a virtual clock and generated pixels.
The pilot rejects HA hints. The agent uses synthetic HA presence for
dry-run decisions. The [single-camera checklist](services/camera/operator.md#one-camera-checklist)
separates the next alignment decision from any later ownership change.

## CAM-22a · Full-resolution head recovery

The [offline comparison](../services/camera/README.md#offline-alignment-and-crop-check)
uses the same moving markers with an H.264 or HEVC main panorama. It
checks the initial view of a person independently from the value of
later views. A delayed batch can lose every crop when a person leaves
or the camera reconnects. See [measurements](services/camera/verification.md#full-resolution-head-recovery)
for the coverage and timing tradeoff.

Only the comparison uses the new scheduling and crop requests. Before
using them in the pilot, exercise the supervisor's decoder slots, stop
and cancellation behavior alongside clip and still recovery. Repeat
the guarded matcher checks with these views, including crossing people,
and measure the time left for inference. Keep physical alignment and
any camera trial separate. No synthetic offset configures a camera.
