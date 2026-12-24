# HavenCore camera progress and remaining work

**Current direction.** [Record Clear locally during the event](#local-event-recording).
Fluent supplies the immediate report. Detailed tracking and recognition
wait for closure. The [coding queue](next-steps.md#next-steps) is complete.
Keep processing off pending separate [rollout decisions](next-steps.md#owner-approved-rollout).

**Through CAM-29d, 2026-12-24 UTC.** The existing dashboard is live.
The new worker has tracked two front-camera passes in a temporary trial.
Everyday processing still uses the existing HA face capture and routines.
Frigate still records. The trial reader is gone. The CPU 0.35.4 image is
local and off. The 0.35.5 focus change, 0.35.6 Fluent walk, 0.35.7
decoder cleanup, 0.35.8 Clear windows, 0.35.9 independent Clear
tracks, 0.35.10 object search, 0.35.11 private visit staging, 0.35.12
recognition within Clear, 0.35.13 atomic visit revisions, 0.35.14
review and deletion checks, the 0.35.15 guarded two-pass worker,
0.35.16 history reads, 0.35.17 split detection and 0.35.18 load
counters have only been tested on generated inputs. The
[connected rehearsal](services/camera/verification.md#connected-two-pass-rehearsal)
simulated Coral and kept the worker history-only. The [0.35.18 CPU
candidate](services/camera/verification.md#two-pass-release-rehearsal)
is packaged locally and off. The [0.35.21 guarded recorder](services/camera/verification.md#guarded-event-recording)
uses the 0.35.19 writer and 0.35.20 storage. The
[0.35.22 replay worker](services/camera/verification.md#recorded-replay)
tracked closed recordings. [Camera 0.35.23](services/camera/verification.md#recorded-reports)
published Clear measurements and guarded identities together.
[Camera 0.35.24 and the agent](services/camera/verification.md#recorded-playback)
served playable parts and optional annotations. The [dashboard event
player](services/camera/verification.md#dashboard-recording-review)
and [phone player](services/camera/verification.md#phone-recording-review)
ran in isolated builds only. The [combined rehearsal](services/camera/verification.md#recording-and-review-rehearsal)
checked simultaneous events, recovery and both players on generated inputs.
No new processor owns a household camera.

Use [Next steps](next-steps.md#next-steps) as the single checklist for
the [camera plan](camera-plan.md).
`haven-next --show` previews the first open item. `fresh next` in Codex
starts the sequence. Each verified item gets its own commit and hands
off once. Stop on a blocker or an empty queue. Update the milestone
below when a phase finishes or the route changes. Keep measurements in
[verification](services/camera/verification.md) and separately approved
physical results on the [board](havencore-project.md#device-checks).

## Goal · One visit in two passes

1. **Show activity promptly.** HavenCore watches the lower-resolution
   Fluent feed. Motion prompts a closer look. Periodic scans catch
   things motion missed. Detect the selected classes, follow each
   person, animal or vehicle, and show the path and time in one visit.
   No HA, MQTT, Frigate event or face result is needed to get started.
2. **Save the event and improve the same report.** Copy compressed Clear
   video to local disk during the event. After the visit closes and
   the recording is finalized, rebuild detailed tracks from Clear,
   select useful native views and run recognition only for people.
   Refine other object labels where supported. Update the **same visit**.
   Keep the first report and recording available if analysis fails.
3. **Keep the record honest.** A person who turns away is still a
   person. A later useful view can identify them without creating a
   premature unknown-person review. A vehicle crossing during the walk
   has its own path. A dog joining 90 seconds into continuous activity
   must still appear. The finished visit must explain gaps. Never
   double-count the two passes or repeat an alert for the same arrival.

For example, the phone could first show “Person and animal in the
driveway” with their paths. The same entry could later show a recognized
person and “likely dog.” If the person turns away, keep “Person.” If
the connection drops, the earlier report and its time still stand.

**Why this direction.** Detail can wait until after the whole event.
The [stream comparison](services/camera/verification.md#front-stream-comparison)
originally considered continuous Clear decoding to keep live paths and
face crops on the same picture. Replay from a saved recording keeps
that association even when the beginning has aged out of the RAM ring.
A Clear track owns its own evidence. Never place a Clear name on a
Fluent path just because they happened together. Confirm the same
camera and activity interval before replacing the preliminary result.
Keep the [older paired selector](services/camera/design.md#choosing-a-stream-for-the-front-camera)
and its calibration checks intact.

## Milestones

| Milestone | Status | What completes it |
|---|---|---|
| Existing service and clients | [Discovery deployed](services/camera/verification.md#live-dashboard-release). Agent, dashboard and phone builds include [visit playback](services/camera/verification.md#connected-visit-playback). | Both clients updated one report in simulation. Physical checks remain separate. |
| Direct detection | [Both passes tracked](services/camera/verification.md#live-one-login-walk), 16 and 56 person-matched frames with a parked vehicle. No matching or visit writes in the walk. | Verify moving coverage with competing subjects. Several track starts can describe one person. |
| Earlier integration | [CAM-21 and CAM-22](#earlier-paired-implementation) exercised generated video, recognition, review and rollback. All 19 live timing probes reached 750 ms without an estimate. | Paired timing remains unknown. This blocks projecting boxes across streams. It does not block tracking or testing replay. |
| [CAM-23](#cam-23) · Fluent | All four offline steps complete. [Preview-only visits](services/camera/verification.md#fluent-visits) and [tracking check](services/camera/verification.md#fluent-tracking-check) passed. | Two generated passes on one connection. The return still had gaps between reliable matches. |
| [CAM-24](#cam-24) · Buffered Clear | Fourteen offline checks complete. [Worker reuse](services/camera/verification.md#clear-worker-reuse) kept up on both codecs with and without searches. | Passed for one generated camera. Only the opt-in worker uses the tested reuse policy. |
| [CAM-25](#cam-25) · One evolving report | All five offline steps complete. [One worker](services/camera/verification.md#guarded-two-pass-worker) updated the same history entry on both codecs. | Fluent survived Clear failure. Keep the pilot off. |
| [CAM-26](#cam-26) · Detection, clients and release | All seven offline steps complete. [Connected recovery](services/camera/verification.md#connected-two-pass-rehearsal) and [CPU release checks](services/camera/verification.md#two-pass-release-rehearsal) passed. | Keep the worker off and history-only. No hardware or rollout approval. |
| [CAM-27](#cam-27) · Local event video | All three offline steps complete. [Guarded recording](services/camera/verification.md#guarded-event-recording) kept generated H.264 and HEVC through activity, late arrivals and continuation. | Keep recording off. Use finalized media and closed visits for the next phase. |
| [CAM-28](#cam-28) · Deferred analysis | Both offline steps complete. [Closed recording replay](services/camera/verification.md#recorded-replay) and [recorded reports](services/camera/verification.md#recorded-reports) passed. | One history amendment preserves the original. Client playback follows in CAM-29. |
| [CAM-29](#cam-29) · Event review | All four offline steps complete. [Playback API](api-reference.md#recorded-visit-playback), [dashboard](services/camera/verification.md#dashboard-recording-review), [phone](services/camera/verification.md#phone-recording-review) and [combined rehearsal](services/camera/verification.md#recording-and-review-rehearsal) passed. | Physical decoding, sustained load and household recovery remain open. |
| [CAM-15 to CAM-20](#from-rehearsal-to-daily-use) · Real service | Only limited trials and dashboard release completed | Approved comparison, calibration, one-camera history, selected options, stability and expansion. |

**CAM-26e · History-only baseline, 2026-12-23 UTC.** Server runtime `7cfa53b`,
camera CPU 0.35.18, CPython 3.11.14, PyAV 16.1.0, ONNX Runtime 1.23.2.
The [release record](services/camera/verification.md#two-pass-release-rehearsal)
pins the independent image, source, wheel and previous CPU 0.35.4.
The virtual day held three 20 MB rings within their limits at 10 Hz
through eight stalls per feed. The process peaked at 95.5 MiB RSS
without decoding or inference.
Two-pass recovery kept erasures. Only compatible shadow history went
back to the old reader. Keep the current agent for consistent list and
detail times.

**Remaining gates.** With monitoring on, [one generated CPU camera](services/camera/verification.md#simultaneous-camera-activity)
confirmed 12/12 person passes. Three confirmed 27/36 and the slowest
Clear rate fell to 9.88 samples/s. Expansion stays blocked. The Coral
image passed device-free checks with runtime 14 on CPython 3.9.23.
Keep it test-only pending runtime and usage review. Schedule the
[USB load check](next-steps.md#coral-load-check)
and [rollout stages](#from-rehearsal-to-daily-use) separately. Private
recovery, real coverage, calibration and the 72-hour soak remain open.

**Remaining scope.** Live testing, deployment, SMB, continuous recording,
sound, scene summaries, notifications and learning remain separate.
A parcel needs [separate scene evidence](services/camera/design.md#compare-doorstep-visits).

## Local event recording

The owner chose original-quality local event video and post-event
recognition. This supersedes the live Clear analysis schedule for new
work. The [0.35.18 pilot](../services/camera/README.md#guarded-two-pass-worker)
remains a history-only fallback. The new mode starts off. Frigate keeps
recording independently. No SMB mount, continuous archive or second
camera connection is needed to save an event.

### CAM-27

**Capture first.** Fluent continues motion and periodic scans, basic
tracking, configured zones and prompt visit updates. Prefer a warm Coral
with CPU recovery where available. Preserve CPU-only operation. Motion
increases detection effort. Keep the existing confirmed-object trigger
for a visit. A later person, animal or vehicle extends the recording.
Keep enough pre-roll to review what led up to confirmation.

1. **27a — Copy the original video.** Use the existing Clear reader.
   Keep a bounded compressed ring for pre-roll, then stream original
   video packets to a private local writer while activity continues.
   Preserve the camera's codec, dimensions, cadence and presentation
   times. Skip audio. Start at a usable keyframe and record any extra
   lead-in separately from the requested review interval. Follow decode
   order through reordered frames. Mark missing coverage and start a new
   segment on discontinuity, format change or reconnect. Never invent
   frames. Camera 0.35.19 [verified this handoff](services/camera/verification.md#single-reader-event-recording)
   using generated files. The [private writer](../services/camera/README.md#local-event-recording)
   returns a temporary directory, closed MP4 segments, source timing
   and review gaps. The caller owns cleanup after success.
2. **27b — Own the recording by visit.** Bind private files to camera,
   visit, recording revision and time range. A Clear update can replace
   every subject ID. Keep video independent of those IDs and keep the
   existing per-subject evidence checks intact. Use a dedicated local
   volume, opaque IDs, bounded segments, quota, reserve and expiry.
   Publish only finalized files. Recover after interruption and remove
   expired or erased video, derivatives and pending work together.
   Check that restoring an older backup respects newer deletions.
   Camera 0.35.20 [verified private storage and recovery](services/camera/verification.md#visit-recording-recovery).
   The [reservation](../services/camera/README.md#visit-recording-storage)
   starts from a committed Fluent sighting on an unmasked fixture.
   The recording UUID stays fixed when the visit revision changes.
3. **27c — Integrate one camera.** Use the configured pre-roll and
   post-roll, bounded by available footage. Close using the existing
   visit policy. Preserve coverage over long visits, continuation
   boundaries and late arrivals. Never block Fluent on disk or analysis.
   If storage stalls or fills, keep the report and show which video is
   missing. The owner needs no privacy masks. Use an unmasked source
   directly. If a different configuration requires exclusions, decline
   original packet storage for that source. Existing masks elsewhere
   and access restrictions still apply.
   Camera 0.35.21 [verified guarded capture](services/camera/verification.md#guarded-event-recording).
   [Local recording](../services/camera/README.md#guarded-event-recording)
   keeps one writer and one waiting prefix. Either queue can drop packets
   under pressure. Check the sealed index for missing intervals. A failed
   recording can leave the Fluent visit alone.

### CAM-28

**Analyze after closure.** Begin only when both the visit and its media
are closed. An idle interval, a completed file segment or an empty frame
alone cannot trigger recognition. No live face matching on either feed.

1. **28a — Process a saved event.** Give a bounded, durable background
   queue lower priority than capture. Reuse the Clear decoder, scanner
   and tracker with a recorded clock. Work must survive ring eviction,
   worker restart and newer events. Recheck ownership and erasure before
   reading and publishing. Cancel stale work. Separate recording readiness
   from analysis status so a person can review a clip while work waits
   or after it fails.
   Camera 0.35.22 [verified the queue](services/camera/verification.md#recorded-replay).
   [Recorded replay](../services/camera/README.md#recorded-replay) uses
   the configured cadence and records a private job outcome. Keep
   the original recording and Fluent report on any failure.
2. **28b — Refine the report.** Rebuild independent Clear tracks and
   use only a person's own reliable Clear frames for face selection and
   matching. Use the existing identity and quality checks. Save compact
   timed boxes, labels, confidence and reliable path segments against
   the recording timeline. Preserve gaps and uncertainty. Keep supported
   animal and vehicle details. Publish improvements atomically on the
   same visit without repeating a notification, undoing a correction or
   discarding stronger evidence. Make retries safe.
   Camera 0.35.23 [verified one amendment](services/camera/verification.md#recorded-reports).
   The [timed series](services/camera/design.md#recorded-annotations)
   follows the original and measured path through deletion. Resolve
   identities from current decisions. Client access follows in CAM-29.

**Capacity.** Preserve the selected sampling cadence in video time.
There is no real-time 10 samples/s requirement for offline Clear work.
Measure first report latency, dropped previews, packet loss and write
backlog separately from oldest pending event, completion delay, CPU,
storage and time to clear a burst. Reuse [private counters](../services/camera/README.md#private-load-counters).
Test back-to-back and simultaneous triggers. Check whether work drains
under representative demand before tuning. Keep the [hardware comparison](next-steps.md#coral-load-check)
separate. The [early overlap results](#measuring-overlapping-motion)
cover the older concurrent Clear workload.

### CAM-29

**Review one event.** Keep the local original clean. Serve a compatible
silent playback copy when necessary. Verify timing and seek mapping
against the original even after resizing or segment joins. Keep clip,
history and identity grants independent. Use the existing visit UI.

1. **29a — Playback contract.** Give each authorized client the current
   recording, its coverage and a versioned set of timed observations.
   Recheck access, correction, expiry and deletion during playback.
   Never embed names or overlays in the original or expose local paths.
   Camera 0.35.24 and the agent [verified the contract](services/camera/verification.md#recorded-playback).
   Use the [recording index](api-reference.md#recorded-visit-playback),
   current path version and bounded silent parts on both clients.
2. **29b and 29c — Dashboard and phone.** Draw subject paths on a
   representative still from the event, with direction and gaps. On
   video, offer clean playback and switchable boxes, classes, supported
   names and useful details such as time in view. Keep class confidence
   distinct from identity. Never draw across tracking gaps or copy a
   Fluent name or box onto a Clear frame. Handle resizing, seeking,
   revised results and access loss. Keep a text timeline available.
   The [dashboard player](companion-pairing.md#dashboard-event-recordings)
   passed [generated checks](services/camera/verification.md#dashboard-recording-review).
   The [phone player](companion-pairing.md#phone-event-recordings)
   passed [simulated checks](services/camera/verification.md#phone-recording-review)
   with the [paired contract](../../havencore-companion-app/docs/wire-protocol.md#recorded-visit-playback).
3. **29d — Integrated check.** Rehearse both codecs, short and long
   visits, rollback, disk pressure and deletion. Demonstrate playback
   even when no face is found or analysis fails. Record what still needs
   physical verification, especially Android decoding, before rollout.
   The [generated rehearsal](services/camera/verification.md#recording-and-review-rehearsal)
   kept each pilot within its one-camera guard. Three simultaneous walks
   drained on CPU. The long HEVC case resumed from disk and added the late
   animal to the same visit. Both players opened the failed-analysis clip.
   Keep the current catalog and media tools through producer switchback.
   These checks close the offline queue. Expansion remains blocked.

## CAM-23

**Fluent-only detection.** Reuse the [CPU comparison](../services/camera/README.md#compare-front-camera-sources-offline),
[scanner](../services/camera/haven_camera/detection.py), [motion windows](../services/camera/haven_camera/motion.py)
and [tracker](../services/camera/haven_camera/tracking.py). Keep the
original generated case reproducible. Use the [scorecard](services/camera/verification.md#scorecard)
through all four phases.

1. **23a — Measure the loss.** On the [reference return](services/camera/verification.md#tracking-on-one-input),
   only 2 of 18 visible samples were eligible with a moving bicycle,
   both during the pause. Fluent had 13 with it parked. Trace the
   full-scene and focus decisions against drawing truth through detector
   scores, association and segment breaks. Count missed passes even
   when no track starts. Distinguish unscanned, missed, weak, confirmed
   and eligible. Include an uninterrupted moving pass with no pause.
2. **23b — Fix the demonstrated cause.** The [Fluent trace](services/camera/verification.md#fluent-focus-trace)
   found four isolated matches while moving. Alternating focus broke
   continuity. Compare giving a recent candidate a second look within
   the existing two calls per scan. Require consecutive reliable
   observations on one moving segment. Preserve full and periodic
   scans. Test separate held-out speeds, directions, distance, lighting,
   two people, a stationary car, an animal and a moving vehicle. Check
   false starts, ID switches, first confirmation and longest reliable run.
   The [second look](services/camera/verification.md#fluent-second-look)
   produced consecutive matches without changing any threshold. Gaps
   and a new track during the pause remain visible.
3. **23c — Verify the service.** Start with the [generated RTSP visit](services/camera/verification.md#generated-rtsp-visit)
   and disposable storage. Use preview only with zero pre-roll. Assert
   no main endpoint lookup, timing request or external trigger, and
   one writer. Exercise quiet periods, continued visits, reconnects,
   masked crossings and a stalled peer. Compare paths to measurements,
   including [gaps between reliable segments](services/camera/verification.md#fluent-second-look).
   The [shadow checks](services/camera/verification.md#fluent-visits)
   passed. Count preview overwrites separately from failed scans in
   the tracking check and replay capacity trial.
4. **23d — Prepare a simple check.** The [launcher](../services/camera/haven_camera/front_walk.py)
   now requires an explicit choice of Fluent or paired mode. The
   [offline tracking check](services/camera/verification.md#fluent-tracking-check)
   counted 14 and 7 person-matched frames in separate windows with one
   preview reader. It checked masks, one cue, loss counters and cleanup.
   Paired timing timeouts are reported separately. No live trial.

## CAM-24

**Test the cheapest useful second pass.** Reuse the [compressed ring](../services/camera/haven_camera/ring.py)
and [supervised recovery](../services/camera/haven_camera/ingest.py).
Reading compressed packets continuously costs network and RAM. Decode
only requested windows. [Unpaced HEVC](services/camera/verification.md#tracking-on-one-input)
already took 3.29–3.88 s for four seconds on one thread before detection.
A few seconds of allowed delay can absorb a burst. Sustained motion can
still outrun the worker.

1. **24a — Shutdown.** [Verified offline](services/camera/verification.md#decoder-shutdown).
   Keep using the supervised worker. It discards cancelled writes and
   holds admission through startup, pipe closure and child exit.
   Timing probes can still exceed their budget.
2. **24b — Bound the window.** [ClearReplay](../services/camera/README.md#buffered-clear-activity)
   recovered all 14 masked pictures three seconds after a generated
   trigger on both codecs. [Verified](services/camera/verification.md#clear-activity-windows)
   keyframe recovery, reordering, jitter, loss, eviction and incremental
   reads across ring expiry. Keep the view, session, epoch, mask and
   neighbor checks. The caller supplies the activity boundaries. Timing
   margins on these small panoramas cannot establish physical alignment.
3. **24c — Build independent Clear tracks.** [ClearTracks](../services/camera/README.md#independent-clear-tracks)
   masks native RGB before resizing. The supervised worker returns
   crops from the exact picture during the same decode. Keep the
   camera, session, epoch, packet and segment checks and the 8 MiB
   preview limit. [Generated trials](services/camera/verification.md#independent-clear-tracks)
   on 7680 × 2160 HEVC at 20 fps used 1536 × 432 masked samples.
   Keep 10 fps as the reference. At 5 fps the moving return lost all
   confirmation. Four seconds took about ten seconds unpaced at
   10 fps. See the [paced results](services/camera/verification.md#paced-replay-capacity).
4. **24d — Demonstrate better detail.** The [optional search](../services/camera/README.md#distant-animals-and-vehicles)
   found three [generated tracks](services/camera/verification.md#distant-objects)
   missed by the preview, whole Clear and two wide tiles. Tight framing
   gave the same broad hits at both resolutions. Native crops supported
   likely bicycle and car. Conflicting evidence left the animal broad.
   The finer Fluent motion check recovered one bicycle and also opened
   an extra window for clutter. The smallest moving bicycle escaped
   motion and periodic detection entirely. Budget up to four additional
   CPU calls and 3 MiB of masked RGB transfer per source second during
   replay. Keep this search optional.
5. **24e — Decide from measurements.** Pace one and three simulated
   cameras on both codecs through the [shared CPU pool](../services/camera/haven_camera/coral.py).
   Compare no motion, short passes, overlapping activity, long visits
   and stalls. Measure first-track latency, live drops, coverage, time
   from last useful frame and visit close to final detail, CPU, peak
   memory and oldest waiting work. Separate decode and inference.
   Use the [scorecard](services/camera/verification.md#scorecard).
   Keep live p95 first track under 1 s. Report replay completion at
   1, 3 and 5 s as test points. Allow for the current 8 s quiet period
   when reporting time from the last sighting. No hard deadline for
   final detail has been agreed.
   - Continue if one camera preserves critical passes, shows a useful
     gain, respects masks and bounds and drains its backlog. A miss at
     three cameras limits expansion.
   - If one fails, keep Fluent, record the bottleneck and revise
     dependent steps before handoff. Compare fewer samples or smaller
     windows first. Consider continuous Clear with its own small
     preview if repeat decoding dominates. Avoid building both modes
     without evidence.
6. **24f — Test one CPU improvement.** [Frame threading](services/camera/verification.md#clear-decoder-threads)
   let Clear decode ahead during scans. HEVC validated 18 of 24 s
   and H.264 validated 20 s. Both lost a required keyframe. The worker
   still spends most of its time converting and resizing native
   pictures and waiting for scan results. Keep the experiment out
   of the service. This result delayed CAM-25.
7. **24g — Separate the costs.** [Both stages fell behind](services/camera/verification.md#separate-clear-stages)
   during 24 s of generated motion. With immediate empty crop replies,
   four threads prepared 18 s by input end on each codec. Given ready
   previews the shared detector processed 18–20 s and cost Fluent 13–19
   overwrites. Both partial tests drained after input stopped.
   Overlap alone cannot fix these rates.
8. **24h — Reduce masked preparation time.** [Four parallel bands](services/camera/verification.md#parallel-clear-resize)
   preserved masked pixels, exact crops and moving passes. Preparation
   still took over 2 s per 2 s chunk on the first sustained walks.
   Native RGB conversion was the largest measured call after splitting
   the resize. Keep both threading experiments out of the service.
9. **24h2 — Check native RGB allocation.** [Heap reuse](services/camera/verification.md#native-rgb-allocation)
   reduced minor faults and system CPU in the experimental child.
   The four-band worker sustained 10 masked previews/s on both codecs
   alongside Fluent with stable lag. It used more memory. Keep the
   [comparison](../services/camera/README.md#native-rgb-allocation)
   test-only. Preserve 7680 × 2160 at 20 fps, 1536 × 432 at 10 fps,
   native masking before resize, preview masking after it, exact crops,
   cancellation, deadlines, ring, pipe, child memory and single recovery
   slot. These preparation runs omitted Clear inference and crop transfer.
10. **24i — Reduce detector contention.** The [dedicated Clear detector](services/camera/verification.md#dedicated-clear-detector)
    gave Clear a second CPU SSD session and its own queue, with one
    pending scan per stream. All four trials exceeded 13 scans/s
    with no Fluent overwrites. Both streams kept the moving returns.
    The extra model used more CPU and memory. The final H.264
    chunk took 2.09 s on repeat. The [ready scans](../services/camera/README.md#dedicated-clear-detector)
    still omit Clear decode and native crops. Keep both experiments
    outside the service.
11. **24j — Retest together.** [Combined replay](services/camera/verification.md#combined-clear-replay)
    used supervised recovery and a dedicated Clear detector. The child
    prepared at most one picture ahead. Reordered crops kept their
    masked pixels and owners. On the final 24 s walks even ordinary
    replay fell behind at 8.74 samples/s on HEVC and 9.23 on H.264.
    Searches grew the backlog on both codecs. Keep Fluent. The [experiment](../services/camera/README.md#combined-clear-replay)
    stays outside the service.
12. **24k — Find where overlap loses time.** [Paired 24 s walks](services/camera/verification.md#combined-replay-delays)
    on HEVC and H.264 showed most masked preparation overlapped
    regular scanning. Of 239 regular Clear submissions per walk,
    238 ran two model calls in sequence. Both search policies kept
    moving coverage. Searches still grew the backlog. The [profiler](../services/camera/README.md#timing-combined-replay)
    stays test-only.
13. **24l — Parallel calls within one scan.** The [CPU experiment](../services/camera/README.md#parallel-clear-calls)
    added a second pinned Clear session. Both calls share one frame
    and deadline. Failed, expired or cancelled pairs contribute nothing.
    Single-image searches are unchanged. [Paired runs](services/camera/verification.md#parallel-clear-calls)
    kept exact masked crops and moving coverage. Searches still grew
    the backlog with fresh children.
14. **24m — Share startup across chunks.** [Worker reuse](services/camera/verification.md#clear-worker-reuse)
    passed the one-camera comparison and sustained repeat. At 10 Clear
    samples/s, both codecs kept moving coverage, exact masked crops
    and useful object searches. Stalls withheld incomplete results.
    Search capacity rose from 9.39–9.70 to 10.49–11.73 samples/s.
    The slowest sustained walk with reuse drained 2.22 s after input ended.

**Replay policy for isolated staging.** Use the [tested configuration](../services/camera/README.md#clear-worker-reuse)
on one generated camera. Keep independent Fluent and a 28 s / 64 MiB
compressed Clear ring. Use the 24h2 preparation limits, one-picture
lookahead and parallel Clear calls with one pending frame and a 400 ms
scan deadline. Keep optional native searches bounded. One supervised
child can serve up to three consecutive two-second chunks of the same
activity. Hold one slot and one 10 s budget through exit, including
waits. Flush and reset the decoder, recheck packet ownership and prove
coverage on each chunk. Never share a child across a gap, camera,
visit, session, epoch, mask or view change. Reap on completion,
invalidation, error, timeout, cancellation or stop. The comparison
is test-only. Long visits, recognition costs and competing workloads
still need checks before rollout.

### When to try the Coral

**Owner choice after CAM-26b.** Use a warm Coral for Fluent object
detection and CPU for Clear. Keep CPU selectable for both. In the
[physical comparison](services/camera/verification.md#two-pass-coral-comparison)
without extra searches, this split cut person confirmation p95
from 419 to 162 ms and reduced total CPU work by 27%. CPU alone processed
Clear fastest. With searches, the split kept up at 10.27 samples/s
while sharing one Coral fell behind at 9.21 samples/s. These results come
from short generated walks. Delegate startup took about 2.94 s.
Keep the new option off by default.

**CAM-26b1.** The [guarded worker](../services/camera/README.md#guarded-two-pass-worker)
uses the existing preference for Fluent. [CoralPool](../services/camera/haven_camera/coral.py)
keeps one delegate ready for motion and periodic scans. Clear has a
separate CPU profile and two dedicated sessions. [Simulated failures](services/camera/verification.md#fluent-coral-with-cpu-clear)
kept one visit across whole-scan CPU fallback and reconnect. A gap
interrupts the affected replay interval. Keep the pilot limited to one
camera and history alone. Use explicitly selected CPU for comparisons
at full rate.

Keep the [Coral package](../services/camera/README.md#coral-image-and-device-free-check)
for local tests pending runtime and usage review. Check heat where
observable, disconnects and sustained reliability separately. The
Coral does not decode HEVC, track objects or match faces.

### Measuring overlapping motion

**CAM-26b2.** See the [generated comparison](services/camera/verification.md#simultaneous-camera-activity)
and [private counters](../services/camera/README.md#private-load-counters).
Three active feeds at ten scans/s and two tiles per
scan could need 60 calls/s. The [earlier USB trial](services/camera/verification.md#usb-coral-results)
measured 55–57. Count actual demand. The shared CPU pool also queues
whole scans serially. Multiple cores alone do not prove three cameras
can scan concurrently.

- Reuse [worker health](../services/camera/README.md#camera-health)
  and monotonic timestamps. Keep bounded, private aggregates for one,
  two and three or more active cameras. Count overlapping motion bursts
  and their duration separately from simultaneous queued scans. Retain
  summaries between polls so a brief overlap remains visible.
- Compare per-camera wait and first-report latency, actual detector
  calls, timeouts, gaps, overwritten previews and fallback. Track Clear
  samples/s, backlog and time to finish after activity. Use fixed
  counters or histogram buckets. Collect CPU cost in the benchmark.
  Report latency with sample counts and give the slowest camera.
  Use known visibility times only in generated footage.
- Read summaries on demand. Avoid extra inference, frame copies,
  per-frame logs, storage writes or network calls. Keep these counters
  out of visit reports and shared client responses. Document how an
  operator reads them and when they reset. Check monitoring on and off
  with identical inputs for added CPU cost, lag and lost coverage.
- Use a bounded test harness outside the single-owner pilot. Reuse the
  [generated walk](../services/camera/README.md#compare-coral-placement-in-two-pass-replay)
  with extra searches off. Trigger one camera and then three together
  with controlled competing CPU work. Check per-camera moving subjects,
  starvation, recovery and whether Clear sustains 10 samples/s per
  active feed. Simulate USB timing for scheduling tests only. Reserve
  hardware performance claims for the [separate comparison](next-steps.md#coral-load-check).
- Compare against explicitly selected CPU, since fallback is rate
  limited. If overlap hurts coverage or grows the queue, report the
  limiting stage and revisit a bounded parallel CPU option for Fluent
  before expanding. Keep the one-camera plan moving when only expansion
  is limited. Avoid repeated tuning or switching detectors based on
  load alone. Preserve automatic recovery from detector failure.

## CAM-25

Keep using the [one-camera replay policy](#cam-24).
Use generated feeds and disposable data. Do not assume the live detector pool
admits Clear or that a partial decode can replace a report.

**One visit, one current result.** Preserve original observations under
existing retention and privacy rules. For a short visit, publish the
finished second pass together. During long activity, publish improvements
for complete intervals while new activity stays visible. Never show
half-written results or wait for recognition to report a new arrival.
Finish the report once the full visit has been assessed.

1. **25a — Stage privately.** [VisitReplay](../services/camera/README.md#private-visit-staging)
   binds the camera, writer run, original visit, both input sessions and
   epochs, activity and covered interval, settings and mask revisions.
   [Generated tests](services/camera/verification.md#private-visit-staging)
   kept adjacent visits separate, coalesced arrivals during analysis
   and retained an extra Clear animal. Gaps, conflicts, missing subjects,
   expiry and unresolved boundaries withheld the entire result.
   Carry the bounds forward. Never treat a timeout as no activity.
   The candidate carries no pixels.
2. **25b — Recognize people within Clear.** [Guarded replay](../services/camera/README.md#recognition-within-clear)
   binds each decision to a confirmed Clear observation by track,
   segment and exact native picture. [Synthetic checks](services/camera/verification.md#recognition-within-clear)
   covered a brief face, later improvement, crossing people, weak
   bystanders, ambiguity, no face, unmatched views and a reply after
   exit. Preserve the model and gallery revisions. The live
   path still checks current membership, 1 s freshness, a 750 ms work
   budget and 80 ms paired alignment.
3. **25c — Commit each improvement once.** [Explicit publication](../services/camera/README.md#atomic-visit-revisions)
   replaces ended Fluent members with complete Clear subjects and
   measured paths in one history transaction. [Isolated checks](services/camera/verification.md#atomic-visit-revisions)
   preserved the visit clock, later arrivals, independent signals,
   gaps and edits through retries and reordered completions. Require
   the expected revision and reject any change to the covered interval.
   Keep the current result on failure. Use matching readers for this
   catalog. The earlier [live face writer](../services/camera/haven_camera/visit_tracks.py)
   still requires a current segment and active member.
4. **25d — Respect decisions and deletion.** [Generated checks](services/camera/verification.md#review-and-deletion-during-replay)
   covered review races, grouping edits, erasure and recovery across
   both passes. Recheck model and gallery revisions at write. Use
   [matching cleanup tools](../services/camera/EXTENDING.md#upgrade-or-revert).
   Expire pending results during input silence and after maintenance.
   Stop the queue before releasing ownership. Only a closed visit
   with verified media can offer a review. Keep media off for 25e.
5. **25e — Run the worker.** The [guarded option](../services/camera/README.md#guarded-two-pass-worker)
   defaults off. One reader per feed and one writer produced a Fluent
   report and a single Clear amendment on [generated H.264 and HEVC](services/camera/verification.md#guarded-two-pass-worker).
   Clear loss and timeout left Fluent running. Restart, pause and
   switchback fenced the old producer. Full-size previews saw some
   overwrites before the first report. Keep measuring them separately
   from scan gaps. This configuration retains history alone.

## CAM-26

**Make the result useful.** Reuse [visit playback](services/camera/verification.md#connected-visit-playback)
and the [connected rehearsal](services/camera/verification.md#connected-system-rehearsal).
Use the [guarded worker](services/camera/verification.md#guarded-two-pass-worker)
for history. Simulate delivery checks separately with fake recipients.
No real gallery, subscribers, hardware or delivery.

1. **26a — Serve one revision.** [Generated checks](services/camera/verification.md#two-pass-agent-reads)
   verified both agent routes, paths, search, presence, recaps, review
   and separate policy timing. Use the optional [report stage](api-reference.md#two-pass-visit-reports)
   and existing path version. A closed visit can still improve. Replace
   observations and evidence together. Count each visit once. Clear
   results stay in history even in a later activity update.
2. **26b — Dashboard.** [Generated visits](services/camera/verification.md#two-pass-dashboard)
   verified all five stages in one expanded report. Preserve focus,
   selection and playback position only while the measurements still
   match. Check access and filters again. Keep administration separate.
3. **26b1 — Split detection.** The [warm Fluent detector](#when-to-try-the-coral)
   and CPU Clear passed isolated tests with a simulated delegate.
4. **26b2 — Overlap.** [Generated walks](services/camera/verification.md#simultaneous-camera-activity)
   measured one and three triggers outside the pilot. Keep one owner.
5. **26c — Phone.** The [simulated phone](services/camera/verification.md#two-pass-phone)
   handled all five stages and repeated revisions under the existing
   [paired contract](api-reference.md#two-pass-visit-reports). Checked
   older readers and servers, separate grants, offline recovery, large
   text and revocation. Kiosk has no visit history.
6. **26d — Rehearse together.** [Both generated panoramas](services/camera/verification.md#connected-two-pass-rehearsal)
   kept one visit across simulated Coral loss and CPU fallback during
   Clear replay. Both agent routes checked the later arrival, erasure
   and expiry. The separate paired comparison missed both later usable
   views with clips, even with shorter, interruptible recovery.
   Keep this worker history-only. [Local recording](#cam-27) starts
   from compressed packets in a separate mode.
7. **26e — Package and stop.** The [CPU candidate](services/camera/verification.md#two-pass-release-rehearsal)
   passed upgrade, older reader, virtual day, emergency stop, backup,
   restore and erasure checks. The [operator commands](services/camera/operator.md#disposable-command-checks)
   used disposable catalogs. Two-pass rollback keeps current readers,
   the guard and the erasure ledger. No processor was deployed.

## From rehearsal to daily use

Each [rollout stage](next-steps.md#owner-approved-rollout) needs separate
owner approval. An empty coding queue gives no authority to switch a
camera over.

| Stage | Remaining evidence or work |
|---|---|
| CAM-15 · Prepare | Inventory real sources, masks, permissions, routines and subscribers. Verify backups and isolated restore, pin a rollback and release with processing off. |
| CAM-16 · Compare | Start with an authorized tracking-only check and isolated shadow history. Measure moving traffic, misses and gaps. Check HA, Frigate and kiosk continuity. Separately compare Clear coverage and delay. Leave legacy in charge. |
| CAM-17 · Calibrate | Test distance, lighting, night mode, occlusion, two people and adjacent visits. Verify interval coverage, masks, crop ownership and camera quality before recognition. Review any hardware trial separately. |
| CAM-18 · Pilot | Transfer one camera under the guard for history first. Verify one producer, pause, erasure and switchback. Add recognition only after separate approval and measure real errors. |
| CAM-19 · Enable options | Verify authorized local recording, playback and post-event analysis before expanding. Check review, stills, audio, scene analysis and alerts individually. Confirm client behavior, accessibility and revocation. Keep learning separate. |
| CAM-20 · Stabilize | Run an approved 72-hour soak, compare chat and voice load, storage, coverage and recovery against the scorecard. Review failures before expanding. |

**Beyond one camera.** Reserve roughly **6–12 more coding sessions**
for follow-up fixes and expansion, subject to pilot findings. The
[production settings](../services/camera/haven_camera/settings.py)
require one camera and the [guard](../services/camera/haven_camera/pilot.py)
pins one owner. Three simultaneous test readers cannot grant production
ownership. After the pilot, queue per-camera ownership and switchback,
guard and erasure isolation, fair shared workloads and independent
failure recovery. Rehearse migration of remaining legacy consumers
and permission checks. Repeat the release checks per camera before
retiring any old producer. Allow calendar time for day and night
observations and the soak in addition to coding.

**Continuous recording is separate.** Keep Frigate until the
[recorder project](camera-plan.md#continuous-recording-plan) delivers
continuous segments, bounded local buffering, ZFS/SMB backfill, retention,
playback, export and a proven return path. Independent detection and
visits can operate while Frigate records. Recorder replacement is outside
the estimates above.

## Earlier paired implementation

CAM-21 and CAM-22 below document the baseline to preserve during this work.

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

CAM-22a tested scheduling and crop requests offline. CAM-22b integrates
the selector into the pilot. No synthetic offset configures a camera.

## CAM-22b · Integrate supervised decoder crops

Bring the [first-view strategy](services/camera/verification.md#full-resolution-head-recovery)
into the worker used by the isolated pilot. Share the implementation
with the comparison so the benchmark exercises the actual selector.
Keep the original whole-picture baseline reproducible. Keep fixture
detectors, markers and clocks out of the service.

- Use [Supervisor](../services/camera/haven_camera/ingest.py) for decoder
  admission, including preparation during the existing wait. Respect
  per-camera and global limits alongside stills, clips and rewind. Test
  busy, cancellation, stop, stalled child, reset and failed startup.
  Check for leaked children and slots. Keep scanning responsive.
- Preserve [selection](../services/camera/haven_camera/faces.py) and
  [pilot](../services/camera/haven_camera/shadow.py) safeguards. Check
  exact packet and preview freshness, geometry, mask edges, ambiguous
  crossings and track ownership through delivery. A failed crop must
  leave the person visit intact. Keep whole frames available to
  authorized evidence recovery. Leave existing settings compatible.
- Repeat the [generated comparisons](../services/camera/README.md#offline-alignment-and-crop-check).
  Check all three tracks on each codec, early and later views, gaps,
  transfer size and latency. Keep the 220 ms wait, 750 ms batch and
  80 ms alignment limits. Investigate any coverage regression before
  handing off. Keep real capture off.

## CAM-22c · Verify the full-resolution recognition path

Start with the [CAM-22b results](services/camera/verification.md#supervised-decoder-crops).
Use the same [selector](../services/camera/haven_camera/faces.py) in
the [guarded rehearsal](services/camera/verification.md#guarded-face-matching).
Exercise the real private socket and matching logic with generated
video, isolated storage, synthetic model outputs and a disposable
gallery. Check how much of the batch remains for matching and writing.
Separate protocol measurements from real model performance.

- Test a short pass with traffic, a pause, a distant or turned face
  followed by a clearer view, crossing people and a genuinely unknown
  visitor. Verify the right person owns each view, decision and path.
  Check that a poor view cannot create an unknown review and that a
  later match belongs to the existing visit.
- Exercise competing still and clip work, erasure, revision changes,
  slow or missing matcher, guard loss and switchback. Check no stale
  decisions, duplicate writers or delivery. Compare useful views per
  track and missed passes under load on both panorama codecs. Document
  any remaining limits and the reversible history-only pilot procedure.

The [full-resolution rehearsal](services/camera/verification.md#full-resolution-guarded-matching)
found a coverage loss when clips occupied the decoder. Keep media off
for any later [history-only pilot](services/camera/operator.md#history-only-recognition-pilot).
The video-only diagnostic excludes matching, recording and visit writes.

## CAM-22d · Prepare the front-camera walk test

The [walk mode](../services/camera/README.md#video-only-walk-diagnostic)
adds independent motion timing to the temporary video reader. The
original motion and rewind mode still works without calibration.
A verified common upright field is required for the walk. Optional
masked head crops also require measured timing on both physical inputs.
They use the [supervised selector](services/camera/verification.md#supervised-decoder-crops)
with a local discard sink. No matching, visit writes or settings changes
occur. Timing estimates never configure a reader.

The [offline rehearsal](services/camera/verification.md#video-only-walk-rehearsal)
covered both panorama codecs, competing motion, a pause, bounded
loopback reads and refusal and cleanup paths. This closed CAM-22.
In a fresh conversation, obtain explicit approval for the camera,
scope and time limit before following the [walk procedure](services/camera/operator.md#video-only-walk).
Review physical results and rollout prerequisites before a separate
decision on the [history-only pilot](services/camera/operator.md#history-only-recognition-pilot).
