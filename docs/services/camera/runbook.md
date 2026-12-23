# Camera quick start

**Leave Frigate recording.** Keep the existing face service and routines
in charge. New processing stays off. The following steps describe the
updated dashboard after an approved release. Verification so far used
[synthetic cameras only](verification.md#dashboard-first-run).

## First run

1. Open **Cameras → All cameras**. The agent uses its existing Home
   Assistant connection. No inventory file, camera service, RTSP URL or
   person sensor is needed. Opening the page reads metadata only.
2. Find a camera by name, entity ID or location. Check the exact ID.
   Different views of one device can have separate rows. Choose
   **Refresh cameras** after adding or renaming a camera in Home Assistant.
3. Optional **Set location** assigns a zone for existing routines. Save
   the zone and optional label. Select the location to edit it. Clear
   the zone and save to remove it. This can change how routines respond.
4. Optional **Enable stills** lets anyone with access to this login-free
   dashboard request images from that one camera. Use a trusted network.
   **Show still** requests one JPEG from Home Assistant. The image may
   be cached upstream and can bypass worker masks. **Close still** drops
   the picture. **Disable stills** blocks further dashboard requests.

Stop here for normal use. These controls leave processing, recordings,
phone grants, kiosk streams and notification settings alone.

| What you see | What to check |
|---|---|
| Empty list | Confirm the existing HA connection exposes `camera.*` entities. A camera known only to Frigate cannot appear here. |
| Registry unavailable | Cameras with states are still listed. Entries without states, including disabled cameras, need registry access. |
| Off, unavailable or disabled | Check the entity in HA. HavenCore never powers it on. |
| Missing or unverified | Edit a saved location or disable stills. Refresh after HA recovers. Verify a replacement before enabling stills again. |
| Shadow setup unavailable | This is normal with processing off. Use **All cameras**. **Setup & profiles** is for [approved processing sources](../../../services/camera/README.md#dashboard-camera-setup). |

## Release decisions

A live check or deployment still needs owner approval. For dashboard
access, verify the matching agent, static build and nginx configuration,
restricted network and recovery path. Keep `camera-shadow`, overlays
and pilot off and `AUTONOMY_CAMERA_ALERTS={}`. Check the list first.
Media access and location changes are separate actions.

For a full service upgrade or a change to who captures, stores or sends
events, use the [operator appendix](operator.md) and
[staged approvals](../../next-steps.md#owner-approved-rollout). Discovery
cannot identify all subscribers, privacy rules or recovery dependencies.

## Stop controls

Disable stills, close open pictures and restrict access if needed. For
an incident involving processing, follow the [emergency stops](operator.md#stop-controls)
and [rollback](operator.md#rollback-and-switchback). Keep unaffected paths running.

## Approved scope checklist

The [private checklist](operator.md#approved-scope-checklist),
[backup and restore](operator.md#backup-and-restore) and
[startup order](operator.md#startup-order) cover the processing rollout.

## Disposable command checks

The [isolated commands](operator.md#disposable-command-checks) use synthetic
fixtures. Keep them separate from a household installation.
