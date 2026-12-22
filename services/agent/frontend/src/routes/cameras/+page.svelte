<script>
	import Calibration from './Calibration.svelte';
	import Health from './Health.svelte';
	import Setup from './Setup.svelte';
	import { onMount } from 'svelte';
	import { listCameraZones, setCameraZone, clearCameraZone } from '$lib/api';

	const descriptions = {
		locations: 'Group cameras by location so routines can recognize where an event happened.',
		setup: 'Manage local processing, rules and alert recipients. Review changes before saving.',
		calibration: 'Try a camera setting on labeled examples. Each example starts a new simulation.',
		health: 'Check coverage and processing for one camera at a time.'
	};
	let tab = $state('locations');
	let cameras = $state([]); // CameraZoneRow[]
	let knownZones = $state([]); // string[]
	let loading = $state(true);
	let error = $state('');

	// Per-row draft state — keyed by camera_entity. Lets the user type without
	// committing until they hit Save (or focus moves away).
	let drafts = $state({}); // entity → { zone, zone_label }
	let savingEntity = $state(''); // entity currently being saved
	let flashEntity = $state(''); // entity that just saved (for the green checkmark)
	let flashTimer = null;

	async function refresh() {
		loading = true;
		error = '';
		try {
			const data = await listCameraZones();
			cameras = data.cameras;
			knownZones = data.zones;
			drafts = Object.fromEntries(
				cameras.map((c) => [
					c.camera_entity,
					{ zone: c.zone ?? '', zone_label: c.zone_label ?? '' },
				]),
			);
		} catch (e) {
			error = e?.message ?? String(e);
		}
		loading = false;
	}

	function flashSaved(entity) {
		flashEntity = entity;
		if (flashTimer) clearTimeout(flashTimer);
		flashTimer = setTimeout(() => {
			flashEntity = '';
		}, 1500);
	}

	async function save(entity) {
		const draft = drafts[entity];
		if (!draft) return;
		const zone = (draft.zone ?? '').trim();
		const zoneLabel = (draft.zone_label ?? '').trim();
		savingEntity = entity;
		error = '';
		try {
			if (!zone) {
				// Empty zone means clear assignment.
				await clearCameraZone(entity);
			} else {
				await setCameraZone(entity, {
					zone,
					zone_label: zoneLabel || null,
				});
			}
			await refresh();
			flashSaved(entity);
		} catch (e) {
			error = e?.message ?? String(e);
		}
		savingEntity = '';
	}

	function isDirty(c) {
		const d = drafts[c.camera_entity] ?? { zone: '', zone_label: '' };
		const cleanZone = (d.zone ?? '').trim();
		const cleanLabel = (d.zone_label ?? '').trim();
		return cleanZone !== (c.zone ?? '') || cleanLabel !== (c.zone_label ?? '');
	}

	onMount(refresh);
</script>

<div class="page">
	<header class="page-header">
		<div>
			<h1 class="page-title">Cameras</h1>
			<p class="page-subtitle">{descriptions[tab]}</p>
		</div>
	</header>

	<nav class="sub-nav" aria-label="Camera controls">
		<button aria-pressed={tab === 'locations'} onclick={() => tab = 'locations'}>Locations</button>
		<button aria-pressed={tab === 'setup'} onclick={() => tab = 'setup'}>Setup &amp; profiles</button>
		<button aria-pressed={tab === 'health'} onclick={() => tab = 'health'}>Health</button>
		<button aria-pressed={tab === 'calibration'} onclick={() => tab = 'calibration'}>Calibration</button>
	</nav>

	{#if tab === 'health'}
		<Health />
	{:else if tab === 'calibration'}
		<Calibration />
	{:else if tab === 'setup'}
		<Setup />
	{:else}
	{#if error}
		<div class="error-banner">{error}</div>
	{/if}

	{#if loading}
		<p class="muted">Loading cameras…</p>
	{:else if cameras.length === 0}
		<p class="muted">
			No cameras discovered yet. Make sure face-recognition is running and at
			least one HA camera entity exists (paired with a binary_sensor.&lt;base&gt;_person).
		</p>
	{:else}
		<datalist id="known-zones">
			{#each knownZones as z}
				<option value={z}></option>
			{/each}
		</datalist>

		<div class="rows">
			{#each cameras as cam (cam.camera_entity)}
				{@const draft = drafts[cam.camera_entity] ?? { zone: '', zone_label: '' }}
				<div class="row">
					<div class="row-header">
						<span class="cam-name">{cam.camera_entity}</span>
						<div class="meta">
							{#if !cam.camera_exists}
								<span class="chip chip-warn">orphan</span>
							{:else if cam.current_state}
								<span class="chip">state: {cam.current_state}</span>
							{/if}
							{#if cam.sensor_entity}
								<span class="chip-soft">sensor: {cam.sensor_entity}</span>
							{/if}
						</div>
					</div>
					<div class="row-controls">
						<input
							type="text"
							aria-label="Zone for {cam.camera_entity}" placeholder="Zone ID, e.g. front_door"
							list="known-zones"
							bind:value={drafts[cam.camera_entity].zone}
							disabled={savingEntity === cam.camera_entity}
						/>
						<input
							type="text"
							aria-label="Label for {cam.camera_entity}" placeholder="Display label (optional)"
							bind:value={drafts[cam.camera_entity].zone_label}
							disabled={savingEntity === cam.camera_entity}
						/>
						<button
							onclick={() => save(cam.camera_entity)}
							disabled={savingEntity === cam.camera_entity || !isDirty(cam)}
						>
							{#if savingEntity === cam.camera_entity}
								Saving…
							{:else if flashEntity === cam.camera_entity}
								Saved ✓
							{:else}
								Save
							{/if}
						</button>
					</div>
				</div>
			{/each}
		</div>
	{/if}
	{/if}
</div>

<style>
	.sub-nav { width: fit-content; margin-bottom: 18px; }
	.sub-nav button { flex: 1 0 auto; padding: .5rem clamp(.42rem, 1.5vw, .85rem); font-size: .875rem; border-radius: 10px; border: none; background: transparent; min-height: 44px; color: var(--secondary); font-weight: 600; }
	.sub-nav button[aria-pressed=true] { color: var(--accent); background: var(--selected); }
	@media(max-width: 460px) {
		.sub-nav { display: grid; width: 100%; grid-template-columns: repeat(auto-fit, minmax(min(100%, 8.5rem), 1fr)); }
	}
	.page {
		overflow-wrap: anywhere;
		max-width: 1100px;
		margin: 0 auto;
	}
	.page-header {
		margin-bottom: 24px;
	}
	.page-title {
		font-size: 1.6875rem;
		font-weight: 600;
		color: var(--heading);
	}
	.page-subtitle {
		color: var(--muted);
		font-size: 0.8125rem;
		margin-top: 6px;
		max-width: 720px;
		line-height: 1.55;
	}
	.error-banner {
		background: rgba(239, 68, 68, 0.08);
		border: 1px solid rgba(239, 68, 68, 0.4);
		color: #fca5a5;
		padding: 10px 14px;
		border-radius: 8px;
		margin-bottom: 16px;
		font-size: 0.8125rem;
	}
	.muted {
		color: var(--muted);
		font-size: 0.875rem;
	}
	.rows {
		display: flex;
		flex-direction: column;
		gap: 10px;
	}
	.row {
		background: var(--panel);
		border: 1px solid var(--edge);
		border-radius: var(--radius);
		padding: 14px 16px;
	}
	.row-header {
		display: flex;
		align-items: center;
		justify-content: space-between;
		gap: 12px;
		margin-bottom: 10px;
	}
	.cam-name {
		font-family:
			'JetBrains Mono', 'SF Mono', Menlo, Consolas, monospace;
		font-size: 0.8125rem;
		color: var(--text);
	}
	.meta {
		display: flex;
		gap: 6px;
		flex-wrap: wrap;
	}
	.chip {
		font-size: 0.6875rem;
		padding: 2px 8px;
		border-radius: 10px;
		background: rgba(156, 163, 175, 0.15);
		color: var(--muted);
	}
	.chip-warn {
		background: rgba(251, 191, 36, 0.15);
		color: var(--amber);
	}
	.chip-soft {
		font-size: 0.6875rem;
		color: var(--muted);
	}
	.row-controls {
		display: grid;
		grid-template-columns: minmax(0,1.2fr) minmax(0,1.5fr) auto;
		gap: 8px;
	}
	.row-controls input {
		background: var(--canvas);
		border: 1px solid var(--edge);
		color: var(--text);
		padding: 8px 10px;
		border-radius: 8px;
		font-size: 0.8125rem;
	}
	.row-controls input:focus {
		outline: none;
		border-color: var(--primary);
	}
	.row-controls button {
		background: var(--primary);
		color: white;
		border: 0;
		padding: 0 16px;
		border-radius: 8px;
		font-size: 0.8125rem;
		font-weight: 500;
		cursor: pointer;
		min-width: 88px;
	}
	.row-controls button:disabled {
		background: var(--edge);
		color: var(--muted);
		cursor: not-allowed;
	}
	.row-header { flex-wrap: wrap; overflow-wrap: anywhere; }
	.row-controls > * { min-height: 42px; }
	@media(max-width: 650px) { .row-controls { grid-template-columns: minmax(0,1fr); } }
</style>
