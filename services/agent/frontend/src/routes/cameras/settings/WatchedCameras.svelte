<script>
	// The cameras the worker watches, with their stream details, and the
	// picker that adds one from Home Assistant.
	import { Cctv, Plus, Trash2 } from '$lib/icons';
	import ConfirmDialog from '$lib/ui/ConfirmDialog.svelte';
	import EmptyState from '$lib/ui/EmptyState.svelte';
	import Skeleton from '$lib/ui/Skeleton.svelte';
	import StatusPill from '$lib/ui/StatusPill.svelte';
	import { get, send } from '$lib/cameras/api.js';
	import { KINDS } from '$lib/cameras/format.js';
	import { cameraState, sensorWords, shapeOf } from '$lib/cameras/live.js';
	import { expectedCameras, refresh, worker } from '$lib/cameras/worker.svelte.js';
	import { fail, show } from '$lib/ui/toasts.svelte.js';

	let offered = $state.raw(null); // Home Assistant cameras, while the picker is open
	let busy = $state(''); // the device or camera being changed
	let removing = $state(null); // the camera whose removal is being confirmed
	let detailed = $state([]); // the cameras whose stream details are shown
	let asking = $state(false); // the Home Assistant list is being read

	const cams = $derived(worker.cameras);

	const size = (found) => (found?.length === 2 ? found.join('×') : 'unknown');
	const detail = (id) => (detailed = detailed.includes(id) ? detailed.filter((other) => other !== id) : [...detailed, id]);
	// What a camera's row says under its name.
	const about = (cam) => [shapeOf(cam).startsWith(cam.model ?? 'Camera') ? '' : cam.model ?? 'Camera', shapeOf(cam), sensorWords(cam), cam.rules?.length ? `${cam.rules.length} line and area ${cam.rules.length === 1 ? 'rule' : 'rules'}` : ''].filter(Boolean).join(' · ');

	async function openPicker() {
		asking = true;
		try {
			offered = await get('cameras/available');
		} catch (error) {
			offered = null;
			fail(`Could not read the camera list from Home Assistant: ${error.message}`);
		}
		asking = false;
	}

	async function add(device) {
		busy = device.device;
		try {
			const added = await send(`cameras?device=${encodeURIComponent(device.device)}`);
			show(`Added ${added.name}. Its person, vehicle and animal sensors now open events.`);
			await Promise.all([refresh(), openPicker()]);
		} catch (error) {
			fail(`${device.name} was not added: ${error.message}`);
		} finally {
			busy = '';
		}
	}

	async function remove(cam) {
		removing = null;
		busy = cam.id;
		try {
			await send(`cameras/${cam.id}`, null, 'DELETE');
			show(`${cam.name} is no longer watched. Its events stay.`);
			await refresh();
			if (offered) await openPicker();
		} catch (error) {
			fail(`${cam.name} was not removed: ${error.message}`);
		} finally {
			busy = '';
		}
	}
</script>

<section class="panel" aria-labelledby="watched-heading">
	<div class="panel-head">
		<h2 id="watched-heading"><Cctv aria-hidden="true" />Watched cameras</h2>
		{#if worker.loaded && cams.length}<span class="tag">{cams.length}</span>{/if}
		<span class="grow"></span>
		{#if offered}
			<button class="btn sm" onclick={() => (offered = null)}>Done</button>
		{:else}
			<button class="btn sm" disabled={asking} onclick={openPicker}><Plus aria-hidden="true" />Add a camera</button>
		{/if}
	</div>
	{#if cams.length}
		<ul class="rowlist" aria-label="Watched cameras">
			{#each cams as cam (cam.id)}
				{@const status = cameraState(cam, { answering: !worker.issue })}
				{@const open = detailed.includes(cam.id)}
				<li class="rowline">
					<span class="sym"><Cctv aria-hidden="true" /></span>
					<span class="what"><strong>{cam.name}</strong><small>{about(cam)}</small></span>
					<span class="end">
						<StatusPill tone={status.tone}>{status.text}</StatusPill>
						<button class="btn sm quiet" aria-expanded={open} aria-controls="streams-{cam.id}" onclick={() => detail(cam.id)}>Details</button>
						<button class="btn sm danger" disabled={!!busy} onclick={() => (removing = cam)}>Remove</button>
					</span>
					{#if open}
						<dl class="under facts" id="streams-{cam.id}">
							<div><dt>Live picture</dt><dd>{size(cam.sub?.size)}{cam.picture === false ? ' · not arriving' : ''}</dd></div>
							<div><dt>Recording</dt><dd>{size(cam.main?.size)}</dd></div>
							<div><dt>Held in memory</dt><dd>{cam.main?.ring?.seconds ?? 0} s ({cam.main?.ring?.mib ?? 0} MiB)</dd></div>
							<div><dt>Events since the worker started</dt><dd>{cam.counts?.events ?? 0}</dd></div>
							<div><dt>Reconnects</dt><dd>{cam.counts?.restarts ?? 0}</dd></div>
							{#if typeof cam.errors?.at(-1) === 'string'}<div><dt>Last problem</dt><dd>{cam.errors.at(-1)}</dd></div>{/if}
						</dl>
					{/if}
				</li>
			{/each}
		</ul>
		<p class="meta foot">Removing a camera keeps its events. Stream sizes, seconds held in memory and reconnect counts are under Details.</p>
	{:else if worker.loaded}
		<EmptyState
			icon={Cctv} title="No camera yet"
			text="Save the camera login with scripts/cam on the host, then add a camera from Home Assistant."
			action={offered ? '' : 'Add a camera'} onaction={openPicker}
		/>
	{:else if !worker.issue}
		<!-- As tall as the rows it stands for, so the panels below stay where they are. -->
		<div role="status" aria-busy="true" aria-label="Loading the cameras" class="wait">
			{#each { length: expectedCameras() } as _}<span class="sk-row"><Skeleton width="55%" /><Skeleton width="70%" height="12px" /></span>{/each}
			<Skeleton width="40%" height="12px" />
		</div>
	{/if}
	{#if offered}
		<h3 id="offered-heading">Cameras in Home Assistant</h3>
		<p class="meta">An added camera brings its own person, vehicle, animal and motion sensors. All cameras use the login saved by <code>scripts/cam</code>.</p>
		<ul class="rowlist" aria-label="Cameras in Home Assistant">
			{#each offered as device (device.device)}
				<li class="rowline">
					<span class="sym" class:off={!device.usable && !device.added}><Cctv aria-hidden="true" /></span>
					<span class="what"><strong>{device.name}</strong>
						<small>
							{device.model ?? 'Camera'} ·
							{#if device.usable}sensors: {KINDS.filter((k) => device.sensors[k]).join(', ')}{device.extra.length ? ` and ${device.extra.length} line or area rules` : ''}{:else}cannot be watched: {device.reason}{/if}
						</small>
					</span>
					<span class="end">
						{#if device.added}
							<StatusPill tone="ok">Watching</StatusPill>
						{:else if device.usable}
							<button class="btn sm" disabled={!!busy} onclick={() => add(device)}>{busy === device.device ? 'Checking its streams…' : 'Add'}</button>
						{/if}
					</span>
				</li>
			{/each}
		</ul>
		{#if !offered.length}<p class="meta">Home Assistant lists no cameras.</p>{/if}
	{/if}
</section>

{#if removing}
	<ConfirmDialog
		icon={Trash2} title={`Stop watching ${removing.name}?`}
		text="Its sensors no longer open events. Its saved events stay, and the camera can be added again."
		confirm="Remove camera" onconfirm={() => remove(removing)} oncancel={() => (removing = null)}
	/>
{/if}

<style>
	.facts { display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 8px 18px; padding: 10px 12px; margin: 2px 0 4px 50px; border-radius: var(--radius-control); background: var(--canvas); font-size: 12.5px; }
	.facts div { display: grid; gap: 1px; min-width: 0; }
	.facts dt { color: var(--muted); }
	.facts dd { color: var(--text); font-variant-numeric: tabular-nums; }
	.sym.off { opacity: .45; }
	h3 { font-size: 14px; font-weight: 630; margin: 18px 0 4px; color: var(--heading); }
	.foot { margin-top: 10px; max-width: 86ch; }
	.wait { display: grid; gap: 7px; }
	.sk-row { display: grid; align-content: center; gap: 8px; height: 60px; }
	@media (max-width: 640px) { .sk-row { height: 131px; } }
	code { font-size: 12.5px; }
	@media (max-width: 640px) { .facts { margin-left: 0; } }
</style>
