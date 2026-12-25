<script>
	// The cameras the worker watches, with their stream details, and the
	// picker that adds one from Home Assistant.
	import { Cctv, Plus, Trash2 } from '$lib/icons';
	import ConfirmDialog from '$lib/ui/ConfirmDialog.svelte';
	import StatusPill from '$lib/ui/StatusPill.svelte';
	import { get, send } from '$lib/cameras/api.js';
	import { KINDS } from '$lib/cameras/format.js';
	import { refresh, worker } from '$lib/cameras/worker.svelte.js';
	import { fail, show } from '$lib/ui/toasts.svelte.js';

	let offered = $state.raw(null); // Home Assistant cameras, while the picker is open
	let busy = $state(''); // the device or camera being changed
	let removing = $state(null); // the camera whose removal is being confirmed

	const cams = $derived(worker.cameras);

	async function openPicker() {
		try {
			offered = await get('cameras/available');
		} catch {
			offered = [];
			fail('Could not read the camera list from Home Assistant.');
		}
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
		{#if worker.loaded}<span class="meta">{cams.length} watched</span>{/if}
		<span class="grow"></span>
		{#if offered}
			<button class="btn sm" onclick={() => (offered = null)}>Done</button>
		{:else}
			<button class="btn sm" onclick={openPicker}><Plus aria-hidden="true" />Add a camera</button>
		{/if}
	</div>
	{#if cams.length}
		<ul class="list" aria-label="Watched cameras">
			{#each cams as cam (cam.id)}
				<li>
					<span class="name"><strong>{cam.name}</strong>
						<span class="meta">
							{cam.model ?? 'Camera'} · {KINDS.filter((k) => cam.sensors?.[k]).join(', ') || 'no'} sensors{cam.rules?.length ? ` · ${cam.rules.length} line and area rules` : ''}
						</span>
					</span>
					<StatusPill tone={cam.event ? 'live' : cam.healthy ? 'ok' : 'bad'}>{cam.event ? 'Recording' : cam.healthy ? 'Connected' : 'Not connected'}</StatusPill>
					<button class="btn sm danger" disabled={!!busy} onclick={() => (removing = cam)}>Remove</button>
					<details>
						<summary>Details</summary>
						<p class="meta">
							Live picture {cam.sub?.size?.join('×') ?? '—'} · recording {cam.main?.size?.join('×') ?? '—'} ·
							{cam.main?.ring?.seconds ?? 0} s held in memory ({cam.main?.ring?.mib ?? 0} MiB) ·
							{cam.counts?.events ?? 0} events since start · {cam.counts?.restarts ?? 0} reconnects
						</p>
					</details>
				</li>
			{/each}
		</ul>
	{:else if worker.loaded}
		<p class="meta">No camera yet. Save the camera login with <code>scripts/cam</code> on the host, then add a camera.</p>
	{:else if !worker.issue}
		<p class="meta" role="status">Loading…</p>
	{/if}
	{#if offered}
		<h3>Cameras in Home Assistant</h3>
		<p class="meta">An added camera brings its own person, vehicle, animal and motion sensors. All cameras use the login saved by <code>scripts/cam</code>.</p>
		<ul class="list" aria-label="Cameras in Home Assistant">
			{#each offered as device (device.device)}
				<li>
					<span class="name"><strong>{device.name}</strong>
						<span class="meta">
							{device.model ?? 'Camera'} ·
							{#if device.usable}sensors: {KINDS.filter((k) => device.sensors[k]).join(', ')}{device.extra.length ? ` and ${device.extra.length} line or area rules` : ''}{:else}{device.reason}{/if}
						</span>
					</span>
					{#if device.added}
						<StatusPill tone="ok">Watching</StatusPill>
					{:else if device.usable}
						<button class="btn sm" disabled={!!busy} onclick={() => add(device)}>{busy === device.device ? 'Checking its streams…' : 'Add'}</button>
					{/if}
				</li>
			{/each}
		</ul>
		{#if !offered.length}<p class="meta">Home Assistant lists no cameras.</p>{/if}
	{/if}
	<p class="meta foot">Removing a camera keeps its events.</p>
</section>

{#if removing}
	<ConfirmDialog
		icon={Trash2} title={`Stop watching ${removing.name}?`}
		text="Its sensors no longer open events. Its saved events stay, and the camera can be added again."
		confirm="Remove camera" onconfirm={() => remove(removing)} oncancel={() => (removing = null)}
	/>
{/if}

<style>
	.list { list-style: none; display: grid; }
	.list li { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; padding: 10px 0; border-bottom: 1px solid var(--edge); }
	.name { display: grid; gap: 2px; margin-right: auto; min-width: min(100%, 200px); flex: 1; font-size: 14px; }
	details { flex-basis: 100%; }
	summary { display: inline-flex; align-items: center; min-height: 30px; font-size: 13px; font-weight: 550; color: var(--accent); cursor: pointer; }
	h3 { font-size: 14px; font-weight: 630; margin: 16px 0 4px; }
	.foot { margin-top: 10px; }
	code { font-size: 12.5px; }
	@media (max-width: 640px) { summary { min-height: 44px; } }
</style>
