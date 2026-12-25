<script>
	// Live: the newest picture of one watched camera, its sensors, and a
	// manual recording. /cameras/live?cam=<camera>
	import { onMount } from 'svelte';
	import { goto } from '$app/navigation';
	import { page } from '$app/state';
	import { Video } from '$lib/icons';
	import StatusPill from '$lib/ui/StatusPill.svelte';
	import { media, send } from '$lib/cameras/api.js';
	import { KINDS } from '$lib/cameras/format.js';
	import { refresh, worker } from '$lib/cameras/worker.svelte.js';
	import { fail, show } from '$lib/ui/toasts.svelte.js';

	let tick = $state(Date.now());
	let showLive = $state(true);
	let busy = $state(false);

	const health = $derived(worker.health);
	const cams = $derived(worker.cameras);
	const cam = $derived(cams.find((c) => c.id === page.url.searchParams.get('cam')) ?? cams[0] ?? null);
	const ha = $derived(health?.home_assistant);

	const choose = (id) => goto(`/cameras/live?cam=${encodeURIComponent(id)}`, { replaceState: true, noScroll: true, keepFocus: true });

	async function record() {
		busy = true;
		try {
			await send(`record?seconds=15&camera=${encodeURIComponent(cam?.id ?? '')}`);
			show(`Recording 15 s on ${cam.name}. The event appears under Events.`);
		} catch (error) {
			fail(`Not recording: ${error.message}`);
		}
		setTimeout(() => { busy = false; refresh(); }, 1500);
	}

	// A new picture every second, only while this view is in front.
	onMount(() => {
		const timer = setInterval(() => { if (showLive && !document.hidden) tick = Date.now(); }, 1000);
		return () => clearInterval(timer);
	});
</script>

<section class="panel" aria-labelledby="live-heading">
	<div class="panel-head">
		<h2 id="live-heading"><Video aria-hidden="true" />Live</h2>
		{#each cams as row (row.id)}
			<button class="btn sm" aria-pressed={cam?.id === row.id} onclick={() => choose(row.id)}>
				{row.name}{row.event ? ' · recording' : ''}
			</button>
		{/each}
		{#if cam}
			<StatusPill tone={cam.healthy ? 'ok' : 'bad'}>{cam.healthy ? 'Connected' : 'Not connected'}</StatusPill>
			{#if cam.event}<StatusPill tone="live">Recording</StatusPill>{/if}
		{/if}
		{#if health?.analysing}<StatusPill tone="busy">Analysing{health.queued ? ` · ${health.queued} waiting` : ''}</StatusPill>{/if}
		<span class="grow"></span>
		<label class="check"><input type="checkbox" bind:checked={showLive} /> Live view</label>
		<button class="btn sm" disabled={busy || !cam} onclick={record}>Record 15 s now</button>
	</div>
	{#if showLive && cam}
		<img class="live" src={media.live(cam.id, tick)} alt={`Latest picture from ${cam.name}`} />
	{/if}
	{#if cam}
		<p class="meta sensors">
			{#if cam.trigger === 'fluent'}
				<span class="warn">The live detector is opening events{ha?.connected ? ' because this camera has no person, vehicle or animal sensor' : ', because Home Assistant has been unreachable for over ' + Math.round((ha?.fallback_after_s ?? 300) / 60) + ' minutes'}.</span>
			{:else}
				Events open on this camera's own sensors:
				{#each KINDS.filter((k) => cam.sensors[k]) as kind (kind)}
					{@const on = cam.sensors[kind].state === 'on'}
					<span title={cam.sensors[kind].entity}><StatusPill tone={on ? 'live' : ''}>{kind}{on ? ' on' : ''}{kind === 'motion' ? ' (extends only)' : ''}</StatusPill></span>
				{/each}
				{#if cam.rules.length}· {cam.rules.filter((r) => r.state === 'on').length} of {cam.rules.length} line and area rules on (extend only){/if}
				{#if ha && !ha.connected}<span class="warn"> · Home Assistant is unreachable ({ha.down_s} s). No events open until it returns or the live detector takes over.</span>{/if}
			{/if}
		</p>
		<p class="meta">
			Events close after {(health.quiet_ms ?? 15000) / 1000} s of quiet. Stream sizes, memory and reconnects are under
			<a href="/cameras/settings">Settings</a>.
		</p>
	{:else if worker.loaded}
		<p class="meta">No camera yet. Save the camera login with <code>scripts/cam</code> on the host, then add a camera under <a href="/cameras/settings">Settings</a>.</p>
	{:else if !worker.issue}
		<p class="meta" role="status">Loading…</p>
	{/if}
</section>

<style>
	.live { width: 100%; border-radius: var(--radius-control); display: block; margin-bottom: 10px; background: #000; }
	.sensors { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin-bottom: 6px; }
	a { color: var(--accent); }
	code { font-size: 12.5px; }
</style>
