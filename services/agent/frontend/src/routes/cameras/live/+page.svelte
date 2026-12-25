<script>
	// Live: every watched camera with its newest picture, its state and
	// sensors, and a manual recording. /cameras/live shows them all;
	// /cameras/live?cam=<camera> shows one, enlarged.
	import { onMount, tick } from 'svelte';
	import { goto } from '$app/navigation';
	import { page } from '$app/state';
	import { ArrowLeft, Video } from '$lib/icons';
	import Banner from '$lib/ui/Banner.svelte';
	import EmptyState from '$lib/ui/EmptyState.svelte';
	import Skeleton from '$lib/ui/Skeleton.svelte';
	import StatusPill from '$lib/ui/StatusPill.svelte';
	import { wholeRows } from '$lib/cameras/live.js';
	import { shell } from '$lib/cameras/shell.svelte.js';
	import { typing } from '$lib/cameras/shortcuts.js';
	import { worker } from '$lib/cameras/worker.svelte.js';
	import LiveCamera from './LiveCamera.svelte';

	let now = $state(Date.now());
	let paused = $state(false);
	let hidden = $state(false);

	const health = $derived(worker.health);
	const cams = $derived(worker.cameras);
	const one = $derived(cams.find((c) => c.id === page.url.searchParams.get('cam')) ?? null);
	const shown = $derived(one ? [one] : cams);
	const whole = $derived(wholeRows(cams));
	const ha = $derived(health?.home_assistant);
	const away = $derived(!!ha?.configured && !ha.connected);

	// When a camera's open event started, for "Recording · 0:37".
	const since = (cam) => {
		const started = cam.event && (cam.event_started_at ?? worker.events.find((event) => event.id === cam.event)?.started_at);
		return started ? Date.parse(started) : null;
	};

	const seen = () => (hidden = document.hidden);
	onMount(() => {
		seen();
		const timer = setInterval(() => { if (!document.hidden) now = Date.now(); }, 1000);
		return () => clearInterval(timer);
	});

	// The focus follows: onto the way back when a camera is enlarged, and
	// back onto that camera's "Enlarge" when the grid returns.
	let root = $state();
	let was; // the camera that was enlarged; undefined before the first look
	$effect(() => {
		const id = one?.id ?? '';
		if (was !== undefined && id !== was) {
			const from = was;
			tick().then(() => (id ? root?.querySelector('.bar a') : root?.querySelector(`[data-camera="${CSS.escape(from)}"] .corner`))?.focus({ preventScroll: !id }));
		}
		if (cams.length) was = id;
	});

	// Esc leaves the enlarged camera, as it leaves the open event on Events.
	function keys(event) {
		if (event.key !== 'Escape' || !one || event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey || typing(event)) return;
		event.preventDefault();
		goto('/cameras/live', { keepFocus: true });
	}
</script>

<svelte:document onvisibilitychange={seen} />
<svelte:window onkeydown={keys} />

<div class="live" bind:this={root}>
	{#if away}
		<Banner
			title="Home Assistant is unreachable."
			text={ha.fallback
				? 'The cameras\' sensors cannot be read, so the live detector is opening events meanwhile.'
				: `The cameras' sensors cannot be read. No events open until it returns, or until the live detector takes over after ${Math.max(1, Math.round((ha.fallback_after_s ?? 300) / 60))} minutes.`}
		/>
	{/if}
	{#if cams.length}
		<div class="bar">
			{#if one}
				<a class="btn sm" href="/cameras/live"><ArrowLeft aria-hidden="true" />All cameras</a>
			{/if}
			{#if health?.analysing}<StatusPill tone="busy">Analysing an event{health.queued ? ` · ${health.queued} waiting` : ''}</StatusPill>{/if}
			<span class="grow"></span>
			<button class="btn sm" aria-pressed={paused} onclick={() => (paused = !paused)}>Pause pictures</button>
		</div>
		<div class="grid" class:two={shell.wide && !one}>
			{#each shown as cam (cam.id)}
				<LiveCamera
					{cam} {now} {ha} {paused} {hidden} since={since(cam)} answering={!worker.issue}
					large={!!one} whole={!!one || whole.has(cam.id)}
				/>
			{/each}
		</div>
		<p class="meta foot">
			A new picture about every second, only while a camera is on screen and this tab is in front.
			The person, vehicle and animal sensors open events; motion and the line and area rules only keep one open.
			Events close after {(health?.quiet_ms ?? 15000) / 1000} s of quiet.
			Stream sizes, memory and reconnects are in <a href="/cameras/settings">Settings</a>.
		</p>
	{:else if worker.loaded}
		<section class="panel">
			<EmptyState
				icon={Video} title="No camera yet"
				text="Save the camera login with scripts/cam on the host, then add a camera in Settings."
				action="Open Settings" href="/cameras/settings" primary
			/>
		</section>
	{:else if !worker.issue}
		<section class="panel" aria-busy="true" aria-label="Loading the cameras">
			<Skeleton width="180px" height="20px" />
			<div class="wait"><Skeleton height="100%" radius="12px" /></div>
		</section>
	{/if}
</div>

<style>
	.live { display: grid; gap: var(--gap); }
	.live > :global(*) { min-width: 0; }
	.bar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 10px; min-height: 30px; }
	.bar .grow { flex: 1; }
	.grid { display: grid; gap: var(--gap); grid-template-columns: minmax(0, 1fr); }
	.grid.two { grid-template-columns: repeat(2, minmax(0, 1fr)); }
	.foot { max-width: 86ch; line-height: 1.5; }
	.foot a { color: var(--accent); }
	.wait { aspect-ratio: 32 / 9; margin-top: 14px; }
	.wait :global(.sk) { height: 100%; }
</style>
