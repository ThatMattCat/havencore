<script>
	// The Cameras pages: one header with the worker's state and the four
	// views, each a route of its own. The views share one poll of the worker.
	import { onMount } from 'svelte';
	import { page } from '$app/state';
	import { Film, Shapes, SlidersHorizontal, Video } from '$lib/icons';
	import Banner from '$lib/ui/Banner.svelte';
	import { refresh, watch, worker } from '$lib/cameras/worker.svelte.js';

	let { children } = $props();

	const views = [
		{ href: '/cameras', label: 'Events', icon: Film },
		{ href: '/cameras/live', label: 'Live', icon: Video },
		{ href: '/cameras/zones', label: 'Zones', icon: Shapes },
		{ href: '/cameras/settings', label: 'Settings', icon: SlidersHorizontal }
	];

	onMount(watch);

	const cams = $derived(worker.cameras);
	const recording = $derived(cams.filter((c) => c.event));
	const archive = $derived(worker.health?.archive);
</script>

<div class="ui cameras">
	<header class="top">
		<h1>Cameras</h1>
		<p class="status" role="status">
			{#if worker.loaded}
				<span class="say"><i class="dot ok"></i>{cams.length} {cams.length === 1 ? 'camera' : 'cameras'} watching</span>
				{#each recording as cam (cam.id)}
					<a class="say live" href="/cameras/live?cam={cam.id}"><i class="dot"></i>{cam.name} is recording</a>
				{/each}
				{#if archive?.enabled && !archive.available}
					<a class="say away" href="/cameras/settings#storage"><i class="dot"></i>Share unavailable</a>
				{/if}
			{:else if !worker.issue}
				<span class="say">Loading…</span>
			{/if}
		</p>
		<nav class="sub-nav" aria-label="Camera views">
			{#each views as view (view.href)}
				{@const here = page.url.pathname === view.href}
				<a href={view.href} class:active={here} aria-current={here ? 'page' : undefined}><view.icon size={16} aria-hidden="true" />{view.label}</a>
			{/each}
		</nav>
	</header>

	{#if worker.issue}
		<Banner
			title="The camera worker is not answering."
			text={worker.loaded ? 'Recording may have stopped. Events already stored are safe. What is shown here may be out of date.' : 'Recording may have stopped. Events already stored are safe.'}
			action="Try now" onaction={refresh}
		/>
	{/if}

	{@render children()}
</div>

<style>
	.cameras { overflow-wrap: anywhere; }
	.top { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 22px; margin-bottom: 18px; }
	h1 { font-size: 27px; font-weight: 650; color: var(--heading); }
	.status { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 18px; font-size: 13px; color: var(--secondary); min-height: 20px; }
	.say { display: inline-flex; align-items: center; gap: 8px; }
	a.say { min-height: 30px; }
	a.say:hover { text-decoration: underline; }
	.say.live { color: #ff8a94; }
	.say.away { color: var(--amber); }
	.dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; flex: none; }
	.dot.ok { background: var(--mint); }
	.sub-nav { margin-left: auto; }
	.sub-nav a { display: inline-flex; align-items: center; justify-content: center; gap: 7px; min-height: 36px; font-size: 13px; font-weight: 580; }
	@media (max-width: 640px) {
		h1 { font-size: 22px; }
		.sub-nav { width: 100%; display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); margin-left: 0; }
		.sub-nav a { min-height: 44px; padding-inline: 4px; }
		a.say { min-height: 44px; }
	}
	@media (max-width: 360px) {
		.sub-nav a :global(svg) { display: none; }
	}
</style>
