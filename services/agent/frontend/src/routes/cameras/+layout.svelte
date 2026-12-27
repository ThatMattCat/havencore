<script>
	// The Cameras pages: one header with the worker's state and the five
	// views, each a route of its own. The views share one poll of the worker.
	import { onMount, untrack } from 'svelte';
	import { page } from '$app/state';
	import { AudioLines, Film, Shapes, SlidersHorizontal, Video } from '$lib/icons';
	import Banner from '$lib/ui/Banner.svelte';
	import { followJob } from '$lib/cameras/judging.svelte.js';
	import { shell } from '$lib/cameras/shell.svelte.js';
	import { adopt, work } from '$lib/cameras/work.svelte.js';
	import { refresh, watch, worker } from '$lib/cameras/worker.svelte.js';

	let { children } = $props();

	const views = [
		{ href: '/cameras', label: 'Events', icon: Film },
		{ href: '/cameras/live', label: 'Live', icon: Video },
		{ href: '/cameras/zones', label: 'Zones', icon: Shapes },
		{ href: '/cameras/settings', label: 'Settings', icon: SlidersHorizontal },
		{ href: '/cameras/audio-test', label: 'Audio Test', icon: AudioLines }
	];

	onMount(watch);

	// Wide enough for the list and the open event side by side. The page's
	// own width decides, not the screen's: the sidebar can be folded away.
	const TWO_PANES = 1000;
	let width = $state(0);
	$effect(() => {
		shell.wide = width >= TWO_PANES;
	});
	const onEvents = $derived(page.url.pathname === '/cameras');

	const cams = $derived(worker.cameras);
	const recording = $derived(cams.filter((c) => c.event));
	const archive = $derived(worker.health?.archive);

	// Judging stored events again is followed from every view.
	$effect(() => {
		const job = worker.health?.verdict?.job;
		untrack(() => followJob(job));
	});

	// So is a job over many events (delete, restore, judge again, right). One
	// that this page did not start, or started before a reload, is taken up
	// here: its progress with Stop, then its result.
	$effect(() => {
		const job = worker.health?.jobs?.running;
		if (work.starting) return; // the answer to a start names the job first
		untrack(() => adopt(job));
	});
</script>

<div class="ui cameras" class:wide={shell.wide} class:fill={shell.wide && onEvents} class:solo={shell.solo} bind:clientWidth={width}>
	<header class="top">
		<h1>Cameras</h1>
		<p class="status" role="status">
			{#if worker.loaded}
				<span class="say watching"><i class="dot ok"></i>{cams.length} {cams.length === 1 ? 'camera' : 'cameras'} watching</span>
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
				<a href={view.href} class:active={here} aria-current={here ? 'page' : undefined}>
					<view.icon size={16} aria-hidden="true" /><span>{view.label}</span>
					{#if view.href === '/cameras' && worker.loaded}<b aria-hidden="true">{worker.total.toLocaleString('en')}</b>{/if}
				</a>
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
	/* Events on a wide page: the page is as tall as the screen, and its two panes scroll. */
	.cameras.fill { height: 100%; min-height: 520px; display: flex; flex-direction: column; }
	/* One pane with an event open: the event has the screen. */
	/* The page keeps its heading for a screen reader; it is only out of sight. */
	.cameras.solo .top > :not(h1), .cameras.solo > :global(.banner) { display: none; }
	.cameras.solo .top { margin: 0; }
	.cameras.solo h1 { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
	.sub-nav a b { font-size: 11px; line-height: 14px; font-weight: 600; padding: 1px 7px; border-radius: 10px; background: var(--well); color: #c7c7e3; font-variant-numeric: tabular-nums; }
	.sub-nav a[aria-current] b { background: var(--well-on); color: #d6c7ff; }
	.top { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 22px; margin-bottom: 18px; }
	h1 { font-size: 27px; font-weight: 650; color: var(--heading); }
	/* As tall as a line with a link in it, so "is recording" arriving moves nothing. */
	.status { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 18px; font-size: 13px; color: var(--secondary); min-height: 30px; }
	.say { display: inline-flex; align-items: center; gap: 8px; }
	a.say { min-height: 30px; }
	a.say:hover { text-decoration: underline; }
	.say.live { color: #ff8a94; }
	.say.away { color: var(--amber); }
	.dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; flex: none; }
	.dot.ok { background: var(--mint); }
	.sub-nav { margin-left: auto; }
	/* Below two panes the views have a row of their own, five equal parts: beside the title they
	   would drop to the next row whenever the status line grew ("Front is recording"). */
	.cameras:not(.wide) .sub-nav { width: 100%; display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); margin-left: 0; }
	.sub-nav a { display: inline-flex; align-items: center; justify-content: center; gap: 7px; min-height: 36px; font-size: 13px; font-weight: 580; white-space: nowrap; overflow: hidden; }
	@media (hover: none) and (pointer: coarse) {
		.sub-nav a, a.say { min-height: 44px; }
		.status { min-height: 44px; }
	}
	@media (max-width: 640px) {
		h1 { font-size: 22px; }
		/* Five views on a phone: a name of two words takes two lines. */
		.sub-nav a { min-height: 44px; padding-inline: 4px; white-space: normal; line-height: 1.15; }
		.sub-nav a b, .say.watching { display: none; }
		.status, a.say { min-height: 44px; }
	}
	@media (max-width: 560px) {
		.sub-nav a :global(svg) { display: none; }
	}
	@media (max-width: 360px) {
		.sub-nav { gap: 2px; }
		.sub-nav a { font-size: 12px; padding-inline: 2px; }
	}
</style>
