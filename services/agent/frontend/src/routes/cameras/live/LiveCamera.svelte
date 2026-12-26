<script>
	// One watched camera on Live: its name, state and sensors, its newest
	// picture and a manual recording. The picture is asked for only while
	// this panel is on screen, the tab is in front and pictures are not
	// paused, and it changes only when the camera has a new one.
	import { onDestroy } from 'svelte';
	import { goto } from '$app/navigation';
	import { Circle, Maximize, Video, VideoOff } from '$lib/icons';
	import Skeleton from '$lib/ui/Skeleton.svelte';
	import StatusPill from '$lib/ui/StatusPill.svelte';
	import { send } from '$lib/cameras/api.js';
	import { ageWords, cameraState, detectorWords, pictureRatio, ruleWords, sensorsOf } from '$lib/cameras/live.js';
	import { follow } from '$lib/cameras/picture.js';
	import { refresh } from '$lib/cameras/worker.svelte.js';
	import { fail, show } from '$lib/ui/toasts.svelte.js';

	let {
		cam,
		now, // the page's clock, one step a second
		since = null, // when the camera's open event started
		answering = true, // the worker answers
		ha = null, // the worker's Home Assistant state
		paused = false,
		hidden = false, // the tab is not in front
		large = false, // this camera alone, enlarged
		whole = false // takes a whole row of the grid
	} = $props();

	const STALE = 5000;

	const status = $derived(cameraState(cam, { since, now, answering }));
	const sensors = $derived(sensorsOf(cam));
	const ratio = $derived(pictureRatio(cam));
	const rules = $derived(ruleWords(cam));
	const detector = $derived(detectorWords(cam, ha));

	// --- The picture ---
	let frame = $state();
	let seen = $state(false);
	const memo = { etag: '', url: '' };
	let shot = $state({ src: '', issue: '', age: 0, heard: 0 });
	const following = $derived(seen && !paused && !hidden);

	$effect(() => {
		if (!frame) return;
		const watcher = new IntersectionObserver((entries) => (seen = entries.at(-1).isIntersecting));
		watcher.observe(frame);
		return () => watcher.disconnect();
	});

	$effect(() => {
		if (!following) return;
		// Nothing is said about the picture's age before this run's first answer.
		shot.heard = 0;
		return follow(cam.id, memo, (told) => {
			if (told.src) shot.src = told.src;
			if (!told.issue) {
				shot.age = told.age ?? 0;
				shot.heard = Date.now();
			}
			shot.issue = told.issue;
		});
	});

	onDestroy(() => {
		if (memo.url) URL.revokeObjectURL(memo.url);
	});

	// Enlarged on a narrow page the picture is wider than the page: start at its middle.
	let pan = $state();
	let centred = false;
	function centre() {
		if (!pan || centred) return;
		centred = true;
		pan.scrollLeft = (pan.scrollWidth - pan.clientWidth) / 2;
	}
	$effect(() => {
		if (!large) centred = false;
	});

	const old = $derived(following && shot.heard ? shot.age + Math.max(0, now - shot.heard) : 0);
	const notice = $derived(
		paused ? 'Paused'
			: shot.issue === 'none' ? 'No picture yet'
			: shot.issue ? 'No new picture: the camera is not answering'
			: old > STALE ? `No new picture for ${ageWords(old)}`
			: ''
	);

	// --- Record now ---
	let asking = $state(false);
	let asked = 0; // when the recording was asked for
	let until = $state(0); // and until when it lasts
	// The page's clock can be a second behind the moment of asking.
	const left = $derived(Math.ceil((until - Math.max(now, asked)) / 1000));

	async function record() {
		asking = true;
		try {
			const told = await send(`record?seconds=15&camera=${encodeURIComponent(cam.id)}`);
			asked = Date.now();
			until = asked + (told?.recording_s ?? 15) * 1000;
			show(`Recording 15 s on ${cam.name}. The event appears under Events.`, { action: { label: 'Open Events', run: () => goto('/cameras') } });
			refresh();
			setTimeout(refresh, 1500);
		} catch (error) {
			fail(`Not recording: ${error.message}`);
		}
		asking = false;
	}

	const enlarge = $derived(`/cameras/live?cam=${encodeURIComponent(cam.id)}`);
</script>

<section class="panel cam" class:large class:whole aria-labelledby="live-{cam.id}" data-camera={cam.id}>
	<div class="panel-head">
		<h2 id="live-{cam.id}"><Video aria-hidden="true" />{cam.name}</h2>
		<StatusPill tone={status.tone}>{status.text}</StatusPill>
		<span class="grow"></span>
		<button class="btn sm" disabled={asking || left > 0} onclick={record}>
			<Circle aria-hidden="true" />{asking ? 'Starting…' : left > 0 ? `Recording… ${left} s` : 'Record 15 s now'}
		</button>
	</div>
	{#if sensors.length}
		<ul class="sensors" aria-label={`Sensors of ${cam.name}`}>
			{#each sensors as sensor (sensor.kind)}
				<li title={`${sensor.entity}${sensor.kind === 'motion' ? ' · keeps an event open, does not open one' : ''}`}>
					<StatusPill tone={sensor.on ? 'live' : sensor.away ? 'warn' : ''}>{sensor.text}</StatusPill>
				</li>
			{/each}
		</ul>
	{/if}
	<!-- A press on the picture enlarges it; the link in its corner does the same for the keyboard. -->
	<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
	<div class="shot" bind:this={frame} style:--ratio={ratio} onclick={large ? undefined : (e) => { if (!e.target.closest('a')) goto(enlarge, { keepFocus: true }); }}>
		{#if shot.src}
			{#if large}
				<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
				<div class="pan" bind:this={pan} tabindex="0" role="group" aria-label={`${cam.name}, enlarged. Scroll sideways to look around.`}>
					<img src={shot.src} alt={`Latest picture from ${cam.name}`} class:dim={!!notice && !paused} onload={centre} />
				</div>
			{:else}
				<img src={shot.src} alt={`Latest picture from ${cam.name}`} class:dim={!!notice && !paused} />
			{/if}
		{:else if shot.issue || paused}
			<div class="none"><VideoOff aria-hidden="true" /></div>
		{:else}
			<div class="none" role="status" aria-busy="true" aria-label={`Loading the picture from ${cam.name}`}><Skeleton height="100%" radius="0" /></div>
		{/if}
		{#if notice}<p class="says" role="status">{notice}</p>{/if}
		<!-- Enlarged, the way back is the page's "All cameras" and Esc. -->
		{#if !large}
			<a class="btn icon sm corner" href={enlarge} aria-label={`Enlarge ${cam.name}`} title="Enlarge" data-sveltekit-keepfocus><Maximize aria-hidden="true" /></a>
		{/if}
	</div>
	{#if detector || rules}
		<p class="meta under">
			{#if detector}<span class="warn">{detector}</span>{/if}
			{#if rules && !detector}{rules}.{/if}
		</p>
	{/if}
</section>

<style>
	.cam.whole { grid-column: 1 / -1; }
	.cam .panel-head :global(.btn svg) { color: #ff8a94; fill: currentColor; width: 11px; height: 11px; }
	.cam .panel-head { margin-bottom: 8px; }
	.sensors { list-style: none; display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }
	.sensors li { display: inline-flex; }
	.shot { position: relative; border-radius: 12px; overflow: hidden; background: #04050a; }
	.shot::after { content: ''; position: absolute; inset: 0; border-radius: inherit; box-shadow: inset 0 0 0 1px #ffffff17; pointer-events: none; }
	.cam:not(.large) .shot { aspect-ratio: var(--ratio); cursor: zoom-in; }
	.shot img { display: block; width: 100%; height: 100%; object-fit: cover; }
	.shot img.dim { opacity: .55; }
	.none { display: grid; place-items: center; width: 100%; aspect-ratio: var(--ratio); color: var(--muted); }
	.none :global(svg) { width: 26px; height: 26px; }
	.none :global(.sk) { width: 100%; height: 100%; }
	/* Enlarged: as wide as the page. On a narrow page that is a strip, so there the picture is
	   never lower than 320 px (or half the screen), and what is wider than the page pans sideways. */
	.pan { overflow-x: auto; container-type: inline-size; scrollbar-width: thin; }
	.pan img { width: 100%; height: auto; aspect-ratio: var(--ratio); object-fit: fill; }
	@media (max-width: 820px) {
		.pan img { width: auto; max-width: none; height: max(calc(100cqw / var(--ratio)), min(50dvh, 320px)); }
	}
	.says { position: absolute; left: 10px; bottom: 10px; z-index: 1; max-width: calc(100% - 20px); padding: 4px 10px; border-radius: 8px; font-size: 12.5px; font-weight: 550; color: var(--amber); background: #0c0e16e0; box-shadow: 0 0 0 1px #ffffff1f; }
	.corner { position: absolute; top: 8px; right: 8px; z-index: 1; background: #0c0e16d9; border-color: #ffffff26; color: var(--text); }
	.corner:hover { background: #1d2033; }
	.under { margin-top: 10px; }
</style>
