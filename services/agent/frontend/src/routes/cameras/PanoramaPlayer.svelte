<script>
	// An event's video with the analysis drawn over it: boxes, paths, the
	// camera's zones and the live detector's boxes. The overlay is drawn when
	// the video's time, its size, a switch or the event changes, and on every
	// frame only while the video plays.
	import { onDestroy } from 'svelte';
	import { media } from '$lib/cameras/api.js';
	import { drawOverlay } from '$lib/cameras/overlay.js';

	let {
		event,
		subjects, // the subjects to draw (still and ignored ones only when switched on)
		zones = null, // the camera's shapes, or null when it has none
		ignored = 0, // how many subjects stay in an ignore area
		showStill = $bindable(false),
		showIgnored = $bindable(false)
	} = $props();

	let showBoxes = $state(true);
	let showPaths = $state(true);
	let showZones = $state(true);
	let showLive = $state(false);
	let video = $state();
	let canvas = $state();
	let frame = 0;

	const samples = $derived(event.fluent?.samples ?? []);
	const offset = $derived(event.video?.offset_ms ?? 0);

	/** Move the video to a moment of the analysis (its milliseconds). */
	export function seek(t) {
		if (video && Number.isFinite(t)) video.currentTime = Math.max(0, (t - offset) / 1000);
	}

	function paint() {
		if (!canvas || !video) return;
		const w = video.clientWidth, h = video.clientHeight;
		const density = window.devicePixelRatio || 1;
		if (canvas.width !== Math.round(w * density) || canvas.height !== Math.round(h * density)) {
			canvas.width = Math.round(w * density);
			canvas.height = Math.round(h * density);
		}
		const ctx = canvas.getContext('2d');
		ctx.setTransform(density, 0, 0, density, 0, 0);
		drawOverlay(ctx, w, h, video.currentTime * 1000 + offset, {
			subjects, zones, samples,
			show: { boxes: showBoxes, paths: showPaths, zones: showZones, live: showLive }
		});
	}

	function loop() {
		paint();
		frame = video && !video.paused && !video.ended ? requestAnimationFrame(loop) : 0;
	}

	// Draw once now, and keep drawing while the video plays.
	function draw() {
		if (!frame) frame = requestAnimationFrame(loop);
	}

	$effect(() => {
		// Everything the picture depends on, apart from the video's own time.
		void [event, subjects, zones, showBoxes, showPaths, showZones, showLive];
		draw();
	});

	$effect(() => {
		if (!video) return;
		const sized = new ResizeObserver(draw);
		sized.observe(video);
		return () => sized.disconnect();
	});

	onDestroy(() => cancelAnimationFrame(frame));
</script>

<div class="stage">
	<!-- svelte-ignore a11y_media_has_caption -->
	<video
		bind:this={video} src={media.video(event.id)} controls playsinline preload="metadata"
		onplay={draw} onpause={draw} onseeking={draw} onseeked={draw} ontimeupdate={draw} onloadeddata={draw}
	></video>
	<canvas bind:this={canvas}></canvas>
</div>
<div class="toggles">
	<label class="check"><input type="checkbox" bind:checked={showBoxes} /> Clear boxes</label>
	<label class="check"><input type="checkbox" bind:checked={showPaths} /> Paths (dotted where a person was not seen)</label>
	{#if samples.length}<label class="check"><input type="checkbox" bind:checked={showLive} /> Fluent boxes</label>{/if}
	<label class="check"><input type="checkbox" bind:checked={showStill} /> Parked / still objects</label>
	{#if zones}<label class="check"><input type="checkbox" bind:checked={showZones} /> Zones</label>{/if}
	{#if ignored}<label class="check"><input type="checkbox" bind:checked={showIgnored} /> In an ignore area ({ignored})</label>{/if}
	<a class="btn sm quiet" href={media.original(event.id)} download>Original Clear file</a>
</div>

<style>
	.stage { position: relative; line-height: 0; }
	.stage video { width: 100%; border-radius: var(--radius-control); background: #000; }
	.stage canvas { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
	.toggles { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 14px; margin: 10px 0; }
</style>
