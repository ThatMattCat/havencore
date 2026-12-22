<script>
	import { detectionSnapshotUrl } from '$lib/api';
	import ImageLightbox from './ImageLightbox.svelte';

	let { event, large = false, onready, onmissing } = $props();
	let src = $derived(detectionSnapshotUrl(event.id));
	let ready = $state(false);
	let missing = $state(false);
	let open = $state(false);

	function unavailable() {
		missing = true;
		open = false;
		onmissing();
	}
</script>

{#if event.snapshot_available === false || missing}
	<span class="thumb missing" class:large>Photo unavailable</span>
{:else}
	<button type="button" class="thumb" class:large disabled={!ready}
		onclick={() => (open = true)} aria-label="Enlarge photo from {event.camera}">
		<img src={event.thumb_jpeg ? 'data:image/jpeg;base64,' + event.thumb_jpeg : src}
			class:crop={!!event.thumb_jpeg} alt={event.thumb_jpeg ? 'Best face crop' : ''} loading="lazy" onerror={unavailable}
			onload={() => { ready = true; onready?.(); }} />
	</button>
{/if}

{#if open}
	<ImageLightbox {src} alt="Full snapshot" onclose={() => (open = false)} onerror={unavailable} />
{/if}

<style>
	.thumb {
		flex-shrink: 0;
		align-self: center;
		width: 120px;
		aspect-ratio: 4 / 3;
		background: var(--canvas);
		border-radius: 6px;
		overflow: hidden;
	}
	.large { width: 180px; }
	button:enabled { cursor: zoom-in; }
	img { width: 100%; height: 100%; object-fit: cover; display: block; }
	img.crop { object-fit: contain; }
	.missing {
		display: grid;
		place-items: center;
		color: var(--muted);
		font-size: 0.8125rem;
		text-align: center;
		padding: 8px;
	}
	@media(max-width: 630px) {
		.thumb { width: 28%; }
		.large { width: min(100%, 260px); }
		.missing {
			width: min(100%, 10rem);
			aspect-ratio: auto;
			font-size: 0.6875rem;
			overflow-wrap: anywhere;
			padding: 4px;
		}
	}
</style>
