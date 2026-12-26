<script>
	// Settings: which cameras are watched, the household notes, notifications,
	// where recordings are kept, and every camera Home Assistant knows, with
	// its still and location.
	import { tick } from 'svelte';
	import { goto } from '$app/navigation';
	import { page } from '$app/state';
	import { Images } from '$lib/icons';
	import { notes } from '$lib/cameras/notes.svelte.js';
	import { notify } from '$lib/cameras/notify.svelte.js';
	import { worker } from '$lib/cameras/worker.svelte.js';
	import HouseholdNotes from './HouseholdNotes.svelte';
	import Notifications from './Notifications.svelte';
	import Stills from './Stills.svelte';
	import Storage from './Storage.svelte';
	import WatchedCameras from './WatchedCameras.svelte';

	// An address that names a section (#storage, from the share's banner and
	// the header; #stills) is followed once the sections above it have their
	// content: they grow when the worker and the notes answer, and would push
	// it away.
	let followed = '';
	$effect(() => {
		const hash = page.url.hash;
		if (!hash) followed = '';
		if (!hash || hash === followed || !worker.loaded || !(notes.from || notes.phase === 'failed') || !(notify.from || notify.phase === 'failed')) return;
		followed = hash;
		tick().then(() => document.getElementById(decodeURIComponent(hash.slice(1)))?.scrollIntoView({ block: 'start' }));
	});

	// The list asks Home Assistant for every camera, so it is read when asked
	// for. That it is open is in the address, so a reload keeps it open.
	const listed = $derived(page.url.hash === '#stills');
	const toggle = () => goto(listed ? '/cameras/settings' : '/cameras/settings#stills', { replaceState: true, noScroll: true, keepFocus: true });
</script>

<div class="stack">
	<WatchedCameras />
	<HouseholdNotes />
	<Notifications />
	<Storage />
	<section class="panel" id="stills" aria-labelledby="stills-heading">
		<div class="panel-head">
			<h2 id="stills-heading"><Images aria-hidden="true" />Stills and locations</h2>
			<span class="grow"></span>
			<button class="btn sm" aria-expanded={listed} aria-controls="all-cameras" onclick={toggle}>{listed ? 'Hide the cameras' : 'Manage cameras'}</button>
		</div>
		<p class="meta lead">Every camera Home Assistant knows, watched here or not. Choose which may show a still on this dashboard, and set the location that routines use for each. This does not change which cameras are watched.</p>
		{#if listed}<div id="all-cameras" class="all"><Stills /></div>{/if}
	</section>
</div>

<style>
	.stack { display: grid; gap: var(--gap); }
	.stack > :global(*) { min-width: 0; }
	.lead { max-width: 76ch; line-height: 1.5; }
	.all { margin-top: 16px; padding-top: 16px; border-top: 1px solid var(--edge); }
	/* The list's own cards, set into this panel. */
	.all :global(article) { background: var(--canvas); }
</style>
