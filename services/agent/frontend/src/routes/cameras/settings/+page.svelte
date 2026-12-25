<script>
	// Settings: which cameras are watched, the household notes, where
	// recordings are kept, and the Home Assistant stills and locations.
	import { Images } from '$lib/icons';
	import HouseholdNotes from './HouseholdNotes.svelte';
	import Stills from './Stills.svelte';
	import Storage from './Storage.svelte';
	import WatchedCameras from './WatchedCameras.svelte';
</script>

<div class="stack">
	<WatchedCameras />
	<HouseholdNotes />
	<Storage />
	<div class="stills">
		<div class="panel-head">
			<h2><Images aria-hidden="true" />Stills and locations</h2>
		</div>
		<p class="meta">Home Assistant supplies this list of every camera it knows. Choose which stills to share on this dashboard and set locations for routines. This does not change which cameras are watched.</p>
		<Stills />
	</div>
</div>

<style>
	.stack { display: grid; gap: var(--gap); }
	.stack > :global(*) { min-width: 0; }
	.stills .meta { margin-bottom: 14px; max-width: 760px; }
</style>
