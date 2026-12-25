<script>
	// The newest events as cards, or the reason there are none to show.
	import EventRow from './EventRow.svelte';
	import { worker } from '$lib/cameras/worker.svelte.js';

	let {
		rows, // { matching, empty, shown } from address.js listed()
		open = '', // the open event's id
		hrefFor // (id) => the address that opens it
	} = $props();
</script>

{#if !worker.loaded}
	{#if !worker.issue}<p class="meta" role="status">Loading…</p>{/if}
{:else if !worker.events.length}
	<p class="meta">No events yet. Walk past the camera or use “Record 15 s now” under Live.</p>
{:else if !rows.matching.length}
	<p class="meta">No event matches this filter.</p>
{:else if !rows.shown.length}
	<p class="meta">Every recent event had nothing moving in its Clear analysis. Untick the filter to see them.</p>
{/if}
<div class="grid">
	{#each rows.shown as event (event.id)}
		<EventRow {event} href={hrefFor(event.id)} open={open === event.id} />
	{/each}
</div>

<style>
	.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(240px, 100%), 1fr)); gap: 12px; margin-top: 10px; }
</style>
