<script>
	// Events: the newest events and the one that is open. The open event and
	// the filters are in the address, so a reload, a link and the Back button
	// all work: /cameras?event=<id>&cam=<camera>&level=<verdict>&quiet=1
	import { onDestroy, untrack } from 'svelte';
	import { goto } from '$app/navigation';
	import { page } from '$app/state';
	import { Film } from '$lib/icons';
	import { href, listed, readEvent, readFilters } from '$lib/cameras/address.js';
	import { close, open, opened, probe, remove } from '$lib/cameras/event.svelte.js';
	import { worker } from '$lib/cameras/worker.svelte.js';
	import EventFilters from './EventFilters.svelte';
	import EventList from './EventList.svelte';
	import EventView from './EventView.svelte';

	const filters = $derived(readFilters(page.url.searchParams));
	const eventId = $derived(readEvent(page.url.searchParams));
	const rows = $derived(listed(worker.events, filters, eventId));

	// The address decides which event is open.
	$effect(() => {
		const id = eventId;
		untrack(() => {
			if (id && id !== opened.id) open(id);
			else if (!id && opened.id) close();
		});
	});
	onDestroy(close);

	// A filter replaces the address, so Back does not walk through filter changes.
	const setFilters = (change) => goto(href(page.url, change), { replaceState: true, noScroll: true, keepFocus: true });

	// Closing returns the focus to the event's row.
	async function closeEvent() {
		const id = eventId;
		await goto(href(page.url, { event: '' }), { noScroll: true });
		document.querySelector(`[data-event="${id}"]`)?.focus();
	}

	async function follow(id) {
		if (await probe(id)) goto(href(page.url, { event: id }), { noScroll: true });
	}

	async function removeEvent(id) {
		if (await remove(id)) goto(href(page.url, { event: '' }), { replaceState: true, noScroll: true });
	}
</script>

{#if eventId}
	<EventView onclose={closeEvent} onfollow={follow} onremove={removeEvent} />
{/if}

<section class="panel" aria-labelledby="events-heading">
	<div class="panel-head">
		<h2 id="events-heading"><Film aria-hidden="true" />Events</h2>
		<EventFilters {filters} {rows} onchange={setFilters} />
	</div>
	<EventList {rows} open={eventId} hrefFor={(id) => href(page.url, { event: id })} />
</section>
