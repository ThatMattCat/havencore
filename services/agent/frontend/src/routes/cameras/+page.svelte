<script>
	// Events: the list and the open event, side by side on a wide screen and
	// one at a time on a narrow one. The open event, the filters and the
	// search are in the address, so a reload, a link and the Back button all
	// work: /cameras?event=<id>&level=notable&has=person&cam=front&look=1&q=parcel
	import { onDestroy, tick, untrack } from 'svelte';
	import { afterNavigate, beforeNavigate, goto } from '$app/navigation';
	import { page } from '$app/state';
	import { ArrowLeft, CloudOff, Film } from '$lib/icons';
	import EmptyState from '$lib/ui/EmptyState.svelte';
	import { href, readEvent, readFilters } from '$lib/cameras/address.js';
	import { close, open, opened, probe, remove } from '$lib/cameras/event.svelte.js';
	import { groupsFor, listed } from '$lib/cameras/list.js';
	import { learn, shell } from '$lib/cameras/shell.svelte.js';
	import { worker } from '$lib/cameras/worker.svelte.js';
	import EventFilters from './EventFilters.svelte';
	import EventList from './EventList.svelte';
	import EventView from './EventView.svelte';

	let search = $state();

	const filters = $derived(readFilters(page.url.searchParams));
	const eventId = $derived(readEvent(page.url.searchParams));
	const groups = $derived(groupsFor(worker.events, worker.cameras, filters.chosen));
	const rows = $derived(listed(worker.events, filters, { open: eventId, groups, nameOf: (id) => worker.nameOf(id) }));
	const archive = $derived(worker.health?.archive);

	// The address decides which event is open.
	$effect(() => {
		const id = eventId;
		untrack(() => {
			if (id && id !== opened.id) open(id);
			else if (!id && opened.id) close();
		});
	});
	onDestroy(close);

	// On a narrow screen an open event has the page to itself.
	$effect(() => {
		shell.solo = !shell.wide && !!eventId;
	});
	onDestroy(() => (shell.solo = false));

	// With one pane, the list is put back where it was when the event closes,
	// by Back or by "Events". The page's own scroller is not the window, so
	// the browser does not do it.
	let root = $state();
	let listTop = null;
	beforeNavigate(() => {
		if (!shell.wide && !eventId) listTop = root?.closest('main')?.scrollTop ?? null;
	});
	afterNavigate(async () => {
		if (shell.wide || eventId || listTop === null) return;
		const top = listTop;
		listTop = null;
		await tick();
		const scroller = root?.closest('main');
		if (scroller) scroller.scrollTop = top;
	});

	// The list learns which events belong to one visit from the reports it opens.
	$effect(() => {
		const detail = opened.detail;
		untrack(() => learn(detail));
	});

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

	// The open event was deleted with others from the list: its pane closes.
	const gone = (ids) => ids.includes(eventId) && goto(href(page.url, { event: '' }), { replaceState: true, noScroll: true, keepFocus: true });

	// The keyboard walks from one open event to the next without filling the history.
	const walkTo = (id) => goto(href(page.url, { event: id }), { replaceState: true, noScroll: true, keepFocus: true });
</script>

<div class="events" class:has-open={!!eventId} bind:this={root}>
	{#if archive?.enabled && !archive.available}
		<div class="ui banner" role="status">
			<CloudOff aria-hidden="true" />
			<span><strong>The recordings share is unavailable.</strong> New events are kept on the local disk and move over when it returns. Older events are listed, but cannot be played or deleted until then.</span>
			<a class="btn sm" href="/cameras/settings#storage">Storage</a>
		</div>
	{/if}
	<EventFilters bind:this={search} {filters} {groups} {rows} onchange={setFilters} />
	<div class="workspace">
		<EventList
			{rows} {filters} open={eventId} hrefFor={(id) => href(page.url, { event: id })}
			onfilter={setFilters} onopen={walkTo} onsearch={() => search?.focus()} ongone={gone}
		/>
		<div class="view" class:idle={!eventId}>
			{#if eventId}
				<a class="back btn quiet sm" href={href(page.url, { event: '' })} onclick={(e) => { e.preventDefault(); closeEvent(); }}><ArrowLeft aria-hidden="true" />Events</a>
				<EventView onclose={closeEvent} onfollow={follow} onremove={removeEvent} />
			{:else}
				<EmptyState icon={Film} title="Choose an event">
					<p>Pick one from the list, or press <kbd>j</kbd> and <kbd>k</kbd> to walk through them.</p>
				</EmptyState>
			{/if}
		</div>
	</div>
</div>

<style>
	.events :global(.pane) { background: var(--panel); border: 1px solid var(--edge); border-radius: var(--radius); min-width: 0; }
	kbd { font: 500 11px 'DM Sans Variable', system-ui, sans-serif; color: var(--secondary); border: 1px solid var(--strong-edge); border-radius: 5px; padding: 1px 5px; }
	.back { margin-bottom: 8px; }

	/* One pane at a time: the list, or the open event as its own screen. */
	:global(.cameras:not(.wide)) .has-open :global(:is(.list, .filters)),
	:global(.cameras:not(.wide)) .has-open > :global(.banner),
	:global(.cameras:not(.wide)) .view.idle { display: none; }

	/* Two panes, app-like: the panes scroll, the page does not. */
	:global(.cameras.wide) .events { flex: 1; min-height: 0; display: flex; flex-direction: column; }
	:global(.cameras.wide) .workspace { flex: 1; min-height: 0; display: grid; grid-template-columns: minmax(360px, 460px) minmax(0, 1fr); gap: var(--gap); }
	:global(.cameras.wide) .events :global(.pane) { min-height: 0; display: flex; flex-direction: column; overflow: hidden; position: relative; }
	:global(.cameras.wide) .events :global(.pane-scroll) { flex: 1; min-height: 0; overflow: auto; overscroll-behavior: contain; position: relative; }
	:global(.cameras.wide) .view { min-width: 0; min-height: 0; overflow: auto; overscroll-behavior: contain; }
	:global(.cameras.wide) .view.idle { display: grid; background: var(--panel); border: 1px solid var(--edge); border-radius: var(--radius); }
	:global(.cameras.wide) .back { display: none; }

	@media (max-width: 640px) {
		/* The list runs to the edges of a phone's screen. */
		.events :global(.list) { border-radius: 0; border-inline: 0; margin-inline: calc(-1 * var(--gutter)); }
	}
</style>
