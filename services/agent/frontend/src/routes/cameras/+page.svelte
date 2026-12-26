<script>
	// Events: the list and the open event, side by side on a wide screen and
	// one at a time on a narrow one. The open event, the filters and the
	// search are in the address, so a reload, a link and the Back button all
	// work: /cameras?event=<id>&level=notable&has=person&cam=front&look=1&corrected=1&q=parcel
	import { onDestroy, tick, untrack } from 'svelte';
	import { afterNavigate, beforeNavigate, goto } from '$app/navigation';
	import { page } from '$app/state';
	import { CloudOff, Film } from '$lib/icons';
	import Banner from '$lib/ui/Banner.svelte';
	import EmptyState from '$lib/ui/EmptyState.svelte';
	import { href, readEvent, readFilters } from '$lib/cameras/address.js';
	import { close, open, opened, probe, remove } from '$lib/cameras/event.svelte.js';
	import { groupsOf, queryOf } from '$lib/cameras/list.js';
	import { learn, shell } from '$lib/cameras/shell.svelte.js';
	import { escapeStep, typing } from '$lib/cameras/shortcuts.js';
	import { show, worker } from '$lib/cameras/worker.svelte.js';
	import EventFilters from './EventFilters.svelte';
	import EventList from './EventList.svelte';
	import EventView from './EventView.svelte';

	let search = $state();
	let list = $state(), view = $state();

	const filters = $derived(readFilters(page.url.searchParams));
	const eventId = $derived(readEvent(page.url.searchParams));
	// The worker filters, counts and pages. The list is told which filters
	// to show and which event is open, and holds the rows read so far.
	const query = $derived(queryOf(filters));
	$effect(() => show(query, eventId));
	const counts = $derived(worker.counts);
	const groups = $derived(groupsOf(
		{ people: counts?.people, cameras: counts?.cameras, carried: (counts?.groups?.who?.carried ?? 0) > 0 },
		worker.cameras, filters.chosen
	));
	const rows = $derived.by(() => {
		const matching = worker.events;
		// The open event stays in the list when the filters would hide it.
		const kept = worker.kept?.id === eventId && !matching.some((event) => event.id === eventId) ? worker.kept : null;
		const shown = kept ? [...matching, kept].sort((a, b) => (a.id < b.id ? 1 : -1)) : matching;
		return {
			matching,
			shown,
			// The open event is older than every row read: its row is after them, with events not read yet between.
			apart: !!kept && worker.more && shown.at(-1) === kept,
			matched: counts?.matched ?? matching.length,
			worth: counts?.worth ?? 0,
			look: counts?.look ?? 0,
			// Null from a worker that does not store corrections: the chip then stays away.
			corrected: counts?.corrected ?? null,
			counts: counts?.groups ?? null,
			days: new Map((counts?.days ?? []).map((day) => [day.day, day])),
			// False while the list on screen is still the one for the filters before.
			settled: worker.listed && worker.query === query
		};
	});
	const archive = $derived(worker.health?.archive);
	// The events above and below the open one, as the list shows them: also
	// for an open event that the filters hide, which is not among the rows read.
	const beside = $derived.by(() => {
		const at = eventId ? rows.shown.findIndex((event) => event.id === eventId) : -1;
		return { previous: at > 0 ? rows.shown[at - 1].id : '', next: at >= 0 ? rows.shown[at + 1]?.id ?? '' : '' };
	});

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

	// The wide player: the list is put away and the open event has the width.
	// It needs two panes and an open event, and ends with either.
	$effect(() => {
		if (!shell.wide || !eventId) shell.theatre = false;
	});
	onDestroy(() => (shell.theatre = false));
	async function theatre() {
		shell.theatre = !shell.theatre;
		if (shell.theatre) return;
		// The list is back: its open row may have moved on meanwhile.
		await tick();
		document.querySelector(`[data-event="${eventId}"]`)?.scrollIntoView({ block: 'nearest' });
	}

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

	// Esc steps back once per press, and only here, so that the list, the bulk
	// bar and the player never answer the same press: a dialog, a menu or a
	// field first (theirs, see typing), then the full-screen player, the wide
	// player, the selection, and last the open event. It is heard before any
	// other handler, and a press that did something goes no further.
	function escape(event) {
		if (event.key !== 'Escape' || event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey || typing(event)) return;
		const step = escapeStep({ full: shell.full, theatre: shell.theatre, selected: !!list?.hasSelection(), open: !!eventId });
		if (!step) return;
		event.preventDefault();
		event.stopImmediatePropagation();
		if (step === 'full') view?.leaveFull();
		else if (step === 'theatre') theatre();
		else if (step === 'selection') list?.clearSelection();
		else closeEvent();
	}
</script>

<svelte:window onkeydowncapture={escape} />

<div class="events" class:has-open={!!eventId} bind:this={root}>
	{#if archive?.enabled && !archive.available}
		<Banner
			icon={CloudOff} title="The recordings share is unavailable."
			text="New events are kept on the local disk and move over when it returns. Older events are listed, but cannot be played or deleted until then."
			action="Storage" href="/cameras/settings#storage"
		/>
	{/if}
	<EventFilters bind:this={search} {filters} {groups} {rows} onchange={setFilters} />
	<div class="workspace" class:theatre={shell.theatre}>
		<EventList
			bind:this={list} {rows} {filters} open={eventId} hrefFor={(id) => href(page.url, { event: id })}
			onfilter={setFilters} onopen={walkTo} onsearch={() => search?.focus()} ongone={gone}
		/>
		<div class="view" class:idle={!eventId}>
			{#if eventId}
				<!-- The view has its own way back: a bar with "Events" on a phone, a cross beside the headline otherwise. -->
				<EventView bind:this={view} previous={beside.previous} next={beside.next} onclose={closeEvent} onfollow={follow} onremove={removeEvent} wide={shell.theatre} onwide={shell.wide ? theatre : undefined} />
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
	/* The pane under the toasts: room at its end while one stays, as the page has (Toasts.svelte). */
	:global(.cameras.wide) .view:not(.idle)::after { content: ''; display: block; height: var(--toast-room, 0px); }
	:global(.cameras.wide) .view.idle { display: grid; background: var(--panel); border: 1px solid var(--edge); border-radius: var(--radius); }
	:global(.cameras.wide) .workspace.theatre { grid-template-columns: minmax(0, 1fr); }
	:global(.cameras.wide) .workspace.theatre > :global(.list) { display: none; }

	@media (max-width: 640px) {
		/* The list runs to the edges of a phone's screen. */
		.events :global(.list) { border-radius: 0; border-inline: 0; margin-inline: calc(-1 * var(--gutter)); }
	}
</style>
