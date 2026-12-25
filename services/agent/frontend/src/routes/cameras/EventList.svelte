<script>
	// The list of events: days with their strips, rows, and runs of quiet
	// events folded into one line. Or the reason there is nothing to show.
	// Rows can be selected, and the bar under the list acts on the selection.
	import { tick, untrack } from 'svelte';
	import { ChevronDown, CircleCheck, Film, Layers, Scale, Search, ThumbsUp, Trash2 } from '$lib/icons';
	import BulkBar from '$lib/ui/BulkBar.svelte';
	import ConfirmDialog from '$lib/ui/ConfirmDialog.svelte';
	import EmptyState from '$lib/ui/EmptyState.svelte';
	import Pick from '$lib/ui/Pick.svelte';
	import SelectionHead from '$lib/ui/SelectionHead.svelte';
	import Skeleton from '$lib/ui/Skeleton.svelte';
	import { busy as progress, fail, show } from '$lib/ui/toasts.svelte.js';
	import * as picks from '$lib/bulk/selection.js';
	import { send } from '$lib/cameras/api.js';
	import { AT_ONCE, SMALL_JOB, applies, deleteFacts, deletePlan, each, flaws, resultWords } from '$lib/cameras/bulk.js';
	import { dayWords, days, filtered, homeDay, many, runHiding, runWords, stops } from '$lib/cameras/list.js';
	import { linkOf, shell } from '$lib/cameras/shell.svelte.js';
	import { typing } from '$lib/cameras/shortcuts.js';
	import { everyMatch, older, refresh, worker } from '$lib/cameras/worker.svelte.js';
	import DayStrip from './DayStrip.svelte';
	import EventRow from './EventRow.svelte';
	import Shortcuts from './Shortcuts.svelte';

	let {
		rows, // the rows read so far and the worker's counts: matching, shown, apart, matched, worth, look, counts, days
		filters, // from address.js readFilters()
		open = '', // the open event's id
		hrefFor, // (id) => the address that opens it
		onfilter, // (change) => change the filters
		onopen, // (id) => open another event in place of the open one
		onsearch, // () => put the focus in the search field
		ongone // (ids) => these events were deleted
	} = $props();

	let unfolded = $state.raw(new Set()); // the runs opened with "Show"
	let cursor = $state(''); // where j and k are: an event's id or a run's key
	let help = $state(false);
	let scroller = $state();

	const groups = $derived(days(rows.shown, { fold: filters.fold, unfolded }));
	const order = $derived(stops(groups));
	const today = $derived(homeDay(worker.events));
	// The heading is about the rows on screen: those of the filters before, until the worker has answered for these.
	const narrowed = $derived(rows.settled ? filtered(filters) : !!worker.query);
	const total = $derived(rows.matched); // every event the filters match, read or not

	// --- Only the rows near the screen are in the document ------------------
	// A day's rows are cut into blocks. A row is the oldest of its block by
	// its own id, one row in eight, so a block holds the same rows whatever
	// arrives, leaves or folds around it, and keeps its place in the document
	// and its height. (Counting the rows instead moves every row of the day
	// to another block when one is deleted, and they all leave the document
	// for a moment.) A block away from the screen is an empty box of the
	// height it had, or is expected to have, so the scrollbar stays honest.
	// The blocks with the keyboard's row and the open event are always there.
	const BLOCK = 8;
	function cutsAt(id) {
		let hash = 2166136261;
		for (let i = 0; i < id.length; i += 1) hash = Math.imul(hash ^ id.charCodeAt(i), 16777619);
		return (hash >>> 0) % BLOCK === 0;
	}
	const NEAR = 900; // px above and below the screen that count as near
	const GUESS = { full: 100, quiet: 50, run: 48, strip: 62 };
	const guess = (item) => (item.type === 'run' ? GUESS.run + (item.unfolded ? item.events.length * GUESS.quiet : 0) : item.quiet ? GUESS.quiet : GUESS.full);
	const sections = $derived(groups.map((group) => {
		const blocks = [];
		let items = [];
		let name = 'end'; // the day's oldest rows, whichever they are
		const cut = () => {
			if (items.length) blocks.unshift({ key: `${group.day} ${name}`, items, guess: items.reduce((sum, item) => sum + guess(item), 0) });
			items = [];
		};
		for (let at = group.items.length - 1; at >= 0; at -= 1) {
			const item = group.items[at];
			const id = item.type === 'run' ? item.key : item.event.id;
			if (items.length && cutsAt(id)) {
				cut();
				name = id;
			}
			items.unshift(item);
		}
		cut();
		return { ...group, blocks, strip: `strip ${group.day}` };
	}));
	// Where each stop of the keyboard is: its block.
	const blockOf = $derived.by(() => {
		const where = new Map();
		for (const section of sections) {
			for (const block of section.blocks) {
				for (const item of block.items) {
					if (item.type === 'event') where.set(item.event.id, block.key);
					else {
						where.set(item.key, block.key);
						for (const event of item.events) where.set(event.id, block.key);
					}
				}
			}
		}
		return where;
	});
	let near = $state.raw(null); // the blocks near the screen, once the page has measured
	const heights = new Map(); // block -> the height it had when it left
	const watched = new Map(); // element -> block
	let watcher = null;
	const pinned = $derived(new Set([blockOf.get(cursor), blockOf.get(open)].filter(Boolean)));
	const firstBlocks = $derived(new Set(sections.slice(0, 2).flatMap((section) => [section.strip, ...section.blocks.slice(0, 3).map((block) => block.key)])));
	const here = (key) => (near ? near.has(key) : firstBlocks.has(key)) || pinned.has(key);
	const hereDay = (section) => here(section.strip) || section.blocks.some((block) => here(block.key));

	function seen(entries) {
		const next = new Set(near ?? firstBlocks);
		for (const entry of entries) {
			const key = watched.get(entry.target);
			if (!key) continue;
			if (entry.isIntersecting) next.add(key);
			else if (next.delete(key) && entry.target.offsetHeight) heights.set(key, entry.target.offsetHeight);
		}
		near = next;
		if (held) tick().then(keep);
	}
	// What scrolls the list: its own pane beside an open event, and the page's
	// <main> on one pane. It is named as the root, because "near" is measured
	// from the root's edges and anything between it and the rows cuts them off.
	const rootOf = () => (shell.wide ? scroller : scroller?.closest('main')) ?? null;
	// The list is put away while an event has the one pane, or the wide player
	// has the width. Nothing is measured then, so it comes back as it was.
	const away = $derived(shell.theatre || (!shell.wide && !!open));
	let wasAway = false;
	$effect(() => {
		if (away || !scroller) {
			wasAway = away;
			return;
		}
		const root = rootOf();
		watcher = new IntersectionObserver(seen, { root, rootMargin: `${NEAR}px 0px` });
		for (const node of watched.keys()) watcher.observe(node);
		// A hand on the list ends bring()'s hold on a row.
		const hands = ['wheel', 'touchmove', 'pointerdown'];
		for (const type of hands) root?.addEventListener(type, letGo, { passive: true });
		if (wasAway) {
			wasAway = false;
			const id = untrack(() => open);
			if (id) bring(id);
		}
		return () => {
			for (const type of hands) root?.removeEventListener(type, letGo);
			watcher.disconnect();
			watcher = null;
		};
	});
	function block(node, key) {
		watched.set(node, key);
		watcher?.observe(node);
		return {
			update(next) { watched.set(node, next); },
			destroy() {
				watched.delete(node);
				watcher?.unobserve(node);
			}
		};
	}

	// Older events are read as the end of the list comes near. It looks again
	// whenever a read ends, so the next page follows while the end is still
	// near, whoever asked for the last one. After a read that failed it waits
	// for the worker to answer again. And it waits for the button while the
	// open event's row is at the end, apart from the rows read: a page goes in
	// above that row, and would push it off the screen it was just brought to.
	const paused = () => worker.reading || worker.issue || rows.apart;
	function foot(node) {
		let end;
		const look = () => {
			end?.disconnect();
			end = new IntersectionObserver((entries) => {
				if (entries.some((entry) => entry.isIntersecting) && worker.more && !paused()) older();
			}, { root: rootOf(), rootMargin: '600px 0px' });
			end.observe(node);
		};
		look();
		return { update: look, destroy: () => end?.disconnect() };
	}

	const n = (value) => value.toLocaleString('en');

	// The selection. "Everything" is every listed event the filters match,
	// folded or not; a range runs over the rows as they are listed. An event
	// that leaves the list leaves the selection, so nothing is selected unseen.
	let selection = $state.raw(picks.none());
	// "All that match": the selection is the filters themselves, less what
	// was unticked since. It covers events that were never read; rows that
	// arrive later are selected as they come.
	let everything = $state(false);
	let selecting = $state(false); // one pane: checkboxes show once selecting starts
	let job = $state(''); // the action that is running
	let flawed = $state.raw({}); // id -> why the last action left it as it was
	let asking = $state.raw(null); // the delete that waits for an answer

	const matchIds = $derived(rows.matching.map((event) => event.id));
	const shownIds = $derived(rows.shown.map((event) => event.id));
	const sum = $derived(picks.summary(selection, matchIds));
	const chosen = $derived(rows.shown.filter((event) => selection.ids.has(event.id)));
	const bare = $derived(!shell.wide && !selecting);
	const excepted = $derived(everything ? matchIds.filter((id) => !selection.ids.has(id)) : []);
	const count = $derived(everything ? Math.max(0, rows.matched - excepted.length) : selection.ids.size);

	let known = new Set(); // the rows that were in the list at the last look
	$effect(() => {
		const ids = shownIds;
		const matching = matchIds;
		untrack(() => {
			selection = picks.only(selection, ids);
			if (everything) {
				const fresh = matching.filter((id) => !known.has(id));
				if (fresh.length) selection = picks.all(selection, fresh);
			}
			known = new Set(matching);
		});
	});
	// Other filters are another selection.
	$effect(() => {
		JSON.stringify([filters.chosen, filters.look, filters.q]);
		untrack(() => {
			if (everything) clear();
		});
	});

	const pick = (id, shift) => (selection = shift ? picks.range(selection, id, shownIds) : picks.toggle(selection, id));
	// With every matching event read, everything listed is everything that matches.
	const pickAll = () => (selection = worker.more ? picks.all(selection, matchIds) : picks.matching(matchIds, matchIds.length, false));
	function toggleAll() {
		if (sum.header !== 'all') return pickAll();
		everything = false;
		selection = picks.without(selection, matchIds);
	}
	function pickEverything() {
		everything = true;
		selection = picks.all(selection, matchIds);
	}
	/** The selected rows. "All that match" reads the rest of the list first. */
	async function targets() {
		if (!everything) return chosen;
		const skip = new Set(excepted);
		return (await everyMatch()).filter((event) => !skip.has(event.id));
	}
	const has = (ids) => ids.filter((id) => selection.ids.has(id)).length;
	/** A day or a run: select it all, or clear it when it is all selected. */
	function pickSet(events) {
		const ids = events.map((event) => event.id);
		selection = has(ids) === ids.length ? picks.without(selection, ids) : picks.all(selection, ids);
	}
	function clear() {
		selection = picks.none();
		everything = false;
		selecting = false;
		flawed = {};
	}
	function hold(id) {
		selecting = true;
		if (!selection.ids.has(id)) selection = picks.toggle(selection, id);
	}

	/**
	 * One request per event, a few at a time. A job of more than six shows
	 * its progress and can be stopped; every job ends with what happened to
	 * each event, and the ones it left as they were say why in their rows.
	 */
	async function work(name, title, items, one, done, skipped) {
		job = name;
		flawed = {};
		let stopping = false;
		const toast = items.length > SMALL_JOB ? progress(title, { done: 0, total: items.length, stop: () => (stopping = true) }) : null;
		try {
			const outcome = await each(items, one, { size: AT_ONCE[name], stopped: () => stopping, progress: (count) => toast?.update({ done: count }) });
			const result = resultWords(outcome, { done, skipped });
			if (toast) toast.finish(result.text, result.clean ? {} : { kind: 'bad' });
			else if (result.clean) show(result.text);
			else fail(result.text);
			flawed = flaws(outcome, done);
			return outcome;
		} finally {
			job = '';
		}
	}

	function askDelete(events) {
		if (job || !events.length) return;
		const plan = deletePlan(events);
		if (plan.go.length) asking = plan;
		else if (events.length === 1) fail(`This event cannot be deleted: ${plan.recording.length ? 'it is being recorded' : 'it is on the share, which is unavailable'}.`);
		else fail(`None of the ${n(events.length)} selected events can be deleted: they are being recorded, or on the share, which is unavailable.`);
	}

	async function remove() {
		const plan = asking;
		asking = null;
		const at = order.findIndex((stop) => stop.id === cursor);
		const after = at < 0 ? [] : [...order.slice(at), ...order.slice(0, at).reverse()];
		const outcome = await work('delete', `Deleting ${many(plan.go.length, 'event')}`, plan.go, async (event) => {
			try {
				await send(`events/${event.id}`, null, 'DELETE');
			} catch (error) {
				if (error.status !== 404) throw error; // already gone is gone
			}
		}, 'deleted', [
			{ count: plan.recording.length, why: 'being recorded' },
			{ count: plan.away.length, why: 'on the share, which is unavailable' }
		]);
		const gone = new Set(outcome.results.filter((result) => result.ok).map((result) => result.id));
		selection = picks.without(selection, gone);
		if (!selection.ids.size) {
			selecting = false;
			everything = false;
		}
		// The keyboard goes on from the nearest row that is left.
		if (gone.has(cursor)) cursor = after.find((stop) => stop.type === 'event' && !gone.has(stop.id))?.id ?? '';
		ongone?.([...gone]);
		await refresh();
		await tick();
		if (cursor && !hidden()) stopAt(cursor)?.focus();
	}

	/** Run one action on the selection, with the list read to its end first when it must be. */
	async function onSelection(run) {
		if (job) return;
		const all = everything;
		let picked;
		job = 'reading';
		try {
			picked = await targets();
		} catch (error) {
			// Esc or other filters while the list was read: that selection is no more, and nothing is done.
			if (all && !everything) return;
			return fail(`The selected events could not be read: ${error.message}`);
		} finally {
			job = '';
		}
		if (all && !everything) return;
		return run(picked);
	}

	async function judgeAgain(chosen) {
		if (job) return;
		const items = chosen.filter(applies.judge);
		if (!items.length) return fail('None of the selected events can be judged: they are being recorded or analysed, or on the share, which is unavailable.');
		await work('judge', `Judging ${many(items.length, 'event')} again`, items, async (event) => {
			const { result } = await send(`events/${event.id}/verdict?force=true`);
			if (result === 'no_verdict') return { ok: false, status: 'the model gave no verdict' };
		}, 'judged again', [{ count: chosen.length - items.length, why: 'being recorded or analysed, or on the share, which is unavailable' }]);
		refresh();
	}

	// "This verdict was right", on each: the quick way to confirm a quiet day.
	async function markRight(chosen) {
		if (job) return;
		const judged = chosen.filter(applies.right);
		const items = judged.filter((event) => event.feedback?.right !== true);
		if (!judged.length) return fail('None of the selected events has a verdict to confirm.');
		if (!items.length) return show(judged.length === 1 ? 'This verdict is already marked right.' : `All ${n(judged.length)} verdicts are already marked right.`);
		await work('right', `Marking ${many(items.length, 'verdict')} right`, items, async (event) => {
			await send(`events/${event.id}/feedback`, { right: true, note: event.feedback?.note ?? '' }, 'PUT');
		}, 'marked right', [
			{ count: judged.length - items.length, why: 'already marked right' },
			{ count: chosen.length - judged.length, why: 'no verdict to confirm' }
		]);
		refresh();
	}

	const actions = $derived([
		{ label: 'Judge again', icon: Scale, run: () => onSelection(judgeAgain) },
		{ label: 'Right', icon: ThumbsUp, run: () => onSelection(markRight) },
		{ label: 'Delete', icon: Trash2, danger: true, run: () => onSelection(askDelete) }
	]);

	function toggleRun(key) {
		const next = new Set(unfolded);
		if (!next.delete(key)) next.add(key);
		unfolded = next;
	}

	// An event opened from a link, the strip or the keyboard is shown in the
	// list: its run unfolds once, and its row is brought into sight.
	let revealed = '';
	$effect(() => {
		const id = open;
		if (!id) {
			revealed = '';
			return;
		}
		// Its row may arrive after the list: asked for by id when the filters hide it.
		if (revealed === id || !blockOf.has(id)) return;
		revealed = id;
		const run = runHiding(groups, id);
		untrack(() => {
			if (run) unfolded = new Set([...unfolded, run.key]);
			cursor = id;
			bring(id);
		});
	});
	// A row that was brought into sight is kept there while the blocks around
	// it take their real heights. The browser says which blocks are near a
	// frame or more after the scroll, so it is done again each time it says
	// so: for a second and a half, or until the person scrolls, presses a key
	// or walks on.
	let held = null; // { id, until }
	function keep() {
		if (!held) return;
		if (performance.now() > held.until) held = null;
		else scroller?.querySelector(`[data-event="${held.id}"]`)?.scrollIntoView({ block: 'nearest' });
	}
	const letGo = () => (held = null);
	function bring(id) {
		held = { id, until: performance.now() + 1500 };
		tick().then(() => {
			keep();
			requestAnimationFrame(() => requestAnimationFrame(keep));
		});
	}

	// The open event is among the last rows read: the older ones are brought,
	// so that "Next event" has somewhere to go while the list is out of sight.
	$effect(() => {
		if (!open || !worker.more || worker.reading || worker.issue) return;
		const at = matchIds.indexOf(open);
		if (at >= 0 && at >= matchIds.length - 3) untrack(() => older());
	});

	const hidden = () => !scroller?.offsetParent; // one pane, and the event has it
	const stopAt = (id) => scroller?.querySelector(`[data-stop="${CSS.escape(id)}"]`);

	// j and k walk the rows and the folded runs. With an event open they
	// open the next one in its place, so Back still leaves in one step.
	async function move(by) {
		if (!order.length) return;
		const here = order.findIndex((stop) => stop.id === cursor);
		const from = here >= 0 ? here : order.findIndex((stop) => stop.id === open);
		let at = from < 0 ? (by > 0 ? 0 : order.length - 1) : from + by;
		if (hidden()) while (order[at] && order[at].type !== 'event') at += by;
		let next = order[at];
		if (!next && by > 0 && worker.more) {
			// Past the last row read: the key waits for the page that holds the next one.
			await older();
			await tick();
			next = order[at];
		}
		if (!next) return;
		letGo();
		cursor = next.id;
		if (open && next.type === 'event' && next.id !== open) onopen(next.id);
		// The last rows read: bring the older ones before the keyboard runs out.
		if (at >= order.length - 3 && worker.more) older();
		if (hidden()) return;
		await tick(); // its block is in the document from now on
		stopAt(next.id)?.focus();
	}

	// x selects where the cursor is: an event, or every event of a folded run.
	function pickHere(shift) {
		const stop = order.find((item) => item.id === (cursor || open));
		if (!stop || hidden()) return;
		selecting = true;
		if (stop.type === 'event') return pick(stop.id, shift);
		const run = groups.flatMap((group) => group.items).find((item) => item.type === 'run' && item.key === stop.id);
		if (run) pickSet(run.events);
	}

	/** Is anything selected, or is selecting on (one pane)? */
	export const hasSelection = () => selecting || everything || selection.ids.size > 0;

	/** Esc on the page: clear the selection. False when there was none. */
	export function clearSelection() {
		if (!selecting && !everything && !selection.ids.size) return false;
		clear();
		return true;
	}

	// The page decides what Esc does (shortcuts.js escapeStep). While the
	// player has the screen the list is out of sight and takes no keys.
	function keys(event) {
		letGo();
		if (event.defaultPrevented || event.altKey || shell.full || typing(event)) return;
		if (event.ctrlKey || event.metaKey) {
			if (event.key.toLowerCase() !== 'a' || hidden() || !matchIds.length) return;
			event.preventDefault();
			selecting = true;
			return pickAll();
		}
		const act = {
			j: () => move(1),
			k: () => move(-1),
			o: () => !hidden() && stopAt(cursor || open)?.click(),
			x: () => pickHere(false),
			X: () => pickHere(true),
			Delete: () => !hidden() && (count ? onSelection(askDelete) : askDelete(rows.shown.filter((item) => item.id === (cursor || open)))),
			'/': () => onsearch(),
			'?': () => (help = true)
		}[event.key];
		if (!act) return;
		event.preventDefault();
		act();
	}

	// The cursor follows the focus, however it got to a row.
	function focusin(event) {
		const stop = event.target.closest?.('[data-stop]');
		if (stop) cursor = stop.dataset.stop;
	}
</script>

<svelte:window onkeydown={keys} />

{#snippet what()}
	<span role="status">
		<strong>{many(total, 'event')}</strong>{narrowed ? (total === 1 ? ' matches' : ' match') : ''} ·
		{rows.worth ? `${n(rows.worth)} worth a look` : 'nothing needs a look'}
	</span>
{/snippet}
{#snippet tools()}
	<button class="btn sm fold" class:only={!bare && !shell.wide} aria-pressed={filters.fold} onclick={() => onfilter({ fold: !filters.fold })}><Layers aria-hidden="true" /><span>Fold quiet</span></button>
	{#if !shell.wide && rows.shown.length}
		<button class="btn sm" onclick={() => (selecting ? clear() : (selecting = true))}>{selecting ? 'Done' : 'Select'}</button>
	{/if}
{/snippet}

{#snippet row(event, quiet)}
	<EventRow
		{event} {quiet} {bare} href={hrefFor(event.id)} open={open === event.id} link={linkOf(event)}
		picked={selection.ids.has(event.id)} flaw={flawed[event.id] ?? ''} taps={selecting && !shell.wide}
		onpick={pick} onhold={shell.wide ? null : hold} ondelete={shell.wide ? (item) => askDelete([item]) : null}
	/>
{/snippet}

<section class="pane list" class:picking={count > 0} aria-label="Events" aria-busy={!rows.settled}>
	{#if worker.loaded && bare}
		<div class="list-head plain"><span class="what">{@render what()}</span>{@render tools()}</div>
	{:else if worker.loaded}
		<SelectionHead
			summary={sum} rows={matchIds.length} noun="events" busy={!!job} onall={toggleAll} {tools}
			matching={!everything && sum.header === 'all' ? selection.matching : null}
			more={everything || !worker.more ? null : total} onmore={pickEverything}
		>
			{@render what()}
		</SelectionHead>
		{#if everything}
			<div class="notice" role="status">
				{excepted.length ? `${n(count)} of the ${n(total)} events that match are selected.` : `All ${n(total)} events that match are selected.`}
				{#if worker.more}Those not read yet are included.{/if}
			</div>
		{/if}
	{:else}
		<div class="list-head plain"><Skeleton width="170px" height="14px" /></div>
	{/if}
	<!-- svelte-ignore a11y_no_static_element_interactions -->
	<div class="pane-scroll" bind:this={scroller} onfocusin={focusin}>
		{#if !worker.loaded}
			{#if worker.issue}
				<EmptyState icon={Film} title="Nothing to show yet" text="The list appears when the camera worker answers." />
			{:else}
				<div class="loading" role="status" aria-busy="true" aria-label="Loading the events">
					<Skeleton height="38px" radius="10px" />
					{#each [0.55, 0.62, 0.48, 0.6, 0.52, 0.66] as width}
						<div class="sk-row">
							<Skeleton width="104px" height="58px" radius="9px" />
							<span><Skeleton width="{width * 60}%" height="12px" /><Skeleton width="{width * 150}%" height="10px" /><Skeleton width="{width * 100}%" height="10px" /></span>
						</div>
					{/each}
				</div>
			{/if}
		{:else if !worker.listed}
			<div class="loading" role="status" aria-busy="true" aria-label="Loading the events"><Skeleton height="38px" radius="10px" /></div>
		{:else if !worker.total && !rows.shown.length}
			<EmptyState
				icon={Film} title="No events yet"
				text="An event opens when a camera's person, vehicle or animal sensor fires."
				action="Open Live to record 15 s" href="/cameras/live"
			/>
		{:else if !rows.shown.length && filters.look && !filters.q && !Object.keys(filters.chosen).length}
			<EmptyState
				icon={CircleCheck} tone="good" title="Nothing needs a look"
				text={`None of the ${many(worker.total, 'stored event')} is a concern, notable, without a verdict or has an unknown face.`}
				action="Show all events" onaction={() => onfilter({ look: false })}
			/>
		{:else if !rows.shown.length}
			<EmptyState
				icon={Search} title="No event matches"
				text="The filters look at every stored event."
				action="Clear filters" onaction={() => onfilter({ chosen: {}, look: false, q: '' })}
			/>
		{:else}
			<ol class="rows">
				{#each sections as group, index (group.day)}
					{@const words = dayWords(group.day, today)}
					{@const whole = rows.days.get(group.day)}
					{@const size = Math.max(group.events.length, whole?.events ?? 0)}
					{@const worth = Math.max(group.worth, whole?.worth ?? 0)}
					<li class="day">
						<div class="dayhead">
							<h3>{words.title}</h3>
							<span class="sum">{words.date} · {many(size, 'event')}{worth ? ` · ${n(worth)} worth a look` : ''}</span>
							{#if !bare}
								{@const all = has(group.events.map((event) => event.id)) === group.events.length}
								<button class="btn sm quiet" aria-label={`${all ? 'Clear' : 'Select'} ${words.title}, ${words.date}`} disabled={!!job} onclick={() => pickSet(group.events)}>{all ? 'Clear day' : 'Select day'}</button>
							{/if}
						</div>
						<div class="block" use:block={group.strip} style:height={hereDay(group) ? null : `${heights.get(group.strip) ?? GUESS.strip}px`}>
							{#if hereDay(group)}<DayStrip events={group.events} cameras={worker.cameras} {open} {hrefFor} legend={index === 0} />{/if}
						</div>
						<ol>
							{#each group.blocks as part (part.key)}
								{@const shown = here(part.key)}
								<li class="block" use:block={part.key} data-block={shown ? 'in' : 'out'} style:height={shown ? null : `${heights.get(part.key) ?? part.guess}px`}>
									{#if shown}
										<ol>
											{#each part.items as item (item.type === 'run' ? `run ${item.key}` : item.event.id)}
												{#if item.type === 'run'}
													{@const held = has(item.events.map((event) => event.id))}
													<li class="run" class:bare data-picked={held === item.events.length ? '' : null}>
														{#if !bare}
															<Pick
																checked={held === item.events.length} indeterminate={held > 0 && held < item.events.length}
																label={`Select the ${n(item.events.length)} quiet events from ${item.from} to ${item.to}`} onchange={() => pickSet(item.events)}
															/>
														{/if}
														<button class="run-main" data-stop={item.key} aria-expanded={item.unfolded} onclick={() => toggleRun(item.key)}>
															<span class="stack" aria-hidden="true"><i></i><i></i><b>{n(item.events.length)}</b></span>
															<span class="run-text">
																<span><strong>{n(item.events.length)} quiet events</strong> · {item.from} to {item.to}</span>
																<small>{runWords(item)}</small>
															</span>
															<span class="run-more">{item.unfolded ? 'Fold' : 'Show'}<ChevronDown aria-hidden="true" /></span>
														</button>
													</li>
													{#if item.unfolded}
														{#each item.events as event (event.id)}
															{@render row(event, true)}
														{/each}
													{/if}
												{:else}
													{@render row(item.event, item.quiet)}
												{/if}
											{/each}
										</ol>
									{/if}
								</li>
							{/each}
						</ol>
					</li>
				{/each}
			</ol>
			{#if worker.more}
				<p class="list-foot" use:foot={[paused(), shell.wide, away]}>
					<button class="btn sm" disabled={worker.reading} onclick={() => older()}>{worker.reading ? 'Reading older events…' : 'Load older events'}</button>
					<span>{n(matchIds.length)} of {n(total)} listed</span>
				</p>
			{:else if total > 100}
				<p class="list-foot">That is every {narrowed ? 'event that matches' : 'stored event'}: {n(total)}.</p>
			{/if}
		{/if}
	</div>
	<BulkBar count={count} label="Actions for the selected events" {actions} busy={!!job} onclear={clear} />
</section>

{#if help}<Shortcuts onclose={() => (help = false)} />{/if}
{#if asking}
	{@const count = asking.go.length}
	<ConfirmDialog
		icon={Trash2} title={`Delete ${many(count, 'event')}?`}
		text={[
			`${count === 1 ? 'Its video, pictures and report are' : 'Their video, pictures and reports are'} removed from storage.`,
			'This is permanent. A deleted event cannot be restored.'
		]}
		facts={deleteFacts(asking)} confirm={`Delete ${many(count, 'event')}`}
		onconfirm={remove} oncancel={() => (asking = null)}
	/>
{/if}

<style>
	.rows, .rows ol { list-style: none; }
	.rows { padding: 0 6px 10px; }
	.dayhead { position: sticky; top: 0; z-index: 4; display: flex; align-items: center; gap: 8px; margin: 0 -6px; padding: 12px 10px 5px 16px; min-height: 43px; background: linear-gradient(var(--panel) 82%, transparent); font-size: 12.5px; color: var(--muted); white-space: nowrap; }
	.dayhead h3 { font-size: 14px; font-weight: 630; color: var(--heading); letter-spacing: -.015em; }
	.dayhead .sum { overflow: hidden; text-overflow: ellipsis; font-variant-numeric: tabular-nums; }
	.dayhead :global(.btn) { margin-left: auto; min-height: 26px; font-size: 12px; flex: none; }
	.run { display: grid; grid-template-columns: 30px minmax(0, 1fr); align-items: center; margin-top: 2px; border-radius: 12px; }
	.run.bare { grid-template-columns: minmax(0, 1fr); }
	.run[data-picked] { background: #6955d91f; }
	.run:not(.bare) .run-main { padding-left: 4px; }
	.run-main { display: grid; grid-template-columns: 64px minmax(0, 1fr) auto; gap: 10px; align-items: center; width: 100%; padding: 5px 8px 5px 8px; border-radius: 11px; text-align: left; font-size: 13px; color: var(--muted); min-width: 0; }
	.run-main:hover { background: #b4b6ff0a; color: var(--secondary); }
	.run-main:focus-visible { outline-offset: -2px; }
	.stack { position: relative; display: block; width: 64px; height: 36px; }
	.stack i, .stack b { position: absolute; top: 5px; width: 40px; height: 26px; border-radius: 6px; background: #1c2030; box-shadow: 0 0 0 2px var(--panel), inset 0 0 0 1px #ffffff12; }
	.stack i:nth-child(1) { left: 2px; opacity: .5; }
	.stack i:nth-child(2) { left: 12px; opacity: .75; }
	.stack b { left: 22px; display: grid; place-items: center; font-size: 12px; font-weight: 620; color: var(--secondary); background: #232839; font-variant-numeric: tabular-nums; }
	.run-text { min-width: 0; display: block; }
	.run-text strong { color: var(--secondary); font-weight: 560; }
	.run-text span, .run-text small { display: block; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
	.run-text small { font-size: 12px; }
	.run-more { display: inline-flex; align-items: center; gap: 4px; font-size: 12.5px; font-weight: 550; color: var(--accent); }
	.run-more :global(svg) { width: 14px; height: 14px; transition: transform .16s; }
	.run-main[aria-expanded=true] .run-more :global(svg) { transform: rotate(180deg); }
	.list-foot { display: flex; align-items: center; justify-content: center; gap: 12px; padding: 10px 14px 18px; text-align: center; font-size: 12.5px; line-height: 1.5; color: var(--muted); }
	/* Its own formatting context: a first row's margin stays inside, so the box is in the same place with its rows and without. */
	.block { display: flow-root; }
	.loading { display: grid; gap: 16px; padding: 16px 14px; }
	.sk-row { display: grid; grid-template-columns: 104px minmax(0, 1fr); gap: 12px; align-items: center; }
	.sk-row span { display: grid; gap: 8px; }
	.list-head.plain { padding-left: 16px; }
	.list :global(.list-head .what) { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
	@media (max-width: 640px) {
		.list :global(.list-head) { min-height: 52px; }
		.run-main { min-height: 48px; }
		.run:not(.bare) { grid-template-columns: 44px minmax(0, 1fr); }
		/* While selecting, the heading has a checkbox and Done: Fold quiet keeps its icon. */
		.fold.only { min-width: 44px; padding-inline: 0; justify-content: center; }
		.fold.only span { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
		/* The bar floats over the foot of the list: leave it room. */
		.picking .pane-scroll { padding-bottom: 76px; }
	}
</style>
