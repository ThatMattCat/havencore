<script>
	// The list of events: days with their strips, rows, and runs of quiet
	// events folded into one line. Or the reason there is nothing to show.
	import { tick, untrack } from 'svelte';
	import { ChevronDown, CircleCheck, Film, Layers, Search } from '$lib/icons';
	import EmptyState from '$lib/ui/EmptyState.svelte';
	import Skeleton from '$lib/ui/Skeleton.svelte';
	import { LIST_LIMIT, dayWords, days, filtered, homeDay, many, runHiding, runWords, stops } from '$lib/cameras/list.js';
	import { linkOf, shell } from '$lib/cameras/shell.svelte.js';
	import { typing } from '$lib/cameras/shortcuts.js';
	import { worker } from '$lib/cameras/worker.svelte.js';
	import DayStrip from './DayStrip.svelte';
	import EventRow from './EventRow.svelte';
	import Shortcuts from './Shortcuts.svelte';

	let {
		rows, // from list.js listed()
		filters, // from address.js readFilters()
		open = '', // the open event's id
		hrefFor, // (id) => the address that opens it
		onfilter, // (change) => change the filters
		onopen, // (id) => open another event in place of the open one
		onsearch // () => put the focus in the search field
	} = $props();

	let unfolded = $state.raw(new Set()); // the runs opened with "Show"
	let cursor = $state(''); // where j and k are: an event's id or a run's key
	let help = $state(false);
	let scroller = $state();

	const groups = $derived(days(rows.shown, { fold: filters.fold, unfolded }));
	const order = $derived(stops(groups));
	const today = $derived(homeDay(worker.events));
	const narrowed = $derived(filtered(filters));
	const total = $derived(rows.matching.length);

	const n = (value) => value.toLocaleString('en');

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
		if (revealed === id || !groups.length) return;
		revealed = id;
		const run = runHiding(groups, id);
		untrack(() => {
			if (run) unfolded = new Set([...unfolded, run.key]);
			cursor = id;
			tick().then(() => scroller?.querySelector(`[data-event="${id}"]`)?.scrollIntoView({ block: 'nearest' }));
		});
	});

	const hidden = () => !scroller?.offsetParent; // one pane, and the event has it
	const stopAt = (id) => scroller?.querySelector(`[data-stop="${CSS.escape(id)}"]`);

	// j and k walk the rows and the folded runs. With an event open they
	// open the next one in its place, so Back still leaves in one step.
	function move(by) {
		if (!order.length) return;
		const here = order.findIndex((stop) => stop.id === cursor);
		const from = here >= 0 ? here : order.findIndex((stop) => stop.id === open);
		let at = from < 0 ? (by > 0 ? 0 : order.length - 1) : from + by;
		if (hidden()) while (order[at] && order[at].type !== 'event') at += by;
		const next = order[at];
		if (!next) return;
		cursor = next.id;
		if (!hidden()) stopAt(next.id)?.focus();
		if (open && next.type === 'event' && next.id !== open) onopen(next.id);
	}

	function keys(event) {
		if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || typing(event)) return;
		const act = {
			j: () => move(1),
			k: () => move(-1),
			o: () => !hidden() && stopAt(cursor || open)?.click(),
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

<section class="pane list" aria-label="Events">
	{#if worker.loaded}
		<div class="list-head plain">
			<span class="what" role="status">
				<strong>{many(total, 'event')}</strong>{narrowed ? (total === 1 ? ' matches' : ' match') : ''} ·
				{rows.worth ? `${n(rows.worth)} worth a look` : 'nothing needs a look'}
			</span>
			<button class="btn sm" aria-pressed={filters.fold} onclick={() => onfilter({ fold: !filters.fold })}><Layers aria-hidden="true" />Fold quiet</button>
		</div>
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
		{:else if !worker.events.length}
			<EmptyState
				icon={Film} title="No events yet"
				text="An event opens when a camera's person, vehicle or animal sensor fires."
				action="Open Live to record 15 s" href="/cameras/live"
			/>
		{:else if !rows.shown.length && filters.look && !filters.q && !Object.keys(filters.chosen).length}
			<EmptyState
				icon={CircleCheck} tone="good" title="Nothing needs a look"
				text={`None of the ${many(worker.events.length, 'listed event')} is a concern, notable, without a verdict or has an unknown face.`}
				action="Show all events" onaction={() => onfilter({ look: false })}
			/>
		{:else if !rows.shown.length}
			<EmptyState
				icon={Search} title="No event matches"
				text={worker.full ? `The filters look at the newest ${n(LIST_LIMIT)} events.` : 'The filters look at every stored event.'}
				action="Clear filters" onaction={() => onfilter({ chosen: {}, look: false, q: '' })}
			/>
		{:else}
			<ol class="rows">
				{#each groups as group, index (group.day)}
					{@const words = dayWords(group.day, today)}
					<li class="day">
						<div class="dayhead">
							<h3>{words.title}</h3>
							<span class="sum">{words.date} · {many(group.events.length, 'event')}{group.worth ? ` · ${n(group.worth)} worth a look` : ''}</span>
						</div>
						<DayStrip events={group.events} cameras={worker.cameras} {open} {hrefFor} legend={index === 0} />
						<ol>
							{#each group.items as item (item.type === 'run' ? `run ${item.key}` : item.event.id)}
								{#if item.type === 'run'}
									<li class="run">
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
											<EventRow {event} quiet bare href={hrefFor(event.id)} open={open === event.id} link={linkOf(event)} />
										{/each}
									{/if}
								{:else}
									<EventRow event={item.event} quiet={item.quiet} bare href={hrefFor(item.event.id)} open={open === item.event.id} link={linkOf(item.event)} />
								{/if}
							{/each}
						</ol>
					</li>
				{/each}
			</ol>
			{#if worker.full}
				<p class="list-foot">These are the newest {n(LIST_LIMIT)} events. Older ones are stored, but not listed here yet.</p>
			{/if}
		{/if}
	</div>
</section>

{#if help}<Shortcuts onclose={() => (help = false)} />{/if}

<style>
	.rows, .rows ol { list-style: none; }
	.rows { padding: 0 6px 10px; }
	.dayhead { position: sticky; top: 0; z-index: 4; display: flex; align-items: center; gap: 8px; margin: 0 -6px; padding: 12px 10px 5px 16px; min-height: 43px; background: linear-gradient(var(--panel) 82%, transparent); font-size: 12.5px; color: var(--muted); white-space: nowrap; }
	.dayhead h3 { font-size: 14px; font-weight: 630; color: var(--heading); letter-spacing: -.015em; }
	.dayhead .sum { overflow: hidden; text-overflow: ellipsis; font-variant-numeric: tabular-nums; }
	.dayhead :global(.btn) { margin-left: auto; min-height: 26px; font-size: 12px; flex: none; }
	.run { display: grid; grid-template-columns: minmax(0, 1fr); align-items: center; margin-top: 2px; border-radius: 12px; }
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
	.list-foot { padding: 10px 14px 18px; text-align: center; font-size: 12.5px; line-height: 1.5; color: var(--muted); }
	.loading { display: grid; gap: 16px; padding: 16px 14px; }
	.sk-row { display: grid; grid-template-columns: 104px minmax(0, 1fr); gap: 12px; align-items: center; }
	.sk-row span { display: grid; gap: 8px; }
	.list-head.plain { padding-left: 16px; }
	@media (max-width: 640px) {
		.list-head { min-height: 52px; }
		.run-main { min-height: 48px; }
	}
</style>
