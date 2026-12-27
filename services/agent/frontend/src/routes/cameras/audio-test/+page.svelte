<script>
	// Audio Test: the captures of the camera worker's sound test, to judge
	// whether it can tell sounds apart. What each camera hears now, how the
	// captures of each sound were marked, then the captures newest first,
	// each with its clip, to mark right or wrong. The filters are in the
	// address: /cameras/audio-test?camera=<camera>&class=<sound>&mark=<mark>.
	//
	// The page reads the worker with every look the Cameras pages take at it,
	// and the list only when something was stored or removed since. A new
	// answer changes rows in place: a clip goes on playing, a typed note stays.
	import { onMount, untrack } from 'svelte';
	import { goto } from '$app/navigation';
	import { page } from '$app/state';
	import { AudioLines, ChartNoAxesCombined, Clapperboard, Mic, Search, Trash2 } from '$lib/icons';
	import ConfirmDialog from '$lib/ui/ConfirmDialog.svelte';
	import EmptyState from '$lib/ui/EmptyState.svelte';
	import Skeleton from '$lib/ui/Skeleton.svelte';
	import StatusPill from '$lib/ui/StatusPill.svelte';
	import { fail, show } from '$lib/ui/toasts.svelte.js';
	import { get, send } from '$lib/cameras/api.js';
	import { many } from '$lib/cameras/list.js';
	import {
		MARKS, PAGE, PAGE_MAX, clearFacts, filtersOf, listenerOf, markOf, merged, moved, nameOf, queryOf, rulesWords, soundWord,
		tallyOf, usageWords
	} from '$lib/cameras/sound.js';
	import { onRefresh, worker } from '$lib/cameras/worker.svelte.js';
	import Capture from './Capture.svelte';

	const HOW = 'Set CAMERA_SOUND_TEST=1 in .env and run docker compose up -d camera to turn it on.';

	/** @type {any} */
	let sound = $state.raw(null); // the worker's GET /sound
	let issue = $state(''); // why the sound test could not be read, while the worker itself answers
	/** @type {any[]} */
	let rows = $state.raw([]); // the captures read so far for the filters, newest first
	/** @type {any} */
	let counts = $state.raw(null); // over every capture, whatever the filters
	let matching = $state(0); // how many pass the filters
	let total = $state(0); // how many there are
	/** @type {string | null} */
	let next = $state(null); // where the page of older captures starts
	let listed = $state(false); // the list has arrived once
	let listIssue = $state('');
	let reading = $state(false); // older captures are being read
	let working = $state(''); // the capture that is being changed
	let clearing = $state(false);
	/** @type {{ kind: 'one', capture: any } | { kind: 'all' } | null} */
	let asking = $state.raw(null);

	const filters = $derived(filtersOf(page.url.searchParams));
	const key = $derived(queryOf(filters));

	let shownFor = null; // the filters the rows are for
	let seen = ''; // what was stored when the list was last read
	let turn = 0; // the list was asked for again, or changed here, since
	const kept = new Set(); // marked here: these stay listed whatever a filter on the mark says

	const on = $derived(!!sound?.enabled);
	const stored = $derived(sound?.captures?.count ?? 0);
	const tally = $derived(tallyOf(counts, sound?.classes ?? []));
	const upper = (text) => text.charAt(0).toUpperCase() + text.slice(1);

	// The choices of each filter, with how many captures there are of each.
	// One that the address names stays a choice when no capture has it.
	const withChosen = (list, chosen) => (chosen && !list.includes(chosen) ? [...list, chosen] : list);
	const cameraChoices = $derived(
		withChosen([...new Set([...(sound?.cameras ?? []).map((cam) => cam.id), ...Object.keys(counts?.cameras ?? {})])], filters.camera)
			.map((id) => ({ id, name: sound?.cameras?.find((cam) => cam.id === id)?.name ?? worker.nameOf(id), count: counts?.cameras?.[id] ?? 0 }))
	);
	const soundChoices = $derived(
		withChosen(tally.rows.map((line) => line.id), filters.class).map((id) => ({ id, name: soundWord(id), count: counts?.classes?.[id]?.total ?? 0 }))
	);
	const markChoices = $derived(Object.entries(MARKS).map(([id, name]) => ({ id, name, count: counts?.marks?.[id] ?? 0 })));

	/** Read the list for the filters in the address: as many rows as are held, a page at least. */
	async function list(mark = seen) {
		const query = key;
		const other = query !== shownFor;
		const mine = ++turn;
		try {
			const limit = other ? PAGE : Math.min(PAGE_MAX, Math.max(PAGE, rows.length));
			const found = await get(`sound/captures?${queryOf(filters, { limit })}`);
			if (mine !== turn) return;
			if (other) kept.clear();
			const now = merged(other ? [] : rows, found, { keep: kept, next });
			rows = now.rows;
			next = now.next;
			counts = found.counts ?? null;
			matching = found.matching ?? now.rows.length;
			total = found.total ?? now.rows.length;
			shownFor = query;
			seen = mark;
			listed = true;
			listIssue = '';
		} catch (error) {
			if (mine !== turn) return;
			listIssue = error.message;
			seen = ''; // read again with the next look
		}
	}

	let looking = null;
	/** One look at the sound test, and at the list when something was stored or removed since the last. */
	function read() {
		looking ??= (async () => {
			try {
				const found = await get('sound');
				sound = found;
				issue = '';
				const mark = `${found.captures?.count} ${found.captures?.bytes}`;
				if (shownFor !== key || mark !== seen) await list(mark);
			} catch (error) {
				// A worker that does not answer at all is said by the banner above.
				issue = error.status === 0 || error.status === 503 ? '' : error.message;
			}
		})().finally(() => (looking = null));
		return looking;
	}

	onMount(() => {
		read();
		return onRefresh(read);
	});

	// Other filters: their list at once.
	$effect(() => {
		const query = key;
		untrack(() => {
			if (sound && query !== shownFor) list();
		});
	});

	function filter(name, value) {
		const query = queryOf({ ...filters, [name]: value });
		goto(`/cameras/audio-test${query ? `?${query}` : ''}`, { replaceState: true, keepFocus: true, noScroll: true });
	}
	const unfilter = () => goto('/cameras/audio-test', { replaceState: true, keepFocus: true, noScroll: true });

	async function older() {
		if (reading || !next) return;
		const query = key;
		reading = true;
		try {
			const found = await get(`sound/captures?${queryOf(filters, { limit: PAGE, before: next })}`);
			if (query !== key || query !== shownFor) return;
			const held = new Set(rows.map((row) => row.id));
			rows = [...rows, ...(found.captures ?? []).filter((row) => !held.has(row.id))];
			next = found.next ?? null;
		} catch (error) {
			fail(`Older captures could not be read: ${error.message}`);
		} finally {
			reading = false;
		}
	}

	// What the worker stored in answer to a change made here. The row is
	// replaced where it is; an answer on its way is older than this, so it is
	// dropped and the next look reads the list again.
	function put(saved, was) {
		turn += 1;
		seen = '';
		if (markOf(saved) !== markOf(was)) kept.add(saved.id);
		counts = moved(counts, was, markOf(saved));
		rows = rows.map((row) => (row.id === saved.id ? saved : row));
	}

	function drop(capture) {
		turn += 1;
		seen = '';
		const held = rows.find((row) => row.id === capture.id);
		if (!held) return;
		kept.delete(held.id);
		counts = moved(counts, held, '');
		rows = rows.filter((row) => row !== held);
		total = Math.max(0, total - 1);
		if (!filters.mark || markOf(held) === filters.mark) matching = Math.max(0, matching - 1);
	}

	async function change(capture, body, what) {
		if (working) return;
		working = capture.id;
		try {
			put(await send(`sound/captures/${capture.id}/mark`, body), capture);
		} catch (error) {
			if (error.status === 404) drop(capture);
			fail(`${upper(nameOf(capture))} ${error.status === 404 ? 'no longer exists. It was deleted, or removed to make room' : `${what}: ${error.message}`}`);
		} finally {
			working = '';
		}
	}
	const mark = (capture, to) => change(capture, { mark: to }, 'was not marked');
	const note = (capture, text) => change(capture, { note: text }, 'did not get its note');

	async function remove() {
		if (asking?.kind !== 'one') return;
		const { capture } = asking;
		asking = null;
		working = capture.id;
		try {
			await send(`sound/captures/${capture.id}`, null, 'DELETE');
			drop(capture);
			show(`${upper(nameOf(capture))} was deleted.`);
			read(); // what is stored now, for the line above and the next question
		} catch (error) {
			if (error.status === 404) drop(capture);
			else fail(`${upper(nameOf(capture))} was not deleted: ${error.message}`);
		} finally {
			working = '';
		}
	}

	async function clear() {
		asking = null;
		clearing = true;
		try {
			const told = await send('sound/captures', null, 'DELETE');
			turn += 1;
			seen = '';
			kept.clear();
			rows = [];
			next = null;
			counts = null;
			matching = 0;
			total = 0;
			show(`${many(told?.deleted ?? 0, 'capture')} deleted.`);
			await read();
		} catch (error) {
			fail(`The captures were not deleted: ${error.message}`);
		} finally {
			clearing = false;
		}
	}
</script>

<div class="stack">
	{#if sound}
		<section class="panel" aria-labelledby="sound-heading">
			<div class="panel-head">
				<h2 id="sound-heading"><AudioLines aria-hidden="true" />Sound test</h2>
				<StatusPill tone={!on ? '' : sound.model?.loaded ? 'ok' : 'bad'}>{!on ? 'Off' : sound.model?.loaded ? 'On' : 'On, without its model'}</StatusPill>
			</div>
			{#if !on && !stored && !total}
				<EmptyState icon={AudioLines} title="The sound test is off" text={`${HOW} Each camera then saves a short clip with sound for every sound it picks out.`} />
			{:else}
				{#if !on}
					<p class="meta lead">Off: nothing is listened to and no new clip is saved. {HOW} The captures below are from when it was on.</p>
				{:else}
					{#if !sound.model?.loaded}
						<p class="meta lead" role="alert"><span class="warn">The sound model is not loaded, so nothing is detected{sound.model?.error ? `: ${sound.model.error}` : '.'}</span></p>
					{/if}
					{#if sound.cameras?.length}
						<ul class="rowlist" aria-label="What each camera hears">
							{#each sound.cameras as cam (cam.id)}
								{@const hears = listenerOf(cam)}
								<li class="rowline" data-listener={cam.id}>
									<span class="sym"><Mic aria-hidden="true" /></span>
									<span class="what"><strong>{cam.name}</strong>
										{#if hears.about}<small class="num">{hears.about}</small>{/if}
										{#if hears.problem}<small class="warn">{hears.problem}</small>{/if}
									</span>
									<span class="end"><StatusPill tone={hears.tone}>{hears.text}</StatusPill></span>
								</li>
							{/each}
						</ul>
					{:else}
						<p class="meta lead">No camera is watched, so nothing is listened to.</p>
					{/if}
				{/if}
				<p class="meta foot">{usageWords(sound.captures)}{on ? ` ${rulesWords(sound.settings)}` : ''}</p>
			{/if}
		</section>

		{#if on || stored || total}
			{#if total}
				<section class="panel" aria-labelledby="tally-heading">
					<div class="panel-head">
						<h2 id="tally-heading"><ChartNoAxesCombined aria-hidden="true" />Tally</h2>
					</div>
					<div class="tally" role="table" aria-labelledby="tally-heading">
						<div class="heads" role="row">
							<span role="columnheader">Sound</span><span role="columnheader">Captures</span><span role="columnheader">Right</span>
							<span role="columnheader">Wrong</span><span role="columnheader">Unmarked</span><span role="columnheader">Right of marked</span>
						</div>
						{#each [...tally.rows, tally.all] as line (line.id)}
							<div role="row" class:none={!line.total} class:all={!line.id} data-sound={line.id || 'all'}>
								<span role="rowheader">{line.name}</span>
								<span role="cell" class="num" data-label="Captures">{line.total}</span>
								<span role="cell" class="num" class:good={line.right > 0} data-label="Right">{line.right}</span>
								<span role="cell" class="num" class:bad={line.wrong > 0} data-label="Wrong">{line.wrong}</span>
								<span role="cell" class="num" data-label="Unmarked">{line.unmarked}</span>
								<span role="cell" class="num" data-label="Right of marked">{line.share || '–'}</span>
							</div>
						{/each}
					</div>
					<p class="meta foot">A capture that heard two sounds counts under both. "Right of marked" leaves the unmarked out.</p>
				</section>
			{/if}

			<section class="panel" aria-labelledby="captures-heading">
				<div class="panel-head">
					<h2 id="captures-heading"><Clapperboard aria-hidden="true" />Captures</h2>
					{#if listed && total}<span class="tag num">{key ? `${matching.toLocaleString('en')} of ${total.toLocaleString('en')}` : total.toLocaleString('en')}</span>{/if}
					<span class="grow"></span>
					{#if total}
						<button class="btn sm danger" disabled={clearing || !!working} onclick={() => (asking = { kind: 'all' })}><Trash2 aria-hidden="true" />Delete all</button>
					{/if}
				</div>
				{#if listed && total}
					<div class="filters" role="group" aria-label="Filter the captures">
						<span class="one"><label for="heard-camera">Camera</label>
							<select class="field" id="heard-camera" value={filters.camera} onchange={(event) => filter('camera', event.currentTarget.value)}>
								<option value="">All cameras</option>
								{#each cameraChoices as choice (choice.id)}<option value={choice.id}>{choice.name} ({choice.count})</option>{/each}
							</select>
						</span>
						<span class="one"><label for="heard-sound">Sound</label>
							<select class="field" id="heard-sound" value={filters.class} onchange={(event) => filter('class', event.currentTarget.value)}>
								<option value="">All sounds</option>
								{#each soundChoices as choice (choice.id)}<option value={choice.id}>{choice.name} ({choice.count})</option>{/each}
							</select>
						</span>
						<span class="one"><label for="heard-mark">Mark</label>
							<select class="field" id="heard-mark" value={filters.mark} onchange={(event) => filter('mark', event.currentTarget.value)}>
								<option value="">All marks</option>
								{#each markChoices as choice (choice.id)}<option value={choice.id}>{choice.name} ({choice.count})</option>{/each}
							</select>
						</span>
						{#if key}<button class="btn sm quiet" onclick={unfilter}>Clear the filters</button>{/if}
					</div>
				{/if}
				{#if listIssue}
					<p class="meta issue" role="alert">
						<span class="warn">The captures could not be read: {listIssue}</span>
						{#if key && !listed}<button class="btn sm" onclick={unfilter}>Clear the filters</button>{/if}
					</p>
				{/if}
				{#if !listed}
					{#if !listIssue}
						<div class="wait" role="status" aria-busy="true" aria-label="Loading the captures"><Skeleton width="45%" /><Skeleton width="70%" /><Skeleton width="55%" /></div>
					{/if}
				{:else if !total}
					<EmptyState
						icon={AudioLines} title="Nothing captured yet"
						text={on ? 'A clip appears here when a camera hears one of the sounds it listens for.' : 'Nothing was captured while the test was on.'}
					/>
				{:else if !rows.length}
					<EmptyState icon={Search} title="No capture matches these filters" text="The tally above counts every capture, whatever the filters." action="Clear the filters" onaction={unfilter} />
				{:else}
					<ul class="captures" aria-label="Captures, newest first">
						{#each rows as capture (capture.id)}
							<Capture {capture} busy={working === capture.id} onmark={mark} onnote={note} ondelete={(found) => (asking = { kind: 'one', capture: found })} />
						{/each}
					</ul>
					{#if next}
						<p class="more">
							<button class="btn sm" disabled={reading} onclick={older}>{reading ? 'Reading older captures…' : 'Load more'}</button>
							<span class="meta num">{rows.length.toLocaleString('en')} of {matching.toLocaleString('en')} shown, the newest first.</span>
						</p>
					{/if}
				{/if}
			</section>
		{/if}
	{:else if issue}
		<section class="panel">
			<EmptyState icon={AudioLines} tone="bad" title="The sound test could not be read" text={`The camera worker answered: ${issue}`} action="Try again" onaction={read} />
		</section>
	{:else if worker.issue}
		<section class="panel">
			<EmptyState icon={AudioLines} title="No captures to show" text="They are read from the camera worker, which is not answering." />
		</section>
	{:else}
		<section class="panel" aria-busy="true" aria-label="Loading the sound test">
			<Skeleton width="180px" height="20px" />
			<div class="wait first"><Skeleton width="55%" /><Skeleton width="70%" /><Skeleton width="40%" /></div>
		</section>
	{/if}
</div>

{#if asking?.kind === 'one'}
	<ConfirmDialog
		icon={Trash2} title={`Delete ${nameOf(asking.capture)}?`}
		text={['Its clip, its picture, its mark and its note are removed now.', 'This is permanent. It cannot be undone.']}
		confirm="Delete capture" onconfirm={remove} oncancel={() => (asking = null)}
	/>
{:else if asking?.kind === 'all'}
	<ConfirmDialog
		icon={Trash2} title={`Delete all ${many(total, 'capture')}?`}
		text={[
			`${total === 1 ? 'Its clip, picture, mark and note are' : 'Their clips, pictures, marks and notes are'} removed now, and the tally starts again.${key ? ' Every capture is deleted, not only those the filters show.' : ''}`,
			'This is permanent. It cannot be undone.'
		]}
		facts={clearFacts(counts, sound?.captures)}
		confirm={`Delete ${many(total, 'capture')}`} onconfirm={clear} oncancel={() => (asking = null)}
	/>
{/if}

<style>
	.stack { display: grid; gap: var(--gap); }
	.stack > :global(*) { min-width: 0; }
	.lead { max-width: 86ch; margin-bottom: 4px; }
	.foot { max-width: 86ch; margin-top: 10px; }
	.what > small.warn { color: #ffcf8a; }
	.wait { display: grid; gap: 12px; min-height: 96px; align-content: center; }
	.wait.first { margin-top: 14px; }

	/* The tally: a table on a wide page, a block per sound with its numbers named on a narrow one. */
	.tally { display: grid; font-size: 13px; color: var(--text); max-width: 760px; }
	.tally [role=row] { display: grid; grid-template-columns: minmax(120px, 1.6fr) repeat(5, minmax(0, 1fr)); align-items: baseline; gap: 4px 12px; padding: 7px 0; border-top: 1px solid var(--edge); }
	.tally .heads { border-top: 0; padding-top: 0; }
	.tally [role=columnheader] { font-size: 12px; font-weight: 600; color: var(--muted); text-align: right; }
	.tally [role=columnheader]:first-child { text-align: left; }
	.tally [role=rowheader] { font-weight: 580; color: var(--heading); }
	.tally [role=cell] { text-align: right; color: var(--secondary); }
	.tally .good { color: var(--mint); }
	.tally .bad { color: var(--danger); }
	.tally .none > * { color: var(--muted); font-weight: 500; }
	.tally .all { border-top-color: var(--strong-edge); }
	.tally .all [role=cell] { font-weight: 620; }

	.filters { display: flex; flex-wrap: wrap; align-items: flex-end; gap: 10px 12px; margin-bottom: 6px; }
	.filters .one { display: grid; gap: 4px; font-size: 12px; color: var(--muted); min-width: 0; }
	.filters select { min-width: 150px; }
	.captures { list-style: none; display: grid; container: captures / inline-size; }
	.issue { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px; }
	.more { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; padding-top: 12px; border-top: 1px solid var(--edge); }

	@media (max-width: 640px) {
		.tally [role=row] { grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 4px 8px; padding: 9px 0; align-items: end; }
		/* The headings are still read out; on the page each number has its name over it. */
		.tally .heads { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
		.tally .heads + [role=row] { border-top: 0; }
		.tally [role=rowheader] { grid-column: 1 / -1; }
		.tally [role=cell] { text-align: left; }
		.tally [role=cell]::before { content: attr(data-label); display: block; font-size: 11px; font-weight: 500; color: var(--muted); }
		.filters .one { flex: 1 1 100%; }
		.filters select { width: 100%; }
	}
	@media (max-width: 360px) {
		.tally [role=row] { grid-template-columns: repeat(3, minmax(0, 1fr)); }
	}
</style>
