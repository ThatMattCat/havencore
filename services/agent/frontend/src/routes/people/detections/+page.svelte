<script>
	// Face events: everything the face service stored, newest first. The
	// filters are in the address and are applied by the service, which also
	// counts what each chip would show. Cards can be selected for a bulk
	// label, ignore, undo or delete ($lib/people/DetectionBulk).
	import { untrack } from 'svelte';
	import { goto } from '$app/navigation';
	import { page } from '$app/state';
	import CircleHelp from '@lucide/svelte/icons/circle-question-mark';
	import UserRoundX from '@lucide/svelte/icons/user-round-x';
	import { Cctv, RefreshCw, ScanFace, Search, SlidersHorizontal, TriangleAlert, UserRoundCheck, UserRoundSearch, UsersRound } from '$lib/icons';
	import { BULK_LIMITS, detectionFacets, listPeople, matchingDetections, pageDetections } from '$lib/api';
	import { activityStatus, activityTitle, needsReview, noFace } from '$lib/detections';
	import { namedMatch } from '$lib/faceReview';
	import * as selection from '$lib/bulk/selection.js';
	import { active, change, defaults, href, read } from '$lib/bulk/filters.js';
	import { HISTORY, historyQuery, pageSize } from '$lib/people/filters.js';
	import { cameraName, facetQueries, historyCounts, moreSummary, statusTone, whoOf, zeroed } from '$lib/people/words.js';
	import ChipLine from '$lib/people/ChipLine.svelte';
	import DetectionBulk from '$lib/people/DetectionBulk.svelte';
	import FormChip from '$lib/people/FormChip.svelte';
	import MoreFilters from '$lib/people/MoreFilters.svelte';
	import PeopleHeader from '$lib/people/PeopleHeader.svelte';
	import PickCard from '$lib/people/PickCard.svelte';
	import FaceReview from '$lib/components/FaceReview.svelte';
	import DetectionPhoto from '$lib/components/DetectionPhoto.svelte';
	import { remembers } from '$lib/ui/chips.js';
	import EmptyState from '$lib/ui/EmptyState.svelte';
	import FilterChips from '$lib/ui/FilterChips.svelte';
	import IdentityChip from '$lib/ui/IdentityChip.svelte';
	import Skeleton from '$lib/ui/Skeleton.svelte';
	import StatusPill from '$lib/ui/StatusPill.svelte';
	import { show } from '$lib/ui/toasts.svelte.js';

	let detections = $state.raw([]);
	// Rows the filters match. null from an older face service: it has no
	// paging, ignores the newer filters and sends no row versions.
	let total = $state(null);
	let next = $state(null);
	let loading = $state(true);
	let adding = $state(false);
	let error = $state.raw(null); // { title, text, action }
	let selected = $state.raw(null);
	let picked = $state.raw(selection.none());
	let ready = $state({});
	let failed = $state({});
	let people = $state.raw([]);
	let facets = $state.raw(null); // { state, outcome, camera, person }: counts beside the chips
	let seen = $state.raw([]); // every camera a count has named
	let asked = false;
	const reviewable = (d) => needsReview(d) && !failed[d.id];
	const count = $derived(detections.filter(reviewable).length);
	// The filters live in the address, so a filtered list can be reloaded.
	const values = $derived(read(HISTORY, page.url.searchParams));
	const link = $derived(href(HISTORY, values, page.url));
	const paged = $derived(total !== null);
	// Until the first answer the page shows the chips of a current face service, so the row is
	// not laid out anew when it answers. An older service takes the extra chips away once.
	let answered = $state(false);
	let counted = $state(false); // the counts have arrived, or it is known that none will
	const full = $derived(paged || !answered);
	const selectable = $derived(paged ? detections.filter((d) => Number.isSafeInteger(d.revision)) : []);
	const narrowed = $derived(active(HISTORY, values, ['limit']).length > 0);
	let revision = 0;
	const FIRST_COUNTS_MS = 400; // how long the first cards wait for the counts
	// A first visit in a browser that has never shown the page: no count's
	// width is remembered, and three-digit counts can take the chips from one
	// row to two. The chips then wait, as a line of the same height, until
	// their counts are here or the first cards are, so they are laid out once.
	let holding = $state(!remembers('face-events'));
	$effect(() => {
		if (counted || answered || error) holding = false;
	});
	let uncounted = 0; // the read whose list said that there are no counts to show (an older service, or no answer)

	const n = (value) => value.toLocaleString('en');

	async function refresh(cursor) {
		const current = ++revision;
		const query = { limit: pageSize(values), ...historyQuery(values) };
		if (cursor) adding = true;
		else {
			loading = true;
			error = null;
			failed = {};
			ready = {};
		}
		// The counts are asked for beside the list, not after it: the chips then
		// have their numbers when the cards arrive, and the row of chips is laid
		// out once. An older face service refuses them, which costs one request.
		const counts = cursor ? null : loadCounts(current);
		try {
			const result = await pageDetections(cursor ? { ...query, cursor } : query);
			if (current !== revision) return;
			// The first cards of a visit wait a moment for the counts, so the
			// chips and the list under them are laid out once, whichever answers first.
			if (counts && !answered && result.total !== null) {
				await Promise.race([counts, new Promise((done) => setTimeout(done, FIRST_COUNTS_MS))]);
				// The chips take their rows first, the cards the frame after: two small steps, not one large one.
				if (counted) await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)));
				if (current !== revision) return;
			}
			const seen = new Set(cursor ? detections.map((d) => d.id) : []);
			detections = cursor ? [...detections, ...result.rows.filter((d) => !seen.has(d.id))] : result.rows;
			total = result.total;
			answered = true;
			next = result.next;
			// An older service: it has no counts, whatever it answered to the question.
			if (result.total === null) { uncounted = current; facets = null; counted = true; }
		} catch {
			if (current === revision) {
				if (!cursor) uncounted = current;
				if (cursor) error = { title: 'The next events could not be loaded', text: 'The face service did not answer. Nothing was changed.', action: 'Try again' };
				else {
					detections = [];
					counted = true;
					error = { title: 'Face events could not be loaded', text: 'The face service did not answer. Nothing was changed.', action: 'Try again' };
				}
			}
		}
		if (current === revision) loading = adding = false;
	}

	// The count beside each chip: what it would show with the other groups as
	// they are. The list works without them.
	async function loadCounts(current) {
		if (!asked) {
			asked = true;
			listPeople().then((list) => (people = list), () => (asked = false));
		}
		const queries = facetQueries(values);
		const replies = new Map();
		await Promise.allSettled([...new Set(Object.values(queries))].map(async (key) => replies.set(key, await detectionFacets(JSON.parse(key)))));
		if (current !== revision || uncounted === current) return;
		counted = true;
		// A camera stays in the menu when the other filters leave it nothing.
		seen = [...new Set([...seen, ...[...replies.values()].flatMap((reply) => Object.keys(reply?.cameras ?? {}))])];
		facets = historyCounts(Object.fromEntries(Object.entries(queries).map(([group, key]) => [group, replies.get(key) ?? null])));
	}

	function filter(patch) {
		let changed = values;
		for (const [key, value] of Object.entries(patch)) changed = change(HISTORY, changed, key, value);
		goto(href(HISTORY, changed, page.url), { replaceState: true, keepFocus: true, noScroll: true });
	}
	const clearFilters = () => filter({ ...defaults(HISTORY), limit: values.limit });

	const STATES = [
		{ value: 'auto', label: 'Automatic', tone: '#7d86a3' },
		{ value: 'confirmed', label: 'Confirmed', tone: 'var(--mint)' },
		{ value: 'rejected', label: 'Ignored', tone: '#7d86a3', hollow: true },
		{ value: 'pending', label: 'Pending', tone: 'var(--amber)' }
	];
	const OUTCOMES = [
		{ value: 'identified', label: 'Identified', icon: UserRoundCheck },
		{ value: 'unknown', label: 'Unmatched', icon: UserRoundSearch },
		{ value: 'uncertain', label: 'Uncertain', icon: CircleHelp },
		{ value: 'no_face', label: 'No usable face', icon: UserRoundX }
	];
	// Cameras come from the counts, or from the rows of an older service.
	const cameras = $derived.by(() => {
		const has = (id) => facets?.camera?.[id] ?? 0;
		const ids = facets?.camera ? [...seen].sort((a, b) => has(b) - has(a) || a.localeCompare(b))
			: [...new Set(detections.map((d) => d.camera))].sort();
		if (values.camera && !ids.includes(values.camera)) ids.unshift(values.camera);
		return ids.map((id) => ({ value: id, label: cameraName(id) }));
	});
	const persons = $derived.by(() => {
		const seen = (id) => facets?.person?.[id] ?? 0;
		const list = [...people].sort((a, b) => seen(b.id) - seen(a.id) || a.name.localeCompare(b.name))
			.map((person) => ({ value: person.id, label: person.name, icon: UserRoundCheck }));
		if (values.person && !list.some((option) => option.value === values.person)) list.unshift({ value: values.person, label: 'Profile ' + values.person.slice(0, 8), icon: UserRoundCheck });
		return [{ value: 'named', label: 'Anyone with a name', icon: UsersRound }, { value: 'unnamed', label: 'No name', icon: UserRoundSearch }, ...list];
	});
	const groups = $derived([
		{ id: 'state', label: 'Review state', options: STATES },
		...(full ? [{ id: 'outcome', label: 'Outcome', options: OUTCOMES }] : []),
		...(full ? [{ id: 'person', label: 'Person', menu: true, icon: UsersRound, options: persons, note: 'A profile that has no events here shows 0.' }] : []),
		{ id: 'camera', label: 'Camera', menu: true, icon: Cctv, options: cameras }
	]);
	const chosen = $derived(Object.fromEntries(Object.entries({
		state: values.state, outcome: values.outcome, camera: values.camera, person: values.person || values.who
	}).filter(([, value]) => value).map(([group, value]) => [group, [value]])));

	const counts = $derived(facets && { ...facets, person: zeroed(facets.person, persons), camera: zeroed(facets.camera, cameras) });

	// The service takes one value per filter, so a second choice in a group
	// replaces the first.
	function chips(wanted) {
		const patch = {};
		for (const group of ['state', 'outcome', 'camera', 'person']) {
			const before = chosen[group]?.[0] ?? '';
			const now = wanted[group] ?? [];
			const value = now.find((item) => item !== before) ?? (now.includes(before) ? before : '');
			if (group !== 'person') patch[group] = value;
			else Object.assign(patch, value === 'named' || value === 'unnamed' ? { who: value, person: '' } : { who: '', person: value });
		}
		filter(patch);
	}

	function formatTime(iso) {
		if (!iso) return '';
		const d = new Date(iso);
		return `${d.toLocaleDateString()} ${d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }).replaceAll(' ', '\u00a0')}`;
	}

	function formatDemographic(d) {
		// Informational only — InsightFace estimates from the genderage
		// submodel. Hidden when no face was detected (no_face events).
		if (d.age == null && !d.sex) return null;
		const parts = [];
		if (d.sex) parts.push(d.sex);
		if (d.age != null) parts.push(`~${d.age}`);
		return parts.join(' ');
	}

	function reviewed(result, issue) {
		selected = null;
		if (issue) {
			detections = [];
			error = { title: 'Check the list again', text: issue, action: 'Check again' };
		} else {
			refresh();
			show(result);
		}
	}

	// A changed filter is a different list, so it starts with nothing selected.
	$effect(() => {
		link;
		untrack(() => {
			picked = selection.none();
			refresh();
		});
	});
</script>

<div class="ui people">
	<PeopleHeader title="Face events" subtitle="The face service keeps poor views here." />

	<ChipLine label="Face event filters" dirty={narrowed} onclear={clearFilters} hold={holding}>
		<FilterChips {groups} {chosen} {counts} pending={!counted} remember="face-events" label="Face event filters" onchange={chips} clear={false} />
		{#if full}
			<FormChip label="More" icon={SlidersHorizontal} summary={moreSummary(values)}>
				<MoreFilters {values} onchange={filter} sizes />
			</FormChip>
		{/if}
	</ChipLine>

	{#snippet what()}
		{#if loading}
			<Skeleton width="170px" height="14px" />
		{:else if !error}
			<span role="status">
				<strong>{paged && total > detections.length ? `${n(detections.length)} of ${n(total)}` : n(detections.length)} {detections.length === 1 && !(paged && total > 1) ? 'event' : 'events'}</strong>{narrowed ? ((paged ? total : detections.length) === 1 ? ' matches' : ' match') : ''}
				· {n(count)} {count === 1 ? 'needs' : 'need'} review
			</span>
		{/if}
	{/snippet}
	{#snippet tools()}
		<button class="btn sm refresh" onclick={() => refresh()} disabled={loading}><RefreshCw aria-hidden="true" /><span>Refresh</span></button>
	{/snippet}

	<DetectionBulk
		rows={loading || error ? [] : selectable} open={reviewable} {picked} onpick={(changed) => (picked = changed)}
		noun="events" label="Face events" {total} busy={adding || loading}
		matching={() => matchingDetections({ ...historyQuery(values), limit: BULK_LIMITS.matching })}
		ondone={() => refresh()} {what} {tools}
	>
		{#if error}
			<EmptyState icon={TriangleAlert} tone="bad" title={error.title} text={error.text} action={error.action} onaction={() => refresh()} />
		{:else if loading}
			<div class="cards" role="status" aria-busy="true" aria-label="Loading face events">
				{#each [0.7, 0.55, 0.62, 0.5, 0.66, 0.58] as width}
					<div class="sk-card">
						<Skeleton width="120px" height="90px" radius="6px" />
						<span><Skeleton width="{width * 100}%" height="14px" /><Skeleton width="{width * 70}%" height="12px" /><Skeleton width="{width * 120}%" height="10px" /></span>
					</div>
				{/each}
			</div>
		{:else if detections.length === 0 && narrowed}
			<EmptyState icon={Search} title="No event matches" text="The filters look at every stored face event." action="Clear filters" onaction={clearFilters} />
		{:else if detections.length === 0}
			<EmptyState icon={ScanFace} title="No face events yet" text="An event is stored each time a camera looks for a face." />
		{:else}
			{#if detections.some((d) => d.review_eligible == null)}
				<p class="note">Some events lack review information and appear only in Face events.</p>
			{/if}
			{#if !paged}
				<p class="note">This face service is older. Update it to select events and to filter by person, date or quality.</p>
			{/if}
			<div class="cards">
				{#each detections as d (d.id)}
					{@const review = reviewable(d)}
					{@const title = activityTitle(d)}
					<PickCard id={d.id} label={`Select ${title}, ${cameraName(d.camera)}, ${formatTime(d.captured_at)}`}>
						<DetectionPhoto event={d} onready={() => (ready[d.id] = true)} onmissing={() => (failed[d.id] = true)} />
						<div class="body">
							{#if d.person_id}
								<a href={`/people/${d.person_id}`} class="name">{title}</a>
							{:else}
								<span class="name">{title}</span>
							{/if}
							<div class="line">
								<IdentityChip who={whoOf(d, noFace(d))} bare />
								<StatusPill tone={statusTone(d, review)}>{activityStatus(d, review)}</StatusPill>
							</div>
							<div class="line where">
								<span class="cam">{cameraName(d.camera)}</span>
								<span class="time num">{formatTime(d.captured_at)}</span>
							</div>
							{#if !noFace(d)}
								<div class="line meta num">
									{#if d.confidence != null}
										<span>Match score {d.confidence.toFixed(2)}</span>
									{/if}
									{#if d.quality_score != null}
										<span>Quality {d.quality_score.toFixed(2)}</span>
									{/if}
									{#if formatDemographic(d)}
										<span title="InsightFace estimate — display only">{formatDemographic(d)}</span>
									{/if}
									{#if d.embedding_contributed}
										<span class="contrib">Reference added</span>
									{/if}
								</div>
							{/if}
							{#if (review && ready[d.id]) || namedMatch(d) || (d.review_eligible === false && d.review_state === 'rejected')}
								<button class="btn sm inspect" onclick={() => (selected = d)}>
									{d.review_state === 'rejected' || d.snapshot_available === false ? 'Check for undo' : 'Review face'}
								</button>
							{:else if review}
								<!-- The button's place while the photo loads, so the card does not grow under the pointer. -->
								<span class="btn sm inspect hold" aria-hidden="true"></span>
							{/if}
						</div>
					</PickCard>
				{/each}
			</div>
			{#if next}
				<div class="foot">
					<span class="meta num">{n(detections.length)} of {n(total)} loaded</span>
					<button class="btn" disabled={adding} onclick={() => refresh(next)}>{adding ? 'Loading…' : 'Load more'}</button>
				</div>
			{/if}
		{/if}
	</DetectionBulk>
</div>

{#if selected}
	<FaceReview event={selected} onclose={() => (selected = null)} onresult={reviewed} />
{/if}

<style>
	.people { overflow-wrap: anywhere; }
	.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 400px), 1fr)); gap: 10px; padding: 12px; }
	.sk-card { display: grid; grid-template-columns: 120px minmax(0, 1fr); gap: 14px; align-items: center; padding: 12px; border: 1px solid var(--edge); border-radius: var(--radius-card); }
	.sk-card span { display: grid; gap: 9px; }
	.note { padding: 10px 16px 0; font-size: 13px; line-height: 1.5; color: var(--muted); }
	.body { flex: 1 1 11rem; min-width: 0; display: flex; flex-direction: column; justify-content: center; align-items: flex-start; gap: 6px; }
	.name { font-size: 14px; font-weight: 620; color: var(--heading); letter-spacing: -.01em; }
	a.name:hover { color: var(--accent); text-decoration: underline; }
	.line { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px; font-size: 13px; color: var(--secondary); max-width: 100%; }
	.where { gap: 4px 10px; }
	.cam { color: var(--text); font-weight: 520; }
	.time { color: var(--muted); font-size: 12.5px; }
	.meta { gap: 2px 12px; font-size: 12px; color: var(--muted); }
	.contrib { color: var(--mint); }
	.inspect { margin-top: 2px; }
	.hold { visibility: hidden; }
	/* The name is a link to the profile: to the touch it is 44 px tall, over the card's own padding and the line below. */
	@media (max-width: 640px), (hover: none) and (pointer: coarse) {
		a.name { position: relative; }
		a.name::after { content: ''; position: absolute; inset: -13px -8px; }
	}
	.foot { display: flex; flex-wrap: wrap; align-items: center; justify-content: center; gap: 8px 14px; padding: 6px 12px 16px; }
	@media (max-width: 640px) {
		/* The heading keeps one line: Refresh is its icon. */
		.refresh { min-width: 44px; padding-inline: 0; }
		.refresh span { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
		.cards { padding: 10px; }
		.sk-card { grid-template-columns: 28% minmax(0, 1fr); }
	}
</style>
