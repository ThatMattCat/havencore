<script>
	// Known people: every profile the face service holds. The list is short,
	// so the search and the filters apply here; they live in the address.
	// Cards can be selected to give several profiles one access level.
	import { onMount, untrack } from 'svelte';
	import { goto } from '$app/navigation';
	import { page } from '$app/state';
	import ImageOff from '@lucide/svelte/icons/image-off';
	import { Images, Plus, RefreshCw, Search, ShieldCheck, TriangleAlert, UsersRound } from '$lib/icons';
	import { BULK_LIMITS, createPerson, faceImageUrl, getPerson, listDetections, listPeople, setAccessLevels } from '$lib/api';
	import * as selection from '$lib/bulk/selection.js';
	import { active, change, defaults, href, read } from '$lib/bulk/filters.js';
	import { run } from '$lib/bulk/runner.js';
	import { DIRECTORY, matchesPerson } from '$lib/people/filters.js';
	import { STOPPED, accessFacts, accessFailure, accessPlan, confirmAccess, plural, result, resultText, settle } from '$lib/people/actions.js';
	import { LEVELS, accessLabel, accessTone, ago, localCounts } from '$lib/people/words.js';
	import { report, withProgress } from '$lib/people/jobs.js';
	import BulkResult from '$lib/people/BulkResult.svelte';
	import ChipLine from '$lib/people/ChipLine.svelte';
	import PeopleHeader from '$lib/people/PeopleHeader.svelte';
	import PickCard from '$lib/people/PickCard.svelte';
	import SelectList from '$lib/people/SelectList.svelte';
	import ConfirmDialog from '$lib/ui/ConfirmDialog.svelte';
	import EmptyState from '$lib/ui/EmptyState.svelte';
	import FilterChips from '$lib/ui/FilterChips.svelte';
	import Skeleton from '$lib/ui/Skeleton.svelte';
	import StatusPill from '$lib/ui/StatusPill.svelte';
	import { fail, show } from '$lib/ui/toasts.svelte.js';

	const LOOKUPS = 6; // profiles whose picture and last sighting are read at a time

	let people = $state.raw([]);
	let lastSeen = $state({}); // person id -> time of the newest named sighting, or null
	let primary = $state({}); // person id -> id of the primary reference photo
	let loading = $state(true);
	let error = $state.raw(null); // { title, text }
	let creating = $state(false);
	let newName = $state('');
	let query = $state('');
	let input = $state();

	let picked = $state.raw(selection.none());
	let ask = $state.raw(null); // the selected profiles, while the access level is asked
	let level = $state('');
	let working = $state(false);
	let flaws = $state.raw({});
	let details = $state.raw(null);
	let generation = 0;

	const n = (value) => value.toLocaleString('en');
	// The filters live in the address, so a narrowed list can be reloaded.
	const values = $derived(read(DIRECTORY, page.url.searchParams));
	const link = $derived(href(DIRECTORY, values, page.url));
	const narrowed = $derived(active(DIRECTORY, values).length > 0);
	const shown = $derived(narrowed ? people.filter((person) => matchesPerson(person, values)) : people);
	const order = $derived(shown.map((person) => person.id));
	const nameOf = (id) => people.find((person) => person.id === id)?.name ?? id.slice(0, 8);

	async function refresh() {
		const request = ++generation;
		loading = true;
		error = null;
		try {
			const list = await listPeople();
			if (request !== generation) return;
			people = list;
			// A profile that is gone leaves the selection too.
			picked = selection.only(picked, list.map((person) => person.id));
			lookUp(list, request);
		} catch {
			if (request !== generation) return;
			people = [];
			error = { title: 'People could not be loaded', text: 'The face service did not answer. Nothing was changed.' };
		}
		loading = false;
	}

	// Each card's picture and last sighting arrive after the list, a few
	// profiles at a time. A card works without them.
	async function lookUp(list, request) {
		const queue = [...list];
		const next = async () => {
			for (let person = queue.shift(); person && request === generation; person = queue.shift()) {
				const { id } = person;
				await Promise.allSettled([
					getPerson(id).then((detail) => {
						const first = (detail.images ?? []).find((image) => image.is_primary);
						if (request === generation && first) primary[id] = first.id;
					}),
					listDetections({ person_id: id, visitors_only: true, limit: 1 }).then((rows) => {
						if (request === generation) lastSeen[id] = rows[0]?.captured_at ?? null;
					})
				]);
			}
		};
		await Promise.all(Array.from({ length: LOOKUPS }, next));
	}

	async function add(event) {
		event.preventDefault();
		const name = newName.trim();
		if (!name || creating) return;
		creating = true;
		try {
			const made = await createPerson({ name });
			newName = '';
			show(`Added ${name}. Reference photos are added on the profile.`, made?.id ? { action: { label: 'Open profile', run: () => goto(`/people/${made.id}`) } } : {});
		} catch (e) {
			fail(e.message?.startsWith('409:')
				? `${name} was not added: a profile with this name exists already.`
				: `${name} may not have been added: the face service did not confirm it. Check the list before trying again.`);
		}
		creating = false;
		await refresh();
	}

	function filter(patch) {
		let changed = values;
		for (const [key, value] of Object.entries(patch)) changed = change(DIRECTORY, changed, key, value);
		goto(href(DIRECTORY, changed, page.url), { replaceState: true, keepFocus: true, noScroll: true });
	}
	function clearFilters() {
		query = '';
		filter(defaults(DIRECTORY));
	}

	const groups = [
		{
			id: 'access', label: 'Access level',
			options: LEVELS.map((value) => ({ value, label: accessLabel(value), tone: { resident: 'var(--mint)', guest: 'var(--amber)', blocked: 'var(--danger)' }[value] ?? '#7d86a3', hollow: value === 'unknown' }))
		},
		{ id: 'photos', label: 'Reference photos', options: [{ value: 'some', label: 'With photos', icon: Images }, { value: 'none', label: 'No photos', icon: ImageOff }] }
	];
	const chosen = $derived(Object.fromEntries(['access', 'photos'].filter((key) => values[key]).map((key) => [key, [values[key]]])));
	const counts = $derived(localCounts(people, values, { access: LEVELS, photos: ['some', 'none'] }, matchesPerson));
	// One value for a filter: a second chip of a group replaces the first.
	function chips(wanted) {
		const patch = {};
		for (const key of ['access', 'photos']) {
			const now = wanted[key] ?? [];
			patch[key] = now.find((item) => item !== values[key]) ?? (now.includes(values[key]) ? values[key] : '');
		}
		filter(patch);
	}

	// A changed filter shows a different list, so it starts with nothing selected.
	// The search field keeps what was typed; the address holds the trimmed text.
	$effect(() => {
		link;
		const text = values.q;
		untrack(() => {
			picked = selection.none();
			flaws = {};
			if (text !== query.trim()) query = text;
		});
	});

	function searchKeys(event) {
		if (event.key !== 'Escape') return;
		if (query) {
			event.preventDefault();
			query = '';
			filter({ q: '' });
		} else input.blur();
	}
	// "/" goes to the search, unless a field, a menu or a dialog has the keys.
	function keys(event) {
		if (event.key !== '/' || event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey) return;
		const at = event.target;
		if (!(at instanceof Element) || at.closest('input:not([type=checkbox]), textarea, select, [contenteditable]:not([contenteditable=false])')) return;
		if (document.querySelector('dialog[open], .ui .pop')) return;
		event.preventDefault();
		input?.focus();
		input?.select();
	}

	// One level for the whole selection. The dialog says how many profiles
	// change from which level to which; those that have it already are left out.
	function askAccess() {
		if (working) return;
		const chosen = people.filter((person) => picked.ids.has(person.id));
		if (!chosen.length) return;
		level = '';
		ask = chosen;
	}
	const plan = $derived(ask ? accessPlan(ask, level) : null);
	const words = $derived(plan && level ? confirmAccess(plan.change.length, accessLabel(level)) : null);

	async function setLevels() {
		const job = plan;
		const to = level;
		const label = accessLabel(to);
		ask = null;
		working = true;
		flaws = {};
		const count = job.change.length;
		const outcome = settle(await withProgress(`Setting ${plural(count, 'profile')} to ${label}`, count, ({ progress, stopped }) => run(job.change, {
			size: BULK_LIMITS.people,
			key: (id) => id,
			progress,
			send: async (chunk) => (stopped()
				? chunk.map((id) => ({ id, ok: false, status: STOPPED }))
				: (await setAccessLevels(chunk, to)).results.map(({ id, status }) => ({ id, status, ok: status === 'updated' })))
		})));
		const said = result(outcome, { done: 'Set', one: 'profile', describe: accessFailure, suffix: ` to ${label}` });
		const done = outcome.results.filter((item) => item.ok).map((item) => item.id);
		flaws = Object.fromEntries(outcome.results.filter((item) => !item.ok).map((item) => [item.id, accessFailure(item.status)]));
		// What is done, or needed nothing, leaves the selection. The rest stays selected.
		picked = selection.without(picked, [...done, ...job.same]);
		working = false;
		report(resultText(said, { not: 'not changed', skipped: [{ count: job.same.length, why: `already ${label}` }] }), {
			clean: said.clean,
			details: said.failed.length ? () => (details = said) : null
		});
		await refresh();
	}

	onMount(refresh);
</script>

<svelte:window onkeydown={keys} />

<div class="ui people">
	<PeopleHeader title="People" subtitle="Known faces and their recent activity" />

	<div class="toolbar">
		<label class="search">
			<Search aria-hidden="true" />
			<input
				type="search" placeholder="Search by name" aria-label="Search people" autocomplete="off" spellcheck="false"
				bind:this={input} bind:value={query} oninput={() => filter({ q: query })} onkeydown={searchKeys}
			/>
			<kbd aria-hidden="true">/</kbd>
		</label>
		<form class="add" onsubmit={add}>
			<input class="field" type="text" aria-label="Name of a new person" placeholder="Name of a new person" maxlength="200" autocomplete="off" bind:value={newName} disabled={creating} />
			<button class="btn primary" type="submit" disabled={creating || !newName.trim()}><Plus aria-hidden="true" />{creating ? 'Adding…' : 'Add person'}</button>
		</form>
	</div>

	{#if people.length || narrowed || loading}
		<ChipLine label="People filters" dirty={narrowed} onclear={clearFilters} hold={loading && !people.length && !narrowed}>
			<FilterChips {groups} {chosen} {counts} label="People filters" onchange={chips} clear={false} />
		</ChipLine>
	{/if}

	{#snippet what()}
		{#if loading && !people.length}
			<Skeleton width="110px" height="14px" />
		{:else if !error}
			<span role="status">
				{#if narrowed}
					<strong>{n(shown.length)} of {n(people.length)} {people.length === 1 ? 'person' : 'people'}</strong> {shown.length === 1 ? 'matches' : 'match'}
				{:else}
					<strong>{n(people.length)} {people.length === 1 ? 'person' : 'people'}</strong>
				{/if}
			</span>
		{/if}
	{/snippet}
	{#snippet tools()}
		<button class="btn sm refresh" onclick={refresh} disabled={loading || working}><RefreshCw aria-hidden="true" /><span>Refresh</span></button>
	{/snippet}

	<SelectList
		ids={error ? [] : order} {picked} onpick={(changed) => (picked = changed)} noun="people" label="People"
		actions={[{ label: 'Access level', icon: ShieldCheck, run: askAccess }]} {flaws}
		busy={loading || working || !!ask} onclear={() => (flaws = {})} {what} {tools}
	>
		{#if error}
			<EmptyState icon={TriangleAlert} tone="bad" title={error.title} text={error.text} action="Try again" onaction={refresh} />
		{:else if loading && !people.length}
			<div class="cards" role="status" aria-busy="true" aria-label="Loading people">
				{#each [0.5, 0.7, 0.42, 0.6] as width}
					<div class="sk-card">
						<Skeleton width="76px" height="76px" radius="12px" />
						<span><Skeleton width="{width * 100}%" height="14px" /><Skeleton width="72px" height="20px" radius="8px" /><Skeleton width="{width * 130}%" height="11px" /></span>
					</div>
				{/each}
			</div>
		{:else if !people.length}
			<EmptyState icon={UsersRound} title="No people yet" text="Add a person by name above, then add reference photos on their profile." />
		{:else if !shown.length}
			<EmptyState icon={Search} title="No person matches" text={`The search and the filters look at ${people.length === 1 ? 'the one profile' : `all ${n(people.length)} profiles`}.`} action="Clear filters" onaction={clearFilters} />
		{:else}
			<div class="cards">
				{#each shown as p (p.id)}
					{@const photos = p.image_count ?? 0}
					<PickCard id={p.id} label={`Select ${p.name}`}>
						<a class="person" href={`/people/${p.id}`}>
							<span class="avatar">
								{#if primary[p.id]}
									<img src={faceImageUrl(primary[p.id])} alt="" loading="lazy" />
								{:else}
									<span class="initial" aria-hidden="true">{p.name[0]?.toUpperCase() ?? '?'}</span>
								{/if}
							</span>
							<span class="body">
								<span class="name">{p.name}</span>
								<StatusPill tone={accessTone(p.access_level)}>{accessLabel(p.access_level)}</StatusPill>
								<span class="meta num">
									<span class:warn={!photos}>{photos ? plural(photos, 'reference photo') : 'No reference photos'}</span>
									{#if p.id in lastSeen}<span>{lastSeen[p.id] ? `last seen ${ago(lastSeen[p.id])}` : 'never seen'}</span>{/if}
								</span>
							</span>
						</a>
					</PickCard>
				{/each}
			</div>
		{/if}
	</SelectList>
</div>

{#if ask}
	<ConfirmDialog
		icon={ShieldCheck} danger={false} title={`Change the access level of ${plural(ask.length, 'profile')}?`}
		text={!level ? 'Choose the level that every selected profile gets. Notes and photos stay as they are.'
			: words && plan.change.length ? words.lines : `${ask.length === 1 ? 'This profile is' : `All ${n(ask.length)} selected profiles are`} ${accessLabel(level)} already. Nothing would change.`}
		facts={accessFacts(plan, level, accessLabel)}
		confirm={level && plan.change.length ? words.confirm : 'Set access level'} busy={!level || !plan.change.length}
		onconfirm={setLevels} oncancel={() => (ask = null)}
	>
		<div class="seg levels" role="group" aria-label="New access level">
			{#each LEVELS as value}
				<button aria-pressed={level === value} onclick={() => (level = value)}>{accessLabel(value)}</button>
			{/each}
		</div>
	</ConfirmDialog>
{/if}
{#if details}
	<BulkResult result={details} describe={nameOf} onclose={() => (details = null)} />
{/if}

<style>
	.people { overflow-wrap: anywhere; }
	.toolbar { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; margin-bottom: 12px; }
	.search { flex: 1 1 220px; max-width: 320px; display: flex; align-items: center; gap: 10px; height: 38px; padding: 0 10px 0 12px; border-radius: 12px; background: var(--panel); border: 1px solid var(--edge); color: var(--muted); cursor: text; }
	.search:focus-within { border-color: var(--accent); box-shadow: 0 0 0 3px #997dff16; }
	.search :global(svg) { width: 16px; height: 16px; flex: none; }
	.search input { flex: 1; min-width: 0; background: none; border: 0; outline: 0; color: var(--heading); font-size: 14px; }
	.search input::-webkit-search-cancel-button { display: none; }
	kbd { font: 500 11px 'DM Sans Variable', system-ui, sans-serif; border: 1px solid var(--strong-edge); border-radius: 5px; padding: 1px 6px; }
	.add { display: flex; gap: 8px; margin-left: auto; min-width: 0; }
	.add .field { width: 230px; min-width: 0; }
	.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 300px), 1fr)); gap: 10px; padding: 12px; }
	.sk-card { display: grid; grid-template-columns: 76px minmax(0, 1fr); gap: 14px; align-items: center; padding: 12px; border: 1px solid var(--edge); border-radius: var(--radius-card); }
	.sk-card span { display: grid; gap: 9px; }
	.person { flex: 1 1 100%; min-width: 0; display: flex; align-items: center; gap: 14px; border-radius: 8px; }
	.avatar { flex: none; width: 76px; height: 76px; border-radius: 12px; overflow: hidden; display: grid; place-items: center; background: var(--panel); border: 1px solid var(--edge); }
	.avatar img { width: 100%; height: 100%; object-fit: cover; display: block; }
	.initial { font-size: 30px; font-weight: 650; color: var(--strong-edge); }
	.body { flex: 1; min-width: 0; display: flex; flex-direction: column; align-items: flex-start; gap: 6px; }
	.name { font-size: 14px; font-weight: 620; color: var(--heading); letter-spacing: -.01em; }
	.person:hover .name { color: var(--accent); text-decoration: underline; }
	.body .meta { display: flex; flex-wrap: wrap; gap: 2px 12px; font-size: 12px; }
	.levels { margin-top: 14px; }
	@media (max-width: 820px) {
		/* One action: there is room for its name beside the icon. */
		.people :global(.bulkbar .actions .btn:not(.danger) span) { position: static; width: auto; height: auto; overflow: visible; clip-path: none; }
	}
	@media (max-width: 640px) {
		.search { flex-basis: 100%; max-width: none; height: 44px; }
		.search input { font-size: 16px; }
		kbd { display: none; }
		.add { flex: 1 1 100%; margin-left: 0; }
		.add input.field { flex: 1; width: auto; font-size: 16px; }
		.levels { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); }
		.levels button { min-height: 44px; }
		/* The heading keeps one line: Refresh is its icon. */
		.refresh { min-width: 44px; padding-inline: 0; }
		.refresh span { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
		.cards { padding: 10px; }
	}
</style>
