<script>
	import { onMount, tick } from 'svelte';
	import { AudioLines, Cctv, ChevronDown, CircleAlert, PawPrint, RefreshCw, Settings2, UserRound } from '$lib/icons';
	import { reviewCommand, verifiedReceipt } from '$lib/faceReview';
	import { listPeople } from '$lib/api';
	import { day, time, span, sounds, title, label, report, request, readPage, refreshedHistory, readVisit, summary } from './visits';
	import Visit from './Visit.svelte';
	import Recap from './Recap.svelte';

	const defaults = {label:'', since:'', until:'', zone:'', direction:'', person_id:'', outcome:''};
	const zone = Intl.DateTimeFormat().resolvedOptions().timeZone;
	let filters = $state({...defaults});
	let more = $state(false);
	let gallery = $state(false);
	let camera = $state('');
	let access = $state(null);
	let people = $state([]);
	let rows = $state([]);
	let next = $state(null);
	let selected = $state('');
	let detail = $state(null);
	let busy = $state('');
	let error = $state('');
	let note = $state('');
	let heading;
	let active;
	let directory;
	let query;
	let pages = 1;
	let updating = $state(false);
	let paused = $state(false);
	let invalidRange = $derived(filters.since && filters.until && filters.since >= filters.until);
	let invalidZone = $derived(filters.zone && !/^[a-z][a-z0-9_]{0,47}$/.test(filters.zone));

	function begin(action, keep = false) {
		active?.abort();
		active = new AbortController();
		busy = action;
		updating = false;
		error = note = '';
		if (!keep) {
			detail = null;
			selected = '';
		}
		return active.signal;
	}

	function clear() {
		gallery = false;
		active?.abort();
		directory?.abort();
		rows = people = [];
		next = detail = access = query = null;
		updating = false;
		pages = 1;
		selected = camera = busy = error = note = '';
		filters = {...defaults};
	}

	function accessDenied() {
		clear();
		error = 'Visit access denied. Check dashboard access and refresh.';
		focusHeading();
	}

	function stale() {
		clear();
		error = 'Visit changed or unavailable. Refresh for current activity.';
		focusHeading();
	}

	function stalePlayback() {
		if (!report(detail)) return stale();
		// Playback has already discarded the invalid page or recording.
		// Reconcile the visit once, without replaying a request or edit.
		if (!updating) refresh('Playback changed. Check the current visit.');
	}

	function pause() {
		paused = true;
		clear();
	}

	onMount(() => {
		if (document.hidden) pause();
		else refresh();
		return clear;
	});

	// Only watch an open two-pass report, including a closed one. A new
	// navigation, filter, write or explicit refresh supersedes the read.
	$effect(() => {
		if (!report(detail) || busy || updating) return;
		const timer = setTimeout(() => refresh('', detail, true), 10000);
		return () => clearTimeout(timer);
	});

	async function focusHeading() {
		await tick();
		heading?.focus();
	}

	// A slow or unavailable face directory must not delay history, stop
	// playback or leave an edit confirmation waiting for profile names.
	async function names() {
		directory?.abort();
		directory = new AbortController();
		const {signal} = directory;
		const result = await listPeople(signal).catch(() => []);
		if (!signal.aborted) people = result;
	}

	function toggleRecap() {
		query = null;
		pages = 1;
		begin('');
		rows = [];
		next = null;
		if (gallery) {
			gallery = false;
			refresh();
		} else {
			gallery = true;
		}
		focusHeading();
	}

	function submitted() {
		const params = new URLSearchParams({camera, limit: '25'});
		for (const [key, value] of Object.entries(filters)) {
			if (value) params.set(key, ['since','until'].includes(key) ? new Date(value).toISOString() : value);
		}
		return params;
	}

	function showNames(visit) {
		if (more || visit?.observations.some(row => row.face?.person_id) || visit?.evidence.some(e => e.review)) names();
		else {
			directory?.abort();
			people = [];
		}
	}

	async function refresh(message = '', source = detail, automatic = false) {
		paused = false;
		const signal = begin(source ? '' : 'refresh', !!source);
		updating = !!source;
		if (updating && !automatic) note = 'Refreshing visit…';
		const timeout = AbortSignal.any([signal, AbortSignal.timeout(12000)]);
		try {
			const catalog = await request('/access', timeout);
			if (signal.aborted) return;
			if (!catalog.visit_cameras.length) {
				clear();
				access = catalog;
				if (source) focusHeading();
				return;
			}
			const current = source?.camera || query?.get('camera');
			if (current && !catalog.visit_cameras.includes(current)) return accessDenied();
			access = catalog;
			if (!catalog.visit_cameras.includes(camera)) camera = current || catalog.visit_cameras[0];
			if (!gallery && !query) query = submitted();

			const history = gallery ? null : await refreshedHistory(query, pages, source, timeout);
			const visit = gallery ? await readVisit(source, timeout) : history.visit;
			if (signal.aborted) return;
			const focused = document.activeElement;
			const inside = focused?.closest('article.expanded');
			const changed = visit && visit.revision !== source.revision;
			rows = gallery ? [summary(visit)] : history.rows;
			next = history?.next ?? null;
			pages = history?.pages ?? 1;
			detail = visit;
			selected = visit?.visit_id ?? '';
			if (!automatic || changed || !visit) showNames(visit);
			if (source && !visit) note = 'Visit no longer in these results.';
			else if (changed) note = 'Visit updated. ' + (report(visit)?.name || 'Report') + ' · Revision ' + visit.revision + '.';
			else if (!automatic) note = message || (visit ? 'Visit refreshed.' : '');
			await tick();
			if (!signal.aborted && inside && !focused.isConnected && document.activeElement === document.body) {
				if (visit) document.getElementById('visit-' + selected)?.focus();
				else focusHeading();
			}
		} catch (e) {
			if (signal.aborted) return;
			if ([401,403].includes(e.status)) return accessDenied();
			if ([404,409].includes(e.status)) return stale();
			clear();
			error = e.status === 400 ? 'History changed. Refresh to start again.'
				: 'Visit history is unavailable. Check the camera service and dashboard connection.';
			focusHeading();
		} finally {
			if (!signal.aborted) {
				busy = '';
				updating = false;
			}
		}
	}

	// Keep the submitted query and opaque cursor together across page boundaries.
	async function load(append) {
		const signal = begin(append ? 'more' : 'list', append);
		if (!append) {
			query = submitted();
			pages = 0;
			rows = [];
			next = null;
		}
		try {
			const page = await readPage(query, append ? next : null, signal);
			if (signal.aborted) return;
			const index = rows.length;
			const combined = [...rows, ...page.items];
			if (new Set(combined.map(row => row.visit_id)).size !== combined.length) return stale();
			rows = combined;
			pages++;
			next = page.next;
			busy = '';
			if (append && page.items.length) {
				await tick();
				if (!signal.aborted) document.getElementById('visit-' + rows[index]?.visit_id)?.focus();
			}
		} catch (e) {
			if (signal.aborted) return;
			if ([401,403].includes(e.status)) return accessDenied();
			clear();
			error = e.status === 400 ? 'History changed. Refresh to start again.' : 'Could not load visits. Refresh to try again.';
		}
	}

	async function open(row, link) {
		const closing = selected === row.visit_id && !link;
		const signal = begin(closing ? '' : 'detail');
		if (closing) {
			if (gallery) { rows = []; focusHeading(); }
			return;
		}
		selected = row.visit_id;
		try {
			const visit = await readVisit(row, signal);
			if (signal.aborted) return;
			if (link) {
				// Recheck the original route, even if the local revision hasn't changed.
				const fresh = await request(link.from, signal);
				if (signal.aborted) return;
				if (![fresh,visit].every(v => v.links.some(l => l.route_id === link.route_id &&
					l.departure.observation_id === link.departure.observation_id &&
					l.arrival.observation_id === link.arrival.observation_id &&
					l.departure.visit_id === link.departure.visit_id && l.arrival.visit_id === link.arrival.visit_id))) throw new Error();
				gallery = false;
				camera = row.camera;
				filters = {...defaults};
				query = submitted();
				pages = 1;
				rows = [summary(visit)];
				next = null;
			} else if (!gallery && query.size > 2 && row.revision !== visit.revision) {
				return refresh('', visit);
			} else {
				rows = gallery ? [summary(visit)] : rows.map(item => item.visit_id === selected ? summary(visit) : item);
			}
			showNames(visit);
			detail = visit;
			busy = '';
			await tick();
			if (!signal.aborted) document.getElementById('visit-' + selected)?.focus();
		} catch (e) {
			if (signal.aborted) return;
			if ([401,403].includes(e.status)) return accessDenied();
			clear();
			error = 'Visit or route unavailable. Refresh for current activity.';
			focusHeading();
		}
	}

	async function reviewFace(item, person) {
		const source = detail;
		const face = source.observations.find(o => o.id === item.observation_id)?.face;
		if (source.state !== 'closed' || !face || !item.review || !source.evidence.includes(item) || !(Date.parse(item.expires_at) > Date.now())) return;
		const action = person ? (face.person_id ? 'correct' : 'label') : 'dismiss';
		const before = {id:item.evidence_id, revision:item.review.revision, evidence_id:item.review.proof,
			person_id:face.person_id ?? null, actions:[action], embedding_contributed:false};
		gallery = false;
		const signal = begin('save');
		rows = [];
		next = null;
		try {
			const command = reviewCommand(before, action, person);
			const path = '/' + source.visit_id + '/reviews/' + item.evidence_id + '?camera=' + source.camera;
			const receipt = await request(path, signal, command);
			if (signal.aborted) return;
			if (!verifiedReceipt(before, command, person?.name ?? null, receipt)) throw new Error();
			const fresh = await readVisit(source, signal);
			if (signal.aborted) return;
			const saved = fresh.observations.find(o => o.id === item.observation_id)?.face;
			if (saved?.reason !== (person ? 'owner_label' : 'dismissed') || saved.person_id !== person?.id) throw new Error();
			camera = source.camera;
			filters = {...defaults};
			query = submitted();
			pages = 1;
			rows = [summary(fresh)];
			detail = fresh;
			selected = fresh.visit_id;
			busy = '';
			note = person ? 'Label saved. No reference photo added.' : 'Face dismissed. History refreshed.';
		} catch (e) {
			if (signal.aborted) return;
			if ([401,403].includes(e.status)) return accessDenied();
			clear();
			error = e.status === 409 ? 'This review changed. Refresh and check the current photo.'
				: 'Review could not be confirmed. Refresh and check history before trying again.';
		}
		focusHeading();
	}

	async function save(change) {
		gallery = false;
		const source = detail;
		const signal = begin('save');
		rows = [];
		next = null;
		try {
			await request('/' + source.visit_id + '/move', signal, {
				schema_version: 1, camera: source.camera, expected: source.revision, ...change
			});
			if (signal.aborted) return;
			camera = source.camera;
			filters = {...defaults};
			query = null;
			pages = 1;
			await refresh(change.action === 'split' ? 'Visit split. History refreshed.' : 'Visits merged. History refreshed.');
		} catch (e) {
			if (signal.aborted) return;
			clear();
			error = e.status === 409 ? 'A visit changed. Refresh and review both visits before editing again.'
				: e.status === 422 ? 'These visits cannot be grouped. Check the recording session and time span.'
				: e.status === 403 ? 'Editing is unavailable. Refresh to check access.'
				: 'Save could not be confirmed. Refresh and check history before making another change.';
		}
		focusHeading();
	}
</script>

<svelte:document onvisibilitychange={() => { if (document.hidden) pause(); }} />
<svelte:window onpagehide={pause} />

<div class="activity">
	<header>
		<div>
			<h1 tabindex="-1" bind:this={heading}>Camera visits</h1>
			<p>Local time ({zone}) · Face service reviews are in People → Face events.</p>
		</div>
		<div class="toolbar">
			{#if access?.visit_cameras.length}
				<button class="control" disabled={!!busy || (!gallery && (invalidRange || invalidZone))} onclick={toggleRecap}>
					<PawPrint size={17}/> {gallery ? 'Visit timeline' : 'Wildlife and activity recap'}
				</button>
			{/if}
			{#if !gallery || detail}
				<button class="control" disabled={!!busy} onclick={() => refresh()}>
					<RefreshCw size={16}/> {paused ? 'Resume history' : 'Refresh'}
				</button>
			{/if}
		</div>
	</header>
	{#if paused}
		<p role="status">History cleared while this page was hidden.</p>
	{:else if gallery}
		<div hidden={!!detail}>
			<label>Camera
				<select bind:value={camera} disabled={!!busy}>
					{#each access.visit_cameras as id}<option value={id}>{id}</option>{/each}
				</select>
			</label>
			{#key camera}
				<Recap {camera} {busy} inspect={source => open({...source, camera})}/>
			{/key}
		</div>
		{#if detail}<button class="control" onclick={() => open(detail)}>Back to recap</button>{/if}
	{:else if access?.visit_cameras.length}
		<form onsubmit={e => { e.preventDefault(); if (!busy && !invalidRange && !invalidZone) load(false); }}>
			<fieldset disabled={!!busy}>
				<div class="toolbar">
					<label>Camera
						<select bind:value={camera}>
							{#each access.visit_cameras as id}<option value={id}>{id}</option>{/each}
						</select>
					</label>
					<label>Activity type
						<select bind:value={filters.label}>
							<option value="">All activity</option>
							{#each ['person','vehicle','animal','package','motion','contact','doorbell','coverage'] as kind}
								<option value={kind}>{label(kind)}</option>
							{/each}
							<optgroup label="Sounds">{#each sounds as sound}<option value={sound}>{label(sound)}</option>{/each}</optgroup>
						</select>
					</label>
					<button class="control" type="button" aria-expanded={more} onclick={() => { more = !more; if (more) names(); }}>
						<Settings2 size={17}/> Filters {Object.values(filters).filter(Boolean).length || ''}
					</button>
					<button class="control apply" disabled={invalidRange || invalidZone}>Apply</button>
				</div>
				{#if more}
					<div class="advanced">
						<label>Starts from<input type="datetime-local" bind:value={filters.since}/></label>
						<label>Starts before<input type="datetime-local" bind:value={filters.until}/></label>
						<label>Zone ID<input placeholder="Any zone" pattern={'[a-z][a-z0-9_]{0,47}'} bind:value={filters.zone}/></label>
						<label>Crossing direction
							<select bind:value={filters.direction}>
								<option value="">Either direction</option>
								<option value="negative_to_positive">Negative to positive</option>
								<option value="positive_to_negative">Positive to negative</option>
							</select>
						</label>
						<label>Person
							<select bind:value={filters.person_id}>
								<option value="">Anyone</option>
								{#each people as person}<option value={person.id}>{person.name}</option>{/each}
							</select>
						</label>
						<label>Face outcome
							<select bind:value={filters.outcome}>
								<option value="">All outcomes</option>
								{#each ['identified','no_face','uncertain','unmatched'] as outcome}
									<option value={outcome}>{label(outcome)}</option>
								{/each}
							</select>
						</label>
					</div>
					<button class="control" type="button" onclick={() => {filters = {...defaults}; load(false);}}>Clear filters</button>
				{/if}
				{#if invalidRange}<p role="alert">Choose an end time after the start.</p>{/if}
				{#if invalidZone}<p role="alert">Use a zone ID of up to 48 lowercase letters, digits or underscores, starting with a letter.</p>{/if}
			</fieldset>
		</form>
	{:else if access}
		<p>No cameras have visit history yet.</p>
	{/if}

	{#if error}<p class="problem" role="alert">{error}</p>{/if}
	<p role="status">{busy ? (busy === 'save' ? 'Saving change…' : 'Loading activity…') : note}</p>
	{#if rows.length}
		<div class="summary"><strong>{rows[0].camera}</strong> · {rows.length} {rows.length === 1 ? 'visit' : 'visits'} shown</div>
		{#each rows as row, index (row.visit_id)}
			{@const expanded = selected === row.visit_id}
			{@const Icon = row.labels.includes('person') ? UserRound : row.labels.some(v => sounds.includes(v)) ? AudioLines : Cctv}
			{#if !index || day(row.started_at) !== day(rows[index-1].started_at)}
				<h2>{day(row.started_at)}</h2>
			{/if}
			<article class:expanded>
				<button id={'visit-' + row.visit_id} class="row" aria-expanded={expanded} onclick={() => open(row)}>
					<span class="icon"><Icon size={20}/></span>
					<span class="when"><time datetime={row.started_at}>{time(row.started_at)}</time> <small>{span(row)}</small></span>
					<span class="subject">{title(row)}
						{#if report(row)}<small class="stage">{report(row).name}</small>{/if}
						{#if row.labels.includes('coverage')}<small class="gap"><CircleAlert size={14}/> Coverage gap</small>{/if}
					</span>
					<span class="state" class:live={row.state !== 'closed'}>{label(row.state)}</span>
					<ChevronDown size={18}/>
				</button>
				{#if expanded && detail}
					<Visit visit={detail} {access} {accessDenied} stale={stalePlayback} {rows} {people} {reviewFace} canEdit={access.edit_cameras?.includes(detail.camera)} {save}
						follow={(peer, link) => open(peer, {...link, from:'/' + detail.visit_id + '?camera=' + detail.camera})}/>
				{/if}
			</article>
		{/each}
		{#if next}<button class="control older" disabled={!!busy} onclick={() => load(true)}>Load older visits</button>{/if}
	{:else if !gallery && access?.visit_cameras.length && !busy}
		<p role="status">No visits match these filters.</p>
	{/if}
</div>

<style>
	.activity { overflow-wrap:anywhere; container-type:inline-size; }
	header, .toolbar, .control, .icon, .row, .gap { display:flex; align-items:center; gap: .65rem; }
	header, .toolbar { flex-wrap:wrap; }
	header { justify-content:space-between; margin-bottom:var(--gap); }
	h1 { font-size:clamp(1.75rem, 3vw, 2.25rem); }
	p, small, .summary { color:var(--secondary); line-height:1.5; font-size:.91rem; }
	p:not(:empty) { margin:.45rem 0; }
	.problem, [role=alert] { color:var(--danger); }
	.summary { margin-top:1.5rem; }
	.summary strong { color:var(--accent); }
	fieldset, article { min-width:0; border:1px solid var(--edge); background:var(--panel); border-radius:var(--radius); }
	fieldset { padding:clamp(.8rem,2vw,1.25rem); }
	.toolbar { align-items:flex-end; }
	.advanced { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,15rem),1fr)); gap:.9rem; margin:1rem 0; }
	.activity :global(label) { display:grid; min-width:0; gap:.4rem; font-size:.85rem; font-weight:560; color:var(--secondary); }
	.toolbar label { flex:1 1 13rem; }
	.activity :global(select), input, .activity :global(.control) { border:1px solid var(--strong-edge); background:var(--surface); min-height:44px; padding:.6rem .9rem; border-radius:10px; color:var(--heading); font-weight:540; font-size:.94rem; }
	.activity :global(select), input { width:100%; min-width:0; }
	.activity :global(.control) { display:inline-flex; align-items:center; justify-content:center; gap:.5rem; }
	.activity :global(.control:enabled:hover), .row:hover { background:var(--hover); }
	.activity :global(.control.apply) { color:white; background:var(--primary); }
	.activity :global(.control.apply:enabled:hover) { background:#5943c1; }
	.activity :global(button:disabled) { opacity:.6; }
	h2 { font-weight:620; font-size:.95rem; margin:1.4rem 0 .7rem; color:var(--secondary); }
	article { margin-bottom:.6rem; }
	.expanded { border-color:var(--violet); }
	.row { text-align:left; padding:1rem 1.2rem; width:100%; border-radius:inherit; gap:1.1rem; font-weight:620; }
	.row[aria-expanded=true] { background:var(--selected); border-radius:var(--radius) var(--radius) 0 0; }
	.expanded .row > :global(svg) { transform:rotate(180deg); }
	.icon { width:2.7rem; aspect-ratio:1; border-radius:50%; justify-content:center; color:var(--accent); background:var(--selected); }
	.when { font-variant-numeric:tabular-nums; flex-basis:8rem; }
	time { white-space:nowrap; }
	.subject { flex:1; }
	.stage { color:var(--accent); margin-top:.25rem; font-weight:620; }
	small { display:block; font-size:.83rem; font-weight:480; }
	.gap { color:var(--amber); gap:.3rem; margin-top:.2rem; }
	.state { color:var(--secondary); font-size:.82rem; font-weight:540; }
	.live { color:var(--mint); }
	.older { margin:1rem auto; }
	@container (max-width:42rem) {
		.row { display:grid; grid-template-columns: minmax(0,1fr) auto auto; padding:.9rem; gap:.55rem; }
		.icon { display:none; }
		.when { font-size:.9rem; }
		.subject { grid-row:2; grid-column:1/-1; }
		.toolbar button { flex:auto; }
	}
	@container (max-width:17rem) {
		.row { grid-template-columns:minmax(0,1fr) auto; padding:14px; gap:10px; }
		.subject { grid-row:3; }
		.state { grid-row:2; grid-column:1/-1; }
	}
</style>
