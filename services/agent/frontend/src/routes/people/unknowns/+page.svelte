<script>
	// Needs review: the faces the service could not name, best photo of each
	// visit first. The queue is short (100 at a time), so its filters apply
	// here; they live in the address. Cards can be selected for a bulk label,
	// ignore or delete ($lib/people/DetectionBulk). A rescan and the cleanup
	// of unlinked activity are the page's two wider jobs.
	import { onMount, onDestroy, untrack } from 'svelte';
	import { goto } from '$app/navigation';
	import { page } from '$app/state';
	import {
		listDetections,
		latestRescan,
		previewRescan,
		changeRescan,
		getFaceJob,
		previewCleanup, deletePreview,
	} from '$lib/api';
	import { CalendarDays, Cctv, CircleCheck, Eraser, RefreshCw, ScanFace, Search, TriangleAlert } from '$lib/icons';
	import { activityTitle, needsReview } from '$lib/detections';
	import * as selection from '$lib/bulk/selection.js';
	import { active, change, defaults, href, read } from '$lib/bulk/filters.js';
	import { QUEUE, matchesQueue } from '$lib/people/filters.js';
	import { plural } from '$lib/people/actions.js';
	import { cameraName, daysSummary, localCounts } from '$lib/people/words.js';
	import ChipLine from '$lib/people/ChipLine.svelte';
	import DetectionBulk from '$lib/people/DetectionBulk.svelte';
	import FormChip from '$lib/people/FormChip.svelte';
	import MoreFilters from '$lib/people/MoreFilters.svelte';
	import PeopleHeader from '$lib/people/PeopleHeader.svelte';
	import PickCard from '$lib/people/PickCard.svelte';
	import RelatedReview from '$lib/components/RelatedReview.svelte';
	import FaceReview from '$lib/components/FaceReview.svelte';
	import DetectionPhoto from '$lib/components/DetectionPhoto.svelte';
	import ConfirmDialog from '$lib/ui/ConfirmDialog.svelte';
	import EmptyState from '$lib/ui/EmptyState.svelte';
	import FilterChips from '$lib/ui/FilterChips.svelte';
	import Skeleton from '$lib/ui/Skeleton.svelte';
	import StatusPill from '$lib/ui/StatusPill.svelte';
	import { show } from '$lib/ui/toasts.svelte.js';

	const LIMIT = 100; // faces the queue loads at a time

	let events = $state.raw([]);
	let related = $state(false);
	let cleanup = $state.raw(null);
	let cleaning = $state(false); // the cleanup panel is open
	let cleanupError = $state('');
	let camera = $state('');
	let scope = $state('rejected');
	let selected = $state.raw(null);
	let loading = $state(true);
	let error = $state.raw(null); // { title, text, action }
	let ask = $state.raw(null); // the question a wider job asks first
	let ready = $state({});
	let failed = $state({});
	let picked = $state.raw(selection.none());

	let rescanJob = $state.raw(null); // FaceJob | null
	let rescanPending = $state(true);
	let rescanError = $state('');
	let running = $derived(rescanJob?.status === 'running');
	let resumable = $derived(['cancelled', 'error'].includes(rescanJob?.status));
	let revision = 0;
	let generation = 0;
	let rescanTimer = null;
	let bulkBusy = $state(false);
	const reviewable = (d) => needsReview(d) && !failed[d.id];
	let queue = $derived(events.filter(reviewable));
	// The filters live in the address, so a narrowed queue can be reloaded.
	let values = $derived(read(QUEUE, page.url.searchParams));
	let link = $derived(href(QUEUE, values, page.url));
	let narrowed = $derived(active(QUEUE, values).length > 0);
	let shown = $derived(narrowed ? queue.filter((d) => matchesQueue(d, values)) : queue);
	let selectable = $derived(shown.filter((d) => Number.isSafeInteger(d.revision)));
	// The modal already makes the list inert. Disabling the opener here
	// would lose focus before the dialog can remember where to return.
	let reviewBusy = $derived(loading || rescanPending || running || bulkBusy);
	let busy = $derived(reviewBusy || selected !== null);
	let legacy = $derived(events.some(d => d.review_eligible == null));

	const n = (value) => value.toLocaleString('en');

	async function refresh() {
		const request = ++generation;
		cleanup = null;
		loading = true;
		events = [];
		failed = {};
		ready = {};
		error = null;
		try {
			const rows = await listDetections({ grouped: true, unknowns_only: true, limit: LIMIT });
			if (request === generation && !document.hidden) {
				events = rows;
				// A face that left the queue leaves the selection too.
				picked = selection.only(picked, rows.map((d) => d.id));
			}
		} catch {
			if (request === generation) error = { title: 'The review queue could not be loaded', text: 'The face service did not answer. Nothing was changed.', action: 'Try again' };
		}
		loading = false;
	}

	function recheck(text, title = 'Check the queue again') {
		events = [];
		picked = selection.none();
		error = { title, text, action: 'Check again' };
	}

	function reviewed(message, issue) {
		selected = null;
		if (issue) recheck(issue);
		else {
			show(message);
			refresh();
		}
	}

	function filter(patch) {
		let changed = values;
		for (const [key, value] of Object.entries(patch)) changed = change(QUEUE, changed, key, value);
		goto(href(QUEUE, changed, page.url), { replaceState: true, keepFocus: true, noScroll: true });
	}
	const clearFilters = () => filter(defaults(QUEUE));

	const STEPS = [
		{ value: 'good', label: 'Good', tone: 'var(--mint)' },
		{ value: 'usable', label: 'Usable', tone: '#7d86a3' },
		{ value: 'low', label: 'Low', tone: 'var(--amber)' }
	];
	let cameras = $derived([...new Set([...queue.map((d) => d.camera), values.camera].filter(Boolean))].sort()
		.map((id) => ({ value: id, label: cameraName(id) })));
	let groups = $derived([
		{ id: 'quality', label: 'Face quality', options: STEPS },
		{ id: 'camera', label: 'Camera', menu: true, icon: Cctv, options: cameras }
	]);
	let chosen = $derived(Object.fromEntries(['quality', 'camera'].filter((key) => values[key]).map((key) => [key, [values[key]]])));
	let counts = $derived(localCounts(queue, values, { quality: STEPS.map((step) => step.value), camera: cameras.map((option) => option.value) }, matchesQueue));
	// One value for a filter: a second chip of a group replaces the first.
	function chips(wanted) {
		const patch = {};
		for (const key of ['quality', 'camera']) {
			const now = wanted[key] ?? [];
			patch[key] = now.find((item) => item !== values[key]) ?? (now.includes(values[key]) ? values[key] : '');
		}
		filter(patch);
	}

	// A changed filter shows a different list, so it starts with nothing selected.
	$effect(() => {
		link;
		untrack(() => (picked = selection.none()));
	});

	function formatTime(iso) {
		if (!iso) return '';
		const d = new Date(iso);
		return `${d.toLocaleDateString()} ${d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }).replaceAll(' ', '\u00a0')}`;
	}

	function formatDemographic(d) {
		if (d.age == null && !d.sex) return null;
		const parts = [];
		if (d.sex) parts.push(d.sex);
		if (d.age != null) parts.push(`~${d.age}`);
		return parts.join(' ');
	}

	const errorLabels = {
		decode_or_inference_failed: 'Photo analysis failed',
		qdrant_query_failed: 'Gallery search failed',
		invalid_score: 'Invalid match score',
		invalid_person_id_in_payload: 'Invalid profile identifier',
		contribute_failed: 'Could not add a reference',
	};

	// A new preview over a saved one, and applying a preview, are asked first.
	function askRescan(action) {
		if (action === 'preview' && resumable) {
			ask = {
				title: 'Start a new preview?', confirm: 'Start new preview', danger: false, icon: ScanFace,
				text: 'This replaces the saved rescan. Completed changes stay in Face events.',
				run: () => rescan('preview')
			};
		} else if (action === 'apply') {
			const matched = rescanJob?.totals.matched ?? 0;
			ask = {
				title: `Confirm ${plural(matched, 'previewed match', 'previewed matches')}?`, confirm: `Confirm ${plural(matched, 'match', 'matches')}`, danger: false, icon: ScanFace,
				text: 'Each match that still agrees is confirmed. This updates Face events.',
				facts: [
					{ label: 'Possible matches in the preview', value: n(matched) },
					{ label: 'Reference photos added', value: 'None' },
					{ label: 'Faces that changed since the preview', value: 'Left as they are' }
				],
				run: () => rescan('apply')
			};
		} else rescan(action);
	}

	// Only retry reads. A lost reply can follow a committed change.
	async function rescan(action = 'latest') {
		const request = ++revision;
		clearTimeout(rescanTimer);
		rescanPending = action !== 'poll';
		rescanError = '';
		try {
			let job;
			if (action === 'latest' || action === 'restore') {
				job = (await latestRescan()).job;
			} else {
				const ticket = action === 'poll' ? rescanJob : action === 'preview'
					? await previewRescan() : await changeRescan(rescanJob.job_id, action);
				if (request !== revision) return;
				job = await getFaceJob(ticket.job_id);
			}
			if (request !== revision) return;
			rescanJob = job;
			if (job?.status === 'running') {
				rescanTimer = setTimeout(() => rescan('poll'), 1500);
			} else if (job && !job.dry_run && action !== 'restore') {
				await refresh();
			}
		} catch (e) {
			if (request !== revision) return;
			rescanError = e.message?.startsWith('409:')
				? 'Another job is active or the saved rescan changed. Check its status.'
				: 'Could not verify the rescan. Check its status before trying again.';
		} finally {
			if (request === revision) rescanPending = false;
		}
	}

	async function checkCleanup() {
		const request = generation;
		cleanup = null;
		bulkBusy = true;
		cleanupError = '';
		try {
			const result = await previewCleanup({scope, camera: camera.trim() || null});
			if (result.scope !== scope || (result.camera ?? '') !== camera.trim() ||
				!Number.isSafeInteger(result.events) || result.events < 0) throw new Error();
			if (request === generation && !document.hidden) cleanup = result;
		} catch {
			cleanupError = 'Could not verify the cleanup preview. Check the camera and try again.';
		} finally {
			bulkBusy = false;
		}
	}

	// One question. For "all unlinked activity" the list of what goes carries
	// the weight: faces nobody has looked at are in it.
	function askCleanup() {
		if (!cleanup?.token || busy) return;
		const before = cleanup;
		const where = before.camera ?? 'all cameras';
		const unseen = Math.max(0, before.events - before.ignored);
		const wide = scope === 'all_unknowns';
		ask = {
			title: `Delete ${plural(before.events, 'event')} from ${where}?`, confirm: `Delete ${plural(before.events, 'event')}`, danger: true, icon: Eraser,
			text: [
				`This permanently removes ${before.events === 1 ? 'this event' : `these ${n(before.events)} events`} and ${before.events === 1 ? 'its snapshot' : 'their snapshots'}. It may include events outside this queue.`,
				'Undo will no longer be available. This cannot be undone.'
			],
			facts: [
				{ label: 'Scope', value: wide ? 'All unlinked activity' : 'Ignored only', warn: wide },
				{ label: 'Camera', value: before.camera ?? 'All cameras' },
				{ label: 'Ignored events', value: n(before.ignored) },
				{ label: 'Events without a face', value: n(before.no_face) },
				...(wide ? [{ label: 'Never reviewed, deleted without a look', value: n(unseen), warn: unseen > 0 }] : []),
				{ label: 'Snapshot files, where no other event uses them', value: n(before.snapshots) }
			],
			run: () => removePreview(before)
		};
	}

	async function removePreview(before) {
		if (cleanup !== before || busy) return;
		bulkBusy = true;
		cleanup = null;
		try {
			const result = await deletePreview({scope, camera:before.camera ?? null}, before.token);
			if (result.rows_deleted !== before.events || result.scope !== scope ||
				result.camera !== before.camera) throw new Error();
			show(`Deleted ${plural(result.rows_deleted, 'event')} (${plural(result.files_unlinked, 'file')}).`);
			await refresh();
		} catch {
			recheck('Cleanup changed, expired or could not be verified. Refresh and preview again.');
		} finally {
			bulkBusy = false;
		}
	}

	function answer(run) {
		ask = null;
		run?.();
	}

	function clearPrivateView() {
		if (!document.hidden) return;
		generation++;
		selected = null;
		ask = null;
		cleanup = null;
		cleanupError = '';
		camera = '';
		recheck('Refresh to check the queue and any pending changes.', 'Private view closed');
	}

	onMount(() => {
		refresh();
		rescan('restore');
		document.addEventListener('visibilitychange', clearPrivateView);
		return () => document.removeEventListener('visibilitychange', clearPrivateView);
	});
	onDestroy(() => {
		revision++;
		clearTimeout(rescanTimer);
	});
</script>

<div class="ui people">
	<PeopleHeader title="Needs review" subtitle="Face service events only. Add reference photos separately in Face events." />

	<div class="jobs">
		<button
			class="btn"
			onclick={() => askRescan('preview')}
			disabled={busy || !queue.length || legacy || !!rescanError}
			title="Preview matches across all cameras without changing reviews"
		>
			<ScanFace aria-hidden="true" />Rescan faces
		</button>
		<button class="btn" aria-expanded={cleaning} aria-controls="cleanup" onclick={() => (cleaning = !cleaning)}>
			<Eraser aria-hidden="true" />Clean up activity
		</button>
	</div>

	{#if cleaning}
		<section class="panel job" id="cleanup" aria-label="Clean up activity">
			<p class="lead">Unlinked activity includes ignored events, unreviewed faces and events without a face.</p>
			<div class="scope">
				<label>Events
					<select class="field" bind:value={scope} disabled={busy} onchange={() => { cleanup = null; cleanupError = ''; }}>
						<option value="rejected">Ignored only</option>
						<option value="all_unknowns">All unlinked activity</option>
					</select>
				</label>
				<label>Camera ID · leave blank for all
					<input class="field" type="text" list="camera-list" bind:value={camera} disabled={busy} oninput={() => { cleanup = null; cleanupError = ''; }} placeholder="All cameras" />
					<datalist id="camera-list">
						{#each [...new Set(events.map(d => d.camera))] as id}<option value={id}></option>{/each}
					</datalist>
				</label>
				<button class="btn" onclick={checkCleanup} disabled={busy}>Preview cleanup</button>
			</div>
			{#if cleanupError}<p class="issue" role="alert">{cleanupError}</p>{/if}
			{#if cleanup}
				<p role="status">{cleanup.camera ?? 'All cameras'} · {cleanup.events} events · {cleanup.ignored} ignored · {cleanup.no_face} without a face · {cleanup.snapshots} snapshot paths. Shared files stay. Preview expires after two minutes.</p>
				{#if cleanup.token && cleanup.events}
					<button class="btn danger" onclick={askCleanup} disabled={busy}>Delete previewed events</button>
				{/if}
			{/if}
		</section>
	{/if}

	{#if rescanError}
		<div class="panel job scan">
			<p class="issue" role="alert">{rescanError}</p>
			<button class="btn" disabled={rescanPending} onclick={() => rescan()}>Check rescan status</button>
		</div>
	{:else if rescanJob}
		{@const t = rescanJob.totals}
		{@const preview = rescanJob.dry_run}
		{@const cancelling = rescanJob.phase === 'cancelling'}
		<section class="panel job scan" aria-label="Rescan details">
			<div class="scan-info">
				<div class="scan-head" role="status">
					<strong>{preview ? 'Match preview' : 'Face rescan'}</strong>
					<StatusPill tone={cancelling || running ? 'busy' : rescanJob.status === 'done' ? 'ok' : 'warn'}>{cancelling ? 'Stopping' :
						running ? 'In progress' : rescanJob.status === 'done' ? 'Complete' :
						rescanJob.status === 'error' ? 'Interrupted' : 'Stopped'}</StatusPill>
					<span class="num">{t.processed} of {rescanJob.total} checked</span>
					{#if rescanJob.started_at}<span>Started {formatTime(rescanJob.started_at * 1000)}</span>{/if}
				</div>
				{#if running && rescanJob.total}
					<progress aria-label="Faces checked" value={t.processed} max={rescanJob.total}></progress>
				{/if}
				<ul aria-label="Results" class="num">
					<li class="matches">{t.matched} {preview ? (t.matched === 1 ? 'possible match' : 'possible matches') : 'confirmed'}</li>
					<li>{t.no_match} unmatched</li>
					<li>{t.skipped_missing_snapshot} missing {t.skipped_missing_snapshot === 1 ? 'photo' : 'photos'}</li>
					<li>{t.conflicts} {t.conflicts === 1 ? 'conflict' : 'conflicts'}</li>
					<li>{t.errors} {t.errors === 1 ? 'error' : 'errors'}</li>
					{#if !preview}<li>{t.contributed} {t.contributed === 1 ? 'reference' : 'references'} added</li>{/if}
				</ul>
				{#each Object.entries(rescanJob.error_counts ?? {}) as [reason, count]}
					<p class="issue">{errorLabels[reason] ?? 'Other error'} · {count}</p>
				{/each}
				{#if preview}
					<p>All cameras · Preview leaves reviews and reference photos unchanged.</p>
				{:else if resumable || running}
					<p>Stopping keeps confirmed matches. {rescanJob.preview_id
						? 'No reference photos will be added.' : 'This direct rescan may add reference photos.'}</p>
				{/if}
			</div>
			{#if running}
				<button class="btn" disabled={cancelling || rescanPending}
					onclick={() => rescan('cancel')}>Cancel rescan</button>
			{:else if resumable}
				<button class="btn" disabled={busy} onclick={() => rescan('resume')}>
					{preview ? 'Resume preview' : 'Resume rescan'}
				</button>
			{:else if preview && t.matched}
				<button class="btn primary" disabled={busy || legacy} onclick={() => askRescan('apply')}>Apply matches</button>
			{/if}
		</section>
	{/if}

	{#if loading || queue.length || narrowed}
		<ChipLine label="Review filters" dirty={narrowed} onclear={clearFilters} hold={loading && !queue.length && !narrowed}>
			<FilterChips {groups} {chosen} {counts} label="Review filters" onchange={chips} clear={false} />
			<FormChip label="Dates" icon={CalendarDays} summary={daysSummary(values)}>
				<MoreFilters {values} onchange={filter} quality={false} />
			</FormChip>
		</ChipLine>
	{/if}

	{#snippet what()}
		{#if loading}
			<Skeleton width="150px" height="14px" />
		{:else if !error}
			<span role="status">
				{#if narrowed}
					<strong>{n(shown.length)} of {n(queue.length)} {queue.length === 1 ? 'face' : 'faces'}</strong> {shown.length === 1 ? 'matches' : 'match'}
				{:else}
					<strong>{n(queue.length)} {queue.length === 1 ? 'face' : 'faces'}</strong> to review
				{/if}
			</span>
		{/if}
	{/snippet}
	{#snippet tools()}
		<button class="btn sm refresh" onclick={refresh} disabled={busy}><RefreshCw aria-hidden="true" /><span>Refresh</span></button>
	{/snippet}

	<DetectionBulk
		rows={loading || error ? [] : selectable} open={reviewable} {picked} onpick={(changed) => (picked = changed)}
		noun="faces" label="Faces to review" busy={reviewBusy} ondone={refresh} {what} {tools}
	>
		{#if error}
			<EmptyState icon={TriangleAlert} tone="bad" title={error.title} text={error.text} action={error.action} onaction={refresh} />
		{:else if loading}
			<div class="cards" role="status" aria-busy="true" aria-label="Loading the review queue">
				{#each [0.6, 0.45, 0.52, 0.4] as width}
					<div class="sk-card">
						<Skeleton width="180px" height="135px" radius="6px" />
						<span><Skeleton width="{width * 100}%" height="14px" /><Skeleton width="{width * 130}%" height="11px" /><Skeleton width="110px" height="34px" radius="10px" /></span>
					</div>
				{/each}
			</div>
		{:else}
			{#if legacy}
				<p class="note">Some events lack review information and appear only in Face events.</p>
			{/if}
			{#if events.length >= LIMIT}
				<p class="note">The queue loads {LIMIT} faces at a time. More may wait behind these.</p>
			{/if}
			{#if Object.keys(failed).length}
				<p class="note">Photo unavailable. Refresh to check again.</p>
			{:else if !queue.length && !legacy}
				<EmptyState icon={CircleCheck} tone="good" title="All caught up" text="No faces to review." />
			{:else if !shown.length && queue.length}
				<EmptyState icon={Search} title="No face matches" text={`The filters look at the ${plural(queue.length, 'face')} that ${queue.length === 1 ? 'waits' : 'wait'} for a review.`} action="Clear filters" onaction={clearFilters} />
			{/if}
			{#if shown.length}
				<div class="cards">
					{#each shown as d (d.id)}
						<PickCard id={d.id} label={`Select face from ${cameraName(d.camera)}, ${formatTime(d.captured_at)}`}>
							<DetectionPhoto event={d} large onready={() => (ready[d.id] = true)} onmissing={() => (failed[d.id] = true)} />
							<div class="body">
								<span class="name">{activityTitle(d)}</span>
								<div class="line where">
									<span class="cam">{cameraName(d.camera)}</span>
									<span class="time num">{formatTime(d.captured_at)}</span>
								</div>
								<div class="line meta num">
									{#if d.confidence != null}
										<span>closest match {d.confidence.toFixed(2)}</span>
									{/if}
									{#if d.quality_score != null}
										<span>quality {d.quality_score.toFixed(2)}</span>
									{/if}
									{#if formatDemographic(d)}
										<span title="InsightFace estimate — display only">{formatDemographic(d)}</span>
									{/if}
								</div>

								{#if !ready[d.id]}
									<p class="meta">Loading photo…</p>
								{:else}
									<div class="line acts">
										<button class="btn primary review" disabled={reviewBusy}
											onclick={() => { related = false; selected = d; }}>Review face</button>
										{#if d.group_revision}
											<button class="btn review" disabled={reviewBusy}
												onclick={() => { related = true; selected = d; }}>Related appearances</button>
										{/if}
									</div>
									{#if d.group_revision && d.appearances > 1}<span class="meta">Best of {d.appearances} available photos</span>{/if}
								{/if}
							</div>
						</PickCard>
					{/each}
				</div>
			{/if}
		{/if}
	</DetectionBulk>
</div>

{#if selected && related}
	<RelatedReview event={selected} onclose={() => (selected = null)} onresult={reviewed} />
{:else if selected}
	<FaceReview event={selected} onclose={() => (selected = null)} onresult={reviewed} />
{/if}

{#if ask}
	<ConfirmDialog title={ask.title} text={ask.text} facts={ask.facts ?? []} confirm={ask.confirm} danger={ask.danger} icon={ask.icon}
		onconfirm={() => answer(ask.run)} oncancel={() => answer()} />
{/if}

<style>
	.people { overflow-wrap: anywhere; }
	.jobs { display: flex; flex-wrap: wrap; justify-content: flex-end; gap: 8px; margin-bottom: 14px; }
	.job { margin-bottom: 14px; padding: 16px; font-size: 13px; line-height: 1.5; color: var(--secondary); }
	.job p { margin-top: 8px; }
	.job .lead { margin-top: 0; }
	.job .issue { color: var(--amber); }
	.scope { display: flex; flex-wrap: wrap; align-items: end; gap: 10px; margin-top: 12px; }
	.scope label { display: grid; gap: 6px; min-width: 0; font-size: 12.5px; color: var(--secondary); }
	.job > .btn { margin-top: 12px; }
	.scan { display: flex; align-items: center; flex-wrap: wrap; gap: 14px 24px; }
	.scan > .btn { margin-top: 0; min-height: 40px; white-space: normal; }
	.scan-info { flex: 1 1 400px; min-width: 0; }
	.scan-head, .scan ul { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 14px; }
	.scan-head strong { color: var(--heading); font-size: 15px; font-weight: 620; }
	.scan ul { list-style: none; margin-top: 10px; color: var(--text); }
	.matches { color: var(--accent); font-weight: 600; }
	.scan progress { display: block; width: 100%; height: 8px; margin-top: 10px; accent-color: var(--primary); }
	.scan p[role='alert'] { flex: 1 1 340px; margin-top: 0; }
	.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 440px), 1fr)); gap: 10px; padding: 12px; }
	.sk-card { display: grid; grid-template-columns: 180px minmax(0, 1fr); gap: 14px; align-items: center; padding: 12px; border: 1px solid var(--edge); border-radius: var(--radius-card); }
	.sk-card span { display: grid; gap: 10px; }
	.note { padding: 10px 16px 0; font-size: 13px; line-height: 1.5; color: var(--muted); }
	.body { flex: 1 1 11rem; min-width: 0; display: flex; flex-direction: column; justify-content: center; align-items: flex-start; gap: 7px; }
	.name { font-size: 14px; font-weight: 620; color: var(--heading); letter-spacing: -.01em; }
	.line { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 8px; font-size: 13px; color: var(--secondary); max-width: 100%; }
	.where { gap: 4px 10px; }
	.cam { color: var(--text); font-weight: 520; }
	.time { color: var(--muted); font-size: 12.5px; }
	.meta { gap: 2px 12px; font-size: 12px; color: var(--muted); }
	.acts { margin-top: 4px; }
	/* The two ways into a review follow the reader's text size and may wrap. */
	.people .review { min-height: 2.75rem; padding-block: 0.3rem; font-size: 0.8125rem; white-space: normal; text-align: left; }
	@media (max-width: 640px) {
		.jobs .btn { flex: 1 1 0; min-width: min(100%, 9.5rem); white-space: normal; }
		/* The heading keeps one line: Refresh is its icon. */
		.refresh { min-width: 44px; padding-inline: 0; }
		.refresh span { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
		.cards { padding: 10px; }
		.sk-card { grid-template-columns: 1fr; }
		.scan > .btn { min-height: 44px; }
	}
</style>
