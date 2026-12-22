<script>
	import { onMount, onDestroy } from 'svelte';
	import {
		listDetections,
		latestRescan,
		previewRescan,
		changeRescan,
		getFaceJob,
		previewCleanup, deletePreview,
	} from '$lib/api';
	import { needsReview } from '$lib/detections';
	import RelatedReview from '$lib/components/RelatedReview.svelte';
	import FaceReview from '$lib/components/FaceReview.svelte';
	import DetectionPhoto from '$lib/components/DetectionPhoto.svelte';

	let events = $state([]);
	let related = $state(false);
	let cleanup = $state(null);
	let camera = $state('');
	let scope = $state('rejected');
	let selected = $state(null);
	let loading = $state(true);
	let error = $state('');
	let statusMessage = $state('');
	let ready = $state({});
	let failed = $state({});

	let rescanJob = $state(null); // FaceJob | null
	let rescanPending = $state(true);
	let rescanError = $state('');
	let running = $derived(rescanJob?.status === 'running');
	let resumable = $derived(['cancelled', 'error'].includes(rescanJob?.status));
	let revision = 0;
	let generation = 0;
	let rescanTimer = null;
	let bulkBusy = $state(false);
	let statusTimer = null;
	let queue = $derived(events.filter(d => needsReview(d) && !failed[d.id]));
	// The modal already makes the list inert. Disabling the opener here
	// would lose focus before the dialog can remember where to return.
	let reviewBusy = $derived(loading || rescanPending || running || bulkBusy);
	let busy = $derived(reviewBusy || selected !== null);
	let legacy = $derived(events.some(d => d.review_eligible == null));

	function flashStatus(msg) {
		statusMessage = msg;
		if (statusTimer) clearTimeout(statusTimer);
		statusTimer = setTimeout(() => (statusMessage = ''), 8000);
	}

	async function refresh() {
		const request = ++generation;
		cleanup = null;
		loading = true;
		events = [];
		failed = {};
		ready = {};
		error = '';
		try {
			const rows = await listDetections({ grouped: true, unknowns_only: true, limit: 100 });
			if (request === generation && !document.hidden) events = rows;
		} catch {
			if (request === generation) error = 'Could not load the review queue. Refresh to try again.';
		}
		loading = false;
	}

	function reviewed(message, issue) {
		selected = null;
		if (issue) {
			events = [];
			error = issue;
		} else {
			flashStatus(message);
			refresh();
		}
	}

	function formatTime(iso) {
		if (!iso) return '';
		const d = new Date(iso);
		return `${d.toLocaleDateString()} ${d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }).replaceAll(' ', '\u00a0')}`;
	}

	function shortCamera(entity) {
		return entity.replace(/^camera\./, '').replace(/_(clear|fluent|main|sub)$/, '');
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

	// Only retry reads. A lost reply can follow a committed change.
	async function rescan(action = 'latest') {
		if (action === 'preview' && resumable &&
			!confirm('Start a new preview? This replaces the saved rescan. Completed changes will stay in Face events.')) return;
		if (action === 'apply' &&
			!confirm('Confirm the previewed matches that still agree? This updates Face events without adding reference photos.')) return;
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
		error = '';
		try {
			const result = await previewCleanup({scope, camera: camera.trim() || null});
			if (result.scope !== scope || (result.camera ?? '') !== camera.trim() ||
				!Number.isSafeInteger(result.events) || result.events < 0) throw new Error();
			if (request === generation && !document.hidden) cleanup = result;
		} catch {
			error = 'Could not verify the cleanup preview. Check the camera and try again.';
		} finally {
			bulkBusy = false;
		}
	}

	async function removePreview() {
		if (!cleanup?.token || busy || !confirm(
			`Permanently delete ${cleanup.events} events from ${cleanup.camera ?? 'all cameras'}? This may include events outside this queue. Undo will no longer be available.`
		)) return;
		if (scope === 'all_unknowns' && prompt('Type DELETE in uppercase to confirm.') !== 'DELETE') {
			flashStatus('Aborted — confirmation text did not match.');
			return;
		}
		bulkBusy = true;
		const before = cleanup;
		cleanup = null;
		try {
			const result = await deletePreview({scope, camera:before.camera ?? null}, before.token);
			if (result.rows_deleted !== before.events || result.scope !== scope ||
				result.camera !== before.camera) throw new Error();
			flashStatus(`Deleted ${result.rows_deleted} events (${result.files_unlinked} files).`);
			await refresh();
		} catch {
			events = [];
			error = 'Cleanup changed, expired or could not be verified. Refresh and preview again.';
		} finally {
			bulkBusy = false;
		}
	}

	function clearPrivateView() {
		if (!document.hidden) return;
		generation++;
		selected = null;
		events = [];
		cleanup = null;
		camera = '';
		statusMessage = '';
		error = 'Private view closed. Refresh to check the queue and any pending changes.';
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
		if (statusTimer) clearTimeout(statusTimer);
	});
</script>

<div class="page">
	<header class="page-header">
		<div>
			<h1 class="page-title">Needs review</h1>
			<p class="page-subtitle">Face service events only. Review visit crops in Camera visits. Add reference photos separately in Face events.</p>
		</div>
		<nav class="sub-nav" aria-label="People">
			<a href="/people">Known</a>
			<a href="/people/detections">Face events</a>
			<a href="/people/unknowns" class="active" aria-current="page">Needs review</a>
		</nav>
	</header>

	<div class="toolbar">
		<button class="action" onclick={refresh} disabled={busy}>Refresh</button>
		<button
			class="action"
			onclick={() => rescan('preview')}
			disabled={busy || !queue.length || legacy || !!rescanError}
			title="Preview matches across all cameras without changing reviews"
		>
			Rescan faces
		</button>
		<details>
			<summary>Clean up activity</summary>
			<p class="muted">Unlinked activity includes ignored events, unreviewed faces and events without a face.</p>
			<div class="scope">
				<label>Events
					<select bind:value={scope} disabled={busy} onchange={() => cleanup = null}>
						<option value="rejected">Ignored only</option>
						<option value="all_unknowns">All unlinked activity</option>
					</select>
				</label>
				<label>Camera ID · leave blank for all
					<input list="camera-list" bind:value={camera} disabled={busy} oninput={() => cleanup = null} placeholder="All cameras" />
					<datalist id="camera-list">
						{#each [...new Set(events.map(d => d.camera))] as id}<option value={id}></option>{/each}
					</datalist>
				</label>
				<button class="action" onclick={checkCleanup} disabled={busy}>Preview cleanup</button>
			</div>
			{#if cleanup}
				<p role="status">{cleanup.camera ?? 'All cameras'} · {cleanup.events} events · {cleanup.ignored} ignored · {cleanup.no_face} without a face · {cleanup.snapshots} snapshot paths. Shared files stay. Preview expires after two minutes.</p>
				{#if cleanup.token && cleanup.events}
					<button class="action danger" onclick={removePreview} disabled={busy}>Delete previewed events</button>
				{/if}
			{/if}
		</details>
	</div>

	{#if rescanError}
		<div class="scan">
			<p role="alert">{rescanError}</p>
			<button class="action" disabled={rescanPending} onclick={() => rescan()}>Check rescan status</button>
		</div>
	{:else if rescanJob}
		{@const t = rescanJob.totals}
		{@const preview = rescanJob.dry_run}
		{@const cancelling = rescanJob.phase === 'cancelling'}
		<section class="scan" aria-label="Rescan details">
			<div class="scan-info">
				<div class="scan-head" role="status">
					<strong>{preview ? 'Match preview' : 'Face rescan'} · {cancelling ? 'Stopping' :
						running ? 'In progress' : rescanJob.status === 'done' ? 'Complete' :
						rescanJob.status === 'error' ? 'Interrupted' : 'Stopped'}</strong>
					<span>{t.processed} of {rescanJob.total} checked</span>
					{#if rescanJob.started_at}<span>Started {formatTime(rescanJob.started_at * 1000)}</span>{/if}
				</div>
				{#if running && rescanJob.total}
					<progress aria-label="Faces checked" value={t.processed} max={rescanJob.total}></progress>
				{/if}
				<ul aria-label="Results">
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
				<button class="action" disabled={cancelling || rescanPending}
					onclick={() => rescan('cancel')}>Cancel rescan</button>
			{:else if resumable}
				<button class="action" disabled={busy} onclick={() => rescan('resume')}>
					{preview ? 'Resume preview' : 'Resume rescan'}
				</button>
			{:else if preview && t.matched}
				<button class="primary" disabled={busy || legacy} onclick={() => rescan('apply')}>Apply matches</button>
			{/if}
		</section>
	{/if}

	{#if statusMessage}
		<div class="status-banner" role="status">{statusMessage}</div>
	{/if}

	{#if error}
		<div class="error-banner" role="alert">{error}</div>
	{/if}

	{#if loading}
		<p class="muted">Loading review queue...</p>
	{:else if !error || events.length}
		<p class="summary" role="status">Faces shown · {queue.length}</p>
		{#if legacy}
			<p class="muted">Some events lack review information and appear only in Face events.</p>
		{/if}
		{#if Object.keys(failed).length}
			<p class="muted">Photo unavailable. Refresh to check again.</p>
		{:else if !queue.length && !legacy}
			<p class="muted">No faces to review.</p>
		{/if}
		<div class="list">
			{#each queue as d (d.id)}
				<article class="row">
					<DetectionPhoto event={d} large onready={() => (ready[d.id] = true)} onmissing={() => (failed[d.id] = true)} />
					<div class="body">
						<div class="meta-line">
							<span class="cam">{shortCamera(d.camera)}</span>
							<span class="time">{formatTime(d.captured_at)}</span>
							{#if d.confidence != null}
								<span class="conf">closest match {d.confidence.toFixed(2)}</span>
							{/if}
							{#if d.quality_score != null}
								<span class="conf">quality {d.quality_score.toFixed(2)}</span>
							{/if}
							{#if formatDemographic(d)}
								<span class="conf" title="InsightFace estimate — display only">{formatDemographic(d)}</span>
							{/if}
						</div>

						{#if !ready[d.id]}
							<p class="muted">Loading photo…</p>
						{:else}
							<button class="primary review" disabled={reviewBusy}
								onclick={() => { statusMessage = ''; related = false; selected = d; }}>Review face</button>
							{#if d.group_revision}
								{#if d.appearances > 1}<span class="muted">Best of {d.appearances} available photos</span>{/if}
								<button class="action review" disabled={reviewBusy}
									onclick={() => { statusMessage = ''; related = true; selected = d; }}>Related appearances</button>
							{/if}
						{/if}
					</div>
				</article>
			{/each}
		</div>
	{/if}
</div>

{#if selected && related}
	<RelatedReview event={selected} onclose={() => (selected = null)} onresult={reviewed} />
{:else if selected}
	<FaceReview event={selected} onclose={() => (selected = null)} onresult={reviewed} />
{/if}

<style>
	.page {
		overflow-wrap:anywhere;
		max-width: 1100px;
		margin: 0 auto;
	}
	.page-header {
		display: flex;
		justify-content: space-between;
		align-items: flex-end;
		gap: 16px;
		margin-bottom: 20px;
	}
	.page-title {
		font-size: 1.6875rem;
		font-weight: 600;
		color: var(--heading);
	}
	.page-subtitle {
		color: var(--muted);
		font-size: 0.8125rem;
		margin-top: 2px;
	}
	.error-banner {
		background: rgba(239, 68, 68, 0.08);
		border: 1px solid rgba(239, 68, 68, 0.4);
		color: #fca5a5;
		padding: 10px 14px;
		border-radius: 8px;
		margin-bottom: 16px;
		font-size: 0.8125rem;
	}
	.status-banner {
		overflow-wrap: anywhere;
		background: rgba(34, 197, 94, 0.08);
		border: 1px solid rgba(34, 197, 94, 0.35);
		color: #86efac;
		padding: 10px 14px;
		border-radius: 8px;
		margin-bottom: 12px;
		font-size: 0.8125rem;
	}
	.toolbar {
		display: flex;
		gap: 8px;
		flex-wrap: wrap;
		margin-bottom: 14px;
	}
	.scope { display:flex; flex-wrap:wrap; align-items:end; gap:10px; margin:12px 0; }
	.scope label { display:grid; gap:6px; min-width:0; }
	.scope input, .scope select { min-width:0; background:var(--canvas); color:var(--text);
		border:1px solid var(--strong-edge); padding:8px; border-radius:6px; }
	details button, .scope input, .scope select { min-height:44px; }
	details p { overflow-wrap:anywhere; }
	details { font-size: 0.8125rem; }
	summary {
		cursor: pointer;
		color: var(--secondary);
		padding: 8px;
	}
	details[open] {
		width: 100%;
		padding: 0 10px 10px;
		background: var(--panel);
		border: 1px solid var(--edge);
		border-radius: 10px;
	}
	details[open] summary { padding-left: 0; }
	details .action { margin-top: 8px; }
	.action {
		background: var(--edge);
		color: var(--text);
		border: 0;
		padding: 8px 14px;
		border-radius: 6px;
		font-size: 0.8125rem;
		font-weight: 500;
		cursor: pointer;
	}
	.action:hover:not(:disabled) {
		background: var(--strong-edge);
	}
	.toolbar .action.danger {
		background: rgba(239, 68, 68, 0.15);
		color: var(--danger);
	}
	.toolbar .action.danger:hover:not(:disabled) {
		background: rgba(239, 68, 68, 0.25);
	}
	.toolbar .action:disabled {
		opacity: 0.5;
		cursor: not-allowed;
	}
	.scan {
		display: flex;
		align-items: center;
		flex-wrap: wrap;
		gap: 14px 24px;
		padding: 16px;
		border-radius: var(--radius);
		border: 1px solid var(--strong-edge);
		background: var(--panel);
		font-size: 0.8125rem;
		margin-bottom: 18px;
	}
	.scan-info { flex: 1 1 400px; min-width: 0; }
	.scan-head, .scan ul { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 16px; }
	.scan-head strong { color: var(--heading); font-size: 0.9375rem; }
	.scan-head span { color: var(--secondary); }
	.scan ul { list-style: none; margin-top: 8px; color: var(--text); font-variant-numeric: tabular-nums; }
	.matches { color: var(--accent); font-weight: 600; }
	.scan-info p { margin-top: 6px; color: var(--muted); }
	.scan progress { display: block; width: 100%; height: 8px; margin-top: 10px; }
	.scan button { min-height: 40px; }
	.scan p[role="alert"] { flex: 1 1 340px; }
	.scan p[role="alert"], .scan-info p.issue { color: var(--amber); }
	.muted {
		color: var(--muted);
		font-size: 0.8125rem;
	}
	.summary {
		color: var(--secondary);
		font-size: 0.875rem;
	}
	.list {
		margin-top: 12px;
		display: flex;
		flex-direction: column;
		gap: 12px;
	}
	.row {
		display: flex;
		flex-wrap: wrap;
		gap: 16px;
		background: var(--panel);
		border: 1px solid var(--edge);
		border-radius: var(--radius);
		padding: 14px;
	}
	.body {
		flex: 1 1 auto;
		display: flex;
		flex-direction: column;
		justify-content: center;
		gap: 12px;
	}
	.meta-line {
		display: flex;
		flex-wrap: wrap;
		gap: 14px;
		align-items: center;
		font-size: 0.75rem;
		color: var(--muted);
	}
	.cam {
		font-family: ui-monospace, SFMono-Regular, monospace;
		color: var(--accent);
	}
	.time {
		color: var(--muted);
	}
	.conf {
		color: var(--muted);
	}
	.review { align-self: flex-start; min-height: 44px; }
	button.primary {
		background: var(--primary);
		color: white;
		border: 0;
		padding: 7px 14px;
		border-radius: 6px;
		font-size: 0.8125rem;
		font-weight: 500;
		cursor: pointer;
	}
	button.primary:hover:not(:disabled) {
		background: #5558e6;
	}
	button:disabled {
		opacity: 0.5;
		cursor: not-allowed;
	}
	.body { min-width: 0; overflow-wrap: anywhere; }
	@media(max-width: 630px) {
		.row { flex-direction: column; }
		.toolbar .action, summary, .scan button { min-height: 44px; }
		summary { padding-block: 13px; }
	}
</style>
