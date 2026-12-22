<script>
	import { onMount, onDestroy } from 'svelte';
	import {
		listDetections,
		listPeople,
		confirmDetection,
		rejectDetection,
		latestRescan,
		previewRescan,
		changeRescan,
		getFaceJob,
		bulkDeleteDetections,
	} from '$lib/api';
	import { needsReview } from '$lib/detections';
	import DetectionPhoto from '$lib/components/DetectionPhoto.svelte';

	let events = $state([]);
	let people = $state([]);
	let loading = $state(true);
	let error = $state('');
	let statusMessage = $state('');
	// Per-row UI state: which mode is selected (existing|new) + form values.
	// Keyed by detection id. Reset whenever the queue refreshes.
	let rowState = $state({});
	let busyId = $state(null);
	let failed = $state({});

	let rescanJob = $state(null); // FaceJob | null
	let rescanPending = $state(true);
	let rescanError = $state('');
	let running = $derived(rescanJob?.status === 'running');
	let resumable = $derived(['cancelled', 'error'].includes(rescanJob?.status));
	let revision = 0;
	let rescanTimer = null;
	let bulkBusy = $state(false);
	let statusTimer = null;
	let queue = $derived(events.filter(d => needsReview(d) && !failed[d.id]));
	let busy = $derived(loading || busyId !== null || rescanPending || running || bulkBusy);
	let legacy = $derived(events.some(d => d.review_eligible == null));

	function flashStatus(msg) {
		statusMessage = msg;
		if (statusTimer) clearTimeout(statusTimer);
		statusTimer = setTimeout(() => (statusMessage = ''), 8000);
	}

	async function refresh() {
		loading = true;
		events = [];
		failed = {};
		error = '';
		try {
			const [u, p] = await Promise.all([
				listDetections({ unknowns_only: true, limit: 100 }),
				listPeople(),
			]);
			events = u;
			people = p;
			rowState = Object.fromEntries(
				queue.map((d) => [d.id, { ready: false, mode: 'existing', personId: '', name: '' }]),
			);
		} catch (e) {
			error = e.message ?? String(e);
		}
		loading = false;
	}

	async function review(d, action) {
		const s = rowState[d.id];
		if (busy || !s?.ready || !queue.includes(d)) return;
		const ignore = action === 'reject';
		const existing = s.mode === 'existing';
		if (!ignore && !(existing ? s.personId : s.name.trim())) return;
		busyId = d.id;
		error = '';
		try {
			if (ignore) {
				await rejectDetection(d.id);
				flashStatus('Ignored. The event stays in Activity.');
			} else {
				const body = existing ? { person_id: s.personId } : { name: s.name.trim() };
				const r = await confirmDetection(d.id, body);
				flashStatus(r.embedding_contributed
					? `Confirmed as ${r.person_name}. A reference photo was added.`
					: `Confirmed as ${r.person_name}. No reference photo was added.`);
			}
			await refresh();
		} catch (e) {
			// A lost reply may follow a successful write. Do not offer the stale form again.
			events = [];
			error = /^(409|410):/.test(e.message)
				? 'The event or photo changed. Refresh to check the queue.'
				: 'Could not verify the review. Refresh and check Activity before trying again.';
		} finally {
			busyId = null;
		}
	}

	function formatTime(iso) {
		if (!iso) return '';
		const d = new Date(iso);
		return `${d.toLocaleDateString()} ${d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`;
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
			!confirm('Start a new preview? This replaces the saved rescan. Completed changes will stay in Activity.')) return;
		if (action === 'apply' &&
			!confirm('Confirm the previewed matches that still agree? This updates Activity without adding reference photos.')) return;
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

	async function clearRejected() {
		if (!confirm('Permanently delete all ignored events without a linked profile and their photos across all cameras?')) {
			return;
		}
		bulkBusy = true;
		error = '';
		try {
			const r = await bulkDeleteDetections('rejected');
			flashStatus(`Deleted ${r.rows_deleted} ignored events (${r.files_unlinked} files).`);
			await refresh();
		} catch (e) {
			error = e.message ?? String(e);
		}
		bulkBusy = false;
	}

	async function deleteAllUnknowns() {
		const proceed = confirm(
			'Permanently delete ALL events without a linked profile and their photos across all cameras? This includes unreviewed faces, no-face activity and events outside this queue.',
		);
		if (!proceed) return;
		const typed = prompt('Type DELETE in uppercase to confirm.');
		if (typed !== 'DELETE') {
			flashStatus('Aborted — confirmation text did not match.');
			return;
		}
		bulkBusy = true;
		error = '';
		try {
			const r = await bulkDeleteDetections('all_unknowns');
			flashStatus(`Deleted ${r.rows_deleted} unlinked events (${r.files_unlinked} files).`);
			await refresh();
		} catch (e) {
			error = e.message ?? String(e);
		}
		bulkBusy = false;
	}

	onMount(() => { refresh(); rescan('restore'); });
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
			<p class="page-subtitle">Identify an unmatched face or ignore the event. Confirming may add a reference photo.</p>
		</div>
		<nav class="sub-nav" aria-label="People">
			<a href="/people">Known</a>
			<a href="/people/detections">Activity</a>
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
			<p class="muted">
				Cleanup permanently removes events and photos across all cameras.
				Unlinked activity includes ignored events, unreviewed faces and events without a face.
			</p>
			<button class="action" onclick={clearRejected} disabled={busy}>Clear ignored</button>
			<button class="action danger" onclick={deleteAllUnknowns} disabled={busy}>
				Delete all unlinked activity
			</button>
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
		<div class="status-banner">{statusMessage}</div>
	{/if}

	{#if error}
		<div class="error-banner">{error}</div>
	{/if}

	{#if loading}
		<p class="muted">Loading review queue...</p>
	{:else if !error || events.length}
		<p class="summary" role="status">Faces shown · {queue.length}</p>
		{#if legacy}
			<p class="muted">Some events lack review information and appear only in Activity.</p>
		{/if}
		{#if Object.keys(failed).length}
			<p class="muted">Photo unavailable. Refresh to check again.</p>
		{:else if !queue.length && !legacy}
			<p class="muted">No faces to review.</p>
		{/if}
		<div class="list">
			{#each queue as d (d.id)}
				{@const s = rowState[d.id]}
				<article class="row">
					<DetectionPhoto event={d} large onready={() => (s.ready = true)} onmissing={() => (failed[d.id] = true)} />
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

						{#if !s.ready}
							<p class="muted">Loading photo…</p>
						{:else}
							<fieldset class="actions" disabled={busy} aria-label="Review face">
								<div class="mode-tabs">
									<button
										class:active={s.mode === 'existing'}
										onclick={() => (s.mode = 'existing')}
									>
										Existing person
									</button>
									<button
										class:active={s.mode === 'new'}
										onclick={() => (s.mode = 'new')}
									>
										New person
									</button>
								</div>

								{#if s.mode === 'existing'}
									<select
										bind:value={s.personId}
										aria-label="Existing person"
									>
										<option value="">Pick someone...</option>
										{#each people as p (p.id)}
											<option value={p.id}>{p.name}</option>
										{/each}
									</select>
								{:else}
									<input
										type="text"
										placeholder="New person name"
										bind:value={s.name}
										aria-label="New person name"
									/>
								{/if}

								<button
									class="primary"
									onclick={() => review(d, 'confirm')}
									disabled={s.mode === 'existing' ? !s.personId : !s.name.trim()}
								>
									{busyId === d.id ? 'Saving...' : 'Confirm identity'}
								</button>
								<button class="ghost" onclick={() => review(d, 'reject')}>
									Ignore
								</button>
							</fieldset>
						{/if}
					</div>
				</article>
			{/each}
		</div>
	{/if}
</div>

<style>
	.page {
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
		font-size: 27px;
		font-weight: 600;
		color: var(--heading);
	}
	.page-subtitle {
		color: var(--muted);
		font-size: 13px;
		margin-top: 2px;
	}
	.error-banner {
		background: rgba(239, 68, 68, 0.08);
		border: 1px solid rgba(239, 68, 68, 0.4);
		color: #fca5a5;
		padding: 10px 14px;
		border-radius: 8px;
		margin-bottom: 16px;
		font-size: 13px;
	}
	.status-banner {
		background: rgba(34, 197, 94, 0.08);
		border: 1px solid rgba(34, 197, 94, 0.35);
		color: #86efac;
		padding: 10px 14px;
		border-radius: 8px;
		margin-bottom: 12px;
		font-size: 13px;
	}
	.toolbar {
		display: flex;
		gap: 8px;
		flex-wrap: wrap;
		margin-bottom: 14px;
	}
	details { font-size: 13px; }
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
		font-size: 13px;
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
		font-size: 13px;
		margin-bottom: 18px;
	}
	.scan-info { flex: 1 1 400px; min-width: 0; }
	.scan-head, .scan ul { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 16px; }
	.scan-head strong { color: var(--heading); font-size: 15px; }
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
		font-size: 13px;
	}
	.summary {
		color: var(--secondary);
		font-size: 14px;
	}
	.list {
		margin-top: 12px;
		display: flex;
		flex-direction: column;
		gap: 12px;
	}
	.row {
		display: flex;
		gap: 16px;
		background: var(--panel);
		border: 1px solid var(--edge);
		border-radius: var(--radius);
		padding: 14px;
	}
	.body {
		flex: 1;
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
		font-size: 12px;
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
	.actions {
		border: none;
		min-width: 0;
		display: flex;
		gap: 8px;
		align-items: center;
		flex-wrap: wrap;
	}
	.mode-tabs {
		display: flex;
		gap: 0;
		background: var(--canvas);
		border: 1px solid var(--edge);
		border-radius: 6px;
		padding: 2px;
	}
	.mode-tabs button {
		background: transparent;
		color: var(--muted);
		border: 0;
		padding: 6px 10px;
		font-size: 12px;
		border-radius: 4px;
		cursor: pointer;
	}
	.mode-tabs button.active {
		background: var(--edge);
		color: var(--text);
	}
	select,
	input[type='text'] {
		background: var(--canvas);
		border: 1px solid var(--edge);
		color: var(--text);
		padding: 7px 10px;
		border-radius: 6px;
		font-size: 13px;
		min-width: min(100%, 200px);
		max-width: 100%;
	}
	button.primary {
		background: var(--primary);
		color: white;
		border: 0;
		padding: 7px 14px;
		border-radius: 6px;
		font-size: 13px;
		font-weight: 500;
		cursor: pointer;
	}
	button.primary:hover:not(:disabled) {
		background: #5558e6;
	}
	button.ghost {
		background: transparent;
		color: var(--muted);
		border: 1px solid var(--edge);
		padding: 7px 14px;
		border-radius: 6px;
		font-size: 13px;
		cursor: pointer;
	}
	button.ghost:hover:not(:disabled) {
		background: var(--hover);
		color: var(--text);
	}
	button:disabled {
		opacity: 0.5;
		cursor: not-allowed;
	}
	.body { min-width: 0; overflow-wrap: anywhere; }
	@media(max-width: 630px) {
		.row { flex-direction: column; }
		.toolbar .action, summary, .scan button, .actions button, .actions input, .actions select { min-height: 44px; }
		summary { padding-block: 13px; }
	}
</style>
